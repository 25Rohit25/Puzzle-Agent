"""Self-Improving Creator Agent driven by state/creator_policy.json.

Pipeline:
1. Extract a rich pool of grounded candidate words + clues from ONE day's real news
   using gemini-helium with structured Pydantic output.
2. Deterministically verify every candidate against that day's cached articles
   (URL existence, topic match, answer grounding, quote grounding, no clue leak).
3. Solve the 9x9, 8-word connected layout using pure deterministic Python CSP (grid_builder.py).
4. Optionally refine clues on the exact 8 chosen words to calibrate difficulty/scaffolding
   per CreatorPolicy, falling back to Stage 1 verified clues if any constraint fails.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections import Counter
from typing import Any, Callable

from pydantic import BaseModel, Field

from check_puzzle import is_answer_grounded_in_article, is_evidence_grounded_in_article
from config import (
    CREATOR_MODEL,
    CREATOR_THINKING_LEVEL,
    GRID_SIZE,
    MAX_WORD_LENGTH,
    MIN_WORD_LENGTH,
    TOPICS,
    WORD_COUNT,
    CreatorPolicy,
    Topic,
    get_gemini_client,
)
from grid_builder import (
    CrosswordCandidate,
    GridBuildResult,
    build_crossword_grid,
    mask_grid,
    render_ascii_grid,
)
from news_fetcher import DailyNewsBundle, NewsArticle

logger = logging.getLogger(__name__)

_ALPHA_RE = re.compile(r"^[A-Z]+$")


class RawCandidate(BaseModel):
    """Structured candidate emitted by the Creator LLM before deterministic verification."""

    article_number: int = Field(
        ge=1,
        description="1-based index matching the article block in the supplied daily news packet.",
    )
    answer: str = Field(
        description=(
            "Single uppercase alphabetic word (A-Z only, length 3-9) that literally appears "
            "inside the cited article's headline or text."
        )
    )
    clue: str = Field(
        description="Fair crossword clue grounded in the cited article; MUST NOT contain the answer word."
    )
    evidence_quote: str = Field(
        description="Exact short verbatim quote (8-25 words) copied from the cited article supporting the clue."
    )
    difficulty: float = Field(ge=1.0, le=5.0, default=3.0)
    is_obscure_proper_noun: bool = Field(
        default=False,
        description="True if the answer is a niche surname, local venue, or uncommon proper noun.",
    )
    clue_style: str = Field(default="definition", max_length=40)


class CandidateBatch(BaseModel):
    candidates: list[RawCandidate] = Field(default_factory=list)


class RefinedClue(BaseModel):
    id: str
    clue: str
    difficulty: float = Field(ge=1.0, le=5.0, default=3.0)
    clue_style: str = Field(default="definition", max_length=40)


class RefinedClueBatch(BaseModel):
    clues: list[RefinedClue] = Field(default_factory=list)


CandidateGeneratorFn = Callable[[str, CandidateBatch | None], CandidateBatch]
ClueRefinerFn = Callable[[str], RefinedClueBatch]


def policy_sha256(policy: CreatorPolicy) -> str:
    """Compute a stable SHA-256 fingerprint of a serialized CreatorPolicy."""
    canonical = json.dumps(policy.model_dump(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def _format_news_packet(daily_news: DailyNewsBundle) -> tuple[str, dict[int, NewsArticle]]:
    article_map: dict[int, NewsArticle] = {}
    blocks: list[str] = []
    for idx, art in enumerate(daily_news.articles, start=1):
        article_map[idx] = art
        body = art.full_text[:1100].strip()
        blocks.append(
            f"[ARTICLE {idx}] topic={art.topic} | date={art.published_date} | source={art.source}\n"
            f"HEADLINE: {art.headline}\n"
            f"TEXT: {body}\n"
            f"URL: {art.url}"
        )
    return "\n\n".join(blocks), article_map


def _build_extraction_prompt(
    daily_news: DailyNewsBundle,
    policy: CreatorPolicy,
    *,
    shortage_note: str = "",
) -> str:
    packet, _ = _format_news_packet(daily_news)
    quota_lines = "\n".join(
        f"  - {topic}: target_in_grid={policy.topic_quotas[topic]} | "
        f"difficulty={policy.difficulty_by_topic[topic]:.2f}/5.0 | "
        f"scaffolding={policy.clue_scaffolding_by_topic[topic]:.2f}/1.0 | "
        f"guidance={policy.topic_guidance[topic]}"
        for topic in TOPICS
    )
    banned_lines = "\n".join(f"  - {item}" for item in policy.banned_clue_patterns)
    retry_block = f"\n=== TARGETED SHORTAGE RECOVERY ===\n{shortage_note}\n" if shortage_note else ""

    return (
        "You are an expert crossword constructor extracting candidate answer-clue pairs strictly "
        f"from ONE day's real news ({daily_news.date}) for a 9x9, 8-word connected crossword.\n\n"
        "=== HARD GROUNDING RULES (DETERMINISTICALLY CHECKED) ===\n"
        f"- Generate up to {policy.candidate_pool_size} DIVERSE candidates spread across all 4 topics.\n"
        f"- Every answer MUST be a single uppercase A-Z word, length {MIN_WORD_LENGTH}-{MAX_WORD_LENGTH} "
        f"(prefer {policy.target_word_length_min}-{policy.target_word_length_max} letters when possible).\n"
        "- Every answer MUST appear literally as a word inside its cited ARTICLE's headline or TEXT.\n"
        "- Every evidence_quote MUST be copied verbatim from that cited ARTICLE.\n"
        "- Choose vowel-rich, crossing-friendly words (letters like E, A, O, I, R, S, T, N, L) so "
        "a deterministic CSP solver can intersect 8 words cleanly inside a 9x9 grid.\n"
        "- NO answer word (or obvious stem) may appear inside its own clue.\n"
        "- NO duplicate answers across candidates.\n"
        f"- Keep obscure proper nouns limited (policy max in final grid: {policy.max_obscure_proper_nouns}).\n"
        f"- Allow common news concepts/nouns: {policy.allow_common_concepts_from_news}.\n\n"
        "=== ACTIVE CREATOR POLICY ===\n"
        f"Policy version: {policy.policy_version}\n"
        f"Clue style notes: {policy.clue_style_notes}\n"
        "Per-topic targets & calibration:\n"
        f"{quota_lines}\n"
        "Banned clue patterns:\n"
        f"{banned_lines}\n"
        f"{retry_block}\n"
        "=== DIFFICULTY & SCAFFOLDING SCALE ===\n"
        "- difficulty 1.0-2.0: straightforward, widely recognizable news words with clear clues.\n"
        "- difficulty 3.0: balanced everyday-reader clues.\n"
        "- difficulty 4.0-5.0: tighter, less explicit, more specific trivia/entity clues.\n"
        "- scaffolding 0.0: minimal terse phrasing; scaffolding 1.0: rich contextual category/role "
        "signposting (still never revealing the answer word).\n\n"
        f"=== DAILY NEWS PACKET ({daily_news.date}) ===\n"
        f"{packet}\n"
    )


def _build_refinement_prompt(
    entries: list[dict[str, Any]],
    article_by_url: dict[str, NewsArticle],
    policy: CreatorPolicy,
) -> str:
    blocks: list[str] = []
    for entry in entries:
        art = article_by_url.get(entry["source_url"])
        excerpt = art.full_text[:600] if art else ""
        t = entry["topic"]
        blocks.append(
            f"- id={entry['id']} | answer={entry['answer']} (len={entry['length']}) | topic={t} | "
            f"target_difficulty={policy.difficulty_by_topic[t]:.2f}/5.0 | "
            f"target_scaffolding={policy.clue_scaffolding_by_topic[t]:.2f}/1.0 | "
            f"guidance={policy.topic_guidance[t]}\n"
            f"  current_clue: {entry['clue']}\n"
            f"  evidence_quote: {entry['evidence_quote']}\n"
            f"  article_excerpt: {excerpt}"
        )
    banned_lines = "\n".join(f"  - {item}" for item in policy.banned_clue_patterns)
    return (
        "Refine the clues for these 8 already-placed crossword entries so their difficulty and "
        "scaffolding accurately match the active Creator Policy.\n"
        "STRICT RULES:\n"
        "- Keep every entry id EXACTLY unchanged.\n"
        "- Do NOT invent facts outside each entry's evidence_quote / article_excerpt.\n"
        "- NEVER include the answer word verbatim inside its clue.\n"
        "- Remember: non-fan personas will NOT read the out-of-topic news article, so calibrate "
        "clue clarity carefully using scaffolding (0.0 terse -> 1.0 strong everyday signpost).\n"
        f"- Style notes: {policy.clue_style_notes}\n"
        f"- Banned patterns:\n{banned_lines}\n\n"
        "=== ENTRIES TO CALIBRATE ===\n"
        + "\n".join(blocks)
    )


def _verify_raw_candidates(
    raw_candidates: list[RawCandidate],
    article_map: dict[int, NewsArticle],
    seen_answers: set[str],
) -> tuple[list[CrosswordCandidate], Counter[str]]:
    verified: list[CrosswordCandidate] = []
    rejections: Counter[str] = Counter()

    for raw in raw_candidates:
        ans = raw.answer.strip().upper()
        if not _ALPHA_RE.match(ans) or not (MIN_WORD_LENGTH <= len(ans) <= MAX_WORD_LENGTH):
            rejections["invalid_answer_format"] += 1
            continue
        if ans in seen_answers:
            rejections["duplicate_answer"] += 1
            continue
        art = article_map.get(raw.article_number)
        if art is None:
            rejections["invalid_article_index"] += 1
            continue
        clue = raw.clue.strip()
        if len(clue) < 8:
            rejections["clue_too_short"] += 1
            continue
        if re.search(rf"\b{re.escape(ans)}\b", clue, flags=re.IGNORECASE):
            rejections["clue_leaks_answer"] += 1
            continue
        if not is_answer_grounded_in_article(ans, art):
            rejections["answer_not_in_article"] += 1
            continue
        if not is_evidence_grounded_in_article(raw.evidence_quote, art):
            rejections["evidence_not_in_article"] += 1
            continue

        seen_answers.add(ans)
        verified.append(
            CrosswordCandidate(
                answer=ans,
                clue=clue,
                topic=art.topic,
                source_url=art.url,
                source_headline=art.headline,
                evidence_quote=raw.evidence_quote.strip(),
                difficulty=round(float(raw.difficulty), 2),
                is_obscure_proper_noun=bool(raw.is_obscure_proper_noun),
                clue_style=raw.clue_style.strip() or "definition",
            )
        )

    return verified, rejections


def _make_gemini_helpers(client=None):
    from google.genai import types

    genai_client = client if client is not None else get_gemini_client()
    thinking_cfg = types.ThinkingConfig(thinking_level=CREATOR_THINKING_LEVEL)

    def _gen_candidates(prompt: str, _prev: CandidateBatch | None = None) -> CandidateBatch:
        response = genai_client.models.generate_content(
            model=CREATOR_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=CandidateBatch,
                thinking_config=thinking_cfg,
            ),
        )
        if response.parsed is not None and isinstance(response.parsed, CandidateBatch):
            return response.parsed
        return CandidateBatch.model_validate_json(response.text)

    def _refine_clues(prompt: str) -> RefinedClueBatch:
        response = genai_client.models.generate_content(
            model=CREATOR_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=RefinedClueBatch,
                thinking_config=thinking_cfg,
            ),
        )
        if response.parsed is not None and isinstance(response.parsed, RefinedClueBatch):
            return response.parsed
        return RefinedClueBatch.model_validate_json(response.text)

    return _gen_candidates, _refine_clues


def _compute_deterministic_seed(puzzle_id: str, policy_version: int) -> int:
    digest = hashlib.sha256(f"{puzzle_id}:v{policy_version}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big")


def create_puzzle(
    daily_news: DailyNewsBundle,
    policy: CreatorPolicy,
    *,
    puzzle_id: str,
    round_label: str,
    enable_refinement: bool = True,
    candidate_gen_fn: CandidateGeneratorFn | None = None,
    clue_refiner_fn: ClueRefinerFn | None = None,
    client=None,
) -> dict[str, Any]:
    """Build a complete, grounded, validated-ready 9x9, 8-word crossword puzzle JSON dict."""
    if candidate_gen_fn is None or (enable_refinement and clue_refiner_fn is None):
        default_gen, default_refine = _make_gemini_helpers(client=client)
        candidate_gen_fn = candidate_gen_fn or default_gen
        clue_refiner_fn = clue_refiner_fn or default_refine

    _, article_map = _format_news_packet(daily_news)
    article_by_url = {art.url: art for art in daily_news.articles}

    seen_answers: set[str] = set()
    verified_pool: list[CrosswordCandidate] = []
    total_rejections: Counter[str] = Counter()
    raw_count_total = 0

    # Stage 1: Initial candidate extraction + deterministic grounding filter.
    prompt = _build_extraction_prompt(daily_news, policy)
    batch = candidate_gen_fn(prompt, None)
    raw_count_total += len(batch.candidates)
    new_verified, rejections = _verify_raw_candidates(batch.candidates, article_map, seen_answers)
    verified_pool.extend(new_verified)
    total_rejections.update(rejections)

    # One targeted retry if pool is thin or any topic lacks 2x its quota for CSP freedom.
    topic_pool_counts = Counter(c.topic for c in verified_pool)
    short_topics = [
        t for t in TOPICS if topic_pool_counts.get(t, 0) < max(3, policy.topic_quotas[t] * 2)
    ]
    if len(verified_pool) < 20 or short_topics:
        existing_words = ", ".join(sorted(seen_answers)[:40]) or "none"
        shortage_note = (
            f"We still need more verified candidates, especially for topics: {short_topics}. "
            f"Avoid repeating already accepted words: {existing_words}. "
            f"Previous rejection counts: {dict(total_rejections)}."
        )
        retry_prompt = _build_extraction_prompt(daily_news, policy, shortage_note=shortage_note)
        retry_batch = candidate_gen_fn(retry_prompt, batch)
        raw_count_total += len(retry_batch.candidates)
        retry_verified, retry_rej = _verify_raw_candidates(
            retry_batch.candidates, article_map, seen_answers
        )
        verified_pool.extend(retry_verified)
        total_rejections.update(retry_rej)

    # Stage 2: Pure deterministic CSP 9x9 grid solver (NO LLM calls).
    seed = _compute_deterministic_seed(puzzle_id, policy.policy_version)
    grid_result: GridBuildResult = build_crossword_grid(verified_pool, policy, seed=seed)
    entries = [dict(entry) for entry in grid_result.entries]

    # Stage 3: Policy-calibrated clue refinement on the exact 8 placed words.
    refined_applied = 0
    if enable_refinement and clue_refiner_fn is not None:
        try:
            ref_prompt = _build_refinement_prompt(entries, article_by_url, policy)
            refined_batch = clue_refiner_fn(ref_prompt)
            refined_map = {item.id: item for item in refined_batch.clues}
            for entry in entries:
                ref = refined_map.get(entry["id"])
                if ref is None:
                    continue
                new_clue = ref.clue.strip()
                ans = entry["answer"]
                if len(new_clue) < 8:
                    continue
                if re.search(rf"\b{re.escape(ans)}\b", new_clue, flags=re.IGNORECASE):
                    continue
                entry["clue"] = new_clue
                entry["difficulty"] = round(float(ref.difficulty), 2)
                entry["clue_style"] = ref.clue_style.strip() or entry["clue_style"]
                refined_applied += 1
        except Exception as exc:
            logger.warning("Clue refinement skipped due to error (using Stage 1 verified clues): %s", exc)

    p_hash = policy_sha256(policy)
    puzzle_dict: dict[str, Any] = {
        "puzzle_id": puzzle_id,
        "round_label": round_label,
        "date": daily_news.date,
        "grid_size": GRID_SIZE,
        "grid": grid_result.grid,
        "masked_grid": mask_grid(grid_result.grid),
        "entries": entries,
        "metadata": {
            "word_count": WORD_COUNT,
            "creator_model": CREATOR_MODEL,
            "policy_version": policy.policy_version,
            "policy_frozen": policy.frozen,
            "policy_hash": p_hash,
            "news_article_count": daily_news.article_count,
            "news_topic_counts": daily_news.topic_counts,
            "candidate_stats": {
                "raw_generated": raw_count_total,
                "verified_pool_size": len(verified_pool),
                "verified_by_topic": {t: sum(1 for c in verified_pool if c.topic == t) for t in TOPICS},
                "rejected_counts": dict(total_rejections),
                "clues_refined": refined_applied,
            },
            "grid_stats": {
                "intersection_count": grid_result.intersection_count,
                "cross_topic_intersections": grid_result.cross_topic_intersections,
                "topic_counts": grid_result.topic_counts,
                "csp_score": grid_result.score,
                "csp_nodes_explored": grid_result.nodes_explored,
                "csp_pass_used": grid_result.pass_used,
                "bounding_box": list(grid_result.bounding_box),
                "seed": seed,
            },
            "ascii_grid": render_ascii_grid(grid_result.grid, masked=False),
        },
    }
    return puzzle_dict
