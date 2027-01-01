"""Self-Improving Creator Agent driven by state/creator_policy.json.

Emits the exact official check_puzzle.py schema:
  puzzle_id, news_date, grid (9 strings of 9 chars), words (8 dicts with 1-indexed
  row/col, IDs like "1D"/"3A", source={title, url, published_date}), plays ([]).
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections import Counter
from typing import Any, Callable

from pydantic import BaseModel, Field, field_validator

from config import (
    CREATOR_FALLBACK_MODELS,
    CREATOR_MODEL,
    CREATOR_THINKING_LEVEL,
    MAX_WORD_LENGTH,
    MIN_WORD_LENGTH,
    TOPICS,
    WORD_COUNT,
    CreatorPolicy,
    generate_content_with_retry,
    get_gemini_client,
    is_thinking_model,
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
_WS_RE = re.compile(r"\s+")

# Reject stopwords and vague meta-news filler words that caused wild 2/2/4 & 3/0/2 collapses.
BANNED_FILLER_WORDS: frozenset[str] = frozenset(
    {
        "WHAT", "WHEN", "WHERE", "WHICH", "WHOSE", "WHOM", "WITH", "FROM", "INTO", "OVER",
        "UNDER", "AFTER", "BEFORE", "ABOUT", "ABOVE", "BELOW", "WHILE", "THAT", "THIS",
        "THESE", "THOSE", "THEIR", "THERE", "THEM", "THEN", "THAN", "THEY", "HAVE", "BEEN",
        "BEING", "WERE", "WILL", "WOULD", "COULD", "SHOULD", "MIGHT", "MUST", "MORE", "MOST",
        "MUCH", "MANY", "SOME", "SUCH", "SAME", "SELF", "ONLY", "JUST", "EVEN", "ALSO",
        "VERY", "HERE", "GOOD", "BEST", "BACK", "DOWN", "NEXT", "LAST", "FIRST", "NEWS",
        "QUIZ", "WORD", "WORDS", "STORY", "POST", "READ", "READER", "READERS", "LIST",
        "FACT", "FACTS", "PART", "SIDE", "WAYS", "MADE", "MAKE", "TAKE", "LOOK", "FIND",
        "TELL", "HELP", "GIVE", "NEED", "KEEP", "COME", "WENT", "SAID", "SAYS", "KNOW",
        "TIME", "TIMES", "YEAR", "YEARS", "WEEK", "WEEKS", "DAYS", "TODAY", "MONTH",
        "THING", "THINGS", "ITEM", "ITEMS", "STUFF", "KIND", "TYPE", "CASE", "AREA",
        "INFO", "NOTE", "NOTES", "TEXT", "LINE", "LINES", "PAGE", "VIEW", "VIEWS", "LIVE",
        "SHOW", "SHOWS", "MAN", "MEN", "WOMAN", "WOMEN", "GIRL", "GUY", "KID", "BOY", "SON",
        "ONE", "TWO", "THREE", "FOUR", "FIVE", "SIX", "SEVEN", "EIGHT", "NINE", "TEN",
    }
)

_GENERIC_CLUE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bland area surrounded by\b", re.IGNORECASE),
    re.compile(r"\bbasic units? of living\b", re.IGNORECASE),
    re.compile(r"\bcurrent events information\b", re.IGNORECASE),
    re.compile(r"\bquery heading\b", re.IGNORECASE),
    re.compile(r"\bresult tallies?\b", re.IGNORECASE),
    re.compile(r"\bmentioned in (?:the )?article\b", re.IGNORECASE),
    re.compile(r"\bword from (?:the )?(?:headline|article|story)\b", re.IGNORECASE),
)
MIN_QUALITY_WORD_LEN = 4
MIN_CLUE_WORD_COUNT = 5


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
        description=(
            "Fair crossword clue grounded in the cited article; the answer letters MUST NOT "
            "appear consecutively inside the clue once punctuation and spaces are removed."
        )
    )
    evidence_quote: str = Field(
        description="Exact short verbatim quote (8-25 words) copied from the cited article supporting the clue."
    )
    difficulty: float = Field(ge=1.0, le=5.0, default=3.0)
    is_obscure_proper_noun: bool = Field(
        default=False,
        description="True if the answer is a niche surname, local venue, or uncommon proper noun.",
    )
    clue_style: str = Field(default="definition")

    @field_validator("clue_style", mode="before")
    @classmethod
    def _truncate_clue_style(cls, value: Any) -> str:
        return str(value or "definition").strip()[:60] or "definition"

    @field_validator("difficulty", mode="before")
    @classmethod
    def _clamp_difficulty(cls, value: Any) -> float:
        try:
            num = float(value)
        except (TypeError, ValueError):
            return 3.0
        return max(1.0, min(5.0, num))


class CandidateBatch(BaseModel):
    candidates: list[RawCandidate] = Field(default_factory=list)


class RefinedClue(BaseModel):
    id: str
    clue: str
    difficulty: float = Field(ge=1.0, le=5.0, default=3.0)
    clue_style: str = Field(default="definition")

    @field_validator("clue_style", mode="before")
    @classmethod
    def _truncate_clue_style(cls, value: Any) -> str:
        return str(value or "definition").strip()[:60] or "definition"

    @field_validator("difficulty", mode="before")
    @classmethod
    def _clamp_difficulty(cls, value: Any) -> float:
        try:
            num = float(value)
        except (TypeError, ValueError):
            return 3.0
        return max(1.0, min(5.0, num))


class RefinedClueBatch(BaseModel):
    clues: list[RefinedClue] = Field(default_factory=list)


CandidateGeneratorFn = Callable[[str, CandidateBatch | None], CandidateBatch]
ClueRefinerFn = Callable[[str], RefinedClueBatch]


def policy_sha256(policy: CreatorPolicy) -> str:
    """Compute a stable SHA-256 fingerprint of a serialized CreatorPolicy."""
    canonical = json.dumps(policy.model_dump(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def clue_contains_answer(answer: str, clue: str) -> bool:
    """Exact official check_puzzle.py anti-leak check (strips all non-letters from clue)."""
    return answer.lower() in re.sub(r"[^a-z]", "", clue.lower())


def clue_mentions_other_answer(other_answer: str, clue: str) -> bool:
    """Return True if another puzzle word's answer leaks inside this clue.

    Uses whole-word matching for all lengths (>=3) and stripped-substring matching
    for longer answers (>=5) so e.g. 'Toronto-based' catches TORONTO without false
    positives on short common letter sequences like 'east' inside 'eastern'.
    """
    ans = other_answer.strip()
    if len(ans) < 3:
        return False
    if re.search(rf"\b{re.escape(ans)}\b", clue, flags=re.IGNORECASE):
        return True
    if len(ans) >= 5:
        stripped = re.sub(r"[^a-z]", "", clue.lower())
        if ans.lower() in stripped:
            return True
    return False


def find_cross_clue_leaks(words: list[dict[str, Any]]) -> list[tuple[str, str, str]]:
    """Return list of (clue_word_id, leaked_word_id, leaked_answer) for cross-clue leaks."""
    leaks: list[tuple[str, str, str]] = []
    for i, target in enumerate(words):
        clue = str(target.get("clue", ""))
        tid = str(target.get("id", ""))
        for j, other in enumerate(words):
            if i == j:
                continue
            other_ans = str(other.get("answer", "")).upper()
            if clue_mentions_other_answer(other_ans, clue):
                leaks.append((tid, str(other.get("id", "")), other_ans))
    return leaks


def _normalize_text(text: str) -> str:
    return _WS_RE.sub(" ", text.lower()).strip()


def _normalize_alnum(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def is_answer_grounded_in_article(answer: str, article: NewsArticle) -> bool:
    """Verify an uppercase crossword answer appears strictly in the cited daily news article."""
    ans_lower = answer.lower()
    haystack = " ".join((article.title, article.headline, article.full_text)).lower()
    if re.search(rf"\b{re.escape(ans_lower)}\b", haystack):
        return True
    if len(ans_lower) >= 4:
        for token in re.findall(r"[a-zA-Z0-9'-]+", haystack):
            if _normalize_alnum(token) == ans_lower:
                return True
    return False


def is_evidence_grounded_in_article(evidence_quote: str, article: NewsArticle) -> bool:
    """Verify evidence quote matches the article text after whitespace normalization."""
    quote = _normalize_text(evidence_quote)
    if len(quote) < 8:
        return False
    haystack = _normalize_text(" ".join((article.title, article.headline, article.full_text)))
    if quote in haystack:
        return True
    quote_words = re.findall(r"[a-z0-9]+", quote)
    hay_words = re.findall(r"[a-z0-9]+", haystack)
    if len(quote_words) >= 4 and len(hay_words) >= len(quote_words):
        hay_joined = " ".join(hay_words)
        window_size = max(3, min(5, len(quote_words)))
        hits = sum(
            1
            for i in range(len(quote_words) - window_size + 1)
            if " ".join(quote_words[i : i + window_size]) in hay_joined
        )
        return hits >= 1
    return False


def _format_news_packet(daily_news: DailyNewsBundle) -> tuple[str, dict[int, NewsArticle]]:
    article_map: dict[int, NewsArticle] = {}
    blocks: list[str] = []
    # Only include articles whose published_date strictly equals daily_news.date.
    exact_articles = [art for art in daily_news.articles if art.published_date == daily_news.date]
    for idx, art in enumerate(exact_articles, start=1):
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
        "- Every answer MUST be a single uppercase A-Z word, length 4-9 "
        f"(prefer {max(4, policy.target_word_length_min)}-{policy.target_word_length_max} letters when possible).\n"
        "- NO stopwords, meta-news words, or vague filler (e.g., WHAT, NEWS, QUIZ, TIME, YEAR, MORE, SON, LIVE).\n"
        "- Every answer MUST be a concrete, news-specific noun, entity, place, event, or key term literally inside its cited ARTICLE.\n"
        "- Every evidence_quote MUST be copied verbatim from that cited ARTICLE.\n"
        "- Choose vowel-rich, crossing-friendly words (letters like E, A, O, I, R, S, T, N, L) so "
        "a deterministic CSP solver can intersect 7-8 words cleanly inside a 9x9 grid.\n"
        "- NEWS-ANCHORED CLUE QUALITY (critical for hitting [5, 6] / 8 without 8/8/8 or 2/2/4 swings):\n"
        "  * NEVER write generic textbook/dictionary definitions (BAD: 'Land area surrounded by water' for ISLAND).\n"
        "  * NEVER write vague multi-synonym clues (BAD: 'Macroeconomic risk factors for 2027' or 'Result tallies').\n"
        "  * ALWAYS anchor the clue in the article's concrete story hook (GOOD: 'US military operation that drew a defiant response from Havana' for AIRSTRIKE).\n"
        "  * Balance specificity across each topic: aim for 1 widely recognizable anchor candidate and 1 tighter event-specific candidate (no obscure local surnames).\n"
        "  * Every clue MUST be at least 5 words long.\n"
        "- STRICT ANTI-LEAK: removing spaces/punctuation from a clue MUST NOT reveal the answer "
        "as a substring (e.g., avoid 'factory' or 'act or' for answer ACTOR).\n"
        "- NO duplicate answers across candidates.\n"
        f"- Keep obscure proper nouns limited (policy max in final grid: {policy.max_obscure_proper_nouns}).\n"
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
        "signposting (still never revealing the answer letters).\n\n"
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
        art = article_by_url.get(entry["source"]["url"])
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
        "specificity hit the [5, 6] / 8 target band across all 3 personas consistently.\n"
        "STRICT RULES:\n"
        "- Keep every entry id EXACTLY unchanged.\n"
        "- Do NOT invent facts outside each entry's evidence_quote / article_excerpt.\n"
        "- Every clue MUST be at least 5 words long and point to ONE unambiguous news-anchored answer.\n"
        "- NEVER write generic textbook/dictionary definitions or vague multi-synonym clues.\n"
        "- Calibrate per-puzzle mix: keep 'other' clues concrete and approachable, and within each "
        "rival topic (sports, entertainment, current_affairs) pair 1 accessible hook with 1 firmer "
        "event-specific detail so non-fans solve ~half via crossings + context.\n"
        "- STRICT ANTI-LEAK: removing spaces/punctuation from a clue MUST NOT contain the answer "
        "letters as a contiguous substring.\n"
        "- Remember persona miss limits: sports_fan=3, entertainment_fan=4, current_affairs_fan=6. "
        "Non-fan personas do NOT read out-of-topic articles.\n"
        f"- Style notes: {policy.clue_style_notes}\n"
        f"- Banned patterns:\n{banned_lines}\n\n"
        "=== ENTRIES TO CALIBRATE ===\n"
        + "\n".join(blocks)
    )


def _is_generic_clue(clue: str) -> bool:
    if len(re.findall(r"[A-Za-z0-9]+", clue)) < MIN_CLUE_WORD_COUNT:
        return True
    return any(pat.search(clue) for pat in _GENERIC_CLUE_PATTERNS)


def _verify_raw_candidates(
    raw_candidates: list[RawCandidate],
    article_map: dict[int, NewsArticle],
    expected_date: str,
    seen_answers: set[str],
    *,
    allow_short_3char: bool = False,
) -> tuple[list[CrosswordCandidate], Counter[str]]:
    verified: list[CrosswordCandidate] = []
    rejections: Counter[str] = Counter()
    min_len = MIN_WORD_LENGTH if allow_short_3char else MIN_QUALITY_WORD_LEN

    for raw in raw_candidates:
        ans = raw.answer.strip().upper()
        if not _ALPHA_RE.match(ans) or not (min_len <= len(ans) <= MAX_WORD_LENGTH):
            rejections["invalid_answer_format"] += 1
            continue
        if ans in BANNED_FILLER_WORDS:
            rejections["banned_filler_word"] += 1
            continue
        if ans in seen_answers:
            rejections["duplicate_answer"] += 1
            continue
        art = article_map.get(raw.article_number)
        if art is None:
            rejections["invalid_article_index"] += 1
            continue
        if art.published_date != expected_date:
            rejections["wrong_published_date"] += 1
            continue
        if not art.url.startswith("http"):
            rejections["bad_source_url"] += 1
            continue
        clue = raw.clue.strip()
        if len(clue) < 8:
            rejections["clue_too_short"] += 1
            continue
        if _is_generic_clue(clue):
            rejections["generic_or_vague_clue"] += 1
            continue
        if clue_contains_answer(ans, clue):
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
                source_title=art.title,
                source_url=art.url,
                source_headline=art.headline,
                published_date=art.published_date,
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

    def _cfg_for_model(schema):
        def _build(model_name: str):
            kwargs: dict[str, Any] = {
                "response_mime_type": "application/json",
                "response_schema": schema,
            }
            if is_thinking_model(model_name):
                kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=CREATOR_THINKING_LEVEL)
            else:
                kwargs["temperature"] = 0.0  # Deterministic extraction & refinement cuts coin-flip variance
            return types.GenerateContentConfig(**kwargs)

        return _build

    def _gen_candidates(prompt: str, _prev: CandidateBatch | None = None) -> CandidateBatch:
        response = generate_content_with_retry(
            genai_client,
            model=CREATOR_MODEL,
            contents=prompt,
            fallback_models=CREATOR_FALLBACK_MODELS,
            config_for_model=_cfg_for_model(CandidateBatch),
            label="creator_extract",
        )
        if response.parsed is not None and isinstance(response.parsed, CandidateBatch):
            return response.parsed
        return CandidateBatch.model_validate_json(response.text)

    def _refine_clues(prompt: str) -> RefinedClueBatch:
        response = generate_content_with_retry(
            genai_client,
            model=CREATOR_MODEL,
            contents=prompt,
            fallback_models=CREATOR_FALLBACK_MODELS,
            config_for_model=_cfg_for_model(RefinedClueBatch),
            label="creator_refine",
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
    """Build a complete, grounded 9x9, 8-word crossword puzzle matching check_puzzle.py."""
    if candidate_gen_fn is None or (enable_refinement and clue_refiner_fn is None):
        default_gen, default_refine = _make_gemini_helpers(client=client)
        candidate_gen_fn = candidate_gen_fn or default_gen
        clue_refiner_fn = clue_refiner_fn or default_refine

    _, article_map = _format_news_packet(daily_news)
    if not article_map:
        raise RuntimeError(
            f"No articles in news bundle strictly match published_date == {daily_news.date}."
        )
    article_by_url = {art.url: art for art in article_map.values()}

    seen_answers: set[str] = set()
    verified_pool: list[CrosswordCandidate] = []
    total_rejections: Counter[str] = Counter()
    raw_count_total = 0

    # Stage 1: Candidate extraction + deterministic grounding filter.
    prompt = _build_extraction_prompt(daily_news, policy)
    batch = candidate_gen_fn(prompt, None)
    raw_count_total += len(batch.candidates)
    new_verified, rejections = _verify_raw_candidates(
        batch.candidates, article_map, daily_news.date, seen_answers
    )
    verified_pool.extend(new_verified)
    total_rejections.update(rejections)

    # Up to 3 targeted retries if pool is thin or any topic lacks 2x its quota for CSP freedom.
    for retry_idx in range(1, 4):
        topic_pool_counts = Counter(c.topic for c in verified_pool)
        short_topics = [
            t for t in TOPICS if topic_pool_counts.get(t, 0) < max(4, policy.topic_quotas[t] * 2)
        ]
        if len(verified_pool) >= 28 and not short_topics:
            break
        existing_words = ", ".join(sorted(seen_answers)[:60]) or "none"
        shortage_note = (
            f"Retry {retry_idx}/3: We have {len(verified_pool)} verified words so far and need at "
            f"least 28 vowel-rich 4-7 letter candidates (especially for topics: {short_topics or list(TOPICS)}). "
            f"Copy evidence_quote verbatim from the exact ARTICLE text and ensure the answer appears "
            f"literally inside that article. Avoid repeating already accepted words: {existing_words}. "
            f"Previous rejection counts: {dict(total_rejections)}."
        )
        retry_prompt = _build_extraction_prompt(daily_news, policy, shortage_note=shortage_note)
        retry_batch = candidate_gen_fn(retry_prompt, batch)
        raw_count_total += len(retry_batch.candidates)
        retry_verified, retry_rej = _verify_raw_candidates(
            retry_batch.candidates, article_map, daily_news.date, seen_answers
        )
        verified_pool.extend(retry_verified)
        total_rejections.update(retry_rej)

    # Stage 2: Pure deterministic CSP 9x9 grid solver (NO LLM calls).
    # If the pool fails to intersect into 8 words in 9x9, expand the pool once more before failing.
    seed = _compute_deterministic_seed(puzzle_id, policy.policy_version)
    try:
        grid_result: GridBuildResult = build_crossword_grid(verified_pool, policy, seed=seed)
    except RuntimeError:
        existing_words = ", ".join(sorted(seen_answers)[:80]) or "none"
        rescue_note = (
            "CSP RESCUE: The current verified words could not intersect into 8 connected words in a 9x9 grid. "
            "Extract 25 MORE short (3-6 letter), vowel-rich (A, E, I, O, R, S, T, N, L) everyday words "
            "literally present in the articles below, copying exact verbatim evidence quotes. "
            f"Do NOT repeat: {existing_words}."
        )
        rescue_prompt = _build_extraction_prompt(daily_news, policy, shortage_note=rescue_note)
        rescue_batch = candidate_gen_fn(rescue_prompt, batch)
        raw_count_total += len(rescue_batch.candidates)
        rescue_verified, rescue_rej = _verify_raw_candidates(
            rescue_batch.candidates, article_map, daily_news.date, seen_answers, allow_short_3char=True
        )
        verified_pool.extend(rescue_verified)
        total_rejections.update(rescue_rej)
        grid_result = build_crossword_grid(
            verified_pool, policy, seed=seed, total_time_budget_s=14.0
        )
    entries = [dict(entry) for entry in grid_result.entries]

    # Stage 3: Policy-calibrated clue refinement on the exact 8 placed words.
    refined_applied = 0
    all_answers = {str(e["id"]): str(e["answer"]).upper() for e in entries}
    if enable_refinement and clue_refiner_fn is not None:
        try:
            ref_prompt = _build_refinement_prompt(entries, article_by_url, policy)
            refined_batch = clue_refiner_fn(ref_prompt)
            refined_map = {item.id: item for item in refined_batch.clues}
            for entry in entries:
                eid = str(entry["id"])
                ref = refined_map.get(eid)
                if ref is None:
                    continue
                new_clue = ref.clue.strip()
                ans = entry["answer"]
                if len(new_clue) < 8 or _is_generic_clue(new_clue):
                    continue
                if clue_contains_answer(ans, new_clue):
                    continue
                if any(clue_mentions_other_answer(other_ans, new_clue) for oid, other_ans in all_answers.items() if oid != eid):
                    continue
                entry["clue"] = new_clue
                entry["difficulty"] = round(float(ref.difficulty), 2)
                entry["clue_style"] = ref.clue_style.strip() or entry["clue_style"]
                refined_applied += 1
        except Exception as exc:
            logger.warning("Clue refinement skipped due to error (using Stage 1 verified clues): %s", exc)

    # Post-generation cross-clue leak check (+ single targeted repair if a refiner is available).
    cross_leaks = find_cross_clue_leaks(entries)
    cross_leaks_repaired = 0
    if cross_leaks and enable_refinement and clue_refiner_fn is not None:
        leaking_ids = {tid for tid, _, _ in cross_leaks}
        forbidden_by_id: dict[str, list[str]] = {}
        for tid, _, leaked_ans in cross_leaks:
            forbidden_by_id.setdefault(tid, []).append(leaked_ans)
        repair_entries = [e for e in entries if e["id"] in leaking_ids]
        forbidden_lines = "\n".join(
            f"  - id={tid}: MUST NOT mention {sorted(set(words))}"
            for tid, words in sorted(forbidden_by_id.items())
        )
        try:
            repair_prompt = (
                _build_refinement_prompt(repair_entries, article_by_url, policy)
                + "\n\n=== CROSS-CLUE LEAK REPAIR (MANDATORY) ===\n"
                "Rewrite ONLY the listed clues so they NEVER reveal another word's answer:\n"
                f"{forbidden_lines}\n"
            )
            repaired_batch = clue_refiner_fn(repair_prompt)
            repaired_map = {item.id: item for item in repaired_batch.clues}
            for entry in repair_entries:
                eid = str(entry["id"])
                rep = repaired_map.get(eid)
                if rep is None:
                    continue
                cand_clue = rep.clue.strip()
                if len(cand_clue) < 8 or _is_generic_clue(cand_clue):
                    continue
                if clue_contains_answer(entry["answer"], cand_clue):
                    continue
                if any(clue_mentions_other_answer(other_ans, cand_clue) for oid, other_ans in all_answers.items() if oid != eid):
                    continue
                entry["clue"] = cand_clue
                cross_leaks_repaired += 1
        except Exception as exc:
            logger.warning("Cross-clue leak repair pass skipped due to error: %s", exc)
        cross_leaks = find_cross_clue_leaks(entries)

    if cross_leaks:
        logger.warning("Cross-clue leaks remaining in puzzle '%s': %s", puzzle_id, cross_leaks)

    # Emit crisp official words schema matching final-1.json sample exactly.
    official_words: list[dict[str, Any]] = []
    word_audit: dict[str, dict[str, Any]] = {}
    for entry in entries:
        official_words.append(
            {
                "id": entry["id"],
                "direction": entry["direction"],
                "row": int(entry["row"]),
                "col": int(entry["col"]),
                "answer": entry["answer"],
                "clue": entry["clue"],
                "topic": entry["topic"],
                "source": {
                    "title": entry["source"]["title"],
                    "url": entry["source"]["url"],
                    "published_date": entry["source"]["published_date"],
                },
            }
        )
        word_audit[entry["id"]] = {
            "number": int(entry["number"]),
            "length": int(entry["length"]),
            "source_headline": entry["source_headline"],
            "evidence_quote": entry["evidence_quote"],
            "difficulty": entry["difficulty"],
            "clue_style": entry["clue_style"],
            "is_obscure_proper_noun": bool(entry["is_obscure_proper_noun"]),
        }

    p_hash = policy_sha256(policy)
    puzzle_dict: dict[str, Any] = {
        "puzzle_id": puzzle_id,
        "news_date": daily_news.date,
        "grid": grid_result.grid,
        "words": official_words,
        "plays": [],
        "metadata": {
            "round_label": round_label,
            "word_count": WORD_COUNT,
            "creator_model": CREATOR_MODEL,
            "policy_version": policy.policy_version,
            "policy_frozen": policy.frozen,
            "policy_hash": p_hash,
            "news_article_count": len(article_map),
            "news_topic_counts": {t: sum(1 for a in article_map.values() if a.topic == t) for t in TOPICS},
            "candidate_stats": {
                "raw_generated": raw_count_total,
                "verified_pool_size": len(verified_pool),
                "verified_by_topic": {t: sum(1 for c in verified_pool if c.topic == t) for t in TOPICS},
                "rejected_counts": dict(total_rejections),
                "clues_refined": refined_applied,
                "cross_clue_leaks_repaired": cross_leaks_repaired,
                "cross_clue_leaks_remaining": len(cross_leaks),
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
            "word_audit": word_audit,
            "masked_grid": mask_grid(grid_result.grid),
            "ascii_grid": render_ascii_grid(grid_result.grid, masked=False),
        },
    }
    return puzzle_dict
