"""Isolated, stateless, fixed Player Agent with strict topic gating and miss-streak tracking.

DESIGN INVARIANT:
- Zero memory across puzzles or rounds (never reads state/ or outputs/).
- Never changes prompts, model, temperature, or rules during optimization.
- Never receives ground-truth answers, creator metadata, or out-of-topic news inside LLM prompts.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Callable

from pydantic import BaseModel, Field

from config import (
    GRID_SIZE,
    PERSONA_ORDER,
    PERSONAS,
    PLAYER_MODEL,
    PLAYER_TEMPERATURE,
    TARGET_BAND,
    TOPICS,
    WORD_COUNT,
    PersonaRule,
    get_gemini_client,
)
from news_fetcher import DailyNewsBundle, filter_news_for_topics, format_articles_digest

logger = logging.getLogger(__name__)

_ALPHA_RE = re.compile(r"^[A-Z]+$")


class ClueGuess(BaseModel):
    """Structured single-clue guess returned deterministically by the Player LLM."""

    answer: str = Field(
        description=(
            "Single uppercase alphabetic word of the exact requested length with no spaces, "
            "hyphens, or punctuation. Return 'PASS' if you genuinely cannot determine the answer."
        )
    )
    confidence: float = Field(ge=0.0, le=1.0, default=0.5)
    brief_reasoning: str = Field(default="", max_length=200)


class AttemptRecord(BaseModel):
    pass_number: int
    clue_id: str
    direction: str
    topic: str
    in_allowed_topic: bool
    pattern_shown: str
    known_letters_count: int
    guess: str
    correct: bool
    consecutive_misses_after: int
    total_misses_after: int
    confidence: float


class PersonaPlayResult(BaseModel):
    persona: str
    display_name: str
    solved_count: int
    total_words: int
    in_target_band: bool
    solved_ids: list[str]
    failed_ids: list[str]
    total_misses: int
    max_consecutive_misses_reached: int
    stopped_early: bool
    stop_reason: str
    passes_used: int
    crossing_assisted_solves: int
    topic_breakdown: dict[str, dict[str, int]]
    attempts: list[AttemptRecord]


GuessCallable = Callable[[PersonaRule, dict[str, Any], str, str], ClueGuess]


def _extract_pattern(board: list[list[str]], entry: dict[str, Any]) -> str:
    dr = 0 if entry["direction"] == "across" else 1
    dc = 1 if entry["direction"] == "across" else 0
    r, c = int(entry["row"]), int(entry["col"])
    return "".join(board[r + i * dr][c + i * dc] for i in range(int(entry["length"])))


def _fill_entry_on_board(board: list[list[str]], entry: dict[str, Any], answer: str) -> None:
    dr = 0 if entry["direction"] == "across" else 1
    dc = 1 if entry["direction"] == "across" else 0
    r, c = int(entry["row"]), int(entry["col"])
    for i, ch in enumerate(answer):
        board[r + i * dr][c + i * dc] = ch


def _build_player_prompt(
    persona: PersonaRule,
    sanitized_clue: dict[str, Any],
    pattern: str,
    news_digest: str,
) -> str:
    """Construct the immutable, answer-free, topic-gated prompt for one crossword clue."""
    digest_block = (
        news_digest
        if news_digest.strip()
        else "(No articles available in your reading topics for this day.)"
    )
    return (
        f"{persona.system_profile}\n\n"
        "You are solving ONE clue at a time in a 9x9 crossword puzzle. "
        "Strict rules:\n"
        "- Return ONLY a single uppercase A-Z word matching the exact required length and all revealed crossing letters.\n"
        "- Do not include spaces, hyphens, or punctuation.\n"
        "- If you truly do not know and cannot confidently deduce the word from the clue, crossing letters, "
        "and your allowed reading below, return 'PASS'.\n\n"
        f"=== YOUR TOPIC-FILTERED DAILY NEWS ({', '.join(persona.allowed_topics)}) ===\n"
        f"{digest_block}\n\n"
        "=== CLUE TO SOLVE ===\n"
        f"Clue ID: {sanitized_clue['id']} ({sanitized_clue['direction'].upper()})\n"
        f"Length: {sanitized_clue['length']} letters\n"
        f"Current crossing pattern ('_' = unknown letter): {pattern}\n"
        f"Clue: {sanitized_clue['clue']}\n"
    )


def _create_gemini_guesser(client=None) -> GuessCallable:
    from google.genai import types

    genai_client = client if client is not None else get_gemini_client()

    def _guess(
        persona: PersonaRule,
        sanitized_clue: dict[str, Any],
        pattern: str,
        news_digest: str,
    ) -> ClueGuess:
        prompt = _build_player_prompt(persona, sanitized_clue, pattern, news_digest)
        response = genai_client.models.generate_content(
            model=PLAYER_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=PLAYER_TEMPERATURE,
                response_mime_type="application/json",
                response_schema=ClueGuess,
            ),
        )
        if response.parsed is not None and isinstance(response.parsed, ClueGuess):
            return response.parsed
        return ClueGuess.model_validate_json(response.text)

    return _guess


def _sanitize_clue_for_player(entry: dict[str, Any]) -> dict[str, Any]:
    """Strip ground-truth answer, creator hints, source URLs, and evidence before player sees it."""
    return {
        "id": entry["id"],
        "number": int(entry["number"]),
        "direction": entry["direction"],
        "row": int(entry["row"]),
        "col": int(entry["col"]),
        "length": int(entry["length"]),
        "clue": str(entry["clue"]),
    }


def _normalize_guess(raw: str) -> str:
    cleaned = raw.strip().upper()
    cleaned = re.sub(r"[^A-Z]", "", cleaned)
    return cleaned


def play_as_persona(
    puzzle: dict[str, Any],
    daily_news: DailyNewsBundle,
    persona_name: str,
    *,
    guess_fn: GuessCallable | None = None,
    client=None,
) -> PersonaPlayResult:
    """Run one isolated, stateless persona through the puzzle with crossing propagation."""
    if persona_name not in PERSONAS:
        raise ValueError(f"Unknown persona '{persona_name}'. Expected one of {PERSONA_ORDER}.")
    persona = PERSONAS[persona_name]

    # Strict topic gating: persona ONLY receives news from its allowed_topics.
    allowed_articles = filter_news_for_topics(daily_news.articles, persona.allowed_topics)
    news_digest = format_articles_digest(allowed_articles, max_chars_per_article=420)

    guesser = guess_fn if guess_fn is not None else _create_gemini_guesser(client=client)

    raw_entries = list(puzzle["entries"])
    # Harness-only lookup for grading; NEVER passed into guesser or LLM prompt.
    answer_key = {e["id"]: str(e["answer"]).upper() for e in raw_entries}
    topic_key = {e["id"]: str(e["topic"]) for e in raw_entries}
    sanitized_entries = {e["id"]: _sanitize_clue_for_player(e) for e in raw_entries}

    # Build fresh blank board mask (zero carry-over memory).
    board = [
        ["#" if puzzle["grid"][r][c] == "#" else "_" for c in range(GRID_SIZE)]
        for r in range(GRID_SIZE)
    ]

    solved_ids: set[str] = set()
    last_attempted_known_count: dict[str, int] = {}
    attempts: list[AttemptRecord] = []
    consecutive_misses = 0
    max_streak = 0
    total_misses = 0
    stopped_early = False
    stop_reason = "completed_all_passes"
    passes_used = 0
    crossing_assisted_solves = 0

    for pass_num in range(1, persona.max_passes + 1):
        if len(solved_ids) == len(raw_entries):
            stop_reason = "solved_all"
            break

        # Determine eligible unsolved clues:
        # Pass 1 tries all clues; later passes ONLY retry clues with newly revealed crossing letters.
        eligible: list[dict[str, Any]] = []
        for entry in raw_entries:
            eid = entry["id"]
            if eid in solved_ids:
                continue
            pattern = _extract_pattern(board, entry)
            known = sum(1 for ch in pattern if ch != "_")
            if pass_num == 1 or known > last_attempted_known_count.get(eid, -1):
                eligible.append(entry)

        if not eligible:
            stop_reason = "no_new_crossings"
            break

        passes_used = pass_num
        made_progress_this_pass = False

        # Deterministic human-like ordering: prefer higher crossing-letter fill ratio,
        # then standard crossword numbering (no peeking at topic labels!).
        eligible.sort(
            key=lambda e: (
                -(sum(1 for ch in _extract_pattern(board, e) if ch != "_") / max(1, int(e["length"]))),
                int(e["number"]),
                0 if e["direction"] == "across" else 1,
            )
        )

        for entry in eligible:
            eid = entry["id"]
            if eid in solved_ids:
                continue

            pattern = _extract_pattern(board, entry)
            known = sum(1 for ch in pattern if ch != "_")
            last_attempted_known_count[eid] = known

            sanitized = sanitized_entries[eid]
            clue_guess = guesser(persona, sanitized, pattern, news_digest)
            normalized = _normalize_guess(clue_guess.answer)

            is_correct = (
                normalized != "PASS"
                and len(normalized) == int(sanitized["length"])
                and _ALPHA_RE.match(normalized) is not None
                and normalized == answer_key[eid]
            )

            if is_correct:
                _fill_entry_on_board(board, entry, answer_key[eid])
                solved_ids.add(eid)
                consecutive_misses = 0
                made_progress_this_pass = True
                if known > 0:
                    crossing_assisted_solves += 1
            else:
                consecutive_misses += 1
                total_misses += 1
                max_streak = max(max_streak, consecutive_misses)

            topic = topic_key[eid]
            attempts.append(
                AttemptRecord(
                    pass_number=pass_num,
                    clue_id=eid,
                    direction=sanitized["direction"],
                    topic=topic,
                    in_allowed_topic=topic in persona.allowed_topics,
                    pattern_shown=pattern,
                    known_letters_count=known,
                    guess=normalized or "PASS",
                    correct=is_correct,
                    consecutive_misses_after=consecutive_misses,
                    total_misses_after=total_misses,
                    confidence=round(float(clue_guess.confidence), 3),
                )
            )

            if consecutive_misses >= persona.max_consecutive_misses:
                stopped_early = True
                stop_reason = f"consecutive_miss_limit({persona.max_consecutive_misses})"
                break
            if total_misses >= persona.max_total_misses:
                stopped_early = True
                stop_reason = f"total_miss_limit({persona.max_total_misses})"
                break

        if stopped_early:
            break
        if len(solved_ids) == len(raw_entries):
            stop_reason = "solved_all"
            break
        if not made_progress_this_pass:
            stop_reason = "stalled_no_progress"
            break

    # Compute per-topic solved/total breakdown for the optimizer critic.
    topic_breakdown: dict[str, dict[str, int]] = {
        t: {"solved": 0, "total": 0} for t in TOPICS
    }
    for entry in raw_entries:
        t = str(entry["topic"])
        topic_breakdown[t]["total"] += 1
        if entry["id"] in solved_ids:
            topic_breakdown[t]["solved"] += 1

    solved_count = len(solved_ids)
    total_words = len(raw_entries)
    failed_ids = [e["id"] for e in raw_entries if e["id"] not in solved_ids]
    in_band = TARGET_BAND[0] <= solved_count <= TARGET_BAND[1]

    return PersonaPlayResult(
        persona=persona.name,
        display_name=persona.display_name,
        solved_count=solved_count,
        total_words=total_words,
        in_target_band=in_band,
        solved_ids=sorted(solved_ids),
        failed_ids=failed_ids,
        total_misses=total_misses,
        max_consecutive_misses_reached=max_streak,
        stopped_early=stopped_early,
        stop_reason=stop_reason,
        passes_used=passes_used,
        crossing_assisted_solves=crossing_assisted_solves,
        topic_breakdown=topic_breakdown,
        attempts=attempts,
    )


def evaluate_all_personas(
    puzzle: dict[str, Any],
    daily_news: DailyNewsBundle,
    *,
    guess_fn: GuessCallable | None = None,
    client=None,
) -> dict[str, PersonaPlayResult]:
    """Run all three frozen, zero-memory personas independently against a single puzzle."""
    results: dict[str, PersonaPlayResult] = {}
    for persona_name in PERSONA_ORDER:
        logger.info("Player evaluating persona '%s' on puzzle '%s'", persona_name, puzzle.get("puzzle_id"))
        results[persona_name] = play_as_persona(
            puzzle,
            daily_news,
            persona_name,
            guess_fn=guess_fn,
            client=client,
        )
    return results
