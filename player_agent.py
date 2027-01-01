"""Isolated, stateless, fixed Player Agent matching official check_puzzle.py semantics.

DESIGN INVARIANT:
- Zero memory across puzzles or rounds (never reads state/ or outputs/).
- Never changes prompts, model, temperature, or miss limits during optimization.
- Official miss-streak limits: sports_fan=3, entertainment_fan=4, current_affairs_fan=6.
- Never receives ground-truth answers, creator hints, or out-of-topic news inside LLM prompts.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Callable

from pydantic import BaseModel, Field, field_validator

from config import (
    GRID_SIZE,
    PERSONA_ORDER,
    PERSONAS,
    PLAYER_FALLBACK_MODELS,
    PLAYER_MODEL,
    PLAYER_TEMPERATURE,
    PLAYER_THINKING_LEVEL,
    TARGET_BAND,
    TOPICS,
    PersonaRule,
    generate_content_with_retry,
    get_gemini_client,
    is_thinking_model,
)
from news_fetcher import DailyNewsBundle, filter_news_for_topics, format_articles_digest

logger = logging.getLogger(__name__)

_ALPHA_RE = re.compile(r"^[A-Z]+$")
_ID_NUM_RE = re.compile(r"^(\d+)")


class ClueGuess(BaseModel):
    """Structured single-clue guess returned deterministically by the Player LLM."""

    answer: str = Field(
        description=(
            "Single uppercase alphabetic word of the exact requested length with no spaces, "
            "hyphens, or punctuation. Return '' (empty string) or 'PASS' if you cannot determine it."
        )
    )
    confidence: float = Field(ge=0.0, le=1.0, default=0.5)
    brief_reasoning: str = Field(default="")

    @field_validator("brief_reasoning", mode="before")
    @classmethod
    def _truncate_reasoning(cls, value: Any) -> str:
        # Gemini JSON schema does not strictly enforce maxLength; truncate safely instead of crashing.
        return str(value or "").strip()[:500]

    @field_validator("confidence", mode="before")
    @classmethod
    def _clamp_confidence(cls, value: Any) -> float:
        try:
            num = float(value)
        except (TypeError, ValueError):
            return 0.5
        return max(0.0, min(1.0, num))


class AttemptRecord(BaseModel):
    pass_number: int
    word: str
    direction: str
    topic: str
    in_allowed_topic: bool
    pattern_shown: str
    known_letters_count: int
    guess: str  # uppercase A-Z or "" when passed
    correct: bool
    consecutive_misses_after: int
    confidence: float


class PersonaPlayResult(BaseModel):
    persona: str
    display_name: str
    words_solved: int
    total_words: int
    in_target_band: bool
    gave_up: bool
    miss_limit: int
    solved_ids: list[str]
    failed_ids: list[str]
    total_misses: int
    max_consecutive_misses_reached: int
    passes_used: int
    crossing_assisted_solves: int
    topic_breakdown: dict[str, dict[str, int]]
    attempts: list[AttemptRecord]

    def to_official_play(self) -> dict[str, Any]:
        """Serialize strictly to the official check_puzzle.py 'plays' entry schema."""
        return {
            "persona": self.persona,
            "attempts": [{"word": a.word, "guess": a.guess} for a in self.attempts],
            "gave_up": self.gave_up,
            "words_solved": self.words_solved,
        }


GuessCallable = Callable[[PersonaRule, dict[str, Any], str, str], ClueGuess]


def _word_number(word_id: str) -> int:
    match = _ID_NUM_RE.match(word_id)
    return int(match.group(1)) if match else 0


def _word_length(word: dict[str, Any]) -> int:
    return len(str(word["answer"]))


def _extract_pattern(board: list[list[str]], word: dict[str, Any]) -> str:
    dr = 0 if word["direction"] == "across" else 1
    dc = 1 if word["direction"] == "across" else 0
    # Official schema uses 1-indexed row/col.
    r, c = int(word["row"]) - 1, int(word["col"]) - 1
    return "".join(board[r + i * dr][c + i * dc] for i in range(_word_length(word)))


def _fill_word_on_board(board: list[list[str]], word: dict[str, Any], answer: str) -> None:
    dr = 0 if word["direction"] == "across" else 1
    dc = 1 if word["direction"] == "across" else 0
    r, c = int(word["row"]) - 1, int(word["col"]) - 1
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
        "and your allowed reading below, return '' or 'PASS'.\n\n"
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

    def _cfg_for_model(model_name: str):
        kwargs: dict[str, Any] = {
            "response_mime_type": "application/json",
            "response_schema": ClueGuess,
        }
        if is_thinking_model(model_name):
            kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=PLAYER_THINKING_LEVEL)
        else:
            kwargs["temperature"] = PLAYER_TEMPERATURE
        return types.GenerateContentConfig(**kwargs)

    def _guess(
        persona: PersonaRule,
        sanitized_clue: dict[str, Any],
        pattern: str,
        news_digest: str,
    ) -> ClueGuess:
        prompt = _build_player_prompt(persona, sanitized_clue, pattern, news_digest)
        response = generate_content_with_retry(
            genai_client,
            model=PLAYER_MODEL,
            contents=prompt,
            fallback_models=PLAYER_FALLBACK_MODELS,
            config_for_model=_cfg_for_model,
            label=f"player_{persona.name}_{sanitized_clue['id']}",
        )
        if response.parsed is not None and isinstance(response.parsed, ClueGuess):
            return response.parsed
        return ClueGuess.model_validate_json(response.text)

    return _guess


def _sanitize_word_for_player(word: dict[str, Any]) -> dict[str, Any]:
    """Strip ground-truth answer, source URLs, and creator metadata before player sees it."""
    return {
        "id": str(word["id"]),
        "number": _word_number(str(word["id"])),
        "direction": str(word["direction"]),
        "row": int(word["row"]),
        "col": int(word["col"]),
        "length": _word_length(word),
        "clue": str(word["clue"]),
    }


def _normalize_guess(raw: str) -> str:
    cleaned = re.sub(r"[^A-Z]", "", raw.strip().upper())
    if cleaned == "PASS":
        return ""
    return cleaned


def play_as_persona(
    puzzle: dict[str, Any],
    daily_news: DailyNewsBundle,
    persona_name: str,
    *,
    guess_fn: GuessCallable | None = None,
    client=None,
) -> PersonaPlayResult:
    """Run one isolated, stateless persona following official check_puzzle.py streak limits."""
    if persona_name not in PERSONAS:
        raise ValueError(f"Unknown persona '{persona_name}'. Expected one of {PERSONA_ORDER}.")
    persona = PERSONAS[persona_name]

    # Strict topic gating: persona ONLY receives news from its allowed_topics.
    allowed_articles = filter_news_for_topics(daily_news.articles, persona.allowed_topics)
    news_digest = format_articles_digest(allowed_articles, max_chars_per_article=420)

    guesser = guess_fn if guess_fn is not None else _create_gemini_guesser(client=client)

    raw_words = list(puzzle["words"])
    # Harness-only lookup for grading; NEVER passed into guesser or LLM prompt.
    answer_key = {w["id"]: str(w["answer"]).upper() for w in raw_words}
    topic_key = {w["id"]: str(w["topic"]) for w in raw_words}
    sanitized_words = {w["id"]: _sanitize_word_for_player(w) for w in raw_words}

    # Build fresh blank board mask (zero carry-over memory).
    grid = puzzle["grid"]
    board = [
        ["#" if grid[r][c] == "#" else "_" for c in range(GRID_SIZE)]
        for r in range(GRID_SIZE)
    ]

    solved_ids: set[str] = set()
    last_attempted_known_count: dict[str, int] = {}
    attempts: list[AttemptRecord] = []
    streak = 0
    max_streak = 0
    total_misses = 0
    passes_used = 0
    crossing_assisted_solves = 0

    for pass_num in range(1, persona.max_passes + 1):
        if len(solved_ids) == len(raw_words) or streak >= persona.max_consecutive_misses:
            break

        # Pass 1 tries all words; later passes only retry words with newly revealed crossing letters.
        eligible: list[dict[str, Any]] = []
        for word in raw_words:
            wid = word["id"]
            if wid in solved_ids:
                continue
            pattern = _extract_pattern(board, word)
            known = sum(1 for ch in pattern if ch != "_")
            if pass_num == 1 or known > last_attempted_known_count.get(wid, -1):
                eligible.append(word)

        if not eligible:
            break

        passes_used = pass_num
        made_progress_this_pass = False

        # Dynamically pick the next clue after every solve/miss so crossing letters unlocked by
        # home-topic words are exploited immediately instead of grinding blind through 3 consecutive
        # un-crossed out-of-domain clues (critical for fragile sports_fan, limit 3).
        remaining: list[dict[str, Any]] = list(eligible)
        last_topic: str | None = None
        while remaining and streak < persona.max_consecutive_misses:
            def _pick_key(w: dict[str, Any]) -> tuple[Any, ...]:
                wid = w["id"]
                t = topic_key[wid]
                in_home = t in persona.allowed_topics
                pat = _extract_pattern(board, w)
                known_cnt = sum(1 for ch in pat if ch != "_")
                fill_ratio = known_cnt / max(1, _word_length(w))
                # Avoid piling onto the same out-of-domain topic after a miss when alternatives exist.
                same_ood_after_miss = (
                    not in_home and streak >= 1 and last_topic is not None and t == last_topic
                )
                return (
                    not in_home,              # 1) Home-topic clues first
                    same_ood_after_miss,      # 2) Break same-topic out-of-domain miss runs
                    known_cnt == 0,           # 3) Always prefer clues that already have crossings
                    -round(fill_ratio, 4),    # 4) Highest revealed letter ratio
                    t != "other",             # 5) General-interest 'other' before niche rival topics
                    _word_number(wid),        # 6) Standard crossword numbering tie-breaker
                    0 if w["direction"] == "across" else 1,
                )

            remaining.sort(key=_pick_key)
            word = remaining.pop(0)
            wid = word["id"]
            if wid in solved_ids:
                continue

            pattern = _extract_pattern(board, word)
            known = sum(1 for ch in pattern if ch != "_")
            last_attempted_known_count[wid] = known

            sanitized = sanitized_words[wid]
            clue_guess = guesser(persona, sanitized, pattern, news_digest)
            normalized = _normalize_guess(clue_guess.answer)

            is_correct = (
                bool(normalized)
                and len(normalized) == int(sanitized["length"])
                and _ALPHA_RE.match(normalized) is not None
                and normalized == answer_key[wid]
            )

            topic = topic_key[wid]
            last_topic = topic
            if is_correct:
                _fill_word_on_board(board, word, answer_key[wid])
                solved_ids.add(wid)
                streak = 0
                made_progress_this_pass = True
                if known > 0:
                    crossing_assisted_solves += 1
            else:
                streak += 1
                total_misses += 1
                max_streak = max(max_streak, streak)

            attempts.append(
                AttemptRecord(
                    pass_number=pass_num,
                    word=wid,
                    direction=sanitized["direction"],
                    topic=topic,
                    in_allowed_topic=topic in persona.allowed_topics,
                    pattern_shown=pattern,
                    known_letters_count=known,
                    guess=normalized,
                    correct=is_correct,
                    consecutive_misses_after=streak,
                    confidence=round(float(clue_guess.confidence), 3),
                )
            )

            # Stop strictly when consecutive miss streak hits official LIMIT[persona].
            if streak >= persona.max_consecutive_misses:
                break

        if streak >= persona.max_consecutive_misses or len(solved_ids) == len(raw_words):
            break
        if not made_progress_this_pass:
            break

    topic_breakdown: dict[str, dict[str, int]] = {
        t: {"solved": 0, "total": 0} for t in TOPICS
    }
    for word in raw_words:
        t = str(word["topic"])
        topic_breakdown[t]["total"] += 1
        if word["id"] in solved_ids:
            topic_breakdown[t]["solved"] += 1

    words_solved = len(solved_ids)
    total_words = len(raw_words)
    failed_ids = [w["id"] for w in raw_words if w["id"] not in solved_ids]
    in_band = TARGET_BAND[0] <= words_solved <= TARGET_BAND[1]
    gave_up = streak >= persona.max_consecutive_misses

    return PersonaPlayResult(
        persona=persona.name,
        display_name=persona.display_name,
        words_solved=words_solved,
        total_words=total_words,
        in_target_band=in_band,
        gave_up=gave_up,
        miss_limit=persona.max_consecutive_misses,
        solved_ids=sorted(solved_ids),
        failed_ids=failed_ids,
        total_misses=total_misses,
        max_consecutive_misses_reached=max_streak,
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
