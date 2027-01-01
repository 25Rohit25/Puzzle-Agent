"""Central configuration, immutable player rules, and versioned Creator policy schema."""

from __future__ import annotations

import logging
import os
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator, model_validator

logger = logging.getLogger(__name__)

# Load .env once at import time without overriding explicit environment variables.
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=False)

# Paths
DATA_DIR = BASE_DIR / "data"
NEWS_CACHE_DIR = DATA_DIR / "news"
STATE_DIR = BASE_DIR / "state"
POLICY_PATH = STATE_DIR / "creator_policy.json"
OUTPUTS_DIR = BASE_DIR / "outputs"
IMPROVEMENT_LOG_PATH = OUTPUTS_DIR / "improvement_log.json"

# Puzzle constants (strict assignment specification)
GRID_SIZE = 9
WORD_COUNT = 8
MIN_WORD_LENGTH = 3
MAX_WORD_LENGTH = 9
TARGET_BAND: tuple[int, int] = (5, 6)  # Inclusive: 5 or 6 words solved out of 8

Topic = Literal["sports", "entertainment", "current_affairs", "other"]
TOPICS: tuple[Topic, ...] = ("sports", "entertainment", "current_affairs", "other")

def _parse_model_list(env_var: str, default_csv: str) -> tuple[str, ...]:
    raw = os.getenv(env_var, default_csv)
    return tuple(m.strip() for m in raw.split(",") if m.strip())


# Models & inference settings
CREATOR_MODEL = os.getenv("CREATOR_MODEL", "gemini-helium")
OPTIMIZER_MODEL = os.getenv("OPTIMIZER_MODEL", "gemini-helium")
PLAYER_MODEL = os.getenv("PLAYER_MODEL", "gemini-helium")
PLAYER_TEMPERATURE = 0.0  # Used for non-thinking fallback models; thinking models use thinking_level

CREATOR_THINKING_LEVEL = os.getenv("CREATOR_THINKING_LEVEL", "HIGH")
OPTIMIZER_THINKING_LEVEL = os.getenv("OPTIMIZER_THINKING_LEVEL", "HIGH")
PLAYER_THINKING_LEVEL = os.getenv("PLAYER_THINKING_LEVEL", "LOW")

# Fallback chains invoked only after repeated retryable 429/503/504/timeout failures.
CREATOR_FALLBACK_MODELS: tuple[str, ...] = _parse_model_list(
    "CREATOR_FALLBACK_MODELS", "gemini-4-helium,gemini-3.7-flash,gemini-3.5-flash"
)
OPTIMIZER_FALLBACK_MODELS: tuple[str, ...] = _parse_model_list(
    "OPTIMIZER_FALLBACK_MODELS", "gemini-4-helium,gemini-3.7-flash,gemini-3.5-flash"
)
PLAYER_FALLBACK_MODELS: tuple[str, ...] = _parse_model_list(
    "PLAYER_FALLBACK_MODELS", "gemini-4-helium,gemini-3.8-flash,gemini-3.7-flash,gemini-3.6-flash,gemini-3.5-flash"
)

NEWS_HTTP_TIMEOUT = int(os.getenv("NEWS_HTTP_TIMEOUT", "15"))

# Bounded Gemini API resilience (timeout is in milliseconds per google-genai HttpOptions).
GEMINI_TIMEOUT_MS = int(os.getenv("GEMINI_TIMEOUT_MS", "90000"))
GEMINI_MAX_RETRIES = int(os.getenv("GEMINI_MAX_RETRIES", "6"))
GEMINI_PRIMARY_ATTEMPTS = int(os.getenv("GEMINI_PRIMARY_ATTEMPTS", "3"))
GEMINI_FALLBACK_ATTEMPTS = int(os.getenv("GEMINI_FALLBACK_ATTEMPTS", "2"))
GEMINI_BACKOFF_BASE_S = float(os.getenv("GEMINI_BACKOFF_BASE_S", "4.0"))
GEMINI_BACKOFF_MAX_S = float(os.getenv("GEMINI_BACKOFF_MAX_S", "40.0"))

# Default dates (disjoint: 5 training rounds + 3 unseen final rounds incl. 2027-01-02)
DEFAULT_TRAIN_DATES: tuple[str, ...] = (
    "2026-12-23",
    "2026-12-24",
    "2026-12-25",
    "2026-12-26",
    "2026-12-27",
)
DEFAULT_FINAL_DATES: tuple[str, ...] = (
    "2026-12-29",
    "2026-12-30",
    "2027-01-02",
)


@dataclass(frozen=True)
class PersonaRule:
    """Immutable rule specification for a decoupled, zero-memory Player persona."""

    name: str
    display_name: str
    allowed_topics: tuple[Topic, ...]
    max_consecutive_misses: int
    max_passes: int
    description: str
    system_profile: str


# Player persona definitions match official check_puzzle.py LIMIT exactly:
# LIMIT = {"sports_fan": 3, "entertainment_fan": 4, "current_affairs_fan": 6}
PERSONAS: MappingProxyType[str, PersonaRule] = MappingProxyType(
    {
        "sports_fan": PersonaRule(
            name="sports_fan",
            display_name="Sports Fan",
            allowed_topics=("sports",),
            max_consecutive_misses=3,
            max_passes=3,
            description=(
                "Follows daily sports headlines closely; gives up after 3 consecutive misses. "
                "Has no news access to entertainment, current affairs, or other stories and "
                "must solve those from clue phrasing, general knowledge, and crossing letters."
            ),
            system_profile=(
                "You are an avid everyday sports fan solving a daily 9x9 mini-crossword. "
                "You closely read today's sports news (provided below when available) and "
                "have typical everyday general knowledge, but you did NOT read today's "
                "entertainment, current affairs, or general-interest news."
            ),
        ),
        "entertainment_fan": PersonaRule(
            name="entertainment_fan",
            display_name="Entertainment Fan",
            allowed_topics=("entertainment",),
            max_consecutive_misses=4,
            max_passes=3,
            description=(
                "Follows daily film, TV, music, and pop-culture headlines closely; gives up "
                "after 4 consecutive misses. Has no news access to sports, current affairs, "
                "or other stories and must solve those from clue phrasing, general knowledge, "
                "and crossing letters."
            ),
            system_profile=(
                "You are an avid pop-culture and entertainment fan solving a daily 9x9 "
                "mini-crossword. You closely read today's entertainment news (provided below "
                "when available) and have typical everyday general knowledge, but you did "
                "NOT read today's sports, current affairs, or general-interest news."
            ),
        ),
        "current_affairs_fan": PersonaRule(
            name="current_affairs_fan",
            display_name="Current Affairs Fan",
            allowed_topics=("current_affairs",),
            max_consecutive_misses=6,
            max_passes=3,
            description=(
                "Follows daily politics, economy, world news, and policy headlines closely; "
                "gives up after 6 consecutive misses. Has no news access to sports, "
                "entertainment, or other stories and must solve those from clue phrasing, "
                "general knowledge, and crossing letters."
            ),
            system_profile=(
                "You are an engaged current-affairs reader solving a daily 9x9 mini-crossword. "
                "You closely read today's world, politics, and business news (provided below "
                "when available) and have typical everyday general knowledge, but you did "
                "NOT read today's sports, entertainment, or general-interest news."
            ),
        ),
    }
)

PERSONA_LIMITS: MappingProxyType[str, int] = MappingProxyType(
    {name: rule.max_consecutive_misses for name, rule in PERSONAS.items()}
)

PERSONA_ORDER: tuple[str, ...] = (
    "sports_fan",
    "entertainment_fan",
    "current_affairs_fan",
)

# Bounded, damped step limits enforced deterministically by optimizer.py
POLICY_MUTATION_BOUNDS: MappingProxyType[str, float | int] = MappingProxyType(
    {
        "max_difficulty_delta": 0.35,      # Tightened from 0.75 to prevent overshoot/oscillation
        "min_difficulty": 1.0,
        "max_difficulty": 5.0,
        "max_scaffolding_delta": 0.12,     # Tightened from 0.25 to prevent whip-saw
        "min_scaffolding": 0.0,
        "max_scaffolding": 0.85,           # Cap below 1.0 so clues stay non-trivial
        "max_other_scaffolding": 0.80,     # Prevent 'other' giveaways pushing everyone to 7-8
        "max_quota_delta": 1,
        "min_quota_per_topic": 0,
        "max_quota_per_topic": 4,
        "max_obscure_nouns_delta": 1,
        "min_obscure_nouns": 0,
        "max_obscure_nouns": 8,
        "max_length_delta": 1,
        "max_intersection_delta": 1,
        "min_intersections": 7,
        "max_intersections": 8,  # Sweet spot 7-8 avoids 10-crossing 8/8/8 giveaways
        "max_pool_size_delta": 8,
        "min_pool_size": 24,
        "max_pool_size": 56,
        # 2-round moving-average (EMA) error weighting + per-round annealing decay
        "ema_current_weight": 0.60,
        "ema_prev_weight": 0.40,
        "round_decay": 0.85,
        "deadband_error": 0.35,
    }
)


class CreatorPolicy(BaseModel):
    """Structured, bounded, versioned policy driving the Self-Improving Creator Agent."""

    policy_version: int = Field(ge=0, default=0)
    round_created: int = Field(ge=0, default=0)
    frozen: bool = False
    topic_quotas: dict[Topic, int] = Field(
        default_factory=lambda: {
            "sports": 2,
            "entertainment": 2,
            "current_affairs": 2,
            "other": 2,
        }
    )
    difficulty_by_topic: dict[Topic, float] = Field(
        default_factory=lambda: {
            "sports": 3.0,
            "entertainment": 3.0,
            "current_affairs": 3.0,
            "other": 3.0,
        }
    )
    clue_scaffolding_by_topic: dict[Topic, float] = Field(
        default_factory=lambda: {
            "sports": 0.5,
            "entertainment": 0.5,
            "current_affairs": 0.5,
            "other": 0.5,
        }
    )
    target_word_length_min: int = Field(ge=MIN_WORD_LENGTH, le=5, default=4)
    target_word_length_max: int = Field(ge=5, le=MAX_WORD_LENGTH, default=8)
    min_intersections: int = Field(ge=WORD_COUNT - 1, le=12, default=7)
    prefer_cross_topic_bridges: bool = True
    max_obscure_proper_nouns: int = Field(ge=0, le=WORD_COUNT, default=3)
    allow_common_concepts_from_news: bool = True
    candidate_pool_size: int = Field(ge=24, le=56, default=40)
    clue_style_notes: str = Field(
        default=(
            "Anchor every clue in a specific, factual event from that day's article — never "
            "write generic dictionary definitions or vague multi-synonym clues. Ban stopwords "
            "and filler words. Target 1 accessible anchor clue and 1 tighter specific clue per topic."
        ),
        max_length=600,
    )
    topic_guidance: dict[Topic, str] = Field(
        default_factory=lambda: {
            "sports": "Prefer recognizable teams, sports terms, cities, or headline athletes.",
            "entertainment": "Prefer widely known titles, genres, awards, or major names.",
            "current_affairs": "Prefer major institutions, countries, policy nouns, or leaders.",
            "other": "Prefer accessible science, tech, travel, or everyday news nouns.",
        }
    )
    banned_clue_patterns: list[str] = Field(
        default_factory=lambda: [
            "meta-references like 'mentioned in paragraph 2' or 'in the article'",
            "answer substrings or direct morphological variants of the answer",
            "cryptic anagrams or unflagged pun clues",
        ],
        max_length=12,
    )

    @field_validator("topic_quotas")
    @classmethod
    def _validate_topic_quotas(cls, value: dict[Topic, int]) -> dict[Topic, int]:
        for topic in TOPICS:
            if topic not in value:
                raise ValueError(f"Missing topic quota for '{topic}'")
            if not (0 <= value[topic] <= 4):
                raise ValueError(f"Quota for '{topic}' must be in [0, 4], got {value[topic]}")
        total = sum(value.values())
        if total != WORD_COUNT:
            raise ValueError(f"topic_quotas must sum to {WORD_COUNT}, got {total}")
        return {t: int(value[t]) for t in TOPICS}

    @field_validator("difficulty_by_topic")
    @classmethod
    def _validate_difficulty(cls, value: dict[Topic, float]) -> dict[Topic, float]:
        for topic in TOPICS:
            if topic not in value:
                raise ValueError(f"Missing difficulty for '{topic}'")
            if not (1.0 <= float(value[topic]) <= 5.0):
                raise ValueError(f"Difficulty for '{topic}' must be in [1.0, 5.0]")
        return {t: round(float(value[t]), 2) for t in TOPICS}

    @field_validator("clue_scaffolding_by_topic")
    @classmethod
    def _validate_scaffolding(cls, value: dict[Topic, float]) -> dict[Topic, float]:
        for topic in TOPICS:
            if topic not in value:
                raise ValueError(f"Missing scaffolding for '{topic}'")
            if not (0.0 <= float(value[topic]) <= 1.0):
                raise ValueError(f"Scaffolding for '{topic}' must be in [0.0, 1.0]")
        return {t: round(float(value[t]), 2) for t in TOPICS}

    @field_validator("topic_guidance")
    @classmethod
    def _validate_topic_guidance(cls, value: dict[Topic, str]) -> dict[Topic, str]:
        return {t: str(value.get(t, "")).strip()[:280] for t in TOPICS}

    @model_validator(mode="after")
    def _validate_length_bounds(self) -> "CreatorPolicy":
        if self.target_word_length_min > self.target_word_length_max:
            raise ValueError("target_word_length_min must be <= target_word_length_max")
        return self


def build_initial_policy() -> CreatorPolicy:
    """Return the clean round-0 baseline Creator policy before any training feedback."""
    return CreatorPolicy(policy_version=0, round_created=0, frozen=False)


def ensure_runtime_dirs() -> None:
    """Create workspace data, state, and output directories if absent."""
    for directory in (DATA_DIR, NEWS_CACHE_DIR, STATE_DIR, OUTPUTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def require_gemini_api_key() -> str:
    """Read and validate GEMINI_API_KEY without printing or leaking its value."""
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key or key == "your_gemini_api_key_here":
        raise RuntimeError(
            "GEMINI_API_KEY is missing or still set to the placeholder value. "
            "Copy .env.example to .env and add your real Gemini API key."
        )
    return key


def get_gemini_client():
    """Instantiate google-genai Client with explicit timeout and no hidden silent retries."""
    from google import genai
    from google.genai import types

    return genai.Client(
        api_key=require_gemini_api_key(),
        http_options=types.HttpOptions(
            timeout=GEMINI_TIMEOUT_MS,
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )


_RETRYABLE_ERROR_MARKERS = (
    "503",
    "500",
    "504",
    "429",
    "unavailable",
    "resource_exhausted",
    "deadline_exceeded",
    "internal",
    "overloaded",
    "high demand",
    "timed out",
    "timeout",
    "connection reset",
    "connection error",
    "temporarily",
)

_NON_RETRYABLE_MARKERS = (
    "400",
    "401",
    "403",
    "404",
    "permission_denied",
    "consumer_suspended",
    "invalid_argument",
    "unauthenticated",
    "api_key_invalid",
)


def _extract_retry_delay_s(exc: Exception) -> float | None:
    msg = str(exc)
    m = re.search(r"retryDelay['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?)s", msg, flags=re.IGNORECASE)
    if m:
        return float(m.group(1))
    m2 = re.search(r"retry in\s+(\d+(?:\.\d+)?)s", msg, flags=re.IGNORECASE)
    if m2:
        return float(m2.group(1))
    return None


def _is_retryable_gemini_error(exc: Exception) -> bool:
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    msg = f"{type(exc).__name__}: {exc}".lower()
    if any(marker in msg for marker in _NON_RETRYABLE_MARKERS):
        return False
    return any(marker in msg for marker in _RETRYABLE_ERROR_MARKERS)


def is_thinking_model(model_name: str) -> bool:
    return "helium" in model_name.lower()


def generate_content_with_retry(
    client,
    *,
    model: str,
    contents: str,
    config=None,
    label: str = "gemini",
    fallback_models: tuple[str, ...] = (),
    config_for_model=None,
    max_retries: int | None = None,
    primary_attempts: int | None = None,
    fallback_attempts: int | None = None,
    backoff_base_s: float | None = None,
    backoff_max_s: float | None = None,
    sleep_fn=time.sleep,
):
    """Call Gemini generate_content with exponential backoff and optional model fallback on 503/504/timeout."""
    base = GEMINI_BACKOFF_BASE_S if backoff_base_s is None else backoff_base_s
    cap = GEMINI_BACKOFF_MAX_S if backoff_max_s is None else backoff_max_s
    p_attempts = GEMINI_PRIMARY_ATTEMPTS if primary_attempts is None else max(1, primary_attempts)
    f_attempts = GEMINI_FALLBACK_ATTEMPTS if fallback_attempts is None else max(1, fallback_attempts)
    if max_retries is not None and not fallback_models:
        p_attempts = max(1, max_retries + 1)

    # Deduplicate candidate model chain while preserving order.
    model_chain: list[tuple[str, int]] = [(model, p_attempts)]
    seen = {model}
    for fb in fallback_models:
        if fb and fb not in seen:
            seen.add(fb)
            model_chain.append((fb, f_attempts))

    last_exc: Exception | None = None
    for chain_idx, (active_model, attempts_for_model) in enumerate(model_chain):
        is_fallback = chain_idx > 0
        active_cfg = config_for_model(active_model) if config_for_model is not None else config
        if is_fallback:
            logger.warning(
                "[gemini] %s switching to fallback model=%s (primary=%s unavailable/timed out)",
                label,
                active_model,
                model,
            )

        for attempt in range(1, attempts_for_model + 1):
            started = time.monotonic()
            logger.info(
                "[gemini] %s model=%s%s attempt=%d/%d (timeout=%.0fs)...",
                label,
                active_model,
                " [fallback]" if is_fallback else "",
                attempt,
                attempts_for_model,
                GEMINI_TIMEOUT_MS / 1000.0,
            )
            try:
                response = client.models.generate_content(
                    model=active_model,
                    contents=contents,
                    config=active_cfg,
                )
                elapsed = time.monotonic() - started
                logger.info(
                    "[gemini] %s model=%s%s OK in %.1fs",
                    label,
                    active_model,
                    " [fallback]" if is_fallback else "",
                    elapsed,
                )
                return response
            except Exception as exc:
                elapsed = time.monotonic() - started
                last_exc = exc
                retryable = _is_retryable_gemini_error(exc)
                if not retryable:
                    logger.error(
                        "[gemini] %s model=%s NON-RETRYABLE FAILED after %.1fs: %s: %s",
                        label,
                        active_model,
                        elapsed,
                        type(exc).__name__,
                        str(exc)[:260],
                    )
                    raise

                has_more_attempts = attempt < attempts_for_model
                has_next_model = chain_idx < len(model_chain) - 1
                if not has_more_attempts and not has_next_model:
                    logger.error(
                        "[gemini] %s exhausted all models/attempts (%s): %s: %s",
                        label,
                        [m for m, _ in model_chain],
                        type(exc).__name__,
                        str(exc)[:260],
                    )
                    raise

                parsed_delay = _extract_retry_delay_s(exc)
                # Daily quota exhaustion (retryDelay > 120s, e.g., 77409s) -> switch fallback immediately!
                if parsed_delay is not None and parsed_delay > 120.0 and has_next_model:
                    logger.warning(
                        "[gemini] %s model=%s hit daily quota (retryDelay=%.0fs) — switching to next fallback model immediately",
                        label,
                        active_model,
                        parsed_delay,
                    )
                    break
                if parsed_delay is not None:
                    delay = min(65.0, parsed_delay + 2.0)
                else:
                    delay = min(cap, base * (2 ** (attempt - 1))) + random.uniform(0.0, 1.0)
                if has_more_attempts:
                    logger.warning(
                        "[gemini] %s model=%s transient error after %.1fs (attempt %d/%d): %s — retrying in %.1fs",
                        label,
                        active_model,
                        elapsed,
                        attempt,
                        attempts_for_model,
                        str(exc)[:180].replace("\n", " "),
                        delay,
                    )
                    sleep_fn(delay)
                else:
                    logger.warning(
                        "[gemini] %s model=%s exhausted %d attempts after %.1fs: %s — trying next fallback model",
                        label,
                        active_model,
                        attempts_for_model,
                        elapsed,
                        str(exc)[:180].replace("\n", " "),
                    )

    assert last_exc is not None
    raise last_exc
