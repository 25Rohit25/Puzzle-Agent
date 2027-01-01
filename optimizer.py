"""Closed-loop Optimizer / Critic that updates state/creator_policy.json with bounded diffs."""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel, Field, field_validator

from config import (
    IMPROVEMENT_LOG_PATH,
    OPTIMIZER_FALLBACK_MODELS,
    OPTIMIZER_MODEL,
    OPTIMIZER_THINKING_LEVEL,
    PERSONA_ORDER,
    PERSONAS,
    POLICY_MUTATION_BOUNDS,
    POLICY_PATH,
    STATE_DIR,
    TARGET_BAND,
    TOPICS,
    WORD_COUNT,
    CreatorPolicy,
    Topic,
    ensure_runtime_dirs,
    generate_content_with_retry,
    get_gemini_client,
    is_thinking_model,
)
from creator_agent import policy_sha256
from player_agent import PersonaPlayResult

logger = logging.getLogger(__name__)


class TopicFloatDeltas(BaseModel):
    """Explicit 4-topic float deltas (avoids JSON Schema additionalProperties rejected by Gemini API)."""

    sports: float = 0.0
    entertainment: float = 0.0
    current_affairs: float = 0.0
    other: float = 0.0

    def to_dict(self) -> dict[Topic, float]:
        return {
            "sports": float(self.sports),
            "entertainment": float(self.entertainment),
            "current_affairs": float(self.current_affairs),
            "other": float(self.other),
        }


class TopicIntDeltas(BaseModel):
    """Explicit 4-topic integer deltas (avoids JSON Schema additionalProperties rejected by Gemini API)."""

    sports: int = 0
    entertainment: int = 0
    current_affairs: int = 0
    other: int = 0

    def to_dict(self) -> dict[Topic, int]:
        return {
            "sports": int(self.sports),
            "entertainment": int(self.entertainment),
            "current_affairs": int(self.current_affairs),
            "other": int(self.other),
        }


class TopicGuidanceUpdates(BaseModel):
    """Explicit 4-topic guidance strings (avoids JSON Schema additionalProperties rejected by Gemini API)."""

    sports: str = ""
    entertainment: str = ""
    current_affairs: str = ""
    other: str = ""

    def to_dict(self) -> dict[Topic, str]:
        return {
            "sports": str(self.sports),
            "entertainment": str(self.entertainment),
            "current_affairs": str(self.current_affairs),
            "other": str(self.other),
        }


class OptimizerProposal(BaseModel):
    """Structured reflection & bounded delta proposal emitted by the Optimizer LLM."""

    diagnosis: str = Field(
        description="Concise evidence-backed diagnosis of why each persona scored above, in, or below [5, 6]."
    )
    strategy_rationale: str = Field(
        description="Explanation of why these specific bounded policy edits move all three personas into [5, 6]."
    )
    should_hold: bool = Field(
        default=False,
        description="Set True if all 3 personas are already in [5, 6] and policy should stay largely stable.",
    )
    difficulty_deltas: TopicFloatDeltas = Field(
        default_factory=TopicFloatDeltas,
        description="Bounded delta per topic in [-0.75, +0.75]. Negative = easier, positive = harder.",
    )
    scaffolding_deltas: TopicFloatDeltas = Field(
        default_factory=TopicFloatDeltas,
        description="Bounded delta per topic in [-0.25, +0.25]. Positive = richer contextual signposting.",
    )
    quota_deltas: TopicIntDeltas = Field(
        default_factory=TopicIntDeltas,
        description="Optional integer delta per topic in {-1, 0, +1}; solver balances sum to 8.",
    )
    obscure_nouns_delta: int = Field(default=0)
    length_min_delta: int = Field(default=0)
    length_max_delta: int = Field(default=0)
    min_intersections_delta: int = Field(default=0)
    prefer_cross_topic_bridges: bool | None = None
    clue_style_notes: str | None = Field(default=None)
    topic_guidance_updates: TopicGuidanceUpdates = Field(default_factory=TopicGuidanceUpdates)
    add_banned_patterns: list[str] = Field(default_factory=list)

    @field_validator(
        "obscure_nouns_delta",
        "length_min_delta",
        "length_max_delta",
        "min_intersections_delta",
        mode="before",
    )
    @classmethod
    def _clamp_int_delta(cls, value: Any) -> int:
        try:
            num = int(round(float(value)))
        except (TypeError, ValueError):
            return 0
        return max(-1, min(1, num))

    @field_validator("clue_style_notes", mode="before")
    @classmethod
    def _truncate_style_notes(cls, value: Any) -> str | None:
        if value is None:
            return None
        s = str(value).strip()
        return s[:600] if s else None

    @field_validator("add_banned_patterns", mode="before")
    @classmethod
    def _cap_banned_patterns(cls, value: Any) -> list[str]:
        if not isinstance(value, list):
            return []
        return [str(x).strip()[:160] for x in value[:3] if str(x).strip()]


ProposerFn = Callable[[str], OptimizerProposal]


def _band_error(score: int) -> int:
    lo, hi = TARGET_BAND
    if score < lo:
        return lo - score
    if score > hi:
        return score - hi
    return 0


def compute_round_metrics(
    puzzle: dict[str, Any],
    persona_results: dict[str, PersonaPlayResult],
) -> dict[str, Any]:
    """Compute exact quantitative metrics for the closed-loop optimizer and logs."""
    per_persona: dict[str, dict[str, Any]] = {}
    scores: list[int] = []
    total_band_error = 0
    personas_in_band = 0

    agg_topic: dict[str, dict[str, int]] = {t: {"solved": 0, "total": 0} for t in TOPICS}

    for pname in PERSONA_ORDER:
        res = persona_results[pname]
        score = int(res.words_solved)
        scores.append(score)
        err = _band_error(score)
        total_band_error += err
        if err == 0:
            personas_in_band += 1

        in_topic_s = in_topic_t = 0
        out_topic_s = out_topic_t = 0
        other_s = other_t = 0
        for topic in TOPICS:
            tb = res.topic_breakdown.get(topic, {"solved": 0, "total": 0})
            s_cnt, t_cnt = int(tb["solved"]), int(tb["total"])
            agg_topic[topic]["solved"] += s_cnt
            agg_topic[topic]["total"] += t_cnt
            if topic == "other":
                other_s += s_cnt
                other_t += t_cnt
            elif topic in PERSONAS[pname].allowed_topics:
                in_topic_s += s_cnt
                in_topic_t += t_cnt
            else:
                out_topic_s += s_cnt
                out_topic_t += t_cnt

        per_persona[pname] = {
            "words_solved": score,
            "total_words": int(res.total_words),
            "in_target_band": err == 0,
            "band_error": err,
            "signed_delta_from_band": (score - TARGET_BAND[0]) if score < TARGET_BAND[0] else ((score - TARGET_BAND[1]) if score > TARGET_BAND[1] else 0),
            "miss_limit": int(res.miss_limit),
            "gave_up": bool(res.gave_up),
            "total_misses": int(res.total_misses),
            "max_consecutive_misses_reached": int(res.max_consecutive_misses_reached),
            "crossing_assisted_solves": int(res.crossing_assisted_solves),
            "topic_breakdown": res.topic_breakdown,
            "in_topic_rate": round(in_topic_s / in_topic_t, 3) if in_topic_t else None,
            "other_topic_rate": round(other_s / other_t, 3) if other_t else None,
            "out_of_topic_rate": round(out_topic_s / out_topic_t, 3) if out_topic_t else None,
        }

    topic_solve_rates = {
        t: round(agg_topic[t]["solved"] / agg_topic[t]["total"], 3) if agg_topic[t]["total"] else None
        for t in TOPICS
    }
    puzzle_topic_counts = {
        t: sum(1 for w in puzzle["words"] if w["topic"] == t) for t in TOPICS
    }

    return {
        "target_band": list(TARGET_BAND),
        "scores": {pname: persona_results[pname].words_solved for pname in PERSONA_ORDER},
        "avg_score": round(sum(scores) / len(scores), 3),
        "score_spread": max(scores) - min(scores),
        "personas_in_band": personas_in_band,
        "all_in_band": personas_in_band == len(PERSONA_ORDER),
        "total_band_error": total_band_error,
        "puzzle_topic_counts": puzzle_topic_counts,
        "intersections": int(puzzle.get("metadata", {}).get("grid_stats", {}).get("intersection_count", 0)),
        "cross_topic_intersections": int(puzzle.get("metadata", {}).get("grid_stats", {}).get("cross_topic_intersections", 0)),
        "topic_solve_rates": topic_solve_rates,
        "per_persona": per_persona,
    }


BEST_POLICY_PATH = STATE_DIR / "best_policy.json"
BEST_POLICY_META_PATH = STATE_DIR / "best_policy_meta.json"
TARGET_TOPIC_SOLVE_RATE = 5.5 / WORD_COUNT  # Midpoint of [5, 6] out of 8 (0.6875)


def compute_smoothed_feedback(
    metrics: dict[str, Any],
    prior_log: list[dict[str, Any]],
) -> dict[str, Any]:
    """Blend current round signed errors with the previous round (2-round EMA)."""
    w_curr = float(POLICY_MUTATION_BOUNDS["ema_current_weight"])
    w_prev = float(POLICY_MUTATION_BOUNDS["ema_prev_weight"])

    curr_persona_err = {
        p: float(metrics["per_persona"][p]["signed_delta_from_band"])
        for p in PERSONA_ORDER
    }
    curr_avg_signed_err = round(sum(curr_persona_err.values()) / len(PERSONA_ORDER), 3)
    curr_topic_resid: dict[str, float | None] = {}
    for t in TOPICS:
        rate = metrics.get("topic_solve_rates", {}).get(t)
        curr_topic_resid[t] = round(float(rate) - TARGET_TOPIC_SOLVE_RATE, 3) if rate is not None else None

    prev_entry = prior_log[-1] if prior_log else None
    if prev_entry is None:
        return {
            "window_rounds": 1,
            "weights": {"current": 1.0, "previous": 0.0},
            "raw_persona_signed_err": curr_persona_err,
            "prev_persona_signed_err": None,
            "smoothed_persona_signed_err": dict(curr_persona_err),
            "raw_avg_signed_err": curr_avg_signed_err,
            "smoothed_avg_signed_err": curr_avg_signed_err,
            "raw_topic_residual": curr_topic_resid,
            "prev_topic_residual": None,
            "smoothed_topic_residual": dict(curr_topic_resid),
        }

    prev_metrics = prev_entry["metrics"]
    prev_persona_err = {
        p: float(prev_metrics["per_persona"][p]["signed_delta_from_band"])
        for p in PERSONA_ORDER
    }
    smoothed_persona_err = {
        p: round(w_curr * curr_persona_err[p] + w_prev * prev_persona_err[p], 3)
        for p in PERSONA_ORDER
    }
    smoothed_avg_signed_err = round(
        sum(smoothed_persona_err.values()) / len(PERSONA_ORDER), 3
    )

    prev_topic_resid: dict[str, float | None] = {}
    smoothed_topic_resid: dict[str, float | None] = {}
    for t in TOPICS:
        p_rate = prev_metrics.get("topic_solve_rates", {}).get(t)
        p_res = round(float(p_rate) - TARGET_TOPIC_SOLVE_RATE, 3) if p_rate is not None else None
        prev_topic_resid[t] = p_res
        c_res = curr_topic_resid[t]
        if c_res is not None and p_res is not None:
            smoothed_topic_resid[t] = round(w_curr * c_res + w_prev * p_res, 3)
        else:
            smoothed_topic_resid[t] = c_res if c_res is not None else p_res

    return {
        "window_rounds": 2,
        "weights": {"current": w_curr, "previous": w_prev},
        "raw_persona_signed_err": curr_persona_err,
        "prev_persona_signed_err": prev_persona_err,
        "smoothed_persona_signed_err": smoothed_persona_err,
        "raw_avg_signed_err": curr_avg_signed_err,
        "smoothed_avg_signed_err": smoothed_avg_signed_err,
        "raw_topic_residual": curr_topic_resid,
        "prev_topic_residual": prev_topic_resid,
        "smoothed_topic_residual": smoothed_topic_resid,
    }


def _policy_rank_key(metrics: dict[str, Any], round_number: int) -> tuple[int, int, int, int, int]:
    """Lower tuple is strictly better: band_err, -in_band, spread, quit_count, -round."""
    quit_count = sum(
        1 for p in PERSONA_ORDER if metrics.get("per_persona", {}).get(p, {}).get("gave_up")
    )
    return (
        int(metrics["total_band_error"]),
        -int(metrics["personas_in_band"]),
        int(metrics["score_spread"]),
        quit_count,
        -int(round_number),
    )


def select_best_policy(
    log_entries: list[dict[str, Any]],
    *,
    state_dir: Path | None = None,
) -> tuple[CreatorPolicy, dict[str, Any]]:
    """Select the policy snapshot that achieved the strictly lowest band error across rounds.

    Note: round r was evaluated using policy_round_{r-1}.json (policy_version_before).
    """
    base_dir = STATE_DIR if state_dir is None else state_dir
    if not log_entries:
        p0 = load_policy(base_dir / "policy_round_0.json")
        return p0, {"best_round": 0, "policy_version": 0, "total_band_error": None}

    best_entry = min(
        log_entries,
        key=lambda e: _policy_rank_key(e["metrics"], int(e["round_number"])),
    )
    best_pol_ver = int(best_entry["policy_version_before"])
    snap_path = base_dir / f"policy_round_{best_pol_ver}.json"
    best_pol = load_policy(snap_path)
    meta = {
        "best_round": int(best_entry["round_number"]),
        "best_news_date": best_entry.get("news_date"),
        "policy_version": best_pol.policy_version,
        "policy_hash": policy_sha256(best_pol),
        "total_band_error": int(best_entry["metrics"]["total_band_error"]),
        "personas_in_band": int(best_entry["metrics"]["personas_in_band"]),
        "score_spread": int(best_entry["metrics"]["score_spread"]),
        "scores": dict(best_entry["metrics"]["scores"]),
        "quit_count": sum(
            1 for p in PERSONA_ORDER if best_entry["metrics"]["per_persona"][p].get("gave_up")
        ),
    }
    return best_pol, meta


def save_best_policy(policy: CreatorPolicy, meta: dict[str, Any]) -> Path:
    best_path = STATE_DIR / "best_policy.json"
    meta_path = STATE_DIR / "best_policy_meta.json"
    _atomic_write_json(best_path, policy.model_dump())
    _atomic_write_json(meta_path, meta)
    return best_path


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def _apply_bounded_quotas(
    current: dict[Topic, int],
    deltas: dict[Topic, int],
) -> dict[Topic, int]:
    """Apply integer topic-quota shifts clamped to +/-1 per topic while preserving sum == 8."""
    lo_q = int(POLICY_MUTATION_BOUNDS["min_quota_per_topic"])
    hi_q = int(POLICY_MUTATION_BOUNDS["max_quota_per_topic"])
    step = int(POLICY_MUTATION_BOUNDS["max_quota_delta"])

    allowed_lo: dict[Topic, int] = {}
    allowed_hi: dict[Topic, int] = {}
    proposed: dict[Topic, int] = {}

    for t in TOPICS:
        base = int(current[t])
        d = int(_clamp(deltas.get(t, 0), -step, step))
        allowed_lo[t] = max(lo_q, base - step)
        allowed_hi[t] = min(hi_q, base + step)
        proposed[t] = int(_clamp(base + d, allowed_lo[t], allowed_hi[t]))

    # Re-balance deterministically within +/-1 bounds so sum == WORD_COUNT always holds.
    while sum(proposed.values()) > WORD_COUNT:
        # Prefer trimming topics that were increased first, then largest quota.
        candidates = [t for t in TOPICS if proposed[t] > allowed_lo[t]]
        if not candidates:
            return dict(current)
        candidates.sort(key=lambda t: (proposed[t] - current[t], proposed[t]), reverse=True)
        proposed[candidates[0]] -= 1

    while sum(proposed.values()) < WORD_COUNT:
        candidates = [t for t in TOPICS if proposed[t] < allowed_hi[t]]
        if not candidates:
            return dict(current)
        candidates.sort(key=lambda t: (current[t] - proposed[t], -proposed[t]), reverse=True)
        proposed[candidates[0]] += 1

    return proposed


def _damp_scalar_delta(
    raw_delta: float,
    smoothed_err: float,
    *,
    max_step: float,
    decay: float,
    deadband: float,
    sign_positive_means_harder: bool,
) -> float:
    """Damp LLM delta using round decay, deadband, and 2-round EMA directional agreement.

    When smoothed_err > 0 (solving TOO many words, above 6): harder (+diff, -scaf) agrees.
    When smoothed_err < 0 (solving TOO few words, below 5): easier (-diff, +scaf) agrees.
    If the LLM swings opposite to the 2-round EMA trend, damp it to 35% to kill oscillation.
    """
    if abs(smoothed_err) < deadband and abs(raw_delta) < 0.05:
        return 0.0

    scaled = raw_delta * decay
    if abs(smoothed_err) >= deadband:
        # Desired sign: +1 if we should raise value, -1 if we should lower value.
        desired_sign = (1.0 if smoothed_err > 0 else -1.0) * (1.0 if sign_positive_means_harder else -1.0)
        if scaled == 0.0:
            # Gentle deterministic EMA nudge even if LLM emitted 0.0.
            scaled = desired_sign * max_step * min(1.0, abs(smoothed_err) / 1.5) * 0.5
        elif (scaled > 0) != (desired_sign > 0):
            # Opposes the 2-round moving average -> heavily damp single-day over-reaction.
            scaled *= 0.35
    else:
        # Inside deadband: strongly damp tweaks to preserve stability.
        scaled *= 0.35

    return round(_clamp(scaled, -max_step, max_step), 2)


def apply_bounded_proposal(
    current: CreatorPolicy,
    proposal: OptimizerProposal,
    *,
    next_round_number: int,
    smoothed_feedback: dict[str, Any] | None = None,
) -> CreatorPolicy:
    """Apply an LLM OptimizerProposal with EMA damping, annealing decay, and strict clamps."""
    if current.frozen:
        raise RuntimeError("Cannot mutate a frozen CreatorPolicy.")

    updated = current.model_dump()
    updated["policy_version"] = current.policy_version + 1
    updated["round_created"] = next_round_number

    if proposal.should_hold:
        return CreatorPolicy.model_validate(updated)

    max_diff_d = float(POLICY_MUTATION_BOUNDS["max_difficulty_delta"])
    min_diff = float(POLICY_MUTATION_BOUNDS["min_difficulty"])
    max_diff = float(POLICY_MUTATION_BOUNDS["max_difficulty"])
    max_scaf_d = float(POLICY_MUTATION_BOUNDS["max_scaffolding_delta"])
    min_scaf = float(POLICY_MUTATION_BOUNDS["min_scaffolding"])
    max_scaf = float(POLICY_MUTATION_BOUNDS["max_scaffolding"])
    max_other_scaf = float(POLICY_MUTATION_BOUNDS.get("max_other_scaffolding", max_scaf))
    round_decay = float(POLICY_MUTATION_BOUNDS["round_decay"])
    deadband = float(POLICY_MUTATION_BOUNDS["deadband_error"])

    # Gentle exponential decay across rounds 1..5: 1.00, 0.85, 0.72, 0.61, 0.52.
    decay = round_decay ** max(0, next_round_number - 1)

    diff_map = proposal.difficulty_deltas.to_dict() if hasattr(proposal.difficulty_deltas, "to_dict") else dict(proposal.difficulty_deltas)
    scaf_map = proposal.scaffolding_deltas.to_dict() if hasattr(proposal.scaffolding_deltas, "to_dict") else dict(proposal.scaffolding_deltas)
    quota_map = proposal.quota_deltas.to_dict() if hasattr(proposal.quota_deltas, "to_dict") else dict(proposal.quota_deltas)
    guide_map = proposal.topic_guidance_updates.to_dict() if hasattr(proposal.topic_guidance_updates, "to_dict") else dict(proposal.topic_guidance_updates)

    # Map each topic to a relevant 2-round smoothed error signal.
    avg_err = float(smoothed_feedback["smoothed_avg_signed_err"]) if smoothed_feedback else 0.0
    p_errs = smoothed_feedback["smoothed_persona_signed_err"] if smoothed_feedback else {}
    t_resids = smoothed_feedback["smoothed_topic_residual"] if smoothed_feedback else {}
    persona_for_topic = {
        "sports": "sports_fan",
        "entertainment": "entertainment_fan",
        "current_affairs": "current_affairs_fan",
    }

    for t in TOPICS:
        if smoothed_feedback is not None:
            # Blend overall avg persona band error with the topic's own residual (and home persona error).
            t_res = t_resids.get(t)
            scaled_res = float(t_res) * 4.0 if t_res is not None else avg_err
            if t in persona_for_topic:
                home_err = float(p_errs.get(persona_for_topic[t], avg_err))
                eff_err = 0.5 * home_err + 0.3 * scaled_res + 0.2 * avg_err
            else:
                eff_err = 0.6 * avg_err + 0.4 * scaled_res
            d_delta = _damp_scalar_delta(
                float(diff_map.get(t, 0.0)),
                eff_err,
                max_step=max_diff_d,
                decay=decay,
                deadband=deadband,
                sign_positive_means_harder=True,
            )
            s_delta = _damp_scalar_delta(
                float(scaf_map.get(t, 0.0)),
                eff_err,
                max_step=max_scaf_d,
                decay=decay,
                deadband=deadband,
                sign_positive_means_harder=False,
            )
        else:
            d_delta = round(_clamp(float(diff_map.get(t, 0.0)) * decay, -max_diff_d, max_diff_d), 2)
            s_delta = round(_clamp(float(scaf_map.get(t, 0.0)) * decay, -max_scaf_d, max_scaf_d), 2)

        updated["difficulty_by_topic"][t] = round(
            _clamp(current.difficulty_by_topic[t] + d_delta, min_diff, max_diff), 2
        )
        topic_scaf_cap = max_other_scaf if t == "other" else max_scaf
        updated["clue_scaffolding_by_topic"][t] = round(
            _clamp(current.clue_scaffolding_by_topic[t] + s_delta, min_scaf, topic_scaf_cap), 2
        )

    # Only allow topic-quota shifts when we have 2-round evidence of imbalance (prevents single-day thrash).
    if smoothed_feedback is None or smoothed_feedback.get("window_rounds", 1) >= 2:
        updated["topic_quotas"] = _apply_bounded_quotas(current.topic_quotas, quota_map)
    else:
        updated["topic_quotas"] = dict(current.topic_quotas)

    obs_delta = int(_clamp(proposal.obscure_nouns_delta, -1, 1))
    updated["max_obscure_proper_nouns"] = int(
        _clamp(
            current.max_obscure_proper_nouns + obs_delta,
            POLICY_MUTATION_BOUNDS["min_obscure_nouns"],
            POLICY_MUTATION_BOUNDS["max_obscure_nouns"],
        )
    )

    new_min_len = int(_clamp(current.target_word_length_min + int(_clamp(proposal.length_min_delta, -1, 1)), 3, 5))
    new_max_len = int(_clamp(current.target_word_length_max + int(_clamp(proposal.length_max_delta, -1, 1)), 5, 9))
    if new_min_len > new_max_len:
        new_min_len = current.target_word_length_min
        new_max_len = current.target_word_length_max
    updated["target_word_length_min"] = new_min_len
    updated["target_word_length_max"] = new_max_len

    inter_delta = int(_clamp(proposal.min_intersections_delta, -1, 1))
    updated["min_intersections"] = int(
        _clamp(
            current.min_intersections + inter_delta,
            POLICY_MUTATION_BOUNDS["min_intersections"],
            POLICY_MUTATION_BOUNDS["max_intersections"],
        )
    )

    if proposal.prefer_cross_topic_bridges is not None:
        updated["prefer_cross_topic_bridges"] = bool(proposal.prefer_cross_topic_bridges)

    if proposal.clue_style_notes and proposal.clue_style_notes.strip():
        updated["clue_style_notes"] = proposal.clue_style_notes.strip()[:600]

    for t in TOPICS:
        upd_text = guide_map.get(t)
        if upd_text and upd_text.strip():
            updated["topic_guidance"][t] = upd_text.strip()[:280]

    # Limit banned-pattern churn to at most 1 new pattern per round to keep Creator prompts stable.
    existing_banned = list(current.banned_clue_patterns)
    added_this_round = 0
    for item in proposal.add_banned_patterns:
        if added_this_round >= 1:
            break
        clean = item.strip()
        if clean and clean.lower() not in {x.lower() for x in existing_banned}:
            existing_banned.append(clean[:160])
            added_this_round += 1
    updated["banned_clue_patterns"] = existing_banned[:12]

    return CreatorPolicy.model_validate(updated)


def compute_policy_diff(
    before: CreatorPolicy,
    after: CreatorPolicy,
    *,
    ignore_metadata: bool = True,
) -> list[dict[str, Any]]:
    """Compute exact flat field-level diff between two CreatorPolicy snapshots."""
    skip = {"policy_version", "round_created"} if ignore_metadata else set()
    diffs: list[dict[str, Any]] = []

    def _walk(prefix: str, left: Any, right: Any) -> None:
        if isinstance(left, dict) and isinstance(right, dict):
            for key in sorted(set(left) | set(right)):
                path = f"{prefix}.{key}" if prefix else str(key)
                if path in skip:
                    continue
                _walk(path, left.get(key), right.get(key))
        elif left != right:
            diffs.append({"path": prefix, "before": left, "after": right})

    _walk("", before.model_dump(), after.model_dump())
    return diffs


def _build_optimizer_prompt(
    round_number: int,
    policy: CreatorPolicy,
    metrics: dict[str, Any],
    puzzle: dict[str, Any],
    persona_results: dict[str, PersonaPlayResult],
    prior_log: list[dict[str, Any]],
) -> str:
    # Summarize failed and solved clues for diagnostic precision.
    word_audit = puzzle.get("metadata", {}).get("word_audit", {})
    clue_outcomes: list[str] = []
    for word in puzzle["words"]:
        wid = word["id"]
        audit = word_audit.get(wid, {})
        status_by_persona = []
        for pname in PERSONA_ORDER:
            res = persona_results[pname]
            solved = wid in res.solved_ids
            status_by_persona.append(f"{pname}={'OK' if solved else 'MISS'}")
        clue_outcomes.append(
            f"  - {wid} | topic={word['topic']} | len={len(word['answer'])} | "
            f"diff={audit.get('difficulty', '?')} | obscure={audit.get('is_obscure_proper_noun', False)} | "
            f"answer={word['answer']} | {' '.join(status_by_persona)}\n"
            f"    clue: {word['clue']}"
        )

    history_summary = []
    for rec in prior_log[-3:]:
        history_summary.append(
            f"  Round {rec['round_number']}: scores={rec['metrics']['scores']} "
            f"band_err={rec['metrics']['total_band_error']} diffs={rec['diff_count']}"
        )
    history_block = "\n".join(history_summary) if history_summary else "  (None yet — Round 1)"

    return (
        "You are the closed-loop Critic / Optimizer for a Self-Improving Crossword Creator.\n"
        f"You are analyzing TRAINING ROUND {round_number} of 5.\n"
        f"TARGET: EVERY persona (sports_fan, entertainment_fan, current_affairs_fan) must solve "
        f"EXACTLY {TARGET_BAND[0]} or {TARGET_BAND[1]} out of {WORD_COUNT} words.\n\n"
        "IMPORTANT: The Player Agent is FIXED and NEVER changes. Official consecutive miss limits:\n"
        "- sports_fan: gives up after 3 consecutive misses (most fragile to hard streaks!)\n"
        "- entertainment_fan: gives up after 4 consecutive misses\n"
        "- current_affairs_fan: gives up after 6 consecutive misses (most persistent)\n"
        "Each persona only reads today's news for its own home topic and must solve other topics "
        "+ 'other' from clue phrasing, general knowledge, and crossing letters.\n\n"
        "=== BOUNDED DAMPED MUTATION LIMITS (HARD-CLAMPED IN PYTHON) ===\n"
        f"- difficulty_deltas[topic] in [-{POLICY_MUTATION_BOUNDS['max_difficulty_delta']}, +{POLICY_MUTATION_BOUNDS['max_difficulty_delta']}] (negative = easier, positive = harder)\n"
        f"- scaffolding_deltas[topic] in [-{POLICY_MUTATION_BOUNDS['max_scaffolding_delta']}, +{POLICY_MUTATION_BOUNDS['max_scaffolding_delta']}] (positive = clearer everyday signposts; capped at {POLICY_MUTATION_BOUNDS['max_scaffolding']}, 'other' capped at {POLICY_MUTATION_BOUNDS['max_other_scaffolding']})\n"
        "- quota_deltas[topic] in {-1, 0, +1} (balanced to sum to 8; locked on Round 1 until 2-round evidence exists)\n"
        "- obscure_nouns_delta, length_min_delta, length_max_delta, min_intersections_delta in {-1, 0, +1}\n"
        "- add_banned_patterns: at most 1 new pattern per round to prevent prompt churn.\n"
        "- If ALL 3 personas already solved 5 or 6, set should_hold=True (or make tiny stabilizing tweaks).\n\n"
        "=== STRATEGY HEURISTICS ===\n"
        "- Scores < 5 (too hard / stopped out early on miss streak): lower difficulty and raise "
        "scaffolding on the missed topics (especially 'other' and cross-topics), lower "
        "max_obscure_proper_nouns, and boost cross-topic bridges / min_intersections.\n"
        "- Scores > 6 (too easy): raise difficulty and slightly lower scaffolding on over-solved "
        "topics (especially 'other' or the persona's home topic), keeping clues fair and grounded.\n"
        "- Asymmetry (e.g., sports_fan=7 while entertainment_fan=3): adjust per-topic difficulty/"
        "scaffolding/quotas selectively instead of moving everything uniformly!\n\n"
        "=== PRIOR ROUNDS ===\n"
        f"{history_block}\n\n"
        "=== CURRENT CREATOR POLICY (JSON) ===\n"
        f"{policy.model_dump_json(indent=2)}\n\n"
        "=== CURRENT ROUND METRICS ===\n"
        f"{json.dumps(metrics, indent=2)}\n\n"
        "=== CLUE-LEVEL OUTCOMES ===\n"
        + "\n".join(clue_outcomes)
    )


def _create_gemini_proposer(client=None) -> ProposerFn:
    from google.genai import types

    genai_client = client if client is not None else get_gemini_client()

    def _cfg_for_model(model_name: str):
        kwargs: dict[str, Any] = {
            "response_mime_type": "application/json",
            "response_schema": OptimizerProposal,
        }
        if is_thinking_model(model_name):
            kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=OPTIMIZER_THINKING_LEVEL)
        else:
            kwargs["temperature"] = 0.2
        return types.GenerateContentConfig(**kwargs)

    def _propose(prompt: str) -> OptimizerProposal:
        response = generate_content_with_retry(
            genai_client,
            model=OPTIMIZER_MODEL,
            contents=prompt,
            fallback_models=OPTIMIZER_FALLBACK_MODELS,
            config_for_model=_cfg_for_model,
            label="optimizer_reflect",
        )
        if response.parsed is not None and isinstance(response.parsed, OptimizerProposal):
            return response.parsed
        return OptimizerProposal.model_validate_json(response.text)

    return _propose


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def save_policy_snapshot(policy: CreatorPolicy, round_number: int) -> Path:
    """Save state/policy_round_{N}.json and update live state/creator_policy.json."""
    ensure_runtime_dirs()
    snapshot_path = STATE_DIR / f"policy_round_{round_number}.json"
    _atomic_write_json(snapshot_path, policy.model_dump())
    _atomic_write_json(POLICY_PATH, policy.model_dump())
    return snapshot_path


def load_policy(path: Path = POLICY_PATH) -> CreatorPolicy:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return CreatorPolicy.model_validate(raw)


def freeze_policy(policy: CreatorPolicy) -> tuple[CreatorPolicy, str]:
    """Freeze learned policy before running unseen final evaluation days."""
    frozen = policy.model_copy(update={"frozen": True})
    _atomic_write_json(POLICY_PATH, frozen.model_dump())
    return frozen, policy_sha256(frozen)


def load_improvement_log() -> list[dict[str, Any]]:
    if not IMPROVEMENT_LOG_PATH.exists():
        return []
    return json.loads(IMPROVEMENT_LOG_PATH.read_text(encoding="utf-8"))


def save_improvement_log(entries: list[dict[str, Any]]) -> Path:
    _atomic_write_json(IMPROVEMENT_LOG_PATH, entries)
    return IMPROVEMENT_LOG_PATH


def optimize_after_round(
    round_number: int,
    current_policy: CreatorPolicy,
    puzzle: dict[str, Any],
    persona_results: dict[str, PersonaPlayResult],
    *,
    prior_log: list[dict[str, Any]] | None = None,
    proposer_fn: ProposerFn | None = None,
    client=None,
) -> tuple[CreatorPolicy, dict[str, Any]]:
    """Reflect on one training round, emit bounded policy update, and build log record."""
    if current_policy.frozen:
        raise RuntimeError("Optimizer refused to run on a frozen policy.")

    before_snap = STATE_DIR / f"policy_round_{current_policy.policy_version}.json"
    if not before_snap.exists():
        _atomic_write_json(before_snap, current_policy.model_dump())

    log_history = prior_log if prior_log is not None else load_improvement_log()
    metrics = compute_round_metrics(puzzle, persona_results)
    smoothed_feedback = compute_smoothed_feedback(metrics, log_history)
    proposer = proposer_fn if proposer_fn is not None else _create_gemini_proposer(client=client)

    prompt = _build_optimizer_prompt(
        round_number=round_number,
        policy=current_policy,
        metrics=metrics,
        puzzle=puzzle,
        persona_results=persona_results,
        prior_log=log_history,
    )
    prompt += (
        "\n\n=== 2-ROUND MOVING-AVERAGE (EMA) ERROR SIGNAL (USE THIS, NOT SINGLE-DAY SPIKES) ===\n"
        f"{json.dumps(smoothed_feedback, indent=2)}\n"
        f"NOTE: Hard damped caps enforced in Python: diff in "
        f"[-{POLICY_MUTATION_BOUNDS['max_difficulty_delta']}, +{POLICY_MUTATION_BOUNDS['max_difficulty_delta']}], "
        f"scaffolding in [-{POLICY_MUTATION_BOUNDS['max_scaffolding_delta']}, +{POLICY_MUTATION_BOUNDS['max_scaffolding_delta']}] "
        f"with decay={float(POLICY_MUTATION_BOUNDS['round_decay']) ** max(0, round_number - 1):.2f}.\n"
    )
    proposal = proposer(prompt)
    new_policy = apply_bounded_proposal(
        current_policy,
        proposal,
        next_round_number=round_number,
        smoothed_feedback=smoothed_feedback,
    )
    diff = compute_policy_diff(current_policy, new_policy, ignore_metadata=True)
    save_policy_snapshot(new_policy, round_number)

    log_entry: dict[str, Any] = {
        "round_number": round_number,
        "puzzle_id": puzzle["puzzle_id"],
        "news_date": puzzle["news_date"],
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "optimizer_model": OPTIMIZER_MODEL,
        "policy_version_before": current_policy.policy_version,
        "policy_version_after": new_policy.policy_version,
        "policy_hash_before": policy_sha256(current_policy),
        "policy_hash_after": policy_sha256(new_policy),
        "metrics": metrics,
        "smoothed_feedback": smoothed_feedback,
        "round_decay": round(float(POLICY_MUTATION_BOUNDS["round_decay"]) ** max(0, round_number - 1), 3),
        "should_hold": proposal.should_hold,
        "diagnosis": proposal.diagnosis,
        "reasoning": proposal.strategy_rationale,
        "raw_proposal": proposal.model_dump(),
        "policy_diff": diff,
        "diff_count": len(diff),
    }
    updated_log = [*log_history, log_entry]
    save_improvement_log(updated_log)

    best_pol, best_meta = select_best_policy(updated_log)
    save_best_policy(best_pol, best_meta)
    log_entry["best_policy_so_far"] = best_meta
    updated_log[-1] = log_entry
    save_improvement_log(updated_log)

    return new_policy, log_entry
