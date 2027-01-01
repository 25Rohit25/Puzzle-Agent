"""Single-command orchestrator for 5 closed-loop training rounds + 3 frozen final rounds.

Supports automatic resumable caching in outputs/ so a crash in Round 3 never re-runs
valid completed Rounds 1-2 (pass --fresh to force a clean restart from Round 0).

Usage:
    python run_all.py
    python run_all.py --skip-future-final
    python run_all.py --fresh --skip-future-final
    python run_all.py --mode train
    python run_all.py --mode final --final-dates 2026-12-29 2026-12-30 2027-01-02
    python run_all.py --mode validate-only
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from check_puzzle import check as official_check
from config import (
    CREATOR_FALLBACK_MODELS,
    CREATOR_MODEL,
    DEFAULT_FINAL_DATES,
    DEFAULT_TRAIN_DATES,
    IMPROVEMENT_LOG_PATH,
    OPTIMIZER_FALLBACK_MODELS,
    OPTIMIZER_MODEL,
    OUTPUTS_DIR,
    PERSONA_ORDER,
    PLAYER_FALLBACK_MODELS,
    PLAYER_MODEL,
    POLICY_PATH,
    STATE_DIR,
    TARGET_BAND,
    build_initial_policy,
    ensure_runtime_dirs,
    get_gemini_client,
)
from creator_agent import create_puzzle, policy_sha256
from news_fetcher import (
    FutureNewsDateError,
    fetch_daily_news,
    validate_date_not_future,
)
from optimizer import (
    compute_round_metrics,
    freeze_policy,
    load_improvement_log,
    load_policy,
    optimize_after_round,
    save_best_policy,
    save_improvement_log,
    save_policy_snapshot,
    select_best_policy,
)
from player_agent import PersonaPlayResult, evaluate_all_personas

logger = logging.getLogger(__name__)


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _assert_disjoint_dates(train_dates: list[str], final_dates: list[str]) -> None:
    if len(set(train_dates)) != len(train_dates):
        raise ValueError(f"Training dates must be distinct: {train_dates}")
    if len(set(final_dates)) != len(final_dates):
        raise ValueError(f"Final dates must be distinct: {final_dates}")
    overlap = set(train_dates) & set(final_dates)
    if overlap:
        raise ValueError(f"Final dates must be strictly unseen (disjoint from train), overlap: {sorted(overlap)}")


def _format_official_check(label: str, errs: list[str]) -> str:
    if not errs:
        return f"PASS {label}"
    lines = [f"FAIL {label}", *[f"  - {err}" for err in errs]]
    return "\n".join(lines)


def _load_valid_cached_puzzle(
    label: str,
    expected_date: str,
    *,
    expected_policy_hash: str | None = None,
) -> dict[str, Any] | None:
    """Return cached puzzle JSON iff it exists, matches date (+ optional hash), and passes check_puzzle.py."""
    path = OUTPUTS_DIR / f"{label}.json"
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("[%s] Cached file unreadable (%s); will re-run.", label, exc)
        return None
    if data.get("news_date") != expected_date:
        logger.info("[%s] Cached date %s != requested %s; will re-run.", label, data.get("news_date"), expected_date)
        return None
    if expected_policy_hash is not None:
        actual_hash = data.get("metadata", {}).get("policy_hash")
        if actual_hash != expected_policy_hash:
            logger.info("[%s] Cached policy_hash %s != frozen %s; will re-run.", label, actual_hash, expected_policy_hash)
            return None
    errs = official_check(data)
    if errs:
        logger.warning("[%s] Cached puzzle failed official check (%d errors); will re-run.", label, len(errs))
        return None
    return data


def _reconstruct_persona_results(cached_puzzle: dict[str, Any]) -> dict[str, PersonaPlayResult] | None:
    diag = cached_puzzle.get("metadata", {}).get("play_diagnostics")
    if not isinstance(diag, dict):
        return None
    try:
        return {pname: PersonaPlayResult.model_validate(diag[pname]) for pname in PERSONA_ORDER}
    except Exception as exc:
        logger.warning("Could not reconstruct play_diagnostics from cache (%s)", exc)
        return None


def _print_summary_table(rows: list[dict[str, Any]]) -> None:
    header = (
        f"{'Round':<10} {'Date':<12} {'Policy':<7} {'sports':>6} {'entert':>6} "
        f"{'curaff':>6} {'InBand':>6} {'BandErr':>7} {'Check':>6} {'Src':<6}"
    )
    print("\n" + "=" * len(header))
    print(header)
    print("-" * len(header))
    for row in rows:
        scores = row["scores"]
        print(
            f"{row['label']:<10} {row['date']:<12} v{row['policy_version']:<6} "
            f"{scores['sports_fan']:>6} {scores['entertainment_fan']:>6} "
            f"{scores['current_affairs_fan']:>6} {row['in_band']:>4}/3 "
            f"{row['band_error']:>7} {row['valid']:>6} {row.get('src', 'live'):<6}"
        )
    print("=" * len(header) + "\n")


def _run_single_round(
    *,
    label: str,
    date_str: str,
    policy,
    force_refresh_news: bool,
    enable_refinement: bool,
    client,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Fetch news, build puzzle, run frozen player, save output JSON, and validate with official check_puzzle.py."""
    daily_news = fetch_daily_news(date_str, force_refresh=force_refresh_news)

    puzzle = create_puzzle(
        daily_news,
        policy,
        puzzle_id=label,
        round_label=label,
        enable_refinement=enable_refinement,
        client=client,
    )

    persona_results = evaluate_all_personas(puzzle, daily_news, client=client)
    metrics = compute_round_metrics(puzzle, persona_results)

    puzzle["plays"] = [persona_results[pname].to_official_play() for pname in PERSONA_ORDER]
    puzzle["metadata"]["play_diagnostics"] = {
        pname: persona_results[pname].model_dump() for pname in PERSONA_ORDER
    }
    puzzle["metadata"]["round_metrics"] = metrics
    puzzle["metadata"]["generated_at_utc"] = datetime.now(timezone.utc).isoformat()

    out_path = OUTPUTS_DIR / f"{label}.json"
    _atomic_write_json(out_path, puzzle)

    saved = json.loads(out_path.read_text(encoding="utf-8"))
    errors = official_check(saved)
    if errors:
        raise RuntimeError(
            f"Official check_puzzle.py failed for {out_path}:\n{_format_official_check(str(out_path), errors)}"
        )

    logger.info(
        "[%s] date=%s policy=v%d scores=%s in_band=%d/3 band_err=%d intersections=%d",
        label,
        date_str,
        policy.policy_version,
        metrics["scores"],
        metrics["personas_in_band"],
        metrics["total_band_error"],
        metrics["intersections"],
    )
    return puzzle, persona_results, metrics


def run_validation_only() -> int:
    ensure_runtime_dirs()
    targets = [
        *[OUTPUTS_DIR / f"round-{i}.json" for i in range(1, 6)],
        *[OUTPUTS_DIR / f"final-{i}.json" for i in range(1, 4)],
    ]
    existing = [p for p in targets if p.exists()]
    if not existing:
        print("No puzzle JSON files found in outputs/ yet.")
        return 1
    all_ok = True
    for path in existing:
        data = json.loads(path.read_text(encoding="utf-8"))
        errs = official_check(data)
        print(_format_official_check(str(path), errs))
        if errs:
            all_ok = False
    return 0 if all_ok else 1


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the closed-loop Self-Improving Crossword Engine pipeline."
    )
    parser.add_argument(
        "--mode",
        choices=("all", "train", "final", "validate-only"),
        default="all",
        help="Pipeline stage to execute (default: all).",
    )
    parser.add_argument(
        "--train-dates",
        nargs=5,
        default=list(DEFAULT_TRAIN_DATES),
        help="5 distinct YYYY-MM-DD dates for training rounds (round-1..round-5).",
    )
    parser.add_argument(
        "--final-dates",
        nargs=3,
        default=list(DEFAULT_FINAL_DATES),
        help="3 distinct unseen YYYY-MM-DD dates for frozen final runs (default includes 2027-01-02).",
    )
    parser.add_argument(
        "--skip-future-final",
        action="store_true",
        help="Skip any final date that is still in the future relative to today's system date.",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Ignore cached round JSONs / policy snapshots and re-run cleanly from Round 0.",
    )
    parser.add_argument(
        "--force-refresh-news",
        action="store_true",
        help="Re-fetch daily news instead of reading data/news/YYYY-MM-DD.json cache.",
    )
    parser.add_argument(
        "--no-refine",
        action="store_true",
        help="Disable Stage 3 clue-refinement pass (faster debugging).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    if args.mode == "validate-only":
        return run_validation_only()

    ensure_runtime_dirs()
    train_dates = list(args.train_dates)
    final_dates = list(args.final_dates)
    _assert_disjoint_dates(train_dates, final_dates)

    # Validate dates before starting API spend so future dates never trigger fake news or half runs.
    if args.mode in ("all", "train"):
        for d in train_dates:
            validate_date_not_future(d)

    runnable_final_dates: list[str] = []
    if args.mode in ("all", "final"):
        for d in final_dates:
            try:
                validate_date_not_future(d)
                runnable_final_dates.append(d)
            except FutureNewsDateError as exc:
                if args.skip_future_final:
                    logger.warning("Skipping future final date %s (%s)", d, date.today().isoformat())
                else:
                    logger.error("%s", exc)
                    logger.error(
                        "Tip: re-run on or after %s so real news exists, or pass "
                        "--skip-future-final / explicit past dates with --final-dates.",
                        d,
                    )
                    return 2

    client = get_gemini_client()
    logger.info(
        "Active models: creator=%s (fallbacks=%s) | player=%s (fallbacks=%s) | optimizer=%s (fallbacks=%s)",
        CREATOR_MODEL,
        list(CREATOR_FALLBACK_MODELS),
        PLAYER_MODEL,
        list(PLAYER_FALLBACK_MODELS),
        OPTIMIZER_MODEL,
        list(OPTIMIZER_FALLBACK_MODELS),
    )
    summary_rows: list[dict[str, Any]] = []

    if args.mode in ("all", "train"):
        policy_round_0 = STATE_DIR / "policy_round_0.json"
        if args.fresh or not policy_round_0.exists():
            policy = build_initial_policy()
            save_policy_snapshot(policy, 0)
            log_entries: list[dict[str, Any]] = []
            save_improvement_log(log_entries)
        else:
            policy = load_policy(policy_round_0)
            log_entries = load_improvement_log()

        log_by_round = {int(e["round_number"]): e for e in log_entries if "round_number" in e}

        logger.info(
            "Starting 5 closed-loop training rounds (target band=%s, resume=%s)...",
            TARGET_BAND,
            not args.fresh,
        )
        for round_num, round_date in enumerate(train_dates, start=1):
            label = f"round-{round_num}"
            snap_path = STATE_DIR / f"policy_round_{round_num}.json"
            cached_puzzle = None if args.fresh else _load_valid_cached_puzzle(label, round_date)
            cached_log = None if args.fresh else log_by_round.get(round_num)

            # Fast resume Case A: puzzle + policy snapshot + improvement log entry all valid!
            if cached_puzzle is not None and snap_path.exists() and cached_log is not None:
                next_policy = load_policy(snap_path)
                metrics = cached_puzzle.get("metadata", {}).get("round_metrics") or cached_log["metrics"]
                logger.info(
                    "[%s] RESUMED from valid cached outputs/%s.json (policy v%d -> v%d, scores=%s)",
                    label,
                    label,
                    policy.policy_version,
                    next_policy.policy_version,
                    metrics["scores"],
                )
                policy = next_policy
                summary_rows.append(
                    {
                        "label": label,
                        "date": round_date,
                        "policy_version": cached_log["policy_version_before"],
                        "scores": metrics["scores"],
                        "in_band": metrics["personas_in_band"],
                        "band_error": metrics["total_band_error"],
                        "valid": "PASS",
                        "src": "cache",
                    }
                )
                continue

            # Fast resume Case B: puzzle finished & passed check_puzzle.py, only optimizer step missing!
            reconstructed = _reconstruct_persona_results(cached_puzzle) if cached_puzzle is not None else None
            if cached_puzzle is not None and reconstructed is not None:
                logger.info(
                    "[%s] RESUMED puzzle from outputs/%s.json — running missing optimizer step only",
                    label,
                    label,
                )
                puzzle = cached_puzzle
                persona_results = reconstructed
                metrics = puzzle.get("metadata", {}).get("round_metrics") or compute_round_metrics(puzzle, persona_results)
            else:
                puzzle, persona_results, metrics = _run_single_round(
                    label=label,
                    date_str=round_date,
                    policy=policy,
                    force_refresh_news=args.force_refresh_news,
                    enable_refinement=not args.no_refine,
                    client=client,
                )

            # Keep log cleanly ordered without duplicate round_number entries.
            prior_log = [e for e in log_entries if int(e.get("round_number", -1)) < round_num]
            policy, log_entry = optimize_after_round(
                round_number=round_num,
                current_policy=policy,
                puzzle=puzzle,
                persona_results=persona_results,
                prior_log=prior_log,
                client=client,
            )
            log_entries = [*prior_log, log_entry]
            log_by_round[round_num] = log_entry
            logger.info(
                "[optimizer] round=%d policy v%d -> v%d (%d bounded diffs, hold=%s)",
                round_num,
                log_entry["policy_version_before"],
                log_entry["policy_version_after"],
                log_entry["diff_count"],
                log_entry["should_hold"],
            )
            summary_rows.append(
                {
                    "label": label,
                    "date": round_date,
                    "policy_version": log_entry["policy_version_before"],
                    "scores": metrics["scores"],
                    "in_band": metrics["personas_in_band"],
                    "band_error": metrics["total_band_error"],
                    "valid": "PASS",
                    "src": "live" if cached_puzzle is None else "opt",
                }
            )

        best_policy, best_meta = select_best_policy(log_entries)
        policy, frozen_hash = freeze_policy(best_policy)
        best_meta["frozen_policy_hash"] = frozen_hash
        save_best_policy(best_policy, best_meta)
        logger.info(
            "Best policy SELECTED & FROZEN: round=%s version=v%d band_err=%s in_band=%s/3 hash=%s",
            best_meta.get("best_round"),
            policy.policy_version,
            best_meta.get("total_band_error"),
            best_meta.get("personas_in_band"),
            frozen_hash,
        )
    else:
        if not POLICY_PATH.exists():
            raise FileNotFoundError(
                f"Expected learned policy at {POLICY_PATH}. Run --mode train first."
            )
        policy = load_policy(POLICY_PATH)
        if not policy.frozen:
            policy, frozen_hash = freeze_policy(policy)
            logger.info("Froze loaded policy v%d hash=%s", policy.policy_version, frozen_hash)
        else:
            frozen_hash = policy_sha256(policy)

    if args.mode in ("all", "final"):
        if not runnable_final_dates:
            logger.warning("No runnable final dates available yet.")
        for idx, f_date in enumerate(runnable_final_dates, start=1):
            label = f"final-{idx}"
            before_hash = policy_sha256(load_policy(POLICY_PATH))
            if before_hash != frozen_hash:
                raise RuntimeError(
                    f"Frozen policy hash drifted before {label}: {before_hash} != {frozen_hash}"
                )

            cached_final = (
                None
                if args.fresh
                else _load_valid_cached_puzzle(label, f_date, expected_policy_hash=frozen_hash)
            )
            if cached_final is not None:
                metrics = cached_final["metadata"]["round_metrics"]
                logger.info(
                    "[%s] RESUMED from valid cached outputs/%s.json (frozen hash matched, scores=%s)",
                    label,
                    label,
                    metrics["scores"],
                )
                src = "cache"
            else:
                _, _, metrics = _run_single_round(
                    label=label,
                    date_str=f_date,
                    policy=policy,
                    force_refresh_news=args.force_refresh_news,
                    enable_refinement=not args.no_refine,
                    client=client,
                )
                src = "live"

            after_hash = policy_sha256(load_policy(POLICY_PATH))
            if after_hash != frozen_hash:
                raise RuntimeError(
                    f"Frozen policy hash drifted after {label}: {after_hash} != {frozen_hash}"
                )
            summary_rows.append(
                {
                    "label": label,
                    "date": f_date,
                    "policy_version": policy.policy_version,
                    "scores": metrics["scores"],
                    "in_band": metrics["personas_in_band"],
                    "band_error": metrics["total_band_error"],
                    "valid": "PASS",
                    "src": src,
                }
            )

    if summary_rows:
        _print_summary_table(summary_rows)

    print("Final validation sweep (official check_puzzle.py):")
    sweep_ok = True
    generated_labels = [row["label"] for row in summary_rows]
    for label in generated_labels:
        out_path = OUTPUTS_DIR / f"{label}.json"
        errs = official_check(json.loads(out_path.read_text(encoding="utf-8")))
        print(f"  {_format_official_check(str(out_path), errs)}")
        if errs:
            sweep_ok = False

    if IMPROVEMENT_LOG_PATH.exists():
        log_count = len(load_improvement_log())
        print(f"Improvement log entries recorded: {log_count} ({IMPROVEMENT_LOG_PATH})")
    snapshots = sorted(STATE_DIR.glob("policy_round_*.json"))
    print(f"Policy snapshots saved: {[p.name for p in snapshots]}")

    return 0 if sweep_ok else 1


if __name__ == "__main__":
    sys.exit(main())
