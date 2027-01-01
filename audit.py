"""Read-only verification, grounding audit, frozen-policy check, and 3-run ablation summary.

Usage:
    python audit.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from check_puzzle import check as official_check
from config import CreatorPolicy
from creator_agent import (
    BANNED_FILLER_WORDS,
    clue_contains_answer,
    find_cross_clue_leaks,
    is_answer_grounded_in_article,
    is_evidence_grounded_in_article,
    policy_sha256,
)
from news_fetcher import load_daily_news

BASE_DIR = Path(__file__).resolve().parent
OUTPUTS_DIR = BASE_DIR / "outputs"
STATE_DIR = BASE_DIR / "state"
LIVE_LABELS = ["round-1", "round-2", "round-3", "round-4", "round-5", "final-1", "final-2"]
OPTIONAL_LABELS = ["final-3"]


def _existing_live_paths() -> list[Path]:
    paths = [OUTPUTS_DIR / f"{lbl}.json" for lbl in LIVE_LABELS]
    for lbl in OPTIONAL_LABELS:
        cand = OUTPUTS_DIR / f"{lbl}.json"
        if cand.exists():
            paths.append(cand)
    return [p for p in paths if p.exists()]


def _summarize_run(directory: Path) -> dict[str, Any] | None:
    if not directory.exists():
        return None
    train_in = train_total = train_err = train_rounds = train_quits = 0
    final_in = final_total = final_err = final_rounds = final_quits = 0
    frozen_policy_ver: int | None = None

    for lbl in (*LIVE_LABELS, *OPTIONAL_LABELS):
        p = directory / f"{lbl}.json"
        if not p.exists():
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        m = data["metadata"]["round_metrics"]
        in_band = int(m["personas_in_band"])
        err = int(m["total_band_error"])
        quits = sum(1 for pl in data["plays"] if pl["gave_up"])
        if lbl.startswith("round-"):
            train_in += in_band
            train_total += 3
            train_err += err
            train_rounds += 1
            train_quits += quits
        else:
            final_in += in_band
            final_total += 3
            final_err += err
            final_rounds += 1
            final_quits += quits
            frozen_policy_ver = int(data["metadata"]["policy_version"])

    if train_rounds == 0 and final_rounds == 0:
        return None
    return {
        "train_in": train_in,
        "train_total": train_total,
        "train_pct": (100.0 * train_in / train_total) if train_total else 0.0,
        "train_avg_err": (train_err / train_rounds) if train_rounds else 0.0,
        "train_quits": train_quits,
        "final_in": final_in,
        "final_total": final_total,
        "final_pct": (100.0 * final_in / final_total) if final_total else 0.0,
        "final_avg_err": (final_err / final_rounds) if final_rounds else 0.0,
        "final_quits": final_quits,
        "total_quits": train_quits + final_quits,
        "frozen_policy_ver": frozen_policy_ver,
    }


def main() -> int:
    live_paths = _existing_live_paths()
    if not live_paths:
        print("No live puzzle JSON files found under outputs/.")
        return 1

    print("=" * 78)
    print("1. OFFICIAL check_puzzle.py VALIDATION (read-only)")
    print("=" * 78)
    all_official_pass = True
    for path in live_paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        errs = official_check(data)
        meta = data.get("metadata", {})
        inter = meta.get("grid_stats", {}).get("intersection_count", "?")
        status = "PASS" if not errs else "FAIL"
        if errs:
            all_official_pass = False
        print(
            f"  [{status}] {path.name:<13} date={data['news_date']}  "
            f"policy=v{meta.get('policy_version', '?')}  frozen={str(meta.get('policy_frozen', False)):<5}  inter={inter}"
        )
        for err in errs:
            print(f"         - {err}")

    print("\n" + "=" * 78)
    print("2. GROUNDING, QUALITY & ANTI-LEAK AUDIT")
    print("=" * 78)
    total_words = 0
    exact_date = 0
    answer_in_article = 0
    quote_matched = 0
    self_leak_free = 0
    example_urls = 0
    banned_filler = 0
    cross_clue_findings: list[tuple[str, str, str, str]] = []
    cross_leak_free_words = 0

    for path in live_paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        news = load_daily_news(data["news_date"])
        by_url = {art.url: art for art in news.articles} if news else {}
        word_audit = data.get("metadata", {}).get("word_audit", {})
        file_cross_leaks = find_cross_clue_leaks(data["words"])
        leaking_ids = {tid for tid, _, _ in file_cross_leaks}
        for tid, oid, ans in file_cross_leaks:
            cross_clue_findings.append((path.name, tid, oid, ans))

        for w in data["words"]:
            total_words += 1
            url = str(w["source"]["url"])
            art = by_url.get(url)
            if w["source"]["published_date"] == data["news_date"]:
                exact_date += 1
            if art is not None and is_answer_grounded_in_article(w["answer"], art):
                answer_in_article += 1
            quote = str(word_audit.get(w["id"], {}).get("evidence_quote", ""))
            if art is not None and is_evidence_grounded_in_article(quote, art):
                quote_matched += 1
            if not clue_contains_answer(w["answer"], w["clue"]):
                self_leak_free += 1
            if w["id"] not in leaking_ids:
                cross_leak_free_words += 1
            if "example.com" in url:
                example_urls += 1
            if w["answer"] in BANNED_FILLER_WORDS:
                banned_filler += 1

    print(f"  exact_date            : {exact_date}/{total_words}")
    print(f"  answer_in_article     : {answer_in_article}/{total_words}")
    print(f"  evidence_quote_matched: {quote_matched}/{total_words}")
    print(f"  leak_free (self)      : {self_leak_free}/{total_words}")
    print(f"  cross_clue_leak_free  : {cross_leak_free_words}/{total_words}")
    print(f"  banned_filler         : {banned_filler}")
    print(f"  example_com_urls      : {example_urls}")
    if cross_clue_findings:
        print("  Historical cross-clue overlaps noted in existing frozen outputs:")
        for fname, tid, oid, ans in cross_clue_findings:
            print(f"    - {fname}: clue {tid} mentions answer of {oid} ({ans})")

    print("\n" + "=" * 78)
    print("3. FROZEN POLICY SHA-256 VERIFICATION")
    print("=" * 78)
    policy_path = STATE_DIR / "creator_policy.json"
    best_meta_path = STATE_DIR / "best_policy_meta.json"
    hashes_ok = True
    live_hash = ""
    if policy_path.exists():
        pol = CreatorPolicy.model_validate(json.loads(policy_path.read_text(encoding="utf-8")))
        live_hash = policy_sha256(pol)
        print(f"  state/creator_policy.json  : v{pol.policy_version}  frozen={pol.frozen}  hash={live_hash}")
        if not pol.frozen:
            hashes_ok = False
    else:
        print("  [FAIL] Missing state/creator_policy.json")
        hashes_ok = False

    meta_frozen_hash = ""
    if best_meta_path.exists():
        meta = json.loads(best_meta_path.read_text(encoding="utf-8"))
        meta_frozen_hash = str(meta.get("frozen_policy_hash", ""))
        print(
            f"  state/best_policy_meta.json: best_round={meta.get('best_round')}  "
            f"v{meta.get('policy_version')}  pre_freeze={meta.get('policy_hash')}  "
            f"frozen_policy_hash={meta_frozen_hash}"
        )
        if meta_frozen_hash and meta_frozen_hash != live_hash:
            hashes_ok = False
    else:
        print("  [FAIL] Missing state/best_policy_meta.json")
        hashes_ok = False

    for path in live_paths:
        if not path.name.startswith("final-"):
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        fh = str(data.get("metadata", {}).get("policy_hash", ""))
        ff = bool(data.get("metadata", {}).get("policy_frozen", False))
        match = (fh == live_hash) and ff and (not meta_frozen_hash or fh == meta_frozen_hash)
        if not match:
            hashes_ok = False
        print(
            f"  outputs/{path.name:<18}: v{data['metadata']['policy_version']}  "
            f"frozen={ff}  hash={fh}  match={'PASS' if match else 'FAIL'}"
        )

    print("\n" + "=" * 78)
    print("4. SIDE-BY-SIDE 3-RUN ABLATION TABLE")
    print("=" * 78)
    header = (
        f"{'Run':<28} {'Pol':<4} {'Train [5,6]':<14} {'Train Err':>9} "
        f"{'Final [5,6]':<14} {'Final Err':>9} {'Quits':>6}"
    )
    print(header)
    print("-" * len(header))
    for label, folder in (
        ("Run 1: baseline_v1", OUTPUTS_DIR / "baseline_v1"),
        ("Run 2: damped_v2", OUTPUTS_DIR / "damped_v2"),
        ("Run 3: calibrated_v3 (live)", OUTPUTS_DIR),
    ):
        stats = _summarize_run(folder)
        if stats is None:
            print(f"{label:<28} (not present)")
            continue
        pol_str = f"v{stats['frozen_policy_ver']}" if stats["frozen_policy_ver"] is not None else "-"
        t_acc = f"{stats['train_in']}/{stats['train_total']} ({stats['train_pct']:.1f}%)"
        f_acc = f"{stats['final_in']}/{stats['final_total']} ({stats['final_pct']:.1f}%)"
        print(
            f"{label:<28} {pol_str:<4} {t_acc:<14} {stats['train_avg_err']:>9.2f} "
            f"{f_acc:<14} {stats['final_avg_err']:>9.2f} {stats['total_quits']:>6}"
        )

    grounding_ok = (
        exact_date == total_words
        and answer_in_article == total_words
        and quote_matched == total_words
        and self_leak_free == total_words
        and banned_filler == 0
        and example_urls == 0
    )
    overall_ok = all_official_pass and grounding_ok and hashes_ok
    print("\n" + "=" * 78)
    print(f"AUDIT RESULT: {'PASS' if overall_ok else 'FAIL'} (check_puzzle={all_official_pass}, grounding={grounding_ok}, frozen_hash={hashes_ok})")
    print("=" * 78)
    return 0 if overall_ok else 1


if __name__ == "__main__":
    sys.exit(main())
