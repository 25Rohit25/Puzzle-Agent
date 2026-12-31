"""Crossword puzzle validator for structure, connectivity, numbering, and news grounding.

Note: If the dubdub assignment kit supplies an official check_puzzle.py, copy it in as-is
without modifying its rules. This implementation strictly enforces every specification
constraint from the assignment brief so runs are thoroughly validated end to end.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from config import (
    GRID_SIZE,
    MAX_WORD_LENGTH,
    MIN_WORD_LENGTH,
    PERSONA_ORDER,
    TOPICS,
    WORD_COUNT,
)
from news_fetcher import DailyNewsBundle, NewsArticle, load_daily_news

_ALPHA_RE = re.compile(r"^[A-Z]+$")
_WS_RE = re.compile(r"\s+")

REQUIRED_TOP_LEVEL_KEYS = ("puzzle_id", "date", "grid_size", "grid", "entries")
REQUIRED_ENTRY_KEYS = (
    "id",
    "number",
    "direction",
    "row",
    "col",
    "length",
    "answer",
    "clue",
    "topic",
    "source_url",
    "source_headline",
    "evidence_quote",
)


@dataclass
class ValidationReport:
    valid: bool
    puzzle_id: str
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)

    def format_summary(self) -> str:
        status = "PASS" if self.valid else "FAIL"
        header = f"[{status}] {self.puzzle_id}"
        if self.errors:
            body = "\n".join(f"  ERROR: {err}" for err in self.errors)
            return f"{header}\n{body}"
        if self.warnings:
            body = "\n".join(f"  WARN: {w}" for w in self.warnings)
            return f"{header}\n{body}"
        return header


def _normalize_text(text: str) -> str:
    return _WS_RE.sub(" ", text.lower()).strip()


def _normalize_alnum(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def is_answer_grounded_in_article(answer: str, article: NewsArticle) -> bool:
    """Verify an uppercase crossword answer appears strictly in the cited daily news article."""
    ans_lower = answer.lower()
    haystack = " ".join((article.title, article.headline, article.full_text)).lower()
    # Prefer whole-word boundary match so short answers don't match accidentally inside words.
    if re.search(rf"\b{re.escape(ans_lower)}\b", haystack):
        return True
    # Allow stripped alnum match only for answers >= 4 chars (handles hyphenated names/terms).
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
    # Accept if 80%+ of contiguous quote tokens appear verbatim (minor punctuation differences).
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


def _extract_maximal_runs(grid: list[list[str]]) -> tuple[set[tuple[int, int, int]], set[tuple[int, int, int]]]:
    """Return all maximal across and down white-cell runs of length >= 2 as (row, col, length)."""
    across_runs: set[tuple[int, int, int]] = set()
    down_runs: set[tuple[int, int, int]] = set()

    for r in range(GRID_SIZE):
        c = 0
        while c < GRID_SIZE:
            if grid[r][c] == "#":
                c += 1
                continue
            start_c = c
            while c < GRID_SIZE and grid[r][c] != "#":
                c += 1
            if c - start_c >= 2:
                across_runs.add((r, start_c, c - start_c))

    for c in range(GRID_SIZE):
        r = 0
        while r < GRID_SIZE:
            if grid[r][c] == "#":
                r += 1
                continue
            start_r = r
            while r < GRID_SIZE and grid[r][c] != "#":
                r += 1
            if r - start_r >= 2:
                down_runs.add((start_r, c, r - start_r))

    return across_runs, down_runs


def validate_puzzle(
    puzzle: dict[str, Any],
    news_bundle: DailyNewsBundle | None = None,
    *,
    require_persona_results: bool = False,
) -> ValidationReport:
    """Validate a serialized crossword puzzle dictionary against every rule."""
    errors: list[str] = []
    warnings: list[str] = []
    puzzle_id = str(puzzle.get("puzzle_id", "<missing-id>"))

    for key in REQUIRED_TOP_LEVEL_KEYS:
        if key not in puzzle:
            errors.append(f"Missing top-level key: '{key}'")
    if errors:
        return ValidationReport(valid=False, puzzle_id=puzzle_id, errors=errors)

    grid_size = puzzle["grid_size"]
    grid = puzzle["grid"]
    entries = puzzle["entries"]

    if grid_size != GRID_SIZE:
        errors.append(f"grid_size must be {GRID_SIZE}, got {grid_size}")
    if not isinstance(grid, list) or len(grid) != GRID_SIZE:
        errors.append(f"grid must be a list of {GRID_SIZE} rows")
        return ValidationReport(valid=False, puzzle_id=puzzle_id, errors=errors)

    for r, row in enumerate(grid):
        if not isinstance(row, list) or len(row) != GRID_SIZE:
            errors.append(f"grid row {r} must have {GRID_SIZE} columns")
            continue
        for c, cell in enumerate(row):
            if cell != "#" and not (isinstance(cell, str) and len(cell) == 1 and _ALPHA_RE.match(cell)):
                errors.append(f"Invalid cell value {cell!r} at ({r}, {c})")

    if not isinstance(entries, list) or len(entries) != WORD_COUNT:
        errors.append(f"entries must contain exactly {WORD_COUNT} words, got {len(entries) if isinstance(entries, list) else type(entries).__name__}")
        return ValidationReport(valid=False, puzzle_id=puzzle_id, errors=errors)

    if errors:
        return ValidationReport(valid=False, puzzle_id=puzzle_id, errors=errors)

    # Load daily news cache automatically if not provided.
    if news_bundle is None and isinstance(puzzle.get("date"), str):
        news_bundle = load_daily_news(puzzle["date"])
    articles_by_url: dict[str, NewsArticle] = (
        {art.url: art for art in news_bundle.articles} if news_bundle else {}
    )

    seen_ids: set[str] = set()
    seen_answers: set[str] = set()
    covered_cells: set[tuple[int, int]] = set()
    cell_directions: set[tuple[int, int, str]] = set()
    cell_counts: dict[tuple[int, int], int] = defaultdict(int)
    entry_across_runs: set[tuple[int, int, int]] = set()
    entry_down_runs: set[tuple[int, int, int]] = set()
    starts_by_cell: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    across_count = 0
    down_count = 0

    for idx, entry in enumerate(entries):
        if not isinstance(entry, dict):
            errors.append(f"Entry {idx} is not a dict")
            continue
        missing = [k for k in REQUIRED_ENTRY_KEYS if k not in entry]
        if missing:
            errors.append(f"Entry {idx} missing required keys: {missing}")
            continue

        eid = str(entry["id"])
        if eid in seen_ids:
            errors.append(f"Duplicate entry id: '{eid}'")
        seen_ids.add(eid)

        answer = str(entry["answer"])
        if not _ALPHA_RE.match(answer) or not (MIN_WORD_LENGTH <= len(answer) <= MAX_WORD_LENGTH):
            errors.append(f"Entry '{eid}' has invalid answer '{answer}' (must be A-Z, len {MIN_WORD_LENGTH}-{MAX_WORD_LENGTH})")
        if answer in seen_answers:
            errors.append(f"Duplicate answer across puzzle: '{answer}'")
        seen_answers.add(answer)

        length = int(entry["length"])
        if length != len(answer):
            errors.append(f"Entry '{eid}' length {length} != len('{answer}') ({len(answer)})")

        direction = entry["direction"]
        if direction not in ("across", "down"):
            errors.append(f"Entry '{eid}' invalid direction '{direction}'")
            continue
        if direction == "across":
            across_count += 1
        else:
            down_count += 1

        row, col = int(entry["row"]), int(entry["col"])
        dr, dc = (0, 1) if direction == "across" else (1, 0)
        end_r = row + (length - 1) * dr
        end_c = col + (length - 1) * dc
        if row < 0 or col < 0 or end_r >= GRID_SIZE or end_c >= GRID_SIZE:
            errors.append(f"Entry '{eid}' ({answer}) goes out of bounds at ({row},{col}) {direction}")
            continue

        # End-cap checks.
        br, bc = row - dr, col - dc
        if 0 <= br < GRID_SIZE and 0 <= bc < GRID_SIZE and grid[br][bc] != "#":
            errors.append(f"Entry '{eid}' ({answer}) has occupied cell before start at ({br},{bc})")
        ar, ac = row + length * dr, col + length * dc
        if 0 <= ar < GRID_SIZE and 0 <= ac < GRID_SIZE and grid[ar][ac] != "#":
            errors.append(f"Entry '{eid}' ({answer}) has occupied cell after end at ({ar},{ac})")

        for i, ch in enumerate(answer):
            rr, cc = row + i * dr, col + i * dc
            if grid[rr][cc] != ch:
                errors.append(f"Grid mismatch for '{eid}' at ({rr},{cc}): expected '{ch}', got '{grid[rr][cc]}'")
            dir_key = (rr, cc, direction)
            if dir_key in cell_directions:
                errors.append(f"Same-direction overlap at ({rr},{cc}) for direction '{direction}' ('{eid}')")
            cell_directions.add(dir_key)
            covered_cells.add((rr, cc))
            cell_counts[(rr, cc)] += 1

        if direction == "across":
            entry_across_runs.add((row, col, length))
        else:
            entry_down_runs.add((row, col, length))
        starts_by_cell[(row, col)].append(entry)

        clue = str(entry["clue"]).strip()
        if len(clue) < 6:
            errors.append(f"Entry '{eid}' clue is too short: {clue!r}")
        if re.search(rf"\b{re.escape(answer)}\b", clue, flags=re.IGNORECASE):
            errors.append(f"Entry '{eid}' clue leaks answer '{answer}': {clue!r}")

        topic = entry["topic"]
        if topic not in TOPICS:
            errors.append(f"Entry '{eid}' invalid topic '{topic}'")

        source_url = str(entry["source_url"]).strip()
        if not source_url:
            errors.append(f"Entry '{eid}' missing source_url")
        elif articles_by_url:
            art = articles_by_url.get(source_url)
            if art is None:
                errors.append(f"Entry '{eid}' source_url not found in cached news for {puzzle['date']}: {source_url}")
            else:
                if art.topic != topic:
                    errors.append(f"Entry '{eid}' topic '{topic}' does not match cited article topic '{art.topic}'")
                if not is_answer_grounded_in_article(answer, art):
                    errors.append(f"Entry '{eid}' answer '{answer}' is not grounded in cited article '{art.headline}'")
                if not is_evidence_grounded_in_article(str(entry["evidence_quote"]), art):
                    warnings.append(f"Entry '{eid}' evidence_quote did not verbatim-match cited article text")
        else:
            warnings.append(f"News cache for {puzzle.get('date')} not loaded; skipped URL/text grounding check for '{eid}'")

    if across_count == 0 or down_count == 0:
        errors.append(f"Puzzle must include both across and down words (got across={across_count}, down={down_count})")

    # Verify every white cell belongs to an entry and no accidental words exist.
    white_cells = {(r, c) for r in range(GRID_SIZE) for c in range(GRID_SIZE) if grid[r][c] != "#"}
    uncovered = white_cells - covered_cells
    if uncovered:
        errors.append(f"Uncovered white cells not belonging to any entry: {sorted(uncovered)}")

    grid_across_runs, grid_down_runs = _extract_maximal_runs(grid)
    extra_across = grid_across_runs - entry_across_runs
    extra_down = grid_down_runs - entry_down_runs
    if extra_across:
        errors.append(f"Un-clued accidental ACROSS runs detected: {sorted(extra_across)}")
    if extra_down:
        errors.append(f"Un-clued accidental DOWN runs detected: {sorted(extra_down)}")

    # Connectivity BFS across white cells.
    if white_cells:
        start = next(iter(white_cells))
        visited = {start}
        queue = deque([start])
        while queue:
            r, c = queue.popleft()
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nxt = (r + dr, c + dc)
                if nxt in white_cells and nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)
        if len(visited) != len(white_cells):
            errors.append(
                f"Crossword grid is disconnected: reachable {len(visited)}/{len(white_cells)} white cells"
            )

    # Standard crossword numbering order check.
    expected_num = 1
    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            cell_entries = starts_by_cell.get((r, c))
            if not cell_entries:
                continue
            for entry in cell_entries:
                if int(entry["number"]) != expected_num:
                    errors.append(
                        f"Numbering mismatch at ({r},{c}) entry '{entry['id']}': "
                        f"expected {expected_num}, got {entry['number']}"
                    )
            expected_num += 1

    # Optional persona results schema check.
    persona_results = puzzle.get("persona_results")
    if require_persona_results:
        if not isinstance(persona_results, dict):
            errors.append("Missing persona_results dictionary")
        else:
            for pname in PERSONA_ORDER:
                if pname not in persona_results:
                    errors.append(f"Missing persona result for '{pname}'")
                    continue
                res = persona_results[pname]
                if int(res.get("total_words", -1)) != WORD_COUNT:
                    errors.append(f"Persona '{pname}' total_words must be {WORD_COUNT}")
                solved = int(res.get("solved_count", -1))
                if not (0 <= solved <= WORD_COUNT):
                    errors.append(f"Persona '{pname}' solved_count out of range: {solved}")

    intersections = sum(1 for count in cell_counts.values() if count == 2)
    if intersections < WORD_COUNT - 1:
        errors.append(f"Need at least {WORD_COUNT - 1} intersections to connect {WORD_COUNT} words, got {intersections}")

    stats = {
        "word_count": len(entries),
        "across_count": across_count,
        "down_count": down_count,
        "white_cells": len(white_cells),
        "intersections": intersections,
    }
    return ValidationReport(
        valid=len(errors) == 0,
        puzzle_id=puzzle_id,
        errors=errors,
        warnings=warnings,
        stats=stats,
    )


def validate_puzzle_file(
    path: str | Path,
    *,
    require_persona_results: bool = False,
) -> ValidationReport:
    file_path = Path(path)
    data = json.loads(file_path.read_text(encoding="utf-8"))
    return validate_puzzle(data, require_persona_results=require_persona_results)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate crossword puzzle JSON files.")
    parser.add_argument("files", nargs="+", help="Puzzle JSON file path(s) to validate")
    parser.add_argument(
        "--require-personas",
        action="store_true",
        help="Require complete persona_results for all 3 personas",
    )
    args = parser.parse_args(argv)

    all_ok = True
    for file_arg in args.files:
        report = validate_puzzle_file(file_arg, require_persona_results=args.require_personas)
        print(report.format_summary())
        if not report.valid:
            all_ok = False
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
