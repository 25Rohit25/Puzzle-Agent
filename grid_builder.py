"""Pure deterministic 9x9 crossword CSP / backtracking solver (zero LLM calls)."""

from __future__ import annotations

import math
import random
import re
import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, Field

from config import (
    GRID_SIZE,
    MAX_WORD_LENGTH,
    MIN_WORD_LENGTH,
    TOPICS,
    WORD_COUNT,
    CreatorPolicy,
    Topic,
)

Direction = Literal["across", "down"]
_ALPHA_RE = re.compile(r"^[A-Z]+$")
_COMMON_CROSS_LETTERS = set("ETAOINSRHLDCU")


class CrosswordCandidate(BaseModel):
    """Verified, news-grounded crossword candidate passed into the deterministic CSP solver."""

    answer: str
    clue: str
    topic: Topic
    source_title: str = ""
    source_url: str
    source_headline: str
    published_date: str = ""
    evidence_quote: str
    difficulty: float = Field(ge=1.0, le=5.0, default=3.0)
    is_obscure_proper_noun: bool = False
    clue_style: str = "definition"


@dataclass(frozen=True)
class PlacedWord:
    candidate: CrosswordCandidate
    row: int
    col: int
    direction: Direction
    number: int = 0

    @property
    def answer(self) -> str:
        return self.candidate.answer

    @property
    def dr(self) -> int:
        return 0 if self.direction == "across" else 1

    @property
    def dc(self) -> int:
        return 1 if self.direction == "across" else 0

    def cells(self) -> list[tuple[int, int, str]]:
        return [
            (self.row + i * self.dr, self.col + i * self.dc, ch)
            for i, ch in enumerate(self.answer)
        ]


@dataclass
class GridBuildResult:
    """Output of the deterministic CSP solver."""

    grid: list[str]
    entries: list[dict[str, Any]]
    intersection_count: int
    cross_topic_intersections: int
    topic_counts: dict[str, int]
    score: float
    nodes_explored: int
    pass_used: str
    bounding_box: tuple[int, int, int, int]


def normalize_answer(raw: str) -> str:
    """Uppercase and strip non-alpha only for checking; caller validates original purity."""
    return raw.strip().upper()


def _sanitize_candidates(candidates: list[CrosswordCandidate]) -> list[CrosswordCandidate]:
    seen: set[str] = set()
    clean: list[CrosswordCandidate] = []
    for cand in candidates:
        ans = normalize_answer(cand.answer)
        if not _ALPHA_RE.match(ans):
            continue
        if not (MIN_WORD_LENGTH <= len(ans) <= MAX_WORD_LENGTH):
            continue
        if ans in seen:
            continue
        if not cand.clue.strip():
            continue
        seen.add(ans)
        clean.append(cand.model_copy(update={"answer": ans, "clue": cand.clue.strip()}))
    return clean


def _word_cross_potential(word: str, letter_freq: Counter[str]) -> float:
    unique_letters = set(word)
    freq_score = sum(letter_freq.get(ch, 0) for ch in unique_letters)
    common_bonus = sum(1.5 for ch in unique_letters if ch in _COMMON_CROSS_LETTERS)
    return freq_score + common_bonus + 0.3 * len(word)


class _BoardState:
    """Mutable 9x9 board supporting O(L) legal placement checks and clean backtracking undo."""

    def __init__(self, size: int = GRID_SIZE) -> None:
        self.size = size
        self.grid: list[list[str]] = [["#" for _ in range(size)] for _ in range(size)]
        self.across_mask: list[list[bool]] = [[False for _ in range(size)] for _ in range(size)]
        self.down_mask: list[list[bool]] = [[False for _ in range(size)] for _ in range(size)]
        self.placed: list[PlacedWord] = []
        self.used_answers: set[str] = set()
        self.topic_counts: Counter[str] = Counter()

    def can_place(
        self,
        answer: str,
        row: int,
        col: int,
        direction: Direction,
        require_intersection: bool,
    ) -> int:
        """Return intersection count if legal, or -1 if placement violates crossword CSP rules."""
        length = len(answer)
        dr = 0 if direction == "across" else 1
        dc = 1 if direction == "across" else 0
        end_r = row + (length - 1) * dr
        end_c = col + (length - 1) * dc
        if row < 0 or col < 0 or end_r >= self.size or end_c >= self.size:
            return -1

        # End-caps must be empty or out-of-bounds so words never merge into longer runs.
        before_r, before_c = row - dr, col - dc
        if 0 <= before_r < self.size and 0 <= before_c < self.size:
            if self.grid[before_r][before_c] != "#":
                return -1
        after_r, after_c = row + length * dr, col + length * dc
        if 0 <= after_r < self.size and 0 <= after_c < self.size:
            if self.grid[after_r][after_c] != "#":
                return -1

        same_dir_mask = self.across_mask if direction == "across" else self.down_mask
        intersections = 0

        for i, ch in enumerate(answer):
            rr = row + i * dr
            cc = col + i * dc
            existing = self.grid[rr][cc]
            if existing != "#":
                if existing != ch or same_dir_mask[rr][cc]:
                    return -1
                intersections += 1
            else:
                # Forbid parallel adjacency: perpendicular neighbors of a newly filled cell
                # must stay empty, preventing accidental un-clued 2+ letter runs.
                p1_r, p1_c = rr - dc, cc - dr
                p2_r, p2_c = rr + dc, cc + dr
                if 0 <= p1_r < self.size and 0 <= p1_c < self.size and self.grid[p1_r][p1_c] != "#":
                    return -1
                if 0 <= p2_r < self.size and 0 <= p2_c < self.size and self.grid[p2_r][p2_c] != "#":
                    return -1

        if require_intersection and intersections == 0:
            return -1
        return intersections

    def place(self, cand: CrosswordCandidate, row: int, col: int, direction: Direction) -> list[tuple[int, int, bool]]:
        dr = 0 if direction == "across" else 1
        dc = 1 if direction == "across" else 0
        same_dir_mask = self.across_mask if direction == "across" else self.down_mask
        changes: list[tuple[int, int, bool]] = []

        for i, ch in enumerate(cand.answer):
            rr = row + i * dr
            cc = col + i * dc
            was_empty = self.grid[rr][cc] == "#"
            self.grid[rr][cc] = ch
            same_dir_mask[rr][cc] = True
            changes.append((rr, cc, was_empty))

        self.placed.append(PlacedWord(candidate=cand, row=row, col=col, direction=direction))
        self.used_answers.add(cand.answer)
        self.topic_counts[cand.topic] += 1
        return changes

    def undo(self, direction: Direction, changes: list[tuple[int, int, bool]]) -> None:
        placed = self.placed.pop()
        self.used_answers.remove(placed.answer)
        self.topic_counts[placed.candidate.topic] -= 1
        same_dir_mask = self.across_mask if direction == "across" else self.down_mask
        for rr, cc, was_empty in changes:
            same_dir_mask[rr][cc] = False
            if was_empty:
                self.grid[rr][cc] = "#"

    def find_legal_placements(self, answer: str) -> list[tuple[int, int, Direction, int]]:
        """Enumerate all legal intersecting placements using occupied cells for fast pruning."""
        length = len(answer)
        seen: set[tuple[int, int, Direction]] = set()
        results: list[tuple[int, int, Direction, int]] = []

        # Collect distinct letters and their indices in answer.
        indices_by_char: dict[str, list[int]] = defaultdict(list)
        for idx, ch in enumerate(answer):
            indices_by_char[ch].append(idx)

        for r in range(self.size):
            for c in range(self.size):
                cell_ch = self.grid[r][c]
                if cell_ch == "#" or cell_ch not in indices_by_char:
                    continue
                can_cross_across = not self.across_mask[r][c]
                can_cross_down = not self.down_mask[r][c]
                for idx in indices_by_char[cell_ch]:
                    if can_cross_across:
                        sc = c - idx
                        if 0 <= sc and sc + length <= self.size:
                            key = (r, sc, "across")
                            if key not in seen:
                                seen.add(key)
                                inter = self.can_place(answer, r, sc, "across", True)
                                if inter > 0:
                                    results.append((r, sc, "across", inter))
                    if can_cross_down:
                        sr = r - idx
                        if 0 <= sr and sr + length <= self.size:
                            key = (sr, c, "down")
                            if key not in seen:
                                seen.add(key)
                                inter = self.can_place(answer, sr, c, "down", True)
                                if inter > 0:
                                    results.append((sr, c, "down", inter))

        return results


def _count_intersections_and_bridges(placed: list[PlacedWord]) -> tuple[int, int]:
    cell_owners: dict[tuple[int, int], list[PlacedWord]] = defaultdict(list)
    for entry in placed:
        for r, c, _ in entry.cells():
            cell_owners[(r, c)].append(entry)
    total = 0
    cross_topic = 0
    for owners in cell_owners.values():
        if len(owners) == 2:
            total += 1
            if owners[0].candidate.topic != owners[1].candidate.topic:
                cross_topic += 1
    return total, cross_topic


def _is_connected(placed: list[PlacedWord]) -> bool:
    if not placed:
        return False
    occupied: set[tuple[int, int]] = set()
    for entry in placed:
        for r, c, _ in entry.cells():
            occupied.add((r, c))
    start = next(iter(occupied))
    visited = {start}
    queue = deque([start])
    while queue:
        r, c = queue.popleft()
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nxt = (r + dr, c + dc)
            if nxt in occupied and nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)
    return len(visited) == len(occupied)


def _bounding_box(placed: list[PlacedWord]) -> tuple[int, int, int, int]:
    rows = [r for e in placed for r, _, _ in e.cells()]
    cols = [c for e in placed for _, c, _ in e.cells()]
    return (min(rows), min(cols), max(rows), max(cols))


def center_placed_words(
    placed: list[PlacedWord],
    size: int = GRID_SIZE,
) -> tuple[list[PlacedWord], tuple[int, int, int, int]]:
    """Shift a connected placed word set to center its bounding box inside the size x size grid."""
    if not placed:
        return [], (0, 0, 0, 0)
    min_r, min_c, max_r, max_c = _bounding_box(placed)
    height = max_r - min_r + 1
    width = max_c - min_c + 1
    target_r = max(0, (size - height) // 2)
    target_c = max(0, (size - width) // 2)
    dr = target_r - min_r
    dc = target_c - min_c
    centered = [
        PlacedWord(candidate=p.candidate, row=p.row + dr, col=p.col + dc, direction=p.direction)
        for p in placed
    ]
    return centered, _bounding_box(centered)


def _score_solution(
    placed: list[PlacedWord],
    policy: CreatorPolicy,
) -> tuple[float, int, int, tuple[int, int, int, int]]:
    total_inter, cross_topic_inter = _count_intersections_and_bridges(placed)
    topic_counts = Counter(e.candidate.topic for e in placed)
    across_count = sum(1 for e in placed if e.direction == "across")
    down_count = len(placed) - across_count
    obscure_count = sum(1 for e in placed if e.candidate.is_obscure_proper_noun)
    bbox = _bounding_box(placed)
    height = bbox[2] - bbox[0] + 1
    width = bbox[3] - bbox[1] + 1

    score = 0.0
    # Topic quota adherence is primary so policy mutations actually change puzzle composition.
    for topic in TOPICS:
        diff = abs(topic_counts.get(topic, 0) - policy.topic_quotas[topic])
        if diff == 0:
            score += 25.0
        else:
            score -= 18.0 * diff

    # Sweet spot is 7-8 crossings: enough bridges for crossing deduction without turning
    # the board into a 10-crossing 8/8/8 giveaway (observed on final-2 in damped_v2).
    score += min(total_inter, 8) * 4.0
    if total_inter > 8:
        score -= (total_inter - 8) * 6.0
    if policy.prefer_cross_topic_bridges:
        score += min(cross_topic_inter, 7) * 7.5
    else:
        score += cross_topic_inter * 1.5

    # Protect the most fragile persona (sports_fan, limit 3): reward layouts where sports
    # words directly bridge into multiple non-sports words (and especially 'other' clues),
    # giving sports_fan immediate crossing letters instead of blind out-of-domain streaks.
    cell_owners: dict[tuple[int, int], list[PlacedWord]] = defaultdict(list)
    for entry in placed:
        for r, c, _ in entry.cells():
            cell_owners[(r, c)].append(entry)
    sports_cross_topics: set[str] = set()
    sports_other_bridge = False
    for owners in cell_owners.values():
        if len(owners) == 2:
            t0, t1 = owners[0].candidate.topic, owners[1].candidate.topic
            if (t0 == "sports" and t1 != "sports") or (t1 == "sports" and t0 != "sports"):
                other_topic = t1 if t0 == "sports" else t0
                score += 4.5
                sports_cross_topics.add(other_topic)
                if other_topic == "other":
                    sports_other_bridge = True
    score += 3.0 * len(sports_cross_topics)
    if sports_other_bridge:
        score += 5.0

    # Reward balanced across/down counts.
    score += max(0.0, 12.0 - 4.0 * abs(across_count - down_count))

    # Obscure proper noun cap.
    if obscure_count > policy.max_obscure_proper_nouns:
        score -= 10.0 * (obscure_count - policy.max_obscure_proper_nouns)

    # Word length preference.
    for entry in placed:
        ln = len(entry.answer)
        if ln < policy.target_word_length_min:
            score -= 3.0 * (policy.target_word_length_min - ln)
        elif ln > policy.target_word_length_max:
            score -= 3.0 * (ln - policy.target_word_length_max)

    # Compactness bonus (tight centered layout).
    area = height * width
    score += max(0.0, 10.0 - 0.15 * area)

    return round(score, 3), total_inter, cross_topic_inter, bbox


def _assign_standard_numbering(placed: list[PlacedWord]) -> list[dict[str, Any]]:
    """Assign standard crossword clue numbers matching official check_puzzle.py schema."""
    starts: dict[tuple[int, int], list[PlacedWord]] = defaultdict(list)
    for entry in placed:
        starts[(entry.row, entry.col)].append(entry)

    numbered_entries: list[dict[str, Any]] = []
    next_number = 1
    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            cell_entries = starts.get((r, c))
            if not cell_entries:
                continue
            num = next_number
            next_number += 1
            for entry in sorted(cell_entries, key=lambda e: 0 if e.direction == "across" else 1):
                cand = entry.candidate
                numbered_entries.append(
                    {
                        "id": f"{num}{entry.direction[0].upper()}",
                        "number": num,
                        "direction": entry.direction,
                        "row": entry.row + 1,  # 1-indexed per official check_puzzle.py
                        "col": entry.col + 1,  # 1-indexed per official check_puzzle.py
                        "length": len(entry.answer),
                        "answer": entry.answer,
                        "clue": cand.clue,
                        "topic": cand.topic,
                        "source": {
                            "title": cand.source_title or cand.source_headline,
                            "url": cand.source_url,
                            "published_date": cand.published_date,
                        },
                        "source_headline": cand.source_headline,
                        "evidence_quote": cand.evidence_quote,
                        "difficulty": cand.difficulty,
                        "clue_style": cand.clue_style,
                        "is_obscure_proper_noun": cand.is_obscure_proper_noun,
                    }
                )

    numbered_entries.sort(key=lambda e: (e["number"], 0 if e["direction"] == "across" else 1))
    return numbered_entries


def _build_grid_matrix(placed: list[PlacedWord]) -> list[str]:
    grid = [["#" for _ in range(GRID_SIZE)] for _ in range(GRID_SIZE)]
    for entry in placed:
        for r, c, ch in entry.cells():
            grid[r][c] = ch
    return ["".join(row) for row in grid]


def _run_csp_pass(
    candidates: list[CrosswordCandidate],
    policy: CreatorPolicy,
    rng: random.Random,
    *,
    quota_slack: int,
    min_intersections: int,
    strict_obscure: bool,
    time_budget_s: float,
    node_budget: int,
    target_solutions: int,
    pass_name: str,
) -> tuple[GridBuildResult | None, int]:
    """Run bounded DFS/backtracking CSP search over legal 8-word intersecting layouts."""
    start_time = time.monotonic()
    nodes = 0
    best_result: GridBuildResult | None = None
    solutions_found = 0

    letter_freq = Counter(ch for c in candidates for ch in set(c.answer))
    ranked_pool = sorted(
        candidates,
        key=lambda c: (
            _word_cross_potential(c.answer, letter_freq)
            + (1.5 if policy.target_word_length_min <= len(c.answer) <= policy.target_word_length_max else -2.0)
            + rng.uniform(-0.5, 0.5)
        ),
        reverse=True,
    )

    max_quota_per_topic: dict[str, int] = {
        t: min(WORD_COUNT, policy.topic_quotas[t] + quota_slack) for t in TOPICS
    }
    min_quota_per_topic: dict[str, int] = {
        t: max(0, policy.topic_quotas[t] - quota_slack) for t in TOPICS
    }

    def _remaining_quota_feasible(state: _BoardState, remaining_slots: int) -> bool:
        needed = sum(
            max(0, min_quota_per_topic[t] - state.topic_counts[t]) for t in TOPICS
        )
        return needed <= remaining_slots

    def _dfs(state: _BoardState) -> None:
        nonlocal nodes, best_result, solutions_found
        if nodes >= node_budget or (time.monotonic() - start_time) >= time_budget_s:
            return
        if solutions_found >= target_solutions:
            return

        depth = len(state.placed)
        if depth == WORD_COUNT:
            across_cnt = sum(1 for e in state.placed if e.direction == "across")
            down_cnt = WORD_COUNT - across_cnt
            if across_cnt == 0 or down_cnt == 0:
                return
            for t in TOPICS:
                if not (min_quota_per_topic[t] <= state.topic_counts[t] <= max_quota_per_topic[t]):
                    return
            if not _is_connected(state.placed):
                return
            score, total_inter, cross_inter, bbox = _score_solution(state.placed, policy)
            if total_inter < min_intersections:
                return
            solutions_found += 1
            if best_result is None or score > best_result.score:
                centered_placed, centered_bbox = center_placed_words(state.placed, GRID_SIZE)
                best_result = GridBuildResult(
                    grid=_build_grid_matrix(centered_placed),
                    entries=_assign_standard_numbering(centered_placed),
                    intersection_count=total_inter,
                    cross_topic_intersections=cross_inter,
                    topic_counts={t: int(state.topic_counts[t]) for t in TOPICS},
                    score=score,
                    nodes_explored=nodes,
                    pass_used=pass_name,
                    bounding_box=centered_bbox,
                )
            return

        nodes += 1
        remaining_slots = WORD_COUNT - depth
        if not _remaining_quota_feasible(state, remaining_slots):
            return

        current_obscure = sum(1 for e in state.placed if e.candidate.is_obscure_proper_noun)
        deficits = {
            t: max(0, min_quota_per_topic[t] - state.topic_counts[t]) for t in TOPICS
        }
        must_pick_deficit = sum(deficits.values()) == remaining_slots

        # Gather candidate words paired with their legal intersecting placements.
        move_options: list[tuple[float, CrosswordCandidate, int, int, Direction]] = []
        across_cnt = sum(1 for e in state.placed if e.direction == "across")
        down_cnt = depth - across_cnt

        for cand in ranked_pool:
            if cand.answer in state.used_answers:
                continue
            if state.topic_counts[cand.topic] >= max_quota_per_topic[cand.topic]:
                continue
            if must_pick_deficit and deficits[cand.topic] == 0:
                continue
            if strict_obscure and cand.is_obscure_proper_noun and current_obscure >= policy.max_obscure_proper_nouns:
                continue

            placements = state.find_legal_placements(cand.answer)
            if not placements:
                continue

            for r, c, direction, inter_cnt in placements:
                # Forward-check: ensure we don't starve the minority direction.
                new_across = across_cnt + (1 if direction == "across" else 0)
                new_down = down_cnt + (1 if direction == "down" else 0)
                if depth == WORD_COUNT - 1 and (new_across == 0 or new_down == 0):
                    continue

                heuristic = (
                    inter_cnt * 12.0
                    + (8.0 if state.topic_counts[cand.topic] < policy.topic_quotas[cand.topic] else 0.0)
                    + (3.0 if (direction == "across" and across_cnt <= down_cnt) or (direction == "down" and down_cnt <= across_cnt) else 0.0)
                    + _word_cross_potential(cand.answer, letter_freq) * 0.25
                    + rng.uniform(-1.0, 1.0)
                )
                move_options.append((heuristic, cand, r, c, direction))

        if not move_options:
            return

        # Branch factor cap keeps deep CSP search responsive while preserving diversity.
        move_options.sort(key=lambda item: item[0], reverse=True)
        branch_limit = 14 if depth <= 2 else (10 if depth <= 5 else 8)
        for _, cand, r, c, direction in move_options[:branch_limit]:
            changes = state.place(cand, r, c, direction)
            _dfs(state)
            state.undo(direction, changes)
            if nodes >= node_budget or (time.monotonic() - start_time) >= time_budget_s:
                return
            if solutions_found >= target_solutions:
                return

    # Try diverse centered anchor words across the first row/column bands.
    anchor_pool = ranked_pool[: min(16, len(ranked_pool))]
    anchor_coords = (
        (4, 1, "across"),
        (3, 2, "across"),
        (5, 1, "across"),
        (1, 4, "down"),
        (2, 3, "down"),
    )

    for anchor in anchor_pool:
        if nodes >= node_budget or (time.monotonic() - start_time) >= time_budget_s:
            break
        if solutions_found >= target_solutions:
            break
        if max_quota_per_topic[anchor.topic] <= 0:
            continue
        if strict_obscure and anchor.is_obscure_proper_noun and policy.max_obscure_proper_nouns <= 0:
            continue

        for row, col, direction in anchor_coords:
            # Re-center anchor cleanly inside the 9x9 grid.
            if direction == "across":
                start_r = row
                start_c = max(0, min(GRID_SIZE - len(anchor.answer), (GRID_SIZE - len(anchor.answer)) // 2))
            else:
                start_r = max(0, min(GRID_SIZE - len(anchor.answer), (GRID_SIZE - len(anchor.answer)) // 2))
                start_c = col
            state = _BoardState(GRID_SIZE)
            if state.can_place(anchor.answer, start_r, start_c, direction, False) < 0:
                continue
            changes = state.place(anchor, start_r, start_c, direction)
            _dfs(state)
            state.undo(direction, changes)
            if best_result is not None and solutions_found >= target_solutions:
                break

    return best_result, nodes


def build_crossword_grid(
    candidates: list[CrosswordCandidate],
    policy: CreatorPolicy,
    *,
    seed: int = 42,
    total_time_budget_s: float = 8.0,
) -> GridBuildResult:
    """Solve a valid connected 9x9, 8-word crossword purely deterministically."""
    clean = _sanitize_candidates(candidates)
    if len(clean) < WORD_COUNT:
        raise ValueError(
            f"Need at least {WORD_COUNT} valid unique candidates (3-9 alpha chars), got {len(clean)}."
        )

    rng = random.Random(seed)
    total_nodes = 0
    best_overall: GridBuildResult | None = None

    # Progressive fallback schedule: strict policy adherence first, relaxing only if infeasible.
    passes = [
        ("strict_policy", 0, policy.min_intersections, True, total_time_budget_s * 0.38, 18000, 12),
        ("relaxed_intersections", 0, WORD_COUNT - 1, True, total_time_budget_s * 0.22, 12000, 10),
        ("relaxed_quota_1", 1, WORD_COUNT - 1, False, total_time_budget_s * 0.22, 12000, 10),
        ("open_valid_8word", WORD_COUNT, WORD_COUNT - 1, False, total_time_budget_s * 0.18, 12000, 8),
    ]

    for pass_name, quota_slack, min_inter, strict_obs, budget_s, node_cap, target_sols in passes:
        result, nodes = _run_csp_pass(
            clean,
            policy,
            rng,
            quota_slack=quota_slack,
            min_intersections=min_inter,
            strict_obscure=strict_obs,
            time_budget_s=max(0.5, budget_s),
            node_budget=node_cap,
            target_solutions=target_sols,
            pass_name=pass_name,
        )
        total_nodes += nodes
        if result is not None:
            if best_overall is None or result.score > best_overall.score:
                best_overall = result
            # Stop early on strict match once we explored a solid batch of candidates.
            if pass_name == "strict_policy" and result.intersection_count >= policy.min_intersections:
                best_overall.nodes_explored = total_nodes
                return best_overall

    if best_overall is None:
        raise RuntimeError(
            f"Deterministic CSP solver could not place {WORD_COUNT} connected words in a "
            f"{GRID_SIZE}x{GRID_SIZE} grid from {len(clean)} candidates after {total_nodes} nodes."
        )

    best_overall.nodes_explored = total_nodes
    return best_overall


def render_ascii_grid(grid: list[str] | list[list[str]], masked: bool = False) -> str:
    """Render a 9x9 crossword grid as readable ASCII art."""
    lines: list[str] = []
    for row in grid:
        chars = ["#" if cell == "#" else ("." if masked else cell) for cell in row]
        lines.append(" ".join(chars))
    return "\n".join(lines)


def mask_grid(grid: list[str] | list[list[str]]) -> list[str]:
    """Return a player-facing grid mask replacing all solution letters with '_'."""
    return ["".join("#" if cell == "#" else "_" for cell in row) for row in grid]


def compute_crossing_count(entries: list[dict[str, Any]]) -> int:
    """Compute exact count of intersection cells shared by two placed entries (1-indexed entries)."""
    cell_counts: Counter[tuple[int, int]] = Counter()
    for entry in entries:
        dr = 0 if entry["direction"] == "across" else 1
        dc = 1 if entry["direction"] == "across" else 0
        length = int(entry.get("length", len(entry["answer"])))
        for i in range(length):
            cell_counts[(int(entry["row"]) - 1 + i * dr, int(entry["col"]) - 1 + i * dc)] += 1
    return sum(1 for count in cell_counts.values() if count == 2)


def validate_word_overlap_invariant(entries: list[dict[str, Any]]) -> bool:
    """Quick helper verifying no two placed entries overlap in the same direction."""
    seen: set[tuple[int, int, str]] = set()
    for entry in entries:
        dr = 0 if entry["direction"] == "across" else 1
        dc = 1 if entry["direction"] == "across" else 0
        for i in range(len(entry["answer"])):
            key = (entry["row"] - 1 + i * dr, entry["col"] - 1 + i * dc, entry["direction"])
            if key in seen:
                return False
            seen.add(key)
    return True
