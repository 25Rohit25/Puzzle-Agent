# Crossword Engine — Self-Improving AI Pipeline

Closed-loop daily news crossword generator built for the **dubdub AI Engineer (Crossword Engine)** assignment.

Two completely decoupled agents operate around a pure deterministic Python CSP solver and a bounded closed-loop policy optimizer:

1. **Self-Improving Creator Agent (`creator_agent.py`)** — Driven solely by `state/creator_policy.json`, uses `gemini-helium` (structured Pydantic `response_schema`) to extract strictly grounded answer–clue pairs from **one day's real news**, verifies every candidate deterministically against the cached article text, builds the 9×9 / 8-word connected crossword via a **pure deterministic CSP solver (`grid_builder.py`, zero LLM calls)**, and calibrates clues per topic difficulty/scaffolding.
2. **Fixed Player Agent (`player_agent.py`)** — Zero memory, never modified across rounds. Uses `gemini-3.8-flash` (`temperature=0`) to solve puzzles independently as three topic-gated personas matching the official `check_puzzle.py` consecutive-miss limits: `sports_fan` (`3`), `entertainment_fan` (`4`), and `current_affairs_fan` (`6`). Target band: **5 or 6 solved words out of 8** per persona.
3. **Closed-Loop Optimizer (`optimizer.py`)** — Reflects on persona scores, miss streaks, and topic solve rates using `gemini-helium`, applies **deterministically clamped bounded diffs** to `state/creator_policy.json`, snapshots `state/policy_round_0.json .. policy_round_5.json`, and records exact before/after diffs and reasoning in `outputs/improvement_log.json`.
4. **Frozen Final Run (`run_all.py`)** — Freezes the learned policy (`frozen=True`, verified by SHA-256 hash before and after every puzzle) and evaluates it on **3 unseen days** (`final-1`, `final-2`, `final-3`), defaulting `final-3` to `2027-01-02`.

---

## Architecture

```mermaid
flowchart LR
    N["news_fetcher.py\n(feedparser + trafilatura)"] --> C_DATA["data/news/YYYY-MM-DD.json"]
    P["state/creator_policy.json\n(Bounded, Versioned)"] --> CR["creator_agent.py\n(gemini-helium)"]
    C_DATA --> CR
    CR -->|"Verified Candidates"| CSP["grid_builder.py\n(Pure Deterministic 9x9 CSP)"]
    CSP -->|"8 Connected Words"| VAL["check_puzzle.py\n(Structure + Grounding)"]
    VAL --> PL["player_agent.py\n(gemini-3.8-flash, temp=0\nZero Memory, Frozen)"]
    C_DATA -->|"Strict Topic-Gated Feed"| PL
    PL -->|"3 Persona Scores\nTarget: [5, 6] / 8"| OPT["optimizer.py\n(gemini-helium Critic)"]
    OPT -->|"Bounded Diffs\n(Rounds 1..5)"| P
    OPT --> LOG["outputs/improvement_log.json"]
    VAL --> OUT["outputs/round-1..5.json\noutputs/final-1..3.json"]
```

### Strict Decoupling Guarantees

- `player_agent.py` never imports `creator_agent.py` or `optimizer.py`, never reads `state/` or `outputs/`, and never receives ground-truth answers, creator hints, or out-of-topic articles in its prompt.
- `grid_builder.py` contains **zero LLM calls** and guarantees a connected 9×9 grid with exactly 8 words, both `across` and `down`, no duplicate answers, no parallel un-clued runs, and standard crossword numbering.
- `optimizer.py` refuses to mutate any policy marked `frozen=True`. `run_all.py` verifies the policy SHA-256 hash before and after each unseen final round (`final-1`, `final-2`, `final-3`).
- `news_fetcher.py` refuses to fabricate news for future dates (`FutureNewsDateError`).

---

## Repository Structure

```text
crossword-engine/
├── config.py            # Persona rules, miss limits, model IDs, target band [5, 6], policy schema
├── news_fetcher.py      # Fetches & caches daily news by date + topic (sports, entertainment, current_affairs, other)
├── grid_builder.py      # PURE DETERMINISTIC Python backtracking/CSP 9x9 crossword solver (NO LLM)
├── creator_agent.py     # LLM candidate extractor + grounding gate + clue refiner driven by creator_policy.json
├── player_agent.py      # Isolated, stateless, topic-gated solver with crossing letters + miss-streak tracking
├── optimizer.py         # Closed-loop critic: computes metrics, mutates creator_policy.json with bounded diffs
├── check_puzzle.py      # Puzzle validator (drop in the official assignment check_puzzle.py as-is if supplied)
├── run_all.py           # Single CLI: 5 training rounds + 3 frozen final rounds + validation sweep
├── state/               # creator_policy.json + policy_round_0.json .. policy_round_5.json
├── data/news/           # Cached real daily news JSON files (YYYY-MM-DD.json)
├── outputs/             # improvement_log.json, round-1..5.json, final-1..3.json
├── tests/               # Deterministic unit & mocked end-to-end tests
├── .env.example         # Environment variable template
└── requirements.txt     # Python dependencies
```

---

## Setup

### 1. Requirements

- Python **3.11+** (tested on Python 3.12)
- A Google Gemini API key with access to `gemini-helium` and `gemini-3.8-flash`

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure `.env`

```bash
cp .env.example .env
# Windows PowerShell: Copy-Item .env.example .env
```

Edit `.env` and set your real API key (never commit `.env`):

```env
GEMINI_API_KEY=your_real_key_here
```

### 4. Official `check_puzzle.py`

`check_puzzle.py` is the **exact verbatim official validator** (standard library only, never altered):
- `grid`: 9 strings of 9 chars matching `[A-Z#]+`
- `words`: 8 entries with IDs like `"1D"`, `"3A"`, 1-indexed `row`/`col`, unique answers (len ≥ 3), `source.published_date == news_date`, and strict stripped-substring clue anti-leak check
- `plays`: one entry per persona with `LIMIT = {"sports_fan": 3, "entertainment_fan": 4, "current_affairs_fan": 6}`, exact `attempts` replay (`""` for pass/blank), `gave_up`, and `words_solved`

---

## Exact Run Commands

### Full Closed-Loop Pipeline (5 training rounds + 3 frozen final rounds)

```bash
python run_all.py
```

Default disjoint dates:
- **Training (`round-1`..`round-5`)**: `2026-12-23`, `2026-12-24`, `2026-12-25`, `2026-12-26`, `2026-12-27`
- **Final unseen (`final-1`..`final-3`)**: `2026-12-29`, `2026-12-30`, `2027-01-02`

> **Note on `2027-01-02`:** Before `2027-01-02` occurs, `news_fetcher.py` intentionally raises `FutureNewsDateError` instead of fabricating news. Run training + currently available final days early with:
> ```bash
> python run_all.py --skip-future-final
> ```
> Then once `2027-01-02` news is published, execute the frozen final sweep without re-training:
> ```bash
> python run_all.py --mode final --final-dates 2026-12-29 2026-12-30 2027-01-02
> ```

### Stage-by-Stage Commands

```bash
# Train only (5 rounds + freeze policy)
python run_all.py --mode train

# Custom dates (must be 5 distinct train dates and 3 disjoint unseen final dates)
python run_all.py --train-dates 2026-12-21 2026-12-22 2026-12-23 2026-12-24 2026-12-25 \
                  --final-dates 2026-12-28 2026-12-29 2026-12-30

# Fetch & cache one day of real news standalone
python news_fetcher.py 2026-12-27

# Validate generated puzzles with the verbatim official validator
python check_puzzle.py outputs/round-1.json outputs/final-1.json
python run_all.py --mode validate-only

# Run deterministic unit & mocked end-to-end test suite (zero API cost)
python -m pytest -v
```

---

## Bounded Policy Mutation Limits

Every round update applied by `optimizer.py` is clamped deterministically in Python:

| Parameter | Range | Max Δ / Round |
| --- | --- | --- |
| `difficulty_by_topic[t]` | `[1.0, 5.0]` | `±0.75` |
| `clue_scaffolding_by_topic[t]` | `[0.0, 1.0]` | `±0.25` |
| `topic_quotas[t]` (sum always = `8`) | `[0, 4]` | `±1` |
| `max_obscure_proper_nouns` | `[0, 8]` | `±1` |
| `target_word_length_min` / `max` | `[3, 5]` / `[5, 9]` | `±1` |
| `min_intersections` | `[7, 12]` | `±1` |

When all three personas land in `[5, 6]`, the optimizer can emit `should_hold=True` to stabilize the converged policy before freezing for `final-1..3`.

---

## Current Status

- Full codebase, strict CSP solver, validator, decoupled Player, grounded Creator, bounded Optimizer, CLI orchestrator, and unit tests are implemented and verified locally.
- Live Gemini execution (`round-1..5`, `final-1..3`, and `improvement_log.json`) requires configuring `GEMINI_API_KEY` in `.env` and running `python run_all.py` (with `2027-01-02` fetched once published).
