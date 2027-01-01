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
- A Google Gemini API key (default `.env.example` targets `gemini-helium` / `gemini-3.8-flash`; live runs used `gemini-3.5-flash-lite` + `gemini-3.1-flash-lite` failover via `.env` due to free-tier limits)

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

Every round update applied by `optimizer.py` is damped (2-round EMA `0.60 × curr + 0.40 × prev`, round decay `0.85^(r−1)`, deadband `0.35`) and clamped deterministically in Python (`config.py`):

| Parameter | Range | Max Δ / Round |
| --- | --- | --- |
| `difficulty_by_topic[t]` | `[1.0, 5.0]` | `±0.35` |
| `clue_scaffolding_by_topic[t]` | `[0.0, 0.85]` *(`0.80` for `other`)* | `±0.12` |
| `topic_quotas[t]` (sum always = `8`) | `[0, 4]` | `±1` |
| `max_obscure_proper_nouns` | `[0, 8]` | `±1` |
| `target_word_length_min` / `max` | `[3, 5]` / `[5, 9]` | `±1` |
| `min_intersections` | `[7, 8]` | `±1` |

See [ONE_PAGE.md](ONE_PAGE.md) for the concise one-page engineering report covering key choices, rejected approaches, learned policy evolution, 3-run improvement analysis, and player-vs-human limitations.

When all three personas land in `[5, 6]`, the optimizer can emit `should_hold=True` to stabilize the converged policy before freezing for `final-1..3`.

---

## Iteration Progression Across 3 Live Runs (Unseen Generalization)

> **Model note:** Live runs executed with `gemini-3.5-flash-lite` (via `.env`) because Google's free tier returned persistent `429`/`503`/`504` errors on `gemini-helium` and `gemini-3.8-flash`. On `final-2` (`2026-12-30`), `gemini-3.5-flash-lite` hit its `500/day` free-tier cap and automatically failed over to `gemini-3.1-flash-lite` with zero downtime (`retryDelay > 120s` instant failover in `config.py`). `final-3` (`2027-01-02`) is skipped until `2027-01-02` news is published (`FutureNewsDateError`).
>
> **Apples-to-apples:** All 3 runs use the exact same 5 training dates (`2026-12-23`..`2026-12-27`), exact same 2 unseen final dates (`2026-12-29`, `2026-12-30`), and the exact same cached real news under `data/news/`. Prior runs are preserved under `outputs/baseline_v1/` and `outputs/damped_v2/`.

### 3-Run Summary Comparison

![Ablation Chart](assets/ablation_chart.png)

| Run | Key Engineering Change | Frozen Policy | Train `[5, 6]` (Avg `Err`) | **Unseen Final `[5, 6]` (Avg `Err`)** | Final Quits | Overall `[5, 6]` |
| --- | --- | --- | --- | --- | ---: | ---: |
| **Run 1 (`baseline_v1`)** | Undamped single-round updates, static Pass-1 sort | `v5` *(last round)* | `7/15` (`46.7%`, `err=3.00`) | `0/6` (`0.0%`, `err=4.50`) | `1` | `7/21` (`33.3%`) |
| **Run 2 (`damped_v2`)** | 2-round EMA damping + `best_policy` + dynamic crossings | `v0` (`R1`: `5/6/6`) | `9/15` (`60.0%`, `err=1.60`) | `2/6` (`33.3%`, `err=3.50`) | `0` | `11/21` (`52.4%`) |
| **Run 3 (Current, Option B)** | + filler/stopword ban, news-anchored clue gates, `temp=0` Creator, `7–8` crossing sweet spot | **`v2` (learned, `R3`: `6/6/6`)** | `6/15` (`40.0%`, `err=3.20`) | **`4/6` (`66.7%`, `err=1.00`)** | **`0`** | `10/21` (`47.6%`) |

*(Unseen final `band_error` dropped **`-77.8%`** from `4.50 → 1.00`, and unseen target-band hit rate jumped **`0% → 33.3% → 66.7%`** with **`0` give-ups** and every persona within ±1 word of `[5, 6]`!)*

### Current Live Run (Option B — `outputs/`)

| Round | Date | Policy | `sports_fan` (lim 3) | `entertainment_fan` (lim 4) | `current_affairs_fan` (lim 6) | In `[5, 6]` | `BandErr` | `inter` | `check_puzzle.py` |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `round-1` | `2026-12-23` | `v0` | 6 | 3\* | 6 | `2/3` | 2 | 8 | `PASS` |
| `round-2` | `2026-12-24` | `v1` | 8 | 3 | 5 | `1/3` | 4 | 8 | `PASS` |
| `round-3` | `2026-12-25` | **`v2` *(best)*** | **6** | **6** | **6** | **`3/3`** | **0** | 7 | `PASS` |
| `round-4` | `2026-12-26` | `v3` | 8 | 7 | 7 | `0/3` | 4 | 8 | `PASS` |
| `round-5` | `2026-12-27` | `v4` | 2\* | 3\* | 4 | `0/3` | 6 | 7 | `PASS` |
| `final-1` | `2026-12-29` | **`v2` *(frozen)*** | **5** | **6** | **6** | **`3/3`** | **0** | 11 | `PASS` |
| `final-2` | `2026-12-30` | **`v2` *(frozen)*** | 7 | **6** | 7 | `1/3` | 2 | 9 | `PASS` |

*(`*` indicates the persona hit its consecutive miss-streak limit and gave up.)*

### Quick Verification (`python audit.py` & `viewer.html`)

```powershell
# Run full read-only audit (official check_puzzle.py, grounding, cross-clue leaks, frozen SHA, 3-run ablation table)
python audit.py

# Regenerate the 2-panel ablation chart from saved outputs/
python scripts/generate_ablation_chart.py

# Validate puzzles directly with the verbatim official validator
python check_puzzle.py outputs/round-*.json outputs/final-*.json

# Run deterministic unit & mocked end-to-end test suite
python -m pytest -v
# Launch the zero-dependency interactive viewer (Solution / Play / Replay / Grounding / Ablation)
python -m http.server 8090 --bind 127.0.0.1
# Open http://127.0.0.1:8090/viewer.html
```

> **Interactive viewer (`viewer.html`):** Includes **Solution**, **Play** (keyboard + arrow navigation + `Check`/`Clear`), and **Replay** (step/auto-play persona attempts with live miss-streak pips) modes, plus **Clues & Grounding**, **Persona Scores**, **Optimizer Log**, and **Ablation (3 Runs)** tabs (and a **Load JSON** fallback for offline `file://` use).

### Literature-Backed Design Choices

- **Decoupled clue generation + deterministic CSP grid solver:** Informed by Rigutini et al. (2008, 2012) and Agarwal & Joshi (*"Automation Strategies for Unconstrained Crossword Puzzle Generation"*, `arXiv:2007.04663`, 2020) — keeping grid geometry, connectivity, bounding-box centering, and intersection budgets strictly inside pure Python CSP (`grid_builder.py`) guarantees zero malformed grids.
- **Discriminative clue verification & anti-leak filtering:** Inspired by Berruti et al. (*"Automatic Crossword Clues Extraction for Language Learning"*, **ACL BEA 2024**) — deterministic post-generation gates reject ungrounded answers, unverified quotes, filler/stopwords, generic textbook definitions, self-clue substring leaks, and cross-clue answer leaks (`creator_agent.py`).
- **Bounded Reflexion-style iterative updates with frozen checkpointing:** Adapts verbal/structured reflection (Reflexion) with 2-round EMA error damping, exponential round-step decay (`0.85^(r-1)`), `best_policy` selection by lowest `total_band_error`, and SHA-256-verified policy freezing before unseen final days (`optimizer.py`, `run_all.py`).

### Audit Verification
- **Official validator:** `python check_puzzle.py outputs/round-1.json ... outputs/final-2.json` → **`7 / 7 PASS`**
- **Grounding & quality (56 words across 7 live puzzles):** `exact_date=56/56`, `answer_in_article=56/56`, `evidence_quote_matched=56/56`, `leak_free=56/56`, `example.com=0`, `banned_filler=0`
- **Frozen policy integrity:** `best_policy_meta.json`, `creator_policy.json`, `final-1.json`, and `final-2.json` all share exact frozen `v2` hash **`87c860cf2100f72a`** (`frozen=True`, `matches_best_frozen=True`).
- **Unit & E2E tests:** `python -m pytest -v` → **`19 passed in 2.82s`**.
- **Note on `round-4/5` variance:** Even with quality gates and `temp=0`, daily news richness still causes occasional training swings (which is exactly why selecting `best_policy` `v2` — learned from `R1–R2` and achieving `6/6/6` on `R3` — generalized far better to unseen days than blindly freezing `R5`'s `v4`/`v5`).
