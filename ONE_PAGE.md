# Crossword Engine — One-Page Summary

**Repo:** https://github.com/25Rohit25/Puzzle-Agent · **Target:** 5–6 / 8 words solved per persona · **Validator:** verbatim `check_puzzle.py`

## 1. Key Choices

- **Decoupled Creator, Solver, and Player:** The Creator (`creator_agent.py`) extracts grounded answer–clue pairs from one day's real news via structured Pydantic JSON; a **pure deterministic Python CSP solver** (`grid_builder.py`, zero LLM calls) guarantees a centered, connected 9×9 / 8-word grid; the Player (`player_agent.py`) is strictly stateless, has zero memory, never reads `state/` or `outputs/`, and never sees answers or creator hints.
- **Strict Grounding & Anti-Leak Gates:** `news_fetcher.py` fetches real RSS feeds (BBC, The Guardian, ESPN, NPR, Variety) + `trafilatura` extraction, enforcing `published_date == news_date` (`FutureNewsDateError` blocks fabricating future dates). Post-generation checks enforce answer-in-article verification, verbatim quote match, filler/stopword bans, self-clue stripped-substring leak checks, and (post-`final-2`) cross-clue answer leak checks.
- **Bounded Self-Improvement with Frozen Checkpointing:** `optimizer.py` mutates a versioned JSON policy (`state/creator_policy.json`) using 2-round EMA error smoothing (`0.60 × curr + 0.40 × prev`), round-step decay (`0.85^(r−1)`), deadband damping (`0.35`), and tight deterministic caps (`±0.35` difficulty, `±0.12` scaffolding, `±1` quota/intersections). After 5 rounds, the lowest-`band_error` checkpoint is frozen (`frozen=True`) and SHA-256-verified before and after every final puzzle.
- **Model & Resilience Pragmatism:** Prompts target `gemini-helium` / `gemini-3.8-flash` (configured via `.env`), but live runs used `gemini-3.5-flash-lite` (with instant failover to `gemini-3.1-flash-lite` when daily quota hit `429`) because Google's free tier returned persistent `429`/`503`/`504` errors on the primary models.

## 2. What I Rejected

- **LLM-generated grids:** Rejected after unreliable geometry, disconnected components, and un-clued parallel words; moved 100% into deterministic backtracking CSP (`grid_builder.py`).
- **Free-form prompt rewriting & last-round freezing:** In Run 1 (`baseline_v1`), undamped single-round updates over-corrected for daily news variance (`band_error`: `1 → 6 → 1 → 3 → 4`, avg `3.00`) and freezing `v5` scored `0/6` (`0.0%`) on unseen finals. Replaced with EMA damping, step caps, and best-checkpoint selection.
- **Over-dense 10–12 crossing grids & filler words:** Dense crossings created cascading giveaway chains (`8/8/8`), while generic dictionary clues stripped the "today's news" feel. Capped target crossings at `7–8` and required news-anchored clues (`MIN_CLUE_WORD_COUNT = 5`, filler ban).
- **Fabricating news for future dates:** Refused placeholder/synthetic articles for `2027-01-02`; `news_fetcher.py` caches verified real news only.

## 3. What the Creator Learned (`v0 → v2`, frozen at hash `87c860cf2100f72a`)

- **R1 (`2026-12-23`, `6/3*/6`, err=2):** Diagnosed `entertainment_fan`'s early quit on obscure local references (*Bawdacious!*). Lowered `entertainment` difficulty (`3.0 → 2.7`), raised scaffolding (`0.50 → 0.60`), nudged `other` up (`3.0 → 3.07`), and banned *obscure local theatre or fringe event names*.
- **R2 (`2026-12-24`, `8/3/5`, err=4):** Saw `sports_fan` over-solve via easy crossings while `entertainment_fan` still missed biographical hints. Shifted `entertainment` further (`diff 2.49`, `scaffolding 0.69`), nudged `sports` slightly tighter (`3.07`, `0.48`), and banned *overly cryptic biographical hints without mainstream cultural anchors*.
- **R3 (`2026-12-25`, `6/6/6`, err=0):** All three personas hit the target band exactly; optimizer issued `should_hold=True`. R4 (`8/7/7`, err=4) and R5 (`2*/3*/4`, err=6) oscillated on unusually easy/hard daily news, confirming why freezing best checkpoint `v2` (from R3) outperformed blindly freezing R5's `v5`.

## 4. Did It Improve? (Apples-to-Apples 3-Run Ablation, Same Cached News)

| Run | Change | Frozen | Train `[5,6]` (Avg Err) | **Unseen Final `[5,6]` (Avg Err)** | Total Quits |
| --- | --- | --- | --- | --- | ---: |
| `baseline_v1` | Undamped single-round, freeze last | `v5` | `7/15` (`46.7%`, `3.00`) | `0/6` (`0.0%`, `4.50`) | `4` |
| `damped_v2` | EMA damping + `best_policy` + dynamic order | `v0` | `9/15` (`60.0%`, `1.60`) | `2/6` (`33.3%`, `3.50`) | `1` |
| **`calibrated_v3` (live)** | + filler ban, news-anchored gates, `temp=0`, 7–8x | **`v2`** | `6/15` (`40.0%`, `3.20`) | **`4/6` (`66.7%`, `1.00`)** | `3` *(0 final)* |

- **Yes on unseen generalization:** Unseen final hit rate rose `0.0% → 33.3% → 66.7%` and avg `band_error` dropped **−77.8%** (`4.50 → 1.00`) with **0 final quits** (`final-1`: `5/6/6`, `final-2`: `7/6/7`; `final-3` pending).
- **Honest caveats:** Only 2 unseen finals are complete so far (`n=6` persona-plays, noisy single-model variance), training hit rate dipped (`R4–R5` swings), and two pre-guard historical puzzles contain cross-clue overlaps (`round-4`: `3D→SILVER`; `final-1`: `1D→TORONTO`, caught for future runs by the new cross-clue leak guard). All 7 live puzzles pass `check_puzzle.py` (`56/56` exact date, answer-in-article, verbatim quote, and self-leak checks).

## 5. Where the Player Is Unlike a Real Person

1. **Out-of-topic reading & truncation gap:** The assignment gives non-favorite topics as *headlines only*; our `player_agent.py` omits out-of-topic articles completely and caps allowed-topic snippets at `420` characters instead of full articles. Also, `news_fetcher.py` routes BBC Tech RSS into `other` rather than `current_affairs`.
2. **Pretraining knowledge leakage:** An LLM cannot truly "forget" athletes, capitals, films, or NASA missions outside its topic gate (e.g., `sports_fan` solving `HAVANA` and `SIERRA` with 1 crossing letter and zero non-sports news), whereas a human's background knowledge varies sharply by interest and region.
3. **One-clue-at-a-time greedy play:** The player submits one final guess per clue, cannot jot tentative pencil entries, cannot backtrack/erase a wrong crossing word, and uses a deterministic home-topic + crossing-ratio queue rather than a human's visual grid scan.
4. **Brittle literal scoring & no fatigue model:** Minor typos, plurals, or valid near-synonyms score `0` (same as blank), and frustration is modeled as a hard consecutive-miss cliff (`3`/`4`/`6`) rather than gradual fatigue, clue re-reads, or returning later.
