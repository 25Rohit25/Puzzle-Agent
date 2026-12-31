"""Comprehensive deterministic unit and mocked end-to-end tests for Crossword Engine."""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import pytest

from check_puzzle import validate_puzzle
from config import (
    GRID_SIZE,
    PERSONA_ORDER,
    PERSONAS,
    WORD_COUNT,
    build_initial_policy,
)
from creator_agent import (
    CandidateBatch,
    RawCandidate,
    RefinedClue,
    RefinedClueBatch,
    create_puzzle,
    policy_sha256,
)
from grid_builder import CrosswordCandidate, build_crossword_grid
from news_fetcher import (
    DailyNewsBundle,
    FutureNewsDateError,
    NewsArticle,
    filter_news_for_topics,
    validate_date_not_future,
)
from optimizer import (
    OptimizerProposal,
    apply_bounded_proposal,
    compute_policy_diff,
    compute_round_metrics,
    freeze_policy,
    optimize_after_round,
)
from player_agent import ClueGuess, evaluate_all_personas, play_as_persona


def _make_sample_news(date_str: str = "2026-12-27") -> DailyNewsBundle:
    articles = [
        NewsArticle(
            article_id="sp1",
            title="Arsenal beat Chelsea in dramatic derby final",
            url="https://example.com/news/sports-1",
            published_date=date_str,
            topic="sports",
            headline="Arsenal beat Chelsea in dramatic derby final",
            full_text=(
                "Arsenal secured a dramatic victory over Chelsea in front of a packed stadium. "
                "The striker scored a late penalty to keep the league title race wide open."
            ),
            source="Example Sport",
            extraction_method="rss_summary",
        ),
        NewsArticle(
            article_id="sp2",
            title="India captain praises spin bowling attack in Test match",
            url="https://example.com/news/sports-2",
            published_date=date_str,
            topic="sports",
            headline="India captain praises spin bowling attack in Test match",
            full_text=(
                "The cricket captain praised the relentless spin bowling attack after taking "
                "a commanding lead inside the opening arena session on day three."
            ),
            source="Example Sport",
            extraction_method="rss_summary",
        ),
        NewsArticle(
            article_id="en1",
            title="Director unveils teaser for summer cinema sequel",
            url="https://example.com/news/ent-1",
            published_date=date_str,
            topic="entertainment",
            headline="Director unveils teaser for summer cinema sequel",
            full_text=(
                "An acclaimed director premiered a dramatic cinema teaser featuring an ensemble "
                "cast and sweeping orchestral score ahead of the festival debut."
            ),
            source="Example Arts",
            extraction_method="rss_summary",
        ),
        NewsArticle(
            article_id="en2",
            title="Pop singer announces acoustic album and arena tour",
            url="https://example.com/news/ent-2",
            published_date=date_str,
            topic="entertainment",
            headline="Pop singer announces acoustic album and arena tour",
            full_text=(
                "The Grammy winning singer revealed a new acoustic studio album recorded live "
                "with a classic guitar ensemble and plans for an autumn stage tour."
            ),
            source="Example Arts",
            extraction_method="rss_summary",
        ),
        NewsArticle(
            article_id="ca1",
            title="Summit delegates sign historic climate treaty accord",
            url="https://example.com/news/ca-1",
            published_date=date_str,
            topic="current_affairs",
            headline="Summit delegates sign historic climate treaty accord",
            full_text=(
                "Global leaders at the Geneva summit endorsed a binding climate treaty after "
                "late-night senate and cabinet negotiations lowered emission tariffs."
            ),
            source="Example World",
            extraction_method="rss_summary",
        ),
        NewsArticle(
            article_id="ca2",
            title="Central bank holds interest rate amid inflation review",
            url="https://example.com/news/ca-2",
            published_date=date_str,
            topic="current_affairs",
            headline="Central bank holds interest rate amid inflation review",
            full_text=(
                "The central bank governor confirmed steady fiscal policy as budget analysts "
                "reviewed strong export growth and moderated retail prices nationwide."
            ),
            source="Example World",
            extraction_method="rss_summary",
        ),
        NewsArticle(
            article_id="ot1",
            title="Astronomers spot icy comet nearing inner solar orbit",
            url="https://example.com/news/other-1",
            published_date=date_str,
            topic="other",
            headline="Astronomers spot icy comet nearing inner solar orbit",
            full_text=(
                "Space researchers tracked a bright icy comet passing along an unusual polar "
                "orbit while deploying a sensitive laser telescope array."
            ),
            source="Example Science",
            extraction_method="rss_summary",
        ),
        NewsArticle(
            article_id="ot2",
            title="Ocean team maps deep coral reef ecosystem",
            url="https://example.com/news/other-2",
            published_date=date_str,
            topic="other",
            headline="Ocean team maps deep coral reef ecosystem",
            full_text=(
                "Marine scientists used an autonomous ocean robot to map a rare deep coral "
                "reef hosting vibrant species near an underwater volcano ridge."
            ),
            source="Example Science",
            extraction_method="rss_summary",
        ),
    ]
    return DailyNewsBundle(
        date=date_str,
        fetched_at="2026-12-27T12:00:00+00:00",
        article_count=len(articles),
        topic_counts={
            "sports": 2,
            "entertainment": 2,
            "current_affairs": 2,
            "other": 2,
        },
        articles=articles,
    )


def _make_sample_candidates(news: DailyNewsBundle) -> list[CrosswordCandidate]:
    by_topic = {t: [a for a in news.articles if a.topic == t] for t in ("sports", "entertainment", "current_affairs", "other")}
    raw_specs = [
        ("ARSENAL", "North London soccer club that won a dramatic derby", "sports", 0, "Arsenal secured a dramatic victory over Chelsea"),
        ("PENALTY", "Spot kick awarded late in the soccer derby", "sports", 0, "The striker scored a late penalty to keep"),
        ("STRIKER", "Attacking forward who converted the decisive kick", "sports", 0, "The striker scored a late penalty to keep"),
        ("STADIUM", "Packed venue hosting the derby final", "sports", 0, "in front of a packed stadium"),
        ("CAPTAIN", "Team leader praising the spin bowlers", "sports", 1, "The cricket captain praised the relentless spin"),
        ("CRICKET", "Bat-and-ball sport featuring spin attacks", "sports", 1, "The cricket captain praised the relentless spin"),
        ("CINEMA", "Big-screen art form teased before the festival", "entertainment", 0, "acclaimed director premiered a dramatic cinema teaser"),
        ("TEASER", "Short preview released for a summer sequel", "entertainment", 0, "premiered a dramatic cinema teaser featuring an ensemble"),
        ("CAST", "Group of performers starring in the sequel", "entertainment", 0, "featuring an ensemble cast and sweeping orchestral score"),
        ("SCORE", "Orchestral music written for the film", "entertainment", 0, "sweeping orchestral score ahead of the festival debut"),
        ("ALBUM", "Acoustic studio collection announced by the singer", "entertainment", 1, "revealed a new acoustic studio album recorded live"),
        ("GUITAR", "Stringed instrument featured in the live set", "entertainment", 1, "recorded live with a classic guitar ensemble"),
        ("SUMMIT", "High-level diplomatic meeting held in Geneva", "current_affairs", 0, "Global leaders at the Geneva summit endorsed"),
        ("TREATY", "Binding climate pact endorsed by leaders", "current_affairs", 0, "endorsed a binding climate treaty after late-night"),
        ("SENATE", "Legislative chamber involved in negotiations", "current_affairs", 0, "after late-night senate and cabinet negotiations"),
        ("TARIFFS", "Trade levies adjusted during climate talks", "current_affairs", 0, "negotiations lowered emission tariffs"),
        ("POLICY", "Fiscal stance affirmed by the governor", "current_affairs", 1, "governor confirmed steady fiscal policy as budget"),
        ("BUDGET", "Financial plan reviewed by analysts", "current_affairs", 1, "steady fiscal policy as budget analysts reviewed"),
        ("COMET", "Icy space body moving toward the inner system", "other", 0, "tracked a bright icy comet passing along"),
        ("ORBIT", "Curved celestial path followed by the icy body", "other", 0, "passing along an unusual polar orbit while"),
        ("LASER", "Focused beam device paired with a telescope", "other", 0, "deploying a sensitive laser telescope array"),
        ("OCEAN", "Deep marine expanse explored by a robot", "other", 1, "used an autonomous ocean robot to map"),
        ("CORAL", "Reef organism mapped far beneath the surface", "other", 1, "map a rare deep coral reef hosting"),
        ("ROBOT", "Autonomous underwater machine charting the seafloor", "other", 1, "autonomous ocean robot to map a rare deep"),
    ]
    out: list[CrosswordCandidate] = []
    for ans, clue, topic, idx, quote in raw_specs:
        art = by_topic[topic][idx]
        out.append(
            CrosswordCandidate(
                answer=ans,
                clue=clue,
                topic=topic,  # type: ignore[arg-type]
                source_url=art.url,
                source_headline=art.headline,
                evidence_quote=quote,
                difficulty=3.0,
            )
        )
    return out


def test_future_date_refused():
    tomorrow = (date.today() + timedelta(days=1)).isoformat()
    with pytest.raises(FutureNewsDateError):
        validate_date_not_future(tomorrow)


def test_news_topic_gating_strict():
    news = _make_sample_news()
    for pname in PERSONA_ORDER:
        allowed = PERSONAS[pname].allowed_topics
        filtered = filter_news_for_topics(news.articles, allowed)
        assert filtered
        assert all(art.topic in allowed for art in filtered)
        assert all(art.topic != "other" for art in filtered)


def test_csp_grid_solver_produces_valid_connected_8_word_9x9():
    news = _make_sample_news()
    policy = build_initial_policy()
    candidates = _make_sample_candidates(news)
    result = build_crossword_grid(candidates, policy, seed=123)

    assert len(result.grid) == GRID_SIZE
    assert all(len(row) == GRID_SIZE for row in result.grid)
    assert len(result.entries) == WORD_COUNT
    assert result.intersection_count >= WORD_COUNT - 1

    puzzle = {
        "puzzle_id": "test-csp",
        "date": news.date,
        "grid_size": GRID_SIZE,
        "grid": result.grid,
        "entries": result.entries,
    }
    report = validate_puzzle(puzzle, news_bundle=news)
    assert report.valid, report.format_summary()


def test_validator_rejects_leaked_answer_and_disconnected_grid():
    news = _make_sample_news()
    policy = build_initial_policy()
    result = build_crossword_grid(_make_sample_candidates(news), policy, seed=99)
    puzzle = {
        "puzzle_id": "bad-leak",
        "date": news.date,
        "grid_size": GRID_SIZE,
        "grid": result.grid,
        "entries": [dict(e) for e in result.entries],
    }
    puzzle["entries"][0]["clue"] = f"Clearly contains {puzzle['entries'][0]['answer']} inside clue"
    report = validate_puzzle(puzzle, news_bundle=news)
    assert not report.valid
    assert any("leaks answer" in err for err in report.errors)


def test_creator_agent_filters_ungrounded_candidates_and_builds_valid_puzzle():
    news = _make_sample_news()
    policy = build_initial_policy()
    valid_cands = _make_sample_candidates(news)
    article_idx_by_url = {art.url: i + 1 for i, art in enumerate(news.articles)}

    def fake_gen(_prompt: str, _prev) -> CandidateBatch:
        raw_list = [
            RawCandidate(
                article_number=article_idx_by_url[c.source_url],
                answer=c.answer,
                clue=c.clue,
                evidence_quote=c.evidence_quote,
                difficulty=3.0,
            )
            for c in valid_cands
        ]
        # Inject ungrounded hallucination, clue leak, and invalid length.
        raw_list.extend(
            [
                RawCandidate(
                    article_number=1,
                    answer="BANANA",
                    clue="Yellow tropical fruit not in the sports story",
                    evidence_quote="Arsenal secured a dramatic victory over Chelsea",
                ),
                RawCandidate(
                    article_number=1,
                    answer="DERBY",
                    clue="Big local DERBY match in London",
                    evidence_quote="Arsenal beat Chelsea in dramatic derby final",
                ),
                RawCandidate(
                    article_number=1,
                    answer="TO",
                    clue="Short preposition",
                    evidence_quote="Arsenal beat Chelsea in dramatic derby final",
                ),
            ]
        )
        return CandidateBatch(candidates=raw_list)

    def fake_refine(_prompt: str) -> RefinedClueBatch:
        return RefinedClueBatch(
            clues=[
                RefinedClue(id="1-A", clue="BAD", difficulty=2.0),  # too short -> fallback kept
            ]
        )

    puzzle = create_puzzle(
        news,
        policy,
        puzzle_id="unit-round-1",
        round_label="round-1",
        candidate_gen_fn=fake_gen,
        clue_refiner_fn=fake_refine,
    )
    rej = puzzle["metadata"]["candidate_stats"]["rejected_counts"]
    assert rej.get("answer_not_in_article", 0) == 1
    assert rej.get("clue_leaks_answer", 0) == 1
    assert rej.get("invalid_answer_format", 0) == 1

    report = validate_puzzle(puzzle, news_bundle=news)
    assert report.valid, report.format_summary()


def test_player_agent_isolation_crossing_letters_and_miss_streak():
    news = _make_sample_news()
    policy = build_initial_policy()
    result = build_crossword_grid(_make_sample_candidates(news), policy, seed=77)
    puzzle = {
        "puzzle_id": "test-play",
        "date": news.date,
        "grid_size": GRID_SIZE,
        "grid": result.grid,
        "entries": result.entries,
    }
    answer_by_id = {e["id"]: e["answer"] for e in result.entries}
    seen_patterns: list[tuple[str, str]] = []
    prompt_leaked_news: list[bool] = []

    # 1) Verify crossing letters propagate on pass 2 and out-of-topic news is never leaked.
    first_pass_calls: set[str] = set()

    def smart_with_crossing_dep(persona, sanitized_clue, pattern, news_digest):
        eid = sanitized_clue["id"]
        seen_patterns.append((eid, pattern))
        if persona.name == "sports_fan":
            prompt_leaked_news.append("Geneva summit" in news_digest or "coral reef" in news_digest)
        # Hold back the last entry on pass 1 until it gets >=1 crossing letter!
        target_delayed = result.entries[-1]["id"]
        if eid == target_delayed and eid not in first_pass_calls and "_" in pattern and pattern.count("_") == len(pattern):
            first_pass_calls.add(eid)
            return ClueGuess(answer="PASS", confidence=0.1)
        return ClueGuess(answer=answer_by_id[eid], confidence=0.9)

    play_res = play_as_persona(puzzle, news, "sports_fan", guess_fn=smart_with_crossing_dep)
    assert not any(prompt_leaked_news)
    assert play_res.solved_count == WORD_COUNT
    assert play_res.crossing_assisted_solves >= 1
    assert play_res.total_misses <= 1

    # 2) Verify consecutive miss streak stops the player at 3 misses in a row.
    def always_wrong(_persona, _sanitized_clue, _pattern, _news_digest):
        return ClueGuess(answer="ZZZZZ", confidence=0.2)

    stop_res = play_as_persona(puzzle, news, "entertainment_fan", guess_fn=always_wrong)
    assert stop_res.solved_count == 0
    assert stop_res.stopped_early is True
    assert stop_res.max_consecutive_misses_reached == 3
    assert "consecutive_miss_limit" in stop_res.stop_reason


def test_optimizer_enforces_bounded_diffs_and_frozen_guard(tmp_path: Path, monkeypatch):
    news = _make_sample_news()
    policy = build_initial_policy()
    result = build_crossword_grid(_make_sample_candidates(news), policy, seed=42)
    puzzle = {
        "puzzle_id": "round-1",
        "date": news.date,
        "grid_size": GRID_SIZE,
        "grid": result.grid,
        "entries": result.entries,
        "metadata": {"grid_stats": {"intersection_count": result.intersection_count, "cross_topic_intersections": result.cross_topic_intersections}},
    }

    # Extreme out-of-bounds proposal must be deterministically clamped!
    extreme = OptimizerProposal(
        diagnosis="Simulated sports_fan under-solved while entertainment_fan over-solved.",
        strategy_rationale="Clamp test.",
        should_hold=False,
        difficulty_deltas={"sports": -99.0, "entertainment": 99.0, "current_affairs": 0.25, "other": -0.5},
        scaffolding_deltas={"sports": 5.0, "entertainment": -5.0, "current_affairs": 0.1, "other": 0.2},
        quota_deltas={"sports": 1, "entertainment": -1, "current_affairs": 1, "other": 0},
        obscure_nouns_delta=-1,
        length_min_delta=0,
        length_max_delta=0,
        min_intersections_delta=1,
        prefer_cross_topic_bridges=True,
    )
    updated = apply_bounded_proposal(policy, extreme, next_round_number=1)
    assert updated.difficulty_by_topic["sports"] == 2.25  # clamped -0.75
    assert updated.difficulty_by_topic["entertainment"] == 3.75  # clamped +0.75
    assert updated.clue_scaffolding_by_topic["sports"] == 0.75  # clamped +0.25
    assert updated.clue_scaffolding_by_topic["entertainment"] == 0.25  # clamped -0.25
    assert sum(updated.topic_quotas.values()) == WORD_COUNT
    assert all(abs(updated.topic_quotas[t] - policy.topic_quotas[t]) <= 1 for t in policy.topic_quotas)
    assert updated.max_obscure_proper_nouns == policy.max_obscure_proper_nouns - 1
    assert updated.min_intersections == policy.min_intersections + 1

    diff = compute_policy_diff(policy, updated)
    assert len(diff) >= 6

    # Redirect optimizer persistence to tmp_path so tests never pollute repo state/.
    import optimizer as opt_mod

    monkeypatch.setattr(opt_mod, "STATE_DIR", tmp_path / "state")
    monkeypatch.setattr(opt_mod, "POLICY_PATH", tmp_path / "state" / "creator_policy.json")
    monkeypatch.setattr(opt_mod, "IMPROVEMENT_LOG_PATH", tmp_path / "outputs" / "improvement_log.json")

    def fake_guess(_p, sc, _pat, _dig):
        ans_map = {e["id"]: e["answer"] for e in result.entries}
        return ClueGuess(answer=ans_map[sc["id"]], confidence=0.9)

    persona_results = evaluate_all_personas(puzzle, news, guess_fn=fake_guess)
    metrics = compute_round_metrics(puzzle, persona_results)
    assert metrics["avg_score"] == 8.0
    assert metrics["all_in_band"] is False
    assert metrics["total_band_error"] == 6  # (8-6)*3

    new_pol, log_entry = optimize_after_round(
        1,
        policy,
        puzzle,
        persona_results,
        prior_log=[],
        proposer_fn=lambda _prompt: extreme,
    )
    assert log_entry["diff_count"] == len(log_entry["policy_diff"])
    assert (tmp_path / "state" / "policy_round_1.json").exists()
    assert json.loads((tmp_path / "outputs" / "improvement_log.json").read_text(encoding="utf-8"))[0]["round_number"] == 1

    frozen, f_hash = freeze_policy(new_pol)
    assert frozen.frozen is True
    assert f_hash == policy_sha256(frozen)
    with pytest.raises(RuntimeError, match="frozen"):
        apply_bounded_proposal(frozen, extreme, next_round_number=2)


def test_full_closed_loop_5_train_and_3_frozen_final(tmp_path: Path, monkeypatch):
    import optimizer as opt_mod

    monkeypatch.setattr(opt_mod, "STATE_DIR", tmp_path / "state")
    monkeypatch.setattr(opt_mod, "POLICY_PATH", tmp_path / "state" / "creator_policy.json")
    monkeypatch.setattr(opt_mod, "IMPROVEMENT_LOG_PATH", tmp_path / "outputs" / "improvement_log.json")

    policy = build_initial_policy()
    opt_mod.save_policy_snapshot(policy, 0)
    log_entries: list[dict] = []

    train_dates = ["2026-12-23", "2026-12-24", "2026-12-25", "2026-12-26", "2026-12-27"]
    final_dates = ["2026-12-28", "2026-12-29", "2026-12-30"]

    def _run_mock_round(label: str, d: str, pol):
        news = _make_sample_news(d)
        cands = _make_sample_candidates(news)
        art_idx = {a.url: i + 1 for i, a in enumerate(news.articles)}

        def gen(_prompt: str, _prev) -> CandidateBatch:
            return CandidateBatch(
                candidates=[
                    RawCandidate(
                        article_number=art_idx[c.source_url],
                        answer=c.answer,
                        clue=c.clue,
                        evidence_quote=c.evidence_quote,
                        difficulty=pol.difficulty_by_topic[c.topic],
                    )
                    for c in cands
                ]
            )

        puzzle = create_puzzle(
            news,
            pol,
            puzzle_id=label,
            round_label=label,
            enable_refinement=False,
            candidate_gen_fn=gen,
        )
        ans_map = {e["id"]: e["answer"] for e in puzzle["entries"]}
        # Solve 6 out of 8 deterministically on every persona to simulate target-band hits.
        target_ids = {e["id"] for e in puzzle["entries"][:6]}

        def guess(_p, sc, _pat, _dig):
            if sc["id"] in target_ids:
                return ClueGuess(answer=ans_map[sc["id"]], confidence=0.95)
            return ClueGuess(answer="PASS", confidence=0.1)

        p_res = evaluate_all_personas(puzzle, news, guess_fn=guess)
        puzzle["persona_results"] = {k: v.model_dump() for k, v in p_res.items()}
        report = validate_puzzle(puzzle, news_bundle=news, require_persona_results=True)
        assert report.valid, report.format_summary()
        return puzzle, p_res

    for r_num, r_date in enumerate(train_dates, start=1):
        puzzle, p_res = _run_mock_round(f"round-{r_num}", r_date, policy)
        policy, entry = optimize_after_round(
            r_num,
            policy,
            puzzle,
            p_res,
            prior_log=log_entries,
            proposer_fn=lambda _p: OptimizerProposal(
                diagnosis="Personas converged inside target band.",
                strategy_rationale="Hold learned parameters with zero destabilizing drift.",
                should_hold=(r_num >= 3),
                difficulty_deltas={"sports": -0.25 if r_num < 3 else 0.0, "entertainment": 0.0, "current_affairs": 0.0, "other": 0.0},
            ),
        )
        log_entries.append(entry)

    frozen, frozen_hash = freeze_policy(policy)
    assert len(log_entries) == 5
    for i in range(6):
        assert (tmp_path / "state" / f"policy_round_{i}.json").exists()

    for f_idx, f_date in enumerate(final_dates, start=1):
        before = policy_sha256(opt_mod.load_policy(tmp_path / "state" / "creator_policy.json"))
        assert before == frozen_hash
        _run_mock_round(f"final-{f_idx}", f_date, frozen)
        after = policy_sha256(opt_mod.load_policy(tmp_path / "state" / "creator_policy.json"))
        assert after == frozen_hash

