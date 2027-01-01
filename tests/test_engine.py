"""Comprehensive deterministic unit and mocked end-to-end tests matching official check_puzzle.py."""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import pytest

from check_puzzle import LIMIT as OFFICIAL_LIMIT
from check_puzzle import check as official_check
from config import (
    GRID_SIZE,
    PERSONA_LIMITS,
    PERSONA_ORDER,
    PERSONAS,
    WORD_COUNT,
    build_initial_policy,
    generate_content_with_retry,
)
from creator_agent import (
    CandidateBatch,
    RawCandidate,
    RefinedClue,
    RefinedClueBatch,
    clue_contains_answer,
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
    compute_smoothed_feedback,
    freeze_policy,
    optimize_after_round,
    select_best_policy,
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
    by_topic = {
        t: [a for a in news.articles if a.topic == t]
        for t in ("sports", "entertainment", "current_affairs", "other")
    }
    raw_specs = [
        ("ARSENAL", "North London soccer club that won a London match", "sports", 0, "Arsenal secured a dramatic victory over Chelsea"),
        ("PENALTY", "Spot kick awarded late in the London match", "sports", 0, "The striker scored a late penalty to keep"),
        ("STRIKER", "Attacking forward who converted the decisive kick", "sports", 0, "The striker scored a late penalty to keep"),
        ("STADIUM", "Packed venue hosting the soccer final", "sports", 0, "in front of a packed stadium"),
        ("CAPTAIN", "Team leader praising the spin bowlers", "sports", 1, "The cricket captain praised the relentless spin"),
        ("CRICKET", "Bat-and-ball sport featuring spin attacks", "sports", 1, "The cricket captain praised the relentless spin"),
        ("CINEMA", "Big-screen art form teased before the festival", "entertainment", 0, "acclaimed director premiered a dramatic cinema teaser"),
        ("TEASER", "Short preview released for a summer sequel", "entertainment", 0, "premiered a dramatic cinema teaser featuring an ensemble"),
        ("CAST", "Group of performers starring in the sequel", "entertainment", 0, "featuring an ensemble cast and sweeping orchestral score"),
        ("SCORE", "Orchestral music written for the film", "entertainment", 0, "sweeping orchestral score ahead of the festival debut"),
        ("ALBUM", "Acoustic studio LP announced by the vocalist", "entertainment", 1, "revealed a new acoustic studio album recorded live"),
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
        ("OCEAN", "Deep marine expanse explored by a machine", "other", 1, "used an autonomous ocean robot to map"),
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
                source_title=art.title,
                source_url=art.url,
                source_headline=art.headline,
                published_date=art.published_date,
                evidence_quote=quote,
                difficulty=3.0,
            )
        )
    return out


def _empty_plays_stub(words: list[dict]) -> list[dict]:
    return [
        {"persona": p, "attempts": [], "gave_up": False, "words_solved": 0}
        for p in PERSONA_ORDER
    ]


def test_persona_limits_match_official_checker():
    assert dict(PERSONA_LIMITS) == OFFICIAL_LIMIT
    assert OFFICIAL_LIMIT == {"sports_fan": 3, "entertainment_fan": 4, "current_affairs_fan": 6}


def test_gemini_retry_backoff_and_fail_fast():
    calls = {"n": 0}
    sleeps: list[float] = []

    class _FakeModels:
        def generate_content(self, **_kwargs):
            calls["n"] += 1
            if calls["n"] < 3:
                raise RuntimeError("503 UNAVAILABLE: high demand")
            return type("Resp", (), {"text": "OK"})()

    fake_client = type("Client", (), {"models": _FakeModels()})()
    resp = generate_content_with_retry(
        fake_client,
        model="gemini-3.8-flash",
        contents="OK",
        config={},
        label="test_retry",
        max_retries=4,
        backoff_base_s=0.1,
        backoff_max_s=1.0,
        sleep_fn=sleeps.append,
    )
    assert resp.text == "OK"
    assert calls["n"] == 3
    assert len(sleeps) == 2

    fail_calls = {"n": 0}

    class _AuthFailModels:
        def generate_content(self, **_kwargs):
            fail_calls["n"] += 1
            raise RuntimeError("403 PERMISSION_DENIED CONSUMER_SUSPENDED")

    auth_client = type("Client", (), {"models": _AuthFailModels()})()
    with pytest.raises(RuntimeError, match="PERMISSION_DENIED"):
        generate_content_with_retry(
            auth_client,
            model="gemini-helium",
            contents="OK",
            config={},
            label="test_fail_fast",
            max_retries=4,
            sleep_fn=lambda _s: None,
        )
    assert fail_calls["n"] == 1


def test_gemini_fallback_model_on_503_504():
    seen_models: list[str] = []
    seen_configs: list[str] = []

    class _FallbackModels:
        def generate_content(self, *, model, **_kwargs):
            seen_models.append(model)
            if model == "gemini-helium":
                raise RuntimeError("503 UNAVAILABLE: high demand")
            if model == "gemini-4-helium":
                raise RuntimeError("504 DEADLINE_EXCEEDED: gateway timeout")
            return type("Resp", (), {"text": "OK"})()

    fake_client = type("Client", (), {"models": _FallbackModels()})()
    resp = generate_content_with_retry(
        fake_client,
        model="gemini-helium",
        contents="OK",
        fallback_models=("gemini-4-helium", "gemini-3.8-flash"),
        config_for_model=lambda m: (seen_configs.append(m) or {"model": m}),
        label="test_fallback",
        primary_attempts=2,
        fallback_attempts=1,
        backoff_base_s=0.0,
        backoff_max_s=0.0,
        sleep_fn=lambda _s: None,
    )
    assert resp.text == "OK"
    assert seen_models == ["gemini-helium", "gemini-helium", "gemini-4-helium", "gemini-3.8-flash"]
    assert seen_configs == ["gemini-helium", "gemini-4-helium", "gemini-3.8-flash"]


def test_resumable_round_cache_validation(tmp_path: Path, monkeypatch):
    import run_all as ra

    outputs_dir = tmp_path / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(ra, "OUTPUTS_DIR", outputs_dir)

    news = _make_sample_news("2026-12-23")
    policy = build_initial_policy()
    result = build_crossword_grid(_make_sample_candidates(news), policy, seed=11)
    words = [
        {
            "id": e["id"],
            "direction": e["direction"],
            "row": e["row"],
            "col": e["col"],
            "answer": e["answer"],
            "clue": e["clue"],
            "topic": e["topic"],
            "source": e["source"],
        }
        for e in result.entries
    ]
    puzzle = {
        "puzzle_id": "round-1",
        "news_date": "2026-12-23",
        "grid": result.grid,
        "words": words,
        "plays": _empty_plays_stub(words),
        "metadata": {"policy_hash": "abc123"},
    }
    (outputs_dir / "round-1.json").write_text(json.dumps(puzzle), encoding="utf-8")

    # Matching valid cache hits cleanly.
    assert ra._load_valid_cached_puzzle("round-1", "2026-12-23") is not None
    assert ra._load_valid_cached_puzzle("round-1", "2026-12-23", expected_policy_hash="abc123") is not None
    # Mismatched date or policy hash invalidates cache safely.
    assert ra._load_valid_cached_puzzle("round-1", "2026-12-24") is None
    assert ra._load_valid_cached_puzzle("round-1", "2026-12-23", expected_policy_hash="different") is None
    # Corrupted puzzle JSON fails official check and invalidates cache.
    bad = dict(puzzle, words=puzzle["words"][:3])
    (outputs_dir / "round-2.json").write_text(json.dumps(bad), encoding="utf-8")
    assert ra._load_valid_cached_puzzle("round-2", "2026-12-23") is None


def test_future_date_refused():
    tomorrow = (date.today() + timedelta(days=1)).isoformat()
    with pytest.raises(FutureNewsDateError):
        validate_date_not_future(tomorrow)


def test_official_substring_anti_leak_rule():
    # Official check_puzzle.py strips spaces/punctuation and checks raw substring.
    assert clue_contains_answer("ACTOR", "Worked inside a factory") is True
    assert clue_contains_answer("ACTOR", "Will act or direct on stage") is True
    assert clue_contains_answer("ACTOR", "Performer making his directing debut") is False


def test_llm_schemas_truncate_and_clamp_instead_of_crashing():
    guess = ClueGuess.model_validate_json(
        json.dumps({"answer": "PASS", "confidence": 1.8, "brief_reasoning": "x" * 700})
    )
    assert len(guess.brief_reasoning) == 500
    assert guess.confidence == 1.0

    cand = RawCandidate(
        article_number=1,
        answer="TEST",
        clue="Sample clue text",
        evidence_quote="Sample verbatim evidence quote",
        difficulty=99.0,
        clue_style="s" * 120,
    )
    assert cand.difficulty == 5.0
    assert len(cand.clue_style) == 60

    prop = OptimizerProposal(
        diagnosis="d",
        strategy_rationale="r",
        obscure_nouns_delta=5,
        clue_style_notes="n" * 900,
        add_banned_patterns=["a", "b", "c", "d", "e"],
    )
    assert prop.obscure_nouns_delta == 1
    assert len(prop.clue_style_notes or "") == 600
    assert len(prop.add_banned_patterns) == 3


def test_news_topic_gating_strict():
    news = _make_sample_news()
    for pname in PERSONA_ORDER:
        allowed = PERSONAS[pname].allowed_topics
        filtered = filter_news_for_topics(news.articles, allowed)
        assert filtered
        assert all(art.topic in allowed for art in filtered)
        assert all(art.topic != "other" for art in filtered)


def test_official_sample_puzzle_passes_verbatim_checker():
    sample = {
        "puzzle_id": "final-1",
        "news_date": "2026-12-30",
        "grid": [
            "T#####W##",
            "R#####I##",
            "ALBUM#C##",
            "I#U#E#K#M",
            "L#D#D#E#E",
            "E#G#ACTOR",
            "R#E#L###G",
            "##T#####E",
            "###SINGER",
        ],
        "words": [
            {"id": "1D", "direction": "down", "row": 1, "col": 1, "answer": "TRAILER", "clue": "Two-minute preview that broke a one-day viewing record", "topic": "entertainment", "source": {"title": "Space drama trailer", "url": "https://example.com/1", "published_date": "2026-12-30"}},
            {"id": "2D", "direction": "down", "row": 1, "col": 7, "answer": "WICKET", "clue": "It fell on the last ball to seal a one-run win", "topic": "sports", "source": {"title": "Last-ball wicket", "url": "https://example.com/2", "published_date": "2026-12-30"}},
            {"id": "3A", "direction": "across", "row": 3, "col": 1, "answer": "ALBUM", "clue": "Surprise midnight release with 11 new songs", "topic": "entertainment", "source": {"title": "Midnight album", "url": "https://example.com/3", "published_date": "2026-12-30"}},
            {"id": "4D", "direction": "down", "row": 3, "col": 3, "answer": "BUDGET", "clue": "Annual spending plan that raised school funding", "topic": "current_affairs", "source": {"title": "City budget", "url": "https://example.com/4", "published_date": "2026-12-30"}},
            {"id": "5D", "direction": "down", "row": 3, "col": 5, "answer": "MEDAL", "clue": "A teenage sprinter won her first one", "topic": "sports", "source": {"title": "Sprinter medal", "url": "https://example.com/5", "published_date": "2026-12-30"}},
            {"id": "6D", "direction": "down", "row": 4, "col": 9, "answer": "MERGER", "clue": "Deal turning two rival airlines into one", "topic": "current_affairs", "source": {"title": "Airline merger", "url": "https://example.com/6", "published_date": "2026-12-30"}},
            {"id": "7A", "direction": "across", "row": 6, "col": 5, "answer": "ACTOR", "clue": "Performer making his directing debut", "topic": "entertainment", "source": {"title": "Directing debut", "url": "https://example.com/7", "published_date": "2026-12-30"}},
            {"id": "8A", "direction": "across", "row": 9, "col": 4, "answer": "SINGER", "clue": "Performer who added five extra tour dates", "topic": "entertainment", "source": {"title": "Tour dates", "url": "https://example.com/8", "published_date": "2026-12-30"}},
        ],
        "plays": [
            {"persona": "sports_fan", "attempts": [{"word": "2D", "guess": "WICKET"}, {"word": "5D", "guess": "MEDAL"}, {"word": "1D", "guess": "TRAILER"}, {"word": "3A", "guess": "ALBUM"}, {"word": "7A", "guess": "ACTOR"}, {"word": "8A", "guess": ""}, {"word": "4D", "guess": ""}, {"word": "6D", "guess": ""}], "gave_up": True, "words_solved": 5},
            {"persona": "entertainment_fan", "attempts": [{"word": "1D", "guess": "TRAILER"}, {"word": "3A", "guess": "ALBUM"}, {"word": "7A", "guess": "ACTOR"}, {"word": "8A", "guess": "SINGER"}, {"word": "2D", "guess": "WICKET"}, {"word": "5D", "guess": "MEDAL"}, {"word": "4D", "guess": ""}, {"word": "6D", "guess": ""}], "gave_up": False, "words_solved": 6},
            {"persona": "current_affairs_fan", "attempts": [{"word": "4D", "guess": "BUDGET"}, {"word": "6D", "guess": "MERGER"}, {"word": "2D", "guess": "WICKET"}, {"word": "5D", "guess": "MEDAL"}, {"word": "1D", "guess": "TRAILER"}, {"word": "3A", "guess": ""}, {"word": "7A", "guess": ""}, {"word": "8A", "guess": ""}], "gave_up": False, "words_solved": 5},
        ],
    }
    assert official_check(sample) == []


def test_csp_grid_solver_produces_official_schema_valid_puzzle():
    news = _make_sample_news()
    policy = build_initial_policy()
    result = build_crossword_grid(_make_sample_candidates(news), policy, seed=123)

    assert len(result.grid) == GRID_SIZE
    assert all(isinstance(row, str) and len(row) == GRID_SIZE for row in result.grid)
    assert len(result.entries) == WORD_COUNT
    assert result.intersection_count >= WORD_COUNT - 1

    words = [
        {
            "id": e["id"],
            "direction": e["direction"],
            "row": e["row"],
            "col": e["col"],
            "answer": e["answer"],
            "clue": e["clue"],
            "topic": e["topic"],
            "source": e["source"],
        }
        for e in result.entries
    ]
    puzzle = {
        "puzzle_id": "test-csp",
        "news_date": news.date,
        "grid": result.grid,
        "words": words,
        "plays": _empty_plays_stub(words),
    }
    assert official_check(puzzle) == []


def test_creator_agent_filters_ungrounded_substring_leaks_and_wrong_dates():
    news = _make_sample_news()
    # Add an off-date article that must be excluded strictly.
    news.articles.append(
        NewsArticle(
            article_id="old1",
            title="Yesterday headline with stale word",
            url="https://example.com/news/old-1",
            published_date="2026-12-26",
            topic="sports",
            headline="Yesterday headline with stale word",
            full_text="A stale tennis match happened yesterday.",
            source="Example Sport",
        )
    )
    policy = build_initial_policy()
    valid_cands = _make_sample_candidates(news)
    exact_articles = [a for a in news.articles if a.published_date == news.date]
    article_idx_by_url = {art.url: i + 1 for i, art in enumerate(exact_articles)}

    calls = {"n": 0}

    def fake_gen(_prompt: str, _prev) -> CandidateBatch:
        calls["n"] += 1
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
        if calls["n"] == 1:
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
                        clue="A won-der-by-one-goal London match",  # substring leak after strip!
                        evidence_quote="Arsenal beat Chelsea in dramatic derby final",
                    ),
                    RawCandidate(
                        article_number=1,
                        answer="TO",
                        clue="Short preposition",
                        evidence_quote="Arsenal beat Chelsea in dramatic derby final",
                    ),
                    RawCandidate(
                        article_number=999,
                        answer="TENNIS",
                        clue="Racket sport from stale article",
                        evidence_quote="A stale tennis match happened yesterday.",
                    ),
                ]
            )
        return CandidateBatch(candidates=raw_list)

    def fake_refine(_prompt: str) -> RefinedClueBatch:
        return RefinedClueBatch(clues=[RefinedClue(id="1A", clue="BAD", difficulty=2.0)])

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
    assert rej.get("invalid_article_index", 0) == 1

    puzzle["plays"] = _empty_plays_stub(puzzle["words"])
    assert official_check(puzzle) == []


def test_player_agent_asymmetric_miss_limits_and_crossing_propagation():
    news = _make_sample_news()
    policy = build_initial_policy()
    result = build_crossword_grid(_make_sample_candidates(news), policy, seed=77)
    words = [
        {
            "id": e["id"],
            "direction": e["direction"],
            "row": e["row"],
            "col": e["col"],
            "answer": e["answer"],
            "clue": e["clue"],
            "topic": e["topic"],
            "source": e["source"],
        }
        for e in result.entries
    ]
    puzzle = {
        "puzzle_id": "test-play",
        "news_date": news.date,
        "grid": result.grid,
        "words": words,
        "plays": [],
    }
    answer_by_id = {w["id"]: w["answer"] for w in words}
    prompt_leaked_news: list[bool] = []
    first_pass_calls: set[str] = set()

    target_delayed = next(w["id"] for w in words if w["topic"] == "sports")

    def smart_with_crossing_dep(persona, sanitized_clue, pattern, news_digest):
        wid = sanitized_clue["id"]
        if persona.name == "sports_fan":
            prompt_leaked_news.append("Geneva summit" in news_digest or "coral reef" in news_digest)
        if wid == target_delayed and wid not in first_pass_calls and pattern.count("_") == len(pattern):
            first_pass_calls.add(wid)
            return ClueGuess(answer="PASS", confidence=0.1)
        return ClueGuess(answer=answer_by_id[wid], confidence=0.9)

    play_res = play_as_persona(puzzle, news, "sports_fan", guess_fn=smart_with_crossing_dep)
    assert not any(prompt_leaked_news)
    assert play_res.words_solved == WORD_COUNT
    assert play_res.gave_up is False
    assert play_res.crossing_assisted_solves >= 1
    assert any(a.word == target_delayed and a.guess == "" for a in play_res.attempts)
    assert play_res.passes_used >= 2

    # Verify exact asymmetric miss limits: sports=3, entertainment=4, current_affairs=6.
    def always_wrong(_persona, _sanitized_clue, _pattern, _news_digest):
        return ClueGuess(answer="ZZZZZ", confidence=0.2)

    all_plays = []
    for pname, expected_limit in OFFICIAL_LIMIT.items():
        res = play_as_persona(puzzle, news, pname, guess_fn=always_wrong)
        assert res.words_solved == 0
        assert res.gave_up is True
        assert res.max_consecutive_misses_reached == expected_limit
        assert len(res.attempts) == expected_limit
        all_plays.append(res.to_official_play())

    puzzle["plays"] = all_plays
    assert official_check(puzzle) == []


def test_optimizer_enforces_bounded_diffs_and_frozen_guard(tmp_path: Path, monkeypatch):
    news = _make_sample_news()
    policy = build_initial_policy()
    result = build_crossword_grid(_make_sample_candidates(news), policy, seed=42)
    words = [
        {
            "id": e["id"],
            "direction": e["direction"],
            "row": e["row"],
            "col": e["col"],
            "answer": e["answer"],
            "clue": e["clue"],
            "topic": e["topic"],
            "source": e["source"],
        }
        for e in result.entries
    ]
    puzzle = {
        "puzzle_id": "round-1",
        "news_date": news.date,
        "grid": result.grid,
        "words": words,
        "plays": [],
        "metadata": {
            "grid_stats": {
                "intersection_count": result.intersection_count,
                "cross_topic_intersections": result.cross_topic_intersections,
            },
            "word_audit": {
                e["id"]: {"difficulty": e["difficulty"], "is_obscure_proper_noun": e["is_obscure_proper_noun"]}
                for e in result.entries
            },
        },
    }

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
    assert updated.difficulty_by_topic["sports"] == 2.65  # clamped -0.35
    assert updated.difficulty_by_topic["entertainment"] == 3.35  # clamped +0.35
    assert updated.clue_scaffolding_by_topic["sports"] == 0.62  # clamped +0.12
    assert updated.clue_scaffolding_by_topic["entertainment"] == 0.38  # clamped -0.12
    assert sum(updated.topic_quotas.values()) == WORD_COUNT
    assert all(abs(updated.topic_quotas[t] - policy.topic_quotas[t]) <= 1 for t in policy.topic_quotas)
    assert updated.max_obscure_proper_nouns == policy.max_obscure_proper_nouns - 1
    assert updated.min_intersections == policy.min_intersections + 1

    diff = compute_policy_diff(policy, updated)
    assert len(diff) >= 6

    import optimizer as opt_mod

    monkeypatch.setattr(opt_mod, "STATE_DIR", tmp_path / "state")
    monkeypatch.setattr(opt_mod, "POLICY_PATH", tmp_path / "state" / "creator_policy.json")
    monkeypatch.setattr(opt_mod, "IMPROVEMENT_LOG_PATH", tmp_path / "outputs" / "improvement_log.json")

    def fake_guess(_p, sc, _pat, _dig):
        ans_map = {w["id"]: w["answer"] for w in words}
        return ClueGuess(answer=ans_map[sc["id"]], confidence=0.9)

    persona_results = evaluate_all_personas(puzzle, news, guess_fn=fake_guess)
    metrics = compute_round_metrics(puzzle, persona_results)
    assert metrics["avg_score"] == 8.0
    assert metrics["all_in_band"] is False
    assert metrics["total_band_error"] == 6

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
        ans_map = {w["id"]: w["answer"] for w in puzzle["words"]}
        target_ids = {w["id"] for w in puzzle["words"][:6]}

        def guess(_p, sc, _pat, _dig):
            if sc["id"] in target_ids:
                return ClueGuess(answer=ans_map[sc["id"]], confidence=0.95)
            return ClueGuess(answer="", confidence=0.1)

        p_res = evaluate_all_personas(puzzle, news, guess_fn=guess)
        puzzle["plays"] = [p_res[pname].to_official_play() for pname in PERSONA_ORDER]
        assert official_check(puzzle) == []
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
                difficulty_deltas={
                    "sports": -0.25 if r_num < 3 else 0.0,
                    "entertainment": 0.0,
                    "current_affairs": 0.0,
                    "other": 0.0,
                },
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


def test_ema_damping_and_best_policy_selection(tmp_path: Path, monkeypatch):
    import optimizer as opt_mod

    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(opt_mod, "STATE_DIR", state_dir)
    monkeypatch.setattr(opt_mod, "POLICY_PATH", state_dir / "creator_policy.json")
    monkeypatch.setattr(opt_mod, "IMPROVEMENT_LOG_PATH", tmp_path / "outputs" / "improvement_log.json")

    p0 = build_initial_policy()
    opt_mod.save_policy_snapshot(p0, 0)

    def _fake_metrics(scores: dict[str, int], band_err: int, in_band: int, rate: float, gave_up: bool = False):
        return {
            "scores": scores,
            "total_band_error": band_err,
            "personas_in_band": in_band,
            "score_spread": max(scores.values()) - min(scores.values()),
            "topic_solve_rates": {t: rate for t in ("sports", "entertainment", "current_affairs", "other")},
            "per_persona": {
                pname: {
                    "signed_delta_from_band": (s - 5) if s < 5 else ((s - 6) if s > 6 else 0),
                    "gave_up": gave_up and s < 5,
                }
                for pname, s in scores.items()
            },
        }

    # Round 1: all too easy (+2 each). Round 2: slight dip (-1 each) -> EMA stays positive!
    m1 = _fake_metrics({"sports_fan": 8, "entertainment_fan": 8, "current_affairs_fan": 8}, 6, 0, 1.0)
    m2 = _fake_metrics({"sports_fan": 4, "entertainment_fan": 4, "current_affairs_fan": 4}, 3, 0, 0.5)
    prior = [{"round_number": 1, "policy_version_before": 0, "news_date": "2026-12-23", "metrics": m1}]
    sf = compute_smoothed_feedback(m2, prior)
    assert sf["window_rounds"] == 2
    assert sf["smoothed_persona_signed_err"]["sports_fan"] == pytest.approx(0.6 * (-1.0) + 0.4 * 2.0)

    # Opposing LLM swing (trying to slash difficulty -0.35 right after EMA=+0.2/+0.8) gets heavily damped!
    p_after = apply_bounded_proposal(
        p0,
        OptimizerProposal(
            diagnosis="Single dip",
            strategy_rationale="Test opposing swing damping",
            difficulty_deltas={"sports": -0.35, "entertainment": -0.35, "current_affairs": -0.35, "other": -0.35},
            quota_deltas={"sports": 1, "entertainment": -1, "current_affairs": 0, "other": 0},
        ),
        next_round_number=2,
        smoothed_feedback=sf,
    )
    # Must move far less than -0.35 because EMA opposes making clues easier!
    assert abs(p_after.difficulty_by_topic["sports"] - p0.difficulty_by_topic["sports"]) <= 0.15

    # Round 1 quota shift must be locked (only 1 round of evidence).
    sf_r1 = compute_smoothed_feedback(m1, [])
    p_r1 = apply_bounded_proposal(
        p0,
        OptimizerProposal(
            diagnosis="r1",
            strategy_rationale="lock quotas on round 1",
            quota_deltas={"sports": 1, "entertainment": -1, "current_affairs": 0, "other": 0},
        ),
        next_round_number=1,
        smoothed_feedback=sf_r1,
    )
    assert p_r1.topic_quotas == p0.topic_quotas

    # Verify select_best_policy picks lowest band_error (round 2 using policy v1), NOT last round (round 3)!
    p1 = p0.model_copy(update={"policy_version": 1, "round_created": 1})
    p2 = p0.model_copy(update={"policy_version": 2, "round_created": 2})
    opt_mod.save_policy_snapshot(p1, 1)
    opt_mod.save_policy_snapshot(p2, 2)
    fake_log = [
        {"round_number": 1, "policy_version_before": 0, "news_date": "2026-12-23", "metrics": _fake_metrics({"sports_fan": 6, "entertainment_fan": 6, "current_affairs_fan": 7}, 1, 2, 0.79)},
        {"round_number": 2, "policy_version_before": 1, "news_date": "2026-12-24", "metrics": _fake_metrics({"sports_fan": 5, "entertainment_fan": 6, "current_affairs_fan": 6}, 0, 3, 0.71)},
        {"round_number": 3, "policy_version_before": 2, "news_date": "2026-12-25", "metrics": _fake_metrics({"sports_fan": 3, "entertainment_fan": 7, "current_affairs_fan": 6}, 3, 1, 0.67, gave_up=True)},
    ]
    best_pol, best_meta = select_best_policy(fake_log, state_dir=state_dir)
    assert best_pol.policy_version == 1
    assert best_meta["best_round"] == 2
    assert best_meta["total_band_error"] == 0


def test_sports_fan_dynamic_crossings_avoid_blind_out_of_domain_streak():
    # Build a synthetic official-schema grid mirroring final-2 where:
    # sports clues 4D & 6A cross 'other' clues 7A/8A and 'entertainment' 5D,
    # while 1D(cu), 2D(cu), 3A(en) have ZERO crossings from sports!
    sample = {
        "puzzle_id": "fragile-test",
        "news_date": "2026-12-30",
        "grid": [
            "T#####W##",
            "R#####I##",
            "ALBUM#C##",
            "I#U#E#K#M",
            "L#D#D#E#E",
            "E#G#ACTOR",
            "R#E#L###G",
            "##T#####E",
            "###SINGER",
        ],
        "words": [
            {"id": "1D", "direction": "down", "row": 1, "col": 1, "answer": "TRAILER", "clue": "c1", "topic": "current_affairs", "source": {"title": "t", "url": "https://example.com/1", "published_date": "2026-12-30"}},
            {"id": "2D", "direction": "down", "row": 1, "col": 7, "answer": "WICKET", "clue": "c2", "topic": "sports", "source": {"title": "t", "url": "https://example.com/2", "published_date": "2026-12-30"}},
            {"id": "3A", "direction": "across", "row": 3, "col": 1, "answer": "ALBUM", "clue": "c3", "topic": "current_affairs", "source": {"title": "t", "url": "https://example.com/3", "published_date": "2026-12-30"}},
            {"id": "4D", "direction": "down", "row": 3, "col": 3, "answer": "BUDGET", "clue": "c4", "topic": "entertainment", "source": {"title": "t", "url": "https://example.com/4", "published_date": "2026-12-30"}},
            {"id": "5D", "direction": "down", "row": 3, "col": 5, "answer": "MEDAL", "clue": "c5", "topic": "sports", "source": {"title": "t", "url": "https://example.com/5", "published_date": "2026-12-30"}},
            {"id": "6D", "direction": "down", "row": 4, "col": 9, "answer": "MERGER", "clue": "c6", "topic": "current_affairs", "source": {"title": "t", "url": "https://example.com/6", "published_date": "2026-12-30"}},
            {"id": "7A", "direction": "across", "row": 6, "col": 5, "answer": "ACTOR", "clue": "c7", "topic": "other", "source": {"title": "t", "url": "https://example.com/7", "published_date": "2026-12-30"}},
            {"id": "8A", "direction": "across", "row": 9, "col": 4, "answer": "SINGER", "clue": "c8", "topic": "other", "source": {"title": "t", "url": "https://example.com/8", "published_date": "2026-12-30"}},
        ],
        "plays": [],
    }
    news = _make_sample_news("2026-12-30")
    ans = {w["id"]: w["answer"] for w in sample["words"]}

    # Sports fan solves home words (2D, 5D) + any clue that HAS crossing letters (7A crossed by 5D!).
    # Uncrossed clues miss — old fixed-order Pass 1 would hit 1D(cu), 3A(cu), 4D(en) and quit at 2!
    def _guesser(_persona, sc, pat, _dig):
        wid = sc["id"]
        if wid in ("2D", "5D") or any(ch != "_" for ch in pat):
            return ClueGuess(answer=ans[wid], confidence=0.95)
        return ClueGuess(answer="", confidence=0.1)

    res = play_as_persona(sample, news, "sports_fan", guess_fn=_guesser)
    assert res.attempts[2].word == "7A"  # Immediately exploits crossing letter from 5D (MEDAL)!
    assert res.attempts[2].known_letters_count >= 1
    assert res.gave_up is False
    assert res.words_solved >= 5


def test_creator_rejects_stopwords_and_generic_textbook_clues():
    from creator_agent import _verify_raw_candidates

    news = _make_sample_news("2026-12-27")
    article_map = {i + 1: a for i, a in enumerate(news.articles)}
    raw = [
        RawCandidate(article_number=1, answer="WHAT", clue="Query heading for soccer derby match today", evidence_quote="Arsenal secured a dramatic victory over Chelsea"),
        RawCandidate(article_number=1, answer="SON", clue="Family member referenced during the soccer derby", evidence_quote="Arsenal secured a dramatic victory over Chelsea"),
        RawCandidate(article_number=7, answer="COMET", clue="Land area surrounded by icy cosmic space", evidence_quote="tracked a bright icy comet passing along"),
        RawCandidate(article_number=7, answer="ORBIT", clue="Too short clue", evidence_quote="passing along an unusual polar orbit while"),
        RawCandidate(article_number=7, answer="COMET", clue="Bright icy body tracked nearing inner solar system", evidence_quote="tracked a bright icy comet passing along"),
    ]
    verified, rej = _verify_raw_candidates(raw, article_map, "2026-12-27", set())
    assert [c.answer for c in verified] == ["COMET"]
    assert rej["banned_filler_word"] == 1
    assert rej["invalid_answer_format"] == 1  # SON < 4 chars when allow_short_3char=False
    assert rej["generic_or_vague_clue"] == 2


def test_grid_builder_centers_bounding_box_in_9x9():
    from grid_builder import PlacedWord, center_placed_words

    news = _make_sample_news("2026-12-27")
    cands = _make_sample_candidates(news)
    # Intentionally place a small 5x4 component pushed into the bottom-right corner (rows 4..8, cols 5..8).
    short_a = cands[8]   # CAST (4)
    short_d = cands[18]  # COMET (5)
    corner_placed = [
        PlacedWord(candidate=short_a, row=5, col=5, direction="across"),  # r=5, c=5..8
        PlacedWord(candidate=short_d, row=4, col=5, direction="down"),    # r=4..8, c=5
    ]
    centered, bbox = center_placed_words(corner_placed, size=GRID_SIZE)
    min_r, min_c, max_r, max_c = bbox
    # Height=5 -> target min_r=(9-5)//2=2 (rows 2..6); Width=4 -> target min_c=(9-4)//2=2 (cols 2..5).
    assert (min_r, max_r) == (2, 6)
    assert (min_c, max_c) == (2, 5)
    assert len(centered) == 2

    # Full CSP build must also return centered bounding box (never pushed flush to bottom-right).
    policy = build_initial_policy()
    result = build_crossword_grid(cands, policy, seed=123)
    r0, c0, r1, c1 = result.bounding_box
    height = r1 - r0 + 1
    width = c1 - c0 + 1
    assert r0 == (GRID_SIZE - height) // 2
    assert c0 == (GRID_SIZE - width) // 2


def test_cross_clue_leak_detection_and_repair():
    from creator_agent import find_cross_clue_leaks

    words = [
        {"id": "1D", "answer": "ROMVARI", "clue": "Toronto filmmaker featured in the festival premiere"},
        {"id": "3A", "answer": "TORONTO", "clue": "Canadian city hosting the autumn cinema premiere"},
        {"id": "5A", "answer": "EAST", "clue": "Storm swept across the eastern coast overnight"},
    ]
    leaks = find_cross_clue_leaks(words)
    assert leaks == [("1D", "3A", "TORONTO")]  # 'eastern' must NOT false-trigger 'EAST'

    # End-to-end repair through create_puzzle's targeted cross-clue leak repair pass.
    news = _make_sample_news("2026-12-27")
    policy = build_initial_policy()
    base_cands = _make_sample_candidates(news)
    exact_articles = [a for a in news.articles if a.published_date == news.date]
    idx_by_url = {a.url: i + 1 for i, a in enumerate(exact_articles)}

    def gen(_prompt: str, _prev) -> CandidateBatch:
        return CandidateBatch(
            candidates=[
                RawCandidate(
                    article_number=idx_by_url[c.source_url],
                    answer=c.answer,
                    clue=c.clue,
                    evidence_quote=c.evidence_quote,
                    difficulty=3.0,
                )
                for c in base_cands
            ]
        )

    refine_calls = {"n": 0}

    def refiner(prompt: str) -> RefinedClueBatch:
        refine_calls["n"] += 1
        if refine_calls["n"] == 1:
            # Deliberately inject a cross-clue leak on the first word referencing the second word.
            # Extract ids/answers from prompt.
            import re as _re
            matches = _re.findall(r"- id=(\S+) \| answer=(\S+)", prompt)
            if len(matches) >= 2:
                first_id = matches[0][0]
                second_ans = matches[1][1]
                return RefinedClueBatch(
                    clues=[
                        RefinedClue(
                            id=first_id,
                            clue=f"Key item connected directly to {second_ans} news story",
                            difficulty=3.0,
                        )
                    ]
                )
        return RefinedClueBatch(clues=[])

    puzzle = create_puzzle(
        news,
        policy,
        puzzle_id="leak-guard-test",
        round_label="test",
        candidate_gen_fn=gen,
        clue_refiner_fn=refiner,
    )
    # Stage 3 must reject the injected cross-clue leak so zero leaks remain in the output.
    assert find_cross_clue_leaks(puzzle["words"]) == []
    assert puzzle["metadata"]["candidate_stats"]["cross_clue_leaks_remaining"] == 0
