"""Daily news fetcher with Google News date-window RSS, trafilatura extraction, and caching."""

from __future__ import annotations

import hashlib
import html
import json
import logging
import os
import re
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Iterable
from urllib.parse import quote_plus

import feedparser
import requests
import trafilatura
from pydantic import BaseModel, Field

from config import (
    NEWS_CACHE_DIR,
    NEWS_HTTP_TIMEOUT,
    TOPICS,
    Topic,
    ensure_runtime_dirs,
)

logger = logging.getLogger(__name__)

USER_AGENT = (
    "Mozilla/5.0 (compatible; CrosswordEngineBot/1.0; "
    "+https://github.com/25Rohit25/Puzzle-Agent)"
)

# Date-windowed Google News RSS queries return real articles scoped to a single date.
TOPIC_SEARCH_QUERIES: dict[Topic, tuple[str, ...]] = {
    "sports": (
        "sports OR NFL OR NBA OR soccer OR cricket OR tennis",
        "football OR baseball OR basketball OR golf OR hockey",
    ),
    "entertainment": (
        "movie OR film OR TV OR music OR album OR actor",
        "box office OR Netflix OR Grammy OR Oscar OR concert OR streaming",
    ),
    "current_affairs": (
        "world news OR politics OR economy OR government OR summit",
        "parliament OR president OR central bank OR election OR policy",
    ),
    "other": (
        "science OR technology OR space OR discovery OR climate",
        "health OR medicine OR research OR AI OR archaeology OR museum",
    ),
}

# Primary direct publisher RSS feeds provide real publisher URLs for trafilatura full-text extraction.
PRIMARY_TOPIC_FEEDS: dict[Topic, tuple[str, ...]] = {
    "sports": (
        "https://feeds.bbci.co.uk/sport/rss.xml",
        "https://www.theguardian.com/sport/rss",
        "https://www.espn.com/espn/rss/news",
    ),
    "entertainment": (
        "https://feeds.bbci.co.uk/news/entertainment_and_arts/rss.xml",
        "https://www.theguardian.com/culture/rss",
        "https://variety.com/feed/",
    ),
    "current_affairs": (
        "https://feeds.bbci.co.uk/news/world/rss.xml",
        "https://www.theguardian.com/world/rss",
        "https://feeds.npr.org/1004/rss.xml",
    ),
    "other": (
        "https://feeds.bbci.co.uk/news/science_and_environment/rss.xml",
        "https://feeds.bbci.co.uk/news/technology/rss.xml",
        "https://www.theguardian.com/science/rss",
    ),
}

# Process-local RSS cache avoids re-downloading the same publisher feed across multi-day runs.
_FEED_CACHE: dict[str, list[dict]] = {}

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_SOURCE_SUFFIX_RE = re.compile(r"\s+-\s+[^-]{2,50}$")


class FutureNewsDateError(RuntimeError):
    """Raised when asked to fetch real news for a date that has not happened yet."""


class NewsArticle(BaseModel):
    """Normalized daily news article schema cached in data/news/YYYY-MM-DD.json."""

    article_id: str
    title: str
    url: str
    published_date: str  # YYYY-MM-DD
    topic: Topic
    headline: str
    full_text: str
    source: str = ""
    extraction_method: str = "rss_summary"


class DailyNewsBundle(BaseModel):
    """Cached bundle of real daily news articles balanced across topics."""

    date: str
    fetched_at: str
    article_count: int
    topic_counts: dict[Topic, int] = Field(default_factory=dict)
    articles: list[NewsArticle] = Field(default_factory=list)


def _strip_html(raw: str) -> str:
    if not raw:
        return ""
    unescaped = html.unescape(raw)
    cleaned = _HTML_TAG_RE.sub(" ", unescaped)
    return _WS_RE.sub(" ", cleaned).strip()


def _source_from_url(url: str) -> str:
    low = url.lower()
    if "bbc." in low:
        return "BBC"
    if "theguardian.com" in low:
        return "The Guardian"
    if "espn.com" in low:
        return "ESPN"
    if "npr.org" in low:
        return "NPR"
    if "variety.com" in low:
        return "Variety"
    return ""


def _clean_headline(title: str, *, is_google_news: bool = False) -> str:
    text = _strip_html(title)
    # Only Google News RSS appends " - Publisher" to RSS titles.
    if is_google_news:
        return _SOURCE_SUFFIX_RE.sub("", text).strip() or text
    return text


def _extract_source(entry: dict, fallback_title: str, url: str = "") -> str:
    source_obj = entry.get("source")
    if isinstance(source_obj, dict) and source_obj.get("title"):
        return _strip_html(str(source_obj["title"]))
    by_url = _source_from_url(url)
    if by_url:
        return by_url
    match = _SOURCE_SUFFIX_RE.search(_strip_html(fallback_title))
    if match:
        return match.group(0).lstrip(" -").strip()
    return "unknown"


def _parse_entry_date(entry: dict, target_date: str) -> str:
    for key in ("published", "updated"):
        raw = entry.get(key)
        if not raw:
            continue
        try:
            dt = parsedate_to_datetime(str(raw))
            return dt.astimezone(timezone.utc).strftime("%Y-%m-%d")
        except Exception:
            continue
    return target_date


def _make_article_id(url: str) -> str:
    return hashlib.sha1(url.encode("utf-8")).hexdigest()[:12]


def _normalize_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def _extract_full_text(url: str, rss_summary: str, headline: str) -> tuple[str, str]:
    """Fetch and extract article body via trafilatura, falling back cleanly to RSS text."""
    try:
        resp = requests.get(
            url,
            timeout=NEWS_HTTP_TIMEOUT,
            headers={"User-Agent": USER_AGENT},
            allow_redirects=True,
        )
        if resp.status_code == 200 and resp.text:
            final_url = resp.url or ""
            # Avoid extracting Google News consent/shell HTML as article text.
            if "news.google.com" not in final_url:
                extracted = trafilatura.extract(
                    resp.text,
                    url=final_url,
                    include_comments=False,
                    include_tables=False,
                    favor_precision=True,
                )
                if extracted:
                    text = _WS_RE.sub(" ", extracted).strip()
                    if len(text) >= 180:
                        return text[:4000], "trafilatura"
    except Exception as exc:
        logger.debug("trafilatura fetch skipped for %s: %s", url, exc)

    summary = _strip_html(rss_summary)
    if len(summary) >= 60 and summary.lower() != headline.lower():
        return summary[:2000], "rss_summary"
    if summary:
        return f"{headline}. {summary}"[:2000], "rss_summary"
    return headline, "headline_only"


def _build_google_news_rss_url(query: str, target_date: str) -> str:
    dt = datetime.strptime(target_date, "%Y-%m-%d").date()
    after_str = (dt - timedelta(days=1)).isoformat()
    before_str = (dt + timedelta(days=1)).isoformat()
    full_query = f"({query}) after:{after_str} before:{before_str}"
    return (
        "https://news.google.com/rss/search"
        f"?q={quote_plus(full_query)}&hl=en-US&gl=US&ceid=US:en"
    )


def _fetch_feed_entries(url: str, *, use_cache: bool = True) -> list[dict]:
    if use_cache and url in _FEED_CACHE:
        return list(_FEED_CACHE[url])
    try:
        resp = requests.get(
            url,
            timeout=NEWS_HTTP_TIMEOUT,
            headers={"User-Agent": USER_AGENT},
        )
        resp.raise_for_status()
        parsed = feedparser.parse(resp.content)
        entries = list(parsed.entries or [])
        if use_cache:
            _FEED_CACHE[url] = entries
        return list(entries)
    except Exception as exc:
        logger.warning("Failed fetching RSS feed %s: %s", url, exc)
        return []


def validate_date_not_future(date_str: str) -> date:
    """Validate YYYY-MM-DD format and ensure the requested news date is not in the future."""
    try:
        target = datetime.strptime(date_str, "%Y-%m-%d").date()
    except ValueError as exc:
        raise ValueError(f"Expected date in YYYY-MM-DD format, got '{date_str}'.") from exc

    today = date.today()
    if target > today:
        raise FutureNewsDateError(
            f"Requested news date {date_str} is in the future (today is {today.isoformat()}). "
            "Refusing to fabricate news. Re-run after real articles for that date are published, "
            "or pass explicit past dates via --final-dates."
        )
    return target


def get_cache_path(date_str: str) -> Path:
    return NEWS_CACHE_DIR / f"{date_str}.json"


def _fetch_topic_articles(
    topic: Topic,
    target_date: str,
    target_date_obj: date,
    max_articles: int,
    seen_urls: set[str],
    seen_titles: set[str],
) -> list[NewsArticle]:
    # 1. Prefer direct publisher RSS feeds so trafilatura extracts real full article bodies.
    direct_candidates: list[dict] = []
    for feed_url in PRIMARY_TOPIC_FEEDS[topic]:
        direct_candidates.extend(_fetch_feed_entries(feed_url, use_cache=True))

    collected: list[NewsArticle] = []

    def _consume_candidates(items: list[dict], *, allow_google_fallback: bool) -> None:
        def _sort_key(entry: dict) -> tuple[int, str]:
            pub = _parse_entry_date(entry, target_date)
            return (0, pub) if pub == target_date else (1, pub)

        items.sort(key=_sort_key)

        for entry in items:
            if len(collected) >= max_articles:
                break
            raw_url = str(entry.get("link") or "").strip()
            raw_title = str(entry.get("title") or "").strip()
            if not raw_url or not raw_title:
                continue
            if not allow_google_fallback and "news.google.com" in raw_url:
                continue

            headline = _clean_headline(raw_title, is_google_news="news.google.com" in raw_url)
            title_key = _normalize_key(headline)
            url_key = raw_url.split("?")[0].rstrip("/").lower()
            if not title_key or title_key in seen_titles or url_key in seen_urls:
                continue

            pub_date = _parse_entry_date(entry, target_date)
            try:
                pub_obj = datetime.strptime(pub_date, "%Y-%m-%d").date()
                # Exact match first; allow +/- 1 day for UTC/publisher timezone differences.
                if abs((pub_obj - target_date_obj).days) > 1:
                    continue
            except ValueError:
                continue

            rss_summary = str(entry.get("summary") or entry.get("description") or "")
            full_text, method = _extract_full_text(raw_url, rss_summary, headline)

            if len(full_text) < 40 and len(items) > max_articles * 2:
                continue

            source = _extract_source(entry, raw_title, raw_url)

            article = NewsArticle(
                article_id=_make_article_id(raw_url),
                title=_strip_html(raw_title),
                url=raw_url,
                published_date=pub_date,
                topic=topic,
                headline=headline,
                full_text=full_text,
                source=source,
                extraction_method=method,
            )
            seen_urls.add(url_key)
            seen_titles.add(title_key)
            collected.append(article)

    _consume_candidates(direct_candidates, allow_google_fallback=False)

    # 2. Fall back to date-windowed Google News RSS for historical dates that rotated off direct feeds.
    if len(collected) < max(4, max_articles // 2 + 1):
        search_candidates: list[dict] = []
        for query in TOPIC_SEARCH_QUERIES[topic]:
            rss_url = _build_google_news_rss_url(query, target_date)
            search_candidates.extend(_fetch_feed_entries(rss_url, use_cache=False))
        _consume_candidates(search_candidates, allow_google_fallback=True)

    return collected


def save_daily_news(bundle: DailyNewsBundle) -> Path:
    path = get_cache_path(bundle.date)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".json.tmp")
    tmp_path.write_text(bundle.model_dump_json(indent=2), encoding="utf-8")
    os.replace(tmp_path, path)
    return path


def load_daily_news(date_str: str) -> DailyNewsBundle | None:
    path = get_cache_path(date_str)
    if not path.exists():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    return DailyNewsBundle.model_validate(raw)


def fetch_daily_news(
    date_str: str,
    *,
    min_per_topic: int = 4,
    max_per_topic: int = 7,
    force_refresh: bool = False,
) -> DailyNewsBundle:
    """Fetch and cache real news articles for one day across all four topics."""
    ensure_runtime_dirs()
    if not force_refresh:
        cached = load_daily_news(date_str)
        if cached is not None and cached.article_count >= len(TOPICS):
            logger.info("Loaded cached news for %s (%d articles)", date_str, cached.article_count)
            return cached

    target_date_obj = validate_date_not_future(date_str)
    seen_urls: set[str] = set()
    seen_titles: set[str] = set()
    all_articles: list[NewsArticle] = []
    topic_counts: dict[Topic, int] = {t: 0 for t in TOPICS}

    for topic in TOPICS:
        articles = _fetch_topic_articles(
            topic=topic,
            target_date=date_str,
            target_date_obj=target_date_obj,
            max_articles=max_per_topic,
            seen_urls=seen_urls,
            seen_titles=seen_titles,
        )
        all_articles.extend(articles)
        topic_counts[topic] = len(articles)
        if len(articles) < min_per_topic:
            logger.warning(
                "Only %d/%d articles fetched for topic '%s' on %s",
                len(articles),
                min_per_topic,
                topic,
                date_str,
            )

    if not all_articles:
        raise RuntimeError(
            f"Unable to fetch any real news articles for {date_str}. "
            "Check network connectivity or retry."
        )

    bundle = DailyNewsBundle(
        date=date_str,
        fetched_at=datetime.now(timezone.utc).isoformat(),
        article_count=len(all_articles),
        topic_counts=topic_counts,
        articles=all_articles,
    )
    save_daily_news(bundle)
    logger.info("Cached %d articles for %s: %s", bundle.article_count, date_str, topic_counts)
    return bundle


def filter_news_for_topics(
    articles: Iterable[NewsArticle],
    allowed_topics: Iterable[Topic],
) -> list[NewsArticle]:
    """Return ONLY articles belonging to the persona's allowed topic set."""
    allowed = set(allowed_topics)
    return [article for article in articles if article.topic in allowed]


def format_articles_digest(articles: Iterable[NewsArticle], max_chars_per_article: int = 420) -> str:
    """Format filtered articles into a compact digest for LLM consumption."""
    lines: list[str] = []
    for idx, art in enumerate(articles, start=1):
        snippet = art.full_text[:max_chars_per_article].strip()
        lines.append(
            f"[{idx}] Topic: {art.topic} | Date: {art.published_date} | Source: {art.source}\n"
            f"Headline: {art.headline}\n"
            f"Excerpt: {snippet}\n"
            f"URL: {art.url}"
        )
    return "\n\n".join(lines)


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Fetch and cache one day's news articles.")
    parser.add_argument("date", help="Date in YYYY-MM-DD format")
    parser.add_argument("--refresh", action="store_true", help="Ignore existing cache")
    args = parser.parse_args()
    news = fetch_daily_news(args.date, force_refresh=args.refresh)
    print(f"Cached {news.article_count} articles for {news.date}: {news.topic_counts}")
