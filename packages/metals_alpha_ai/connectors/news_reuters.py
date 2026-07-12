from __future__ import annotations

from datetime import datetime

import pandas as pd
from metals_alpha_ai.utils.text import stable_hash
from metals_alpha_ai.utils.time import to_utc_timestamp


class ReutersRSSProvider:
    """Reuters RSS parsing adapter. Query filtering is applied after feed parsing."""

    name = "reuters_rss"

    def __init__(self, feed_url: str) -> None:
        self.feed_url = feed_url

    def fetch_articles(self, query: str, start: datetime, end: datetime) -> pd.DataFrame:
        try:
            import feedparser
        except ImportError as exc:  # pragma: no cover - dependency is declared
            raise RuntimeError("feedparser is required for Reuters RSS ingestion") from exc

        parsed = feedparser.parse(self.feed_url)
        start_utc = to_utc_timestamp(start)
        end_utc = to_utc_timestamp(end)
        rows: list[dict[str, object]] = []
        query_terms = [term.lower() for term in query.split() if term.strip()]
        for entry in parsed.entries:
            published = getattr(entry, "published", None) or getattr(entry, "updated", None)
            if not published:
                continue
            published_at_ts = to_utc_timestamp(published)
            if not (start_utc <= published_at_ts <= end_utc):
                continue
            published_at = published_at_ts.to_pydatetime()
            title = str(getattr(entry, "title", ""))
            summary = str(getattr(entry, "summary", ""))
            haystack = f"{title} {summary}".lower()
            if query_terms and not any(term in haystack for term in query_terms):
                continue
            url = str(getattr(entry, "link", ""))
            rows.append(
                {
                    "article_id": stable_hash(url or title, "reuters_"),
                    "published_at": published_at,
                    "title": title,
                    "url": url,
                    "summary": summary,
                    "body": "",
                    "source": self.name,
                    "source_timezone": "UTC",
                    "provider_metadata": {"feed_url": self.feed_url},
                }
            )
        return pd.DataFrame(rows)
