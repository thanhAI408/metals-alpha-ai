from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from metals_alpha_ai.connectors.fallback_loader import load_fallback_dataset
from metals_alpha_ai.utils.text import stable_hash
from metals_alpha_ai.utils.time import to_utc_timestamp


class LocalFallbackNewsProvider:
    name = "local_fallback"

    def __init__(self, fallback_path: Path) -> None:
        self.fallback_path = fallback_path

    def fetch_articles(self, query: str, start: datetime, end: datetime) -> pd.DataFrame:
        del query
        articles = load_fallback_dataset(self.fallback_path)["articles"]
        if articles.empty:
            return articles
        start_utc = to_utc_timestamp(start)
        end_utc = to_utc_timestamp(end)
        published_at = pd.to_datetime(articles["published_at"], utc=True)
        mask = (published_at >= start_utc) & (published_at <= end_utc)
        return articles.loc[mask].copy()


class NewsAPIProvider:
    name = "newsapi"

    def __init__(self, api_key: str, endpoint: str = "https://newsapi.org/v2/everything") -> None:
        self.api_key = api_key
        self.endpoint = endpoint

    def fetch_articles(self, query: str, start: datetime, end: datetime) -> pd.DataFrame:
        response = requests.get(
            self.endpoint,
            params={
                "q": query,
                "from": start.isoformat(),
                "to": end.isoformat(),
                "language": "en",
                "sortBy": "publishedAt",
                "pageSize": 100,
                "apiKey": self.api_key,
            },
            timeout=30,
        )
        response.raise_for_status()
        articles = response.json().get("articles", [])
        return _rows_from_newsapi(articles, self.name)


class GDELTProvider:
    name = "gdelt"

    def __init__(self, base_url: str) -> None:
        self.base_url = base_url

    def fetch_articles(self, query: str, start: datetime, end: datetime) -> pd.DataFrame:
        response = requests.get(
            self.base_url,
            params={
                "query": query,
                "mode": "ArtList",
                "format": "json",
                "maxrecords": 100,
                "startdatetime": start.strftime("%Y%m%d%H%M%S"),
                "enddatetime": end.strftime("%Y%m%d%H%M%S"),
            },
            timeout=30,
        )
        response.raise_for_status()
        rows = []
        for item in response.json().get("articles", []):
            url = str(item.get("url", ""))
            title = str(item.get("title", ""))
            rows.append(
                {
                    "article_id": stable_hash(url or title, "gdelt_"),
                    "published_at": to_utc_timestamp(item.get("seendate", start)).to_pydatetime(),
                    "title": title,
                    "url": url,
                    "summary": str(item.get("seendate", "")),
                    "body": "",
                    "source": self.name,
                    "source_timezone": "UTC",
                    "provider_metadata": item,
                }
            )
        return pd.DataFrame(rows)


class EventRegistryProvider:
    name = "eventregistry"

    def __init__(
        self, api_key: str, endpoint: str = "https://eventregistry.org/api/v1/article/getArticles"
    ) -> None:
        self.api_key = api_key
        self.endpoint = endpoint

    def fetch_articles(self, query: str, start: datetime, end: datetime) -> pd.DataFrame:
        response = requests.get(
            self.endpoint,
            params={
                "keyword": query,
                "dateStart": start.date().isoformat(),
                "dateEnd": end.date().isoformat(),
                "lang": "eng",
                "articlesSortBy": "date",
                "articlesCount": 100,
                "apiKey": self.api_key,
            },
            timeout=30,
        )
        response.raise_for_status()
        articles = response.json().get("articles", {}).get("results", [])
        return _rows_from_eventregistry(articles, self.name)


class NewsProviderRegistry:
    def __init__(self, providers: list[Any]) -> None:
        self.providers = providers

    def fetch_all(
        self, query: str, start: datetime, end: datetime
    ) -> tuple[pd.DataFrame, list[str]]:
        frames: list[pd.DataFrame] = []
        warnings: list[str] = []
        for provider in self.providers:
            try:
                frame = provider.fetch_articles(query, start, end)
            except Exception as exc:  # noqa: BLE001 - provider failures should not kill MVP ingestion
                warnings.append(f"{provider.name}: {_sanitize_warning(str(exc))}")
                continue
            if not frame.empty:
                frames.append(frame)
        if not frames:
            return pd.DataFrame(), warnings
        return pd.concat(frames, ignore_index=True), warnings


def _rows_from_newsapi(articles: list[dict[str, Any]], source: str) -> pd.DataFrame:
    rows = []
    for item in articles:
        url = str(item.get("url", ""))
        title = str(item.get("title", ""))
        rows.append(
            {
                "article_id": stable_hash(url or title, f"{source}_"),
                "published_at": to_utc_timestamp(item.get("publishedAt")).to_pydatetime(),
                "title": title,
                "url": url,
                "summary": str(item.get("description") or ""),
                "body": str(item.get("content") or ""),
                "source": source,
                "source_timezone": "UTC",
                "provider_metadata": {"source": item.get("source")},
            }
        )
    return pd.DataFrame(rows)


def _rows_from_eventregistry(articles: list[dict[str, Any]], source: str) -> pd.DataFrame:
    rows = []
    for item in articles:
        url = str(item.get("url", ""))
        title = str(item.get("title", ""))
        rows.append(
            {
                "article_id": stable_hash(url or title, f"{source}_"),
                "published_at": to_utc_timestamp(item.get("dateTime")).to_pydatetime(),
                "title": title,
                "url": url,
                "summary": str(item.get("body") or "")[:500],
                "body": str(item.get("body") or ""),
                "source": source,
                "source_timezone": "UTC",
                "provider_metadata": item,
            }
        )
    return pd.DataFrame(rows)


def _sanitize_warning(message: str) -> str:
    return re.sub(
        r"([?&](?:apiKey|api_key|apikey|token|key)=)[^&\s]+",
        r"\1***",
        message,
        flags=re.IGNORECASE,
    )
