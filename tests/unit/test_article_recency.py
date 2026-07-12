from __future__ import annotations

from datetime import UTC, datetime

import pandas as pd


def test_top_impact_articles_excludes_stale_articles(service) -> None:
    as_of = datetime(2026, 7, 8, tzinfo=UTC)
    articles = pd.DataFrame(
        [
            {
                "article_id": "old",
                "published_at": "2025-02-02T14:00:00Z",
                "title": "Old gold ETF outflows resume as yields rise",
                "url": "https://example.test/old",
                "source": "test",
            },
            {
                "article_id": "recent",
                "published_at": "2026-07-06T14:00:00Z",
                "title": "Central bank gold buying supports bullion",
                "url": "https://example.test/recent",
                "source": "test",
            },
        ]
    )
    classifications = pd.DataFrame(
        [
            {
                "article_id": "old",
                "label_gold": "bearish_gold",
                "relevance_gold": 1.0,
                "sentiment_score": -0.99,
                "gold_confidence": 0.99,
                "gold_main_driver": "etf_flow",
                "gold_secondary_driver": "usd_real_yield",
                "driver_tags": '["etf_flow", "usd_real_yield"]',
            },
            {
                "article_id": "recent",
                "label_gold": "bullish_gold",
                "relevance_gold": 0.8,
                "sentiment_score": 0.8,
                "gold_confidence": 0.8,
                "gold_main_driver": "central_bank",
                "gold_secondary_driver": None,
                "driver_tags": '["central_bank"]',
            },
        ]
    )
    feature_store = pd.DataFrame(
        [
            {
                "timestamp": as_of,
                "symbol": "GLD",
                "close": 200.0,
            }
        ]
    )

    service.store.write_table("articles", articles, key_columns=["article_id"])
    service.store.write_table(
        "article_classifications",
        classifications,
        key_columns=["article_id"],
        sort_columns=("article_id",),
    )
    service.store.write_table("feature_store", feature_store, key_columns=["timestamp", "symbol"])

    impact = service.top_impact_articles(symbol="GLD", limit=10, lookback_days=14)

    assert [article["article_id"] for article in impact] == ["recent"]
