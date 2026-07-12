from __future__ import annotations

import pandas as pd
from metals_alpha_ai.connectors.fallback_loader import load_fallback_dataset
from metals_alpha_ai.features.article_features import build_article_feature_table, classify_articles
from metals_alpha_ai.features.feature_store import build_feature_store
from metals_alpha_ai.features.labels import create_labels


def test_feature_store_and_labels_include_required_horizons(test_settings) -> None:
    dataset = load_fallback_dataset(test_settings.fallback_data_path)
    classifications = classify_articles(dataset["articles"])
    article_features = build_article_feature_table(dataset["articles"], classifications)
    feature_store = build_feature_store(
        dataset["prices"], dataset["macro"], article_features, events=dataset["events"]
    )
    labels = create_labels(feature_store)

    assert not feature_store.empty
    assert "atr_pct_14" in feature_store.columns
    assert "rsi_14" in feature_store.columns
    assert "sma_20_50_spread" in feature_store.columns
    assert "return_20d" in feature_store.columns
    assert "volume_zscore_20" in feature_store.columns
    assert any(column.startswith("cross_GC_F_") for column in feature_store.columns)
    assert any(column.startswith("macro_DGS10") for column in feature_store.columns)
    assert "news_1d_news_volume" in feature_store.columns
    assert "news_1d_source_diversity" in feature_store.columns
    assert "news_1d_topic_novelty_score" in feature_store.columns
    assert "event_cpi_within_24h" in feature_store.columns
    assert "event_fomc_within_48h" in feature_store.columns
    assert "direction_1d" in labels.columns
    assert "strong_up_5d" in labels.columns
    assert set(labels["symbol"]) == {"GLD", "GC=F"}


def test_macro_and_article_features_are_available_next_daily_bar() -> None:
    prices = pd.DataFrame(
        [
            {
                "timestamp": "2025-01-02T00:00:00Z",
                "symbol": "GLD",
                "open": 100.0,
                "high": 101.0,
                "low": 99.0,
                "close": 100.0,
                "adj_close": 100.0,
                "volume": 1000,
                "source": "test",
                "source_timezone": "UTC",
            },
            {
                "timestamp": "2025-01-03T00:00:00Z",
                "symbol": "GLD",
                "open": 100.0,
                "high": 102.0,
                "low": 99.0,
                "close": 101.0,
                "adj_close": 101.0,
                "volume": 1000,
                "source": "test",
                "source_timezone": "UTC",
            },
        ]
    )
    macro = pd.DataFrame(
        [
            {
                "timestamp": "2025-01-02T00:00:00Z",
                "series_id": "DGS10",
                "value": 4.25,
                "source": "test",
                "source_timezone": "UTC",
            }
        ]
    )
    articles = pd.DataFrame(
        [
            {
                "article_id": "a1",
                "published_at": "2025-01-02T14:00:00Z",
                "title": "China expands gold reserves again",
                "url": "https://example.test/a1",
                "source": "test",
                "summary": "central bank buying",
                "body": "",
                "source_timezone": "UTC",
            },
            {
                "article_id": "a1",
                "published_at": "2025-01-02T14:05:00Z",
                "title": "China expands gold reserves again duplicate",
                "url": "https://example.test/a1-dup",
                "source": "test",
                "summary": "central bank buying",
                "body": "",
                "source_timezone": "UTC",
            },
        ]
    )
    classifications = pd.DataFrame(
        [
            {
                "article_id": "a1",
                "relevance_gold": 1.0,
                "label_gold": "bullish_gold",
                "driver_tags": '["central_bank"]',
                "sentiment_score": 0.8,
                "gold_confidence": 0.8,
                "gold_main_driver": "central_bank",
                "gold_secondary_driver": None,
            }
        ]
    )
    article_features = build_article_feature_table(articles, classifications)
    feature_store = build_feature_store(prices, macro, article_features)

    jan_2 = feature_store.loc[feature_store["timestamp"] == pd.Timestamp("2025-01-02T00:00:00Z")]
    jan_3 = feature_store.loc[feature_store["timestamp"] == pd.Timestamp("2025-01-03T00:00:00Z")]

    assert float(jan_2["macro_DGS10"].iloc[0]) == 0.0
    assert float(jan_2.get("news_1d_article_count", pd.Series([0.0])).iloc[0]) == 0.0
    assert float(jan_3["macro_DGS10"].iloc[0]) == 4.25
    assert float(jan_3["news_1d_article_count"].iloc[0]) == 1.0
