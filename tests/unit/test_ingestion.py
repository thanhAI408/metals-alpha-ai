from __future__ import annotations

import pandas as pd
from metals_alpha_ai.connectors.fallback_loader import load_fallback_dataset
from metals_alpha_ai.nlp.dedupe import deduplicate_articles
from metals_alpha_ai.services.orchestrator import PipelineService


def test_fallback_dataset_loads_gold_only(test_settings) -> None:
    dataset = load_fallback_dataset(test_settings.fallback_data_path)

    assert {"prices", "macro", "articles", "events"} <= set(dataset)
    assert set(dataset["prices"]["symbol"]) == {"GLD", "GC=F"}
    assert pd.to_datetime(dataset["prices"]["timestamp"], utc=True).dt.tz is not None


def test_deduplicate_articles_removes_url_and_similar_title(test_settings) -> None:
    articles = load_fallback_dataset(test_settings.fallback_data_path)["articles"].head(2).copy()
    duplicate = articles.iloc[[0]].copy()
    duplicate["article_id"] = "duplicate"
    duplicate["title"] = articles.iloc[0]["title"].upper()
    frame = pd.concat([articles, duplicate], ignore_index=True)

    deduped = deduplicate_articles(frame)

    assert len(deduped) == 2
    assert deduped["article_id"].is_unique


def test_service_ingest_writes_core_and_derived_tables(service: PipelineService) -> None:
    result = service.run_ingest(live=False)

    assert result.used_fallback is True
    assert result.prices > 0
    assert result.deduped_articles > 0
    assert not service.store.read_table("feature_store").empty
    assert not service.store.read_table("article_classifications").empty


def test_live_ingest_preserves_history_and_upserts_new_rows(
    service: PipelineService, monkeypatch
) -> None:
    fallback = load_fallback_dataset(service.settings.fallback_data_path)
    service.run_ingest(live=False)

    original_prices = service.store.read_table("prices")
    original_macro = service.store.read_table("macro")
    original_articles = service.store.read_table("articles")
    original_events = service.store.read_table("events")

    live_prices = fallback["prices"].groupby("symbol", as_index=False).tail(1).copy()
    live_prices["timestamp"] = pd.to_datetime(
        live_prices["timestamp"], utc=True
    ) + pd.Timedelta(days=1)
    live_prices["source"] = "live_price_test"
    live_macro = fallback["macro"].groupby("series_id", as_index=False).tail(1).copy()
    live_macro["timestamp"] = pd.to_datetime(
        live_macro["timestamp"], utc=True
    ) + pd.Timedelta(days=1)
    live_macro["source"] = "live_macro_test"
    live_articles = fallback["articles"].head(2).copy()
    live_articles["article_id"] = ["live_article_1", "live_article_2"]
    live_articles["title"] = [
        "Federal Reserve cuts rates and gold demand rises",
        "Mine shutdown reduces global gold supply",
    ]
    live_articles["url"] = ["https://example.com/live-gold-1", "https://example.com/live-gold-2"]
    live_articles["summary"] = [
        "Lower real yields lift investment demand for gold.",
        "A major producer reports a prolonged mine closure and lower output.",
    ]
    live_articles["body"] = live_articles["summary"]
    live_articles["published_at"] = pd.to_datetime(
        live_articles["published_at"], utc=True
    ) + pd.Timedelta(days=1)
    live_articles["source"] = "live_news_test"
    live_events = fallback["events"].tail(1).copy()
    live_events["timestamp"] = pd.to_datetime(
        live_events["timestamp"], utc=True
    ) + pd.Timedelta(days=1)
    live_events["event"] = "Unique live event"

    def fetch_live(*_args):
        return live_prices, live_macro, live_articles, live_events, []

    monkeypatch.setattr(service, "_fetch_live", fetch_live)
    result = service.run_ingest(live=True)

    assert result.used_fallback is False
    stored_prices = service.store.read_table("prices")
    stored_macro = service.store.read_table("macro")
    stored_articles = service.store.read_table("articles")
    stored_events = service.store.read_table("events")
    assert len(stored_prices) == len(original_prices) + len(live_prices)
    assert len(stored_macro) == len(original_macro) + len(live_macro)
    assert len(stored_articles) == len(original_articles) + len(live_articles)
    assert len(stored_events) == len(original_events) + len(live_events)
    assert set(original_prices["source"]) | {"live_price_test"} <= set(
        stored_prices["source"]
    )
    assert set(original_macro["source"]) | {"live_macro_test"} <= set(
        stored_macro["source"]
    )
    assert set(original_articles["source"]) | {"live_news_test"} <= set(
        stored_articles["source"]
    )
