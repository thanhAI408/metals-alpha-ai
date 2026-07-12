from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from typing import Any

import pandas as pd

from metals_alpha_ai.backtesting.engine import run_backtest
from metals_alpha_ai.connectors.fallback_loader import load_fallback_dataset
from metals_alpha_ai.connectors.fred_connector import FredMacroConnector
from metals_alpha_ai.connectors.news_providers import (
    EventRegistryProvider,
    GDELTProvider,
    LocalFallbackNewsProvider,
    NewsAPIProvider,
    NewsProviderRegistry,
)
from metals_alpha_ai.connectors.news_reuters import ReutersRSSProvider
from metals_alpha_ai.connectors.yfinance_connector import YFinancePriceConnector
from metals_alpha_ai.features.article_features import build_article_feature_table, classify_articles
from metals_alpha_ai.features.feature_store import FEATURE_SCHEMA_VERSION, build_feature_store
from metals_alpha_ai.modeling.explainability import (
    decision_policy,
    explain_feature,
    explain_model_family,
    metric_definitions,
)
from metals_alpha_ai.modeling.explanations import explain_feature_row
from metals_alpha_ai.modeling.predict import predict_history, predict_latest_signals
from metals_alpha_ai.modeling.quality import model_quality_report
from metals_alpha_ai.modeling.readiness import readiness_issue, readiness_status, score_checks
from metals_alpha_ai.modeling.training import load_bundles, train_all_horizons
from metals_alpha_ai.nlp.dedupe import deduplicate_articles
from metals_alpha_ai.schemas import (
    BacktestAssumptions,
    BacktestReport,
    IngestResult,
    PredictionSignal,
    TrainResult,
)
from metals_alpha_ai.settings import Settings
from metals_alpha_ai.storage.duckdb_store import DuckDBStore
from metals_alpha_ai.utils.time import to_utc_timestamp

DATA_TABLES = {
    "prices",
    "macro",
    "articles",
    "article_classifications",
    "article_features",
    "feature_store",
    "predictions",
    "events",
}
GOLD_TARGET_SYMBOL = "GLD"


class PipelineService:
    def __init__(self, settings: Settings, store: DuckDBStore | None = None) -> None:
        self.settings = settings
        self.store = store or DuckDBStore(settings)
        self.store.initialize()

    def run_ingest(
        self,
        live: bool = False,
        start: datetime | None = None,
        end: datetime | None = None,
    ) -> IngestResult:
        end_utc = to_utc_timestamp(end or datetime.now(UTC)).to_pydatetime()
        lookback_days = max(30, self.settings.live_lookback_days)
        start_utc = to_utc_timestamp(
            start or (end_utc - timedelta(days=lookback_days))
        ).to_pydatetime()
        warnings: list[str] = []
        used_fallback = not live

        if live:
            prices, macro, articles, events, live_warnings = self._fetch_live(start_utc, end_utc)
            warnings.extend(live_warnings)
            if prices.empty or macro.empty or articles.empty:
                fallback = load_fallback_dataset(self.settings.fallback_data_path)
                prices = prices if not prices.empty else fallback["prices"]
                macro = macro if not macro.empty else fallback["macro"]
                articles = articles if not articles.empty else fallback["articles"]
                events = events if not events.empty else fallback["events"]
                used_fallback = True
                warnings.append(
                    "live ingestion incomplete; filled missing tables from local fallback"
                )
        else:
            fallback = load_fallback_dataset(self.settings.fallback_data_path)
            prices = fallback["prices"]
            macro = fallback["macro"]
            articles = fallback["articles"]
            events = fallback["events"]

        prices = _gold_price_rows(prices, self.settings.price_symbols)
        deduped_articles = deduplicate_articles(articles)
        if live:
            prices_to_store = _merge_table_history(
                _gold_price_rows(
                    self.store.read_table("prices"), self.settings.price_symbols
                ),
                prices,
                key_columns=["timestamp", "symbol"],
            )
            macro_to_store = _merge_table_history(
                self.store.read_table("macro"),
                macro,
                key_columns=["timestamp", "series_id"],
            )
            articles_to_store = _merge_article_history(
                self.store.read_table("articles"), deduped_articles
            )
            events_to_store = _merge_table_history(
                self.store.read_table("events"),
                events,
                key_columns=["timestamp", "event"],
            )
        else:
            prices_to_store = prices
            macro_to_store = macro
            articles_to_store = deduped_articles
            events_to_store = events

        self.store.replace_table(
            "prices", prices_to_store, key_columns=["timestamp", "symbol"]
        )
        self.store.replace_table(
            "macro", macro_to_store, key_columns=["timestamp", "series_id"]
        )
        self.store.replace_table(
            "articles", articles_to_store, key_columns=["article_id"]
        )
        self.store.replace_table(
            "events", events_to_store, key_columns=["timestamp", "event"]
        )
        self.refresh_derived_tables()

        return IngestResult(
            prices=len(prices),
            macro=len(macro),
            raw_articles=len(articles),
            deduped_articles=len(deduped_articles),
            used_fallback=used_fallback,
            warnings=warnings,
        )

    def refresh_derived_tables(self) -> pd.DataFrame:
        prices = self.store.read_table("prices")
        macro = self.store.read_table("macro")
        articles = self.store.read_table("articles")
        events = self.store.read_table("events")
        if prices.empty:
            return pd.DataFrame()

        classifications = classify_articles(articles) if not articles.empty else pd.DataFrame()
        article_features = (
            build_article_feature_table(articles, classifications)
            if not classifications.empty
            else pd.DataFrame()
        )
        feature_store = build_feature_store(prices, macro, article_features, events=events)

        if not classifications.empty:
            self.store.replace_table(
                "article_classifications", classifications, key_columns=["article_id"]
            )
        else:
            self.store.replace_table("article_classifications", classifications, key_columns=[])
        if not article_features.empty:
            self.store.replace_table(
                "article_features",
                article_features,
                key_columns=["timestamp", "symbol", "window"],
            )
        else:
            self.store.replace_table("article_features", article_features, key_columns=[])
        if not feature_store.empty:
            self.store.replace_table(
                "feature_store", feature_store, key_columns=["timestamp", "symbol"]
            )
        else:
            self.store.replace_table("feature_store", feature_store, key_columns=[])
        return feature_store

    def train(self, symbol: str = "GLD") -> TrainResult:
        symbol = _require_gold_target(symbol)
        feature_store = self._ensure_feature_store()
        return train_all_horizons(feature_store, self.settings, symbol=symbol)

    def latest_predictions(self, symbol: str = "GLD") -> list[PredictionSignal]:
        symbol = _require_gold_target(symbol)
        feature_store = self._ensure_feature_store()
        bundles = self._ensure_bundles(symbol)
        events = self.store.read_table("events")
        signals = predict_latest_signals(
            feature_store, bundles, self.settings, symbol=symbol, events=events
        )
        as_of = max((signal.timestamp for signal in signals), default=None)
        latest_feature = (
            feature_store.loc[feature_store["symbol"] == symbol].sort_values("timestamp").tail(1)
        )
        impact = (
            self.top_impact_articles(symbol=symbol, limit=4, as_of=as_of)
            if _row_has_active_news(latest_feature)
            else []
        )
        impact_drivers = _unique_driver_tags(impact)
        for signal in signals:
            signal.top_articles = impact[:3]
            if not signal.top_drivers:
                signal.top_drivers = impact_drivers[:5]
        return signals

    def historical_predictions(self, symbol: str = "GLD") -> pd.DataFrame:
        symbol = _require_gold_target(symbol)
        feature_store = self._ensure_feature_store()
        bundles = self._ensure_bundles(symbol)
        predictions = predict_history(feature_store, bundles, symbol=symbol)
        if not predictions.empty:
            self.store.replace_table(
                "predictions",
                predictions,
                key_columns=["timestamp", "symbol", "horizon"],
            )
        else:
            self.store.replace_table("predictions", predictions, key_columns=[])
        return predictions

    def top_impact_articles(
        self,
        symbol: str = "GLD",
        limit: int = 10,
        as_of: object | None = None,
        lookback_days: int | None = None,
    ) -> list[dict[str, Any]]:
        symbol = _require_gold_target(symbol)
        articles = self.store.read_table("articles")
        classifications = self.store.read_table("article_classifications")
        if articles.empty or classifications.empty:
            return []
        merged = articles.merge(classifications, on="article_id", how="inner")
        merged["published_at"] = pd.to_datetime(merged["published_at"], utc=True)
        as_of_timestamp = self._article_as_of_timestamp(symbol, as_of)
        lookback = lookback_days or self.settings.news_impact_lookback_days
        start_timestamp = as_of_timestamp - pd.Timedelta(days=lookback)
        merged = merged.loc[
            (merged["published_at"] > start_timestamp)
            & (merged["published_at"] <= as_of_timestamp)
        ].copy()
        if merged.empty:
            return []
        relevance_column = "relevance_gold"
        label_column = "label_gold"
        merged[relevance_column] = pd.to_numeric(
            merged[relevance_column], errors="coerce"
        ).fillna(0.0)
        merged["sentiment_score"] = pd.to_numeric(
            merged["sentiment_score"], errors="coerce"
        ).fillna(0.0)
        merged = merged.loc[merged[relevance_column] >= 0.15].copy()
        if merged.empty:
            return []
        merged["impact_score"] = (
            merged[relevance_column] * merged["sentiment_score"].abs()
        )
        merged = merged.loc[merged["impact_score"] > 0].copy()
        if merged.empty:
            return []
        merged = merged.sort_values(
            ["impact_score", "published_at"], ascending=[False, False]
        ).head(limit)
        return [
            {
                "article_id": str(row["article_id"]),
                "published_at": pd.Timestamp(row["published_at"]).isoformat(),
                "title": str(row["title"]),
                "url": str(row["url"]),
                "source": str(row["source"]),
                "summary": _text_snippet(row.get("summary", "")),
                "body_snippet": _text_snippet(row.get("body", ""), max_length=360),
                "label": str(row[label_column]),
                "polarity": _label_to_polarity(str(row[label_column])),
                "confidence": float(
                    row.get("gold_confidence", abs(row.get("sentiment_score", 0.0)))
                ),
                "topic": str(row.get("gold_main_driver", "other")),
                "topic_plain": _driver_plain_name(str(row.get("gold_main_driver", "other"))),
                "secondary_topic": row.get("gold_secondary_driver"),
                "driver_tags": _parse_driver_tags(row.get("driver_tags", "[]")),
                "impact_score": float(row["impact_score"]),
                "impact_direction": _impact_direction(str(row[label_column])),
                "impact_explanation": _article_impact_explanation(row, label_column),
                "explanation": _article_explanation(row),
            }
            for row in merged.to_dict("records")
        ]

    def recent_articles(
        self,
        symbol: str = "GLD",
        limit: int = 100,
        as_of: object | None = None,
        lookback_days: int | None = None,
        min_relevance: float = 0.0,
    ) -> list[dict[str, Any]]:
        symbol = _require_gold_target(symbol)
        merged = self._merged_article_classifications(symbol, as_of, lookback_days)
        if merged.empty:
            return []

        relevance_column = "relevance_gold"
        label_column = "label_gold"
        merged[relevance_column] = pd.to_numeric(
            merged[relevance_column], errors="coerce"
        ).fillna(0.0)
        merged["sentiment_score"] = pd.to_numeric(
            merged["sentiment_score"], errors="coerce"
        ).fillna(0.0)
        merged["impact_score"] = (
            merged[relevance_column] * merged["sentiment_score"].abs()
        )
        merged = merged.loc[merged[relevance_column] >= min_relevance].copy()
        if merged.empty:
            return []

        merged = merged.sort_values(
            ["published_at", "impact_score"], ascending=[False, False]
        ).head(limit)
        return [
            _article_payload(row, label_column)
            for row in merged.to_dict("records")
        ]

    def article_stats(
        self,
        symbol: str = "GLD",
        as_of: object | None = None,
        lookback_days: int | None = None,
    ) -> dict[str, Any]:
        symbol = _require_gold_target(symbol)
        merged = self._merged_article_classifications(symbol, as_of, lookback_days)
        if merged.empty:
            return {
                "symbol": symbol,
                "raw_articles": 0,
                "classified_articles": 0,
                "relevant_articles": 0,
                "top_impact_articles": 0,
                "by_source": {},
                "by_label": {},
                "by_driver": {},
                "time_range": {},
            }

        relevance_column = "relevance_gold"
        label_column = "label_gold"
        merged[relevance_column] = pd.to_numeric(
            merged[relevance_column], errors="coerce"
        ).fillna(0.0)
        merged["sentiment_score"] = pd.to_numeric(
            merged["sentiment_score"], errors="coerce"
        ).fillna(0.0)
        merged["impact_score"] = (
            merged[relevance_column] * merged["sentiment_score"].abs()
        )
        relevant = merged.loc[merged[relevance_column] >= 0.15]
        top_impact = relevant.loc[relevant["impact_score"] > 0]
        return {
            "symbol": symbol,
            "raw_articles": int(len(merged)),
            "classified_articles": int(merged["article_id"].nunique()),
            "relevant_articles": int(len(relevant)),
            "top_impact_articles": int(len(top_impact)),
            "by_source": _value_counts(merged, "source"),
            "by_label": _value_counts(merged, label_column),
            "by_driver": _value_counts(merged, "gold_main_driver"),
            "time_range": {
                "start": pd.Timestamp(merged["published_at"].min()).isoformat(),
                "end": pd.Timestamp(merged["published_at"].max()).isoformat(),
            },
            "filter_rules": {
                "top_impact": "relevance >= 0.15 and impact_score > 0",
                "impact_score": "relevance * abs(sentiment_score)",
            },
        }

    def _merged_article_classifications(
        self,
        symbol: str,
        as_of: object | None = None,
        lookback_days: int | None = None,
    ) -> pd.DataFrame:
        _require_gold_target(symbol)
        articles = self.store.read_table("articles")
        classifications = self.store.read_table("article_classifications")
        if articles.empty or classifications.empty:
            return pd.DataFrame()
        merged = articles.merge(classifications, on="article_id", how="inner")
        merged["published_at"] = pd.to_datetime(merged["published_at"], utc=True)
        as_of_timestamp = (
            to_utc_timestamp(as_of) if as_of is not None else pd.Timestamp.now(tz=UTC)
        )
        lookback = lookback_days or self.settings.news_impact_lookback_days
        start_timestamp = as_of_timestamp - pd.Timedelta(days=lookback)
        return merged.loc[
            (merged["published_at"] > start_timestamp)
            & (merged["published_at"] <= as_of_timestamp)
        ].copy()

    def latest_explanations(self, symbol: str = "GLD") -> dict[str, Any]:
        symbol = _require_gold_target(symbol)
        feature_store = self._ensure_feature_store()
        bundles = self._ensure_bundles(symbol)
        latest = (
            feature_store.loc[feature_store["symbol"] == symbol].sort_values("timestamp").tail(1)
        )
        if latest.empty:
            return {}
        explanations = {
            horizon: explain_feature_row(bundle, latest) for horizon, bundle in bundles.items()
        }
        quality = self.model_quality(symbol=symbol)
        return {
            "timestamp": pd.Timestamp(latest["timestamp"].iloc[0]).isoformat(),
            "symbol": symbol,
            "plain_summary": _plain_latest_summary(symbol, quality),
            "feature_explanations": explanations,
            "driver_decomposition": _driver_decomposition(latest),
            "top_articles": self.top_impact_articles(
                symbol=symbol,
                limit=5,
                as_of=latest["timestamp"].iloc[0],
            ),
            "model_quality": quality,
        }

    def _article_as_of_timestamp(self, symbol: str, as_of: object | None = None) -> pd.Timestamp:
        symbol = _require_gold_target(symbol)
        if as_of is not None:
            return to_utc_timestamp(as_of)

        feature_store = self.store.read_table("feature_store")
        if not feature_store.empty and {"timestamp", "symbol"}.issubset(feature_store.columns):
            symbol_rows = feature_store.loc[feature_store["symbol"] == symbol]
            if not symbol_rows.empty:
                return to_utc_timestamp(symbol_rows["timestamp"].max())

        return pd.Timestamp.now(tz=UTC)

    def data_health(self) -> dict[str, Any]:
        tables = {}
        freshness_as_of = self._article_as_of_timestamp(self.settings.primary_symbol)
        for table, timestamp_column in [
            ("prices", "timestamp"),
            ("macro", "timestamp"),
            ("articles", "published_at"),
            ("article_classifications", None),
            ("article_features", "timestamp"),
            ("feature_store", "timestamp"),
            ("predictions", "timestamp"),
            ("events", "timestamp"),
        ]:
            frame = self.store.read_table(table)
            latest = None
            age_days = None
            status = "ok" if not frame.empty else "missing"
            if not frame.empty and timestamp_column and timestamp_column in frame.columns:
                latest_timestamp = pd.Timestamp(
                    pd.to_datetime(frame[timestamp_column], utc=True).max()
                )
                latest = latest_timestamp.isoformat()
                age_days = max(0.0, float((freshness_as_of - latest_timestamp).days))
                if table in {"articles", "article_features", "events"} and latest_timestamp < (
                    freshness_as_of - pd.Timedelta(days=self.settings.news_impact_lookback_days)
                ):
                    status = "stale"
            tables[table] = {
                "rows": int(len(frame)),
                "latest_timestamp": latest,
                "status": status,
                "age_days": age_days,
            }

        model_version = None
        latest_path = self.settings.model_dir / self.settings.primary_symbol.lower() / "latest.json"
        if latest_path.exists():
            try:
                model_version = json.loads(latest_path.read_text(encoding="utf-8")).get("version")
            except json.JSONDecodeError:
                model_version = None

        return {
            "checked_at": datetime.now(UTC).isoformat(),
            "primary_symbol": self.settings.primary_symbol,
            "model_version": model_version,
            "tables": tables,
        }

    def data_table(
        self,
        table: str,
        limit: int = 100,
        symbol: str | None = None,
        source: str | None = None,
        series_id: str | None = None,
    ) -> dict[str, Any]:
        if table not in DATA_TABLES:
            allowed = ", ".join(sorted(DATA_TABLES))
            raise ValueError(f"Unsupported table '{table}'. Allowed tables: {allowed}")

        frame = self.store.read_table(table)
        total_rows = int(len(frame))
        if frame.empty:
            return {
                "table": table,
                "total_rows": 0,
                "filtered_rows": 0,
                "returned_rows": 0,
                "columns": [],
                "rows": [],
            }

        filtered = frame.copy()
        if symbol and symbol not in self.settings.price_symbols:
            raise ValueError(
                f"Gold-only mode only exposes symbols: {', '.join(self.settings.price_symbols)}"
            )
        if symbol and "symbol" in filtered.columns:
            filtered = filtered.loc[filtered["symbol"].astype(str) == symbol]
        if source and "source" in filtered.columns:
            filtered = filtered.loc[filtered["source"].astype(str) == source]
        if series_id and "series_id" in filtered.columns:
            filtered = filtered.loc[filtered["series_id"].astype(str) == series_id]

        sort_column = _table_time_column(filtered)
        if sort_column:
            filtered[sort_column] = pd.to_datetime(filtered[sort_column], utc=True)
            filtered = filtered.sort_values(sort_column, ascending=False)

        limited = filtered.head(limit).copy()
        return {
            "table": table,
            "total_rows": total_rows,
            "filtered_rows": int(len(filtered)),
            "returned_rows": int(len(limited)),
            "columns": list(limited.columns),
            "rows": _records_for_api(limited),
        }

    def data_provenance(self) -> dict[str, Any]:
        health = self.data_health()
        tables = health.get("tables", {})
        return {
            "summary": (
                "Pipeline dùng giá từ yfinance, macro từ FRED, tin từ Reuters RSS/GDELT/"
                "NewsAPI/EventRegistry nếu có key, và fallback JSON khi API thiếu dữ liệu."
            ),
            "storage": {
                "engine": "DuckDB + Parquet",
                "duckdb_path": str(self.settings.duckdb_path),
                "parquet_dir": str(self.settings.parquet_dir),
            },
            "sources": [
                _source_payload(
                    "Giá thị trường",
                    "yfinance",
                    ["GLD", "GC=F"],
                    ["prices"],
                    tables,
                    "Cập nhật theo ngày giao dịch khi chạy ingest live.",
                ),
                _source_payload(
                    "Vĩ mô Mỹ",
                    "FRED",
                    self.settings.fred_series,
                    ["macro"],
                    tables,
                    (
                        "Các series FRED theo observation date; app dịch availability "
                        "sang ngày kế tiếp."
                    ),
                ),
                _source_payload(
                    "Tin tức",
                    "Reuters RSS, GDELT, NewsAPI, EventRegistry, local fallback",
                    ["gold", "bullion", "USD", "yields", "Federal Reserve"],
                    ["articles", "article_classifications", "article_features"],
                    tables,
                    (
                        "Live ingest lấy trong news impact lookback window; fallback "
                        "chỉ để app vẫn chạy."
                    ),
                ),
                _source_payload(
                    "Lịch sự kiện",
                    "fallback event calendar MVP",
                    ["CPI", "NFP", "FOMC"],
                    ["events"],
                    tables,
                    "Dùng để tạo vùng không giao dịch quanh sự kiện lớn.",
                ),
            ],
            "pipeline_steps": [
                "Chuẩn hóa timestamp về UTC và giữ source_timezone.",
                "Deduplicate bài báo theo URL/title/embedding similarity.",
                "Phân loại tin thành bullish_gold, bearish_gold hoặc neutral_gold và driver tag.",
                "Tổng hợp tin theo cửa sổ 30m, 4h, 1d rồi chỉ cho available từ daily bar kế tiếp.",
                "Tạo feature giá, macro, news, event và cross-asset.",
                "Tạo nhãn forward return 1d/3d/5d với vùng neutral quanh biến động nhỏ.",
                "Train theo split thời gian có embargo để giảm label overlap.",
            ],
            "known_limits": [
                (
                    "NewsAPI/EventRegistry là nguồn trả phí; nếu thiếu key hoặc "
                    "rate-limit thì fallback có thể ít tin."
                ),
                (
                    "FRED observation date không luôn bằng thời điểm công bố thực tế, "
                    "nên app shift sang ngày kế tiếp."
                ),
                (
                    "Bộ kiểm định chất lượng đang ưu tiên không giao dịch khi kết quả ngoài mẫu "
                    "chưa đủ mạnh."
                ),
            ],
        }

    def model_quality(self, symbol: str = "GLD") -> dict[str, Any]:
        symbol = _require_gold_target(symbol)
        bundles = self._ensure_bundles(symbol)
        reports = [model_quality_report(bundle, self.settings) for bundle in bundles.values()]
        return {
            "symbol": symbol,
            "status": "ok" if all(report["passed"] for report in reports) else "blocked",
            "gate_enabled": self.settings.model_quality_gate_enabled,
            "thresholds": {
                "min_training_rows": self.settings.min_training_rows,
                "min_test_rows": self.settings.min_test_rows,
                "min_test_balanced_accuracy": self.settings.min_test_balanced_accuracy,
                "min_test_macro_f1": self.settings.min_test_macro_f1,
                "min_test_return_skill": self.settings.min_test_return_skill,
                "min_test_interval_coverage": self.settings.min_test_interval_coverage,
            },
            "horizons": reports,
        }

    def model_explainability(self, symbol: str = "GLD") -> dict[str, Any]:
        symbol = _require_gold_target(symbol)
        bundles = self._ensure_bundles(symbol)
        quality = self.model_quality(symbol=symbol)
        active_feature_columns = {
            column for bundle in bundles.values() for column in bundle.feature_columns
        }
        horizons = []
        for horizon, bundle in bundles.items():
            test_metrics = bundle.split_metrics.get("test", {}).get("metrics", {})
            horizons.append(
                {
                    "horizon": horizon,
                    "model_family": bundle.classifier_family,
                    "model_family_plain": explain_model_family(bundle.classifier_family),
                    "regressor_family": getattr(bundle, "regressor_family", "legacy_regressor"),
                    "feature_count": len(bundle.feature_columns),
                    "top_features": [
                        {
                            **item,
                            **explain_feature(str(item.get("feature", ""))),
                        }
                        for item in bundle.feature_importance[:12]
                    ],
                    "test_metrics": {
                        "accuracy": float(test_metrics.get("accuracy", 0.0)),
                        "balanced_accuracy": float(test_metrics.get("balanced_accuracy", 0.0)),
                        "macro_f1": float(test_metrics.get("macro_f1", 0.0)),
                        "return_mae": float(test_metrics.get("return_mae", 0.0)),
                        "return_skill": float(test_metrics.get("return_skill", 0.0)),
                        "return_interval_coverage": float(
                            test_metrics.get("return_interval_coverage", 0.0)
                        ),
                    },
                    "candidate_selection": bundle.candidate_metrics,
                    "regressor_candidate_selection": getattr(
                        bundle, "regressor_candidate_metrics", []
                    ),
                }
            )
        return {
            "symbol": symbol,
            "plain_summary": (
                "Mô hình dự báo lợi suất GLD cho 1d/3d/5d rồi quy đổi thành giá GLD dự kiến "
                "và khoảng bất định từ sai số validation. Đây là proxy vàng, không phải giá SJC."
            ),
            "quality_gate": quality,
            "metric_definitions": metric_definitions(),
            "decision_policy": decision_policy(),
            "feature_families": [
                {
                    "family": "giá",
                    "examples": ["return_20d", "atr_pct_14", "rsi_14_centered"],
                    "active": any(
                        not column.startswith(("macro_", "news_", "event_", "cross_"))
                        for column in active_feature_columns
                    ),
                },
                {
                    "family": "vĩ mô",
                    "examples": ["macro_DFII10", "macro_DTWEXBGS"],
                    "active": any(
                        column.startswith("macro_") for column in active_feature_columns
                    ),
                },
                {
                    "family": "tin tức",
                    "examples": ["news_1d_directional_article_score"],
                    "active": any(
                        column.startswith("news_") for column in active_feature_columns
                    ),
                },
                {
                    "family": "sự kiện",
                    "examples": ["event_fomc_within_24h"],
                    "active": any(
                        column.startswith("event_") for column in active_feature_columns
                    ),
                },
                {
                    "family": "liên thị trường",
                    "examples": ["cross_GC_F_return_5d"],
                    "active": any(
                        column.startswith("cross_") for column in active_feature_columns
                    ),
                },
            ],
            "horizons": horizons,
        }

    def model_readiness(self, symbol: str = "GLD") -> dict[str, Any]:
        symbol = _require_gold_target(symbol)
        health = self.data_health()
        quality = self.model_quality(symbol=symbol)
        bundles = self._ensure_bundles(symbol)
        news_features_active = any(
            column.startswith("news_")
            for bundle in bundles.values()
            for column in bundle.feature_columns
        )
        tables = health.get("tables", {})
        issues: list[dict[str, str]] = []

        feature_rows = int(tables.get("feature_store", {}).get("rows", 0))
        symbol_feature_rows = _symbol_row_count(self.store.read_table("feature_store"), symbol)
        article_rows = int(tables.get("articles", {}).get("rows", 0))
        article_feature_rows = int(tables.get("article_features", {}).get("rows", 0))
        event_status = str(tables.get("events", {}).get("status", "missing"))

        if symbol_feature_rows < 3000:
            issues.append(
                readiness_issue(
                    "lịch sử giá GOLD còn ngắn",
                    "fail",
                    f"{symbol} có {symbol_feature_rows} dòng feature; nên có >= 3000 dòng ngày.",
                    "Chạy live ingest với METALS_LIVE_LOOKBACK_DAYS=7300 rồi train lại.",
                    "high",
                )
            )
        else:
            issues.append(
                readiness_issue(
                    "lịch sử giá GOLD",
                    "pass",
                    f"{symbol} có {symbol_feature_rows} dòng feature.",
                    "Duy trì ingest hằng ngày.",
                    "low",
                )
            )

        if not news_features_active:
            issues.append(
                readiness_issue(
                    "model chưa học được feature tin tức",
                    "fail",
                    (
                        "Các news_* feature không có đủ biến thiên trong giai đoạn "
                        "có label để được chọn."
                    ),
                    "Bổ sung lịch sử tin tức point-in-time phủ nhiều năm rồi train lại.",
                    "high",
                )
            )

        if article_rows < 300 or article_feature_rows < 60:
            issues.append(
                readiness_issue(
                    "tin tức còn mỏng",
                    "fail",
                    f"Hiện có {article_rows} bài và {article_feature_rows} cụm feature tin tức.",
                    (
                        "Tăng lookback/news provider, kiểm tra NewsAPI/EventRegistry/GDELT "
                        "không rate-limit."
                    ),
                    "high",
                )
            )
        else:
            issues.append(
                readiness_issue(
                    "tin tức",
                    "pass",
                    f"Hiện có {article_rows} bài và {article_feature_rows} cụm feature tin tức.",
                    "Theo dõi freshness và duplicate rate.",
                    "low",
                )
            )

        if event_status != "ok":
            issues.append(
                readiness_issue(
                    "event calendar chưa đủ mới",
                    "fail",
                    f"Bảng events đang ở trạng thái {event_status}.",
                    "Nối nguồn lịch kinh tế thật cho CPI/NFP/FOMC thay vì fallback MVP.",
                    "medium",
                )
            )

        quality_checks = []
        for horizon in quality.get("horizons", []):
            quality_checks.extend(horizon.get("checks", []))
            if horizon.get("status") != "ok":
                issues.append(
                    readiness_issue(
                        f"kiểm định chất lượng {horizon.get('horizon')}",
                        "fail",
                        (
                            "Độ đúng cân bằng "
                            f"{horizon.get('test_balanced_accuracy', 0.0):.3f}, "
                            f"macro F1 {horizon.get('test_macro_f1', 0.0):.3f}, "
                            f"return skill {horizon.get('test_return_skill', 0.0):.3f}."
                        ),
                        "Không bật mua cho khung này cho đến khi chỉ số test vượt ngưỡng.",
                        "high",
                    )
                )

        data_score = _bounded_score(symbol_feature_rows / 3000) * 0.35
        news_score = (
            min(_bounded_score(article_rows / 300), _bounded_score(article_feature_rows / 60))
            * 0.20
            * float(news_features_active)
        )
        event_score = (1.0 if event_status == "ok" else 0.35) * 0.10
        quality_score = score_checks(quality_checks) * 0.35
        readiness_score = float(data_score + news_score + event_score + quality_score)

        return {
            "symbol": symbol,
            "status": readiness_status(readiness_score),
            "readiness_score": readiness_score,
            "plain_summary": _readiness_plain_summary(readiness_score),
            "counts": {
                "feature_rows_total": feature_rows,
                "feature_rows_symbol": symbol_feature_rows,
                "article_rows": article_rows,
                "article_feature_rows": article_feature_rows,
                "event_status": event_status,
            },
            "issues": issues,
            "next_steps": _readiness_next_steps(issues),
            "quality_gate": quality,
        }

    def event_timeline(self, limit: int = 50) -> list[dict[str, Any]]:
        events = self.store.read_table("events")
        if events.empty:
            return []
        events = events.copy()
        events["timestamp"] = pd.to_datetime(events["timestamp"], utc=True)
        events = events.sort_values("timestamp").tail(limit)
        return [
            {
                "timestamp": row["timestamp"].isoformat(),
                "event": str(row.get("event", "")),
                "importance": str(row.get("importance", "")),
                "event_type": _event_type(str(row.get("event", ""))),
            }
            for row in events.to_dict("records")
        ]

    def backtest(self, assumptions: BacktestAssumptions) -> BacktestReport:
        _require_gold_target(assumptions.symbol)
        prices = self.store.read_table("prices")
        predictions = self.historical_predictions(symbol=assumptions.symbol)
        events = self.store.read_table("events")
        report = run_backtest(prices, predictions, assumptions, self.settings, events=events)
        report.evaluation["model_quality_status"] = self.model_quality(
            symbol=assumptions.symbol
        ).get("status", "unknown")
        return report

    def _fetch_live(
        self, start: datetime, end: datetime
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
        warnings: list[str] = []
        try:
            prices = YFinancePriceConnector().fetch_prices(self.settings.price_symbols, start, end)
        except Exception as exc:  # noqa: BLE001
            prices = pd.DataFrame()
            warnings.append(f"yfinance: {exc}")
        try:
            macro = FredMacroConnector().fetch_macro(self.settings.fred_series, start, end)
        except Exception as exc:  # noqa: BLE001
            macro = pd.DataFrame()
            warnings.append(f"fred: {exc}")

        providers: list[Any] = [ReutersRSSProvider(self.settings.reuters_rss_url)]
        if self.settings.newsapi_key:
            providers.append(NewsAPIProvider(self.settings.newsapi_key))
        providers.append(GDELTProvider(self.settings.gdelt_base_url))
        if self.settings.eventregistry_api_key:
            providers.append(EventRegistryProvider(self.settings.eventregistry_api_key))
        providers.append(LocalFallbackNewsProvider(self.settings.fallback_data_path))
        news_start = max(
            start,
            end - timedelta(days=max(1, self.settings.news_impact_lookback_days)),
        )
        articles, news_warnings = NewsProviderRegistry(providers).fetch_all(
            "gold OR bullion OR GLD OR dollar OR yields OR Federal Reserve",
            news_start,
            end,
        )
        warnings.extend(news_warnings)
        fallback_events = load_fallback_dataset(self.settings.fallback_data_path)["events"]
        return prices, macro, articles, fallback_events, warnings

    def _ensure_feature_store(self) -> pd.DataFrame:
        feature_store = self.store.read_table("feature_store")
        if feature_store.empty or _feature_store_is_stale(feature_store):
            feature_store = self.refresh_derived_tables()
        if feature_store.empty:
            self.run_ingest(live=False)
            feature_store = self.store.read_table("feature_store")
        return feature_store

    def _ensure_bundles(self, symbol: str) -> dict[str, Any]:
        symbol = _require_gold_target(symbol)
        bundles = load_bundles(self.settings, symbol=symbol)
        if bundles:
            return bundles
        self.train(symbol=symbol)
        bundles = load_bundles(self.settings, symbol=symbol)
        if not bundles:
            raise RuntimeError(f"No trained bundles available for {symbol}")
        return bundles


def _require_gold_target(symbol: str) -> str:
    normalized = str(symbol).upper()
    if normalized != GOLD_TARGET_SYMBOL:
        raise ValueError(
            f"Gold-only mode predicts {GOLD_TARGET_SYMBOL}; unsupported target: {symbol}"
        )
    return normalized


def _gold_price_rows(prices: pd.DataFrame, allowed_symbols: list[str]) -> pd.DataFrame:
    if prices.empty or "symbol" not in prices.columns:
        return prices
    allowed = set(allowed_symbols)
    return prices.loc[prices["symbol"].astype(str).isin(allowed)].copy()


def _merge_table_history(
    existing: pd.DataFrame,
    incoming: pd.DataFrame,
    key_columns: list[str],
    sort_columns: list[str] | None = None,
) -> pd.DataFrame:
    if existing.empty:
        return incoming.copy()
    if incoming.empty:
        return existing.copy()

    combined = pd.concat([existing, incoming], ignore_index=True)
    keys = [column for column in key_columns if column in combined.columns]
    if keys:
        combined = combined.drop_duplicates(subset=keys, keep="last")
    requested_sort_columns = ["timestamp"] if sort_columns is None else sort_columns
    sort_keys = [
        column for column in requested_sort_columns if column in combined.columns
    ]
    if sort_keys:
        combined = combined.sort_values(sort_keys)
    return combined.reset_index(drop=True)


def _merge_article_history(existing: pd.DataFrame, incoming: pd.DataFrame) -> pd.DataFrame:
    if existing.empty:
        return incoming.copy()
    if incoming.empty:
        return existing.copy()
    if "published_at" not in existing.columns or "published_at" not in incoming.columns:
        return _merge_table_history(
            existing, incoming, key_columns=["article_id"], sort_columns=[]
        )

    incoming_times = pd.to_datetime(incoming["published_at"], utc=True, errors="coerce")
    valid_incoming_times = incoming_times.dropna()
    if valid_incoming_times.empty:
        overlap = existing
        historical = existing.iloc[0:0].copy()
    else:
        overlap_start = valid_incoming_times.min() - timedelta(days=2)
        existing_times = pd.to_datetime(
            existing["published_at"], utc=True, errors="coerce"
        )
        historical_mask = existing_times.notna() & (existing_times < overlap_start)
        historical = existing.loc[historical_mask].copy()
        overlap = existing.loc[~historical_mask].copy()

    recent_candidates = _merge_table_history(
        overlap,
        incoming,
        key_columns=["article_id"],
        sort_columns=["published_at"],
    )
    recent_deduped = deduplicate_articles(recent_candidates)
    return _merge_table_history(
        historical,
        recent_deduped,
        key_columns=["article_id"],
        sort_columns=["published_at"],
    )


def _parse_driver_tags(value: object) -> list[str]:
    if isinstance(value, list):
        return [str(item) for item in value]
    if isinstance(value, str) and value:
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return []
        if isinstance(parsed, list):
            return [str(item) for item in parsed]
    return []


def _unique_driver_tags(articles: list[dict[str, Any]]) -> list[str]:
    tags: list[str] = []
    for article in articles:
        for tag in _parse_driver_tags(article.get("driver_tags", [])):
            if tag not in tags:
                tags.append(tag)
    return tags


def _feature_store_is_stale(feature_store: pd.DataFrame) -> bool:
    required_columns = {
        "rsi_14",
        "news_1d_news_volume",
        "news_1d_source_diversity",
        "news_1d_topic_novelty_score",
        "event_major_within_24h",
        "feature_schema_version",
    }
    if not required_columns.issubset(feature_store.columns):
        return True
    return not (feature_store["feature_schema_version"] == FEATURE_SCHEMA_VERSION).all()


def _row_has_active_news(row: pd.DataFrame) -> bool:
    if row.empty:
        return False
    news_columns = [column for column in row.columns if str(column).startswith("news_")]
    if not news_columns:
        return False
    values = row[news_columns].apply(pd.to_numeric, errors="coerce").fillna(0.0).iloc[0]
    return bool((values.abs() > 0).any())


def _table_time_column(frame: pd.DataFrame) -> str | None:
    for column in ["timestamp", "published_at", "trained_at"]:
        if column in frame.columns:
            return column
    return None


def _records_for_api(frame: pd.DataFrame) -> list[dict[str, Any]]:
    output = frame.copy()
    for column in output.columns:
        if pd.api.types.is_datetime64_any_dtype(output[column]):
            output[column] = pd.to_datetime(output[column], utc=True).map(
                lambda value: value.isoformat() if pd.notna(value) else None
            )
    output = output.astype(object).where(pd.notna(output), None)
    return output.to_dict("records")


def _article_payload(row: dict[str, Any], label_column: str) -> dict[str, Any]:
    return {
        "article_id": str(row["article_id"]),
        "published_at": pd.Timestamp(row["published_at"]).isoformat(),
        "title": str(row["title"]),
        "url": str(row["url"]),
        "source": str(row["source"]),
        "summary": _text_snippet(row.get("summary", "")),
        "body_snippet": _text_snippet(row.get("body", ""), max_length=360),
        "label": str(row[label_column]),
        "polarity": _label_to_polarity(str(row[label_column])),
        "confidence": float(row.get("gold_confidence", abs(row.get("sentiment_score", 0.0)))),
        "topic": str(row.get("gold_main_driver", "other")),
        "topic_plain": _driver_plain_name(str(row.get("gold_main_driver", "other"))),
        "secondary_topic": row.get("gold_secondary_driver"),
        "driver_tags": _parse_driver_tags(row.get("driver_tags", "[]")),
        "impact_score": float(row.get("impact_score", 0.0)),
        "impact_direction": _impact_direction(str(row[label_column])),
        "impact_explanation": _article_impact_explanation(row, label_column),
        "explanation": _article_explanation(row),
    }


def _value_counts(frame: pd.DataFrame, column: str) -> dict[str, int]:
    if column not in frame.columns:
        return {}
    return {
        str(key): int(value)
        for key, value in frame[column].fillna("unknown").astype(str).value_counts().items()
    }


def _source_payload(
    name: str,
    provider: str,
    coverage: list[str],
    tables: list[str],
    health_tables: dict[str, Any],
    update_note: str,
) -> dict[str, Any]:
    row_count = sum(int(health_tables.get(table, {}).get("rows", 0)) for table in tables)
    latest_timestamps = [
        health_tables.get(table, {}).get("latest_timestamp")
        for table in tables
        if health_tables.get(table, {}).get("latest_timestamp")
    ]
    latest = max(latest_timestamps) if latest_timestamps else None
    return {
        "name": name,
        "provider": provider,
        "coverage": coverage,
        "tables": tables,
        "row_count": row_count,
        "latest_timestamp": latest,
        "update_note": update_note,
    }


def _plain_latest_summary(symbol: str, quality: dict[str, Any]) -> str:
    if quality.get("status") == "ok":
        return (
            f"{symbol} có model vượt bộ kiểm định chất lượng. Tín hiệu vẫn cần kiểm tra "
            "độ tin cậy, "
            "lợi suất kỳ vọng, chi phí và lịch sự kiện trước khi giao dịch."
        )
    return (
        f"{symbol} đang bị bộ kiểm định chất lượng chặn. Điều này nghĩa là backtest ngoài mẫu "
        "chưa đủ ổn định, nên hệ thống ưu tiên không giao dịch hoặc giảm rủi ro."
    )


def _symbol_row_count(frame: pd.DataFrame, symbol: str) -> int:
    if frame.empty or "symbol" not in frame.columns:
        return 0
    return int((frame["symbol"].astype(str) == symbol).sum())


def _bounded_score(value: float) -> float:
    return float(max(0.0, min(1.0, value)))


def _readiness_plain_summary(score: float) -> str:
    if score >= 0.80:
        return (
            "Hệ thống có nền dữ liệu và kiểm định tương đối tốt. Vẫn cần paper trading "
            "trước khi dùng tiền thật."
        )
    if score >= 0.55:
        return (
            "Hệ thống đang ở mức theo dõi. Có thể dùng để nghiên cứu, nhưng chưa nên "
            "coi là tín hiệu giao dịch chính."
        )
    return (
        "Hệ thống chưa đủ mạnh để áp dụng thực tế. Cần thêm lịch sử, tin tức, "
        "event calendar thật và metrics ngoài mẫu tốt hơn."
    )


def _readiness_next_steps(issues: list[dict[str, str]]) -> list[str]:
    ordered = []
    for severity in ["high", "medium", "low"]:
        for issue in issues:
            if issue.get("severity") == severity and issue.get("status") != "pass":
                action = issue.get("recommended_action", "")
                if action and action not in ordered:
                    ordered.append(action)
    if not ordered:
        ordered.append("Duy trì ingest/train hằng ngày và theo dõi drift.")
    return ordered[:6]


def _label_to_polarity(label: str) -> str:
    if label.startswith("bullish"):
        return "bullish"
    if label.startswith("bearish"):
        return "bearish"
    return "neutral"


def _article_explanation(row: dict[str, Any]) -> str:
    label = str(row.get("label_gold", "neutral_gold"))
    driver = str(row.get("gold_main_driver", "other"))
    confidence = float(row.get("gold_confidence", abs(row.get("sentiment_score", 0.0))))
    return f"{label} do nhom tac dong {driver}; do tin cay {confidence:.0%}"


def _article_impact_explanation(row: dict[str, Any], label_column: str) -> str:
    label = str(row.get(label_column, "neutral_gold"))
    driver = str(row.get("gold_main_driver", "other"))
    driver_plain = _driver_plain_name(driver)
    if label.startswith("bullish"):
        direction = "có xu hướng hỗ trợ giá vàng"
    elif label.startswith("bearish"):
        direction = "có xu hướng gây áp lực lên giá vàng"
    else:
        direction = "chưa tạo hướng rõ ràng cho giá vàng"
    reason = _driver_impact_reason(driver, label)
    return f"Bài này {direction} vì nhóm tin chính là {driver_plain}. {reason}"


def _driver_plain_name(driver: str) -> str:
    return {
        "usd_real_yield": "USD / lợi suất thực",
        "inflation": "lạm phát",
        "central_bank": "ngân hàng trung ương",
        "etf_flow": "dòng tiền ETF",
        "geopolitics": "địa chính trị",
        "supply_demand": "cung cầu vật chất",
        "industrial_demand": "nhu cầu công nghiệp",
        "technical_liquidity": "kỹ thuật / thanh khoản",
        "risk_sentiment": "tâm lý rủi ro",
        "other": "khác",
    }.get(driver, driver.replace("_", " "))


def _driver_impact_reason(driver: str, label: str) -> str:
    if driver == "usd_real_yield":
        return "USD hoặc lợi suất thực tăng thường bất lợi cho vàng; giảm thường hỗ trợ vàng."
    if driver == "central_bank":
        return "Mua vàng của ngân hàng trung ương thường làm tăng cầu dài hạn."
    if driver == "etf_flow":
        return "ETF inflow cho thấy cầu tài chính tăng; outflow cho thấy dòng tiền rút khỏi vàng."
    if driver == "geopolitics":
        return "Rủi ro địa chính trị thường làm tăng nhu cầu trú ẩn vào vàng."
    if driver == "inflation":
        return "Lạm phát hỗ trợ vàng khi không đi kèm mức tăng mạnh của lợi suất thực."
    if driver == "technical_liquidity":
        return "Động lượng và thanh khoản cho biết dòng tiền ngắn hạn đang nghiêng về phía nào."
    if driver == "risk_sentiment":
        return "Tâm lý risk-off có thể hỗ trợ vàng nhưng cũng làm tín hiệu nhiễu hơn."
    if label.startswith("neutral"):
        return "Nội dung có liên quan nhưng chưa đủ rõ để nghiêng bullish hoặc bearish."
    return "Hệ thống dùng nhãn vàng chuyên biệt, không lấy sentiment chung làm tín hiệu trực tiếp."


def _impact_direction(label: str) -> str:
    if label.startswith("bullish"):
        return "hỗ trợ giá vàng"
    if label.startswith("bearish"):
        return "gây áp lực lên vàng"
    return "trung lập"


def _text_snippet(value: object, max_length: int = 520) -> str:
    text = "" if value is None else str(value).strip()
    if not text or text.lower() == "nan":
        return ""
    if len(text) <= max_length:
        return text
    return text[: max_length - 3].rstrip() + "..."


def _driver_decomposition(latest: pd.DataFrame) -> list[dict[str, Any]]:
    row = latest.iloc[0]
    drivers = {
        "USD": _sum_columns(row, ["DTWEXBGS", "usd_real_yield"]),
        "Loi suat thuc": _sum_columns(row, ["DFII10", "real_yield", "usd_real_yield"]),
        "ETF flows": _sum_columns(row, ["etf_flow"]),
        "Ngan hang TW": _sum_columns(row, ["central_bank"]),
        "Dia chinh tri": _sum_columns(row, ["geopolitics"]),
        "Momentum": _sum_columns(
            row, ["sma_5_20_spread", "sma_20_50_spread", "macd_12_26", "rsi_14"]
        ),
    }
    max_abs = max([abs(value) for value in drivers.values()] + [1.0])
    return [
        {
            "driver": driver,
            "score": float(value),
            "normalized_score": float(value / max_abs),
            "direction": "bullish" if value > 0 else "bearish" if value < 0 else "neutral",
        }
        for driver, value in drivers.items()
    ]


def _sum_columns(row: pd.Series, tokens: list[str]) -> float:
    total = 0.0
    for column, value in row.items():
        column_lower = str(column).lower()
        if any(token.lower() in column_lower for token in tokens):
            try:
                total += float(value)
            except (TypeError, ValueError):
                continue
    return total


def _event_type(event: str) -> str:
    lowered = event.lower()
    if "cpi" in lowered or "inflation" in lowered:
        return "CPI"
    if "payroll" in lowered or "nfp" in lowered:
        return "NFP"
    if "fomc" in lowered or "fed" in lowered:
        return "FOMC"
    return "Khac"
