from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, HttpUrl


class AssetClass(StrEnum):
    gold = "gold"
    macro = "macro"


class Recommendation(StrEnum):
    buy = "buy"
    hold = "hold"
    no_trade = "no-trade"
    reduce_risk = "reduce_risk"


class Horizon(StrEnum):
    d1 = "1d"
    d3 = "3d"
    d5 = "5d"


class PriceBar(BaseModel):
    model_config = ConfigDict(extra="forbid")

    timestamp: datetime
    symbol: str
    open: float
    high: float
    low: float
    close: float
    adj_close: float | None = None
    volume: float | None = None
    source: str
    source_timezone: str = "UTC"


class MacroObservation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    timestamp: datetime
    series_id: str
    value: float | None
    source: str = "fred"
    source_timezone: str = "America/New_York"


class NewsArticle(BaseModel):
    model_config = ConfigDict(extra="forbid")

    article_id: str
    published_at: datetime
    title: str
    url: HttpUrl | str
    source: str
    summary: str = ""
    body: str = ""
    source_timezone: str = "UTC"
    provider_metadata: dict[str, Any] = Field(default_factory=dict)


class ArticleClassification(BaseModel):
    article_id: str
    relevance_gold: float
    label_gold: Literal["bullish_gold", "bearish_gold", "neutral_gold"]
    driver_tags: list[str]
    sentiment_score: float
    gold_confidence: float = 0.0
    gold_main_driver: str = "other"
    gold_secondary_driver: str | None = None


class PredictionSignal(BaseModel):
    timestamp: datetime
    symbol: str
    horizon: Horizon
    recommendation: Recommendation
    confidence: float
    probability_up: float
    probability_down: float
    probability_neutral: float
    expected_return: float
    expected_return_low: float
    expected_return_high: float
    expected_return_after_cost: float = 0.0
    current_price: float
    predicted_price: float
    predicted_price_low: float
    predicted_price_high: float
    prediction_interval_coverage: float = 0.80
    cost_buffer_bps: float = 0.0
    edge_score: float = 0.0
    top_drivers: list[str] = Field(default_factory=list)
    top_articles: list[dict[str, Any]] = Field(default_factory=list)
    no_trade_reason: str | None = None
    model_status: str = "unknown"
    model_warnings: list[str] = Field(default_factory=list)


class IngestResult(BaseModel):
    prices: int
    macro: int
    raw_articles: int
    deduped_articles: int
    used_fallback: bool
    warnings: list[str] = Field(default_factory=list)


class TrainResult(BaseModel):
    trained_at: datetime
    symbol: str
    horizons: list[str]
    feature_count: int
    rows: int
    validation_metrics: dict[str, dict[str, float]]
    model_paths: dict[str, str]
    artifact_version: str | None = None
    artifact_dir: str | None = None
    metadata_paths: dict[str, str] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


class SignalDecision(BaseModel):
    action: Literal["buy", "hold", "no_trade", "reduce_risk"]
    confidence: float
    horizon: str
    expected_return: float
    top_reasons: list[str]


class BacktestAssumptions(BaseModel):
    symbol: Literal["GLD"] = "GLD"
    confidence_threshold: float = 0.60
    fee_bps: float = 1.0
    spread_bps: float = 2.0
    slippage_bps: float = 2.0
    signal_latency_bars: int = 1
    mode: Literal["long_only", "long_flat"] = "long_flat"


class BacktestMetrics(BaseModel):
    cagr: float
    sharpe: float
    sortino: float
    hit_rate: float
    max_drawdown: float
    turnover: float
    profit_factor: float


class BacktestReport(BaseModel):
    assumptions: BacktestAssumptions
    evaluation: dict[str, Any]
    metrics: BacktestMetrics
    trades: list[dict[str, Any]]
    equity_curve: list[dict[str, Any]]
