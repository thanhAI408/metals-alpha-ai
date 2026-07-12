from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

GoldLabel = Literal["bullish_gold", "bearish_gold", "neutral_gold"]
DriverTag = Literal[
    "usd_real_yield",
    "inflation",
    "central_bank",
    "etf_flow",
    "geopolitics",
    "supply_demand",
    "industrial_demand",
    "technical_liquidity",
    "risk_sentiment",
    "other",
]

DRIVER_TAGS: tuple[DriverTag, ...] = (
    "usd_real_yield",
    "inflation",
    "central_bank",
    "etf_flow",
    "geopolitics",
    "supply_demand",
    "industrial_demand",
    "technical_liquidity",
    "risk_sentiment",
    "other",
)

LABEL_TO_SCORE: dict[GoldLabel, int] = {
    "bullish_gold": 1,
    "neutral_gold": 0,
    "bearish_gold": -1,
}


class GoldImpactInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str
    article_id: str | None = None
    published_at: datetime | None = None
    source: str | None = None
    url: str | None = None


class SentimentSignal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: Literal["positive", "negative", "neutral"]
    score: float = Field(ge=-1.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)
    model_name: str


class DriverEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    driver: DriverTag
    direction: Literal["bullish", "bearish", "neutral"]
    weight: float
    matched_text: str
    rule_name: str


class GoldImpactPrediction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: GoldLabel
    confidence: float = Field(ge=0.0, le=1.0)
    main_driver: DriverTag
    secondary_driver: DriverTag | None = None
    sentiment: SentimentSignal
    macro_score: float
    driver_scores: dict[DriverTag, float]
    evidence: list[DriverEvidence] = Field(default_factory=list)
    explanation: str


class GoldImpactRecord(GoldImpactInput, GoldImpactPrediction):
    normalized_text: str
    classifier_version: str
    created_at: datetime
