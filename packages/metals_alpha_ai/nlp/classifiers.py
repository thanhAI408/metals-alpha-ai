from __future__ import annotations

from metals_alpha_ai.nlp.gold_impact_classifier import GoldImpactClassifier
from metals_alpha_ai.nlp.gold_impact_classifier.finbert import FinBERTSentimentModel
from metals_alpha_ai.schemas import ArticleClassification

DRIVER_TAGS = [
    "usd_real_yield",
    "inflation",
    "central_bank",
    "etf_flow",
    "geopolitics",
    "supply_demand",
    "industrial_demand",
    "technical_liquidity",
    "risk_sentiment",
]

DRIVER_KEYWORDS = {
    "usd_real_yield": ["real yield", "treasury yield", "10-year", "dollar", "usd", "rates"],
    "inflation": ["inflation", "cpi", "pce", "breakeven", "prices"],
    "central_bank": ["fed", "federal reserve", "ecb", "central bank", "rate cut", "rate hike"],
    "etf_flow": ["etf", "gld", "inflows", "outflows", "holdings"],
    "geopolitics": ["war", "conflict", "sanction", "geopolitical", "safe haven"],
    "supply_demand": ["mine", "supply", "demand", "jewelry", "refinery"],
    "industrial_demand": ["industrial", "solar", "electronics", "manufacturing"],
    "technical_liquidity": ["breakout", "momentum", "liquidity", "positioning", "technical"],
    "risk_sentiment": ["risk-off", "risk on", "equities", "volatility", "vix", "recession"],
}

GOLD_TERMS = ["gold", "bullion", "xau", "gld", "gc=f", "precious metal"]


class GoldArticleClassifier:
    """Gold-only article classifier with optional FinBERT inside GoldImpactClassifier."""

    def __init__(self, model_name: str = "ProsusAI/finbert") -> None:
        self.model_name = model_name
        self.gold_classifier = GoldImpactClassifier(
            sentiment_model=FinBERTSentimentModel(model_name=model_name)
        )

    def classify(
        self, article_id: str, title: str, summary: str = "", body: str = ""
    ) -> ArticleClassification:
        text = f"{title}\n{summary}\n{body}".strip()
        lowered = text.lower()
        gold_prediction = self.gold_classifier.classify_text(text, article_id=article_id)
        gold_directional_score = self._gold_directional_score(
            gold_prediction.label, gold_prediction.confidence
        )

        gold_relevance = self._relevance(lowered, GOLD_TERMS)
        if gold_prediction.main_driver != "other":
            gold_relevance = max(gold_relevance, 0.35)
        driver_tags = self._driver_tags(gold_prediction)

        return ArticleClassification(
            article_id=article_id,
            relevance_gold=gold_relevance,
            label_gold=gold_prediction.label,
            driver_tags=driver_tags,
            sentiment_score=gold_directional_score,
            gold_confidence=gold_prediction.confidence,
            gold_main_driver=gold_prediction.main_driver,
            gold_secondary_driver=gold_prediction.secondary_driver,
        )

    def _relevance(self, lowered: str, terms: list[str]) -> float:
        hits = sum(1 for term in terms if term in lowered)
        driver_hits = sum(
            1
            for terms_for_tag in DRIVER_KEYWORDS.values()
            for term in terms_for_tag
            if term in lowered
        )
        return min((hits * 0.45) + (driver_hits * 0.05), 1.0)

    def _driver_tags(self, gold_prediction: object) -> list[str]:
        tags = []
        for tag in [
            getattr(gold_prediction, "main_driver", None),
            getattr(gold_prediction, "secondary_driver", None),
        ]:
            if tag and tag != "other" and tag not in tags:
                tags.append(str(tag))
        for evidence in getattr(gold_prediction, "evidence", []):
            tag = getattr(evidence, "driver", None)
            if tag and tag != "other" and tag not in tags:
                tags.append(str(tag))
        return tags

    def _gold_directional_score(self, label: str, confidence: float) -> float:
        if label == "bullish_gold":
            return confidence
        if label == "bearish_gold":
            return -confidence
        return 0.0


# Backward-compatible import name for callers that used the old adapter.
FinBERTArticleClassifier = GoldArticleClassifier
