from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from metals_alpha_ai.nlp.gold_impact_classifier.preprocessing import normalize_for_rules
from metals_alpha_ai.nlp.gold_impact_classifier.schemas import SentimentSignal


class SentimentModel(Protocol):
    def predict(self, text: str) -> SentimentSignal: ...


@dataclass(frozen=True)
class KeywordSentimentTerm:
    phrase: str
    score: float


class FinBERTSentimentModel:
    """ProsusAI/finbert wrapper with an offline fallback.

    The production baseline is `ProsusAI/finbert`. The fallback exists only so
    local tests and no-network environments still exercise the gold macro rules.
    """

    def __init__(
        self,
        model_name: str = "ProsusAI/finbert",
        use_transformers: bool = True,
    ) -> None:
        self.model_name = model_name
        self.use_transformers = use_transformers
        self._pipeline: object | None = None
        self._load_attempted = False

    def predict(self, text: str) -> SentimentSignal:
        pipe = self._load_pipeline()
        if pipe is None:
            return self._fallback_predict(text)

        result = pipe(text[:512])[0]
        raw_label = str(result.get("label", "neutral")).lower()
        confidence = float(result.get("score", 0.0))
        if "positive" in raw_label:
            label = "positive"
            score = confidence
        elif "negative" in raw_label:
            label = "negative"
            score = -confidence
        else:
            label = "neutral"
            score = 0.0

        return SentimentSignal(
            label=label,
            score=max(min(score, 1.0), -1.0),
            confidence=max(min(confidence, 1.0), 0.0),
            model_name=self.model_name,
        )

    def _load_pipeline(self) -> object | None:
        if not self.use_transformers:
            return None
        if self._load_attempted:
            return self._pipeline
        self._load_attempted = True
        try:
            from transformers import pipeline

            self._pipeline = pipeline("sentiment-analysis", model=self.model_name)
        except Exception:  # noqa: BLE001 - fallback is intentional for offline MVP use
            self._pipeline = None
        return self._pipeline

    def _fallback_predict(self, text: str) -> SentimentSignal:
        normalized = normalize_for_rules(text)
        positive_terms = (
            KeywordSentimentTerm("rally", 0.35),
            KeywordSentimentTerm("surge", 0.35),
            KeywordSentimentTerm("boost", 0.25),
            KeywordSentimentTerm("lifts", 0.25),
            KeywordSentimentTerm("expands", 0.2),
            KeywordSentimentTerm("inflows", 0.25),
            KeywordSentimentTerm("buying", 0.25),
            KeywordSentimentTerm("positive earnings", 0.3),
        )
        negative_terms = (
            KeywordSentimentTerm("weighs", -0.35),
            KeywordSentimentTerm("pressures", -0.3),
            KeywordSentimentTerm("falls", -0.25),
            KeywordSentimentTerm("drops", -0.25),
            KeywordSentimentTerm("outflows", -0.25),
            KeywordSentimentTerm("liquidation", -0.35),
            KeywordSentimentTerm("weakens", -0.25),
        )
        score = 0.0
        for term in (*positive_terms, *negative_terms):
            if term.phrase in normalized:
                score += term.score
        score = max(min(score, 1.0), -1.0)
        if score > 0.1:
            label = "positive"
        elif score < -0.1:
            label = "negative"
        else:
            label = "neutral"
        return SentimentSignal(
            label=label,
            score=score,
            confidence=max(abs(score), 0.5),
            model_name=f"{self.model_name}:keyword-fallback",
        )
