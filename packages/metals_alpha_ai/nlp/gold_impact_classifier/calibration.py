from __future__ import annotations

from metals_alpha_ai.nlp.gold_impact_classifier.schemas import (
    DriverEvidence,
    GoldLabel,
    SentimentSignal,
)


class ConfidenceCalibrator:
    """Rule-aware confidence calibration for gold impact labels."""

    def confidence(
        self,
        label: GoldLabel,
        macro_score: float,
        evidence: list[DriverEvidence],
        sentiment: SentimentSignal,
    ) -> float:
        directional_evidence = [item for item in evidence if item.direction != "neutral"]
        if label == "neutral_gold":
            if directional_evidence:
                base = 0.62
            elif evidence:
                base = 0.68
            else:
                base = 0.52
            return self._clip(base + min(len(evidence), 3) * 0.03)

        base = 0.58 + min(abs(macro_score), 3.0) * 0.09
        base += min(len(directional_evidence), 4) * 0.025

        if self._sentiment_agrees(label, sentiment):
            base += 0.04 * sentiment.confidence
        elif sentiment.label != "neutral":
            base -= 0.06 * sentiment.confidence

        return self._clip(base)

    def _sentiment_agrees(self, label: GoldLabel, sentiment: SentimentSignal) -> bool:
        return (label == "bullish_gold" and sentiment.score > 0) or (
            label == "bearish_gold" and sentiment.score < 0
        )

    def _clip(self, value: float) -> float:
        return max(0.05, min(value, 0.97))
