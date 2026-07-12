from __future__ import annotations

from collections import defaultdict

from metals_alpha_ai.nlp.gold_impact_classifier.preprocessing import normalize_for_rules
from metals_alpha_ai.nlp.gold_impact_classifier.schemas import DriverEvidence, DriverTag, GoldLabel
from metals_alpha_ai.nlp.gold_impact_classifier.taxonomy import PRIORITY, RULE_PATTERNS


class GoldMacroRuleEngine:
    """Gold-specific macro interpretation layer.

    This is deliberately not generic sentiment. Positive language about stocks,
    growth, or risk appetite can be bearish or neutral for gold.
    """

    def evaluate(
        self, text: str
    ) -> tuple[
        GoldLabel, float, DriverTag, DriverTag | None, dict[DriverTag, float], list[DriverEvidence]
    ]:
        normalized = normalize_for_rules(text)
        evidence: list[DriverEvidence] = []
        driver_scores: defaultdict[DriverTag, float] = defaultdict(float)
        neutral_scores: defaultdict[DriverTag, float] = defaultdict(float)

        for rule in RULE_PATTERNS:
            for pattern in rule.patterns:
                if pattern in normalized:
                    evidence.append(
                        DriverEvidence(
                            driver=rule.driver,
                            direction=rule.direction,  # type: ignore[arg-type]
                            weight=rule.weight,
                            matched_text=pattern,
                            rule_name=rule.rule_name,
                        )
                    )
                    if rule.direction == "bullish":
                        driver_scores[rule.driver] += rule.weight
                    elif rule.direction == "bearish":
                        driver_scores[rule.driver] -= rule.weight
                    else:
                        neutral_scores[rule.driver] += rule.weight

        for driver, _score in neutral_scores.items():
            driver_scores.setdefault(driver, 0.0)
            if driver_scores[driver] == 0.0:
                driver_scores[driver] += 0.0

        if not driver_scores:
            driver_scores["other"] = 0.0

        total_score = float(sum(driver_scores.values()))
        bullish = sum(score for score in driver_scores.values() if score > 0)
        bearish = abs(sum(score for score in driver_scores.values() if score < 0))
        if bullish >= 0.85 and bullish >= bearish + 0.35:
            label: GoldLabel = "bullish_gold"
        elif bearish >= 0.85 and bearish >= bullish + 0.35:
            label = "bearish_gold"
        else:
            label = "neutral_gold"

        main_driver, secondary_driver = self._rank_drivers(driver_scores, neutral_scores)
        return label, total_score, main_driver, secondary_driver, dict(driver_scores), evidence

    def _rank_drivers(
        self,
        driver_scores: dict[DriverTag, float],
        neutral_scores: dict[DriverTag, float],
    ) -> tuple[DriverTag, DriverTag | None]:
        ranked = sorted(
            driver_scores,
            key=lambda driver: (
                -max(abs(driver_scores[driver]), neutral_scores.get(driver, 0.0)),
                PRIORITY[driver],
            ),
        )
        main = ranked[0] if ranked else "other"
        secondary = None
        for driver in ranked[1:]:
            if max(abs(driver_scores[driver]), neutral_scores.get(driver, 0.0)) >= 0.6:
                secondary = driver
                break
        return main, secondary
