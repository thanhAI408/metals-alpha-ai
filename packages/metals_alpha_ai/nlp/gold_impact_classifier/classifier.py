from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from metals_alpha_ai.nlp.gold_impact_classifier.calibration import ConfidenceCalibrator
from metals_alpha_ai.nlp.gold_impact_classifier.finbert import (
    FinBERTSentimentModel,
    SentimentModel,
)
from metals_alpha_ai.nlp.gold_impact_classifier.preprocessing import (
    article_id_for_text,
    normalize_headline,
)
from metals_alpha_ai.nlp.gold_impact_classifier.rules import GoldMacroRuleEngine
from metals_alpha_ai.nlp.gold_impact_classifier.schemas import (
    GoldImpactInput,
    GoldImpactRecord,
)
from metals_alpha_ai.nlp.gold_impact_classifier.storage import append_predictions_parquet

CLASSIFIER_VERSION = "gold-impact-rules-v1"


class GoldImpactClassifier:
    def __init__(
        self,
        sentiment_model: SentimentModel | None = None,
        rule_engine: GoldMacroRuleEngine | None = None,
        calibrator: ConfidenceCalibrator | None = None,
    ) -> None:
        self.sentiment_model = sentiment_model or FinBERTSentimentModel()
        self.rule_engine = rule_engine or GoldMacroRuleEngine()
        self.calibrator = calibrator or ConfidenceCalibrator()

    def classify_text(
        self,
        text: str,
        article_id: str | None = None,
        published_at: datetime | None = None,
        source: str | None = None,
        url: str | None = None,
    ) -> GoldImpactRecord:
        normalized_text = normalize_headline(text)
        sentiment = self.sentiment_model.predict(normalized_text)
        label, macro_score, main_driver, secondary_driver, driver_scores, evidence = (
            self.rule_engine.evaluate(normalized_text)
        )
        confidence = self.calibrator.confidence(label, macro_score, evidence, sentiment)
        return GoldImpactRecord(
            text=text,
            article_id=article_id or article_id_for_text(text),
            published_at=published_at,
            source=source,
            url=url,
            normalized_text=normalized_text,
            label=label,
            confidence=confidence,
            main_driver=main_driver,
            secondary_driver=secondary_driver,
            sentiment=sentiment,
            macro_score=macro_score,
            driver_scores=driver_scores,
            evidence=evidence,
            explanation=self._explain(label, main_driver, secondary_driver, evidence),
            classifier_version=CLASSIFIER_VERSION,
            created_at=datetime.now(UTC),
        )

    def classify_batch(
        self,
        items: Sequence[str | GoldImpactInput | Mapping[str, object]],
    ) -> list[GoldImpactRecord]:
        return [self.classify_item(item) for item in items]

    def classify_item(self, item: str | GoldImpactInput | Mapping[str, object]) -> GoldImpactRecord:
        if isinstance(item, str):
            return self.classify_text(item)
        if isinstance(item, GoldImpactInput):
            return self.classify_text(
                item.text,
                article_id=item.article_id,
                published_at=item.published_at,
                source=item.source,
                url=item.url,
            )
        validated = GoldImpactInput.model_validate(dict(item))
        return self.classify_item(validated)

    def classify_incremental(
        self,
        items: Iterable[str | GoldImpactInput | Mapping[str, object]],
        output_path: Path,
    ) -> pd.DataFrame:
        existing_ids: set[str] = set()
        if output_path.exists():
            existing = pd.read_parquet(output_path, columns=["article_id"])
            existing_ids = set(existing["article_id"].astype(str))

        new_records = []
        for item in items:
            record = self.classify_item(item)
            if record.article_id not in existing_ids:
                new_records.append(record)

        return append_predictions_parquet(new_records, output_path)

    def _explain(
        self,
        label: str,
        main_driver: str,
        secondary_driver: str | None,
        evidence: list[object],
    ) -> str:
        if evidence:
            matched = ", ".join(item.matched_text for item in evidence[:3])
            secondary = f"; secondary driver: {secondary_driver}" if secondary_driver else ""
            return f"{label} from {main_driver}{secondary}; matched rules: {matched}"
        return (
            "neutral_gold because no gold-specific macro, flow, geopolitical, "
            "or liquidity driver overrode generic sentiment"
        )
