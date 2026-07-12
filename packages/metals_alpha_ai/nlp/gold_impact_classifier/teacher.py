from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from typing import Protocol

from pydantic import ValidationError

from metals_alpha_ai.nlp.gold_impact_classifier.schemas import DRIVER_TAGS, GoldImpactPrediction


class GoldImpactTeacher(Protocol):
    def label(
        self, text: str, context: Mapping[str, object] | None = None
    ) -> GoldImpactPrediction: ...


class PromptBasedGoldTeacher:
    """Prompt interface for future LLM weak labeling.

    Pass a callable that accepts the prompt and returns a JSON string matching
    `GoldImpactPrediction`. This keeps the production classifier decoupled from
    any specific LLM provider.
    """

    def __init__(self, completion_fn: Callable[[str], str]) -> None:
        self.completion_fn = completion_fn

    def label(self, text: str, context: Mapping[str, object] | None = None) -> GoldImpactPrediction:
        response = self.completion_fn(self.build_prompt(text, context or {}))
        try:
            payload = json.loads(response)
            payload = {
                key: value
                for key, value in payload.items()
                if key in GoldImpactPrediction.model_fields
            }
            return GoldImpactPrediction.model_validate(payload)
        except (json.JSONDecodeError, ValidationError) as exc:
            raise ValueError(f"Teacher response did not match GoldImpactPrediction: {exc}") from exc

    def build_prompt(self, text: str, context: Mapping[str, object]) -> str:
        context_json = json.dumps(dict(context), sort_keys=True)
        tags = ", ".join(DRIVER_TAGS)
        return (
            "Classify the gold market impact of this article/headline.\n"
            "Return strict JSON matching this schema: label, confidence, main_driver, "
            "secondary_driver, sentiment, macro_score, driver_scores, evidence, explanation.\n"
            "Allowed labels: bullish_gold, bearish_gold, neutral_gold.\n"
            f"Allowed driver tags: {tags}.\n"
            "Important: generic positive company or equity sentiment is not automatically "
            "bullish for gold. Interpret USD, real yields, central banks, ETF flows, "
            "geopolitics, inflation, risk sentiment, and liquidity through a gold lens.\n"
            f"Context: {context_json}\n"
            f"Text: {text}"
        )
