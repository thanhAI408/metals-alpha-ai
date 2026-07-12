from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from metals_alpha_ai.nlp.gold_impact_classifier.schemas import GoldImpactRecord

PARQUET_COLUMNS = [
    "article_id",
    "published_at",
    "source",
    "url",
    "text",
    "normalized_text",
    "label",
    "confidence",
    "main_driver",
    "secondary_driver",
    "sentiment_label",
    "sentiment_score",
    "sentiment_confidence",
    "sentiment_model_name",
    "macro_score",
    "driver_scores",
    "evidence",
    "explanation",
    "classifier_version",
    "created_at",
]


def records_to_frame(records: list[GoldImpactRecord]) -> pd.DataFrame:
    rows = []
    for record in records:
        payload = record.model_dump(mode="json")
        sentiment = payload.pop("sentiment")
        rows.append(
            {
                **payload,
                "sentiment_label": sentiment["label"],
                "sentiment_score": sentiment["score"],
                "sentiment_confidence": sentiment["confidence"],
                "sentiment_model_name": sentiment["model_name"],
            }
        )
    frame = pd.DataFrame(rows)
    if frame.empty:
        return pd.DataFrame(columns=PARQUET_COLUMNS)
    return normalize_output_frame(frame)


def normalize_output_frame(frame: pd.DataFrame) -> pd.DataFrame:
    normalized = frame.copy()
    for column in PARQUET_COLUMNS:
        if column not in normalized.columns:
            normalized[column] = None
    normalized = normalized[PARQUET_COLUMNS]
    for column in ["published_at", "created_at"]:
        normalized[column] = pd.to_datetime(normalized[column], utc=True, errors="coerce")
    normalized["confidence"] = pd.to_numeric(normalized["confidence"], errors="coerce")
    normalized["sentiment_score"] = pd.to_numeric(normalized["sentiment_score"], errors="coerce")
    normalized["sentiment_confidence"] = pd.to_numeric(
        normalized["sentiment_confidence"], errors="coerce"
    )
    normalized["macro_score"] = pd.to_numeric(normalized["macro_score"], errors="coerce")
    for column in ["driver_scores", "evidence"]:
        normalized[column] = normalized[column].map(_json_dump)
    return normalized


def save_predictions_parquet(records: list[GoldImpactRecord], path: Path) -> pd.DataFrame:
    frame = records_to_frame(records)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    return frame


def append_predictions_parquet(records: list[GoldImpactRecord], path: Path) -> pd.DataFrame:
    new_frame = records_to_frame(records)
    if path.exists():
        existing = pd.read_parquet(path)
        combined = pd.concat([existing, new_frame], ignore_index=True)
    else:
        combined = new_frame
    combined = normalize_output_frame(combined)
    combined = combined.drop_duplicates("article_id", keep="last").reset_index(drop=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(path, index=False)
    return combined


def _json_dump(value: object) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, sort_keys=True)
