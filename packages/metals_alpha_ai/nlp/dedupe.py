from __future__ import annotations

import json

import numpy as np
import pandas as pd

from metals_alpha_ai.nlp.embeddings import EmbeddingModel
from metals_alpha_ai.utils.text import normalize_text, title_similarity


def deduplicate_articles(
    articles: pd.DataFrame,
    embedding_model: EmbeddingModel | None = None,
    title_threshold: float = 0.92,
    embedding_threshold: float = 0.94,
) -> pd.DataFrame:
    """Deduplicate by URL, title similarity, and embedding similarity."""

    if articles.empty:
        return articles.copy()

    frame = articles.copy()
    frame["url_norm"] = frame["url"].fillna("").astype(str).str.strip().str.lower()
    frame["title_norm"] = frame["title"].fillna("").astype(str).map(normalize_text)
    frame = frame.sort_values("published_at").drop_duplicates("url_norm", keep="last")
    frame = frame.reset_index(drop=True)

    model = embedding_model or EmbeddingModel()
    summary = (
        frame["summary"].fillna("") if "summary" in frame.columns else pd.Series([""] * len(frame))
    )
    texts = (frame["title"].fillna("") + " " + summary).tolist()
    vectors = model.encode(texts)

    keep = np.ones(len(frame), dtype=bool)
    for i in range(len(frame)):
        if not keep[i]:
            continue
        for j in range(i + 1, len(frame)):
            if not keep[j]:
                continue
            same_title = (
                title_similarity(str(frame.loc[i, "title"]), str(frame.loc[j, "title"]))
                >= title_threshold
            )
            same_embedding = _cosine(vectors[i], vectors[j]) >= embedding_threshold
            if same_title or same_embedding:
                keep[j] = False

    deduped = frame.loc[keep].drop(columns=["url_norm", "title_norm"]).reset_index(drop=True)
    if "provider_metadata" in deduped.columns:
        deduped["provider_metadata"] = deduped["provider_metadata"].map(
            lambda value: json.dumps(value, sort_keys=True) if isinstance(value, dict) else value
        )
    return deduped


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denominator == 0:
        return 0.0
    return float(np.dot(left, right) / denominator)
