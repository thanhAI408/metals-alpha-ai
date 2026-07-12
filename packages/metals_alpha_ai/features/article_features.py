from __future__ import annotations

import json

import pandas as pd

from metals_alpha_ai.nlp.classifiers import DRIVER_TAGS, GoldArticleClassifier
from metals_alpha_ai.nlp.embeddings import EmbeddingModel
from metals_alpha_ai.utils.text import normalize_text

WINDOWS = {"30m": "30min", "4h": "4h", "1d": "1D"}


def classify_articles(
    articles: pd.DataFrame,
    classifier: GoldArticleClassifier | None = None,
) -> pd.DataFrame:
    if articles.empty:
        return pd.DataFrame()

    classifier = classifier or GoldArticleClassifier()
    rows: list[dict[str, object]] = []
    for row in articles.to_dict("records"):
        classification = classifier.classify(
            article_id=str(row["article_id"]),
            title=str(row.get("title", "")),
            summary=str(row.get("summary", "")),
            body=str(row.get("body", "")),
        )
        payload = classification.model_dump()
        payload["driver_tags"] = json.dumps(payload["driver_tags"])
        rows.append(payload)
    return pd.DataFrame(rows)


def build_article_feature_table(
    articles: pd.DataFrame, classifications: pd.DataFrame
) -> pd.DataFrame:
    if articles.empty or classifications.empty:
        return pd.DataFrame()

    merged = (
        articles.drop_duplicates("article_id", keep="last")
        .merge(
            classifications.drop_duplicates("article_id", keep="last"),
            on="article_id",
            how="inner",
        )
    )
    merged["published_at"] = pd.to_datetime(merged["published_at"], utc=True)
    merged["driver_tags_list"] = merged["driver_tags"].map(_load_tags)
    merged["title_norm"] = merged["title"].fillna("").astype(str).map(normalize_text)
    merged["topic_novelty_score"] = _topic_novelty_scores(merged)
    rows: list[dict[str, object]] = []

    label_column = "label_gold"
    relevance_column = "relevance_gold"
    asset_frame = merged.loc[merged[relevance_column] >= 0.15].copy()
    if asset_frame.empty:
        return pd.DataFrame()
    asset_frame["direction_score"] = asset_frame[label_column].map(_label_score).astype(float)
    for window_name, pandas_window in WINDOWS.items():
        bucketed = asset_frame.copy()
        bucketed["timestamp"] = bucketed["published_at"].dt.floor(pandas_window)
        grouped = bucketed.groupby("timestamp", as_index=False)
        base = grouped.agg(
            article_count=("article_id", "count"),
            bullish_count=(
                label_column,
                lambda values: int(sum(str(v).startswith("bullish") for v in values)),
            ),
            bearish_count=(
                label_column,
                lambda values: int(sum(str(v).startswith("bearish") for v in values)),
            ),
            neutral_count=(
                label_column,
                lambda values: int(sum(str(v).startswith("neutral") for v in values)),
            ),
            news_volume=("article_id", "count"),
            source_diversity=("source", "nunique"),
            topic_novelty_score=("topic_novelty_score", "mean"),
            mean_relevance=(relevance_column, "mean"),
            mean_gold_confidence=("gold_confidence", "mean"),
            sentiment_score=("sentiment_score", "mean"),
            directional_article_score=("direction_score", "mean"),
        )
        for _, feature_row in base.iterrows():
            source_rows = bucketed.loc[bucketed["timestamp"] == feature_row["timestamp"]]
            payload = feature_row.to_dict()
            payload["symbol"] = "GLD"
            payload["window"] = window_name
            for tag in DRIVER_TAGS:
                payload[f"driver_{tag}"] = int(
                    sum(tag in tags for tags in source_rows["driver_tags_list"])
                )
            rows.append(payload)

    return pd.DataFrame(rows).sort_values(["symbol", "window", "timestamp"]).reset_index(drop=True)


def _label_score(label: str) -> int:
    if label.startswith("bullish"):
        return 1
    if label.startswith("bearish"):
        return -1
    return 0


def _load_tags(value: object) -> list[str]:
    if isinstance(value, list):
        return [str(item) for item in value]
    if isinstance(value, str) and value:
        try:
            loaded = json.loads(value)
        except json.JSONDecodeError:
            return []
        if isinstance(loaded, list):
            return [str(item) for item in loaded]
    return []


def _topic_novelty_scores(articles: pd.DataFrame) -> pd.Series:
    if articles.empty:
        return pd.Series(dtype=float)
    ordered = articles.sort_values("published_at").copy()
    texts = (ordered["title"].fillna("") + " " + ordered.get("summary", "").fillna("")).tolist()
    vectors = EmbeddingModel(dim=64).encode(texts)
    novelty: list[float] = []
    for index, vector in enumerate(vectors):
        if index == 0:
            novelty.append(1.0)
            continue
        previous = vectors[:index]
        denominator = (previous**2).sum(axis=1) ** 0.5 * float((vector**2).sum() ** 0.5)
        similarities = (previous @ vector) / denominator.clip(min=1e-12)
        novelty.append(float(max(0.0, 1.0 - similarities.max())))
    return pd.Series(novelty, index=ordered.index).reindex(articles.index).fillna(1.0)
