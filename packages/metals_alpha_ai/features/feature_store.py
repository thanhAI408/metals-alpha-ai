from __future__ import annotations

import pandas as pd

from metals_alpha_ai.features.article_features import DRIVER_TAGS
from metals_alpha_ai.features.event_features import build_event_feature_table
from metals_alpha_ai.features.price_features import build_price_features

FEATURE_SCHEMA_VERSION = "gold_feature_schema_v5_gold_only"

CROSS_ASSET_FEATURE_COLUMNS = [
    "return_1d",
    "return_3d",
    "return_5d",
    "return_10d",
    "return_20d",
    "return_60d",
    "realized_vol_20d",
    "vol_ratio_5d_20d",
    "sma_5_20_spread",
    "sma_20_50_spread",
    "sma_50_200_spread",
    "close_to_sma_20",
    "close_to_sma_50",
    "close_to_sma_200",
    "macd_12_26",
    "rsi_14_centered",
    "atr_pct_14",
    "intraday_range_pct",
    "drawdown_20d",
    "drawdown_60d",
    "volume_trend_5d_20d",
    "volume_zscore_20",
]


def build_macro_feature_table(macro: pd.DataFrame) -> pd.DataFrame:
    if macro.empty:
        return pd.DataFrame()
    frame = macro.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    pivot = (
        frame.pivot_table(index="timestamp", columns="series_id", values="value", aggfunc="last")
        .sort_index()
        .ffill()
        .reset_index()
    )
    pivot.columns = ["timestamp", *[f"macro_{column}" for column in pivot.columns[1:]]]
    for column in pivot.columns:
        if column.startswith("macro_"):
            pivot[f"{column}_chg_5d"] = pivot[column].pct_change(5)
    # FRED observations are dated by observation date, not release timestamp. Shift availability
    # one daily bar forward so the model cannot use same-day macro values at the signal timestamp.
    pivot["timestamp"] = pivot["timestamp"] + pd.Timedelta(days=1)
    return pivot


def build_feature_store(
    prices: pd.DataFrame,
    macro: pd.DataFrame,
    article_features: pd.DataFrame,
    events: pd.DataFrame | None = None,
) -> pd.DataFrame:
    price_features = build_price_features(prices)
    if price_features.empty:
        return pd.DataFrame()

    features = _add_cross_asset_features(price_features.copy())
    features["timestamp"] = pd.to_datetime(features["timestamp"], utc=True)

    macro_features = build_macro_feature_table(macro)
    if not macro_features.empty:
        macro_features["timestamp"] = pd.to_datetime(macro_features["timestamp"], utc=True)
        merged = []
        for symbol, group in features.groupby("symbol", sort=False):
            group = pd.merge_asof(
                group.sort_values("timestamp"),
                macro_features.sort_values("timestamp"),
                on="timestamp",
                direction="backward",
            )
            group["symbol"] = symbol
            merged.append(group)
        features = pd.concat(merged, ignore_index=True)

    article_daily = _pivot_article_features(article_features)
    if not article_daily.empty:
        features["_feature_date"] = features["timestamp"].dt.floor("D")
        article_daily["_feature_date"] = pd.to_datetime(
            article_daily["timestamp"], utc=True
        ).dt.floor("D")
        features = features.merge(
            article_daily.drop(columns=["timestamp"]),
            on=["_feature_date", "symbol"],
            how="left",
        ).drop(columns=["_feature_date"])

    event_frame = pd.DataFrame() if events is None else events
    event_features = build_event_feature_table(features[["timestamp", "symbol"]], event_frame)
    if not event_features.empty:
        features = features.merge(event_features, on=["timestamp", "symbol"], how="left")

    numeric_columns = features.select_dtypes(include=["number", "bool"]).columns
    features[numeric_columns] = features[numeric_columns].fillna(0.0)
    features = pd.concat(
        [
            features,
            pd.Series(
                FEATURE_SCHEMA_VERSION,
                index=features.index,
                name="feature_schema_version",
            ),
        ],
        axis=1,
    )
    return features.sort_values(["symbol", "timestamp"]).reset_index(drop=True)


def _add_cross_asset_features(price_features: pd.DataFrame) -> pd.DataFrame:
    if price_features.empty or "symbol" not in price_features.columns:
        return price_features

    frame = price_features.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    symbols = sorted(frame["symbol"].dropna().astype(str).unique().tolist())
    rows: list[pd.DataFrame] = []
    available_columns = [
        column for column in CROSS_ASSET_FEATURE_COLUMNS if column in frame.columns
    ]
    if not available_columns:
        return frame

    source_frames: dict[str, pd.DataFrame] = {}
    for source_symbol in symbols:
        prefix = _symbol_feature_prefix(source_symbol)
        source = (
            frame.loc[
                frame["symbol"].astype(str) == source_symbol,
                ["timestamp", *available_columns],
            ]
            .sort_values("timestamp")
            .copy()
        )
        source_frames[source_symbol] = source.rename(
            columns={column: f"cross_{prefix}_{column}" for column in available_columns}
        )

    for target_symbol, group in frame.groupby("symbol", sort=False):
        enriched = group.sort_values("timestamp").copy()
        for source_symbol, source in source_frames.items():
            if str(source_symbol) == str(target_symbol) or source.empty:
                continue
            enriched = pd.merge_asof(
                enriched.sort_values("timestamp"),
                source,
                on="timestamp",
                direction="backward",
            )
        enriched["symbol"] = target_symbol
        rows.append(enriched)

    return pd.concat(rows, ignore_index=True)


def _symbol_feature_prefix(symbol: str) -> str:
    return (
        symbol.upper()
        .replace("=", "_")
        .replace("^", "")
        .replace("-", "_")
        .replace(".", "_")
    )


def _pivot_article_features(article_features: pd.DataFrame) -> pd.DataFrame:
    if article_features.empty:
        return pd.DataFrame()

    frame = article_features.copy()
    # News published during day T should not be joined to the day-T midnight/close feature row.
    # Make the aggregate available from the next daily bar to avoid headline lookahead leakage.
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True).dt.floor("1D") + pd.Timedelta(
        days=1
    )
    aggregations = {
        "article_count": "sum",
        "bullish_count": "sum",
        "bearish_count": "sum",
        "neutral_count": "sum",
        "news_volume": "sum",
        "source_diversity": "mean",
        "topic_novelty_score": "mean",
        "mean_relevance": "mean",
        "mean_gold_confidence": "mean",
        "sentiment_score": "mean",
        "directional_article_score": "mean",
    }
    for tag in DRIVER_TAGS:
        column = f"driver_{tag}"
        if column in frame.columns:
            aggregations[column] = "sum"

    rows = []
    for window, group in frame.groupby("window", sort=False):
        grouped = group.groupby(["timestamp", "symbol"], as_index=False).agg(aggregations)
        rename = {
            column: f"news_{window}_{column}"
            for column in grouped.columns
            if column not in {"timestamp", "symbol"}
        }
        rows.append(grouped.rename(columns=rename))
    if not rows:
        return pd.DataFrame()

    output = rows[0]
    for row in rows[1:]:
        output = output.merge(row, on=["timestamp", "symbol"], how="outer")
    numeric_columns = output.select_dtypes(include=["number", "bool"]).columns
    output[numeric_columns] = output[numeric_columns].fillna(0.0)
    return output
