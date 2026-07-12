from __future__ import annotations

import pandas as pd

HORIZONS = {"1d": 1, "3d": 3, "5d": 5}


def create_labels(
    price_features: pd.DataFrame,
    atr_multiplier: float = 1.0,
    direction_neutral_atr_fraction: float = 0.50,
) -> pd.DataFrame:
    """Create forward-return labels with an explicit no-edge neutral band.

    `atr_multiplier` controls the stronger-move labels. Direction labels use a
    separate ATR fraction so small moves are not treated as tradable alpha.
    """

    if price_features.empty:
        return pd.DataFrame()

    rows = []
    frame = price_features.sort_values(["symbol", "timestamp"]).copy()
    for symbol, group in frame.groupby("symbol", sort=False):
        group = group.copy()
        for horizon, shift in HORIZONS.items():
            future_close = group["close"].shift(-shift)
            forward_return = (future_close / group["close"]) - 1.0
            threshold = (
                group["atr_pct_14"].fillna(
                    group["return_1d"].abs().rolling(5, min_periods=1).mean()
                )
                * atr_multiplier
            )
            neutral_band = (
                group["atr_pct_14"].fillna(
                    group["return_1d"].abs().rolling(5, min_periods=1).mean()
                )
                * direction_neutral_atr_fraction
            )
            group[f"forward_return_{horizon}"] = forward_return
            group[f"direction_{horizon}"] = _direction(forward_return, neutral_band)
            group[f"strong_up_{horizon}"] = forward_return >= threshold
            group[f"strong_down_{horizon}"] = forward_return <= -threshold
        group["symbol"] = symbol
        rows.append(
            group[
                [
                    "timestamp",
                    "symbol",
                    *[
                        col
                        for col in group.columns
                        if col.startswith(("forward_return_", "direction_", "strong_"))
                    ],
                ]
            ]
        )
    return pd.concat(rows, ignore_index=True)


def _direction(forward_return: pd.Series, neutral_band: pd.Series) -> pd.Series:
    labels = pd.Series(0, index=forward_return.index)
    labels.loc[forward_return > neutral_band] = 1
    labels.loc[forward_return < -neutral_band] = -1
    labels.loc[forward_return.isna()] = pd.NA
    return labels.astype("Int64")
