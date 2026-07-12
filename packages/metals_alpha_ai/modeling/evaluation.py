from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

ModelFactory = Callable[[], object]


def temporal_train_validation_test_split(
    frame: pd.DataFrame,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
    embargo_rows: int = 0,
) -> dict[str, pd.DataFrame]:
    ordered = frame.sort_values("timestamp").reset_index(drop=True)
    train_end = max(1, int(len(ordered) * train_fraction))
    validation_end = max(train_end + 1, int(len(ordered) * (train_fraction + validation_fraction)))
    validation_end = min(validation_end, len(ordered) - 1)
    embargo = max(0, int(embargo_rows))
    train_stop = max(1, train_end - embargo)
    validation_stop = max(train_end + 1, validation_end - embargo)
    return {
        "train": ordered.iloc[:train_stop].copy(),
        "validation": ordered.iloc[train_end:validation_stop].copy(),
        "test": ordered.iloc[validation_end:].copy(),
    }


def walk_forward_splits(
    frame: pd.DataFrame,
    min_train_size: int = 40,
    validation_size: int = 10,
    max_splits: int = 5,
    embargo_rows: int = 0,
) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    ordered = frame.sort_values("timestamp").reset_index(drop=True)
    effective_min_train = max(min_train_size, int(len(ordered) * 0.50))
    if len(ordered) < effective_min_train + validation_size:
        split_at = max(1, int(len(ordered) * 0.75))
        train_stop = max(1, split_at - max(0, embargo_rows))
        return [(ordered.iloc[:train_stop].copy(), ordered.iloc[split_at:].copy())]

    splits: list[tuple[pd.DataFrame, pd.DataFrame]] = []
    last_start = len(ordered) - validation_size
    split_points = sorted(
        set(
            np.linspace(
                effective_min_train,
                last_start,
                num=max_splits,
                dtype=int,
            ).tolist()
        )
    )
    for split_end in split_points:
        train_stop = max(1, split_end - max(0, embargo_rows))
        train = ordered.iloc[:train_stop].copy()
        validation = ordered.iloc[split_end : split_end + validation_size].copy()
        splits.append((train, validation))
    return splits


def classification_metric_summary(
    y_true: pd.Series,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None,
    classes: list[int],
) -> dict[str, Any]:
    if len(y_true) == 0:
        return {}
    metrics: dict[str, Any] = {
        "accuracy": _finite(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": _finite(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": _finite(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_macro": _finite(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "recall_macro": _finite(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[-1, 0, 1]).tolist(),
        "classes": classes,
    }
    if y_proba is not None and 1 in classes:
        up_index = classes.index(1)
        metrics["mean_probability_up"] = _finite(float(y_proba[:, up_index].mean()))
    return metrics


def walk_forward_validate(
    frame: pd.DataFrame,
    feature_columns: list[str],
    target_column: str,
    model_factory: ModelFactory,
    embargo_rows: int = 0,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for index, (train, validation) in enumerate(
        walk_forward_splits(frame, embargo_rows=embargo_rows), start=1
    ):
        if train[target_column].nunique() < 2 or validation.empty:
            continue
        model = model_factory()
        x_train = _feature_matrix(train, feature_columns)
        y_train = train[target_column].astype(int)
        x_validation = _feature_matrix(validation, feature_columns)
        y_validation = validation[target_column].astype(int)
        model.fit(x_train, y_train)
        y_pred = model.predict(x_validation)
        y_proba = model.predict_proba(x_validation) if hasattr(model, "predict_proba") else None
        classes = [int(value) for value in getattr(model, "classes_", sorted(y_train.unique()))]
        results.append(
            {
                "fold": index,
                "train_start": pd.Timestamp(train["timestamp"].iloc[0]).isoformat(),
                "train_end": pd.Timestamp(train["timestamp"].iloc[-1]).isoformat(),
                "validation_start": pd.Timestamp(validation["timestamp"].iloc[0]).isoformat(),
                "validation_end": pd.Timestamp(validation["timestamp"].iloc[-1]).isoformat(),
                **classification_metric_summary(y_validation, y_pred, y_proba, classes),
            }
        )
    return results


def threshold_analysis(
    frame: pd.DataFrame,
    probability_up: np.ndarray,
    forward_returns: pd.Series,
    thresholds: tuple[float, ...] = (0.50, 0.55, 0.60, 0.65, 0.70),
) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    for threshold in thresholds:
        signals = probability_up >= threshold
        selected_returns = forward_returns.loc[signals]
        rows.append(
            {
                "threshold": threshold,
                "signal_count": float(signals.sum()),
                "coverage": _finite(float(signals.mean())),
                "mean_forward_return": _finite(float(selected_returns.mean()))
                if len(selected_returns)
                else 0.0,
                "hit_rate": _finite(float((selected_returns > 0).mean()))
                if len(selected_returns)
                else 0.0,
                "turnover_proxy": _finite(
                    float(pd.Series(signals.astype(int)).diff().abs().mean())
                ),
            }
        )
    return rows


def trading_metric_summary(
    probability_up: np.ndarray,
    expected_returns: np.ndarray,
    forward_returns: pd.Series,
    confidence_threshold: float = 0.60,
    cost_buffer: float = 0.0008,
) -> dict[str, float]:
    signals = (probability_up >= confidence_threshold) & (expected_returns > cost_buffer)
    selected_returns = forward_returns.loc[signals]
    return {
        "trade_count": float(signals.sum()),
        "coverage": _finite(float(signals.mean())),
        "mean_trade_return": _finite(float(selected_returns.mean()))
        if len(selected_returns)
        else 0.0,
        "hit_rate": _finite(float((selected_returns > 0).mean())) if len(selected_returns) else 0.0,
        "turnover_proxy": _finite(float(pd.Series(signals.astype(int)).diff().abs().mean())),
    }


def _feature_matrix(frame: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    return frame[feature_columns].replace([np.inf, -np.inf], np.nan).fillna(0.0)


def _finite(value: float, fallback: float = 0.0) -> float:
    return value if np.isfinite(value) else fallback
