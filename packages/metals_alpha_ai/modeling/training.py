from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from metals_alpha_ai.features.labels import HORIZONS, create_labels
from metals_alpha_ai.modeling.artifacts import (
    artifact_root,
    horizon_artifact_dir,
    new_artifact_version,
    read_latest_version,
    write_json,
    write_latest_pointer,
)
from metals_alpha_ai.modeling.lightgbm_models import ModelBundle, train_bundle
from metals_alpha_ai.schemas import TrainResult
from metals_alpha_ai.settings import Settings


def build_training_frame(feature_store: pd.DataFrame) -> pd.DataFrame:
    labels = create_labels(feature_store)
    if labels.empty:
        return pd.DataFrame()
    return feature_store.merge(labels, on=["timestamp", "symbol"], how="inner")


def train_all_horizons(
    feature_store: pd.DataFrame,
    settings: Settings,
    symbol: str = "GLD",
) -> TrainResult:
    training_frame = build_training_frame(feature_store)
    if training_frame.empty:
        raise ValueError("Cannot train without feature rows and labels")

    artifact_version = new_artifact_version()
    root = artifact_root(settings, symbol, artifact_version)
    bundles: list[ModelBundle] = []
    warnings: list[str] = []
    metadata_paths: dict[str, str] = {}
    for horizon in HORIZONS:
        try:
            bundle = train_bundle(training_frame, symbol=symbol, horizon=horizon)
        except Exception as exc:  # noqa: BLE001 - continue other horizons and report
            warnings.append(f"{symbol} {horizon}: {exc}")
            continue
        horizon_dir = horizon_artifact_dir(settings, symbol, artifact_version, horizon)
        path = horizon_dir / "model.joblib"
        bundle.save(path)
        metadata = _training_metadata(training_frame, bundle, artifact_version)
        write_json(horizon_dir / "metadata.json", metadata)
        write_json(horizon_dir / "metrics.json", _metrics_payload(bundle))
        write_json(horizon_dir / "confusion_matrix.json", _confusion_payload(bundle))
        write_json(horizon_dir / "threshold_analysis.json", bundle.threshold_analysis)
        write_json(horizon_dir / "feature_importance.json", bundle.feature_importance)
        metadata_paths[horizon] = str(horizon_dir / "metadata.json")
        bundles.append(bundle)

    if not bundles:
        raise ValueError(f"No models trained for {symbol}; warnings={warnings}")

    write_latest_pointer(settings, symbol, artifact_version)
    return TrainResult(
        trained_at=datetime.now(UTC),
        symbol=symbol,
        horizons=[bundle.horizon for bundle in bundles],
        feature_count=len(bundles[0].feature_columns),
        rows=int((training_frame["symbol"] == symbol).sum()),
        validation_metrics={bundle.horizon: bundle.validation_metrics for bundle in bundles},
        model_paths={
            bundle.horizon: str(model_path(settings, symbol, bundle.horizon)) for bundle in bundles
        },
        artifact_version=artifact_version,
        artifact_dir=str(root),
        metadata_paths=metadata_paths,
        warnings=warnings,
    )


def model_path(settings: Settings, symbol: str, horizon: str) -> Path:
    version = read_latest_version(settings, symbol)
    if version:
        return horizon_artifact_dir(settings, symbol, version, horizon) / "model.joblib"
    return settings.model_dir / f"{symbol.lower()}_{horizon}_model.joblib"


def load_bundles(settings: Settings, symbol: str = "GLD") -> dict[str, ModelBundle]:
    bundles: dict[str, ModelBundle] = {}
    for horizon in HORIZONS:
        path = model_path(settings, symbol, horizon)
        if path.exists():
            bundles[horizon] = ModelBundle.load(path)
    return bundles


def _training_metadata(
    training_frame: pd.DataFrame,
    bundle: ModelBundle,
    artifact_version: str,
) -> dict[str, Any]:
    symbol_frame = training_frame.loc[training_frame["symbol"] == bundle.symbol]
    return {
        "artifact_version": artifact_version,
        "trained_at": bundle.trained_at.isoformat(),
        "symbol": bundle.symbol,
        "horizon": bundle.horizon,
        "classifier_family": bundle.classifier_family,
        "regressor_family": bundle.regressor_family,
        "baseline_family": "logistic_regression",
        "calibration": "sigmoid_cv_after_time_validation_model_selection",
        "model_selection": {
            "method": "time_ordered_validation_score",
            "score": "0.65 * balanced_accuracy + 0.35 * macro_f1",
            "candidates": [
                metric.get("classifier_family", "unknown")
                for metric in bundle.candidate_metrics
            ],
        },
        "regressor_selection": {
            "method": "lowest_validation_mae",
            "candidates": [
                metric.get("regressor_family", "unknown")
                for metric in bundle.regressor_candidate_metrics
            ],
        },
        "rows": int(len(symbol_frame)),
        "date_range": {
            "start": pd.Timestamp(symbol_frame["timestamp"].min()).isoformat(),
            "end": pd.Timestamp(symbol_frame["timestamp"].max()).isoformat(),
        },
        "feature_count": len(bundle.feature_columns),
        "feature_columns": bundle.feature_columns,
        "target_columns": {
            "direction": f"direction_{bundle.horizon}",
            "forward_return": f"forward_return_{bundle.horizon}",
        },
        "prediction_interval": {
            "method": "validation_residual_quantiles",
            "nominal_coverage": 0.80,
            "return_offsets": list(bundle.return_interval_offsets),
        },
        "leakage_controls": [
            "features sorted by timestamp before splitting",
            "targets use future returns only after feature rows are created",
            "train/validation/test split uses an embargo gap equal to the prediction horizon",
            "walk-forward folds train only on rows before validation windows",
            "macro and article features are backward-looking or same-window aggregates",
        ],
    }


def _metrics_payload(bundle: ModelBundle) -> dict[str, Any]:
    return {
        "summary": bundle.validation_metrics,
        "baseline_logistic_regression": bundle.baseline_metrics,
        "candidate_selection": bundle.candidate_metrics,
        "regressor_candidate_selection": bundle.regressor_candidate_metrics,
        "production_classifier": bundle.split_metrics,
        "walk_forward": bundle.walk_forward_metrics,
        "trading_metrics": bundle.trading_metrics,
    }


def _confusion_payload(bundle: ModelBundle) -> dict[str, Any]:
    return {
        "validation": bundle.split_metrics.get("validation", {})
        .get("metrics", {})
        .get("confusion_matrix", []),
        "test": bundle.split_metrics.get("test", {}).get("metrics", {}).get("confusion_matrix", []),
        "labels": [-1, 0, 1],
    }
