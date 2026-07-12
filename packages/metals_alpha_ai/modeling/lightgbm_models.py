from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from metals_alpha_ai.modeling.calibration import (
    fit_calibrated_classifier,
    fit_decision_calibrated_classifier,
)
from metals_alpha_ai.modeling.evaluation import (
    classification_metric_summary,
    temporal_train_validation_test_split,
    threshold_analysis,
    trading_metric_summary,
    walk_forward_validate,
)
from metals_alpha_ai.modeling.feature_importance import global_feature_importance

NON_FEATURE_COLUMNS = {
    "timestamp",
    "symbol",
    "source",
    "source_timezone",
    "open",
    "high",
    "low",
    "close",
    "adj_close",
    "volume",
}


@dataclass
class ModelBundle:
    symbol: str
    horizon: str
    feature_columns: list[str]
    classifier: object
    regressor: object
    validation_metrics: dict[str, float]
    classifier_family: str = "production"
    regressor_family: str = "production"
    baseline_classifier: object | None = None
    baseline_metrics: dict[str, Any] = field(default_factory=dict)
    split_metrics: dict[str, Any] = field(default_factory=dict)
    candidate_metrics: list[dict[str, Any]] = field(default_factory=list)
    regressor_candidate_metrics: list[dict[str, Any]] = field(default_factory=list)
    walk_forward_metrics: list[dict[str, Any]] = field(default_factory=list)
    threshold_analysis: list[dict[str, float]] = field(default_factory=list)
    trading_metrics: dict[str, float] = field(default_factory=dict)
    feature_importance: list[dict[str, float | str]] = field(default_factory=list)
    return_interval_offsets: tuple[float, float] = (0.0, 0.0)
    trained_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> ModelBundle:
        loaded = joblib.load(path)
        if not isinstance(loaded, ModelBundle):
            raise TypeError(f"Unexpected model artifact type: {type(loaded)!r}")
        return loaded

    def predict_frame(self, features: pd.DataFrame) -> pd.DataFrame:
        x_frame = (
            features.reindex(columns=self.feature_columns, fill_value=0.0)
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0.0)
        )
        proba = _predict_proba(self.classifier, x_frame)
        classes = list(getattr(self.classifier, "classes_", [-1, 0, 1]))
        probability_up = _class_probability(proba, classes, 1)
        probability_down = _class_probability(proba, classes, -1)
        probability_neutral = _class_probability(proba, classes, 0)
        expected_return = np.asarray(self.regressor.predict(x_frame), dtype=float)
        interval_offsets = getattr(self, "return_interval_offsets", (0.0, 0.0))
        interval_low, interval_high = sorted(float(value) for value in interval_offsets)
        expected_return_low = expected_return + interval_low
        expected_return_high = expected_return + interval_high
        if "close" in features.columns:
            current_price = (
                pd.to_numeric(features["close"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
            )
        else:
            current_price = np.zeros(len(features), dtype=float)
        output = features[["timestamp", "symbol"]].copy()
        output["horizon"] = self.horizon
        output["probability_up"] = probability_up
        output["probability_down"] = probability_down
        output["probability_neutral"] = probability_neutral
        output["expected_return"] = expected_return
        output["expected_return_low"] = expected_return_low
        output["expected_return_high"] = expected_return_high
        output["current_price"] = current_price
        output["predicted_price"] = np.maximum(0.0, current_price * (1.0 + expected_return))
        output["predicted_price_low"] = np.maximum(
            0.0, current_price * (1.0 + expected_return_low)
        )
        output["predicted_price_high"] = np.maximum(
            0.0, current_price * (1.0 + expected_return_high)
        )
        output["prediction_interval_coverage"] = 0.80
        output["confidence"] = np.maximum.reduce(
            [probability_up, probability_down, probability_neutral]
        )
        output["evaluation_split"] = _evaluation_split_labels(
            output["timestamp"], getattr(self, "split_metrics", {})
        )
        output["is_out_of_sample"] = output["evaluation_split"].eq("test")
        return output


def select_feature_columns(training_frame: pd.DataFrame) -> list[str]:
    numeric_columns = training_frame.select_dtypes(include=["number", "bool"]).columns.tolist()
    excluded_prefixes = ("forward_return_", "direction_", "strong_up_", "strong_down_")
    candidates = [
        column
        for column in numeric_columns
        if column not in NON_FEATURE_COLUMNS and not column.startswith(excluded_prefixes)
    ]
    selected = []
    for column in candidates:
        values = (
            pd.to_numeric(training_frame[column], errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0.0)
        )
        if values.nunique(dropna=False) > 1:
            selected.append(column)
    return selected


def train_bundle(
    training_frame: pd.DataFrame,
    symbol: str,
    horizon: str,
    random_state: int = 42,
) -> ModelBundle:
    target_direction = f"direction_{horizon}"
    target_return = f"forward_return_{horizon}"
    frame = (
        training_frame.loc[training_frame["symbol"] == symbol]
        .dropna(subset=[target_direction, target_return])
        .sort_values("timestamp")
    )
    if frame.empty:
        raise ValueError(f"No training rows for {symbol} {horizon}")

    feature_columns = select_feature_columns(frame)
    splits = temporal_train_validation_test_split(frame, embargo_rows=_horizon_to_rows(horizon))
    train = splits["train"]
    validation = splits["validation"]
    test = splits["test"]

    x_train = _feature_matrix(train, feature_columns)
    y_train = train[target_direction].astype(int)
    r_train = train[target_return].astype(float)
    x_validation = _feature_matrix(validation, feature_columns)
    y_validation = validation[target_direction].astype(int)
    r_validation = validation[target_return].astype(float)
    x_test = _feature_matrix(test, feature_columns)
    y_test = test[target_direction].astype(int)
    r_test = test[target_return].astype(float)

    baseline_classifier = _make_logistic_baseline(y_train, random_state)
    baseline_classifier = fit_calibrated_classifier(baseline_classifier, x_train, y_train)

    classifier, classifier_family, candidate_metrics = _select_classifier(
        x_train,
        y_train,
        x_validation,
        y_validation,
        random_state,
    )

    regressor, regressor_family, regressor_candidate_metrics = _select_regressor(
        x_train,
        r_train,
        x_validation,
        r_validation,
        random_state,
    )
    return_interval_offsets = _residual_interval(
        regressor, x_validation, r_validation, lower_quantile=0.10, upper_quantile=0.90
    )

    validation_metrics = _evaluation_metrics(
        classifier,
        regressor,
        x_validation,
        y_validation,
        r_validation,
        return_interval_offsets,
    )
    test_metrics = _evaluation_metrics(
        classifier,
        regressor,
        x_test,
        y_test,
        r_test,
        return_interval_offsets,
    )
    baseline_metrics = {
        "validation": _classification_only_metrics(baseline_classifier, x_validation, y_validation),
        "test": _classification_only_metrics(baseline_classifier, x_test, y_test),
    }
    test_probability_up = _class_probability(
        _predict_proba(classifier, x_test),
        [int(value) for value in getattr(classifier, "classes_", [-1, 0, 1])],
        1,
    )
    test_expected_returns = (
        np.asarray(regressor.predict(x_test), dtype=float) if not x_test.empty else np.array([])
    )
    validation_probability_up = _class_probability(
        _predict_proba(classifier, x_validation),
        [int(value) for value in getattr(classifier, "classes_", [-1, 0, 1])],
        1,
    )
    thresholds = (
        threshold_analysis(validation, validation_probability_up, r_validation)
        if not x_validation.empty
        else []
    )
    trading_metrics = (
        trading_metric_summary(test_probability_up, test_expected_returns, r_test)
        if not x_test.empty
        else {}
    )
    walk_forward_metrics = walk_forward_validate(
        frame,
        feature_columns,
        target_direction,
        lambda: _make_classifier_by_family(
            _base_classifier_family(classifier_family),
            frame[target_direction].astype(int),
            random_state,
        ),
        embargo_rows=_horizon_to_rows(horizon),
    )
    importance = global_feature_importance(classifier, x_train, feature_columns)

    return ModelBundle(
        symbol=symbol,
        horizon=horizon,
        feature_columns=feature_columns,
        classifier=classifier,
        regressor=regressor,
        validation_metrics=_summary_metrics(validation_metrics, test_metrics),
        classifier_family=classifier_family,
        regressor_family=regressor_family,
        baseline_classifier=baseline_classifier,
        baseline_metrics=baseline_metrics,
        candidate_metrics=candidate_metrics,
        regressor_candidate_metrics=regressor_candidate_metrics,
        split_metrics={
            "train": _split_metadata(train),
            "validation": {"metadata": _split_metadata(validation), "metrics": validation_metrics},
            "test": {"metadata": _split_metadata(test), "metrics": test_metrics},
        },
        walk_forward_metrics=walk_forward_metrics,
        threshold_analysis=thresholds,
        trading_metrics=trading_metrics,
        feature_importance=importance,
        return_interval_offsets=return_interval_offsets,
    )


def _make_logistic_baseline(y_train: pd.Series, random_state: int) -> object:
    if y_train.nunique() < 2:
        return DummyClassifier(strategy="most_frequent")
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=random_state,
        ),
    )


def _select_classifier(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_validation: pd.DataFrame,
    y_validation: pd.Series,
    random_state: int,
) -> tuple[object, str, list[dict[str, Any]]]:
    if y_train.nunique() < 2:
        classifier, family = _make_classifier(y_train, random_state)
        return classifier.fit(x_train, y_train), family, []

    candidate_metrics: list[dict[str, Any]] = []
    best_family = ""
    best_score = float("-inf")
    for family, candidate in _classifier_candidates(y_train, random_state):
        try:
            candidate.fit(x_train, y_train)
            metrics = _classification_only_metrics(candidate, x_validation, y_validation)
        except Exception as exc:  # noqa: BLE001 - one failed candidate should not stop training
            candidate_metrics.append(
                {
                    "classifier_family": family,
                    "selection_score": 0.0,
                    "error": str(exc),
                }
            )
            continue

        score = _candidate_selection_score(metrics)
        candidate_metrics.append(
            {
                "classifier_family": family,
                "selection_score": score,
                **metrics,
            }
        )
        if score > best_score:
            best_score = score
            best_family = family

    if not best_family:
        classifier, family = _make_classifier(y_train, random_state)
        return (
            fit_decision_calibrated_classifier(classifier, x_train, y_train),
            family,
            candidate_metrics,
        )

    selected = _make_classifier_by_family(best_family, y_train, random_state)
    calibrated = fit_decision_calibrated_classifier(selected, x_train, y_train)
    return calibrated, f"validation_selected_{best_family}", candidate_metrics


def _make_classifier(y_train: pd.Series, random_state: int) -> tuple[object, str]:
    family, classifier = _classifier_candidates(y_train, random_state)[0]
    return classifier, family


def _classifier_candidates(y_train: pd.Series, random_state: int) -> list[tuple[str, object]]:
    if y_train.nunique() < 2:
        return [("dummy_most_frequent", DummyClassifier(strategy="most_frequent"))]

    candidates: list[tuple[str, object]] = []
    try:
        from lightgbm import LGBMClassifier

        candidates.append(
            (
                "lightgbm_balanced",
                LGBMClassifier(
                    objective="multiclass",
                    n_estimators=220,
                    learning_rate=0.03,
                    num_leaves=11,
                    min_child_samples=30,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_lambda=0.2,
                    class_weight="balanced",
                    random_state=random_state,
                    verbose=-1,
                ),
            )
        )
    except Exception:  # noqa: BLE001 - sklearn fallback is used in lightweight environments
        pass

    candidates.extend(
        [
            (
                "sklearn_hist_gradient_boosting_balanced",
                _hist_gradient_boosting(random_state),
            ),
            (
                "random_forest_balanced",
                RandomForestClassifier(
                    n_estimators=180,
                    max_depth=6,
                    min_samples_leaf=10,
                    class_weight="balanced_subsample",
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
            (
                "extra_trees_balanced",
                ExtraTreesClassifier(
                    n_estimators=180,
                    max_depth=6,
                    min_samples_leaf=10,
                    class_weight="balanced",
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
            (
                "gradient_boosting_shallow",
                GradientBoostingClassifier(
                    n_estimators=140,
                    learning_rate=0.035,
                    max_depth=2,
                    min_samples_leaf=10,
                    random_state=random_state,
                ),
            ),
            ("logistic_regression_balanced", _make_logistic_baseline(y_train, random_state)),
        ]
    )
    return candidates


def _make_classifier_by_family(family: str, y_train: pd.Series, random_state: int) -> object:
    for candidate_family, candidate in _classifier_candidates(y_train, random_state):
        if candidate_family == family:
            return candidate
    return _make_classifier(y_train, random_state)[0]


def _hist_gradient_boosting(random_state: int) -> HistGradientBoostingClassifier:
    try:
        return HistGradientBoostingClassifier(
            max_iter=180,
            learning_rate=0.035,
            l2_regularization=0.08,
            max_leaf_nodes=15,
            min_samples_leaf=25,
            class_weight="balanced",
            random_state=random_state,
        )
    except TypeError:
        return HistGradientBoostingClassifier(
            max_iter=180,
            learning_rate=0.035,
            l2_regularization=0.08,
            max_leaf_nodes=15,
            min_samples_leaf=25,
            random_state=random_state,
        )


def _base_classifier_family(classifier_family: str) -> str:
    return classifier_family.removeprefix("validation_selected_")


def _candidate_selection_score(metrics: dict[str, Any]) -> float:
    balanced_accuracy = float(metrics.get("balanced_accuracy", 0.0))
    macro_f1 = float(metrics.get("macro_f1", 0.0))
    return (0.65 * balanced_accuracy) + (0.35 * macro_f1)


def _horizon_to_rows(horizon: str) -> int:
    return int(horizon.removesuffix("d")) if horizon.endswith("d") else 0


def _select_regressor(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_validation: pd.DataFrame,
    y_validation: pd.Series,
    random_state: int,
) -> tuple[object, str, list[dict[str, Any]]]:
    metrics: list[dict[str, Any]] = []
    best_model: object | None = None
    best_family = ""
    best_mae = float("inf")
    for family, candidate in _regressor_candidates(y_train, random_state):
        try:
            candidate.fit(x_train, y_train)
            predictions = np.asarray(candidate.predict(x_validation), dtype=float)
            mae = float(mean_absolute_error(y_validation, predictions))
        except Exception as exc:  # noqa: BLE001 - keep other candidates available
            metrics.append({"regressor_family": family, "error": str(exc)})
            continue
        metrics.append({"regressor_family": family, "validation_mae": mae})
        if mae < best_mae:
            best_model = candidate
            best_family = family
            best_mae = mae
    if best_model is None:
        fallback = DummyRegressor(strategy="constant", constant=0.0)
        fallback.fit(x_train, y_train)
        return fallback, "zero_return_baseline", metrics
    return best_model, f"validation_selected_{best_family}", metrics


def _regressor_candidates(
    y_train: pd.Series,
    random_state: int,
) -> list[tuple[str, object]]:
    if y_train.nunique() < 2:
        return [("zero_return_baseline", DummyRegressor(strategy="constant", constant=0.0))]

    candidates: list[tuple[str, object]] = [
        ("zero_return_baseline", DummyRegressor(strategy="constant", constant=0.0)),
        (
            "ridge_return",
            make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
        ),
        (
            "hist_gradient_boosting_return",
            HistGradientBoostingRegressor(
                max_iter=180,
                learning_rate=0.035,
                l2_regularization=0.10,
                max_leaf_nodes=15,
                min_samples_leaf=25,
                random_state=random_state,
            ),
        ),
        (
            "random_forest_return",
            RandomForestRegressor(
                n_estimators=200,
                min_samples_leaf=2,
                max_depth=6,
                random_state=random_state,
                n_jobs=-1,
            ),
        ),
        (
            "extra_trees_return",
            ExtraTreesRegressor(
                n_estimators=200,
                min_samples_leaf=5,
                max_depth=6,
                random_state=random_state,
                n_jobs=-1,
            ),
        ),
    ]
    try:
        from lightgbm import LGBMRegressor

        candidates.insert(
            1,
            (
                "lightgbm_return",
                LGBMRegressor(
                    objective="regression",
                    n_estimators=250,
                    learning_rate=0.03,
                    num_leaves=15,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=random_state,
                    verbose=-1,
                ),
            ),
        )
    except Exception:  # noqa: BLE001
        pass
    return candidates


def _evaluation_metrics(
    classifier: object,
    regressor: object,
    x_frame: pd.DataFrame,
    y_direction: pd.Series,
    returns: pd.Series,
    return_interval_offsets: tuple[float, float],
) -> dict[str, Any]:
    if x_frame.empty:
        return {"accuracy": 0.0, "macro_f1": 0.0, "return_mae": 0.0}
    y_pred = classifier.predict(x_frame)
    proba = _predict_proba(classifier, x_frame)
    classes = [int(value) for value in getattr(classifier, "classes_", [-1, 0, 1])]
    metrics = classification_metric_summary(y_direction, y_pred, proba, classes)
    r_pred = np.asarray(regressor.predict(x_frame), dtype=float)
    return_mae = float(mean_absolute_error(returns, r_pred))
    naive_mae = float(mean_absolute_error(returns, np.zeros(len(returns), dtype=float)))
    metrics["return_mae"] = return_mae
    metrics["return_naive_mae"] = naive_mae
    metrics["return_skill"] = float(1.0 - (return_mae / naive_mae)) if naive_mae > 0 else 0.0
    interval_low, interval_high = sorted(return_interval_offsets)
    lower = r_pred + interval_low
    upper = r_pred + interval_high
    actual = returns.to_numpy(dtype=float)
    metrics["return_interval_coverage"] = float(
        np.mean((actual >= lower) & (actual <= upper))
    )
    metrics["return_interval_mean_width"] = float(np.mean(upper - lower))
    return metrics


def _classification_only_metrics(
    classifier: object, x_frame: pd.DataFrame, y_direction: pd.Series
) -> dict[str, Any]:
    if x_frame.empty:
        return {"accuracy": 0.0, "macro_f1": 0.0}
    y_pred = classifier.predict(x_frame)
    proba = _predict_proba(classifier, x_frame)
    classes = [int(value) for value in getattr(classifier, "classes_", [-1, 0, 1])]
    return classification_metric_summary(y_direction, y_pred, proba, classes)


def _summary_metrics(
    validation_metrics: dict[str, Any], test_metrics: dict[str, Any]
) -> dict[str, float]:
    return {
        "validation_accuracy": float(validation_metrics.get("accuracy", 0.0)),
        "validation_macro_f1": float(validation_metrics.get("macro_f1", 0.0)),
        "test_accuracy": float(test_metrics.get("accuracy", 0.0)),
        "test_macro_f1": float(test_metrics.get("macro_f1", 0.0)),
        "test_return_mae": float(test_metrics.get("return_mae", 0.0)),
        "test_return_naive_mae": float(test_metrics.get("return_naive_mae", 0.0)),
        "test_return_skill": float(test_metrics.get("return_skill", 0.0)),
        "test_return_interval_coverage": float(
            test_metrics.get("return_interval_coverage", 0.0)
        ),
        "test_return_interval_mean_width": float(
            test_metrics.get("return_interval_mean_width", 0.0)
        ),
    }


def _residual_interval(
    regressor: object,
    x_frame: pd.DataFrame,
    returns: pd.Series,
    lower_quantile: float,
    upper_quantile: float,
) -> tuple[float, float]:
    if x_frame.empty:
        return (0.0, 0.0)
    predictions = np.asarray(regressor.predict(x_frame), dtype=float)
    residuals = returns.to_numpy(dtype=float) - predictions
    return (
        float(np.quantile(residuals, lower_quantile)),
        float(np.quantile(residuals, upper_quantile)),
    )


def _evaluation_split_labels(
    timestamps: pd.Series,
    split_metrics: dict[str, Any],
) -> pd.Series:
    labels = pd.Series("pre_test", index=timestamps.index, dtype="object")
    test_payload = split_metrics.get("test", {}) if isinstance(split_metrics, dict) else {}
    metadata = test_payload.get("metadata", {}) if isinstance(test_payload, dict) else {}
    start = metadata.get("start")
    end = metadata.get("end")
    if not start or not end:
        return labels
    values = pd.to_datetime(timestamps, utc=True)
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    labels.loc[(values >= start_ts) & (values <= end_ts)] = "test"
    labels.loc[values > end_ts] = "post_test"
    return labels


def _split_metadata(frame: pd.DataFrame) -> dict[str, Any]:
    if frame.empty:
        return {"rows": 0}
    return {
        "rows": int(len(frame)),
        "start": pd.Timestamp(frame["timestamp"].iloc[0]).isoformat(),
        "end": pd.Timestamp(frame["timestamp"].iloc[-1]).isoformat(),
    }


def _feature_matrix(frame: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    return frame[feature_columns].replace([np.inf, -np.inf], np.nan).fillna(0.0)


def _predict_proba(classifier: object, x_frame: pd.DataFrame) -> np.ndarray:
    if hasattr(classifier, "predict_proba"):
        return np.asarray(classifier.predict_proba(x_frame), dtype=float)
    predictions = np.asarray(classifier.predict(x_frame), dtype=int)
    classes = sorted(set(predictions.tolist()) | {-1, 0, 1})
    proba = np.zeros((len(predictions), len(classes)), dtype=float)
    for index, prediction in enumerate(predictions):
        proba[index, classes.index(int(prediction))] = 1.0
    classifier.classes_ = np.asarray(classes)
    return proba


def _class_probability(proba: np.ndarray, classes: list[Any], target: int) -> np.ndarray:
    if target not in classes:
        return np.zeros(proba.shape[0], dtype=float)
    return proba[:, classes.index(target)]
