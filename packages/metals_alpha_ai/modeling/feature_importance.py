from __future__ import annotations

import numpy as np
import pandas as pd


def global_feature_importance(
    classifier: object,
    x_frame: pd.DataFrame,
    feature_columns: list[str],
    top_n: int = 30,
) -> list[dict[str, float | str]]:
    shap_values = _try_shap_values(classifier, x_frame)
    if shap_values is not None:
        raw = np.abs(shap_values).mean(axis=0)
    else:
        raw = _fallback_importance(classifier, feature_columns)

    total = float(np.sum(np.abs(raw))) or 1.0
    order = np.argsort(np.abs(raw))[::-1][:top_n]
    return [
        {"feature": feature_columns[index], "importance": float(abs(raw[index]) / total)}
        for index in order
    ]


def _try_shap_values(classifier: object, x_frame: pd.DataFrame) -> np.ndarray | None:
    if x_frame.empty:
        return None
    try:
        import shap

        estimator = _unwrap_estimator(classifier)
        explainer = shap.TreeExplainer(estimator)
        values = explainer.shap_values(x_frame)
        if isinstance(values, list):
            values = values[-1]
        values_array = np.asarray(values)
        if values_array.ndim == 3:
            values_array = values_array[:, :, -1]
        return values_array
    except Exception:  # noqa: BLE001 - non-tree/calibrated/no-shap fallback
        return None


def _fallback_importance(classifier: object, feature_columns: list[str]) -> np.ndarray:
    estimator = _unwrap_estimator(classifier)
    if hasattr(estimator, "feature_importances_"):
        raw = np.asarray(estimator.feature_importances_, dtype=float)
    elif hasattr(estimator, "coef_"):
        raw = np.abs(np.asarray(estimator.coef_, dtype=float)).mean(axis=0)
    else:
        raw = np.ones(len(feature_columns), dtype=float)
    if len(raw) != len(feature_columns):
        return np.ones(len(feature_columns), dtype=float)
    return raw


def _unwrap_estimator(classifier: object) -> object:
    if hasattr(classifier, "decision_model"):
        return classifier.decision_model
    if hasattr(classifier, "calibrated_classifiers_") and classifier.calibrated_classifiers_:
        calibrated = classifier.calibrated_classifiers_[0]
        return getattr(calibrated, "estimator", classifier)
    if hasattr(classifier, "estimator"):
        return classifier.estimator
    return classifier
