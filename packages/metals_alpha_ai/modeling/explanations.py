from __future__ import annotations

import numpy as np
import pandas as pd

from metals_alpha_ai.modeling.explainability import explain_feature
from metals_alpha_ai.modeling.lightgbm_models import ModelBundle


def explain_feature_row(
    bundle: ModelBundle, feature_row: pd.DataFrame, top_n: int = 8
) -> list[dict[str, float | str]]:
    """Return top local feature contributions for a tabular signal."""

    x_frame = feature_row.reindex(columns=bundle.feature_columns, fill_value=0.0)
    shap_values = _try_shap(bundle, x_frame)
    if shap_values is not None:
        values = shap_values
    else:
        values = _fallback_contributions(bundle, x_frame)

    row_values = np.asarray(values).reshape(-1)
    order = np.argsort(np.abs(row_values))[::-1][:top_n]
    return [
        {
            "feature": bundle.feature_columns[index],
            **explain_feature(bundle.feature_columns[index]),
            "contribution": float(row_values[index]),
            "value": float(x_frame.iloc[0, index]),
        }
        for index in order
    ]


def _try_shap(bundle: ModelBundle, x_frame: pd.DataFrame) -> np.ndarray | None:
    try:
        import shap

        model = _unwrap_estimator(bundle.classifier)
        explainer = shap.TreeExplainer(model)
        values = explainer.shap_values(x_frame)
        if isinstance(values, list):
            values = values[-1]
        return np.asarray(values)[0]
    except Exception:  # noqa: BLE001 - fallback handles calibrated/sklearn/non-tree cases
        return None


def _fallback_contributions(bundle: ModelBundle, x_frame: pd.DataFrame) -> np.ndarray:
    importances = _feature_importances(bundle)
    centered = x_frame.iloc[0].to_numpy(dtype=float)
    scale = np.nanstd(centered) or 1.0
    return (centered / scale) * importances


def _feature_importances(bundle: ModelBundle) -> np.ndarray:
    classifier = _unwrap_estimator(bundle.classifier)
    if hasattr(classifier, "calibrated_classifiers_"):
        calibrated = classifier.calibrated_classifiers_
        if calibrated:
            classifier = getattr(calibrated[0], "estimator", classifier)
    if hasattr(classifier, "feature_importances_"):
        raw = np.asarray(classifier.feature_importances_, dtype=float)
    else:
        raw = np.ones(len(bundle.feature_columns), dtype=float)
    total = float(np.sum(np.abs(raw)))
    return raw / total if total else raw


def _unwrap_estimator(classifier: object) -> object:
    if hasattr(classifier, "decision_model"):
        return classifier.decision_model
    if hasattr(classifier, "estimator"):
        return classifier.estimator
    return classifier
