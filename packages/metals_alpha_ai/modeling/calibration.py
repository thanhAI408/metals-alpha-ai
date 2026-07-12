from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV


@dataclass
class DecisionCalibratedClassifier:
    """Use raw model decisions with separately calibrated probabilities."""

    decision_model: object
    probability_model: object
    classes_: Any

    def predict(self, x_frame: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.decision_model.predict(x_frame))

    def predict_proba(self, x_frame: pd.DataFrame) -> np.ndarray:
        proba = np.asarray(self.probability_model.predict_proba(x_frame), dtype=float)
        probability_classes = list(getattr(self.probability_model, "classes_", self.classes_))
        target_classes = list(self.classes_)
        if probability_classes == target_classes:
            return proba

        aligned = np.zeros((len(x_frame), len(target_classes)), dtype=float)
        for index, klass in enumerate(target_classes):
            if klass in probability_classes:
                aligned[:, index] = proba[:, probability_classes.index(klass)]
        row_sums = aligned.sum(axis=1)
        nonzero = row_sums > 0
        aligned[nonzero] = aligned[nonzero] / row_sums[nonzero, None]
        return aligned


def fit_calibrated_classifier(
    base_model: object, x_train: pd.DataFrame, y_train: pd.Series
) -> object:
    """Fit a calibrated classifier when the sample supports cross-validation."""

    class_counts = y_train.value_counts(dropna=True)
    if len(class_counts) < 2 or len(y_train) < 30:
        return base_model.fit(x_train, y_train)

    splits = _temporal_calibration_splits(y_train, max_splits=3)
    if len(splits) < 2:
        return base_model.fit(x_train, y_train)

    calibrated = CalibratedClassifierCV(estimator=base_model, method="sigmoid", cv=splits)
    try:
        return calibrated.fit(x_train, y_train)
    except ValueError:
        return base_model.fit(x_train, y_train)


def fit_decision_calibrated_classifier(
    base_model: object,
    x_train: pd.DataFrame,
    y_train: pd.Series,
) -> DecisionCalibratedClassifier:
    """Fit one model for class decisions and one calibrated model for confidence."""

    decision_model = clone(base_model)
    probability_base = clone(base_model)
    decision_model.fit(x_train, y_train)
    probability_model = fit_calibrated_classifier(probability_base, x_train, y_train)
    classes = getattr(probability_model, "classes_", getattr(decision_model, "classes_", []))
    return DecisionCalibratedClassifier(
        decision_model=decision_model,
        probability_model=probability_model,
        classes_=classes,
    )


def _temporal_calibration_splits(
    y_train: pd.Series,
    max_splits: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    row_count = len(y_train)
    min_train = max(30, int(row_count * 0.50))
    remaining = row_count - min_train
    if remaining < 10:
        return []
    split_count = min(max_splits, remaining // 5)
    validation_size = max(5, remaining // split_count)
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    all_classes = set(y_train.astype(int).unique())
    for index in range(split_count):
        validation_start = min_train + (index * validation_size)
        validation_end = row_count if index == split_count - 1 else min(
            row_count, validation_start + validation_size
        )
        train_indices = np.arange(0, validation_start)
        validation_indices = np.arange(validation_start, validation_end)
        if len(validation_indices) == 0:
            continue
        train_classes = set(y_train.iloc[train_indices].astype(int).unique())
        validation_classes = set(y_train.iloc[validation_indices].astype(int).unique())
        if all_classes <= train_classes and validation_classes <= train_classes:
            splits.append((train_indices, validation_indices))
    return splits
