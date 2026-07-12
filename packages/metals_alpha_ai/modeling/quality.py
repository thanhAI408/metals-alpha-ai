from __future__ import annotations

from typing import Any

from metals_alpha_ai.modeling.lightgbm_models import ModelBundle
from metals_alpha_ai.settings import Settings


def model_quality_warnings(bundle: ModelBundle, settings: Settings) -> list[str]:
    if not settings.model_quality_gate_enabled:
        return []

    report = model_quality_report(bundle, settings)
    return [
        check["message"]
        for check in report["checks"]
        if not check["passed"]
    ]


def model_quality_report(bundle: ModelBundle, settings: Settings) -> dict[str, Any]:
    train_rows = int(bundle.split_metrics.get("train", {}).get("rows", 0))
    test_payload = bundle.split_metrics.get("test", {})
    test_meta = test_payload.get("metadata", {}) if isinstance(test_payload, dict) else {}
    test_metrics = test_payload.get("metrics", {}) if isinstance(test_payload, dict) else {}
    test_rows = int(test_meta.get("rows", 0))
    balanced_accuracy = float(test_metrics.get("balanced_accuracy", 0.0))
    macro_f1 = float(test_metrics.get("macro_f1", 0.0))
    return_skill = float(test_metrics.get("return_skill", 0.0))
    interval_coverage = float(test_metrics.get("return_interval_coverage", 0.0))

    checks = [
        _check(
            "min_training_rows",
            train_rows,
            settings.min_training_rows,
            train_rows >= settings.min_training_rows,
            f"số dòng train {train_rows} < ngưỡng yêu cầu {settings.min_training_rows}",
        ),
        _check(
            "min_test_rows",
            test_rows,
            settings.min_test_rows,
            test_rows >= settings.min_test_rows,
            f"số dòng test {test_rows} < ngưỡng yêu cầu {settings.min_test_rows}",
        ),
        _check(
            "min_test_balanced_accuracy",
            balanced_accuracy,
            settings.min_test_balanced_accuracy,
            balanced_accuracy >= settings.min_test_balanced_accuracy,
            (
                "độ đúng cân bằng trên tập test "
                f"{balanced_accuracy:.2f} < ngưỡng yêu cầu "
                f"{settings.min_test_balanced_accuracy:.2f}"
            ),
        ),
        _check(
            "min_test_macro_f1",
            macro_f1,
            settings.min_test_macro_f1,
            macro_f1 >= settings.min_test_macro_f1,
            f"macro F1 trên tập test {macro_f1:.2f} < ngưỡng yêu cầu "
            f"{settings.min_test_macro_f1:.2f}",
        ),
        _check(
            "min_test_return_skill",
            return_skill,
            settings.min_test_return_skill,
            return_skill >= settings.min_test_return_skill,
            (
                "return skill trên tập test "
                f"{return_skill:.2f} < ngưỡng yêu cầu "
                f"{settings.min_test_return_skill:.2f}"
            ),
        ),
        _check(
            "min_test_interval_coverage",
            interval_coverage,
            settings.min_test_interval_coverage,
            interval_coverage >= settings.min_test_interval_coverage,
            (
                "độ phủ khoảng dự báo trên tập test "
                f"{interval_coverage:.2f} < ngưỡng yêu cầu "
                f"{settings.min_test_interval_coverage:.2f}"
            ),
        ),
    ]
    passed = all(check["passed"] for check in checks)
    return {
        "symbol": bundle.symbol,
        "horizon": bundle.horizon,
        "status": "ok" if passed else "blocked",
        "passed": passed,
        "classifier_family": bundle.classifier_family,
        "train_rows": train_rows,
        "test_rows": test_rows,
        "test_balanced_accuracy": balanced_accuracy,
        "test_macro_f1": macro_f1,
        "test_return_skill": return_skill,
        "test_interval_coverage": interval_coverage,
        "test_accuracy": float(test_metrics.get("accuracy", 0.0)),
        "test_return_mae": float(test_metrics.get("return_mae", 0.0)),
        "checks": checks,
    }


def _check(
    name: str,
    actual: float,
    required: float,
    passed: bool,
    failure_message: str,
) -> dict[str, Any]:
    return {
        "name": name,
        "actual": actual,
        "required": required,
        "passed": passed,
        "message": "passed" if passed else failure_message,
    }
