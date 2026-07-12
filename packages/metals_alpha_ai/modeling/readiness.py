from __future__ import annotations

from typing import Any


def readiness_status(score: float) -> str:
    if score >= 0.80:
        return "ready"
    if score >= 0.55:
        return "watch"
    return "not_ready"


def readiness_issue(
    name: str,
    status: str,
    detail: str,
    action: str,
    severity: str = "medium",
) -> dict[str, str]:
    return {
        "name": name,
        "status": status,
        "severity": severity,
        "detail": detail,
        "recommended_action": action,
    }


def score_checks(checks: list[dict[str, Any]]) -> float:
    if not checks:
        return 0.0
    passed = sum(1 for check in checks if check.get("passed"))
    return passed / len(checks)
