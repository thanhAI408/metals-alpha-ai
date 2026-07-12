from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from metals_alpha_ai.settings import Settings


def new_artifact_version() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


def artifact_root(settings: Settings, symbol: str, version: str) -> Path:
    return settings.model_dir / symbol.lower() / version


def horizon_artifact_dir(settings: Settings, symbol: str, version: str, horizon: str) -> Path:
    return artifact_root(settings, symbol, version) / horizon


def latest_pointer_path(settings: Settings, symbol: str) -> Path:
    return settings.model_dir / symbol.lower() / "latest.json"


def write_json(path: Path, payload: dict[str, Any] | list[Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8")


def write_latest_pointer(settings: Settings, symbol: str, version: str) -> None:
    write_json(latest_pointer_path(settings, symbol), {"version": version})


def read_latest_version(settings: Settings, symbol: str) -> str | None:
    path = latest_pointer_path(settings, symbol)
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    version = payload.get("version")
    return str(version) if version else None
