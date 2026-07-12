from __future__ import annotations

from pathlib import Path

import pytest
from metals_alpha_ai.services.orchestrator import PipelineService
from metals_alpha_ai.settings import Settings
from metals_alpha_ai.storage.duckdb_store import DuckDBStore


@pytest.fixture()
def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


@pytest.fixture()
def test_settings(tmp_path: Path, project_root: Path) -> Settings:
    return Settings(
        environment="test",
        data_dir=tmp_path,
        duckdb_path=tmp_path / "metals_alpha_test.duckdb",
        parquet_dir=tmp_path / "processed",
        model_dir=tmp_path / "models",
        fallback_data_path=project_root / "data" / "fallback" / "sample_dataset.json",
        price_symbols=["GLD", "GC=F"],
        primary_symbol="GLD",
    )


@pytest.fixture()
def service(test_settings: Settings) -> PipelineService:
    return PipelineService(test_settings, DuckDBStore(test_settings))
