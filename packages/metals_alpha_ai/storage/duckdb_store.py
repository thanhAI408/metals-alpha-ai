from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

import duckdb
import pandas as pd
from metals_alpha_ai.settings import Settings


class DuckDBStore:
    """Small warehouse layer backed by DuckDB tables and Parquet snapshots."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.settings.ensure_directories()

    @property
    def connection(self) -> duckdb.DuckDBPyConnection:
        return duckdb.connect(str(self.settings.duckdb_path))

    def table_path(self, table: str) -> Path:
        return self.settings.parquet_dir / f"{table}.parquet"

    def initialize(self) -> None:
        self.settings.ensure_directories()
        with self.connection as conn:
            conn.execute("SELECT 1")

    def read_table(self, table: str) -> pd.DataFrame:
        path = self.table_path(table)
        if not path.exists():
            return pd.DataFrame()
        return pd.read_parquet(path)

    def write_table(
        self,
        table: str,
        frame: pd.DataFrame,
        key_columns: Iterable[str],
        sort_columns: Iterable[str] = ("timestamp",),
    ) -> int:
        if frame.empty:
            return 0

        frame = _prepare_for_parquet(frame)
        path = self.table_path(table)
        existing = self.read_table(table)
        combined = (
            pd.concat([existing, frame], ignore_index=True) if not existing.empty else frame.copy()
        )

        keys = [column for column in key_columns if column in combined.columns]
        if keys:
            combined = combined.drop_duplicates(subset=keys, keep="last")

        sort_keys = [column for column in sort_columns if column in combined.columns]
        if sort_keys:
            combined = combined.sort_values(sort_keys).reset_index(drop=True)

        path.parent.mkdir(parents=True, exist_ok=True)
        combined.to_parquet(path, index=False)
        self._refresh_duckdb_table(table, path)
        return len(frame)

    def replace_table(
        self,
        table: str,
        frame: pd.DataFrame,
        key_columns: Iterable[str],
        sort_columns: Iterable[str] = ("timestamp",),
    ) -> int:
        path = self.table_path(table)
        if frame.empty:
            if path.exists():
                path.unlink()
            self._drop_duckdb_table(table)
            return 0

        prepared = _prepare_for_parquet(frame)
        keys = [column for column in key_columns if column in prepared.columns]
        if keys:
            prepared = prepared.drop_duplicates(subset=keys, keep="last")

        sort_keys = [column for column in sort_columns if column in prepared.columns]
        if sort_keys:
            prepared = prepared.sort_values(sort_keys).reset_index(drop=True)

        path.parent.mkdir(parents=True, exist_ok=True)
        prepared.to_parquet(path, index=False)
        self._refresh_duckdb_table(table, path)
        return len(prepared)

    def query(self, sql: str) -> pd.DataFrame:
        with self.connection as conn:
            return conn.execute(sql).fetchdf()

    def _refresh_duckdb_table(self, table: str, path: Path) -> None:
        escaped = str(path).replace("\\", "/").replace("'", "''")
        with self.connection as conn:
            conn.execute(
                f"CREATE OR REPLACE TABLE {table} AS SELECT * FROM read_parquet('{escaped}')"
            )

    def _drop_duckdb_table(self, table: str) -> None:
        with self.connection as conn:
            conn.execute(f"DROP TABLE IF EXISTS {table}")

    def clear(self) -> None:
        for parquet in self.settings.parquet_dir.glob("*.parquet"):
            parquet.unlink()
        if self.settings.duckdb_path.exists():
            self.settings.duckdb_path.unlink()


def _prepare_for_parquet(frame: pd.DataFrame) -> pd.DataFrame:
    prepared = frame.copy()
    for column in prepared.columns:
        if prepared[column].dtype == "object":
            prepared[column] = prepared[column].map(
                lambda value: (
                    json.dumps(value, sort_keys=True) if isinstance(value, (dict, list)) else value
                )
            )
    return prepared
