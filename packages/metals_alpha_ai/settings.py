from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BeforeValidator, Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


def _csv_to_list(value: object) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, tuple):
        return [str(item).strip() for item in value if str(item).strip()]
    raise TypeError(f"Cannot parse list setting from {type(value)!r}")


CsvList = Annotated[list[str], NoDecode, BeforeValidator(_csv_to_list)]


class Settings(BaseSettings):
    """Application settings with environment-variable overrides."""

    model_config = SettingsConfigDict(
        env_prefix="METALS_",
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    environment: str = "local"
    data_dir: Path = Path("data")
    duckdb_path: Path = Path("data/metals_alpha.duckdb")
    parquet_dir: Path = Path("data/processed")
    model_dir: Path = Path("data/models")
    fallback_data_path: Path = Path("data/fallback/sample_dataset.json")

    price_symbols: CsvList = Field(default_factory=lambda: ["GLD", "GC=F"])
    primary_symbol: Literal["GLD"] = "GLD"
    live_lookback_days: int = 7300
    fred_series: CsvList = Field(
        default_factory=lambda: ["DGS10", "DFII10", "T10YIE", "VIXCLS", "DTWEXBGS"]
    )

    reuters_rss_url: str = (
        "https://www.reutersagency.com/feed/?best-topics=business-finance&post_type=best"
    )
    newsapi_key: str | None = None
    eventregistry_api_key: str | None = None
    gdelt_base_url: str = "https://api.gdeltproject.org/api/v2/doc/doc"
    news_impact_lookback_days: int = 14

    api_base_url: str = "http://localhost:8000"
    default_confidence_threshold: float = 0.60
    min_expected_return_bps: float = 8.0
    no_trade_event_window_hours: int = 6
    default_fee_bps: float = 1.0
    default_spread_bps: float = 2.0
    default_slippage_bps: float = 2.0
    model_quality_gate_enabled: bool = True
    min_training_rows: int = 750
    min_test_balanced_accuracy: float = 0.40
    min_test_macro_f1: float = 0.25
    min_test_return_skill: float = 0.01
    min_test_interval_coverage: float = 0.60
    min_test_rows: int = 120

    @field_validator("price_symbols")
    @classmethod
    def validate_gold_only_price_symbols(cls, value: list[str]) -> list[str]:
        normalized = list(dict.fromkeys(symbol.upper() for symbol in value))
        allowed = {"GLD", "GC=F"}
        unsupported = sorted(set(normalized) - allowed)
        if unsupported:
            raise ValueError(
                "Gold-only mode supports price symbols GLD and GC=F; "
                f"unsupported: {', '.join(unsupported)}"
            )
        if "GLD" not in normalized:
            raise ValueError("Gold-only mode requires GLD as the prediction target")
        return normalized

    @property
    def gold_symbols(self) -> tuple[str, str]:
        return ("GLD", "GC=F")

    def ensure_directories(self) -> None:
        for path in [self.data_dir, self.parquet_dir, self.model_dir, self.duckdb_path.parent]:
            path.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_directories()
    return settings
