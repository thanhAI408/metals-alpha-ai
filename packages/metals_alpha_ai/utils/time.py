from __future__ import annotations

from datetime import UTC, datetime
from zoneinfo import ZoneInfo

import pandas as pd


def to_utc_timestamp(value: object, source_timezone: str = "UTC") -> pd.Timestamp:
    """Convert a timestamp-like value to a timezone-aware UTC pandas Timestamp."""

    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize(ZoneInfo(source_timezone))
    return timestamp.tz_convert(UTC)


def datetime_utc(value: object, source_timezone: str = "UTC") -> datetime:
    return to_utc_timestamp(value, source_timezone).to_pydatetime()


def normalize_datetime_column(
    frame: pd.DataFrame, column: str = "timestamp", source_timezone: str = "UTC"
) -> pd.DataFrame:
    if frame.empty or column not in frame.columns:
        return frame
    normalized = frame.copy()
    normalized[column] = [
        to_utc_timestamp(value, source_timezone).to_pydatetime() for value in normalized[column]
    ]
    return normalized
