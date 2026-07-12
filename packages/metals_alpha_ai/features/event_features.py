from __future__ import annotations

import re
from collections.abc import Callable

import pandas as pd

EVENT_KEYWORDS = {
    "cpi": re.compile(r"\b(cpi|inflation)\b", re.IGNORECASE),
    "nfp": re.compile(r"\b(nfp|payroll|payrolls|employment)\b", re.IGNORECASE),
    "fomc": re.compile(r"\b(fomc|fed|federal reserve|rate decision)\b", re.IGNORECASE),
}


def build_event_feature_table(
    timestamps: pd.DataFrame,
    events: pd.DataFrame,
    windows_hours: tuple[int, ...] = (24, 48, 72),
) -> pd.DataFrame:
    if timestamps.empty:
        return pd.DataFrame()

    frame = timestamps[["timestamp", "symbol"]].copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    for event_type in EVENT_KEYWORDS:
        frame[f"event_{event_type}_within_24h"] = 0
        frame[f"event_{event_type}_within_48h"] = 0
        frame[f"event_{event_type}_within_72h"] = 0
        frame[f"event_{event_type}_hours_abs"] = 9999.0

    if events.empty:
        return frame

    event_frame = events.copy()
    event_frame["timestamp"] = pd.to_datetime(event_frame["timestamp"], utc=True)
    event_frame["event"] = event_frame["event"].astype(str)

    for event_type, pattern in EVENT_KEYWORDS.items():
        typed_events = event_frame.loc[event_frame["event"].map(_matches(pattern))]
        if typed_events.empty:
            continue
        event_times = typed_events["timestamp"].tolist()
        for index, timestamp in frame["timestamp"].items():
            nearest_hours = min(
                abs((timestamp - pd.Timestamp(event_time)).total_seconds()) / 3600.0
                for event_time in event_times
            )
            frame.loc[index, f"event_{event_type}_hours_abs"] = nearest_hours
            for window in windows_hours:
                frame.loc[index, f"event_{event_type}_within_{window}h"] = int(
                    nearest_hours <= window
                )

    frame["event_major_within_24h"] = frame[
        [f"event_{event_type}_within_24h" for event_type in EVENT_KEYWORDS]
    ].max(axis=1)
    frame["event_major_within_48h"] = frame[
        [f"event_{event_type}_within_48h" for event_type in EVENT_KEYWORDS]
    ].max(axis=1)
    return frame


def _matches(pattern: re.Pattern[str]) -> Callable[[str], bool]:
    return lambda value: bool(pattern.search(value))
