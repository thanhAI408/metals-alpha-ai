from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from metals_alpha_ai.utils.time import to_utc_timestamp


def load_fallback_dataset(path: Path) -> dict[str, pd.DataFrame]:
    payload: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    prices = pd.DataFrame(payload.get("prices", []))
    macro = pd.DataFrame(payload.get("macro", []))
    articles = pd.DataFrame(payload.get("articles", []))
    events = pd.DataFrame(payload.get("events", []))

    for frame, column in [
        (prices, "timestamp"),
        (macro, "timestamp"),
        (articles, "published_at"),
        (events, "timestamp"),
    ]:
        if not frame.empty and column in frame.columns:
            frame[column] = [to_utc_timestamp(value).to_pydatetime() for value in frame[column]]

    return {"prices": prices, "macro": macro, "articles": articles, "events": events}
