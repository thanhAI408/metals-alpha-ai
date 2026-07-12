from __future__ import annotations

from datetime import datetime
from io import StringIO

import pandas as pd
import requests
from metals_alpha_ai.utils.time import to_utc_timestamp


class FredMacroConnector:
    """FRED connector using the public graph CSV endpoint, no API key required."""

    source = "fred"
    base_url = "https://fred.stlouisfed.org/graph/fredgraph.csv"

    def fetch_macro(self, series_ids: list[str], start: datetime, end: datetime) -> pd.DataFrame:
        frames: list[pd.DataFrame] = []
        for series_id in series_ids:
            response = requests.get(
                self.base_url,
                params={
                    "id": series_id,
                    "cosd": start.date().isoformat(),
                    "coed": end.date().isoformat(),
                },
                timeout=30,
            )
            response.raise_for_status()
            raw = pd.read_csv(StringIO(response.text))
            if raw.empty or series_id not in raw.columns:
                continue
            values = pd.to_numeric(raw[series_id].replace(".", pd.NA), errors="coerce")
            frames.append(
                pd.DataFrame(
                    {
                        "timestamp": [
                            to_utc_timestamp(value, "America/New_York").to_pydatetime()
                            for value in raw["observation_date"]
                        ],
                        "series_id": series_id,
                        "value": values,
                        "source": self.source,
                        "source_timezone": "America/New_York",
                    }
                )
            )
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
