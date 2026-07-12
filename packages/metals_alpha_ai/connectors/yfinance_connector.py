from __future__ import annotations

from datetime import datetime

import pandas as pd
from metals_alpha_ai.utils.time import to_utc_timestamp


class YFinancePriceConnector:
    """Gold-only price connector for GLD and GC=F."""

    source = "yfinance"

    def fetch_prices(self, symbols: list[str], start: datetime, end: datetime) -> pd.DataFrame:
        try:
            import yfinance as yf
        except ImportError as exc:  # pragma: no cover - dependency is declared
            raise RuntimeError("yfinance is required for live price ingestion") from exc

        frames: list[pd.DataFrame] = []
        for symbol in symbols:
            raw = yf.download(
                symbol,
                start=start.date().isoformat(),
                end=end.date().isoformat(),
                auto_adjust=False,
                progress=False,
                threads=False,
            )
            if raw.empty:
                continue
            raw = _normalize_yfinance_columns(raw, symbol).reset_index()
            date_column = "Datetime" if "Datetime" in raw.columns else "Date"
            frame = pd.DataFrame(
                {
                    "timestamp": [
                        to_utc_timestamp(value, "America/New_York").to_pydatetime()
                        for value in raw[date_column]
                    ],
                    "symbol": symbol,
                    "open": raw["Open"].astype(float),
                    "high": raw["High"].astype(float),
                    "low": raw["Low"].astype(float),
                    "close": raw["Close"].astype(float),
                    "adj_close": raw.get("Adj Close", raw["Close"]).astype(float),
                    "volume": raw.get("Volume", pd.Series([0] * len(raw))).astype(float),
                    "source": self.source,
                    "source_timezone": "America/New_York",
                }
            )
            frames.append(frame)
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _normalize_yfinance_columns(raw: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Return yfinance output with one-dimensional OHLCV columns.

    Recent yfinance versions may return a MultiIndex even for one requested symbol, e.g.
    ("Open", "GLD"). Selecting the ticker level prevents pandas from passing a 1-column
    DataFrame into the output constructor.
    """

    if not isinstance(raw.columns, pd.MultiIndex):
        return raw

    if symbol in raw.columns.get_level_values(-1):
        return raw.xs(symbol, axis=1, level=-1, drop_level=True)
    if symbol in raw.columns.get_level_values(0):
        return raw.xs(symbol, axis=1, level=0, drop_level=True)

    flattened = raw.copy()
    flattened.columns = [
        next((str(part) for part in column if str(part) in _YFINANCE_PRICE_COLUMNS), str(column[0]))
        for column in flattened.columns
    ]
    return flattened


_YFINANCE_PRICE_COLUMNS = {"Open", "High", "Low", "Close", "Adj Close", "Volume"}
