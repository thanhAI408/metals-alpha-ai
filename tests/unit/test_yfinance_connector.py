from __future__ import annotations

import pandas as pd
from metals_alpha_ai.connectors.yfinance_connector import _normalize_yfinance_columns


def test_normalize_yfinance_columns_handles_single_symbol_multiindex() -> None:
    raw = pd.DataFrame(
        {
            ("Open", "GLD"): [100.0],
            ("High", "GLD"): [101.0],
            ("Low", "GLD"): [99.0],
            ("Close", "GLD"): [100.5],
            ("Adj Close", "GLD"): [100.4],
            ("Volume", "GLD"): [12345],
        },
        index=pd.to_datetime(["2025-01-02"]),
    )

    normalized = _normalize_yfinance_columns(raw, "GLD")

    assert list(normalized.columns) == ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
    assert isinstance(normalized["Open"], pd.Series)
