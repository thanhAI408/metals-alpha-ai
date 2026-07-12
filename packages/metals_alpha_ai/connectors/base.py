from __future__ import annotations

from datetime import datetime
from typing import Protocol

import pandas as pd


class PriceConnector(Protocol):
    def fetch_prices(self, symbols: list[str], start: datetime, end: datetime) -> pd.DataFrame: ...


class MacroConnector(Protocol):
    def fetch_macro(
        self, series_ids: list[str], start: datetime, end: datetime
    ) -> pd.DataFrame: ...


class NewsProvider(Protocol):
    name: str

    def fetch_articles(self, query: str, start: datetime, end: datetime) -> pd.DataFrame: ...
