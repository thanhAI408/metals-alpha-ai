from __future__ import annotations

import json
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data" / "fallback" / "sample_dataset.json"


def main() -> None:
    start = datetime(2025, 1, 2, tzinfo=UTC)
    symbols = {
        "GLD": {"base": 188.0, "drift": 0.0015, "amp": 1.8},
        "GC=F": {"base": 2050.0, "drift": 0.0014, "amp": 18.0},
    }
    prices = []
    for symbol, config in symbols.items():
        previous_close = config["base"]
        for day in range(90):
            ts = start + timedelta(days=day)
            cycle = math.sin(day / 4.0) * config["amp"]
            shock = 0.0
            if day in {18, 42, 66}:
                shock = config["amp"] * 1.8
            if day in {28, 55, 78}:
                shock = -config["amp"] * 1.5
            close = config["base"] * (1 + config["drift"] * day) + cycle + shock
            open_price = previous_close
            high = max(open_price, close) * 1.006
            low = min(open_price, close) * 0.994
            prices.append(
                {
                    "timestamp": ts.isoformat(),
                    "symbol": symbol,
                    "open": round(open_price, 4),
                    "high": round(high, 4),
                    "low": round(low, 4),
                    "close": round(close, 4),
                    "adj_close": round(close, 4),
                    "volume": int(
                        4_000_000 + day * 15_000 + (100_000 if symbol == "GLD" else 0)
                    ),
                    "source": "local_fallback",
                    "source_timezone": "UTC",
                }
            )
            previous_close = close

    macro = []
    for day in range(90):
        ts = start + timedelta(days=day)
        values = {
            "DGS10": 4.25 - 0.006 * day + 0.05 * math.sin(day / 8.0),
            "DFII10": 1.95 - 0.004 * day + 0.03 * math.cos(day / 7.0),
            "T10YIE": 2.30 + 0.002 * day + 0.02 * math.sin(day / 6.0),
            "VIXCLS": 15.0 + 2.5 * math.sin(day / 5.0) + (6 if day in {18, 66} else 0),
            "DTWEXBGS": 122.0 - 0.035 * day + 0.4 * math.cos(day / 9.0),
        }
        for series_id, value in values.items():
            macro.append(
                {
                    "timestamp": ts.isoformat(),
                    "series_id": series_id,
                    "value": round(value, 4),
                    "source": "local_fallback",
                    "source_timezone": "UTC",
                }
            )

    articles = [
        article(
            5,
            "Fed officials signal patience as real yields ease, lifting gold demand",
            "Falling Treasury real yields and a softer dollar supported bullion and GLD inflows.",
            "bullion fed real yield dollar gld inflows rate cut",
        ),
        article(
            11,
            "Dollar rebound pressures gold before inflation report",
            "A stronger dollar and rising 10-year yields weighed on gold.",
            "stronger dollar rising yields inflation gold hawkish",
        ),
        article(
            18,
            "Geopolitical risk drives safe-haven gold rally",
            "Conflict headlines triggered risk-off flows into bullion and gold ETFs.",
            "war geopolitical safe haven risk-off gld inflows volatility",
        ),
        article(
            31,
            "Gold ETF outflows resume as yields rise",
            "GLD holdings fell while investors priced a more hawkish Federal Reserve path.",
            "gld etf outflows rising yields fed hawkish",
        ),
        article(
            42,
            "Cooling CPI strengthens rate-cut bets and boosts bullion",
            "Inflation cooled and breakevens stayed firm, improving the gold setup.",
            "inflation cpi rate cut breakeven gold rally",
        ),
        article(
            53,
            "Technical breakout in GLD attracts momentum buyers",
            "Gold broke above resistance with stronger liquidity and positioning.",
            "gld breakout momentum technical liquidity",
        ),
        article(
            70,
            "Firm payrolls revive higher-for-longer rate concerns",
            "A strong labor report lifted yields and the dollar, pressuring gold.",
            "payrolls rising yields stronger dollar gold rate hike",
        ),
        article(
            82,
            "Central bank buying keeps gold bid despite equity rally",
            "Central bank reserve demand offset better risk sentiment and supported bullion.",
            "central bank gold demand risk sentiment equities",
        ),
    ]

    events = [
        {
            "timestamp": (start + timedelta(days=12, hours=13, minutes=30)).isoformat(),
            "event": "US CPI",
            "importance": "high",
        },
        {
            "timestamp": (start + timedelta(days=27, hours=19)).isoformat(),
            "event": "FOMC decision",
            "importance": "high",
        },
        {
            "timestamp": (start + timedelta(days=48, hours=13, minutes=30)).isoformat(),
            "event": "US payrolls",
            "importance": "high",
        },
        {
            "timestamp": (start + timedelta(days=75, hours=13, minutes=30)).isoformat(),
            "event": "US CPI",
            "importance": "high",
        },
    ]

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(
        json.dumps(
            {"prices": prices, "macro": macro, "articles": articles, "events": events}, indent=2
        ),
        encoding="utf-8",
    )


def article(day: int, title: str, summary: str, body: str) -> dict[str, object]:
    published_at = datetime(2025, 1, 2, 14, 0, tzinfo=UTC) + timedelta(days=day)
    slug = title.lower().replace(" ", "-").replace(",", "").replace(".", "")
    return {
        "article_id": f"fallback_{day}",
        "published_at": published_at.isoformat(),
        "title": title,
        "url": f"https://example.local/metals/{slug}",
        "source": "local_fallback",
        "summary": summary,
        "body": body,
        "source_timezone": "UTC",
        "provider_metadata": {"fallback": True},
    }


if __name__ == "__main__":
    main()
