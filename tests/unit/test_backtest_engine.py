from __future__ import annotations

import pandas as pd
from metals_alpha_ai.backtesting.engine import run_backtest
from metals_alpha_ai.schemas import BacktestAssumptions
from metals_alpha_ai.settings import Settings


def test_backtest_transaction_costs_reduce_equity(tmp_path) -> None:
    prices = pd.DataFrame(
        [
            {"timestamp": "2025-01-01T00:00:00Z", "symbol": "GLD", "close": 100.0},
            {"timestamp": "2025-01-02T00:00:00Z", "symbol": "GLD", "close": 101.0},
            {"timestamp": "2025-01-03T00:00:00Z", "symbol": "GLD", "close": 102.0},
            {"timestamp": "2025-01-04T00:00:00Z", "symbol": "GLD", "close": 103.0},
        ]
    )
    prices["open"] = prices["close"]
    prices["high"] = prices["close"]
    prices["low"] = prices["close"]
    predictions = pd.DataFrame(
        [
            {
                "timestamp": row["timestamp"],
                "symbol": "GLD",
                "horizon": "1d",
                "probability_up": 0.9,
                "probability_down": 0.05,
                "expected_return": 0.01,
                "confidence": 0.9,
                "is_out_of_sample": True,
            }
            for row in prices.to_dict("records")
        ]
    )
    settings = Settings(
        data_dir=tmp_path,
        duckdb_path=tmp_path / "x.duckdb",
        price_symbols=["GLD", "GC=F"],
    )
    no_cost = run_backtest(
        prices,
        predictions,
        BacktestAssumptions(
            symbol="GLD",
            confidence_threshold=0.6,
            fee_bps=0.0,
            spread_bps=0.0,
            slippage_bps=0.0,
        ),
        settings,
    )
    with_cost = run_backtest(
        prices,
        predictions,
        BacktestAssumptions(
            symbol="GLD",
            confidence_threshold=0.6,
            fee_bps=10.0,
            spread_bps=10.0,
            slippage_bps=10.0,
        ),
        settings,
    )

    assert with_cost.equity_curve[-1]["equity"] < no_cost.equity_curve[-1]["equity"]
    assert with_cost.evaluation["out_of_sample_only"] is True


def test_backtest_rejects_in_sample_predictions(tmp_path) -> None:
    prices = pd.DataFrame(
        [
            {"timestamp": "2025-01-01T00:00:00Z", "symbol": "GLD", "close": 100.0},
            {"timestamp": "2025-01-02T00:00:00Z", "symbol": "GLD", "close": 101.0},
        ]
    )
    predictions = pd.DataFrame(
        [
            {
                "timestamp": row["timestamp"],
                "symbol": "GLD",
                "horizon": "1d",
                "probability_up": 0.9,
                "probability_down": 0.05,
                "expected_return": 0.01,
                "confidence": 0.9,
                "is_out_of_sample": False,
            }
            for row in prices.to_dict("records")
        ]
    )
    settings = Settings(
        data_dir=tmp_path,
        duckdb_path=tmp_path / "x.duckdb",
        price_symbols=["GLD", "GC=F"],
    )

    try:
        run_backtest(prices, predictions, BacktestAssumptions(), settings)
    except ValueError as exc:
        assert "no out-of-sample" in str(exc)
    else:
        raise AssertionError("Backtest must reject in-sample-only predictions")
