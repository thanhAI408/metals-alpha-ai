from __future__ import annotations

from datetime import UTC, timedelta

import numpy as np
import pandas as pd

from metals_alpha_ai.schemas import BacktestAssumptions, BacktestMetrics, BacktestReport
from metals_alpha_ai.settings import Settings


def run_backtest(
    prices: pd.DataFrame,
    predictions: pd.DataFrame,
    assumptions: BacktestAssumptions,
    settings: Settings,
    events: pd.DataFrame | None = None,
) -> BacktestReport:
    if prices.empty or predictions.empty:
        raise ValueError("Backtest requires prices and predictions")

    price_frame = prices.loc[prices["symbol"] == assumptions.symbol].copy()
    price_frame["timestamp"] = pd.to_datetime(price_frame["timestamp"], utc=True)
    price_frame = price_frame.sort_values("timestamp")
    required_prediction_columns = {
        "timestamp",
        "symbol",
        "horizon",
        "probability_up",
        "probability_down",
        "expected_return",
        "confidence",
        "is_out_of_sample",
    }
    missing = required_prediction_columns - set(predictions.columns)
    if missing:
        raise ValueError(
            "Backtest requires explicitly marked out-of-sample predictions; "
            f"missing columns: {', '.join(sorted(missing))}"
        )
    pred_frame = predictions.loc[
        (predictions["symbol"] == assumptions.symbol)
        & (predictions["horizon"] == "1d")
        & predictions["is_out_of_sample"].astype(bool)
    ].copy()
    if pred_frame.empty:
        raise ValueError("Backtest has no out-of-sample 1d predictions")
    pred_frame["timestamp"] = pd.to_datetime(pred_frame["timestamp"], utc=True)

    frame = price_frame.merge(
        pred_frame[
            [
                "timestamp",
                "probability_up",
                "probability_down",
                "expected_return",
                "confidence",
            ]
        ],
        on="timestamp",
        how="inner",
    ).sort_values("timestamp").reset_index(drop=True)
    if len(frame) < 2:
        raise ValueError("Backtest requires at least two aligned out-of-sample rows")

    event_mask = _no_trade_mask(
        frame["timestamp"], events, hours=settings.no_trade_event_window_hours
    )
    cost_buffer = (
        assumptions.fee_bps
        + assumptions.spread_bps
        + assumptions.slippage_bps
        + settings.min_expected_return_bps
    ) / 10_000.0
    entry_signal = (
        (frame["probability_up"] >= assumptions.confidence_threshold)
        & (frame["expected_return"] > cost_buffer)
        & ~event_mask
    )
    exit_signal = (
        (frame["probability_down"] >= assumptions.confidence_threshold)
        | (frame["expected_return"] <= -cost_buffer)
        | event_mask
    )

    if assumptions.mode == "long_only":
        position = _persistent_long_position(entry_signal, exit_signal)
    else:
        position = entry_signal.astype(float)
    position = position.shift(assumptions.signal_latency_bars).fillna(0.0).astype(float)

    returns = frame["close"].pct_change().fillna(0.0)
    turnover = position.diff().abs().fillna(position.abs())
    cost_per_turnover = (
        assumptions.fee_bps + assumptions.spread_bps + assumptions.slippage_bps
    ) / 10_000.0
    strategy_returns = position * returns - turnover * cost_per_turnover
    equity = (1.0 + strategy_returns).cumprod()

    metrics = _calculate_metrics(strategy_returns, equity, turnover)
    trades = _extract_trades(frame, position, strategy_returns)
    curve = [
        {
            "timestamp": row["timestamp"].isoformat(),
            "equity": float(row["equity"]),
            "position": float(row["position"]),
            "strategy_return": float(row["strategy_return"]),
        }
        for row in pd.DataFrame(
            {
                "timestamp": frame["timestamp"],
                "equity": equity,
                "position": position,
                "strategy_return": strategy_returns,
            }
        ).to_dict("records")
    ]

    return BacktestReport(
        assumptions=assumptions,
        evaluation={
            "out_of_sample_only": True,
            "horizon": "1d",
            "start": frame["timestamp"].iloc[0].isoformat(),
            "end": frame["timestamp"].iloc[-1].isoformat(),
            "rows": int(len(frame)),
        },
        metrics=metrics,
        trades=trades,
        equity_curve=curve,
    )


def _calculate_metrics(
    strategy_returns: pd.Series,
    equity: pd.Series,
    turnover: pd.Series,
    periods_per_year: int = 252,
) -> BacktestMetrics:
    total_periods = max(len(strategy_returns), 1)
    ending_equity = float(equity.iloc[-1]) if not equity.empty else 1.0
    cagr = ending_equity ** (periods_per_year / total_periods) - 1.0 if ending_equity > 0 else -1.0
    std = float(strategy_returns.std())
    sharpe = (
        _finite(float(np.sqrt(periods_per_year) * strategy_returns.mean() / std)) if std else 0.0
    )
    downside = float(strategy_returns.loc[strategy_returns < 0].std())
    sortino = (
        _finite(float(np.sqrt(periods_per_year) * strategy_returns.mean() / downside))
        if downside and np.isfinite(downside)
        else 0.0
    )
    hit_rate = float((strategy_returns > 0).mean())
    running_max = equity.cummax()
    drawdown = equity / running_max - 1.0
    gains = float(strategy_returns.loc[strategy_returns > 0].sum())
    losses = float(strategy_returns.loc[strategy_returns < 0].sum())
    profit_factor = _profit_factor(gains, losses)
    return BacktestMetrics(
        cagr=_finite(float(cagr)),
        sharpe=sharpe,
        sortino=sortino,
        hit_rate=hit_rate,
        max_drawdown=_finite(float(drawdown.min())) if not drawdown.empty else 0.0,
        turnover=_finite(float(turnover.mean() * periods_per_year)),
        profit_factor=profit_factor,
    )


def _profit_factor(gains: float, losses: float) -> float:
    if losses < 0:
        return _finite(gains / abs(losses))
    if gains > 0:
        return 999.0
    return 0.0


def _finite(value: float, fallback: float = 0.0) -> float:
    return value if np.isfinite(value) else fallback


def _extract_trades(
    frame: pd.DataFrame, position: pd.Series, strategy_returns: pd.Series
) -> list[dict[str, object]]:
    trades: list[dict[str, object]] = []
    active_entry: dict[str, object] | None = None
    for index, current_position in position.items():
        previous = position.shift(1).fillna(0.0).loc[index]
        row = frame.loc[index]
        if previous == 0 and current_position > 0:
            active_entry = {
                "entry_time": row["timestamp"].isoformat(),
                "entry_price": float(row["close"]),
                "_entry_index": index,
            }
        elif previous > 0 and current_position == 0 and active_entry is not None:
            entry_index = int(active_entry.pop("_entry_index"))
            trade_returns = strategy_returns.loc[entry_index:index]
            active_entry.update(
                {
                    "exit_time": row["timestamp"].isoformat(),
                    "exit_price": float(row["close"]),
                    "pnl_return": float((1.0 + trade_returns).prod() - 1.0),
                }
            )
            trades.append(active_entry)
            active_entry = None
    if active_entry is not None:
        entry_index = int(active_entry.pop("_entry_index"))
        active_entry["status"] = "open"
        active_entry["unrealized_pnl_return"] = float(
            (1.0 + strategy_returns.loc[entry_index:]).prod() - 1.0
        )
        trades.append(active_entry)
    return trades


def _persistent_long_position(
    entry_signal: pd.Series,
    exit_signal: pd.Series,
) -> pd.Series:
    state = 0.0
    positions: list[float] = []
    for enter, exit_now in zip(entry_signal, exit_signal, strict=True):
        if state > 0 and bool(exit_now):
            state = 0.0
        elif state == 0 and bool(enter):
            state = 1.0
        positions.append(state)
    return pd.Series(positions, index=entry_signal.index, dtype=float)


def _no_trade_mask(timestamps: pd.Series, events: pd.DataFrame | None, hours: int) -> pd.Series:
    if events is None or events.empty:
        return pd.Series(False, index=timestamps.index)
    event_times = pd.to_datetime(events["timestamp"], utc=True)
    mask = pd.Series(False, index=timestamps.index)
    window = timedelta(hours=hours)
    for event_time in event_times:
        ts = pd.Timestamp(event_time).tz_convert(UTC)
        mask |= (timestamps >= ts - window) & (timestamps <= ts + window)
    return mask
