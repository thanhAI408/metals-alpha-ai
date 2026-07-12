from __future__ import annotations

import pandas as pd


def build_price_features(prices: pd.DataFrame) -> pd.DataFrame:
    if prices.empty:
        return pd.DataFrame()

    frame = prices.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    frame = frame.sort_values(["symbol", "timestamp"]).reset_index(drop=True)
    rows = []
    for symbol, group in frame.groupby("symbol", sort=False):
        group = group.copy()
        group["return_1d"] = group["close"].pct_change()
        group["return_3d"] = group["close"].pct_change(3)
        group["return_5d"] = group["close"].pct_change(5)
        group["return_10d"] = group["close"].pct_change(10)
        group["return_20d"] = group["close"].pct_change(20)
        group["return_60d"] = group["close"].pct_change(60)
        group["realized_vol_5d"] = group["return_1d"].rolling(5, min_periods=2).std()
        group["realized_vol_10d"] = group["return_1d"].rolling(10, min_periods=3).std()
        group["realized_vol_20d"] = group["return_1d"].rolling(20, min_periods=5).std()
        group["realized_vol_60d"] = group["return_1d"].rolling(60, min_periods=15).std()
        group["vol_ratio_5d_20d"] = group["realized_vol_5d"] / group[
            "realized_vol_20d"
        ].replace(0, pd.NA)
        group["sma_5"] = group["close"].rolling(5, min_periods=2).mean()
        group["sma_20"] = group["close"].rolling(20, min_periods=5).mean()
        group["sma_50"] = group["close"].rolling(50, min_periods=10).mean()
        group["sma_100"] = group["close"].rolling(100, min_periods=25).mean()
        group["sma_200"] = group["close"].rolling(200, min_periods=50).mean()
        group["sma_5_20_spread"] = (group["sma_5"] / group["sma_20"]) - 1.0
        group["sma_20_50_spread"] = (group["sma_20"] / group["sma_50"]) - 1.0
        group["sma_50_200_spread"] = (group["sma_50"] / group["sma_200"]) - 1.0
        group["close_to_sma_20"] = (group["close"] / group["sma_20"]) - 1.0
        group["close_to_sma_50"] = (group["close"] / group["sma_50"]) - 1.0
        group["close_to_sma_200"] = (group["close"] / group["sma_200"]) - 1.0
        group["ema_12"] = group["close"].ewm(span=12, adjust=False, min_periods=3).mean()
        group["ema_26"] = group["close"].ewm(span=26, adjust=False, min_periods=5).mean()
        group["macd_12_26"] = (group["ema_12"] / group["ema_26"]) - 1.0
        group["rsi_14"] = _rsi(group["close"], period=14)
        group["rsi_14_centered"] = (group["rsi_14"] - 50.0) / 50.0
        group["atr_14"] = _atr(group, period=14)
        group["atr_pct_14"] = group["atr_14"] / group["close"]
        group["intraday_range_pct"] = (group["high"] - group["low"]) / group["close"]
        group["range_mean_5d"] = group["intraday_range_pct"].rolling(5, min_periods=2).mean()
        group["range_mean_20d"] = group["intraday_range_pct"].rolling(20, min_periods=5).mean()
        group["range_ratio_5d_20d"] = group["range_mean_5d"] / group[
            "range_mean_20d"
        ].replace(0, pd.NA)
        group["rolling_high_20d"] = group["high"].rolling(20, min_periods=5).max()
        group["rolling_low_20d"] = group["low"].rolling(20, min_periods=5).min()
        group["close_to_20d_high"] = (group["close"] / group["rolling_high_20d"]) - 1.0
        group["close_to_20d_low"] = (group["close"] / group["rolling_low_20d"]) - 1.0
        group["drawdown_20d"] = (group["close"] / group["rolling_high_20d"]) - 1.0
        group["drawdown_60d"] = (
            group["close"] / group["high"].rolling(60, min_periods=15).max()
        ) - 1.0
        group["volume_sma_5"] = group["volume"].rolling(5, min_periods=2).mean()
        group["volume_sma_20"] = group["volume"].rolling(20, min_periods=5).mean()
        group["volume_trend_5d_20d"] = (group["volume_sma_5"] / group["volume_sma_20"]) - 1.0
        group["volume_zscore_20"] = _zscore(group["volume"], period=20)
        group["return_zscore_20"] = _zscore(group["return_1d"], period=20)
        group["symbol"] = symbol
        rows.append(group)
    return pd.concat(rows, ignore_index=True)


def _atr(group: pd.DataFrame, period: int) -> pd.Series:
    previous_close = group["close"].shift(1)
    true_range = pd.concat(
        [
            group["high"] - group["low"],
            (group["high"] - previous_close).abs(),
            (group["low"] - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return true_range.rolling(period, min_periods=2).mean()


def _rsi(close: pd.Series, period: int) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(period, min_periods=period // 2).mean()
    loss = (-delta.clip(upper=0)).rolling(period, min_periods=period // 2).mean()
    relative_strength = gain / loss.replace(0, pd.NA)
    return 100.0 - (100.0 / (1.0 + relative_strength))


def _zscore(series: pd.Series, period: int) -> pd.Series:
    mean = series.rolling(period, min_periods=max(2, period // 4)).mean()
    std = series.rolling(period, min_periods=max(2, period // 4)).std()
    return (series - mean) / std.replace(0, pd.NA)
