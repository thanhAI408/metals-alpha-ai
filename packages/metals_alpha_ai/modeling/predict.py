from __future__ import annotations

from collections.abc import Iterable
from datetime import UTC, timedelta

import pandas as pd

from metals_alpha_ai.modeling.lightgbm_models import ModelBundle
from metals_alpha_ai.modeling.quality import model_quality_warnings
from metals_alpha_ai.schemas import Horizon, PredictionSignal, Recommendation
from metals_alpha_ai.settings import Settings


def predict_latest_signals(
    feature_store: pd.DataFrame,
    bundles: dict[str, ModelBundle],
    settings: Settings,
    symbol: str = "GLD",
    events: pd.DataFrame | None = None,
) -> list[PredictionSignal]:
    if feature_store.empty or not bundles:
        return []

    symbol_features = feature_store.loc[feature_store["symbol"] == symbol].sort_values("timestamp")
    if symbol_features.empty:
        return []
    latest = symbol_features.tail(1)
    no_trade_reason = _macro_event_reason(latest["timestamp"].iloc[0], events, settings)
    driver_names = _top_driver_names(latest)

    signals: list[PredictionSignal] = []
    cost_buffer_bps = (
        settings.default_fee_bps
        + settings.default_spread_bps
        + settings.default_slippage_bps
        + settings.min_expected_return_bps
    )
    cost_buffer = cost_buffer_bps / 10_000.0
    for horizon, bundle in bundles.items():
        prediction = bundle.predict_frame(latest).iloc[0].to_dict()
        model_warnings = model_quality_warnings(bundle, settings)
        model_status = "blocked" if model_warnings else "ok"
        probability_up = float(prediction["probability_up"])
        probability_down = float(prediction["probability_down"])
        probability_neutral = float(prediction["probability_neutral"])
        expected_return = float(prediction["expected_return"])
        expected_return_low = float(prediction.get("expected_return_low", expected_return))
        expected_return_high = float(prediction.get("expected_return_high", expected_return))
        current_price = float(
            prediction.get("current_price", pd.to_numeric(latest["close"]).iloc[0])
        )
        predicted_price = float(
            prediction.get("predicted_price", current_price * (1.0 + expected_return))
        )
        recommendation = _recommend(
            probability_up=probability_up,
            probability_down=probability_down,
            expected_return=expected_return,
            confidence_threshold=settings.default_confidence_threshold,
            cost_buffer=cost_buffer,
            no_trade_reason=no_trade_reason,
            model_warnings=model_warnings,
        )
        signal_no_trade_reason = no_trade_reason
        if model_warnings and recommendation == Recommendation.no_trade:
            signal_no_trade_reason = (
                "Mô hình chưa qua bộ kiểm định chất lượng: "
                + "; ".join(model_warnings[:3])
            )
        signals.append(
            PredictionSignal(
                timestamp=pd.Timestamp(prediction["timestamp"]).to_pydatetime(),
                symbol=symbol,
                horizon=Horizon(horizon),
                recommendation=recommendation,
                confidence=float(prediction["confidence"]),
                probability_up=probability_up,
                probability_down=probability_down,
                probability_neutral=probability_neutral,
                expected_return=expected_return,
                expected_return_low=expected_return_low,
                expected_return_high=expected_return_high,
                expected_return_after_cost=expected_return - cost_buffer,
                current_price=current_price,
                predicted_price=predicted_price,
                predicted_price_low=float(
                    prediction.get(
                        "predicted_price_low",
                        current_price * (1.0 + expected_return_low),
                    )
                ),
                predicted_price_high=float(
                    prediction.get(
                        "predicted_price_high",
                        current_price * (1.0 + expected_return_high),
                    )
                ),
                prediction_interval_coverage=float(
                    prediction.get("prediction_interval_coverage", 0.80)
                ),
                cost_buffer_bps=cost_buffer_bps,
                edge_score=probability_up - probability_down,
                top_drivers=driver_names,
                top_articles=[],
                no_trade_reason=signal_no_trade_reason,
                model_status=model_status,
                model_warnings=model_warnings,
            )
        )
    return signals


def predict_history(
    feature_store: pd.DataFrame,
    bundles: dict[str, ModelBundle],
    symbol: str = "GLD",
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    features = feature_store.loc[feature_store["symbol"] == symbol].sort_values("timestamp")
    if features.empty:
        return pd.DataFrame()
    for bundle in bundles.values():
        frames.append(bundle.predict_frame(features))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _recommend(
    probability_up: float,
    probability_down: float,
    expected_return: float,
    confidence_threshold: float,
    cost_buffer: float,
    no_trade_reason: str | None,
    model_warnings: list[str],
) -> Recommendation:
    if no_trade_reason:
        return Recommendation.no_trade
    if model_warnings:
        if probability_down >= confidence_threshold and expected_return <= -cost_buffer:
            return Recommendation.reduce_risk
        return Recommendation.no_trade
    if probability_down >= confidence_threshold and expected_return <= -cost_buffer:
        return Recommendation.reduce_risk
    if probability_up >= confidence_threshold and expected_return >= cost_buffer:
        return Recommendation.buy
    if probability_up >= 0.50 and expected_return >= -cost_buffer:
        return Recommendation.hold
    return Recommendation.no_trade


def _top_driver_names(row: pd.DataFrame, top_n: int = 5) -> list[str]:
    driver_columns = [column for column in row.columns if "driver_" in column]
    if not driver_columns:
        return []
    values = row[driver_columns].iloc[0].sort_values(ascending=False)
    return [
        column.replace("news_1d_driver_", "")
        .replace("news_4h_driver_", "")
        .replace("news_30m_driver_", "")
        for column, value in values.head(top_n).items()
        if float(value) > 0
    ]


def _macro_event_reason(
    timestamp: object, events: pd.DataFrame | None, settings: Settings
) -> str | None:
    if events is None or events.empty:
        return None
    event_times = pd.to_datetime(events["timestamp"], utc=True)
    ts = pd.Timestamp(timestamp).tz_convert(UTC)
    window = timedelta(hours=settings.no_trade_event_window_hours)
    near = events.loc[(event_times >= ts - window) & (event_times <= ts + window)]
    if near.empty:
        return None
    names: Iterable[str] = near.get("event", pd.Series(["macro event"])).astype(str).tolist()
    return f"Đang trong vùng không giao dịch quanh sự kiện lớn: {', '.join(list(names)[:2])}"
