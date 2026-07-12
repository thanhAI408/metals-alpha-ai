from __future__ import annotations

from datetime import UTC, timedelta

import pandas as pd

from metals_alpha_ai.modeling.explanations import explain_feature_row
from metals_alpha_ai.modeling.lightgbm_models import ModelBundle
from metals_alpha_ai.schemas import SignalDecision
from metals_alpha_ai.settings import Settings


def generate_signal(
    feature_row: pd.DataFrame,
    bundle: ModelBundle,
    settings: Settings,
    events: pd.DataFrame | None = None,
    risk_off_mode: bool | None = None,
    cost_buffer_bps: float | None = None,
) -> SignalDecision:
    if feature_row.empty:
        raise ValueError("feature_row must contain one latest observation")

    row = feature_row.tail(1)
    prediction = bundle.predict_frame(row).iloc[0]
    expected_return = float(prediction["expected_return"])
    probability_up = float(prediction["probability_up"])
    probability_down = float(prediction["probability_down"])
    confidence = float(prediction["confidence"])
    threshold = settings.default_confidence_threshold
    risk_off = _risk_off_mode(row) if risk_off_mode is None else risk_off_mode
    if risk_off:
        threshold += 0.07

    cost_buffer = (
        cost_buffer_bps
        if cost_buffer_bps is not None
        else settings.default_fee_bps
        + settings.default_spread_bps
        + settings.default_slippage_bps
        + settings.min_expected_return_bps
    ) / 10_000.0

    top_reasons = _top_reasons(row, bundle)
    feature_event_reason = _feature_event_reason(row)
    if feature_event_reason:
        return SignalDecision(
            action="no_trade",
            confidence=confidence,
            horizon=bundle.horizon,
            expected_return=expected_return,
            top_reasons=[feature_event_reason, *top_reasons[:4]],
        )

    no_trade_reason = _event_reason(row["timestamp"].iloc[0], events, settings)
    if no_trade_reason:
        return SignalDecision(
            action="no_trade",
            confidence=confidence,
            horizon=bundle.horizon,
            expected_return=expected_return,
            top_reasons=[no_trade_reason, *top_reasons[:4]],
        )

    if probability_down >= threshold or expected_return <= -cost_buffer:
        action = "reduce_risk"
    elif probability_up >= threshold and expected_return > cost_buffer:
        action = "buy"
    elif expected_return >= -cost_buffer:
        action = "hold"
    else:
        action = "no_trade"

    if risk_off and action == "buy" and probability_up < threshold + 0.03:
        action = "hold"
        top_reasons.insert(0, "risk-off mode raised the buy threshold")

    return SignalDecision(
        action=action,
        confidence=confidence,
        horizon=bundle.horizon,
        expected_return=expected_return,
        top_reasons=top_reasons[:5],
    )


def _risk_off_mode(row: pd.DataFrame) -> bool:
    risk_columns = [
        column
        for column in row.columns
        if "risk_sentiment" in column or column in {"macro_VIXCLS", "macro_VIXCLS_chg_5d"}
    ]
    if not risk_columns:
        return False
    values = row[risk_columns].iloc[0]
    return bool((values > 0).any())


def _top_reasons(row: pd.DataFrame, bundle: ModelBundle) -> list[str]:
    explanations = explain_feature_row(bundle, row, top_n=6)
    reasons = [
        f"{item['feature']}={item['value']:.4g} contributed {item['contribution']:.4g}"
        for item in explanations
    ]
    driver_columns = [column for column in row.columns if "driver_" in column]
    if driver_columns:
        drivers = row[driver_columns].iloc[0].sort_values(ascending=False)
        for driver, value in drivers.head(3).items():
            if float(value) > 0:
                reasons.insert(0, f"{driver.replace('news_1d_driver_', '')} news driver active")
    return reasons


def _event_reason(timestamp: object, events: pd.DataFrame | None, settings: Settings) -> str | None:
    if events is None or events.empty:
        return None

    event_times = pd.to_datetime(events["timestamp"], utc=True)
    ts = pd.Timestamp(timestamp)
    if ts.tzinfo is None:
        ts = ts.tz_localize(UTC)
    else:
        ts = ts.tz_convert(UTC)
    window = timedelta(hours=settings.no_trade_event_window_hours)
    near = events.loc[(event_times >= ts - window) & (event_times <= ts + window)]
    if near.empty:
        return None
    names = near.get("event", pd.Series(["major macro event"])).astype(str).tolist()
    return f"no-trade zone around {', '.join(names[:2])}"


def _feature_event_reason(row: pd.DataFrame) -> str | None:
    for column in [
        "event_major_within_24h",
        "event_cpi_within_24h",
        "event_nfp_within_24h",
        "event_fomc_within_24h",
    ]:
        if column in row.columns and float(row[column].iloc[0]) > 0:
            return "inside no-trade zone around CPI/NFP/FOMC event"
    return None
