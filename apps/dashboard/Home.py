from __future__ import annotations

import os
from typing import Any

import pandas as pd
import requests
import streamlit as st

API_BASE_URL = os.getenv("METALS_API_BASE_URL", "http://localhost:8000").rstrip("/")

ACTION_LABELS = {
    "buy": "mua",
    "hold": "giữ vị thế",
    "no-trade": "không giao dịch",
    "no_trade": "không giao dịch",
    "reduce_risk": "giảm rủi ro",
}

ACTION_HELP = {
    "buy": (
        "Chỉ mua khi xác suất tăng, lợi suất kỳ vọng sau chi phí "
        "và kiểm định chất lượng cùng đạt."
    ),
    "hold": "Có tín hiệu nhẹ nhưng chưa đủ mạnh để mở thêm vị thế.",
    "no-trade": "Edge yếu, model chưa đạt chuẩn, hoặc đang gần sự kiện lớn.",
    "no_trade": "Edge yếu, model chưa đạt chuẩn, hoặc đang gần sự kiện lớn.",
    "reduce_risk": "Rủi ro giảm giá đủ lớn để giảm vị thế đang có.",
}

DRIVER_LABELS = {
    "usd_real_yield": "USD / lợi suất thực",
    "central_bank": "Ngân hàng trung ương",
    "etf_flow": "Dòng tiền ETF",
    "geopolitics": "Địa chính trị",
    "inflation": "Lạm phát",
    "risk_sentiment": "Tâm lý rủi ro",
    "technical_liquidity": "Momentum / thanh khoản",
    "supply_demand": "Cung cầu vật chất",
    "industrial_demand": "Nhu cầu công nghiệp",
    "other": "Khác",
}

POLARITY_LABELS = {
    "bullish": "Hỗ trợ giá vàng",
    "bearish": "Gây áp lực giảm",
    "neutral": "Trung lập",
    "top-impact": "Tin ảnh hưởng mạnh",
    "raw-news": "Tất cả tin",
}

TABLE_LABELS = {
    "prices": "Giá",
    "macro": "Vĩ mô",
    "articles": "Tin tức",
    "article_classifications": "Phân loại tin",
    "article_features": "Feature tin",
    "feature_store": "Feature model",
    "predictions": "Dự đoán",
    "events": "Sự kiện",
}

SCREENS = [
    "Tổng quan vàng",
    "Tin tác động cao",
    "Giải thích tín hiệu",
    "Báo cáo backtest",
    "Dữ liệu & sức khỏe",
]

st.set_page_config(page_title="Gold Alpha AI", page_icon="AU", layout="wide")


def main() -> None:
    apply_terminal_style()
    with st.sidebar:
        st.title("Gold Alpha AI")
        st.caption("Dự báo GLD; GC=F chỉ được dùng làm tín hiệu tham chiếu cho vàng.")
        screen = st.radio("Màn hình", SCREENS, index=0)
        st.divider()
        confidence_threshold = st.slider("Ngưỡng tin cậy backtest", 0.50, 0.90, 0.60, 0.01)
        st.caption("Độ tin cậy là xác suất đã hiệu chỉnh, không phải cam kết thắng.")
        if st.button("Nạp dữ liệu thật", use_container_width=True):
            safe_api_post("/ingest/run", params={"live": True})
        if st.button("Nạp dữ liệu fallback", use_container_width=True):
            safe_api_post("/ingest/run", params={"live": False})
        if st.button("Huấn luyện GOLD", use_container_width=True):
            safe_api_post("/train/run", params={"symbol": "GLD"})

    if screen == "Tổng quan vàng":
        render_asset_overview("GLD", "vàng")
    elif screen == "Tin tác động cao":
        render_news_screen()
    elif screen == "Giải thích tín hiệu":
        render_explanation_screen()
    elif screen == "Báo cáo backtest":
        render_backtest_screen(confidence_threshold)
    else:
        render_health_screen()


@st.cache_data(ttl=45)
def api_get(path: str, params: dict[str, Any] | None = None) -> Any:
    response = requests.get(f"{API_BASE_URL}{path}", params=params, timeout=45)
    response.raise_for_status()
    return response.json()


def api_post(
    path: str,
    payload: dict[str, Any] | None = None,
    params: dict[str, Any] | None = None,
) -> Any:
    response = requests.post(f"{API_BASE_URL}{path}", json=payload, params=params, timeout=240)
    response.raise_for_status()
    api_get.clear()
    return response.json()


def safe_api_post(
    path: str,
    payload: dict[str, Any] | None = None,
    params: dict[str, Any] | None = None,
) -> Any:
    try:
        result = api_post(path, payload=payload, params=params)
        st.success("Đã chạy xong.")
        return result
    except requests.RequestException as exc:
        st.error(f"Không gọi được API: {exc}")
        return None


def render_asset_overview(symbol: str, asset_name: str) -> None:
    st.header(f"Tổng quan {asset_name}")
    bundle = load_asset_bundle(symbol)
    if bundle is None:
        return

    signals = bundle["signals"]
    explanations = bundle["explanations"]
    latest = latest_signal(signals, "1d")
    if latest:
        render_recommendation_card(latest, symbol)
    else:
        st.warning("Chưa có tín hiệu mới nhất.")

    render_plain_summary(explanations)
    col_prob, col_change = st.columns([1.1, 0.9])
    with col_prob:
        st.subheader("Xác suất theo khung thời gian")
        render_probability_by_horizon(signals)
    with col_change:
        st.subheader("Vì sao khác phiên trước")
        render_signal_change(bundle["history"], explanations)

    st.subheader("Phân rã động lực chính")
    render_driver_decomposition(explanations)
    st.subheader("Tin ảnh hưởng đến vàng")
    tab_bull, tab_bear = st.tabs(["Tin hỗ trợ", "Tin gây áp lực"])
    with tab_bull:
        render_article_cards(
            filter_articles(bundle["articles"], "bullish"),
            "bullish",
            limit=6,
            empty_hint=(
                "Không có bài hỗ trợ giá vàng đủ mạnh trong nhóm tin ảnh hưởng mạnh hiện tại. "
                "Vào màn Tin tác động cao để xem toàn bộ tin đã lấy."
            ),
        )
    with tab_bear:
        render_article_cards(
            filter_articles(bundle["articles"], "bearish"),
            "bearish",
            limit=6,
            empty_hint=(
                "Không có bài gây áp lực giảm đủ mạnh trong nhóm tin ảnh hưởng mạnh hiện tại. "
                "Điều này không có nghĩa là hệ thống không có tin; hãy xem tab Tất cả tin đã lấy."
            ),
        )

    st.subheader("Độ mới dữ liệu")
    render_freshness_strip(bundle["health"])


def render_news_screen() -> None:
    st.header("Tin tác động cao")
    st.caption(
        "Màn này tách rõ 2 lớp: tin đã lấy từ nguồn dữ liệu và tin đủ liên quan để ảnh hưởng "
        "đến feature của mô hình. Tin hỗ trợ không đồng nghĩa chắc chắn giá tăng."
    )
    symbol = "GLD"
    lookback_days = st.slider("Khoảng thời gian tin tức", 1, 180, 30, 1)
    top_articles = pd.DataFrame(
        api_get(
            "/articles/top-impact",
            {"symbol": symbol, "limit": 100, "lookback_days": lookback_days},
        )
    )
    all_articles = pd.DataFrame(
        api_get(
            "/articles/recent",
            {"symbol": symbol, "limit": 300, "lookback_days": lookback_days},
        )
    )
    stats = api_get("/articles/stats", {"symbol": symbol, "lookback_days": lookback_days})
    if all_articles.empty and top_articles.empty:
        st.info("Chưa có bài viết trong cửa sổ hiện tại.")
        return

    render_news_summary(stats, top_articles, all_articles)
    col_a, col_b, col_c = st.columns(3)
    polarity = col_a.multiselect(
        "Chiều tác động",
        ["bullish", "bearish", "neutral"],
        default=["bullish", "bearish", "neutral"],
        format_func=polarity_label,
    )
    source_options = sorted(all_articles.get("source", pd.Series(dtype=str)).dropna().unique())
    sources = col_b.multiselect("Nguồn", source_options)
    topic = col_b.multiselect(
        "Nhóm nguyên nhân",
        sorted(all_articles.get("topic", pd.Series(dtype=str)).fillna("other").unique()),
        format_func=lambda value: DRIVER_LABELS.get(str(value), str(value)),
    )
    min_conf = col_c.slider("Độ tin cậy tối thiểu", 0.0, 1.0, 0.0, 0.05)

    top_filtered = filter_news_frame(top_articles, polarity, topic, sources, min_conf)
    all_filtered = filter_news_frame(all_articles, polarity, topic, sources, min_conf)

    tab_top, tab_all, tab_table = st.tabs(
        [
            f"Tin ảnh hưởng mạnh ({len(top_filtered)})",
            f"Tất cả tin lấy được ({len(all_filtered)})",
            "Bảng dữ liệu",
        ]
    )
    with tab_top:
        st.caption(
            "Chỉ gồm bài có liên quan rõ tới vàng và điểm ảnh hưởng đủ lớn. "
            "Nếu tab này ít bài, xem tab Tất cả tin lấy được để kiểm tra nguồn tin thô."
        )
        render_article_cards(
            top_filtered,
            "top-impact",
            limit=50,
            empty_hint=empty_filtered_news_message(all_articles),
        )
    with tab_all:
        st.caption("Toàn bộ bài đã lấy và phân loại, kể cả bài tác động yếu hoặc trung lập.")
        render_article_cards(
            all_filtered,
            "raw-news",
            limit=80,
            empty_hint=empty_filtered_news_message(all_articles),
        )
    with tab_table:
        render_article_table(all_filtered)


def render_explanation_screen() -> None:
    st.header("Giải thích tín hiệu")
    symbol = "GLD"
    explanations = api_get("/explanations/latest", {"symbol": symbol})
    model_info = api_get("/model/explainability", {"symbol": symbol})
    readiness = api_get("/model/readiness", {"symbol": symbol})
    signals = api_get("/predict/latest", {"symbol": symbol})

    latest = latest_signal(signals, "1d")
    if latest:
        render_recommendation_card(latest, symbol)

    render_plain_summary(explanations)
    render_readiness_panel(readiness)
    render_decision_policy(model_info)
    render_model_quality_panel(model_info.get("quality_gate"))

    st.subheader("Các biến đang kéo tín hiệu")
    feature_explanations = explanations.get("feature_explanations", {})
    if feature_explanations:
        horizon = st.selectbox("Khung thời gian", sorted(feature_explanations), index=0)
        render_feature_explanation_table(feature_explanations[horizon])
    else:
        st.info("Chưa có giải thích feature cho tín hiệu mới nhất.")

    st.subheader("Feature quan trọng khi train")
    render_training_feature_importance(model_info)
    st.subheader("Các chỉ số đánh giá nghĩa là gì?")
    st.dataframe(pd.DataFrame(model_info.get("metric_definitions", [])), hide_index=True)


def render_backtest_screen(confidence_threshold: float) -> None:
    st.header("Báo cáo backtest")
    symbol = "GLD"
    mode = st.selectbox("Chế độ", ["long_flat", "long_only"], index=0)
    assumptions = {
        "symbol": symbol,
        "confidence_threshold": confidence_threshold,
        "fee_bps": 1.0,
        "spread_bps": 2.0,
        "slippage_bps": 2.0,
        "signal_latency_bars": 1,
        "mode": mode,
    }
    backtest = safe_backtest(assumptions)
    if not backtest:
        return

    evaluation = backtest.get("evaluation", {})
    st.caption(
        "Backtest chỉ dùng tập test ngoài mẫu, đã tính phí, spread, slippage và độ trễ tín hiệu. "
        f"Giai đoạn: {short_time(evaluation.get('start'))} đến "
        f"{short_time(evaluation.get('end'))}; {evaluation.get('rows', 0)} dòng."
    )
    if evaluation.get("model_quality_status") != "ok":
        st.warning(
            "Backtest chỉ mang tính nghiên cứu vì model hiện chưa qua toàn bộ quality gate."
        )
    metrics = backtest["metrics"]
    cols = st.columns(6)
    cols[0].metric("CAGR", format_pct(metrics["cagr"]))
    cols[1].metric("Sharpe", f"{metrics['sharpe']:.2f}")
    cols[2].metric("Sortino", f"{metrics['sortino']:.2f}")
    cols[3].metric("Max drawdown", format_pct(metrics["max_drawdown"]))
    cols[4].metric("Hit rate", format_pct(metrics["hit_rate"]))
    cols[5].metric("Profit factor", f"{metrics['profit_factor']:.2f}")

    equity = pd.DataFrame(backtest["equity_curve"])
    if not equity.empty:
        equity["timestamp"] = pd.to_datetime(equity["timestamp"])
        equity = equity.set_index("timestamp")
        equity["drawdown"] = equity["equity"] / equity["equity"].cummax() - 1.0
        col_eq, col_dd = st.columns(2)
        with col_eq:
            st.subheader("Đường vốn")
            st.line_chart(equity[["equity"]])
        with col_dd:
            st.subheader("Drawdown")
            st.line_chart(equity[["drawdown"]])

    trades = pd.DataFrame(backtest["trades"])
    st.subheader("Lệnh gần đây")
    if trades.empty:
        st.info("Không có lệnh nào vượt ngưỡng trong backtest hiện tại.")
    else:
        st.dataframe(trades.tail(20), use_container_width=True, hide_index=True)
    render_event_timeline()


def render_health_screen() -> None:
    st.header("Dữ liệu & sức khỏe hệ thống")
    health = api_get("/data/health")
    provenance = api_get("/data/provenance")
    readiness = api_get("/model/readiness", {"symbol": "GLD"})
    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Kiểm tra lúc", short_time(health.get("checked_at")))
    col_b.metric("Model GOLD", health.get("model_version") or "chưa có")
    col_c.metric("API", "đang chạy")
    render_health_table(health)
    render_readiness_panel(readiness)
    render_provenance(provenance)
    render_model_quality_panel()
    render_raw_data_browser()
    st.subheader("Lịch sự kiện CPI / NFP / FOMC")
    render_event_timeline()


def render_plain_summary(explanations: dict[str, Any]) -> None:
    if explanations.get("plain_summary"):
        st.info(translate_user_text(str(explanations["plain_summary"])))


def render_decision_policy(model_info: dict[str, Any]) -> None:
    st.subheader("Luật ra quyết định")
    policy = pd.DataFrame(model_info.get("decision_policy", []))
    if not policy.empty:
        st.dataframe(policy.rename(columns={"step": "bước", "rule": "luật"}), hide_index=True)


def render_health_table(health: dict[str, Any]) -> None:
    rows = []
    for table, payload in health.get("tables", {}).items():
        rows.append(
            {
                "bảng": TABLE_LABELS.get(table, table),
                "số dòng": payload.get("rows", 0),
                "mốc mới nhất": short_time(payload.get("latest_timestamp")),
                "trạng thái": payload.get("status", "missing"),
                "tuổi dữ liệu (ngày)": payload.get("age_days"),
            }
        )
    st.subheader("Bảng dữ liệu hiện có")
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def render_provenance(provenance: dict[str, Any]) -> None:
    st.subheader("Dữ liệu lấy từ đâu?")
    st.caption(provenance.get("summary", ""))
    sources = pd.DataFrame(provenance.get("sources", []))
    if not sources.empty:
        sources["coverage"] = sources["coverage"].map(lambda value: ", ".join(value))
        sources["tables"] = sources["tables"].map(lambda value: ", ".join(value))
        sources["latest_timestamp"] = sources["latest_timestamp"].map(short_time)
        st.dataframe(
            sources.rename(
                columns={
                    "name": "nhóm dữ liệu",
                    "provider": "nguồn",
                    "coverage": "phạm vi",
                    "tables": "bảng",
                    "row_count": "số dòng",
                    "latest_timestamp": "mới nhất",
                    "update_note": "ghi chú cập nhật",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )
    with st.expander("Pipeline xử lý dữ liệu"):
        for step in provenance.get("pipeline_steps", []):
            st.write(f"- {step}")
    with st.expander("Giới hạn cần biết"):
        for limit in provenance.get("known_limits", []):
            st.write(f"- {limit}")


def render_raw_data_browser() -> None:
    st.subheader("Xem dữ liệu trực tiếp")
    st.caption("Kiểm tra bảng giá, macro, tin tức, feature và prediction đang được app dùng.")
    col_table, col_limit, col_symbol, col_source, col_series = st.columns(
        [1.1, 0.7, 0.8, 0.9, 0.9]
    )
    table = col_table.selectbox(
        "Bảng",
        [
            "prices",
            "macro",
            "articles",
            "article_classifications",
            "article_features",
            "feature_store",
            "predictions",
            "events",
        ],
        format_func=lambda value: TABLE_LABELS.get(str(value), str(value)),
    )
    limit = col_limit.number_input("Số dòng", 10, 1000, 200, 10)
    symbol = col_symbol.selectbox("Symbol", ["", "GLD", "GC=F"])
    source = col_source.text_input("Nguồn", value="")
    series_id = col_series.selectbox("FRED series", ["", "DGS10", "DFII10", "T10YIE", "VIXCLS"])
    payload = api_get(
        "/data/table",
        {
            "table": table,
            "limit": int(limit),
            "symbol": symbol or None,
            "source": source or None,
            "series_id": series_id or None,
        },
    )
    st.caption(
        f"Tổng dòng: {payload.get('total_rows', 0)} | "
        f"sau lọc: {payload.get('filtered_rows', 0)} | "
        f"đang hiển thị: {payload.get('returned_rows', 0)}"
    )
    frame = pd.DataFrame(payload.get("rows", []))
    if frame.empty:
        st.info("Không có dữ liệu theo bộ lọc hiện tại.")
        return
    st.dataframe(frame, use_container_width=True, hide_index=True)
    st.download_button(
        "Tải CSV",
        frame.to_csv(index=False).encode("utf-8"),
        file_name=f"{table}.csv",
        mime="text/csv",
    )


def render_readiness_panel(readiness: dict[str, Any]) -> None:
    st.subheader("Mức độ đủ mạnh để dùng thực tế")
    score = float(readiness.get("readiness_score", 0.0))
    status = str(readiness.get("status", "unknown"))
    status_label = {
        "ready": "có thể theo dõi sát",
        "watch": "đang theo dõi",
        "not_ready": "chưa đủ mạnh",
    }.get(status, status)
    col_score, col_status = st.columns([0.4, 0.6])
    col_score.metric("Readiness score", f"{score:.0%}")
    col_status.metric("Trạng thái", status_label)
    if readiness.get("plain_summary"):
        st.info(translate_user_text(str(readiness["plain_summary"])))

    counts = readiness.get("counts", {})
    if counts:
        count_frame = pd.DataFrame(
            [
                {"chỉ số": "feature rows của symbol", "giá trị": counts.get("feature_rows_symbol")},
                {"chỉ số": "bài báo", "giá trị": counts.get("article_rows")},
                {"chỉ số": "cụm feature tin tức", "giá trị": counts.get("article_feature_rows")},
                {"chỉ số": "trạng thái event calendar", "giá trị": counts.get("event_status")},
            ]
        )
        st.dataframe(count_frame, use_container_width=True, hide_index=True)

    issues = pd.DataFrame(readiness.get("issues", []))
    if not issues.empty:
        issues = issues.copy()
        for column in ["name", "detail", "recommended_action"]:
            if column in issues.columns:
                issues[column] = issues[column].map(lambda value: translate_user_text(str(value)))
        st.caption("Các điểm đang làm hệ thống yếu hoặc mạnh hơn:")
        st.dataframe(
            issues.rename(
                columns={
                    "name": "hạng mục",
                    "status": "trạng thái",
                    "severity": "mức độ",
                    "detail": "chi tiết",
                    "recommended_action": "việc cần làm",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

    next_steps = readiness.get("next_steps", [])
    if next_steps:
        with st.expander("Việc nên làm tiếp để model mạnh hơn", expanded=True):
            for step in next_steps:
                st.write(f"- {translate_user_text(str(step))}")


def render_model_quality_panel(quality: dict[str, Any] | None = None) -> None:
    st.subheader("Kiểm định chất lượng model")
    quality = quality or api_get("/model/quality", {"symbol": "GLD"})
    status = quality.get("status", "unknown")
    st.metric("Trạng thái model GOLD", "đạt" if status == "ok" else "đang bị chặn")
    st.caption(
        "Bộ kiểm định này dùng dữ liệu test theo thời gian, không trộn tương lai vào quá khứ. "
        "Nếu chưa đạt, app ưu tiên không giao dịch dù xác suất nhìn có vẻ hấp dẫn."
    )
    horizons = pd.DataFrame(quality.get("horizons", []))
    if horizons.empty:
        st.info("Chưa có báo cáo chất lượng model.")
        return
    columns = [
        "horizon",
        "classifier_family",
        "status",
        "train_rows",
        "test_rows",
        "test_balanced_accuracy",
        "test_macro_f1",
        "test_accuracy",
        "test_return_mae",
    ]
    display_horizons = horizons[columns].rename(
        columns={
            "horizon": "khung",
            "classifier_family": "model",
            "status": "trạng thái",
            "train_rows": "dòng train",
            "test_rows": "dòng test",
            "test_balanced_accuracy": "độ đúng cân bằng",
            "test_macro_f1": "macro F1",
            "test_accuracy": "accuracy",
            "test_return_mae": "sai số lợi suất",
        }
    )
    st.dataframe(display_horizons, use_container_width=True, hide_index=True)
    failed_checks = []
    for horizon in quality.get("horizons", []):
        for check in horizon.get("checks", []):
            if not check.get("passed"):
                failed_checks.append(
                    {
                        "horizon": horizon.get("horizon"),
                        "kiểm tra": plain_quality_check_name(str(check.get("name", ""))),
                        "thực tế": check.get("actual"),
                        "yêu cầu": check.get("required"),
                        "giải thích": plain_model_warning(str(check.get("message", ""))),
                    }
                )
    if failed_checks:
        st.warning(
            "Mô hình đang bị chặn vì kết quả test ngoài mẫu chưa đủ tốt. "
            "Đây là cơ chế bảo vệ để tránh bật lệnh mua khi bằng chứng thống kê còn yếu."
        )
        st.dataframe(pd.DataFrame(failed_checks), use_container_width=True, hide_index=True)


def render_feature_explanation_table(items: list[dict[str, Any]]) -> None:
    frame = pd.DataFrame(items)
    if frame.empty:
        st.info("Chưa có feature explanation.")
        return
    display = frame.rename(
        columns={
            "feature": "mã feature",
            "plain_name": "tên dễ hiểu",
            "category": "nhóm",
            "meaning": "ý nghĩa",
            "value": "giá trị",
            "contribution": "đóng góp",
        }
    )
    st.dataframe(
        display[["nhóm", "tên dễ hiểu", "giá trị", "đóng góp", "ý nghĩa", "mã feature"]],
        use_container_width=True,
        hide_index=True,
    )


def render_training_feature_importance(model_info: dict[str, Any]) -> None:
    horizons = model_info.get("horizons", [])
    if not horizons:
        st.info("Chưa có feature importance.")
        return
    selected_horizon = st.selectbox("Horizon importance", [item["horizon"] for item in horizons])
    selected = next(item for item in horizons if item["horizon"] == selected_horizon)
    st.caption(selected.get("model_family_plain", selected.get("model_family", "")))
    frame = pd.DataFrame(selected.get("top_features", []))
    if frame.empty:
        return
    display = frame.rename(
        columns={
            "plain_name": "tên dễ hiểu",
            "category": "nhóm",
            "importance": "mức quan trọng",
            "meaning": "ý nghĩa",
            "feature": "mã feature",
        }
    )
    st.bar_chart(display.set_index("tên dễ hiểu")[["mức quan trọng"]])
    st.dataframe(
        display[["nhóm", "tên dễ hiểu", "mức quan trọng", "ý nghĩa", "mã feature"]],
        use_container_width=True,
        hide_index=True,
    )


def load_asset_bundle(symbol: str) -> dict[str, Any] | None:
    try:
        return {
            "signals": api_get("/predict/latest", {"symbol": symbol}),
            "history": api_get("/predict/history", {"symbol": symbol}),
            "explanations": api_get("/explanations/latest", {"symbol": symbol}),
            "articles": api_get("/articles/top-impact", {"symbol": symbol, "limit": 50}),
            "health": api_get("/data/health"),
        }
    except requests.RequestException as exc:
        st.error(f"Không kết nối được API tại {API_BASE_URL}: {exc}")
        st.caption("Hãy chạy backend trước: python -m uvicorn apps.backend.main:app --port 8000")
        return None


def render_recommendation_card(signal: dict[str, Any], symbol: str) -> None:
    recommendation = signal.get("recommendation", "no-trade")
    action = ACTION_LABELS.get(recommendation, str(recommendation))
    confidence = float(signal.get("confidence", 0.0))
    probability_up = float(signal.get("probability_up", 0.0))
    probability_down = float(signal.get("probability_down", 0.0))
    probability_neutral = float(signal.get("probability_neutral", 0.0))
    expected_return = float(signal.get("expected_return", 0.0))
    expected_after_cost = float(signal.get("expected_return_after_cost", expected_return))
    edge_score = float(signal.get("edge_score", probability_up - probability_down))
    current_price = float(signal.get("current_price", 0.0))
    predicted_price = float(signal.get("predicted_price", current_price))
    predicted_price_low = float(signal.get("predicted_price_low", predicted_price))
    predicted_price_high = float(signal.get("predicted_price_high", predicted_price))
    interval_coverage = float(signal.get("prediction_interval_coverage", 0.80))
    card_class = "no-trade" if recommendation in {"no-trade", "no_trade"} else "active-signal"
    st.markdown(
        f"""
        <div class="signal-card {card_class}">
          <div class="signal-kicker">{symbol} - horizon {signal.get("horizon", "1d")}</div>
          <div class="signal-action">{action.upper()}</div>
          <div class="signal-grid">
            <div><span>Độ tin cậy</span><b>{format_confidence(confidence)}</b></div>
            <div><span>Xác suất tăng</span><b>{probability_up:.1%}</b></div>
             <div><span>Xác suất giảm</span><b>{probability_down:.1%}</b></div>
             <div><span>Trung lập</span><b>{probability_neutral:.1%}</b></div>
             <div><span>Giá GLD hiện tại</span><b>USD {current_price:,.2f}</b></div>
             <div><span>Giá GLD dự kiến</span><b>USD {predicted_price:,.2f}</b></div>
             <div><span>Khoảng dự báo {interval_coverage:.0%}</span>
             <b>USD {predicted_price_low:,.2f} - {predicted_price_high:,.2f}</b></div>
             <div><span>Lợi suất kỳ vọng</span><b>{expected_return:.2%}</b></div>
            <div><span>Edge sau chi phí</span><b>{expected_after_cost:.2%}</b></div>
            <div><span>Up - Down</span><b>{edge_score:+.1%}</b></div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(ACTION_HELP.get(recommendation, ""))
    if signal.get("no_trade_reason"):
        st.info(plain_no_trade_reason(str(signal["no_trade_reason"])))
    if signal.get("model_status") == "blocked":
        st.error(
            "Tạm khóa tín hiệu giao dịch: mô hình chưa qua bộ kiểm định chất lượng ngoài mẫu."
        )
        for warning in signal.get("model_warnings", [])[:4]:
            st.caption(f"- {plain_model_warning(str(warning))}")
    render_trading_practicality(signal)


def render_probability_by_horizon(signals: list[dict[str, Any]]) -> None:
    frame = pd.DataFrame(signals)
    if frame.empty:
        st.info("Chưa có xác suất.")
        return
    frame = frame.rename(
        columns={
            "probability_up": "xác suất tăng",
            "probability_down": "xác suất giảm",
            "probability_neutral": "xác suất trung lập",
            "confidence": "độ tin cậy",
            "expected_return": "lợi suất kỳ vọng",
            "expected_return_after_cost": "lợi suất sau chi phí",
            "predicted_price": "giá GLD dự kiến",
            "predicted_price_low": "giá thấp",
            "predicted_price_high": "giá cao",
            "edge_score": "up trừ down",
        }
    )
    probability_columns = ["xác suất tăng", "xác suất giảm", "xác suất trung lập"]
    st.bar_chart(frame.set_index("horizon")[probability_columns])
    st.dataframe(
        frame[
            [
                "horizon",
                "recommendation",
                "xác suất tăng",
                "xác suất giảm",
                "xác suất trung lập",
                "độ tin cậy",
                "lợi suất kỳ vọng",
                "lợi suất sau chi phí",
                "giá GLD dự kiến",
                "giá thấp",
                "giá cao",
                "up trừ down",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )


def render_trading_practicality(signal: dict[str, Any]) -> None:
    recommendation = str(signal.get("recommendation", "no-trade"))
    model_status = str(signal.get("model_status", "unknown"))
    after_cost = float(signal.get("expected_return_after_cost", 0.0))
    cost_bps = float(signal.get("cost_buffer_bps", 0.0))
    probability_down = float(signal.get("probability_down", 0.0))

    if model_status == "blocked":
        st.warning(
            "Chưa nên dùng tiền thật: bộ kiểm định chất lượng đang chặn mô hình. "
            "Hệ thống chỉ nên dùng để theo dõi hoặc paper trading cho đến khi kết quả kiểm thử "
            "trên dữ liệu chưa dùng để train đạt ngưỡng."
        )
    elif recommendation == "buy" and after_cost > 0:
        st.success(
            "Tín hiệu đủ điều kiện theo rule hiện tại. "
            "Vẫn cần giới hạn vị thế và kiểm tra tin/sự kiện."
        )
    elif recommendation == "reduce_risk":
        st.warning("Tín hiệu thiên về giảm rủi ro, không phải mở mua mới.")
    else:
        st.info("Edge chưa đủ rõ để mở lệnh mới theo rule hiện tại.")

    col_cost, col_after, col_down = st.columns(3)
    col_cost.metric("Buffer chi phí", f"{cost_bps:.1f} bps")
    col_after.metric("Lợi suất sau chi phí", f"{after_cost:.2%}")
    col_down.metric("Xác suất giảm", f"{probability_down:.1%}")


def render_signal_change(history: list[dict[str, Any]], explanations: dict[str, Any]) -> None:
    frame = pd.DataFrame(history)
    if frame.empty or "horizon" not in frame.columns:
        st.info("Chưa có lịch sử tín hiệu để so sánh.")
        return
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    one_day = frame.loc[frame["horizon"] == "1d"].sort_values("timestamp")
    if len(one_day) < 2:
        st.info("Cần ít nhất 2 mốc dữ liệu để so sánh.")
        return
    latest = one_day.iloc[-1]
    previous = one_day.iloc[-2]
    probability_delta = float(latest["probability_up"] - previous["probability_up"])
    down_delta = float(latest.get("probability_down", 0.0) - previous.get("probability_down", 0.0))
    return_delta = float(latest["expected_return"] - previous["expected_return"])
    confidence_delta = float(latest["confidence"] - previous["confidence"])
    st.metric("Xác suất tăng đổi", f"{probability_delta:+.1%}")
    st.metric("Xác suất giảm đổi", f"{down_delta:+.1%}")
    st.metric("Lợi suất kỳ vọng đổi", f"{return_delta:+.2%}")
    st.metric("Độ tin cậy đổi", f"{confidence_delta:+.1%}")
    for reason in top_reason_text(explanations)[:3]:
        st.write(f"- {reason}")


def render_driver_decomposition(explanations: dict[str, Any]) -> None:
    drivers = pd.DataFrame(explanations.get("driver_decomposition", []))
    if drivers.empty:
        st.info("Chưa có driver decomposition.")
        return
    drivers["driver"] = drivers["driver"].map(
        lambda value: DRIVER_LABELS.get(str(value), str(value))
    )
    display = drivers.rename(columns={"normalized_score": "điểm chuẩn hóa", "direction": "hướng"})
    st.bar_chart(display.set_index("driver")[["điểm chuẩn hóa"]])
    st.dataframe(display[["driver", "score", "điểm chuẩn hóa", "hướng"]], hide_index=True)


def filter_news_frame(
    frame: pd.DataFrame,
    polarity: list[str],
    topic: list[str],
    sources: list[str],
    min_confidence: float,
) -> pd.DataFrame:
    if frame.empty:
        return frame
    filtered = frame.copy()
    filtered["confidence"] = pd.to_numeric(filtered["confidence"], errors="coerce").fillna(0.0)
    if polarity and "polarity" in filtered.columns:
        filtered = filtered.loc[filtered["polarity"].isin(polarity)]
    if topic and "topic" in filtered.columns:
        filtered = filtered.loc[filtered["topic"].isin(topic)]
    if sources and "source" in filtered.columns:
        filtered = filtered.loc[filtered["source"].isin(sources)]
    return filtered.loc[filtered["confidence"] >= min_confidence].copy()


def render_news_summary(
    stats: dict[str, Any],
    top_articles: pd.DataFrame,
    all_articles: pd.DataFrame,
) -> None:
    all_frame = all_articles.copy()
    if not all_frame.empty:
        all_frame["confidence"] = pd.to_numeric(
            all_frame.get("confidence"), errors="coerce"
        ).fillna(0.0)
    raw_count = int(stats.get("raw_articles", len(all_frame)))
    relevant_count = int(stats.get("relevant_articles", 0))
    col_raw, col_relevant, col_top, col_conf = st.columns(4)
    col_raw.metric("Tin lấy được", f"{raw_count:,}")
    col_relevant.metric("Tin đủ liên quan", f"{relevant_count:,}")
    col_top.metric("Tin ảnh hưởng mạnh", f"{len(top_articles):,}")
    mean_confidence = all_frame["confidence"].mean() if not all_frame.empty else 0.0
    col_conf.metric("Độ tin cậy TB", f"{mean_confidence:.0%}")
    if not all_frame.empty and "polarity" in all_frame.columns:
        polarity_counts = all_frame["polarity"].fillna("neutral").astype(str).value_counts()
        col_bull, col_bear, col_neutral, col_source = st.columns(4)
        col_bull.metric("Tin hỗ trợ", f"{int(polarity_counts.get('bullish', 0)):,}")
        col_bear.metric("Tin gây áp lực", f"{int(polarity_counts.get('bearish', 0)):,}")
        col_neutral.metric("Tin trung lập", f"{int(polarity_counts.get('neutral', 0)):,}")
        col_source.metric(
            "Số nguồn",
            f"{int(all_frame.get('source', pd.Series(dtype=str)).dropna().nunique()):,}",
        )
    if int(stats.get("top_impact_articles", 0)) < int(stats.get("raw_articles", 0)):
        st.info(
            "Vì sao có vẻ ít tin? Tab Tin ảnh hưởng mạnh chỉ giữ bài có liên quan đủ rõ "
            "và có điểm ảnh hưởng khác 0. Các bài còn lại vẫn nằm trong tab Tất cả tin lấy được."
        )
    by_source = stats.get("by_source", {})
    if by_source:
        top_sources = ", ".join(f"{key}: {value}" for key, value in list(by_source.items())[:4])
        st.caption(f"Nguồn tin đang dùng: {top_sources}")
    time_range = stats.get("time_range", {})
    if time_range:
        st.caption(
            "Khoảng thời gian tin hiện có: "
            f"{short_time(time_range.get('start'))} -> {short_time(time_range.get('end'))}"
        )


def render_article_cards(
    articles: pd.DataFrame,
    polarity: str,
    limit: int = 5,
    empty_hint: str | None = None,
) -> None:
    frame = articles.head(limit)
    if frame.empty:
        st.info(empty_hint or f"Không có {POLARITY_LABELS.get(polarity, 'tin')} phù hợp bộ lọc.")
        return
    for _, row in frame.iterrows():
        topic = str(row.get("topic_plain") or row.get("topic") or "other")
        confidence = float(row.get("confidence", 0.0))
        impact_score = float(row.get("impact_score", 0.0))
        published_at = short_time(row.get("published_at"))
        source = row.get("source", "")
        url = safe_url(row.get("url", ""))
        title = row.get("title", "")
        summary = row.get("summary") or row.get("body_snippet") or "Không có tóm tắt từ nguồn."
        impact = row.get("impact_explanation") or row.get("explanation", "")
        label = row.get("label", "")
        secondary_topic = row.get("secondary_topic") or ""
        driver_tags = row.get("driver_tags", [])
        if not isinstance(driver_tags, list):
            driver_tags = []
        body_snippet = row.get("body_snippet") or ""
        article_id = row.get("article_id") or ""
        polarity_text = polarity_label(str(row.get("polarity", "")))
        with st.container(border=True):
            meta_left, meta_right = st.columns([0.70, 0.30])
            with meta_left:
                st.caption(f"{published_at} | {source} | {topic}")
                st.markdown(f"**{title}**")
                st.write(summary)
            with meta_right:
                st.markdown(
                    f"""
                    <div class="article-side-panel">
                      <div class="article-side-label">Tác động lên vàng</div>
                      <div class="impact-pill">{polarity_text}</div>
                      <div class="article-score-row">
                        <span>Độ tin cậy</span><b>{confidence:.0%}</b>
                      </div>
                      <div class="article-score-row">
                        <span>Điểm ảnh hưởng</span><b>{impact_score:.3f}</b>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if url:
                    st.link_button("Mở nguồn bài báo", url, use_container_width=True)
                else:
                    st.caption("Không có URL nguồn.")
            st.info(impact)
            with st.expander("Chi tiết bài báo và cách model đọc tin này", expanded=False):
                detail_rows = [
                    {"mục": "article_id", "giá trị": article_id},
                    {"mục": "chiều tác động", "giá trị": polarity_text},
                    {"mục": "nhãn model", "giá trị": label},
                    {"mục": "driver chính", "giá trị": topic},
                    {"mục": "driver phụ", "giá trị": secondary_topic},
                    {"mục": "driver tags", "giá trị": ", ".join(map(str, driver_tags))},
                    {
                        "mục": "công thức điểm ảnh hưởng",
                        "giá trị": "độ liên quan tới vàng x độ mạnh của tín hiệu bài báo",
                    },
                ]
                st.dataframe(pd.DataFrame(detail_rows), use_container_width=True, hide_index=True)
                if body_snippet:
                    st.write(body_snippet)


def render_article_table(frame: pd.DataFrame) -> None:
    if frame.empty:
        st.info("Không có bài viết phù hợp bộ lọc.")
        return
    table = frame.copy()
    table["timestamp"] = table["published_at"].map(short_time)
    table["topic"] = table["topic"].map(lambda value: DRIVER_LABELS.get(str(value), str(value)))
    table["polarity"] = table["polarity"].map(lambda value: polarity_label(str(value)))
    table["confidence"] = pd.to_numeric(table["confidence"], errors="coerce").fillna(0.0)
    table = table.rename(
        columns={
            "source": "nguồn",
            "topic": "chủ đề",
            "topic_plain": "nhóm tác động",
            "impact_direction": "hướng tác động",
            "impact_explanation": "ảnh hưởng đến vàng",
            "confidence": "độ tin cậy số",
            "polarity": "chiều tác động",
            "explanation": "giải thích",
            "url": "link",
            "title": "tiêu đề",
            "summary": "tóm tắt",
        }
    )
    table["độ tin cậy"] = table["độ tin cậy số"].map(lambda value: f"{float(value):.0%}")
    for column in ["nhóm tác động", "hướng tác động", "ảnh hưởng đến vàng", "tóm tắt"]:
        if column not in table.columns:
            table[column] = ""
    st.dataframe(
        table[
            [
                "timestamp",
                "nguồn",
                "nhóm tác động",
                "chiều tác động",
                "hướng tác động",
                "độ tin cậy",
                "tiêu đề",
                "tóm tắt",
                "ảnh hưởng đến vàng",
                "link",
            ]
        ],
        use_container_width=True,
        hide_index=True,
        column_config={"link": st.column_config.LinkColumn("link")},
    )


def render_freshness_strip(health: dict[str, Any]) -> None:
    tables = health.get("tables", {})
    cols = st.columns(4)
    for col, table in zip(cols, ["prices", "macro", "articles", "feature_store"], strict=False):
        payload = tables.get(table, {})
        latest = short_time(payload.get("latest_timestamp")) or "chưa có"
        col.metric(TABLE_LABELS.get(table, table), latest, payload.get("status", ""))


def render_event_timeline() -> None:
    events = pd.DataFrame(api_get("/events/timeline", {"limit": 100}))
    if events.empty:
        st.info("Chưa có lịch sự kiện.")
        return
    events["timestamp"] = pd.to_datetime(events["timestamp"], utc=True)
    events = events.sort_values("timestamp")
    st.dataframe(events, use_container_width=True, hide_index=True)
    timeline = events.copy()
    timeline["marker"] = 1
    st.scatter_chart(timeline, x="timestamp", y="marker", color="event_type")


def safe_backtest(assumptions: dict[str, Any]) -> dict[str, Any] | None:
    try:
        return api_post("/backtest/run", assumptions)
    except requests.RequestException as exc:
        st.error(f"Không chạy được backtest: {exc}")
        return None


def latest_signal(signals: list[dict[str, Any]], horizon: str) -> dict[str, Any] | None:
    for signal in signals:
        if signal.get("horizon") == horizon:
            return signal
    return signals[0] if signals else None


def filter_articles(articles: list[dict[str, Any]], polarity: str) -> pd.DataFrame:
    frame = pd.DataFrame(articles)
    if frame.empty:
        return frame
    return frame.loc[frame["polarity"] == polarity].sort_values("impact_score", ascending=False)


def polarity_label(value: str) -> str:
    return POLARITY_LABELS.get(value, value)


def empty_filtered_news_message(all_articles: pd.DataFrame) -> str:
    if all_articles.empty:
        return (
            "Chưa có bài viết trong cửa sổ đang chọn. Hãy chạy Nạp dữ liệu thật, kiểm tra API key, "
            "hoặc tăng khoảng thời gian tin tức."
        )
    return (
        f"Không có bài phù hợp bộ lọc hiện tại. Hệ thống vẫn có {len(all_articles):,} bài "
        "trong cửa sổ này; hãy chọn thêm Trung lập, giảm ngưỡng độ tin cậy hoặc tăng số ngày."
    )


def translate_user_text(text: str) -> str:
    replacements = {
        "Quality gate": "Bộ kiểm định chất lượng",
        "quality gate": "bộ kiểm định chất lượng",
        "Balanced accuracy": "Độ đúng cân bằng",
        "balanced accuracy": "độ đúng cân bằng",
        "out-of-sample": "ngoài mẫu",
        "probability": "xác suất",
        "metrics": "chỉ số kiểm thử",
        "feature rows": "dòng feature",
        "article feature": "feature tin tức",
        "macro F1": "macro F1",
        "buy": "mua",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


def plain_no_trade_reason(reason: str) -> str:
    if reason.startswith("model quality gate:"):
        detail = reason.replace("model quality gate:", "", 1).strip()
        return "Mô hình chưa qua kiểm định chất lượng: " + plain_model_warning(detail)
    if reason.startswith("within no-trade window of"):
        events = reason.replace("within no-trade window of", "", 1).strip()
        return f"Đang trong vùng không giao dịch quanh sự kiện lớn: {events}."
    return translate_user_text(reason)


def plain_model_warning(message: str) -> str:
    message = translate_user_text(message)
    replacements = {
        "test độ đúng cân bằng": "độ đúng cân bằng trên tập test",
        "test macro F1": "macro F1 trên tập test",
        "training rows": "số dòng train",
        "test rows": "số dòng test",
        "< required": "< ngưỡng yêu cầu",
        "required": "ngưỡng yêu cầu",
    }
    for old, new in replacements.items():
        message = message.replace(old, new)
    return message


def plain_quality_check_name(name: str) -> str:
    return {
        "min_training_rows": "đủ dữ liệu train",
        "min_test_rows": "đủ dữ liệu test",
        "min_test_balanced_accuracy": "độ đúng cân bằng tối thiểu",
        "min_test_macro_f1": "macro F1 tối thiểu",
        "min_test_return_skill": "lợi thế dự báo return so với giá không đổi",
        "min_test_interval_coverage": "độ phủ khoảng dự báo tối thiểu",
    }.get(name, name)


def top_reason_text(explanations: dict[str, Any]) -> list[str]:
    feature_explanations = explanations.get("feature_explanations", {})
    if not feature_explanations:
        return []
    first_horizon = sorted(feature_explanations)[0]
    reasons = []
    for item in feature_explanations[first_horizon]:
        label = item.get("plain_name") or item.get("feature")
        contribution = float(item.get("contribution", 0.0))
        reasons.append(f"{label}: đóng góp {contribution:+.4g}. {item.get('meaning', '')}")
    return reasons


def format_confidence(value: float) -> str:
    if value >= 0.70:
        bucket = "cao"
    elif value >= 0.58:
        bucket = "trung bình"
    else:
        bucket = "thấp"
    return f"{value:.1%} ({bucket})"


def format_pct(value: float) -> str:
    return f"{float(value):.1%}"


def short_time(value: object) -> str:
    if value in (None, "", "NaT"):
        return ""
    try:
        return pd.Timestamp(value).strftime("%Y-%m-%d %H:%M")
    except Exception:  # noqa: BLE001
        return str(value)


def safe_url(value: object) -> str:
    url = "" if value is None else str(value).strip()
    if url.startswith(("http://", "https://")):
        return url
    return ""


def apply_terminal_style() -> None:
    st.markdown(
        """
        <style>
        .stApp { background: #f6f7f9; }
        .block-container { padding-top: 1.2rem; max-width: 1540px; }
        section[data-testid="stSidebar"] {
          min-width: 280px !important;
          width: 280px !important;
        }
        div[data-testid="stSidebarContent"] {
          background: #0f172a;
          color: #f9fafb;
          border-right: 1px solid #1f2937;
          padding: 28px 18px;
        }
        div[data-testid="stSidebarContent"] h1 {
          color: #ffffff !important;
          font-size: 1.35rem;
          line-height: 1.2;
          margin-bottom: 1rem;
        }
        div[data-testid="stSidebarContent"] p,
        div[data-testid="stSidebarContent"] span,
        div[data-testid="stSidebarContent"] label,
        div[data-testid="stSidebarContent"] small {
          color: #cbd5e1 !important;
        }
        div[data-testid="stSidebarContent"] label p {
          color: #e5e7eb !important;
          font-size: 0.92rem;
          font-weight: 600;
          margin: 0;
        }
        div[data-testid="stSidebarContent"] div[role="radiogroup"] label {
          background: rgba(255, 255, 255, 0.04) !important;
          border: 1px solid rgba(148, 163, 184, 0.18);
          border-radius: 8px;
          padding: 8px 10px;
          margin: 4px 0;
          min-height: 38px;
        }
        div[data-testid="stSidebarContent"] div[role="radiogroup"] label:hover {
          background: rgba(255, 255, 255, 0.09) !important;
          border-color: rgba(226, 232, 240, 0.35);
        }
        div[data-testid="stSidebarContent"] div[role="radiogroup"] label:has(input:checked) {
          background: #1e293b !important;
          border-color: #ef4444;
          box-shadow: inset 3px 0 0 #ef4444;
        }
        div[data-testid="stSidebarContent"] div[role="radiogroup"] label:has(input:checked) p {
          color: #ffffff !important;
          font-weight: 750;
        }
        div[data-testid="stSidebarContent"] div[data-testid="stCaptionContainer"] p {
          color: #cbd5e1 !important;
          opacity: 1;
          line-height: 1.45;
        }
        div[data-testid="stSidebarContent"] .stButton button {
          background: #ffffff;
          color: #111827 !important;
          border: 1px solid #e5e7eb;
          font-weight: 700;
          min-height: 40px;
        }
        div[data-testid="stSidebarContent"] .stButton button p,
        div[data-testid="stSidebarContent"] .stButton button span {
          color: #111827 !important;
          opacity: 1 !important;
        }
        div[data-testid="stSidebarContent"] .stButton button:hover {
          background: #fee2e2;
          color: #991b1b !important;
          border-color: #fca5a5;
        }
        div[data-testid="stSidebarContent"] .stButton button:hover p,
        div[data-testid="stSidebarContent"] .stButton button:hover span {
          color: #991b1b !important;
        }
        div[data-testid="stSidebarContent"] .stButton button:disabled,
        div[data-testid="stSidebarContent"] .stButton button[disabled] {
          background: #f8fafc;
          color: #334155 !important;
          opacity: 1 !important;
        }
        div[data-testid="stSidebarContent"] .stButton button:disabled p,
        div[data-testid="stSidebarContent"] .stButton button[disabled] p {
          color: #334155 !important;
          opacity: 1 !important;
        }
        div[data-testid="stSidebarContent"] [data-testid="stSlider"] p {
          color: #e5e7eb !important;
          font-weight: 650;
        }
        h1, h2, h3 { color: #111827; letter-spacing: 0; }
        div[data-testid="stMetric"] {
          background: #ffffff;
          border: 1px solid #e5e7eb;
          border-radius: 8px;
          padding: 12px 14px;
          box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }
        div[data-testid="stMetric"] label { color: #475569; }
        div[data-testid="stDataFrame"] {
          border: 1px solid #e5e7eb;
          border-radius: 8px;
          overflow: hidden;
        }
        .signal-card {
          border: 1px solid #1f2937;
          border-left: 5px solid #d6a534;
          background: #0f172a;
          color: #f9fafb;
          padding: 20px 22px;
          border-radius: 8px;
          margin-bottom: 16px;
          box-shadow: 0 8px 24px rgba(15, 23, 42, 0.12);
        }
        .signal-card.no-trade { border-left-color: #9ca3af; }
        .signal-kicker { color: #d1d5db; font-size: 0.82rem; text-transform: uppercase; }
        .signal-action { font-size: 2.1rem; font-weight: 750; margin: 6px 0 12px; }
        .signal-grid {
          display: grid;
          grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
          gap: 12px;
        }
        .signal-grid span { display: block; color: #9ca3af; font-size: 0.82rem; }
        .signal-grid b { font-size: 1.05rem; }
        .article-card {
          border: 1px solid #d1d5db;
          border-radius: 8px;
          padding: 10px 12px;
          margin-bottom: 8px;
          background: #ffffff;
        }
        .article-card a { color: #111827; font-weight: 700; text-decoration: none; }
        .article-meta { color: #6b7280; font-size: 0.8rem; margin-bottom: 4px; }
        .article-note { color: #374151; font-size: 0.86rem; margin-top: 5px; }
        .article-side-panel {
          background: #f8fafc;
          border: 1px solid #e5e7eb;
          border-radius: 8px;
          padding: 10px 12px;
          margin-bottom: 10px;
        }
        .article-side-label {
          color: #64748b;
          font-size: 0.78rem;
          margin-bottom: 6px;
        }
        .impact-pill {
          display: inline-block;
          background: #111827;
          color: #ffffff;
          border-radius: 999px;
          padding: 5px 10px;
          font-size: 0.88rem;
          font-weight: 700;
          margin-bottom: 10px;
          white-space: normal;
          line-height: 1.25;
        }
        .article-score-row {
          display: flex;
          justify-content: space-between;
          gap: 8px;
          color: #334155;
          font-size: 0.86rem;
          border-top: 1px solid #e5e7eb;
          padding-top: 7px;
          margin-top: 7px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
