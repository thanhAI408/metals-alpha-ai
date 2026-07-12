from __future__ import annotations

from typing import Any

METRIC_DEFINITIONS: dict[str, str] = {
    "accuracy": "Tỷ lệ dự đoán đúng tổng thể. Dễ bị lệch nếu một lớp xuất hiện quá nhiều.",
    "balanced_accuracy": (
        "Độ chính xác cân bằng giữa bullish, bearish và neutral. Đây là chỉ số chính "
        "để tránh model chỉ đoán một phía."
    ),
    "macro_f1": (
        "Điểm F1 trung bình cho từng lớp. Chỉ số này phạt mạnh khi model bỏ quên "
        "một lớp như bearish hoặc neutral."
    ),
    "return_mae": "Sai số trung bình của dự báo lợi suất kỳ vọng.",
    "confidence": (
        "Xác suất đã hiệu chỉnh bằng calibration. Đây không phải cam kết thắng, "
        "mà là mức model tự tin với dữ liệu hiện có."
    ),
}

DECISION_POLICY: list[str] = [
    "Chỉ phát tín hiệu mua khi xác suất tăng vượt ngưỡng tin cậy.",
    "Lợi suất kỳ vọng phải lớn hơn buffer chi phí gồm phí, spread, slippage và biên an toàn.",
    "Nếu gần CPI, NFP hoặc FOMC, hệ thống chuyển sang không giao dịch.",
    "Nếu bộ kiểm định chất lượng không đạt, app không cho mua dù xác suất nhìn có vẻ cao.",
    "Trong risk-off mode, ngưỡng mua được nâng lên để giảm giao dịch yếu.",
]


def explain_feature(feature: str) -> dict[str, str]:
    return {
        "feature": feature,
        "plain_name": plain_feature_name(feature),
        "category": feature_category(feature),
        "meaning": feature_meaning(feature),
    }


def plain_feature_name(feature: str) -> str:
    cleaned = feature.replace("cross_", "tín hiệu từ ")
    cleaned = cleaned.replace("_", " ")
    for symbol, label in {
        "GC F": "futures vàng",
        "GLD": "ETF vàng GLD",
    }.items():
        cleaned = cleaned.replace(symbol, label)
    if feature.startswith("macro_DGS10"):
        return "lợi suất trái phiếu Mỹ 10 năm"
    if feature.startswith("macro_DFII10"):
        return "lợi suất thực Mỹ 10 năm"
    if feature.startswith("macro_T10YIE"):
        return "kỳ vọng lạm phát hòa vốn 10 năm"
    if feature.startswith("macro_VIXCLS"):
        return "chỉ số sợ hãi VIX"
    if feature.startswith("macro_DTWEXBGS"):
        return "sức mạnh đồng USD"
    if "rsi" in feature:
        return cleaned.replace("rsi 14", "RSI 14 phiên")
    if "atr_pct_14" in feature:
        return cleaned.replace("atr pct 14", "biên dao động ATR 14 phiên")
    if "sma" in feature:
        return cleaned.replace("sma", "trung bình động")
    if "macd" in feature:
        return cleaned.replace("macd 12 26", "MACD 12/26")
    return cleaned


def feature_category(feature: str) -> str:
    if feature.startswith("macro_"):
        return "vĩ mô"
    if feature.startswith("news_"):
        return "tin tức"
    if feature.startswith("event_"):
        return "lịch sự kiện"
    if feature.startswith("cross_"):
        return "liên thị trường"
    if "volume" in feature or "liquidity" in feature:
        return "thanh khoản"
    if any(token in feature for token in ["return", "sma", "ema", "macd", "rsi", "drawdown"]):
        return "động lượng giá"
    if any(token in feature for token in ["vol", "atr", "range"]):
        return "biến động"
    return "khác"


def feature_meaning(feature: str) -> str:
    if feature.startswith("macro_DFII10") or "real_yield" in feature:
        return "Lợi suất thực tăng thường gây áp lực lên vàng vì vàng không trả lãi."
    if feature.startswith("macro_DTWEXBGS"):
        return "USD mạnh thường làm vàng đắt hơn với người mua ngoài Mỹ, thiên bearish cho vàng."
    if feature.startswith("macro_T10YIE"):
        return "Kỳ vọng lạm phát tăng có thể hỗ trợ vàng nếu real yield không tăng theo."
    if feature.startswith("macro_VIXCLS"):
        return "VIX cao phản ánh risk-off; vàng có thể được hỗ trợ nhưng tín hiệu thường nhiễu hơn."
    if feature.startswith("news_"):
        return "Đặc trưng tổng hợp từ bài báo đã phân loại bullish, bearish, neutral và driver."
    if feature.startswith("event_"):
        return "Cờ sự kiện lớn; hệ thống giảm giao dịch quanh CPI, NFP và FOMC."
    if feature.startswith("cross_"):
        return (
            "Tín hiệu từ thị trường vàng liên quan giúp kiểm tra GLD có đi cùng "
            "hợp đồng tương lai vàng GC=F hay không."
        )
    if "atr" in feature or "vol" in feature or "range" in feature:
        return "Đo mức dao động; biến động cao làm tín hiệu cần biên an toàn lớn hơn."
    if "return" in feature or "sma" in feature or "macd" in feature or "rsi" in feature:
        return "Đo động lượng và trạng thái quá mua/quá bán của giá."
    if "volume" in feature:
        return "Đo thanh khoản và mức bất thường của khối lượng giao dịch."
    return "Đặc trưng định lượng được đưa vào mô hình."


def explain_model_family(family: str) -> str:
    if "lightgbm" in family:
        return "LightGBM: mô hình cây tăng cường, tốt cho dữ liệu bảng và quan hệ phi tuyến."
    if "random_forest" in family:
        return "Random Forest: nhiều cây quyết định, ổn định hơn một cây đơn lẻ."
    if "extra_trees" in family:
        return "Extra Trees: biến thể random forest có thêm ngẫu nhiên để giảm overfit."
    if "hist_gradient" in family:
        return "Histogram Gradient Boosting: mô hình boosting cây của scikit-learn."
    if "logistic" in family:
        return "Logistic Regression: baseline tuyến tính, dễ hiểu nhưng ít bắt phi tuyến."
    return family


def metric_definitions() -> list[dict[str, str]]:
    return [
        {"metric": metric, "meaning": meaning}
        for metric, meaning in METRIC_DEFINITIONS.items()
    ]


def decision_policy() -> list[dict[str, Any]]:
    return [{"step": index, "rule": rule} for index, rule in enumerate(DECISION_POLICY, start=1)]
