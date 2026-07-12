from __future__ import annotations

import json

import pytest
from metals_alpha_ai.nlp.gold_impact_classifier import GoldImpactClassifier
from metals_alpha_ai.nlp.gold_impact_classifier.finbert import FinBERTSentimentModel
from metals_alpha_ai.nlp.gold_impact_classifier.storage import PARQUET_COLUMNS
from metals_alpha_ai.nlp.gold_impact_classifier.teacher import PromptBasedGoldTeacher

HEADLINE_CASES = [
    ("China expands gold reserves again", "bullish_gold", "central_bank"),
    ("Central banks add bullion for a fourth straight month", "bullish_gold", "central_bank"),
    ("Official sector buying keeps gold supported", "bullish_gold", "central_bank"),
    ("Fed signals rate cuts as gold catches a bid", "bullish_gold", "central_bank"),
    ("Dovish Fed minutes lift bullion demand", "bullish_gold", "central_bank"),
    ("GLD inflows accelerate as investors return to bullion", "bullish_gold", "etf_flow"),
    ("Gold ETF inflows hit a six-month high", "bullish_gold", "etf_flow"),
    ("GLD holdings rise after weak payrolls", "bullish_gold", "etf_flow"),
    ("Geopolitical escalation drives safe-haven demand for gold", "bullish_gold", "geopolitics"),
    ("Missile strikes in the Red Sea revive the gold haven bid", "bullish_gold", "geopolitics"),
    ("Sanctions escalate and bullion attracts safe haven demand", "bullish_gold", "geopolitics"),
    ("Dollar weakens, lifting gold into the US close", "bullish_gold", "usd_real_yield"),
    ("Real yields fall as gold breaks higher", "bullish_gold", "usd_real_yield"),
    ("Lower real yields and ETF inflows support gold", "bullish_gold", "usd_real_yield"),
    ("Treasury yields drop after soft data and bullion rallies", "bullish_gold", "usd_real_yield"),
    ("Hot CPI boosts gold inflation hedge demand", "bullish_gold", "inflation"),
    (
        "Breakevens rise while real yields slip, supporting bullion",
        "bullish_gold",
        "usd_real_yield",
    ),
    ("Stagflation worries send investors back to gold", "bullish_gold", "inflation"),
    ("Recession fears trigger flight to safety in gold", "bullish_gold", "risk_sentiment"),
    ("VIX jumps and risk-off flows lift bullion", "bullish_gold", "risk_sentiment"),
    (
        "Gold breaks above resistance as momentum buyers return",
        "bullish_gold",
        "technical_liquidity",
    ),
    ("Short covering sparks a gold futures rally", "bullish_gold", "technical_liquidity"),
    ("Mine disruptions tighten bullion supply", "bullish_gold", "supply_demand"),
    ("Jewelry demand rises in India ahead of festival season", "bullish_gold", "supply_demand"),
    (
        "Physical demand improves while gold supply disruption persists",
        "bullish_gold",
        "supply_demand",
    ),
    ("Stronger dollar weighs on gold prices", "bearish_gold", "usd_real_yield"),
    ("Dollar rebound pressures bullion after jobs data", "bearish_gold", "usd_real_yield"),
    ("Dollar index hits a fresh high and gold slips", "bearish_gold", "usd_real_yield"),
    ("Higher real yields drag gold lower", "bearish_gold", "usd_real_yield"),
    ("Real yields climb as bullion loses momentum", "bearish_gold", "usd_real_yield"),
    ("Real rates jump and gold ETF demand fades", "bearish_gold", "usd_real_yield"),
    ("10-year yields rise, pressuring gold into the close", "bearish_gold", "usd_real_yield"),
    ("Treasury yields climb after payrolls and gold retreats", "bearish_gold", "usd_real_yield"),
    ("Hawkish Fed comments weigh on bullion", "bearish_gold", "central_bank"),
    ("Fed pushes back on rate cut bets, hurting gold", "bearish_gold", "central_bank"),
    ("Higher-for-longer message keeps gold under pressure", "bearish_gold", "central_bank"),
    ("Rate hike bets return as gold struggles", "bearish_gold", "central_bank"),
    ("Central bank pauses gold purchases after record buying", "bearish_gold", "central_bank"),
    ("ETF outflows resume from gold funds", "bearish_gold", "etf_flow"),
    ("GLD outflows deepen as investors cut exposure", "bearish_gold", "etf_flow"),
    ("GLD holdings fall for a fifth day", "bearish_gold", "etf_flow"),
    ("Geopolitical tensions ease and gold safe-haven demand fades", "bearish_gold", "geopolitics"),
    ("Ceasefire hopes reduce the gold haven bid", "bearish_gold", "geopolitics"),
    ("Risk appetite improves, reducing demand for gold", "bearish_gold", "risk_sentiment"),
    ("Equities rally reduces haven demand for bullion", "bearish_gold", "risk_sentiment"),
    ("Gold breaks below support on long liquidation", "bearish_gold", "technical_liquidity"),
    (
        "Technical breakdown triggers margin selling in gold futures",
        "bearish_gold",
        "technical_liquidity",
    ),
    ("Cooler inflation lowers hedge demand for gold", "bearish_gold", "inflation"),
    ("Mine supply rises and physical demand softens for gold", "bearish_gold", "supply_demand"),
    ("Gold little changed ahead of FOMC decision", "neutral_gold", "central_bank"),
    ("Traders await CPI as gold holds steady", "neutral_gold", "inflation"),
    ("Gold trades sideways in a narrow range", "neutral_gold", "technical_liquidity"),
    ("Analysts split on gold outlook after mixed macro data", "neutral_gold", "other"),
    ("Jewelry demand mixed as bullion premiums stabilize", "neutral_gold", "supply_demand"),
    ("Fed minutes due Wednesday with gold volatility subdued", "neutral_gold", "central_bank"),
    (
        "Gold miners report earnings while spot gold is little changed",
        "neutral_gold",
        "technical_liquidity",
    ),
    ("China reports unchanged gold reserves for the month", "neutral_gold", "other"),
    ("GLD volumes normal during a quiet trading session", "neutral_gold", "etf_flow"),
    ("Dollar steady and yields flat as gold waits for payrolls", "neutral_gold", "other"),
    ("Central bank meeting scheduled as gold traders wait", "neutral_gold", "central_bank"),
    (
        "Gold miner shares rally with broader equities while spot gold stays range-bound",
        "neutral_gold",
        "technical_liquidity",
    ),
    (
        "Gold company announces positive earnings, bullion trades sideways",
        "neutral_gold",
        "technical_liquidity",
    ),
]


@pytest.fixture()
def classifier() -> GoldImpactClassifier:
    return GoldImpactClassifier(FinBERTSentimentModel(use_transformers=False))


@pytest.mark.parametrize(("headline", "expected_label", "expected_driver"), HEADLINE_CASES)
def test_gold_headline_rules(
    classifier: GoldImpactClassifier,
    headline: str,
    expected_label: str,
    expected_driver: str,
) -> None:
    prediction = classifier.classify_text(headline)

    assert prediction.label == expected_label
    assert prediction.main_driver == expected_driver
    assert 0.0 <= prediction.confidence <= 1.0


def test_generic_positive_sentiment_is_not_automatically_bullish(
    classifier: GoldImpactClassifier,
) -> None:
    prediction = classifier.classify_text(
        "Gold company announces positive earnings after upbeat quarter"
    )

    assert prediction.sentiment.label == "positive"
    assert prediction.label == "neutral_gold"
    assert "generic sentiment" in prediction.explanation


def test_batch_and_incremental_parquet_output(
    classifier: GoldImpactClassifier,
    tmp_path,
) -> None:
    path = tmp_path / "gold_impact.parquet"
    first_batch = [
        {"article_id": "a1", "text": "China expands gold reserves again", "source": "test"},
        {"article_id": "a2", "text": "Stronger dollar weighs on gold prices", "source": "test"},
    ]
    second_batch = [
        {"article_id": "a1", "text": "China expands gold reserves again", "source": "test"},
        {"article_id": "a3", "text": "Gold trades sideways in a narrow range", "source": "test"},
    ]

    first = classifier.classify_incremental(first_batch, path)
    second = classifier.classify_incremental(second_batch, path)

    assert list(second.columns) == PARQUET_COLUMNS
    assert len(first) == 2
    assert len(second) == 3
    assert set(second["label"]) == {"bullish_gold", "bearish_gold", "neutral_gold"}
    assert json.loads(second.loc[second["article_id"] == "a1", "driver_scores"].iloc[0])


def test_prompt_teacher_interface_parses_structured_label(classifier: GoldImpactClassifier) -> None:
    expected = classifier.classify_text("China expands gold reserves again")

    teacher = PromptBasedGoldTeacher(lambda prompt: expected.model_dump_json())
    teacher_label = teacher.label("China expands gold reserves again")
    prompt = teacher.build_prompt("Strong US stocks lift sentiment", {})

    assert teacher_label.label == "bullish_gold"
    assert "generic positive" in prompt
