from __future__ import annotations

from fastapi.testclient import TestClient
from metals_alpha_ai.api.app import create_app


def test_api_routes_end_to_end(test_settings) -> None:
    client = TestClient(create_app(test_settings))

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    ingest = client.post("/ingest/run", params={"live": False})
    assert ingest.status_code == 200
    assert ingest.json()["used_fallback"] is True

    train = client.post("/train/run", params={"symbol": "GLD"})
    assert train.status_code == 200
    assert train.json()["symbol"] == "GLD"

    latest = client.get("/predict/latest", params={"symbol": "GLD"})
    assert latest.status_code == 200
    payload = latest.json()
    assert {row["horizon"] for row in payload} == {"1d", "3d", "5d"}
    assert {row["recommendation"] for row in payload} <= {
        "buy",
        "hold",
        "no-trade",
        "reduce_risk",
    }
    assert all("model_status" in row for row in payload)
    assert all("probability_down" in row for row in payload)
    assert all("probability_neutral" in row for row in payload)
    assert all("expected_return_after_cost" in row for row in payload)
    assert all("current_price" in row for row in payload)
    assert all("predicted_price" in row for row in payload)
    assert all("predicted_price_low" in row for row in payload)
    assert all("predicted_price_high" in row for row in payload)

    impact = client.get("/articles/top-impact", params={"symbol": "GLD", "limit": 3})
    assert impact.status_code == 200
    assert len(impact.json()) <= 3
    if impact.json():
        first_article = impact.json()[0]
        assert "url" in first_article
        assert "impact_direction" in first_article
        assert "impact_explanation" in first_article
        assert "topic_plain" in first_article

    recent = client.get("/articles/recent", params={"symbol": "GLD", "limit": 10})
    assert recent.status_code == 200
    assert len(recent.json()) <= 10

    article_stats = client.get("/articles/stats", params={"symbol": "GLD"})
    assert article_stats.status_code == 200
    assert "raw_articles" in article_stats.json()

    table = client.get("/data/table", params={"table": "prices", "symbol": "GLD", "limit": 5})
    assert table.status_code == 200
    table_payload = table.json()
    assert table_payload["table"] == "prices"
    assert table_payload["returned_rows"] <= 5
    assert table_payload["rows"]

    quality = client.get("/model/quality", params={"symbol": "GLD"})
    assert quality.status_code == 200
    assert quality.json()["symbol"] == "GLD"
    assert quality.json()["horizons"]

    provenance = client.get("/data/provenance")
    assert provenance.status_code == 200
    assert provenance.json()["sources"]

    explainability = client.get("/model/explainability", params={"symbol": "GLD"})
    assert explainability.status_code == 200
    assert explainability.json()["metric_definitions"]

    readiness = client.get("/model/readiness", params={"symbol": "GLD"})
    assert readiness.status_code == 200
    assert readiness.json()["issues"]

    backtest = client.post("/backtest/run", json={"symbol": "GLD", "confidence_threshold": 0.55})
    assert backtest.status_code == 200
    assert "sharpe" in backtest.json()["metrics"]
    assert backtest.json()["evaluation"]["out_of_sample_only"] is True

    silver = client.get("/predict/latest", params={"symbol": "SLV"})
    assert silver.status_code == 422
