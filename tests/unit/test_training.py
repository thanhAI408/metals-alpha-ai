from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from metals_alpha_ai.modeling.predict import predict_latest_signals
from metals_alpha_ai.modeling.signals import generate_signal
from metals_alpha_ai.modeling.training import load_bundles
from metals_alpha_ai.services.orchestrator import PipelineService


def test_training_creates_calibrated_horizon_artifacts(service: PipelineService) -> None:
    service.run_ingest(live=False)
    result = service.train(symbol="GLD")

    assert result.symbol == "GLD"
    assert set(result.horizons) == {"1d", "3d", "5d"}
    assert result.feature_count > 0
    assert result.artifact_version
    assert result.artifact_dir and Path(result.artifact_dir).exists()
    for model_path in result.model_paths.values():
        assert Path(model_path).exists()
    for horizon, metadata_path in result.metadata_paths.items():
        horizon_dir = Path(metadata_path).parent
        metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
        metrics = json.loads((horizon_dir / "metrics.json").read_text(encoding="utf-8"))
        threshold = json.loads(
            (horizon_dir / "threshold_analysis.json").read_text(encoding="utf-8")
        )
        confusion = json.loads((horizon_dir / "confusion_matrix.json").read_text(encoding="utf-8"))
        feature_importance = json.loads(
            (horizon_dir / "feature_importance.json").read_text(encoding="utf-8")
        )

        assert metadata["horizon"] == horizon
        assert metadata["baseline_family"] == "logistic_regression"
        assert "walk_forward" in metrics
        assert "baseline_logistic_regression" in metrics
        assert threshold
        assert confusion["labels"] == [-1, 0, 1]
        assert feature_importance


def test_generate_signal_respects_no_trade_event_zone(service: PipelineService) -> None:
    service.run_ingest(live=False)
    service.train(symbol="GLD")
    bundles = load_bundles(service.settings, symbol="GLD")
    feature_store = service.store.read_table("feature_store")
    row = feature_store.loc[feature_store["symbol"] == "GLD"].tail(1).copy()
    row["event_major_within_24h"] = 1

    signal = generate_signal(row, bundles["1d"], service.settings)

    assert signal.action == "no_trade"
    assert signal.horizon == "1d"
    assert signal.top_reasons


def test_model_predict_sanitizes_infinite_features(service: PipelineService) -> None:
    service.run_ingest(live=False)
    service.train(symbol="GLD")
    bundles = load_bundles(service.settings, symbol="GLD")
    feature_store = service.store.read_table("feature_store")
    row = feature_store.loc[feature_store["symbol"] == "GLD"].tail(1).copy()
    row["return_1d"] = float("inf")

    prediction = bundles["1d"].predict_frame(row)

    assert not prediction.empty
    assert prediction["expected_return"].notna().all()
    assert prediction["predicted_price"].notna().all()
    assert prediction["predicted_price_low"].le(prediction["predicted_price_high"]).all()
    assert {"pre_test", "test", "post_test"} & set(prediction["evaluation_split"])


def test_model_quality_gate_blocks_buy(test_settings) -> None:
    feature_store = pd.DataFrame(
        [
            {
                "timestamp": "2026-07-07T04:00:00Z",
                "symbol": "GLD",
                "close": 100.0,
            }
        ]
    )
    bundle = _StubBundle()

    signals = predict_latest_signals(feature_store, {"5d": bundle}, test_settings, symbol="GLD")

    assert signals[0].recommendation == "no-trade"
    assert signals[0].model_status == "blocked"
    assert signals[0].model_warnings


class _StubBundle:
    symbol = "GLD"
    horizon = "5d"
    classifier_family = "stub"
    split_metrics = {
        "train": {"rows": 100},
        "test": {
            "metadata": {"rows": 20},
            "metrics": {"balanced_accuracy": 0.33, "macro_f1": 0.12},
        },
    }

    def predict_frame(self, features: pd.DataFrame) -> pd.DataFrame:
        output = features[["timestamp", "symbol"]].copy()
        output["horizon"] = self.horizon
        output["probability_up"] = 0.90
        output["probability_down"] = 0.05
        output["probability_neutral"] = 0.05
        output["expected_return"] = 0.02
        output["confidence"] = 0.90
        return output
