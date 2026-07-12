from __future__ import annotations

import pandas as pd


class TFTChallenger:
    """Thin NeuralForecast TFT challenger adapter.

    The MVP keeps this optional because GPU/runtime availability and package weight
    should not block the gold-first tabular production path.
    """

    def __init__(self, horizon: int = 5) -> None:
        self.horizon = horizon
        self.model: object | None = None

    @property
    def available(self) -> bool:
        try:
            import neuralforecast  # noqa: F401

            return True
        except Exception:  # noqa: BLE001
            return False

    def fit(self, frame: pd.DataFrame) -> None:
        if not self.available:
            raise RuntimeError(
                "NeuralForecast is not installed. Install metals-alpha-ai[modeling]."
            )
        if frame.empty:
            raise ValueError("Cannot fit TFT challenger on an empty frame")
        # Production TODO: map tabular features to NeuralForecast ds/unique_id/y/exogenous schema.
        self.model = {"status": "configured", "rows": len(frame), "horizon": self.horizon}
