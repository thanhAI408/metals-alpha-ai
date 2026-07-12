from __future__ import annotations

import pandas as pd
from metals_alpha_ai.modeling.evaluation import temporal_train_validation_test_split


def test_temporal_split_applies_embargo_rows() -> None:
    frame = pd.DataFrame(
        {
            "timestamp": pd.date_range("2025-01-01", periods=20, tz="UTC"),
            "value": range(20),
        }
    )

    splits = temporal_train_validation_test_split(
        frame,
        train_fraction=0.60,
        validation_fraction=0.20,
        embargo_rows=2,
    )

    assert int(splits["train"]["value"].iloc[-1]) == 9
    assert int(splits["validation"]["value"].iloc[0]) == 12
    assert int(splits["validation"]["value"].iloc[-1]) == 13
    assert int(splits["test"]["value"].iloc[0]) == 16
