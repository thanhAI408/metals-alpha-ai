# Production Hardening TODO

1. Replace prototype yfinance/FRED pulls with scheduled, audited ingestion jobs and immutable raw landing tables.
2. Add licensed real-time news feeds, full-text article storage, robots/legal review, and provider-level retry/backoff budgets.
3. Promote the teacher-labeling interface to an LLM-assisted review queue with analyst overrides and label-quality tracking.
4. Add walk-forward retraining, purged cross-validation, probability-calibration drift checks, and model registry metadata.
5. Replace the TFT placeholder adapter with a fully trained NeuralForecast pipeline and benchmark it against tabular models.
6. Add vectorbt-backed portfolio reports when the optional modeling extra is installed, including per-trade attribution.
7. Add exchange holiday calendars, release-specific macro event calendars, and event-surprise ingestion.
8. Add position sizing, risk limits, drawdown kill-switches, and broker/execution integration only after paper trading.
9. Add auth, rate limits, audit logs, and signed prediction payloads before exposing the API outside a trusted network.
10. Add CI gates for pytest, ruff, mypy, Docker build, and minimum backtest/report schema snapshots.
