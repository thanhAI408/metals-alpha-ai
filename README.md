# Gold Alpha AI

`metals-alpha-ai` is a gold-only research MVP. It ingests market, macro, news, and event data; predicts GLD return and price ranges for the next `1d`, `3d`, and `5d`; explains the signal drivers; and backtests only on a chronological out-of-sample test window.

`GLD` is the only prediction and trading target. `GC=F` is retained only as a related gold-market feature. The project does not predict silver.

## One-Command Startup

With Docker:

```powershell
docker compose up --build
```

Then open:

- API: <http://localhost:8000/health>
- Dashboard: <http://localhost:8501>

Local Python 3.12:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
python -m pip install -e ".[dev]"
python scripts\generate_fallback_data.py
python scripts\dev.py
```

For debugging in separate terminals:

```powershell
# Terminal 1: API
.\.venv\Scripts\Activate.ps1
python -m uvicorn apps.backend.main:app --host 127.0.0.1 --port 8000 --reload

# Terminal 2: dashboard
.\.venv\Scripts\Activate.ps1
python -m streamlit run apps/dashboard/Home.py --server.address 127.0.0.1 --server.port 8501
```

Local URLs:

- API health: <http://127.0.0.1:8000/health>
- API docs: <http://127.0.0.1:8000/docs>
- Streamlit dashboard: <http://127.0.0.1:8501>

If `make` is installed:

```powershell
make setup
make dev
```

## File Tree

```text
metals-alpha-ai/
  apps/
    backend/main.py              # FastAPI app entrypoint
    dashboard/Home.py            # Streamlit gold-first dashboard
  packages/metals_alpha_ai/
    api/                         # FastAPI routes and app factory
    backtesting/                 # backtest engine and metrics
    connectors/                  # yfinance, FRED, RSS, paid-news adapters, fallback
    features/                    # price, macro, article windows, labels, feature store
    modeling/                    # calibrated classifiers, regressors, explanations, TFT adapter
    nlp/                         # embeddings, FinBERT adapter, dedupe, teacher interface
    services/                    # pipeline orchestrator
    storage/                     # DuckDB + Parquet storage
    cli.py
    schemas.py
    settings.py
  data/fallback/sample_dataset.json
  scripts/
    dev.py
    generate_fallback_data.py
  tests/
  Dockerfile
  docker-compose.yml
  Makefile
  .env.example
  TODO.md
```

## Pipeline

1. Ingest prices for `GLD` and `GC=F`.
2. Ingest FRED macro series: `DGS10`, `DFII10`, `T10YIE`, `VIXCLS`, `DTWEXBGS`.
3. Ingest Reuters RSS plus pluggable providers for NewsAPI, GDELT, and EventRegistry.
4. Fall back to `data/fallback/sample_dataset.json` when paid APIs or network access are unavailable.
5. Normalize timestamps to UTC while preserving `source_timezone`.
6. Deduplicate articles by URL, title similarity, and embedding similarity.
7. Classify gold relevance and target labels:
   `bullish_gold`, `bearish_gold`, `neutral_gold`.
8. Assign driver tags:
   `usd_real_yield`, `inflation`, `central_bank`, `etf_flow`, `geopolitics`,
   `supply_demand`, `industrial_demand`, `technical_liquidity`, `risk_sentiment`.
9. Aggregate article features into `30m`, `4h`, and `1d` windows.
10. Use recent top-impact articles only for current signal explanations. The default
    lookback is `METALS_NEWS_IMPACT_LOOKBACK_DAYS=14`, so stale fallback news is not
    attached to today's signal.
11. Build a tabular feature store and labels for next `1d`, `3d`, and `5d` returns.
12. Train a calibrated classifier for direction and regressor for expected return magnitude per horizon.
13. Convert expected GLD returns into predicted GLD prices and an 80% empirical interval.
14. Explain the signal with local feature contributions and top impact articles.
15. Generate `buy`, `hold`, `no-trade`, or `reduce_risk` recommendations.
16. Backtest GLD only on the untouched test split with fees, spread, slippage, latency, and event no-trade windows.

## Gold Signal Training

The gold signal pipeline predicts next `1d`, `3d`, and `5d` direction from hybrid features:
price returns, realized volatility, ATR, moving averages, RSI, FRED macro variables,
gold-impact article aggregates, news volume, source diversity, topic novelty, and
CPI/NFP/FOMC proximity flags.

Training uses a calibrated logistic-regression baseline and a time-validation
model selection step for the production classifier. LightGBM is used when
installed; otherwise the candidate pool includes sklearn histogram boosting,
random forest, extra trees, shallow gradient boosting, and logistic regression.
The selected model keeps raw class decisions separate from calibrated
probabilities, so confidence is calibrated without collapsing directional
predictions. An optional expected-return regressor is trained for the cost-buffer
rule.

Feature engineering includes cross-market context from gold futures,
multi-window momentum, volatility regime, ATR, RSI, drawdown,
volume z-score, macro variables, article-impact aggregates, and event proximity.
Train/validation/test splits are chronological and use an embargo gap equal to
the prediction horizon to reduce label overlap around split boundaries.
Live ingest defaults to `METALS_LIVE_LOOKBACK_DAYS=7300` so the model can learn
from roughly 20 years of daily price/macro regimes when the data providers
support that range.

Each run saves versioned artifacts under `data/models/gld/<version>/<horizon>/`:

- `model.joblib`
- `metadata.json`
- `metrics.json`
- `confusion_matrix.json`
- `threshold_analysis.json`
- `feature_importance.json`

The signal decision function is available as:

```python
from metals_alpha_ai.modeling import generate_signal
```

It returns `action`, `confidence`, `horizon`, `expected_return`, and `top_reasons`.
The action space is `buy`, `hold`, `no_trade`, and `reduce_risk`; it will not return
`buy` unless expected return clears the configured cost buffer, and it suppresses
trades around major CPI/NFP/FOMC event windows.

Production-minded signal guardrails are enabled by default. A model cannot issue
`buy` if the quality gate fails minimum out-of-sample criteria:

- `METALS_MIN_TRAINING_ROWS=750`
- `METALS_MIN_TEST_ROWS=120`
- `METALS_MIN_TEST_BALANCED_ACCURACY=0.40`
- `METALS_MIN_TEST_MACRO_F1=0.25`
- `METALS_MIN_TEST_RETURN_SKILL=0.01` (must beat a zero-return forecast)
- `METALS_MIN_TEST_INTERVAL_COVERAGE=0.60`

When the gate blocks a signal, `/predict/latest` returns `model_status="blocked"`
and `model_warnings` explaining the failed criteria. This intentionally favors
`no-trade` over optimistic weak signals.

## CLI

```powershell
python -m metals_alpha_ai.cli ingest --fallback
python -m metals_alpha_ai.cli train
python -m metals_alpha_ai.cli predict
python -m metals_alpha_ai.cli backtest --confidence-threshold 0.60
```

## How To Read The Dashboard

Use the dashboard as a decision-support terminal, not an auto-trading bot:

- `Tổng quan vàng`: current recommendation, horizon probabilities, top bullish
  and bearish articles, driver decomposition, and freshness checks.
- `Giải thích tín hiệu`: plain-language decision rules, quality-gate status,
  feature explanations, feature importance, and metric definitions.
- `Dữ liệu & sức khỏe`: data provenance, row counts, latest timestamps, raw
  warehouse browser, model quality, and event timeline.

The headline signal includes the latest GLD close, predicted GLD close, and an
80% empirical price interval derived from validation residuals. GLD is an ETF
proxy for gold exposure; this output is not a prediction of SJC or another local
physical-gold price.

Important interpretation rules:

- `không giao dịch` is an intentional output when edge is weak or model quality
  is below threshold.
- `confidence` is calibrated model probability, not a win guarantee.
- `balanced_accuracy` and `macro_f1` matter more than vanity accuracy because
  they reveal whether the model is ignoring bearish or neutral cases.
- `/data/provenance` explains where every major data table came from and how it
  was transformed before training.
- `/model/readiness` explains whether the system is strong enough for practical
  use. It checks sample size, news depth, event-calendar freshness, and
  out-of-sample quality gates.
- Backtest reports are restricted to rows explicitly marked as the untouched
  chronological test split. In-sample predictions are rejected.

To make the system materially stronger, improve these in order:

1. Keep `METALS_LIVE_LOOKBACK_DAYS=7300` or higher where data providers support it.
2. Increase real news coverage and avoid fallback-only news.
3. Add a real economic calendar provider for CPI, NFP, and FOMC.
4. Run paper trading and keep the quality gate enabled until forward results are stable.

Gold impact classifier:

```powershell
python -m metals_alpha.nlp.gold_impact_classifier.predict --text "China expands gold reserves again"
```

For batch inference, provide a CSV with a `text` column and optional `article_id`,
`published_at`, `source`, and `url` columns:

```powershell
python -m metals_alpha.nlp.gold_impact_classifier.predict --input-csv headlines.csv --output-parquet data/processed/gold_impact.parquet
```

The classifier uses `ProsusAI/finbert` as the baseline sentiment model when the
optional NLP dependencies are installed, then applies gold-specific macro rules.
Generic positive sentiment does not automatically become `bullish_gold`; drivers
such as stronger USD, higher real yields, ETF flows, central bank buying, and
geopolitical escalation are interpreted through a gold lens. Output Parquet rows
use a normalized schema with `label`, `confidence`, `main_driver`,
`secondary_driver`, sentiment fields, rule evidence, and classifier metadata.

## API

- `GET /health`
- `POST /ingest/run?live=false`
- `POST /train/run?symbol=GLD`
- `GET /predict/latest?symbol=GLD`
- `GET /predict/history?symbol=GLD`
- `GET /articles/top-impact?symbol=GLD&limit=10&lookback_days=14`
- `GET /explanations/latest?symbol=GLD`
- `GET /data/health`
- `GET /data/provenance`
- `GET /data/table?table=prices&symbol=GLD&limit=10`
- `GET /model/quality?symbol=GLD`
- `GET /model/explainability?symbol=GLD`
- `GET /model/readiness?symbol=GLD`
- `GET /events/timeline?limit=50`
- `POST /backtest/run`
- `GET /backtest/report?symbol=GLD`

Sample PowerShell API calls:

```powershell
# Health and data freshness
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/data/health
Invoke-RestMethod http://127.0.0.1:8000/data/provenance
Invoke-RestMethod "http://127.0.0.1:8000/events/timeline?limit=20"

# Build fallback dataset tables, train GLD, and request latest gold signals
Invoke-RestMethod -Method Post "http://127.0.0.1:8000/ingest/run?live=false"
Invoke-RestMethod -Method Post "http://127.0.0.1:8000/train/run?symbol=GLD"
Invoke-RestMethod "http://127.0.0.1:8000/predict/latest?symbol=GLD"

# Inspect raw warehouse tables directly
Invoke-RestMethod "http://127.0.0.1:8000/data/table?table=prices&symbol=GLD&limit=10"
Invoke-RestMethod "http://127.0.0.1:8000/data/table?table=articles&limit=10"
Invoke-RestMethod "http://127.0.0.1:8000/model/quality?symbol=GLD"
Invoke-RestMethod "http://127.0.0.1:8000/model/explainability?symbol=GLD"
Invoke-RestMethod "http://127.0.0.1:8000/model/readiness?symbol=GLD"

# Explain the current GLD signal and inspect high-impact articles
Invoke-RestMethod "http://127.0.0.1:8000/explanations/latest?symbol=GLD"
Invoke-RestMethod "http://127.0.0.1:8000/articles/top-impact?symbol=GLD&limit=10&lookback_days=14"

# Run a GLD long/flat backtest with explicit trading friction
$body = @{
  symbol = "GLD"
  confidence_threshold = 0.60
  fee_bps = 1.0
  spread_bps = 2.0
  slippage_bps = 2.0
  signal_latency_bars = 1
  mode = "long_flat"
} | ConvertTo-Json

Invoke-RestMethod `
  -Method Post `
  -ContentType "application/json" `
  -Body $body `
  "http://127.0.0.1:8000/backtest/run"

# Fetch the default backtest report
Invoke-RestMethod "http://127.0.0.1:8000/backtest/report?symbol=GLD"
```

## Optional Production Extras

The default install keeps the app runnable with the local fallback dataset and sklearn models. Install optional extras for heavier production components:

```powershell
python -m pip install -e ".[dev,nlp,modeling]"
```

- `sentence-transformers`: relevance embeddings
- `transformers` / FinBERT: baseline financial sentiment classifier
- `lightgbm`: primary tabular production model
- `shap`: tabular model explanations
- `neuralforecast`: TFT challenger model
- `vectorbt`: advanced backtest reporting

## Tests

```powershell
python -m pytest
```

Coverage includes fallback ingestion, article dedupe, feature engineering, labels, model training, API routes, and backtesting through the API.

## Notes

This is not investment advice and does not execute trades. Treat the output as research infrastructure until live data quality, model monitoring, risk controls, and paper-trading validation are complete.
