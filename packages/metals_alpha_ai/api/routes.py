from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query

from metals_alpha_ai.schemas import (
    BacktestAssumptions,
    BacktestReport,
    IngestResult,
    PredictionSignal,
    TrainResult,
)
from metals_alpha_ai.services.orchestrator import PipelineService


def build_router(service: PipelineService) -> APIRouter:
    router = APIRouter()

    @router.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "service": "gold-alpha-ai"}

    @router.post("/ingest/run", response_model=IngestResult)
    def ingest_run(live: bool = Query(default=False)) -> IngestResult:
        return service.run_ingest(live=live)

    @router.post("/train/run", response_model=TrainResult)
    def train_run(symbol: Literal["GLD"] = Query(default="GLD")) -> TrainResult:
        return service.train(symbol=symbol)

    @router.get("/predict/latest", response_model=list[PredictionSignal])
    def predict_latest(symbol: Literal["GLD"] = Query(default="GLD")) -> list[PredictionSignal]:
        return service.latest_predictions(symbol=symbol)

    @router.get("/predict/history")
    def predict_history(symbol: Literal["GLD"] = Query(default="GLD")) -> list[dict[str, Any]]:
        frame = service.historical_predictions(symbol=symbol)
        return frame.to_dict("records")

    @router.get("/articles/top-impact")
    def articles_top_impact(
        symbol: Literal["GLD"] = Query(default="GLD"),
        limit: int = Query(default=10, ge=1, le=100),
        lookback_days: int | None = Query(default=None, ge=1, le=420),
    ) -> list[dict[str, Any]]:
        return service.top_impact_articles(
            symbol=symbol,
            limit=limit,
            as_of=datetime.now(UTC),
            lookback_days=lookback_days,
        )

    @router.get("/articles/recent")
    def articles_recent(
        symbol: Literal["GLD"] = Query(default="GLD"),
        limit: int = Query(default=100, ge=1, le=500),
        lookback_days: int | None = Query(default=None, ge=1, le=420),
        min_relevance: float = Query(default=0.0, ge=0.0, le=1.0),
    ) -> list[dict[str, Any]]:
        return service.recent_articles(
            symbol=symbol,
            limit=limit,
            as_of=datetime.now(UTC),
            lookback_days=lookback_days,
            min_relevance=min_relevance,
        )

    @router.get("/articles/stats")
    def articles_stats(
        symbol: Literal["GLD"] = Query(default="GLD"),
        lookback_days: int | None = Query(default=None, ge=1, le=420),
    ) -> dict[str, Any]:
        return service.article_stats(
            symbol=symbol,
            as_of=datetime.now(UTC),
            lookback_days=lookback_days,
        )

    @router.get("/explanations/latest")
    def explanations_latest(symbol: Literal["GLD"] = Query(default="GLD")) -> dict[str, Any]:
        return service.latest_explanations(symbol=symbol)

    @router.get("/data/health")
    def data_health() -> dict[str, Any]:
        return service.data_health()

    @router.get("/data/provenance")
    def data_provenance() -> dict[str, Any]:
        return service.data_provenance()

    @router.get("/data/table")
    def data_table(
        table: str = Query(default="prices"),
        limit: int = Query(default=100, ge=1, le=1000),
        symbol: Literal["GLD", "GC=F"] | None = Query(default=None),
        source: str | None = Query(default=None),
        series_id: str | None = Query(default=None),
    ) -> dict[str, Any]:
        try:
            return service.data_table(
                table=table,
                limit=limit,
                symbol=symbol,
                source=source,
                series_id=series_id,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.get("/model/quality")
    def model_quality(symbol: Literal["GLD"] = Query(default="GLD")) -> dict[str, Any]:
        return service.model_quality(symbol=symbol)

    @router.get("/model/explainability")
    def model_explainability(symbol: Literal["GLD"] = Query(default="GLD")) -> dict[str, Any]:
        return service.model_explainability(symbol=symbol)

    @router.get("/model/readiness")
    def model_readiness(symbol: Literal["GLD"] = Query(default="GLD")) -> dict[str, Any]:
        return service.model_readiness(symbol=symbol)

    @router.get("/events/timeline")
    def events_timeline(limit: int = Query(default=50, ge=1, le=200)) -> list[dict[str, Any]]:
        return service.event_timeline(limit=limit)

    @router.post("/backtest/run", response_model=BacktestReport)
    def backtest_run(assumptions: BacktestAssumptions | None = None) -> BacktestReport:
        return service.backtest(assumptions or BacktestAssumptions())

    @router.get("/backtest/report", response_model=BacktestReport)
    def backtest_report(symbol: Literal["GLD"] = Query(default="GLD")) -> BacktestReport:
        return service.backtest(BacktestAssumptions(symbol=symbol))

    return router
