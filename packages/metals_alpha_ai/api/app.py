from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from metals_alpha_ai.api.routes import build_router
from metals_alpha_ai.services.orchestrator import PipelineService
from metals_alpha_ai.settings import Settings, get_settings
from metals_alpha_ai.storage.duckdb_store import DuckDBStore


def create_app(settings: Settings | None = None) -> FastAPI:
    active_settings = settings or get_settings()
    service = PipelineService(active_settings, DuckDBStore(active_settings))
    app = FastAPI(title="Gold Alpha AI", version="0.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.service = service
    app.include_router(build_router(service))
    return app
