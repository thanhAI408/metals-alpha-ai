from __future__ import annotations

import argparse
import json
from dataclasses import asdict, is_dataclass
from typing import Any

from pydantic import BaseModel

from metals_alpha_ai.schemas import BacktestAssumptions
from metals_alpha_ai.services.orchestrator import PipelineService
from metals_alpha_ai.settings import get_settings
from metals_alpha_ai.storage.duckdb_store import DuckDBStore


def main() -> None:
    parser = argparse.ArgumentParser(prog="metals-alpha", description="Gold-first alpha MVP CLI")
    subcommands = parser.add_subparsers(dest="command", required=True)

    ingest = subcommands.add_parser("ingest")
    ingest.add_argument(
        "--live", action="store_true", help="Attempt live providers before fallback"
    )
    ingest.add_argument("--fallback", action="store_true", help="Use the local fallback dataset")

    subcommands.add_parser("train")
    subcommands.add_parser("predict")

    backtest = subcommands.add_parser("backtest")
    backtest.add_argument("--confidence-threshold", type=float, default=0.60)

    args = parser.parse_args()
    settings = get_settings()
    service = PipelineService(settings, DuckDBStore(settings))

    if args.command == "ingest":
        result = service.run_ingest(live=bool(args.live and not args.fallback))
    elif args.command == "train":
        result = service.train()
    elif args.command == "predict":
        result = service.latest_predictions()
    elif args.command == "backtest":
        result = service.backtest(
            BacktestAssumptions(confidence_threshold=args.confidence_threshold)
        )
    else:  # pragma: no cover - argparse prevents this
        parser.error("unknown command")
    print(json.dumps(_jsonable(result), indent=2, default=str))


def _jsonable(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if is_dataclass(value):
        return asdict(value)
    return value


if __name__ == "__main__":
    main()
