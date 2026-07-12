from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from metals_alpha_ai.nlp.gold_impact_classifier.classifier import GoldImpactClassifier
from metals_alpha_ai.nlp.gold_impact_classifier.storage import save_predictions_parquet


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify gold impact for headlines/articles")
    parser.add_argument("--text", help="Single headline or article text")
    parser.add_argument("--article-id", help="Optional article id for --text")
    parser.add_argument("--source", help="Optional source for --text")
    parser.add_argument("--input-csv", type=Path, help="CSV with text/article metadata columns")
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--output-parquet", type=Path)
    args = parser.parse_args()

    classifier = GoldImpactClassifier()
    if args.text:
        records = [
            classifier.classify_text(args.text, article_id=args.article_id, source=args.source)
        ]
    elif args.input_csv:
        frame = pd.read_csv(args.input_csv)
        records = classifier.classify_batch(_records_from_frame(frame, args.text_column))
    else:
        parser.error("Provide --text or --input-csv")

    if args.output_parquet:
        save_predictions_parquet(records, args.output_parquet)

    payload: Any = [record.model_dump(mode="json") for record in records]
    if args.text:
        payload = payload[0]
    print(json.dumps(payload, indent=2))


def _records_from_frame(frame: pd.DataFrame, text_column: str) -> list[dict[str, object]]:
    records = []
    for row in frame.to_dict("records"):
        records.append(
            {
                "text": row[text_column],
                "article_id": row.get("article_id"),
                "published_at": row.get("published_at"),
                "source": row.get("source"),
                "url": row.get("url"),
            }
        )
    return records


if __name__ == "__main__":
    main()
