from __future__ import annotations

from typing import Protocol

from metals_alpha_ai.schemas import ArticleClassification


class TeacherLabeler(Protocol):
    """Interface for LLM or human-in-the-loop weak labels."""

    def label(self, article_id: str, title: str, text: str) -> ArticleClassification: ...


class NullTeacherLabeler:
    """Placeholder used until an LLM teacher is plugged in."""

    def label(self, article_id: str, title: str, text: str) -> ArticleClassification:
        del title, text
        return ArticleClassification(
            article_id=article_id,
            relevance_gold=0.0,
            label_gold="neutral_gold",
            driver_tags=[],
            sentiment_score=0.0,
        )
