from __future__ import annotations

import re

from metals_alpha_ai.utils.text import stable_hash

_URL_PATTERN = re.compile(r"https?://\S+")
_SPACE_PATTERN = re.compile(r"\s+")


def normalize_headline(text: str) -> str:
    cleaned = _URL_PATTERN.sub(" ", text)
    cleaned = cleaned.replace("\u2019", "'").replace("\u2013", "-").replace("\u2014", "-")
    return _SPACE_PATTERN.sub(" ", cleaned).strip()


def normalize_for_rules(text: str) -> str:
    return normalize_headline(text).lower()


def article_id_for_text(text: str) -> str:
    return stable_hash(normalize_headline(text), prefix="gold_")
