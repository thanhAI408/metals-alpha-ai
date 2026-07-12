from __future__ import annotations

import hashlib
import re
from difflib import SequenceMatcher

_WHITESPACE = re.compile(r"\s+")
_PUNCT = re.compile(r"[^a-z0-9\s]")


def normalize_text(value: str) -> str:
    lowered = value.lower().strip()
    cleaned = _PUNCT.sub(" ", lowered)
    return _WHITESPACE.sub(" ", cleaned).strip()


def stable_hash(value: str, prefix: str = "") -> str:
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]
    return f"{prefix}{digest}" if prefix else digest


def title_similarity(left: str, right: str) -> float:
    return SequenceMatcher(a=normalize_text(left), b=normalize_text(right)).ratio()
