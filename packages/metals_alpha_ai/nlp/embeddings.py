from __future__ import annotations

import hashlib

import numpy as np


class EmbeddingModel:
    """Sentence-transformers adapter with a deterministic hashing fallback."""

    def __init__(
        self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", dim: int = 384
    ) -> None:
        self.model_name = model_name
        self.dim = dim
        self._model: object | None = None

    def _load(self) -> object | None:
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        except Exception:  # noqa: BLE001 - fallback is intentional for offline MVP mode
            self._model = None
        return self._model

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dim), dtype=float)
        model = self._load()
        if model is not None:
            vectors = model.encode(texts, normalize_embeddings=True)
            return np.asarray(vectors, dtype=float)
        return np.vstack([self._hash_embedding(text) for text in texts])

    def _hash_embedding(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dim, dtype=float)
        for token in text.lower().split():
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign
        norm = np.linalg.norm(vector)
        return vector / norm if norm else vector


def cosine_similarity_matrix(vectors: np.ndarray) -> np.ndarray:
    if vectors.size == 0:
        return np.empty((0, 0), dtype=float)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    safe = np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms != 0)
    return safe @ safe.T
