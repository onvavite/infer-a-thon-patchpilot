"""Tiny numpy in-memory vector store (cosine similarity)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class VectorStore:
    ids: list[str] = field(default_factory=list)
    metas: list[dict] = field(default_factory=list)
    matrix: np.ndarray | None = None

    def add(self, ids: list[str], metas: list[dict], vectors: np.ndarray) -> None:
        if not ids:
            return
        self.ids.extend(ids)
        self.metas.extend(metas)
        self.matrix = vectors if self.matrix is None else np.vstack([self.matrix, vectors])

    def search(self, query_vec: np.ndarray, top_k: int) -> list[tuple[str, dict, float]]:
        if self.matrix is None or self.matrix.size == 0:
            return []
        q = query_vec / (np.linalg.norm(query_vec) + 1e-12)
        m = self.matrix / (np.linalg.norm(self.matrix, axis=1, keepdims=True) + 1e-12)
        scores = m @ q
        order = np.argsort(-scores)[:top_k]
        return [(self.ids[i], self.metas[i], float(scores[i])) for i in order]
