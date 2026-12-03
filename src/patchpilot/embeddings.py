"""Text embedding behind a single interface.

Primary: SIE ``encode`` via ``sie-langchain``'s ``SIEEmbeddings``.
Fallback (SIE unreachable): ``sentence-transformers``
``all-MiniLM-L6-v2`` when installed, else a deterministic hash embedder so
the whole pipeline still runs with zero network and zero models.
"""

from __future__ import annotations

import hashlib
import logging
import re
from typing import Protocol

import numpy as np

from .config import Settings
from .sie import sie_available

log = logging.getLogger("patchpilot.embeddings")

_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_HASH_DIM = 512


class Embedder(Protocol):
    """Minimal embedding interface used by retrieve/rerank."""

    @property
    def dim(self) -> int: ...

    def embed(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


class HashEmbedder:
    """Deterministic token-hashing embedder (no model, no network).

    Used as the last-resort fallback when neither SIE nor
    sentence-transformers is available — keeps tests hermetic.
    """

    dim = _HASH_DIM

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._one(t) for t in texts]) if texts else np.zeros((0, self.dim))

    def embed_query(self, text: str) -> np.ndarray:
        return self._one(text)

    @staticmethod
    def _one(text: str) -> np.ndarray:
        vec = np.zeros(_HASH_DIM, dtype=np.float32)
        for tok in _TOKEN_RE.findall(text.lower()):
            h = hashlib.blake2b(tok.encode(), digest_size=4).digest()
            idx = int.from_bytes(h, "little") % _HASH_DIM
            sign = 1.0 if h[0] % 2 == 0 else -1.0
            vec[idx] += sign
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm else vec


class SentenceTransformerEmbedder:
    """Local fallback using sentence-transformers all-MiniLM-L6-v2."""

    def __init__(self, model_name: str) -> None:
        from sentence_transformers import SentenceTransformer  # lazy: heavy dep

        self._model = SentenceTransformer(model_name)
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.asarray(self._model.encode(texts, normalize_embeddings=True), dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        vec = self._model.encode([text], normalize_embeddings=True)[0]
        return np.asarray(vec, dtype=np.float32)


class SIEEmbedder:
    """SIE ``encode`` via sie-langchain SIEEmbeddings."""

    def __init__(self, settings: Settings) -> None:
        from sie_langchain import SIEEmbeddings  # lazy: pulls langchain

        self._emb = SIEEmbeddings(
            base_url=settings.sie_url,
            model=settings.sie_embed_model,
            timeout_s=max(settings.sie_timeout_s * 30, 30.0),
        )
        self.dim = 1024  # bge-m3 dense dim; store grows dynamically anyway

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vecs = self._emb.embed_documents(texts)
        arr = np.asarray(vecs, dtype=np.float32)
        self.dim = arr.shape[1]
        return arr

    def embed_query(self, text: str) -> np.ndarray:
        vec = np.asarray(self._emb.embed_query(text), dtype=np.float32)
        self.dim = vec.shape[0]
        return vec


def cosine_scores(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Cosine similarity of one query vector against rows of matrix."""
    if matrix.size == 0:
        return np.zeros(0, dtype=np.float32)
    q = query / (np.linalg.norm(query) + 1e-12)
    m = matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-12)
    return m @ q


def _local_embedder(settings: Settings) -> Embedder:
    try:
        return SentenceTransformerEmbedder(settings.local_embed_model)
    except Exception as exc:  # noqa: BLE001 - any import/model failure -> hash fallback
        log.info("sentence-transformers unavailable (%s); using hash embedder", exc)
        return HashEmbedder()


def get_embedder(settings: Settings) -> tuple[Embedder, str]:
    """Return (embedder, mode). mode is 'sie' or 'fallback'."""
    if sie_available(settings):
        try:
            return SIEEmbedder(settings), "sie"
        except Exception as exc:  # noqa: BLE001
            log.warning("SIE embeddings init failed (%s); %s", exc, "falling back")
    else:
        log.warning("SIE unavailable, using local fallback")
    return _local_embedder(settings), "fallback"
