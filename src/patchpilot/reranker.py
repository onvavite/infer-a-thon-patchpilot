"""Candidate reranking behind a single interface.

Primary: SIE ``score`` (cross-encoder) via sie-sdk.
Fallback: lexical overlap heuristic — deterministic, no network.
"""

from __future__ import annotations

import logging
import math
import re
from typing import Protocol

from .config import Settings
from .sie import sie_available

log = logging.getLogger("patchpilot.reranker")

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


class Reranker(Protocol):
    def rerank(self, query: str, candidates: list[str]) -> list[float]: ...


class LexicalReranker:
    """BM25-lite scoring: token overlap with length normalization."""

    def rerank(self, query: str, candidates: list[str]) -> list[float]:
        q_tokens = _tokens(query)
        if not q_tokens:
            return [0.0] * len(candidates)
        scores: list[float] = []
        for cand in candidates:
            c_tokens = _tokens(cand)
            if not c_tokens:
                scores.append(0.0)
                continue
            overlap = sum(min(q_tokens.count(t), c_tokens.count(t)) for t in set(q_tokens))
            # reward coverage of distinct query terms, penalize very long docs mildly
            coverage = len({t for t in q_tokens if t in c_tokens}) / len(set(q_tokens))
            length_penalty = 1.0 / math.sqrt(1.0 + len(c_tokens) / 200.0)
            scores.append(overlap * coverage * length_penalty)
        return scores


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class SIERerankerImpl:
    """SIE ``score`` via sie-sdk SIEClient."""

    def __init__(self, settings: Settings) -> None:
        from sie_sdk import Item, SIEClient  # lazy

        self._client = SIEClient(settings.sie_url, timeout_s=max(settings.sie_timeout_s * 30, 30.0))
        self._model = settings.sie_rerank_model
        self._Item = Item

    def rerank(self, query: str, candidates: list[str]) -> list[float]:
        if not candidates:
            return []
        result = self._client.score(
            self._model,
            self._Item(text=query),
            [self._Item(text=c) for c in candidates],
        )
        raw = (
            result.get("scores", []) if isinstance(result, dict) else getattr(result, "scores", [])
        )
        scores = [0.0] * len(candidates)
        for entry in raw:
            item_id = entry.get("item_id")
            if isinstance(item_id, str) and item_id.isdigit():
                idx = int(item_id)
                if 0 <= idx < len(candidates):
                    scores[idx] = float(entry.get("score", 0.0))
        return scores


def get_reranker(settings: Settings) -> tuple[Reranker, str]:
    if sie_available(settings):
        try:
            return SIERerankerImpl(settings), "sie"
        except Exception as exc:  # noqa: BLE001
            log.warning("SIE reranker init failed (%s)", exc)
    else:
        log.warning("SIE unavailable, using local fallback")
    return LexicalReranker(), "fallback"
