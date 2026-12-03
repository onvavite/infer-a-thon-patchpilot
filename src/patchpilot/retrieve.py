"""Stage 2 (retrieve) + Stage 3 (rerank).

Collects runbook markdown files and repo code chunks, embeds them, does a
vector-store top-k, then reranks with the cross-encoder/heuristic.
"""

from __future__ import annotations

import logging
from pathlib import Path

from .embeddings import Embedder, get_embedder
from .models import Incident, SearchHit
from .reranker import Reranker, get_reranker
from .store import VectorStore

log = logging.getLogger("patchpilot.retrieve")

_CODE_EXTS = {".py", ".ts", ".js", ".go", ".rs", ".java", ".rb"}
_SKIP_DIRS = {".git", ".venv", "__pycache__", "node_modules", ".pytest_cache", "out"}
_CHUNK_LINES = 80


def collect_runbooks(incident: Incident, extra_dirs: list[Path] | None = None) -> list[Path]:
    """Runbook markdown files: the incident's own plus any runbooks/ dirs."""
    paths: list[Path] = []
    if incident.runbook_path.exists():
        paths.append(incident.runbook_path)
    for d in extra_dirs or []:
        if d.is_dir():
            paths.extend(sorted(d.rglob("*.md")))
    return paths


def iter_code_chunks(repo_dir: Path) -> list[tuple[str, str]]:
    """Yield (repo-relative path, chunk text) for source files."""
    chunks: list[tuple[str, str]] = []
    for path in sorted(repo_dir.rglob("*")):
        if not path.is_file() or path.suffix not in _CODE_EXTS:
            continue
        if any(part in _SKIP_DIRS for part in path.parts):
            continue
        rel = path.relative_to(repo_dir).as_posix()
        try:
            text = path.read_text(errors="replace")
        except OSError:
            continue
        lines = text.splitlines()
        for start in range(0, len(lines), _CHUNK_LINES):
            chunk = "\n".join(lines[start : start + _CHUNK_LINES])
            chunks.append((f"{rel}#{start}", chunk))
    return chunks


def _doc_id(kind: str, path: str) -> str:
    return f"{kind}:{path}"


def retrieve(
    incident: Incident,
    repo_dir: Path,
    *,
    embedder: Embedder | None = None,
    reranker: Reranker | None = None,
    top_k: int = 5,
    rerank_pool: int = 12,
    runbook_dirs: list[Path] | None = None,
) -> list[SearchHit]:
    """Embed runbooks + code, vector-search, then rerank. Returns top hits."""
    if embedder is None or reranker is None:
        from .config import Settings

        settings = Settings.from_env()
        embedder = embedder or get_embedder(settings)[0]
        reranker = reranker or get_reranker(settings)[0]

    # --- index ---
    store = VectorStore()
    doc_meta: dict[str, tuple[str, str, str]] = {}  # doc_id -> (kind, path, text)

    entries: list[tuple[str, str, str, str]] = []  # doc_id, kind, path, text
    for rb in collect_runbooks(incident, runbook_dirs):
        try:
            text = rb.read_text(errors="replace")
        except OSError:
            continue
        entries.append((_doc_id("runbook", str(rb)), "runbook", str(rb), text))
    for chunk_id, chunk in iter_code_chunks(repo_dir):
        entries.append((_doc_id("code", chunk_id), "code", chunk_id, chunk))

    if entries:
        texts = [e[3] for e in entries]
        vecs = embedder.embed(texts)
        ids = [e[0] for e in entries]
        metas = [{"kind": e[1], "path": e[2]} for e in entries]
        store.add(ids, metas, vecs)
        for e in entries:
            doc_meta[e[0]] = (e[1], e[2], e[3])

    # --- vector search ---
    query_vec = embedder.embed_query(incident.describe())
    raw = store.search(query_vec, min(rerank_pool, len(entries)))

    # --- rerank ---
    candidates = [doc_meta[doc_id][2] for doc_id, _, _ in raw]
    rerank_scores = reranker.rerank(incident.describe(), candidates) if raw else []

    hits: list[SearchHit] = []
    for i, (doc_id, _meta, vec_score) in enumerate(raw):
        kind, path, text = doc_meta[doc_id]
        hits.append(
            SearchHit(
                doc_id=doc_id,
                kind=kind,
                path=path,
                text=text,
                score=vec_score,
                rerank_score=rerank_scores[i] if i < len(rerank_scores) else 0.0,
            )
        )
    hits.sort(key=lambda h: h.rerank_score, reverse=True)
    return hits[:top_k]
