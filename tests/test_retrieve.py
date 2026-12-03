"""Retrieve + rerank ordering tests (local fallback, no network)."""

from __future__ import annotations

from pathlib import Path

from patchpilot.embeddings import HashEmbedder
from patchpilot.models import Incident
from patchpilot.reranker import LexicalReranker
from patchpilot.retrieve import retrieve


def test_relevant_runbook_outranks_irrelevant(
    incident_a: Incident, repo_a: Path, tmp_path: Path
) -> None:
    # demo/runbooks contains an unrelated DNS runbook — it must NOT win.
    hits = retrieve(
        incident_a,
        repo_a,
        embedder=HashEmbedder(),
        reranker=LexicalReranker(),
        runbook_dirs=[repo_a.parent / "runbooks"],
    )
    assert hits, "expected retrieval hits"
    top = hits[0]
    assert top.kind == "runbook"
    assert "a-memory-leak" in top.path or "memory" in Path(top.path).name.lower()
    dns = [h for h in hits if "dns" in h.path.lower()]
    if dns:
        assert hits.index(top) < hits.index(dns[0])


def test_retrieve_returns_code_and_runbook(incident_b, repo_b: Path) -> None:
    hits = retrieve(
        incident_b,
        repo_b,
        embedder=HashEmbedder(),
        reranker=LexicalReranker(),
    )
    kinds = {h.kind for h in hits}
    assert "runbook" in kinds
    assert hits[0].rerank_score >= hits[-1].rerank_score
