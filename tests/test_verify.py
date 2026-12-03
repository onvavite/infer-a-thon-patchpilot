"""Verify stage: scratch copy + pytest loop with MockLLM."""

from __future__ import annotations

from pathlib import Path

from patchpilot.embeddings import HashEmbedder
from patchpilot.llm import MockLLM
from patchpilot.models import Incident, TriageResult
from patchpilot.reranker import LexicalReranker
from patchpilot.retrieve import retrieve
from patchpilot.verify import run_pytest, verify


def _ctx_hits(incident: Incident, repo: Path):
    return retrieve(incident, repo, embedder=HashEmbedder(), reranker=LexicalReranker())


def test_verify_memory_leak(repo_a: Path, incident_a: Incident, tmp_path: Path) -> None:
    hits = _ctx_hits(incident_a, repo_a)
    triage = TriageResult("high", "memory_leak", "checkout-worker", mode="fallback")
    result = verify(
        incident_a,
        triage,
        hits,
        repo_a,
        MockLLM(),
        runbook_paths=[incident_a.runbook_path],
        work_root=tmp_path,
    )
    assert result.success, result.pytest_output[-2000:]
    assert result.attempts == 1
    assert result.patch_path and result.patch_path.exists()
    assert "deque" in result.patch_path.read_text()


def test_verify_retry_storm(repo_b: Path, incident_b: Incident, tmp_path: Path) -> None:
    hits = _ctx_hits(incident_b, repo_b)
    triage = TriageResult("high", "retry_storm", "payments-api", mode="fallback")
    result = verify(
        incident_b,
        triage,
        hits,
        repo_b,
        MockLLM(),
        runbook_paths=[incident_b.runbook_path],
        work_root=tmp_path,
    )
    assert result.success, result.pytest_output[-2000:]
    assert "backoff" in result.patch_path.read_text()  # type: ignore[union-attr]


def test_verify_timezone(repo_c: Path, incident_c: Incident, tmp_path: Path) -> None:
    hits = _ctx_hits(incident_c, repo_c)
    triage = TriageResult("medium", "data_correctness", "analytics-rollup", mode="fallback")
    result = verify(
        incident_c,
        triage,
        hits,
        repo_c,
        MockLLM(),
        runbook_paths=[incident_c.runbook_path],
        work_root=tmp_path,
    )
    assert result.success, result.pytest_output[-2000:]
    assert "timezone.utc" in result.patch_path.read_text()  # type: ignore[union-attr]


def test_buggy_repo_fails_pytest(repo_a: Path, tmp_path: Path) -> None:
    import shutil

    scratch = tmp_path / "repo"
    shutil.copytree(repo_a, scratch)
    ok, out = run_pytest(scratch)
    assert not ok
    assert "test_history_stays_bounded" in out or "failed" in out


def test_unfixable_incident_fails_after_attempts(tmp_path: Path) -> None:
    """A repo with no recognizable bug: MockLLM can't fix -> verify fails."""

    from patchpilot.models import Incident

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "hello.py").write_text('def greet():\n    return "hi"\n')
    (repo / "tests").mkdir()
    (repo / "tests" / "test_hello.py").write_text(
        'import hello\n\ndef test_greet():\n    assert hello.greet() == "hi"\n'
    )
    (repo / "conftest.py").write_text(
        "import sys\nfrom pathlib import Path\nsys.path.insert(0, str(Path(__file__).parent))\n"
    )
    inc_dir = tmp_path / "inc"
    inc_dir.mkdir()
    (inc_dir / "alert.json").write_text('{"alertname": "X", "service": "s", "severity": "low"}')
    (inc_dir / "logs.txt").write_text("nothing relevant")
    (inc_dir / "runbook.md").write_text("# rb")
    incident = Incident.load(inc_dir)
    triage = TriageResult("low", "other", "s", mode="fallback")
    result = verify(incident, triage, [], repo, MockLLM(), max_attempts=2, work_root=tmp_path)
    assert not result.success
    assert result.attempts == 2
