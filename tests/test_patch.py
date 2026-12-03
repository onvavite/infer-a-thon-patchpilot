"""Patch generation/application tests."""

from __future__ import annotations

from pathlib import Path

from patchpilot.patchwork import apply_patch, copy_repo, make_patch


def test_make_and_apply_patch(repo_a: Path, tmp_path: Path) -> None:
    worker = repo_a / "worker.py"
    original = worker.read_text()
    fixed = original.replace("processed_jobs = []", "processed_jobs = []  # bounded")

    patch = make_patch(
        repo_a, {"worker.py": fixed}, "tests/test_new.py", "def test_x():\n    assert True\n"
    )
    assert "diff --git" in patch or "--- a/worker.py" in patch
    assert "test_new.py" in patch

    scratch = copy_repo(repo_a, tmp_path / "repo")
    apply_patch(scratch, patch)
    assert (scratch / "worker.py").read_text() == fixed
    assert "test_x" in (scratch / "tests" / "test_new.py").read_text()


def test_apply_patch_bad_diff_raises(repo_a: Path, tmp_path: Path) -> None:
    import pytest

    scratch = copy_repo(repo_a, tmp_path / "repo")
    with pytest.raises(RuntimeError):
        apply_patch(scratch, "not a valid diff\n")
