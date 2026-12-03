"""Stage 5: verify — apply patch to scratch copy, run pytest, iterate.

Up to ``max_attempts`` rounds: apply the diagnosis patch, run pytest in a
scratch copy of the repo, and on failure feed the pytest output back to
the LLM for a revised diagnosis.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from .diagnose import AgentContext, diagnose
from .llm import LLMClient
from .models import Diagnosis, Incident, SearchHit, TriageResult, VerifyResult
from .patchwork import apply_patch, copy_repo, make_patch

log = logging.getLogger("patchpilot.verify")

_PYTEST_TIMEOUT_S = 120


def run_pytest(repo_dir: Path) -> tuple[bool, str]:
    """Run pytest in repo_dir; return (success, combined output tail)."""
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "--tb=short", "-x"],
        cwd=repo_dir,
        capture_output=True,
        text=True,
        timeout=_PYTEST_TIMEOUT_S,
    )
    output = (proc.stdout + proc.stderr)[-8000:]
    return proc.returncode == 0, output


def verify(
    incident: Incident,
    triage: TriageResult,
    hits: list[SearchHit],
    repo_dir: Path,
    llm: LLMClient,
    *,
    runbook_paths: list[Path] | None = None,
    max_attempts: int = 3,
    work_root: Path | None = None,
) -> VerifyResult:
    """Diagnose + patch + test loop. Returns VerifyResult with patch on success."""
    ctx = AgentContext(
        repo_dir=repo_dir,
        incident=incident,
        triage=triage,
        hits=hits,
        runbook_paths=(
            runbook_paths or ([incident.runbook_path] if incident.runbook_path.exists() else [])
        ),
    )
    feedback: str | None = None
    last_output = ""
    diagnosis: Diagnosis | None = None

    for attempt in range(1, max_attempts + 1):
        diagnosis = diagnose(ctx, llm, pytest_feedback=feedback)
        diagnosis.iterations = attempt
        if not diagnosis.files:
            feedback = (
                "Diagnosis proposed no source file changes. Investigate and patch the buggy file."
            )
            log.warning("attempt %d: empty diagnosis.files", attempt)
            continue
        patch_text = make_patch(
            repo_dir, diagnosis.files, diagnosis.test_path, diagnosis.test_content
        )

        scratch = Path(tempfile.mkdtemp(prefix="patchpilot-", dir=work_root)) / "repo"
        try:
            copy_repo(repo_dir, scratch)
            try:
                apply_patch(scratch, patch_text)
            except RuntimeError as exc:
                last_output = f"patch application failed: {exc}"
                feedback = last_output
                log.warning("attempt %d: %s", attempt, last_output)
                continue
            ok, last_output = run_pytest(scratch)
        finally:
            shutil.rmtree(scratch.parent, ignore_errors=True)

        if ok:
            patch_path = scratch_patch_path(repo_dir, patch_text, work_root)
            return VerifyResult(
                success=True,
                patch_path=patch_path,
                attempts=attempt,
                pytest_output=last_output,
                diagnosis=diagnosis,
            )
        feedback = last_output
        log.warning("attempt %d failed pytest; retrying with feedback", attempt)

    return VerifyResult(
        success=False,
        attempts=max_attempts,
        pytest_output=last_output,
        diagnosis=diagnosis,
    )


def scratch_patch_path(repo_dir: Path, patch_text: str, work_root: Path | None) -> Path:
    """Persist patch.diff next to outputs; default under repo_dir/.patchpilot."""
    out = work_root or repo_dir / ".patchpilot"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "patch.diff"
    path.write_text(patch_text)
    return path
