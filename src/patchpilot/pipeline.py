"""End-to-end pipeline orchestration + report writing."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

from .config import Settings
from .embeddings import get_embedder
from .llm import LLMClient, get_llm
from .models import Incident, PipelineReport, StageTiming, TriageResult
from .patchwork import make_patch
from .reranker import get_reranker
from .retrieve import retrieve
from .sie import sie_available
from .triage import triage
from .verify import verify

log = logging.getLogger("patchpilot")


def run_pipeline(
    incident: Incident,
    repo_dir: Path,
    out_dir: Path,
    *,
    settings: Settings | None = None,
    llm: LLMClient | None = None,
    mock_llm: bool = False,
    runbook_dirs: list[Path] | None = None,
) -> PipelineReport:
    """Run all 5 stages; write patch.diff / triage.md / report.json to out_dir."""
    settings = settings or Settings.from_env()
    out_dir.mkdir(parents=True, exist_ok=True)
    report = PipelineReport(incident_id=incident.incident_id, triage=TriageResult("", "", ""))

    def timed(name: str, fn):
        t0 = time.monotonic()
        result = fn()
        report.timings.append(StageTiming(name, time.monotonic() - t0))
        return result

    # 1. triage
    report.triage, _mode = timed("triage", lambda: triage(incident, settings))

    # 2+3. retrieve + rerank (share embedder/reranker instances)
    embedder, emb_mode = get_embedder(settings)
    reranker, rr_mode = get_reranker(settings)
    report.notes.append(f"embeddings={emb_mode} reranker={rr_mode} sie={sie_available(settings)}")

    def _retrieve():
        return retrieve(
            incident,
            repo_dir,
            embedder=embedder,
            reranker=reranker,
            runbook_dirs=runbook_dirs,
        )

    report.hits = timed("retrieve+rerank", _retrieve)

    # 4+5. diagnose + verify (agent loop with pytest feedback)
    llm = llm or get_llm(settings, mock=mock_llm)
    runbooks = [incident.runbook_path] if incident.runbook_path.exists() else []
    for d in runbook_dirs or []:
        if d.is_dir():
            runbooks.extend(sorted(d.rglob("*.md")))

    result = timed(
        "diagnose+verify",
        lambda: verify(
            incident,
            report.triage,
            report.hits,
            repo_dir,
            llm,
            runbook_paths=runbooks,
            work_root=out_dir,
        ),
    )
    report.verify = result
    report.diagnosis = result.diagnosis

    if result.diagnosis and result.patch_path:
        patch_text = result.patch_path.read_text()
    elif result.diagnosis:
        patch_text = make_patch(
            repo_dir,
            result.diagnosis.files,
            result.diagnosis.test_path,
            result.diagnosis.test_content,
        )
    else:
        patch_text = ""
    (out_dir / "patch.diff").write_text(patch_text)
    (out_dir / "triage.md").write_text(_triage_markdown(incident, report))
    (out_dir / "report.json").write_text(json.dumps(report.to_dict(), indent=2))
    return report


def _triage_markdown(incident: Incident, report: PipelineReport) -> str:
    t = report.triage
    lines = [
        f"# Triage note — {incident.incident_id}",
        "",
        f"- **Alert:** {incident.alertname} (service={t.service})",
        f"- **Severity:** {t.severity}",
        f"- **Incident type:** {t.incident_type}",
        f"- **Classifier:** {t.mode} — {t.rationale}",
        "",
        "## Log lines used",
        "",
        "```",
        incident.logs.strip()[:2000],
        "```",
        "",
        "## Retrieved context",
        "",
    ]
    for h in report.hits[:5]:
        lines.append(f"- `{h.kind}` `{h.path}` (rerank={h.rerank_score:.3f})")
    lines += ["", "## Runbook links (verified)", ""]
    for link in verified_links(incident, report):
        lines.append(f"- {link}")
    if result_ok(report):
        status = "PASSED" if report.verify and report.verify.success else "FAILED"
        attempts = report.verify.attempts if report.verify else 0
        lines += [
            "",
            "## Verification",
            "",
            f"pytest {status} after {attempts} attempt(s). Patch: `patch.diff`.",
        ]
    return "\n".join(lines) + "\n"


def result_ok(report: PipelineReport) -> bool:
    return bool(report.verify and report.verify.success)


def verified_links(incident: Incident, report: PipelineReport) -> list[str]:
    """Links included in triage.md — every entry verified to exist."""
    links: list[str] = []
    if incident.runbook_path.exists():
        links.append(f"`{incident.runbook_path}` (local runbook)")
    for h in report.hits:
        if h.kind == "runbook":
            p = Path(h.path)
            if p.exists():
                links.append(f"`{p}` (runbook)")
    return links
