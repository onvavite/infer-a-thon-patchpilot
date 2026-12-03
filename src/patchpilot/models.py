"""Shared data types for the pipeline."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SEVERITIES = ("critical", "high", "medium", "low")
INCIDENT_TYPES = (
    "memory_leak",
    "retry_storm",
    "data_correctness",
    "latency",
    "availability",
    "other",
)
SERVICES = ("payments-api", "checkout-worker", "analytics-rollup", "unknown")


@dataclass
class Incident:
    incident_id: str
    alert: dict[str, Any]
    logs: str
    runbook_path: Path
    service: str = "unknown"

    @property
    def alertname(self) -> str:
        return str(self.alert.get("alertname", ""))

    @property
    def severity(self) -> str:
        return str(self.alert.get("severity", "")).lower()

    @classmethod
    def load(cls, incident_dir: Path) -> Incident:
        alert_path = incident_dir / "alert.json"
        logs_path = incident_dir / "logs.txt"
        runbook_path = incident_dir / "runbook.md"
        if not alert_path.exists():
            raise FileNotFoundError(f"missing alert.json in {incident_dir}")
        alert = json.loads(alert_path.read_text())
        logs = logs_path.read_text() if logs_path.exists() else ""
        return cls(
            incident_id=incident_dir.name,
            alert=alert,
            logs=logs,
            runbook_path=runbook_path if runbook_path.exists() else incident_dir / "runbook.md",
            service=str(alert.get("service", alert.get("labels", {}).get("service", "unknown"))),
        )

    def describe(self) -> str:
        """Compact text used for classification and retrieval queries."""
        labels = self.alert.get("labels", {})
        label_str = ", ".join(f"{k}={v}" for k, v in sorted(labels.items()))
        return (
            f"alertname={self.alertname} service={self.service} "
            f"severity={self.severity} labels=[{label_str}]\n{self.logs.strip()}"
        )


@dataclass
class TriageResult:
    severity: str
    incident_type: str
    service: str
    rationale: str = ""
    mode: str = "sie"  # "sie" | "fallback"

    def to_dict(self) -> dict[str, Any]:
        return {
            "severity": self.severity,
            "incident_type": self.incident_type,
            "service": self.service,
            "rationale": self.rationale,
            "mode": self.mode,
        }


@dataclass
class SearchHit:
    doc_id: str
    kind: str  # "runbook" | "code"
    path: str
    text: str
    score: float = 0.0
    rerank_score: float = 0.0


@dataclass
class Diagnosis:
    root_cause: str
    files: dict[str, str]  # repo-relative path -> full new content
    test_path: str
    test_content: str
    explanation: str = ""
    iterations: int = 0


@dataclass
class VerifyResult:
    success: bool
    patch_path: Path | None = None
    attempts: int = 0
    pytest_output: str = ""
    diagnosis: Diagnosis | None = None


@dataclass
class StageTiming:
    name: str
    seconds: float


@dataclass
class PipelineReport:
    incident_id: str
    triage: TriageResult
    hits: list[SearchHit] = field(default_factory=list)
    diagnosis: Diagnosis | None = None
    verify: VerifyResult | None = None
    timings: list[StageTiming] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "incident_id": self.incident_id,
            "triage": self.triage.to_dict(),
            "hits": [
                {
                    "doc_id": h.doc_id,
                    "kind": h.kind,
                    "path": h.path,
                    "score": h.score,
                    "rerank_score": h.rerank_score,
                }
                for h in self.hits
            ],
            "diagnosis": (
                {
                    "root_cause": self.diagnosis.root_cause,
                    "files": sorted(self.diagnosis.files),
                    "test_path": self.diagnosis.test_path,
                    "explanation": self.diagnosis.explanation,
                    "iterations": self.diagnosis.iterations,
                }
                if self.diagnosis
                else None
            ),
            "verify": (
                {
                    "success": self.verify.success,
                    "attempts": self.verify.attempts,
                    "pytest_output_tail": self.verify.pytest_output[-2000:],
                }
                if self.verify
                else None
            ),
            "timings": [{"stage": t.name, "seconds": round(t.seconds, 3)} for t in self.timings],
            "notes": self.notes,
        }
