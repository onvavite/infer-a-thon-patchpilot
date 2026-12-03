"""CLI end-to-end tests in fallback mode with MockLLM (no network)."""

from __future__ import annotations

import json
from pathlib import Path

from patchpilot.cli import main

ROOT = Path(__file__).resolve().parents[1]


def test_cli_triage_single_incident(tmp_path: Path, capsys) -> None:
    out = tmp_path / "out"
    rc = main(
        [
            "triage",
            "--incident",
            str(ROOT / "demo/incidents/a-memory-leak"),
            "--repo",
            str(ROOT / "demo/repo-a"),
            "--out",
            str(out),
            "--mock-llm",
        ]
    )
    assert rc == 0
    for name in ("patch.diff", "triage.md", "report.json"):
        assert (out / name).exists(), name
    report = json.loads((out / "report.json").read_text())
    assert report["verify"]["success"] is True
    assert report["triage"]["incident_type"] == "memory_leak"
    # triage note must reference verified local runbook
    assert "runbook" in (out / "triage.md").read_text().lower()


def test_cli_triage_accepts_alert_json(tmp_path: Path) -> None:
    rc = main(
        [
            "triage",
            "--incident",
            str(ROOT / "demo/incidents/b-retry-storm/alert.json"),
            "--repo",
            str(ROOT / "demo/repo-b"),
            "--out",
            str(tmp_path / "out"),
            "--mock-llm",
        ]
    )
    assert rc == 0


def test_cli_demo_all_scenarios(tmp_path: Path) -> None:
    rc = main(["demo", "--out", str(tmp_path / "demo-out")])
    assert rc == 0
    for inc in ("a-memory-leak", "b-retry-storm", "c-tz-rollup"):
        out = tmp_path / "demo-out" / inc
        assert (out / "patch.diff").exists()
        assert (out / "report.json").exists()
        report = json.loads((out / "report.json").read_text())
        assert report["verify"]["success"] is True
