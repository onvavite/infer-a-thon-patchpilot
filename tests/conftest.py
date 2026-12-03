"""Shared fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest

from patchpilot.models import Incident

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "demo"


@pytest.fixture
def incident_a() -> Incident:
    return Incident.load(DEMO / "incidents" / "a-memory-leak")


@pytest.fixture
def incident_b() -> Incident:
    return Incident.load(DEMO / "incidents" / "b-retry-storm")


@pytest.fixture
def incident_c() -> Incident:
    return Incident.load(DEMO / "incidents" / "c-tz-rollup")


@pytest.fixture
def repo_a() -> Path:
    return DEMO / "repo-a"


@pytest.fixture
def repo_b() -> Path:
    return DEMO / "repo-b"


@pytest.fixture
def repo_c() -> Path:
    return DEMO / "repo-c"
