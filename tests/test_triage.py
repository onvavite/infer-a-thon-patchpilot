"""Triage classification tests (fallback mode, no network)."""

from __future__ import annotations

from patchpilot.classifier import KeywordClassifier
from patchpilot.models import Incident


def test_memory_leak_classification(incident_a: Incident) -> None:
    result = KeywordClassifier().classify(incident_a.describe(), incident_a.service)
    assert result.incident_type == "memory_leak"
    assert result.severity == "high"
    assert result.service == "checkout-worker"
    assert result.mode == "fallback"


def test_retry_storm_classification(incident_b: Incident) -> None:
    result = KeywordClassifier().classify(incident_b.describe(), incident_b.service)
    assert result.incident_type == "retry_storm"
    assert result.severity == "high"
    assert result.service == "payments-api"


def test_timezone_rollup_classification(incident_c: Incident) -> None:
    result = KeywordClassifier().classify(incident_c.describe(), incident_c.service)
    assert result.incident_type == "data_correctness"
    assert result.service == "analytics-rollup"


def test_unknown_incident_defaults() -> None:
    result = KeywordClassifier().classify("something odd happened", "")
    assert result.incident_type == "other"
    assert result.severity == "medium"
