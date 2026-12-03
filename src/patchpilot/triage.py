"""Stage 1: triage — classify the incident."""

from __future__ import annotations

import logging

from .classifier import IncidentClassifier, get_classifier
from .config import Settings
from .models import Incident, TriageResult

log = logging.getLogger("patchpilot.triage")


def triage(incident: Incident, settings: Settings | None = None) -> tuple[TriageResult, str]:
    """Classify incident; returns (result, backend_mode)."""
    settings = settings or Settings.from_env()
    classifier: IncidentClassifier
    classifier, mode = get_classifier(settings)
    result = classifier.classify(incident.describe(), incident.service)
    result.mode = mode
    log.info("triage: %s (mode=%s)", result.to_dict(), mode)
    return result, mode
