"""SIEClassifier fallback tests with a fake SIE client (no network)."""

from __future__ import annotations

from patchpilot.classifier import KeywordClassifier, SIEClassifier
from patchpilot.models import SEVERITIES, Incident


class _FakeItem:
    def __init__(self, **kwargs: object) -> None:
        self.kwargs = kwargs


class _EmptyExtractClient:
    """SIE client stub whose extract() returns no classifications."""

    def extract(self, model: str, item: object, labels: list[str] | None = None) -> dict:
        return {"classifications": []}


def _make_classifier() -> SIEClassifier:
    clf = SIEClassifier.__new__(SIEClassifier)
    clf._client = _EmptyExtractClient()
    clf._model = "fake/model"
    clf._Item = _FakeItem
    return clf


def test_empty_classifications_fall_back_to_keywords(incident_a: Incident) -> None:
    result = _make_classifier().classify(incident_a.describe(), incident_a.service)
    expected = KeywordClassifier().classify(incident_a.describe(), incident_a.service)
    # Keyword result is 'high'; labels[0] would have been silently returned as 'critical'.
    assert result.severity == expected.severity == "high"
    assert result.incident_type == expected.incident_type
    assert result.service == expected.service
    assert result.severity != SEVERITIES[0]
    assert "keyword fallback" in result.rationale
