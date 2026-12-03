"""Incident classification behind a single interface.

Primary: SIE ``extract`` (GLiClass-style multi-label classification) via
sie-sdk, using ``labels`` for the candidate classes. We run one extract
call per taxonomy axis (severity / type / service) so each axis gets a
clean argmax.

Fallback: deterministic keyword/rule classifier — no network.
"""

from __future__ import annotations

import logging
from typing import Protocol

from .config import Settings
from .models import INCIDENT_TYPES, SERVICES, SEVERITIES, TriageResult
from .sie import sie_available

log = logging.getLogger("patchpilot.triage")


class IncidentClassifier(Protocol):
    def classify(self, text: str, service_hint: str) -> TriageResult: ...


# ---------------------------------------------------------------- fallback

_SEVERITY_RULES: list[tuple[str, list[str]]] = [
    (
        "critical",
        ["outage", "all requests failing", "500", "critical", "data loss", "service unavailable"],
    ),
    ("high", ["elevated", "storm", "429", "memory", "leak", "growing", "high"]),
    ("medium", ["warning", "degraded", "slow", "medium", "latency"]),
    ("low", ["info", "low", "notice"]),
]

_TYPE_RULES: list[tuple[str, list[str]]] = [
    (
        "memory_leak",
        ["memory", "rss", "heap", "oom", "leak", "growing", "unbounded", "cache"],
    ),
    (
        "retry_storm",
        ["retry", "retries", "429", "rate limit", "backoff", "throttl", "storm"],
    ),
    (
        "data_correctness",
        [
            "wrong",
            "incorrect",
            "rollup",
            "timestamp",
            "timezone",
            "utc",
            "naive",
            "mismatch",
            "corrupt",
        ],
    ),
    ("latency", ["latency", "slow", "p99", "timeout", "delay"]),
    ("availability", ["down", "unavailable", "5xx", "crash", "restart"]),
]

_SERVICE_RULES: list[tuple[str, list[str]]] = [
    ("payments-api", ["payment", "checkout-api", "charge"]),
    ("checkout-worker", ["worker", "checkout-worker", "job", "queue"]),
    ("analytics-rollup", ["rollup", "analytics", "daily", "report", "aggregate"]),
]


def _best_match(text: str, rules: list[tuple[str, list[str]]], default: str) -> tuple[str, str]:
    low = text.lower()
    best_label, best_hits, best_kw = default, 0, ""
    for label, keywords in rules:
        hits = sum(1 for kw in keywords if kw in low)
        if hits > best_hits:
            best_label, best_hits, best_kw = label, hits, keywords[0]
    if best_hits == 0:
        return default, "no keyword match; defaulted"
    return best_label, f"matched keyword(s) e.g. '{best_kw}' ({best_hits} hits)"


class KeywordClassifier:
    """Rule-based fallback classifier."""

    def classify(self, text: str, service_hint: str) -> TriageResult:
        severity, sev_why = _best_match(text, _SEVERITY_RULES, "medium")
        itype, type_why = _best_match(text, _TYPE_RULES, "other")
        service, svc_why = _best_match(text, _SERVICE_RULES, service_hint or "unknown")
        rationale = f"severity: {sev_why}; type: {type_why}; service: {svc_why}"
        return TriageResult(
            severity=severity,
            incident_type=itype,
            service=service,
            rationale=rationale,
            mode="fallback",
        )


# -------------------------------------------------------------------- SIE


class SIEClassifier:
    """SIE ``extract`` classification over the three taxonomy axes."""

    def __init__(self, settings: Settings) -> None:
        from sie_sdk import Item, SIEClient  # lazy

        self._client = SIEClient(settings.sie_url, timeout_s=max(settings.sie_timeout_s * 30, 30.0))
        self._model = settings.sie_extract_model
        self._Item = Item

    def _axis(self, text: str, labels: list[str], axis: str) -> tuple[str, float] | None:
        result = self._client.extract(self._model, self._Item(text=text), labels=labels)
        # ExtractResult -> classifications: [{label, score}, ...]
        data = result if isinstance(result, dict) else getattr(result, "__dict__", {})
        classes = data.get("classifications", []) if isinstance(data, dict) else []
        if not classes:
            log.warning(
                "SIE extract returned no classifications for axis '%s' (model=%s); "
                "falling back to keyword classifier for that axis",
                axis,
                self._model,
            )
            return None
        best_label, best_score = labels[0], -1.0
        for c in classes:
            label = c.get("label", "") if isinstance(c, dict) else getattr(c, "label", "")
            raw_score = c.get("score", 0.0) if isinstance(c, dict) else getattr(c, "score", 0.0)
            score = float(raw_score)
            if score > best_score:
                best_label, best_score = label, score
        return best_label, best_score

    def classify(self, text: str, service_hint: str) -> TriageResult:
        results = {
            "severity": self._axis(text, list(SEVERITIES), "severity"),
            "incident_type": self._axis(text, list(INCIDENT_TYPES), "type"),
            "service": self._axis(text, list(SERVICES), "service"),
        }
        missing = [axis for axis, res in results.items() if res is None]
        fallback = KeywordClassifier().classify(text, service_hint) if missing else None
        values = {axis: res[0] if res else getattr(fallback, axis) for axis, res in results.items()}
        scores = {axis: res[1] if res else -1.0 for axis, res in results.items()}
        rationale = (
            f"SIE extract scores: severity={scores['severity']:.3f} "
            f"type={scores['incident_type']:.3f} service={scores['service']:.3f}"
        )
        if missing:
            rationale += f"; keyword fallback for: {', '.join(missing)}"
        return TriageResult(
            severity=values["severity"] if values["severity"] in SEVERITIES else "medium",
            incident_type=(
                values["incident_type"] if values["incident_type"] in INCIDENT_TYPES else "other"
            ),
            service=values["service"]
            if values["service"] in SERVICES
            else (service_hint or "unknown"),
            rationale=rationale,
            mode="sie",
        )


def get_classifier(settings: Settings) -> tuple[IncidentClassifier, str]:
    if sie_available(settings):
        try:
            return SIEClassifier(settings), "sie"
        except Exception as exc:  # noqa: BLE001
            log.warning("SIE extractor init failed (%s)", exc)
    else:
        log.warning("SIE unavailable, using local fallback")
    return KeywordClassifier(), "fallback"
