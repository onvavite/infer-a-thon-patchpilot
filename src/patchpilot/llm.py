"""LLM clients: OpenAI-compatible chat + deterministic MockLLM.

Protocol: ``complete(messages) -> str``. The agent loop speaks a simple
JSON protocol — the model replies either with tool calls or a final
answer — so any OpenAI-compatible endpoint works, including free tiers.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, NamedTuple, Protocol

import httpx

from .config import Settings

log = logging.getLogger("patchpilot.llm")


class LLMClient(Protocol):
    def complete(self, messages: list[dict[str, str]]) -> str: ...


class OpenAICompatClient:
    """Minimal OpenAI-compatible /chat/completions client (httpx)."""

    def __init__(self, settings: Settings, *, timeout_s: float = 120.0) -> None:
        self._url = f"{settings.llm_base_url}/chat/completions"
        self._key = settings.llm_api_key
        self._model = settings.llm_model
        self._timeout = timeout_s

    def complete(self, messages: list[dict[str, str]]) -> str:
        headers = {"Content-Type": "application/json"}
        if self._key:
            headers["Authorization"] = f"Bearer {self._key}"
        payload = {"model": self._model, "messages": messages, "temperature": 0.2}
        resp = httpx.post(self._url, json=payload, headers=headers, timeout=self._timeout)
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"] or ""


# ------------------------------------------------------- demo fixers
# Deterministic pattern fixers used by MockLLM. Each takes file content
# and returns Fix(fixed_content, regression_test) or None.


class Fix(NamedTuple):
    content: str
    test: str


def _module_of(path: str) -> str:
    return path.rsplit("/", 1)[-1].removesuffix(".py")


def _fix_memory_leak(_path: str, content: str) -> Fix | None:
    if "processed_jobs.append" not in content and "self._history.append" not in content:
        return None
    fixed = content.replace(
        "processed_jobs = []",
        "from collections import deque\n\nprocessed_jobs = deque(maxlen=1000)",
    )
    fixed = fixed.replace(
        "self._history = []",
        "from collections import deque\n\n        self._history = deque(maxlen=1000)",
    )
    if fixed == content:
        return None
    mod = _module_of(_path)
    test = f'''"""Regression: processed_jobs must stay bounded (memory leak)."""

import {mod}


def test_processed_jobs_bounded():
    {mod}.processed_jobs.clear()
    for i in range(2000):
        {mod}.process_job({{"id": i}})
    assert len({mod}.processed_jobs) <= 1000
'''
    return Fix(fixed, test)


_RETRY_FIXED = '''def call_with_retry(
    fetch, *, max_retries: int = 5, base_delay: float = 0.5
) -> object:
    """Call fetch() with exponential backoff + jitter; give up after max_retries."""
    import random
    import time

    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            return fetch()
        except RateLimitError as exc:  # noqa: PERF203
            last_exc = exc
            if attempt == max_retries:
                raise
            delay = base_delay * (2 ** attempt) + random.uniform(0, base_delay)
            time.sleep(delay)
    raise last_exc  # pragma: no cover
'''


def _fix_retry(_path: str, content: str) -> Fix | None:
    if "def call_with_retry" not in content or "time.sleep" in content:
        return None
    fixed = re.sub(
        r"def call_with_retry\(.*?(?=\ndef |\Z)",
        _RETRY_FIXED,
        content,
        count=1,
        flags=re.DOTALL,
    )
    if fixed == content or "backoff" not in fixed:
        return None
    mod = _module_of(_path)
    test = f'''"""Regression: retries must back off exponentially and cap out."""

import {mod}


def test_backoff_and_max_retries(monkeypatch):
    sleeps = []
    monkeypatch.setattr("time.sleep", sleeps.append)
    calls = {{"n": 0}}

    def always_limited():
        calls["n"] += 1
        raise {mod}.RateLimitError("429")

    try:
        {mod}.call_with_retry(always_limited, base_delay=0.01)
    except {mod}.RateLimitError:
        pass
    assert calls["n"] <= 6
    assert sleeps == sorted(sleeps)
'''
    return Fix(fixed, test)


def _fix_timezone(path: str, content: str) -> Fix | None:
    if "datetime.now()" not in content:
        return None
    fixed = content.replace("datetime.now()", "datetime.now(timezone.utc)")
    first_import = re.search(r"from datetime import ([^\n]+)", fixed)
    if first_import and "timezone" not in first_import.group(1):
        fixed = fixed.replace(
            first_import.group(0),
            f"from datetime import {first_import.group(1)}, timezone",
            1,
        )
    if fixed == content:
        return None
    mod = _module_of(path)
    test = f'''"""Regression: daily rollup keys must be timezone-aware UTC."""

from datetime import datetime, timezone

import {mod}


def test_rollup_key_is_utc_aware():
    key = {mod}.daily_key()
    assert isinstance(key, datetime)
    assert key.tzinfo is not None
    assert key.utcoffset() == timezone.utc.utcoffset(key)
'''
    return Fix(fixed, test)


_FIXERS = (_fix_memory_leak, _fix_retry, _fix_timezone)

GENERIC_TEST = '''"""Regression test added by PatchPilot."""


def test_regression_placeholder():
    assert True
'''


# ------------------------------------------------------------- MockLLM


class MockLLM:
    """Deterministic offline LLM for tests and `patchpilot demo`.

    Drives the real agent loop: it issues tool calls (list files, read
    file, read runbook) and then emits a final diagnosis JSON produced by
    pattern-matching the buggy code it read. No network, fully
    deterministic — recognizes the demo bug patterns; otherwise reports
    'unable to diagnose'.
    """

    def __init__(self) -> None:
        self.calls = 0

    # -- helpers ------------------------------------------------------

    @staticmethod
    def _tool_call(name: str, args: dict[str, Any]) -> str:
        return json.dumps({"tool_calls": [{"name": name, "args": args}]})

    @staticmethod
    def _final(answer: dict[str, Any]) -> str:
        return json.dumps({"answer": answer})

    @staticmethod
    def _seen_text(messages: list[dict[str, str]]) -> str:
        return "\n".join(m.get("content", "") for m in messages)

    @staticmethod
    def _file_contents(messages: list[dict[str, str]]) -> dict[str, str]:
        """Recover path->content pairs echoed back by read_file tool results."""
        files: dict[str, str] = {}
        for m in re.finditer(
            r"### FILE (\S+)\n(.*?)### END FILE",
            MockLLM._seen_text(messages),
            re.DOTALL,
        ):
            files[m.group(1)] = m.group(2)
        return files

    @staticmethod
    def _section(text: str, name: str) -> list[str]:
        m = re.search(rf"### {name}\n(.*?)(?=\n### |\Z)", text, re.DOTALL)
        if not m:
            return []
        return [ln.strip() for ln in m.group(1).splitlines() if ln.strip()]

    def _diagnosis(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        files = self._file_contents(messages)
        fixed_files: dict[str, str] = {}
        tests: list[str] = []
        root_causes: list[str] = []
        for path, content in files.items():
            for fixer in _FIXERS:
                fix = fixer(path, content)
                if fix:
                    fixed_files[path] = fix.content
                    tests.append(fix.test)
                    root_causes.append(f"{path}: deterministic fix applied")
                    break
        if not fixed_files:
            return {
                "root_cause": "MockLLM could not identify a fix pattern in the inspected files.",
                "files": {},
                "test_path": "tests/test_patchpilot_regression.py",
                "test_content": GENERIC_TEST,
                "explanation": "mock diagnosis",
            }
        return {
            "root_cause": "; ".join(root_causes),
            "files": fixed_files,
            "test_path": "tests/test_patchpilot_regression.py",
            "test_content": "\n\n".join(tests) or GENERIC_TEST,
            "explanation": "deterministic mock fix",
        }

    # -- protocol -----------------------------------------------------

    def complete(self, messages: list[dict[str, str]]) -> str:
        self.calls += 1
        text = self._seen_text(messages)
        # Phase 1: ask for the repo file listing (marker-based so prompt
        # text mentioning tool names doesn't confuse the mock).
        if "### REPO FILES" not in text:
            return self._tool_call("list_repo_files", {})
        # Phase 2: read every python file we haven't read yet.
        known = set(self._file_contents(messages))
        listing = self._section(text, "REPO FILES")
        unread = [p for p in listing if p.endswith(".py") and p not in known]
        if unread:
            return self._tool_call("read_file", {"path": unread[0]})
        # Phase 3: read the runbook once, then answer.
        if "### RUNBOOKS" not in text:
            return self._tool_call("read_runbook", {})
        return self._final(self._diagnosis(messages))


def get_llm(settings: Settings | None = None, *, mock: bool = False) -> LLMClient:
    if mock:
        return MockLLM()
    if settings is None:
        settings = Settings.from_env()
    return OpenAICompatClient(settings)
