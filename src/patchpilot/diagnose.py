"""Stage 4: diagnose — agent loop that finds root cause and drafts a patch.

Tools are LangChain ``StructuredTool`` objects (read file, search code,
read runbook, list files). The agent speaks a small JSON protocol with
the LLM: ``{"tool_calls": [...]}`` or ``{"answer": {...diagnosis...}}``.
Works with any OpenAI-compatible model and with MockLLM offline.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_core.tools import StructuredTool

from .llm import LLMClient
from .models import Diagnosis, Incident, SearchHit, TriageResult

log = logging.getLogger("patchpilot.diagnose")

_MAX_STEPS = 24
_SKIP_DIRS = {".git", ".venv", "__pycache__", "node_modules", ".pytest_cache", "out"}


@dataclass
class AgentContext:
    repo_dir: Path
    incident: Incident
    triage: TriageResult
    hits: list[SearchHit]
    runbook_paths: list[Path]


def _repo_files(ctx: AgentContext) -> list[str]:
    files: list[str] = []
    for p in sorted(ctx.repo_dir.rglob("*")):
        if p.is_file() and not any(part in _SKIP_DIRS for part in p.parts):
            files.append(p.relative_to(ctx.repo_dir).as_posix())
    return files


def _read_file(ctx: AgentContext, path: str) -> str:
    target = (ctx.repo_dir / path).resolve()
    if not str(target).startswith(str(ctx.repo_dir.resolve())) or not target.is_file():
        return f"ERROR: no such file '{path}' in repo"
    try:
        return target.read_text(errors="replace")
    except OSError as exc:
        return f"ERROR reading {path}: {exc}"


def _search_code(ctx: AgentContext, query: str) -> str:
    terms = [t.lower() for t in re.findall(r"[a-zA-Z_][a-zA-Z0-9_]*", query)]
    out: list[str] = []
    for rel in _repo_files(ctx):
        if not rel.endswith((".py", ".ts", ".js", ".go", ".rs", ".java", ".rb", ".md")):
            continue
        try:
            text = (ctx.repo_dir / rel).read_text(errors="replace")
        except OSError:
            continue
        low = text.lower()
        if terms and not any(t in low for t in terms):
            continue
        for i, line in enumerate(text.splitlines(), 1):
            if terms and not any(t in line.lower() for t in terms):
                continue
            out.append(f"{rel}:{i}: {line}")
        if len(out) > 120:
            break
    return "\n".join(out[:120]) or "no matches"


def _read_runbook(ctx: AgentContext) -> str:
    parts = []
    for rb in ctx.runbook_paths[:3]:
        try:
            parts.append(f"### RUNBOOK {rb}\n{rb.read_text(errors='replace')}")
        except OSError:
            continue
    if not parts:
        return "### RUNBOOKS\nno runbooks found"
    return "### RUNBOOKS\n" + "\n\n".join(parts)


def build_tools(ctx: AgentContext) -> dict[str, StructuredTool]:
    """LangChain StructuredTools bound to this incident's context."""
    return {
        "list_repo_files": StructuredTool.from_function(
            func=lambda: "### REPO FILES\n" + "\n".join(_repo_files(ctx)) + "\n### END FILES",
            name="list_repo_files",
            description="List all files in the target repository (repo-relative paths).",
        ),
        "read_file": StructuredTool.from_function(
            func=lambda path: f"### FILE {path}\n{_read_file(ctx, path)}\n### END FILE",
            name="read_file",
            description="Read a file from the target repo. Arg: path (repo-relative).",
        ),
        "search_code": StructuredTool.from_function(
            func=lambda query: _search_code(ctx, query),
            name="search_code",
            description="Search repo files for lines matching a query. Arg: query.",
        ),
        "read_runbook": StructuredTool.from_function(
            func=lambda: _read_runbook(ctx),
            name="read_runbook",
            description="Read the incident runbook(s). No args.",
        ),
    }


SYSTEM_PROMPT = """You are PatchPilot, an incident-response engineer agent.

Mission: find the root cause of the incident and produce a minimal,
correct patch plus a regression test that FAILS on the buggy code and
PASSES after your fix.

You have tools: list_repo_files, read_file, search_code, read_runbook.
Investigate the repository and runbooks, then reply with ONE JSON object:

Tool call:
{"tool_calls": [{"name": "<tool>", "args": {...}}]}

Final answer:
{"answer": {
  "root_cause": "one-paragraph explanation citing file and line",
  "files": {"<repo-relative path>": "<FULL new file content>"},
  "test_path": "<path for the new regression test>",
  "test_content": "<FULL test file content>",
  "explanation": "why this fix works"
}}

Rules:
- `files` must contain the COMPLETE new content of every file you change.
- Keep the patch minimal; do not reformat unrelated code.
- The regression test must exercise the bug (it must fail pre-patch).
- Reply with raw JSON only — no markdown fences, no commentary.
"""


def _parse_response(raw: str) -> dict[str, Any]:
    text = raw.strip()
    # strip markdown fences if a model adds them
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # last resort: first {...} block
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if m:
            return json.loads(m.group(0))
        raise


def _build_user_prompt(ctx: AgentContext, pytest_feedback: str | None = None) -> str:
    parts = [
        f"Incident: {ctx.incident.incident_id}",
        f"Alert: {json.dumps(ctx.incident.alert, indent=2)}",
        f"Triage: severity={ctx.triage.severity} type={ctx.triage.incident_type} "
        f"service={ctx.triage.service}",
        "Logs:\n" + ctx.incident.logs.strip(),
    ]
    if ctx.hits:
        top = ctx.hits[0]
        parts.append(f"Top retrieved context ({top.kind} {top.path}):\n{top.text[:3000]}")
    parts.append(f"Target repo: {ctx.repo_dir}")
    if ctx.runbook_paths:
        parts.append("Runbooks: " + ", ".join(str(p) for p in ctx.runbook_paths))
    if pytest_feedback:
        parts.append(
            "PREVIOUS PATCH FAILED VERIFICATION. pytest output:\n"
            + pytest_feedback[-4000:]
            + "\nProduce a corrected diagnosis."
        )
    return "\n\n".join(parts)


def _diagnosis_from_answer(answer: dict[str, Any], iteration: int) -> Diagnosis:
    files = answer.get("files") or {}
    if not isinstance(files, dict):
        files = {}
    return Diagnosis(
        root_cause=str(answer.get("root_cause", "")),
        files={str(k): str(v) for k, v in files.items()},
        test_path=str(answer.get("test_path", "tests/test_regression.py")),
        test_content=str(answer.get("test_content", "")),
        explanation=str(answer.get("explanation", "")),
        iterations=iteration,
    )


def diagnose(
    ctx: AgentContext,
    llm: LLMClient,
    *,
    pytest_feedback: str | None = None,
) -> Diagnosis:
    """Run the agent loop; returns a Diagnosis."""
    tools = build_tools(ctx)
    messages: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": _build_user_prompt(ctx, pytest_feedback)},
    ]
    for step in range(_MAX_STEPS):
        raw = llm.complete(messages)
        messages.append({"role": "assistant", "content": raw})
        try:
            parsed = _parse_response(raw)
        except (json.JSONDecodeError, ValueError):
            messages.append(
                {
                    "role": "user",
                    "content": "Invalid JSON. Reply with tool_calls or answer JSON only.",
                }
            )
            continue
        if "answer" in parsed:
            return _diagnosis_from_answer(parsed["answer"], step)
        calls = parsed.get("tool_calls") or []
        if not calls:
            messages.append({"role": "user", "content": "No tool_calls or answer found. Continue."})
            continue
        for call in calls[:4]:
            name = str(call.get("name", ""))
            args = call.get("args") or {}
            tool = tools.get(name)
            if tool is None:
                result = f"ERROR: unknown tool '{name}'"
            else:
                try:
                    result = tool.invoke(args)
                except Exception as exc:  # noqa: BLE001
                    result = f"ERROR running {name}: {exc}"
            log.debug("tool %s(%s) -> %d chars", name, args, len(str(result)))
            messages.append({"role": "user", "content": str(result)})
    raise RuntimeError("diagnose agent did not produce an answer within step budget")
