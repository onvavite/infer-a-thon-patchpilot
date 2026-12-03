"""PatchPilot CLI."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from .config import Settings
from .llm import get_llm
from .models import Incident
from .pipeline import run_pipeline

log = logging.getLogger("patchpilot")


def _incident_from_arg(path: Path) -> Incident:
    """Accept either an incident directory or its alert.json file."""
    if path.is_dir():
        return Incident.load(path)
    if path.name == "alert.json" and path.parent.is_dir():
        return Incident.load(path.parent)
    raise SystemExit(f"incident path must be a directory or alert.json: {path}")


def _find_repo(incident_dir: Path, repo_arg: str | None) -> Path:
    if repo_arg:
        return Path(repo_arg)
    meta = incident_dir / "meta.json"
    if meta.exists():
        data = json.loads(meta.read_text())
        if "repo" in data:
            return Path(data["repo"])
    raise SystemExit(f"no --repo given and {meta} has no 'repo' key")


def cmd_triage(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    incident_dir = Path(args.incident)
    incident = _incident_from_arg(incident_dir)
    repo_dir = _find_repo(incident_dir if incident_dir.is_dir() else incident_dir.parent, args.repo)
    out_dir = Path(args.out)

    llm = get_llm(settings, mock=args.mock_llm)
    report = run_pipeline(
        incident,
        repo_dir,
        out_dir,
        settings=settings,
        llm=llm,
        mock_llm=args.mock_llm,
        runbook_dirs=[Path(d) for d in (args.runbook_dir or [])],
    )

    summary = {
        "incident_id": report.incident_id,
        "triage": report.triage.to_dict(),
        "verify_success": bool(report.verify and report.verify.success),
        "attempts": report.verify.attempts if report.verify else 0,
        "outputs": [str(out_dir / n) for n in ("patch.diff", "triage.md", "report.json")],
    }
    print(json.dumps(summary, indent=2))
    return 0 if summary["verify_success"] else 1


def cmd_demo(args: argparse.Namespace) -> int:
    root = Path(__file__).resolve().parents[2]
    demo = root / "demo"
    incidents_root = demo / "incidents"
    if not incidents_root.is_dir():
        # allow running from repo root too
        incidents_root = Path("demo/incidents")
        demo = Path("demo")
    out_root = Path(args.out)
    results = []
    for inc_dir in sorted(p for p in incidents_root.iterdir() if p.is_dir()):
        incident = Incident.load(inc_dir)
        repo_dir = _find_repo(inc_dir, None)
        # resolve repo path relative to demo dir when meta stores a bare name
        if not repo_dir.is_absolute() and not repo_dir.exists():
            candidate = demo / repo_dir
            if candidate.is_dir():
                repo_dir = candidate
        out_dir = out_root / incident.incident_id
        print(f"\n=== {incident.incident_id} -> {repo_dir} ===")
        report = run_pipeline(
            incident,
            repo_dir,
            out_dir,
            mock_llm=True,
            runbook_dirs=[demo / "runbooks"],
        )
        ok = bool(report.verify and report.verify.success)
        results.append({"incident": incident.incident_id, "verified": ok})
        print(f"verify={'PASS' if ok else 'FAIL'} patch={out_dir}/patch.diff")
    print("\n=== demo summary ===")
    print(json.dumps(results, indent=2))
    return 0 if all(r["verified"] for r in results) else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="patchpilot", description=__doc__)
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    p_triage = sub.add_parser("triage", help="run the full pipeline on one incident")
    p_triage.add_argument("--incident", required=True, help="incident dir or alert.json")
    p_triage.add_argument("--repo", default=None, help="path to target repo")
    p_triage.add_argument("--out", default="out", help="output directory")
    p_triage.add_argument("--runbook-dir", action="append", default=None)
    p_triage.add_argument("--mock-llm", action="store_true", help="use deterministic MockLLM")
    p_triage.set_defaults(func=cmd_triage)

    p_demo = sub.add_parser("demo", help="run all demo scenarios end to end")
    p_demo.add_argument("--out", default="out/demo", help="output root")
    p_demo.set_defaults(func=cmd_demo)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
