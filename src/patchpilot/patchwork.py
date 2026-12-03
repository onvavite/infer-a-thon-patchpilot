"""Patch generation and application.

Patches are unified diffs produced with difflib and applied with
``git apply`` inside a scratch copy of the repo.
"""

from __future__ import annotations

import difflib
import logging
import shutil
import subprocess
from pathlib import Path

log = logging.getLogger("patchpilot.patch")


def make_patch(repo_dir: Path, new_files: dict[str, str], test_path: str, test_content: str) -> str:
    """Build a unified diff for the changed/new files. Paths are a/ b/ style."""
    all_paths = dict(new_files)
    if test_path and test_content:
        all_paths[test_path] = test_content
    diff_parts: list[str] = []
    for rel, new_content in sorted(all_paths.items()):
        target = repo_dir / rel
        old_lines = (
            target.read_text(errors="replace").splitlines(keepends=True) if target.exists() else []
        )
        new_lines = new_content.splitlines(keepends=True)
        if old_lines == new_lines:
            continue
        if not new_content.endswith("\n"):
            new_content += "\n"
            new_lines = new_content.splitlines(keepends=True)
        diff = difflib.unified_diff(
            old_lines,
            new_lines,
            fromfile=f"a/{rel}",
            tofile=f"b/{rel}",
        )
        diff_parts.append("".join(diff))
    return "".join(diff_parts)


def apply_patch(repo_dir: Path, patch_text: str) -> None:
    """Apply a unified diff inside repo_dir via ``git apply``."""
    if not patch_text.strip():
        return
    proc = subprocess.run(
        ["git", "apply", "--whitespace=nowarn", "-"],
        input=patch_text,
        cwd=repo_dir,
        capture_output=True,
        text=True,
        timeout=60,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git apply failed: {proc.stderr.strip()}")


def copy_repo(src: Path, dst: Path) -> Path:
    """Copy a repo tree into dst, returning dst."""
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns(".git", "__pycache__", ".pytest_cache"))
    return dst
