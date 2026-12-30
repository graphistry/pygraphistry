#!/usr/bin/env python3
"""Forbid workspace-level auto-executed agent hook configs in public pygraphistry.

Workspace hooks (e.g. .agents/hooks.json, .agents/hooks/**, .claude/hooks/**,
.claude/settings*.json, .cursor/hooks*) are auto-discovered and executed by coding
agents from a checked-out tree with higher precedence than machine-local config,
creating a supply-chain RCE vector when reviewing untrusted fork PRs. Keep
maintainer hooks strictly machine-local (~/.gemini/config/) or in private repos.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Set

REPO_ROOT = Path(__file__).resolve().parents[2]

SKIP_DIRS: Set[str] = {".git", "plans", "node_modules", "build", "dist", "__pycache__", ".pytest_cache"}
AGENT_DIRS: Set[str] = {".agents", ".agent", "_agents", "_agent", ".claude", ".cursor"}
FORBIDDEN_HOOK_FILES: Set[str] = {"hooks.json", "settings.json", "settings.local.json"}


def is_forbidden_hook_path(rel_posix: str) -> bool:
    norm = rel_posix.replace("\\", "/")
    while norm.startswith("./"):
        norm = norm[2:]
    parts = [p for p in norm.split("/") if p]
    for idx, part in enumerate(parts):
        if part not in AGENT_DIRS:
            continue
        rest = parts[idx + 1 :]
        if not rest:
            continue
        if rest[0] == "hooks" and len(rest) >= 2:
            return True
        if len(rest) == 1 and rest[0] in FORBIDDEN_HOOK_FILES:
            if part == ".claude" and rest[0].startswith("settings"):
                return True
            if rest[0] == "hooks.json":
                return True
    return False


def scan_paths(paths: Sequence[str]) -> List[str]:
    return sorted(p for p in paths if is_forbidden_hook_path(p))


def scan_repo(repo_root: Path) -> List[str]:
    findings: List[str] = []
    for dirpath, dirnames, filenames in os.walk(repo_root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".venv"))
        base = Path(dirpath)
        for fname in filenames:
            rel = (base / fname).relative_to(repo_root).as_posix()
            if is_forbidden_hook_path(rel):
                findings.append(rel)
    return sorted(set(findings))


def main(argv: Optional[Sequence[str]] = None) -> int:
    root = Path(argv[0]).resolve() if argv else REPO_ROOT
    findings = scan_repo(root)
    if findings:
        for path in findings:
            sys.stderr.write(
                f"FORBIDDEN WORKSPACE HOOK: {path} — keep agent hooks machine-local or in private repos\n"
            )
        return 1
    sys.stdout.write("Workspace-hooks guard OK (no forbidden agent hook configs present).\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
