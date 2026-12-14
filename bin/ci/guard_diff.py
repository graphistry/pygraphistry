#!/usr/bin/env python3
"""Shared git-diff helpers for source ratchet guards."""

from __future__ import annotations

import re
import subprocess
from typing import Dict, List, Optional, Set, Tuple

HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")


def _git(root: str, *args: str) -> Optional[str]:
    try:
        return subprocess.check_output(
            ["git", "-C", root] + list(args),
            stderr=subprocess.DEVNULL,
            universal_newlines=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None


def available_base(root: str, base: str) -> bool:
    return _git(root, "rev-parse", "--verify", base + "^{commit}") is not None


def changed_lines(root: str, base: str, pathspec: str = "graphistry") -> Optional[Dict[str, Set[int]]]:
    """Return added/modified new-side lines, or None when base/diff is unavailable."""
    if not available_base(root, base):
        return None
    diff = _git(root, "diff", "--no-ext-diff", "--unified=0", "--find-renames", base, "--", pathspec)
    if diff is None:
        return None
    out: Dict[str, Set[int]] = {}
    path: Optional[str] = None
    for line in diff.splitlines():
        if line.startswith("+++ b/"):
            path = line[6:]
            out.setdefault(path, set())
        elif line.startswith("+++ "):
            path = None
        elif line.startswith("@@ ") and path is not None:
            match = HUNK_RE.match(line)
            if match is None:
                continue
            start = int(match.group(1))
            count = int(match.group(2) or "1")
            if count:
                out[path].update(range(start, start + count))
    return out


def touched_paths(root: str, base: str, pathspec: str = "graphistry") -> Optional[Set[str]]:
    """Return old and new path names touched by a diff, or None when unavailable."""
    if not available_base(root, base):
        return None
    result = _git(root, "diff", "--name-status", "--find-renames", base, "--", pathspec)
    if result is None:
        return None
    paths: Set[str] = set()
    for line in result.splitlines():
        parts = line.split("\t")
        if len(parts) == 2:
            paths.add(parts[1])
        elif len(parts) == 3:
            paths.update(parts[1:])
    return paths


def show_file(root: str, base: str, path: str) -> Optional[str]:
    """Read one tracked file from base; None means absent or unavailable."""
    return _git(root, "show", "%s:%s" % (base, path))
