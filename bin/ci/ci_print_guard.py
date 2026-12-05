#!/usr/bin/env python3
"""Fail when bare ``print()`` calls grow in the library.

Existing calls are grandfathered by per-file count in
``ci_print_guard_baseline.json``. Tests are excluded; any new library file starts
with a zero-call allowance. This keeps CLI and ``__main__`` output that already
exists working while preventing new stdout output from spreading into the
library.
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path
from typing import Dict, List


REPO_ROOT = Path(__file__).resolve().parent.parent.parent
LIBRARY_ROOT = REPO_ROOT / "graphistry"
BASELINE_PATH = Path(__file__).with_name("ci_print_guard_baseline.json")


class GuardError(RuntimeError):
    """Invalid source or baseline data."""


def collect_print_counts(root: Path) -> Dict[str, int]:
    """Count bare ``print(...)`` calls in library modules, excluding tests."""
    counts: Dict[str, int] = {}
    for path in sorted(root.rglob("*.py")):
        if "tests" in path.relative_to(root).parts:
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except (OSError, SyntaxError) as exc:
            raise GuardError(f"Could not parse {path}: {exc}") from exc
        count = sum(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "print"
            for node in ast.walk(tree)
        )
        if count:
            counts[f"{root.name}/{path.relative_to(root).as_posix()}"] = count
    return counts


def check_counts(current: Dict[str, int], baseline: Dict[str, int]) -> List[str]:
    """Report any per-file growth over the committed baseline."""
    failures = []
    for path, count in sorted(current.items()):
        allowed = baseline.get(path, 0)
        if count > allowed:
            failures.append(f"{path}: {count} bare print() calls (baseline {allowed})")
    return failures


def main() -> int:
    try:
        baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
        if not isinstance(baseline, dict) or any(
            not isinstance(path, str) or not isinstance(count, int) or count < 0
            for path, count in baseline.items()
        ):
            raise GuardError(f"Invalid baseline data in {BASELINE_PATH}")
        current = collect_print_counts(LIBRARY_ROOT)
    except (OSError, json.JSONDecodeError, GuardError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    total = sum(current.values())
    print(f"Bare print() calls: {total} across {len(current)} files (per-file baseline)")
    failures = check_counts(current, baseline)
    if failures:
        for failure in failures:
            print(f"ERROR: {failure}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
