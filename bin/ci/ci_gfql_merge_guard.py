#!/usr/bin/env python3
"""Require GFQL outer joins to use the integer-payload-safe merge helper."""

from __future__ import annotations

import ast
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
SCAN_ROOT = REPO_ROOT / "graphistry" / "compute" / "gfql"
HELPER = "merge.py"
FORBIDDEN_HOW = frozenset(("left", "outer", "right"))


@dataclass(frozen=True)
class Finding:
    path: str
    line: int
    how: str


def _merge_how(call: ast.Call) -> Optional[str]:
    for keyword in call.keywords:
        if keyword.arg == "how" and isinstance(keyword.value, ast.Constant) and isinstance(keyword.value.value, str):
            return keyword.value.value.lower()
    if len(call.args) > 1 and isinstance(call.args[1], ast.Constant) and isinstance(call.args[1].value, str):
        return call.args[1].value.lower()
    return None


def analyze_source(source: str, relative_path: str) -> List[Finding]:
    """Find direct DataFrame.merge outer-join calls outside the shared helper."""
    normalized = relative_path.replace("\\", "/").lstrip("/")
    if normalized == "graphistry/compute/gfql/merge.py" or normalized == "compute/gfql/merge.py":
        return []
    try:
        tree = ast.parse(source, filename=normalized)
    except (SyntaxError, ValueError):
        return [Finding(normalized, 1, "parse")]

    findings: List[Finding] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute) or node.func.attr != "merge":
            continue
        how = _merge_how(node)
        if how in FORBIDDEN_HOW:
            findings.append(Finding(normalized, node.lineno, how))
    return sorted(findings, key=lambda finding: (finding.line, finding.how))


def scan_tree(root: Path) -> List[Finding]:
    findings: List[Finding] = []
    for path in sorted(root.rglob("*.py")):
        relative = path.relative_to(root)
        if "tests" in relative.parts or relative.as_posix() == HELPER:
            continue
        findings.extend(analyze_source(path.read_text(encoding="utf-8"), "graphistry/compute/gfql/" + relative.as_posix()))
    return sorted(findings, key=lambda finding: (finding.path, finding.line, finding.how))


def main() -> int:
    findings = scan_tree(SCAN_ROOT)
    if findings:
        for finding in findings:
            sys.stderr.write(
                "%s:%d: direct .merge(how=%r) can widen nullable integer payloads; "
                "use gfql_merge_preserve_integer_payloads()\n" % (finding.path, finding.line, finding.how)
            )
        return 1
    sys.stdout.write("GFQL merge guard OK (no direct left/outer/right .merge() calls).\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
