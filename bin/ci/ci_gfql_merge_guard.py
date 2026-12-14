#!/usr/bin/env python3
"""Require GFQL joins to use the integer-payload-safe merge helper."""

from __future__ import annotations

import ast
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
SCAN_ROOT = REPO_ROOT / "graphistry" / "compute" / "gfql"
HELPER = "merge.py"
FORBIDDEN_HOW = frozenset(("left", "outer", "right"))
SAFE_HOW = frozenset(("inner", "cross"))
MODULE_MERGE_NAMES = frozenset(("cudf", "pd", "pandas"))


@dataclass(frozen=True)
class Finding:
    path: str
    line: int
    how: str


def _mode_expression(node: ast.AST) -> Tuple[str, bool]:
    """Return a known unsafe mode or whether the expression is dynamic."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        mode = node.value.lower()
        return (mode, False) if mode in FORBIDDEN_HOW else ("", mode not in SAFE_HOW)
    if isinstance(node, ast.IfExp):
        left_mode, left_dynamic = _mode_expression(node.body)
        right_mode, right_dynamic = _mode_expression(node.orelse)
        unsafe = left_mode or right_mode
        return unsafe, bool(left_dynamic or right_dynamic) if not unsafe else False
    return "", True


def _constant_string(node: ast.AST) -> Optional[str]:
    """Resolve a string literal, including concatenated literal keys."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if (
        isinstance(node, ast.BinOp)
        and isinstance(node.op, ast.Add)
        and isinstance(node.left, ast.Constant)
        and isinstance(node.left.value, str)
        and isinstance(node.right, ast.Constant)
        and isinstance(node.right.value, str)
    ):
        return node.left.value + node.right.value
    return None


def _literal_kwargs_how(node: ast.AST) -> Tuple[Optional[str], bool]:
    """Inspect a literal **dict; unknown or computed keys may override mode."""
    if not isinstance(node, ast.Dict):
        return None, True
    dynamic = False
    for key, value in zip(node.keys, node.values):
        if key is None:
            dynamic = True
            continue
        key_name = _constant_string(key)
        if key_name is None:
            if isinstance(key, ast.Constant):
                continue
            dynamic = True
            continue
        if key_name == "how":
            unsafe, expression_dynamic = _mode_expression(value)
            if unsafe:
                return unsafe, False
            dynamic = dynamic or expression_dynamic
    return None, dynamic


def _method_is_module_merge(func: ast.Attribute) -> bool:
    value = func.value
    return isinstance(value, ast.Name) and value.id in MODULE_MERGE_NAMES


def _merge_how(call: ast.Call, func: ast.Attribute) -> Optional[str]:
    """Return unsafe or dynamic mode; None means proven safe/default inner."""
    module_merge = _method_is_module_merge(func)
    how_index = 2 if module_merge else 1
    dynamic = False

    if len(call.args) > how_index:
        unsafe, expression_dynamic = _mode_expression(call.args[how_index])
        if unsafe:
            return unsafe
        dynamic = dynamic or expression_dynamic
    for index, arg in enumerate(call.args):
        if isinstance(arg, ast.Starred) and index <= how_index:
            dynamic = True

    for keyword in call.keywords:
        if keyword.arg == "how":
            unsafe, expression_dynamic = _mode_expression(keyword.value)
            if unsafe:
                return unsafe
            dynamic = dynamic or expression_dynamic
        elif keyword.arg is None:
            unsafe, kwargs_dynamic = _literal_kwargs_how(keyword.value)
            if unsafe:
                return unsafe
            dynamic = dynamic or kwargs_dynamic

    return "dynamic" if dynamic else None


def analyze_source(source: str, relative_path: str) -> List[Finding]:
    """Find unsafe or unproven merge modes outside the shared helper."""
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
        how = _merge_how(node, node.func)
        if how is not None:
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
                "%s:%d: direct or dynamic .merge() mode %r is not proven safe; "
                "use gfql_merge_preserve_integer_payloads()\n" % (finding.path, finding.line, finding.how)
            )
        return 1
    sys.stdout.write("GFQL merge guard OK (no unsafe or dynamic direct .merge() calls).\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
