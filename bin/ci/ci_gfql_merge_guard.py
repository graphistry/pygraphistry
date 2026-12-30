#!/usr/bin/env python3
"""Require GFQL and guarded plugin joins to use the integer-payload-safe merge helper."""

from __future__ import annotations

import ast
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
SCAN_ROOT = REPO_ROOT / "graphistry" / "compute" / "gfql"
SCAN_TARGETS: Tuple[str, ...] = (
    "graphistry/compute/gfql",
    "graphistry/compute/dataframe",
    "graphistry/compute/gfql_unified.py",
    "graphistry/compute/gfql_fast_paths.py",
    "graphistry/compute/chain.py",
    "graphistry/plugins/igraph.py",
    "graphistry/plugins/graphviz.py",
)
HELPER = "merge.py"
FORBIDDEN_HOW = frozenset(("left", "outer", "right"))
SAFE_HOW = frozenset(("inner", "cross"))
MODULE_MERGE_NAMES = frozenset(("cudf", "pd", "pandas"))
EXEMPT_COMMENT_RE = re.compile(r"#\s*gfql-merge-guard-ok:\s*\S")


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
            kwargs_unsafe, kwargs_dynamic = _literal_kwargs_how(keyword.value)
            if kwargs_unsafe:
                return kwargs_unsafe
            dynamic = dynamic or kwargs_dynamic

    return "dynamic" if dynamic else None


def _has_documented_exemption(lines: List[str], node: ast.Call) -> bool:
    """Return True when the call span or immediately preceding comment carries '# gfql-merge-guard-ok: <reason>'."""
    start = max(1, node.lineno)
    end = max(start, getattr(node, "end_lineno", start) or start)
    for line_no in range(start, min(end, len(lines)) + 1):
        if EXEMPT_COMMENT_RE.search(lines[line_no - 1]):
            return True
    if start > 1:
        prev = lines[start - 2].strip()
        if prev.startswith("#") and EXEMPT_COMMENT_RE.search(prev):
            return True
    return False


def analyze_source(source: str, relative_path: str) -> List[Finding]:
    """Find unsafe or unproven merge modes outside the shared helper."""
    normalized = relative_path.replace("\\", "/").lstrip("/")
    if normalized == "graphistry/compute/gfql/merge.py" or normalized == "compute/gfql/merge.py":
        return []
    try:
        tree = ast.parse(source, filename=normalized)
    except (SyntaxError, ValueError):
        return [Finding(normalized, 1, "parse")]

    lines = source.splitlines()
    findings: List[Finding] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute) or node.func.attr != "merge":
            continue
        how = _merge_how(node, node.func)
        if how is not None and not _has_documented_exemption(lines, node):
            findings.append(Finding(normalized, node.lineno, how))
    return sorted(findings, key=lambda finding: (finding.line, finding.how))


def scan_tree(root: Path, prefix: str = "graphistry/compute/gfql/") -> List[Finding]:
    findings: List[Finding] = []
    for path in sorted(root.rglob("*.py")):
        relative = path.relative_to(root)
        if "tests" in relative.parts or (prefix == "graphistry/compute/gfql/" and relative.as_posix() == HELPER):
            continue
        findings.extend(analyze_source(path.read_text(encoding="utf-8"), prefix + relative.as_posix()))
    return sorted(findings, key=lambda finding: (finding.path, finding.line, finding.how))


def scan_repo(repo_root: Path) -> List[Finding]:
    """Scan all guarded GFQL directories, sibling GFQL modules, and guarded plugins."""
    findings: List[Finding] = []
    for target in SCAN_TARGETS:
        path = repo_root / target
        if not path.exists():
            continue
        if path.is_dir():
            findings.extend(scan_tree(path, prefix=target.rstrip("/") + "/"))
        elif path.is_file():
            findings.extend(analyze_source(path.read_text(encoding="utf-8"), target))
    return sorted(findings, key=lambda finding: (finding.path, finding.line, finding.how))


def verify_pandas_precision_oracle(require_pandas: bool = False) -> List[str]:
    """Run a pandas precision oracle against the shared helper so a wrapper name alone cannot pass."""
    repo_root_str = str(REPO_ROOT)
    if repo_root_str not in sys.path:
        sys.path.insert(0, repo_root_str)

    try:
        import pandas as pd
    except ModuleNotFoundError:
        if require_pandas:
            return ["pandas is required to run the precision oracle"]
        return []
    from graphistry.Engine import Engine
    from graphistry.compute.gfql.merge import gfql_merge_preserve_integer_payloads

    failures: List[str] = []
    cases = [
        (2**53 + 3, "int64"),
        (-(2**53 + 3), "int64"),
        (2**64 - 1, "uint64"),
    ]
    for value, dtype in cases:
        left = pd.DataFrame({"eid": [1, 2, 1]})
        right = pd.DataFrame({"eid": [1], "v": pd.Series([value], dtype=dtype)})
        joined = gfql_merge_preserve_integer_payloads(left, right, on="eid", how="left", engine=Engine.PANDAS)
        if int(joined["v"].iloc[0]) != value or not pd.isna(joined["v"].iloc[1]):
            failures.append(f"left merge oracle failed for {dtype} {value}: got {joined['v'].tolist()!r}")

        r_left = pd.DataFrame({"eid": [1], "v": pd.Series([value], dtype=dtype)})
        r_right = pd.DataFrame({"eid": [1, 2]})
        r_joined = gfql_merge_preserve_integer_payloads(r_left, r_right, on="eid", how="right", engine=Engine.PANDAS)
        if int(r_joined["v"].iloc[0]) != value or not pd.isna(r_joined["v"].iloc[1]):
            failures.append(f"right merge oracle failed for {dtype} {value}: got {r_joined['v'].tolist()!r}")

        o_left = pd.DataFrame({"eid": [1, 2], "lv": pd.Series([value, value], dtype=dtype)})
        o_right = pd.DataFrame({"eid": [1, 3], "rv": pd.Series([value, value], dtype=dtype)})
        o_joined = gfql_merge_preserve_integer_payloads(o_left, o_right, on="eid", how="outer", engine=Engine.PANDAS)
        by_eid = o_joined.set_index("eid")
        if (
            int(by_eid.loc[1, "lv"]) != value
            or int(by_eid.loc[1, "rv"]) != value
            or not pd.isna(by_eid.loc[3, "lv"])
            or not pd.isna(by_eid.loc[2, "rv"])
        ):
            failures.append(f"outer merge oracle failed for {dtype} {value}")
    return failures


def main() -> int:
    findings = scan_repo(REPO_ROOT)
    oracle_failures = verify_pandas_precision_oracle()
    if findings:
        for finding in findings:
            sys.stderr.write(
                "%s:%d: direct or dynamic .merge() mode %r is not proven safe; "
                "use gfql_merge_preserve_integer_payloads()\n" % (finding.path, finding.line, finding.how)
            )
    if oracle_failures:
        for failure in oracle_failures:
            sys.stderr.write("pandas precision oracle failed: %s\n" % failure)
    if findings or oracle_failures:
        return 1
    sys.stdout.write("GFQL merge guard OK (no unsafe or dynamic direct .merge() calls; pandas precision oracle passed).\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
