#!/usr/bin/env python3
"""Audit central GPU test-lane switches and the unprotected cuDF surface."""

import ast
import os
import sys
from pathlib import Path
from typing import List, Set, Tuple

REPO = Path(__file__).resolve().parent.parent.parent
TESTS = REPO / "graphistry" / "tests"
WORKFLOWS = REPO / ".github" / "workflows"
DEVELOP = REPO / "DEVELOP.md"
CONFTEST = TESTS / "conftest.py"
HELPER = TESTS / "gpu_lanes.py"

FLAG = "TEST_CUDF"
UNPROTECTED_NOTE = "no CI lane executes cuDF"
HELPER_IMPORT = "graphistry.tests.gpu_lanes"


def _contains_flag(node: ast.AST) -> bool:
    return any(isinstance(n, ast.Constant) and n.value == FLAG for n in ast.walk(node))


def _literal_value(node: ast.AST):
    # Python 3.8 wraps subscript expressions in ast.Index and represents
    # None as ast.NameConstant; newer versions expose the literal directly.
    while hasattr(ast, "Index") and isinstance(node, ast.Index):
        node = node.value
    return getattr(node, "value", object())


def _display_path(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(REPO))
    except ValueError:
        return str(path.relative_to(root))


def _is_os_environ(node: ast.AST) -> bool:
    direct = (
        isinstance(node, ast.Attribute)
        and node.attr == "environ"
        and isinstance(node.value, ast.Name)
        and node.value.id == "os"
    )
    imported = (
        isinstance(node, ast.Attribute)
        and node.attr == "environ"
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == "__import__"
        and bool(node.value.args)
        and isinstance(node.value.args[0], ast.Constant)
        and node.value.args[0].value == "os"
    )
    return direct or imported


def _is_environment_read(node: ast.AST, imported_environ: Set[str], imported_getenv: Set[str]) -> bool:
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Attribute) and node.func.attr == "get" and _is_os_environ(node.func.value):
            return bool(node.args) and _contains_flag(node.args[0])
        if isinstance(node.func, ast.Attribute) and node.func.attr == "getenv" and isinstance(node.func.value, ast.Name) and node.func.value.id == "os":
            return bool(node.args) and _contains_flag(node.args[0])
        if isinstance(node.func, ast.Name) and node.func.id in imported_getenv:
            return bool(node.args) and _contains_flag(node.args[0])
        if isinstance(node.func, ast.Attribute) and node.func.attr == "get" and isinstance(node.func.value, ast.Name) and node.func.value.id in imported_environ:
            return bool(node.args) and _contains_flag(node.args[0])
    if isinstance(node, ast.Subscript) and (
        _is_os_environ(node.value)
        or (isinstance(node.value, ast.Name) and node.value.id in imported_environ)
    ):
        return _contains_flag(node.slice)
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], (ast.In, ast.NotIn)):
        return _contains_flag(node.left) and any(_is_os_environ(c) for c in node.comparators)
    return False


def find_flag_reads(root: Path) -> Tuple[List[str], List[str]]:
    """Return raw environment reads and syntax errors, ignoring comments and strings."""
    reads: List[str] = []
    errors: List[str] = []
    for path in sorted(root.rglob("*.py")):
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except SyntaxError as exc:
            errors.append(f"{_display_path(path, root)}: {exc}")
            continue
        if not _contains_flag(tree):
            continue
        imported_environ = {
            alias.asname or alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module == "os"
            for alias in node.names
            if alias.name == "environ"
        }
        imported_getenv = {
            alias.asname or alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module == "os"
            for alias in node.names
            if alias.name == "getenv"
        }
        for node in ast.walk(tree):
            if _is_environment_read(node, imported_environ, imported_getenv):
                reads.append(f"{_display_path(path, root)}:{node.lineno}")
    reads.sort(key=lambda item: (item.rsplit(":", 1)[0], int(item.rsplit(":", 1)[1])))
    return reads, errors


def central_rule_present(conftest: str) -> bool:
    """Require conftest to consume the shared lane constant for both startup rules."""
    try:
        tree = ast.parse(conftest)
    except SyntaxError:
        return False
    imports_helper = any(
        isinstance(node, ast.ImportFrom)
        and node.module == HELPER_IMPORT
        and any(alias.name == "CUDF_LANE" for alias in node.names)
        for node in ast.walk(tree)
    )
    hide_helper = any(
        isinstance(node, ast.FunctionDef)
        and node.name == "_hide_cudf"
        and any(
            isinstance(child, ast.Assign)
            and any(
                isinstance(target, ast.Subscript)
                and isinstance(target.value, ast.Name)
                and target.value.id == "modules"
                and _literal_value(target.slice) == "cudf"
                for target in child.targets
            )
            and _literal_value(child.value) is None
            for child in node.body
        )
        for node in tree.body
    )
    hides_cudf = hide_helper and any(
        isinstance(node, ast.If)
        and isinstance(node.test, ast.UnaryOp)
        and isinstance(node.test.op, ast.Not)
        and isinstance(node.test.operand, ast.Name)
        and node.test.operand.id == "CUDF_LANE"
        and any(
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Name)
            and call.func.id == "_hide_cudf"
            for stmt in node.body
            for call in ast.walk(stmt)
        )
        for node in tree.body
    )
    checks_runtime = any(
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == "pytest_configure"
        and any(
            isinstance(child, ast.If)
            and isinstance(child.test, ast.Name)
            and child.test.id == "CUDF_LANE"
            and any(
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Name)
                and call.func.id == "_check_cudf_runtime"
                for stmt in child.body
                for call in ast.walk(stmt)
            )
            for child in node.body
        )
        for node in tree.body
    )
    return imports_helper and hides_cudf and checks_runtime


def workflows_setting_flag(root: Path) -> List[str]:
    if not root.is_dir():
        return []
    assignments = (f"{FLAG}:", f"{FLAG}=")
    return sorted(
        path.name
        for path in root.glob("*.yml")
        if any(assignment in path.read_text(encoding="utf-8") for assignment in assignments)
    )


def emit(line: str) -> None:
    print(line)  # noqa: T201 -- this is the command-line report
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def main() -> int:
    reads, parse_errors = find_flag_reads(TESTS)
    wired = workflows_setting_flag(WORKFLOWS)
    develop = DEVELOP.read_text(encoding="utf-8")
    failures = [f"test file does not parse: {error}" for error in parse_errors]
    bad_reads = [
        where for where in reads
        if Path(where.split(":", 1)[0]).name not in {"gpu_lanes.py", "conftest.py"}
    ]
    failures.extend(
        f"raw {FLAG} environment read at {where}; use gpu_lanes.py instead"
        for where in bad_reads
    )

    helper = HELPER.read_text(encoding="utf-8") if HELPER.is_file() else ""
    if f'os.environ.get("{FLAG}") == "1"' not in helper:
        failures.append(f"{HELPER.relative_to(REPO)} must define the canonical exact-value {FLAG} lane")

    conftest = CONFTEST.read_text(encoding="utf-8") if CONFTEST.is_file() else ""
    if not central_rule_present(conftest):
        failures.append(
            f"{CONFTEST.relative_to(REPO)} no longer uses CUDF_LANE to hide cudf while the lane is off "
            "and to fail the session if cuDF cannot run"
        )

    note_present = UNPROTECTED_NOTE in develop
    if wired and note_present:
        failures.append(f"workflow(s) {wired} now set {FLAG}; remove the '{UNPROTECTED_NOTE}' note from DEVELOP.md")
    if not wired and not note_present:
        failures.append(f"no workflow sets {FLAG}, so DEVELOP.md must say '{UNPROTECTED_NOTE}'")

    emit(f"raw {FLAG} environment reads outside gpu_lanes.py/conftest.py: {len(bad_reads)}")
    emit(f"workflows setting {FLAG}: {wired or 'NONE -- cuDF tests are not executed by CI'}")
    if failures:
        for failure in failures:
            print(f"ERROR: {failure}", file=sys.stderr)  # noqa: T201 -- command-line error report
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
