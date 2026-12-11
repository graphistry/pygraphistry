#!/usr/bin/env python3
"""Keep low-level cuDF APIs behind the GFQL compatibility seam.

The product tree may use pylibcudf only from
``graphistry/compute/gfql/cudf_compat.py``. Product code must not read or mutate
cuDF's process-global ``mode.pandas_compatible`` option. Tests are excluded.
"""

from __future__ import annotations

import ast
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
SCAN_ROOT = REPO_ROOT / "graphistry"
COMPAT_SEAM = "compute/gfql/cudf_compat.py"
EXCLUDED_DIRS = frozenset(("__pycache__", "tests"))
OPTION_FUNCTIONS = frozenset(("set_option", "get_option", "option_context"))
OPTION_KEY = "mode.pandas_compatible"
CUDF_MODULES = frozenset(("cudf", "cudf.options"))
PYLIBCUDF_IMPORT = "pylibcudf"


@dataclass(frozen=True)
class Finding:
    path: str
    line: int
    rule: str
    message: str


def _dotted_name(node: ast.AST) -> Optional[str]:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _dotted_name(node.value)
        return "%s.%s" % (prefix, node.attr) if prefix is not None else None
    return None


def _bindings(tree: ast.Module) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Resolve direct cudf module/function imports, including ordinary aliases."""
    modules: Dict[str, str] = {}
    functions: Dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "cudf" or alias.name.startswith("cudf."):
                    local = alias.asname or alias.name.split(".", 1)[0]
                    canonical = alias.name if alias.asname else alias.name.split(".", 1)[0]
                    modules[local] = canonical
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if module not in CUDF_MODULES:
                continue
            for alias in node.names:
                local = alias.asname or alias.name
                if alias.name == "options" and module == "cudf":
                    modules[local] = "cudf.options"
                elif alias.name in OPTION_FUNCTIONS:
                    functions[local] = module + "." + alias.name
                elif alias.name == "*":
                    for function in OPTION_FUNCTIONS:
                        functions[function] = module + "." + function
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            value = node.value
            targets = node.targets
        elif isinstance(node, ast.AnnAssign):
            value = node.value
            targets = [node.target]
        else:
            continue
        if value is None:
            continue
        canonical = _canonical_callee(value, modules, functions)
        if canonical in CUDF_MODULES:
            for target in targets:
                if isinstance(target, ast.Name):
                    modules[target.id] = canonical
        if canonical not in {
            "cudf.set_option",
            "cudf.get_option",
            "cudf.option_context",
            "cudf.options.set_option",
            "cudf.options.get_option",
            "cudf.options.option_context",
        }:
            continue
        for target in targets:
            if isinstance(target, ast.Name):
                functions[target.id] = canonical
    return modules, functions


def _canonical_callee(
    node: ast.AST, modules: Dict[str, str], functions: Dict[str, str]
) -> Optional[str]:
    if isinstance(node, ast.Name) and node.id in functions:
        return functions[node.id]
    dotted = _dotted_name(node)
    if dotted is None:
        return None
    root, separator, suffix = dotted.partition(".")
    if root in modules:
        return modules[root] + (separator + suffix if separator else "")
    return dotted


def _option_key_names(tree: ast.Module) -> Set[str]:
    names: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            value = node.value
            targets = node.targets
        elif isinstance(node, ast.AnnAssign):
            value = node.value
            targets = [node.target]
        else:
            continue
        if not (isinstance(value, ast.Constant) and value.value == OPTION_KEY):
            continue
        names.update(target.id for target in targets if isinstance(target, ast.Name))
    return names


def _is_option_key(node: ast.AST, names: Set[str]) -> bool:
    return (isinstance(node, ast.Constant) and node.value == OPTION_KEY) or (
        isinstance(node, ast.Name) and node.id in names
    )


def _reads_or_writes_pandas_mode(
    call: ast.Call, modules: Dict[str, str], functions: Dict[str, str], key_names: Set[str]
) -> bool:
    callee = _canonical_callee(call.func, modules, functions)
    if callee not in {
        "cudf.set_option",
        "cudf.get_option",
        "cudf.option_context",
        "cudf.options.set_option",
        "cudf.options.get_option",
        "cudf.options.option_context",
    }:
        return False

    # option_context accepts key/value pairs; the other APIs take one key.
    positions: Iterable[int] = range(0, len(call.args), 2) if callee.endswith("option_context") else (0,)
    if any(position < len(call.args) and _is_option_key(call.args[position], key_names) for position in positions):
        return True
    return any(
        keyword.arg in ("key", "option") and _is_option_key(keyword.value, key_names)
        for keyword in call.keywords
    )


def analyze_source(source: str, relative_path: str) -> List[Finding]:
    """Return stable AST findings for a source path, preserving its supplied root."""
    normalized = relative_path.replace("\\", "/").lstrip("/")
    product_relative = normalized[len("graphistry/"):] if normalized.startswith("graphistry/") else normalized
    is_compat_seam = product_relative == COMPAT_SEAM
    parts = Path(normalized).parts
    if EXCLUDED_DIRS.intersection(parts):
        return []
    try:
        tree = ast.parse(source, filename=normalized)
    except SyntaxError as exc:
        return [Finding(normalized, exc.lineno or 1, "parse", "cannot parse product Python source")]
    except ValueError:
        return [Finding(normalized, 1, "parse", "cannot parse product Python source")]

    modules, functions = _bindings(tree)
    importlib_modules: Set[str] = set()
    import_module_functions: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "importlib":
                    importlib_modules.add(alias.asname or "importlib")
        elif isinstance(node, ast.ImportFrom) and node.module == "importlib":
            for alias in node.names:
                if alias.name == "import_module":
                    import_module_functions.add(alias.asname or alias.name)
    key_names = _option_key_names(tree)
    findings: List[Finding] = []
    for node in ast.walk(tree):
        if not is_compat_seam and isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "pylibcudf" or alias.name.startswith("pylibcudf."):
                    findings.append(Finding(normalized, node.lineno, "pylibcudf", "import belongs in cudf_compat.py"))
        elif not is_compat_seam and isinstance(node, ast.ImportFrom) and (
            node.module == "pylibcudf" or (node.module or "").startswith("pylibcudf.")
        ):
            findings.append(Finding(normalized, node.lineno, "pylibcudf", "import belongs in cudf_compat.py"))
        elif not is_compat_seam and isinstance(node, ast.Attribute) and node.attr in ("to_pylibcudf", "from_pylibcudf"):
            findings.append(Finding(normalized, node.lineno, "pylibcudf", "conversion belongs in cudf_compat.py"))
        elif not is_compat_seam and isinstance(node, ast.Call):
            is_importlib_loader = (
                isinstance(node.func, ast.Name) and node.func.id in import_module_functions
            ) or (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "import_module"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id in importlib_modules
            )
            is_builtin_loader = isinstance(node.func, ast.Name) and node.func.id == "__import__"
            first_arg = node.args[0] if node.args else None
            module_name = first_arg.value if isinstance(first_arg, ast.Constant) else None
            if (
                (is_importlib_loader or is_builtin_loader)
                and isinstance(module_name, str)
                and (module_name == PYLIBCUDF_IMPORT or module_name.startswith(PYLIBCUDF_IMPORT + "."))
            ):
                findings.append(Finding(normalized, node.lineno, "pylibcudf", "dynamic import belongs in cudf_compat.py"))
        if isinstance(node, ast.Call) and _reads_or_writes_pandas_mode(node, modules, functions, key_names):
            findings.append(Finding(normalized, node.lineno, "pandas-compatible-mode", "do not read or mutate cuDF's global pandas-compatible mode"))

    return sorted(findings, key=lambda finding: (finding.line, finding.rule, finding.message))


def iter_source_files(root: Path) -> List[Path]:
    files: List[Path] = []
    for path in root.rglob("*.py"):
        relative = path.relative_to(root)
        if EXCLUDED_DIRS.intersection(relative.parts):
            continue
        files.append(path)
    return sorted(files)


def scan_tree(root: Path) -> List[Finding]:
    findings: List[Finding] = []
    for path in iter_source_files(root):
        relative = "graphistry/" + path.relative_to(root).as_posix()
        findings.extend(analyze_source(path.read_text(encoding="utf-8"), relative))
    return sorted(findings, key=lambda finding: (finding.path, finding.line, finding.rule))


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = list(argv) if argv is not None else sys.argv[1:]
    if args:
        sys.stderr.write("usage: ci_rapids_api_guard.py\n")
        return 2
    findings = scan_tree(SCAN_ROOT)
    if findings:
        for finding in findings:
            sys.stdout.write("%s:%d: %s: %s\n" % (finding.path, finding.line, finding.rule, finding.message))
        sys.stderr.write("RAPIDS API guard: %d finding(s)\n" % len(findings))
        return 1
    sys.stdout.write("RAPIDS API guard: zero policy violations\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
