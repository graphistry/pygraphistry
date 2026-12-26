#!/usr/bin/env python3
"""CI guardrail for the type-hygiene defect classes that keep coming back in review.

Runs over `graphistry/` (tests excluded, see EXCLUDE_DIRS) using only the stdlib,
so it works unchanged on every interpreter in the `python-lint-types` matrix
(3.8 - 3.14). Invoked from `bin/lint.sh`; see DEVELOP.md "Type hygiene guard".

Checks:

  missing-annotations   parameter / return annotation absent
                        (same ground as ruff ANN001/002/003/201/202/204/205/206)
  explicit-any          `Any` anywhere inside an annotation (superset of ruff ANN401)
  explicit-cast         `cast(...)` / `typing.cast(...)` call
  bare-generic          unsubscripted `list`/`dict`/`List`/`Dict`/... in an annotation
  plottable-setattr     `setattr()` onto a parameter annotated as a Plottable
  plottable-attr-write  `param.attr = ...` onto a parameter annotated as a Plottable
  vocab-str-param       closed-vocabulary parameter (table/kind/direction/how/mode/
                        engine) annotated as plain `str` rather than a `Literal[...]`
  dynamic-attr          call to the builtin `hasattr` / `getattr` / `setattr`: a duck-typed
                        probe mypy cannot narrow. Use the typed helpers in
                        graphistry/Engine.py (is_series_like, is_cudf_series,
                        is_polars_series, is_polars_df), `isinstance`, or a Protocol.
                        A `setattr` already reported as plottable-setattr is not
                        counted again.
                        Also counted: `.__module__` / `.__dict__` access,
                        `type(x).__name__` / `x.__class__.__name__` when the name is tested
                        (a comparison, a lookup key, a match subject, a `startswith`/`endswith`
                        receiver; not a message or log argument), `vars()` and
                        `except AttributeError` (type-sniffing by another name).
  bare-type-ignore      a `# type: ignore` comment without an error code, which silences every
                        error on the line; write `# type: ignore[code]` (and prefer fixing it)
  object-annotation     `object` in a parameter or return annotation, which accepts anything and
                        narrows to nothing; use the real type, a Protocol or a TypeVar. A function
                        that returns a `TypeGuard`/`TypeIs` is exempt (its argument is the thing
                        being tested).

Enforcement is a **per-file count ratchet**: a file may not gain findings relative
to the committed baseline, and a file absent from the baseline must have zero.
Existing debt is grandfathered; new and moved code is held to the rule.

  ./bin/ci/ci_type_hygiene_guard.py                  # check (this is what CI runs)
  ./bin/ci/ci_type_hygiene_guard.py --report         # totals per check, always exit 0
  ./bin/ci/ci_type_hygiene_guard.py --list CHECK     # every current finding for CHECK
  ./bin/ci/ci_type_hygiene_guard.py --update-baseline
  ./bin/ci/ci_type_hygiene_guard.py --strict         # also fail when the baseline has
                                                  # gone stale-loose (time to tighten)

Escape hatch: put `# hygiene-ok` on the reported line, ideally as
`# hygiene-ok: <check-id> -- <reason>`. Suppressed findings are not counted.
"""

from __future__ import annotations

import argparse
import ast
import json
import io
import os
import re
import sys
import tokenize
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple, Union

try:
    from guard_diff import changed_lines, show_file, touched_paths
except ModuleNotFoundError:
    import importlib.util

    _diff_spec = importlib.util.spec_from_file_location(
        "guard_diff", os.path.join(os.path.dirname(__file__), "guard_diff.py")
    )
    if _diff_spec is None or _diff_spec.loader is None:
        raise
    _diff_module = importlib.util.module_from_spec(_diff_spec)
    _diff_spec.loader.exec_module(_diff_module)
    changed_lines = _diff_module.changed_lines
    show_file = _diff_module.show_file
    touched_paths = _diff_module.touched_paths

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCAN_ROOT = os.path.join(REPO_ROOT, "graphistry")
DEFAULT_BASELINE = os.path.join(REPO_ROOT, "bin", "ci", "ci_type_hygiene_baseline.json")

# Tests are excluded to match `mypy.ini` (`exclude = ...|graphistry/tests`).
# Including them would add ~5000 missing-annotation findings from throwaway
# fixtures and drown the signal this guard exists to protect.
EXCLUDE_DIRS = ("__pycache__", "tests")
EXCLUDE_FILES = ("graph_vector_pb2.py", "_version.py", "versioneer.py")

SUPPRESS_MARKER = "hygiene-ok"

CHECKS = (
    "missing-annotations",
    "explicit-any",
    "explicit-cast",
    "bare-generic",
    "plottable-setattr",
    "plottable-attr-write",
    "vocab-str-param",
    "dynamic-attr",
    "bare-type-ignore",
    "object-annotation",
)

DYNAMIC_ATTR_BUILTINS = frozenset(["hasattr", "getattr", "setattr", "vars"])
BARE_TYPE_IGNORE_RE = re.compile(r"#\s*type:\s*ignore(?!\s*\[)")
DYNAMIC_ATTR_ATTRIBUTES = frozenset(["__module__", "__dict__"])
TYPE_GUARD_NAMES = frozenset(["TypeGuard", "TypeIs"])

# Unsubscripted forms of these lose the element type. Abstract shapes
# (Callable/Iterable/Sequence/...) are deliberately excluded: bare `Callable` is
# idiomatic here and flagging it would be noise.
BARE_GENERIC_NAMES = frozenset([
    "list", "dict", "set", "frozenset", "tuple", "type",
    "List", "Dict", "Set", "FrozenSet", "Tuple", "Type",
    "DefaultDict", "Deque", "OrderedDict", "Counter",
])

# Annotations that mean "this argument is a caller-owned graph object".
PLOTTABLE_NAMES = frozenset(["Plottable", "PlotterBase", "Plotter"])

# Parameter names whose vocabulary this repo has already committed to as a
# `Literal` alias somewhere (e.g. `GraphEntityKind = Literal['nodes', 'edges']`
# in graphistry/models/compute/features.py). Deliberately tiny: this is the only
# slice of "should be a Literal" that is mechanically decidable at a precision
# worth a reviewer's time.
VOCAB_PARAM_NAMES = frozenset(["table", "kind", "direction", "how", "mode", "engine"])

# `self`/`cls` are never annotated (ruff dropped ANN101/ANN102 for this reason).
IMPLICIT_PARAMS = frozenset(["self", "cls"])

FUNC_TYPES = (ast.FunctionDef, ast.AsyncFunctionDef)
FuncDef = Union[ast.FunctionDef, ast.AsyncFunctionDef]

CountsByFile = Dict[str, int]
Counts = Dict[str, CountsByFile]


@dataclass(frozen=True)
class Finding:
    check: str
    path: str
    line: int
    message: str
    end_line: Optional[int] = None


def iter_source_files(root: str) -> List[str]:
    out: List[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in EXCLUDE_DIRS)
        for name in sorted(filenames):
            if name.endswith(".py") and name not in EXCLUDE_FILES:
                out.append(os.path.join(dirpath, name))
    return sorted(out)


def rel(path: str) -> str:
    return os.path.relpath(path, REPO_ROOT).replace(os.sep, "/")


def unwrap_annotation(node: Optional[ast.expr]) -> Optional[ast.expr]:
    """Resolve a quoted annotation / forward reference into real AST nodes."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        try:
            return ast.parse(node.value, mode="eval").body
        except SyntaxError:
            return None
    return node


def type_name_is_tested(node: ast.Attribute, parent: Optional[ast.AST]) -> bool:
    """True when a type's name is compared, used as a lookup key, matched on, or prefix-tested (not just reported)."""
    if isinstance(parent, ast.Compare):
        return True
    if isinstance(parent, ast.Subscript):
        return parent.value is not node
    if type(parent).__name__ == "Index":  # Python 3.8 wraps a subscript key in ast.Index
        return True
    if isinstance(parent, ast.Call) and isinstance(parent.func, ast.Attribute):
        return parent.func.attr in ("get", "pop", "setdefault") and node in parent.args
    if isinstance(parent, ast.Attribute):
        return parent.value is node and parent.attr in ("startswith", "endswith")
    return type(parent).__name__ == "Match" and parent.subject is node  # type: ignore[attr-defined]


def top_level_object_names(node: ast.expr) -> Set[int]:
    """ids of `object` Name nodes that are the whole annotation or a member of an Optional/Union/`|` at the top."""
    found: Set[int] = set()

    def visit(n: ast.expr) -> None:
        if isinstance(n, ast.Name) and n.id == "object":
            found.add(id(n))
        elif isinstance(n, ast.BinOp) and isinstance(n.op, ast.BitOr):
            visit(n.left)
            visit(n.right)
        elif isinstance(n, ast.Subscript):
            base = n.value
            base_name = base.id if isinstance(base, ast.Name) else base.attr if isinstance(base, ast.Attribute) else None
            if base_name in ("Optional", "Union"):
                inner = n.slice
                if type(inner).__name__ == "Index":
                    inner = inner.value  # type: ignore[attr-defined]
                for member in (inner.elts if isinstance(inner, ast.Tuple) else [inner]):
                    visit(member)

    visit(node)
    return found


def annotation_idents(node: Optional[ast.expr]) -> Set[str]:
    resolved = unwrap_annotation(node)
    if resolved is None:
        return set()
    idents: Set[str] = set()
    for sub in ast.walk(resolved):
        if isinstance(sub, ast.Name):
            idents.add(sub.id)
        elif isinstance(sub, ast.Attribute):
            idents.add(sub.attr)
    return idents


def is_plain_str(node: Optional[ast.expr]) -> bool:
    resolved = unwrap_annotation(node)
    return isinstance(resolved, ast.Name) and resolved.id == "str"


def root_name(node: ast.expr) -> Optional[str]:
    while isinstance(node, ast.Attribute):
        node = node.value
    return node.id if isinstance(node, ast.Name) else None


def decorator_idents(func: FuncDef) -> Set[str]:
    idents: Set[str] = set()
    for dec in func.decorator_list:
        for sub in ast.walk(dec):
            if isinstance(sub, ast.Name):
                idents.add(sub.id)
            elif isinstance(sub, ast.Attribute):
                idents.add(sub.attr)
    return idents


def parameters(func: FuncDef) -> List[Tuple[str, Optional[ast.expr], int]]:
    """(name, annotation, lineno) for every parameter, star-args included."""
    args = func.args
    out: List[Tuple[str, Optional[ast.expr], int]] = []
    for group in (getattr(args, "posonlyargs", []), args.args, args.kwonlyargs):
        for arg in group:
            out.append((arg.arg, arg.annotation, arg.lineno))
    for extra in (args.vararg, args.kwarg):
        if extra is not None:
            out.append((extra.arg, extra.annotation, extra.lineno))
    return out


def subscript_bases(annotation: ast.expr) -> Set[int]:
    """id()s of nodes that are the base of a subscript, i.e. `List` in `List[int]`."""
    return set(
        id(sub.value) for sub in ast.walk(annotation) if isinstance(sub, ast.Subscript)
    )


def suppressed_lines(source: str) -> Set[int]:
    return set(
        idx + 1
        for idx, line in enumerate(source.splitlines())
        if "#" in line and SUPPRESS_MARKER in line.split("#", 1)[1]
    )


def nested_node_ids(func: FuncDef) -> Set[int]:
    """Nodes belonging to an inner def, so each def is judged on its own body."""
    nested: Set[int] = set()
    for sub in ast.walk(func):
        if isinstance(sub, FUNC_TYPES) and sub is not func:
            for inner in ast.walk(sub):
                nested.add(id(inner))
    return nested


def rebound_builtin_names(tree: ast.AST) -> Set[str]:
    """Names of the probed builtins that the file defines or imports itself (a local
    `def getattr`, `getattr = ...`, `import x as hasattr`, a parameter named so), which
    are then not the builtin and are not flagged."""
    names: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            names.add(node.id)
        elif isinstance(node, ast.arg):
            names.add(node.arg)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                names.add((alias.asname or alias.name).split(".")[0])
    return names & DYNAMIC_ATTR_BUILTINS


def analyze_file(path: str) -> List[Finding]:
    with open(path, "r", encoding="utf-8") as handle:
        source = handle.read()
    try:
        tree = ast.parse(source, filename=path)
    except SyntaxError as exc:
        raise SystemExit("ci_type_hygiene_guard: cannot parse %s: %s" % (rel(path), exc))

    relpath = rel(path)
    skip = suppressed_lines(source)
    findings: List[Finding] = []
    plottable_setattr_calls: Set[int] = set()

    def emit(check: str, line: int, message: str, end_line: Optional[int] = None) -> None:
        if line not in skip:
            findings.append(Finding(check, relpath, line, message, end_line or line))

    for node in ast.walk(tree):
        if not isinstance(node, FUNC_TYPES):
            continue
        func: FuncDef = node
        decorators = decorator_idents(func)
        params = parameters(func)

        # --- class 1: function contracts missing types --------------------
        if "overload" not in decorators:
            for name, ann, line in params:
                if ann is None and name not in IMPLICIT_PARAMS:
                    emit("missing-annotations", line,
                         "parameter `%s` of `%s()` has no type annotation" % (name, func.name))
            if func.returns is None:
                emit("missing-annotations", func.lineno,
                     "`%s()` has no return type annotation" % func.name)

        # --- classes 3a / 4 / 5: annotation shape -------------------------
        slots: List[Tuple[str, Optional[ast.expr], int]] = list(params)
        slots.append(("return", func.returns, func.lineno))
        returns_type_guard = bool(annotation_idents(func.returns) & TYPE_GUARD_NAMES)
        for name, ann, line in slots:
            resolved = unwrap_annotation(ann)
            if resolved is not None:
                bases = subscript_bases(resolved)
                top_objects = top_level_object_names(resolved)
                for sub in ast.walk(resolved):
                    if not isinstance(sub, (ast.Name, ast.Attribute)) or id(sub) in bases:
                        continue
                    ident = sub.id if isinstance(sub, ast.Name) else sub.attr
                    sub_line = getattr(sub, "lineno", line)
                    if ident == "Any":
                        emit("explicit-any", sub_line,
                             "`Any` in the annotation of `%s` in `%s()`; prefer engine-agnostic "
                             "SeriesT/DataFrameT plus a localized `# type: ignore`"
                             % (name, func.name))
                    elif ident in BARE_GENERIC_NAMES:
                        emit("bare-generic", sub_line,
                             "bare `%s` in the annotation of `%s` in `%s()`; parameterize it "
                             "as `%s[...]`" % (ident, name, func.name, ident))
                    elif ident == "object" and id(sub) in top_objects and not returns_type_guard:
                        emit("object-annotation", sub_line,
                             "`object` in the annotation of `%s` in `%s()`; use the real type, a "
                             "Protocol or a TypeVar (a TypeGuard-returning function is exempt)"
                             % (name, func.name))
            if name in VOCAB_PARAM_NAMES and is_plain_str(ann):
                emit("vocab-str-param", line,
                     "`%s: str` in `%s()` names a closed vocabulary; use a `Literal[...]` alias"
                     % (name, func.name))

        # --- class 2: writes onto a caller-owned Plottable ----------------
        plottable_params = set(
            name for name, ann, _line in params
            if name not in IMPLICIT_PARAMS and (annotation_idents(ann) & PLOTTABLE_NAMES)
        )
        if not plottable_params:
            continue
        nested = nested_node_ids(func)
        for sub in ast.walk(func):
            if id(sub) in nested:
                continue
            target: Optional[ast.expr] = None
            check: Optional[str] = None
            label = ""
            if (
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Name)
                and sub.func.id == "setattr"
                and sub.args
            ):
                target, check, label = sub.args[0], "plottable-setattr", "setattr()"
            elif isinstance(sub, ast.Assign):
                for tgt in sub.targets:
                    if isinstance(tgt, ast.Attribute):
                        target, check, label = tgt, "plottable-attr-write", "`.%s =`" % tgt.attr
                        break
            elif isinstance(sub, ast.AugAssign) and isinstance(sub.target, ast.Attribute):
                target = sub.target
                check = "plottable-attr-write"
                label = "`.%s =`" % sub.target.attr
            if target is None or check is None:
                continue
            if root_name(target) in plottable_params:
                if isinstance(sub, ast.Call):
                    plottable_setattr_calls.add(id(sub))
                emit(check, sub.lineno,
                     "%s writes onto `%s`, a caller-owned Plottable parameter of `%s()`; "
                     "return a new object or thread a per-execution cache (see issue #1825)"
                     % (label, root_name(target), func.name))

    # --- class 3b: cast() ------------------------------------------------
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        ident: Optional[str] = None
        if isinstance(node.func, ast.Name):
            ident = node.func.id
        elif isinstance(node.func, ast.Attribute):
            # Only module-qualified typing casts; `expr.cast(dtype)` is a dataframe dtype cast.
            if (isinstance(node.func.value, ast.Name)
                    and node.func.value.id in ("typing", "t", "typing_extensions")):
                ident = node.func.attr
        if ident == "cast":
            emit("explicit-cast", node.lineno,
                 "`cast(...)`; prefer engine-agnostic SeriesT/DataFrameT plus a localized "
                 "`# type: ignore` over `Any` + call-site casts")

    # --- class 6: duck-typed attribute probes ------------------------------
    rebound = rebound_builtin_names(tree)
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in DYNAMIC_ATTR_BUILTINS
            and node.func.id not in rebound
            and id(node) not in plottable_setattr_calls
        ):
            emit("dynamic-attr", node.lineno,
                 "`%s(...)` is an untyped attribute probe; use a typed helper from "
                 "graphistry/Engine.py (is_series_like, is_cudf_series, is_polars_series, "
                 "is_polars_df), `isinstance`, or a Protocol" % node.func.id)

    parents: Dict[int, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parents[id(child)] = parent

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            sniffed = None
            if node.attr in DYNAMIC_ATTR_ATTRIBUTES:
                sniffed = "`.%s`" % node.attr
            elif node.attr == "__name__" and (
                (isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name) and node.value.func.id == "type")
                or (isinstance(node.value, ast.Attribute) and node.value.attr == "__class__")
            ) and type_name_is_tested(node, parents.get(id(node))):
                sniffed = "a type-name comparison (`type(x).__name__` / `x.__class__.__name__`)"
            if sniffed is not None:
                emit("dynamic-attr", node.lineno,
                     "%s sniffs a value's type by attribute; use `isinstance`, a typed guard from "
                     "graphistry/Engine.py, or a Protocol" % sniffed)
        elif isinstance(node, ast.ExceptHandler) and node.type is not None:
            caught = node.type.elts if isinstance(node.type, ast.Tuple) else [node.type]
            if any(isinstance(c, ast.Name) and c.id == "AttributeError" for c in caught):
                emit("dynamic-attr", node.lineno,
                     "`except AttributeError` probes for an attribute by failing; check the type "
                     "(`isinstance`, a typed guard or a Protocol) instead")

    # --- class 7: bare `# type: ignore` -----------------------------------
    try:
        comment_tokens = [
            tok for tok in tokenize.generate_tokens(io.StringIO(source).readline) if tok.type == tokenize.COMMENT
        ]
    except (tokenize.TokenError, IndentationError):
        comment_tokens = []
    for tok in comment_tokens:
        if BARE_TYPE_IGNORE_RE.match(tok.string):
            emit("bare-type-ignore", tok.start[0],
                 "`# type: ignore` without an error code silences every error on the line; "
                 "write `# type: ignore[code]`, or fix the typing")

    return findings


def collect(root: str) -> Tuple[Counts, Dict[str, List[Finding]]]:
    counts: Counts = dict((check, {}) for check in CHECKS)
    by_check: Dict[str, List[Finding]] = dict((check, []) for check in CHECKS)
    for path in iter_source_files(root):
        for finding in analyze_file(path):
            bucket = counts[finding.check]
            bucket[finding.path] = bucket.get(finding.path, 0) + 1
            by_check[finding.check].append(finding)
    return counts, by_check


def load_baseline(path: str) -> Counts:
    if not os.path.exists(path):
        return dict((check, {}) for check in CHECKS)
    with open(path, "r", encoding="utf-8") as handle:
        raw = json.load(handle)
    checks = raw.get("checks", {})
    return dict((check, dict(checks.get(check, {}))) for check in CHECKS)


def write_baseline(path: str, counts: Counts) -> None:
    payload = {
        "_comment": (
            "Per-file ratchet for bin/ci/ci_type_hygiene_guard.py. Counts may shrink, never "
            "grow; a file absent here must have zero findings. Regenerate with "
            "`./bin/ci/ci_type_hygiene_guard.py --update-baseline` and explain the delta in "
            "the PR description."
        ),
        "checks": dict((check, dict(sorted(counts[check].items()))) for check in CHECKS),
    }
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=False)
        handle.write("\n")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--baseline", default=DEFAULT_BASELINE)
    parser.add_argument("--update-baseline", action="store_true")
    parser.add_argument("--report", action="store_true", help="print totals, always exit 0")
    parser.add_argument("--list", dest="list_check", metavar="CHECK", default=None,
                        help="print every current finding for CHECK")
    parser.add_argument("--strict", action="store_true",
                        help="also fail when the baseline is looser than reality")
    parser.add_argument(
        "--diff", metavar="BASE",
        help="fail on findings intersecting added/modified lines since BASE",
    )
    parser.add_argument(
        "--strict-touched", metavar="BASE",
        help="require lowered counts in touched files to be recorded in this PR baseline",
    )
    args = parser.parse_args(argv)

    counts, by_check = collect(SCAN_ROOT)

    if args.list_check is not None:
        if args.list_check not in CHECKS:
            parser.error("unknown check %r; pick one of: %s"
                         % (args.list_check, ", ".join(CHECKS)))
        rows = sorted(by_check[args.list_check], key=lambda f: (f.path, f.line))
        for finding in rows:
            print("%s:%d: %s" % (finding.path, finding.line, finding.message))
        print("-- %d finding(s) for %s" % (len(rows), args.list_check))
        return 0

    if args.report:
        print("type-hygiene report (graphistry/, tests excluded)")
        for check in CHECKS:
            print("  %-22s %5d finding(s) across %3d file(s)"
                  % (check, sum(counts[check].values()), len(counts[check])))
        return 0

    if args.update_baseline:
        write_baseline(args.baseline, counts)
        print("wrote %s" % rel(args.baseline))
        for check in CHECKS:
            print("  %-22s %5d" % (check, sum(counts[check].values())))
        return 0

    baseline = load_baseline(args.baseline)
    diff_failures: List[str] = []
    if args.diff:
        changed = changed_lines(REPO_ROOT, args.diff)
        if changed is None:
            print("Type-hygiene diff guard skipped: base %r is unavailable." % args.diff)
        else:
            for check in CHECKS:
                for finding in by_check[check]:
                    lines = changed.get(finding.path, set())
                    end_line = finding.end_line or finding.line
                    if any(line in lines for line in range(finding.line, end_line + 1)):
                        diff_failures.append("%s:%d: %s" % (finding.path, finding.line, finding.message))
    touched_failures: List[str] = []
    if args.strict_touched:
        paths = touched_paths(REPO_ROOT, args.strict_touched)
        baseline_relpath = os.path.relpath(args.baseline, REPO_ROOT).replace(os.sep, "/")
        raw = show_file(REPO_ROOT, args.strict_touched, baseline_relpath)
        if paths is None or raw is None:
            print("Type-hygiene strict-touched skipped: base %r or its baseline is unavailable." % args.strict_touched)
        else:
            try:
                base_checks = json.loads(raw).get("checks", {})
            except (TypeError, ValueError):
                base_checks = {}
            for check in CHECKS:
                base_files = base_checks.get(check, {})
                for path in sorted(paths):
                    now = counts[check].get(path, 0)
                    before = base_files.get(path, 0)
                    recorded = baseline[check].get(path, 0)
                    if now < before and recorded != now:
                        touched_failures.append(
                            "%s: %s fell from %d to %d, but this PR baseline records %d; "
                            "run ./bin/ci/ci_type_hygiene_guard.py --update-baseline "
                            "and commit the regenerated baseline"
                            % (check, path, before, now, recorded)
                        )
    regressions: List[str] = []
    slack: List[str] = []
    for check in CHECKS:
        current = counts[check]
        allowed = baseline[check]
        for path in sorted(set(current) | set(allowed)):
            now = current.get(path, 0)
            cap = allowed.get(path, 0)
            if now > cap:
                regressions.append("%s: %s has %d finding(s); baseline allows %d"
                                   % (check, path, now, cap))
                for finding in sorted(by_check[check], key=lambda f: f.line):
                    if finding.path == path:
                        regressions.append("    %s:%d: %s"
                                           % (path, finding.line, finding.message))
            elif now < cap:
                slack.append("%s: %s now %d (baseline %d)" % (check, path, now, cap))

    if diff_failures:
        print("Type-hygiene diff guard FAILED - findings intersect added/modified lines:\n")
        for line in diff_failures:
            print("  " + line)
    if touched_failures:
        print("Type-hygiene strict-touched guard FAILED:\n")
        for line in touched_failures:
            print("  " + line)
    if diff_failures or touched_failures:
        if regressions:
            print("Baseline ratchet failures also detected:")
            for line in regressions:
                print("  " + line)
        return 1
    if regressions:
        print("Type-hygiene guard FAILED - findings above the committed baseline:\n")
        for line in regressions:
            print("  " + line)
        print("\nFix the finding, or - if it is genuinely correct - annotate that line with")
        print("`# hygiene-ok: <check> -- <reason>`. Raising a cap via --update-baseline is")
        print("not the intended remedy; see DEVELOP.md \"Type hygiene guard\".")
        return 1

    total = sum(sum(counts[check].values()) for check in CHECKS)
    print("Type-hygiene guard OK (%d grandfathered finding(s), no growth)." % total)
    if slack:
        print("%d file(s) now below baseline; run --update-baseline to lock the improvement."
              % len(slack))
        if args.strict:
            for line in slack:
                print("  " + line)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
