"""Verify CI workflow artifact producers cover every selected consumer across narrow and broad PRs."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
CI_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "ci.yml"


def _parse_jobs(ci_text: str) -> Dict[str, Tuple[List[str], str]]:
    jobs: Dict[str, Tuple[List[str], str]] = {}
    lines = ci_text.splitlines()
    in_jobs = False
    cur_job: Optional[str] = None
    cur_needs: List[str] = []
    cur_if: str = "success()"
    in_needs_list = False

    def _flush() -> None:
        if cur_job is not None:
            jobs[cur_job] = (list(cur_needs), cur_if)

    for line in lines:
        if line == "jobs:":
            in_jobs = True
            continue
        if not in_jobs:
            continue
        job_m = re.match(r"^  ([a-zA-Z0-9_-]+):\s*$", line)
        if job_m:
            _flush()
            cur_job = job_m.group(1)
            cur_needs = []
            cur_if = "success()"
            in_needs_list = False
            continue
        if cur_job is None:
            continue
        if in_needs_list:
            item_m = re.match(r"^      -\s+([a-zA-Z0-9_-]+)\s*$", line)
            if item_m:
                cur_needs.append(item_m.group(1))
                continue
            in_needs_list = False
        if line.startswith("    needs:"):
            rest = line[len("    needs:") :].strip()
            if not rest:
                in_needs_list = True
            elif rest.startswith("[") and rest.endswith("]"):
                cur_needs = [x.strip() for x in rest[1:-1].split(",") if x.strip()]
            else:
                cur_needs = [rest]
        elif line.startswith("    if:"):
            cur_if = line[len("    if:") :].strip()
    _flush()
    return jobs


def _parse_filter_rules(ci_text: str) -> Tuple[Dict[str, List[str]], Dict[str, List[str]]]:
    filter_start = ci_text.index("emit() {")
    filter_end = ci_text.index('cat "$filter_summary"')
    filter_block = ci_text[filter_start:filter_end]
    joined = re.sub(r"\\\n\s*", " ", filter_block)

    emit_rules: Dict[str, List[str]] = {}
    emit_only_rules: Dict[str, List[str]] = {}
    for line in joined.splitlines():
        stripped = line.strip()
        if stripped.startswith("emit "):
            tokens = [a or b for a, b in re.findall(r"'([^']+)'|(\S+)", stripped)]
            emit_rules[tokens[1]] = tokens[2:]
        elif stripped.startswith("emit_only "):
            tokens = [a or b for a, b in re.findall(r"'([^']+)'|(\S+)", stripped)]
            emit_only_rules[tokens[1]] = tokens[2:]
    return emit_rules, emit_only_rules


def _eval_flags(
    files: Sequence[str],
    emit_rules: Dict[str, List[str]],
    emit_only_rules: Dict[str, List[str]],
    *,
    docs_only_latest: bool = False,
) -> Dict[str, bool]:
    flags: Dict[str, bool] = {}
    for key, pats in emit_rules.items():
        flags[key] = any(re.search(pat, path) for path in files for pat in pats)
    for key, pats in emit_only_rules.items():
        flags[key] = bool(files) and all(any(re.search(pat, path) for pat in pats) for path in files)
    flags["narrow_python_only"] = any(flags[key] for key in emit_only_rules)
    flags["docs_only_latest"] = docs_only_latest
    return flags


def _eval_bool_tokens(tokens: List[str]) -> bool:
    pos = 0

    def parse_or() -> bool:
        nonlocal pos
        val = parse_and()
        while pos < len(tokens) and tokens[pos] == "||":
            pos += 1
            rhs = parse_and()
            val = val or rhs
        return val

    def parse_and() -> bool:
        nonlocal pos
        val = parse_not()
        while pos < len(tokens) and tokens[pos] == "&&":
            pos += 1
            rhs = parse_not()
            val = val and rhs
        return val

    def parse_not() -> bool:
        nonlocal pos
        if pos < len(tokens) and tokens[pos] == "!":
            pos += 1
            return not parse_not()
        return parse_atom()

    def parse_atom() -> bool:
        nonlocal pos
        tok = tokens[pos]
        if tok == "(":
            pos += 1
            val = parse_or()
            assert tokens[pos] == ")"
            pos += 1
            return val
        pos += 1
        if tok == "true":
            return True
        if tok == "false":
            return False
        raise ValueError(f"Unexpected token: {tok!r}")

    result = parse_or()
    assert pos == len(tokens), f"Unparsed tokens: {tokens[pos:]}"
    return result


def _eval_gh_expr(
    expr: str,
    flags: Dict[str, bool],
    job_results: Dict[str, str],
    event_name: str,
) -> bool:
    s = expr.strip()
    if s.startswith("${{") and s.endswith("}}"):
        s = s[3:-2].strip()

    s = s.replace("always()", "true")
    s = s.replace("success()", "true")
    s = s.replace("cancelled()", "false")
    s = re.sub(r"github\.event_name\s*==\s*'([^']+)'", lambda m: "true" if event_name == m.group(1) else "false", s)
    s = re.sub(r"github\.event_name\s*!=\s*'([^']+)'", lambda m: "true" if event_name != m.group(1) else "false", s)
    s = re.sub(
        r"needs\.changes\.outputs\.([a-zA-Z0-9_]+)\s*==\s*'true'",
        lambda m: "true" if flags.get(m.group(1), False) else "false",
        s,
    )
    s = re.sub(
        r"needs\.changes\.outputs\.([a-zA-Z0-9_]+)\s*!=\s*'true'",
        lambda m: "true" if not flags.get(m.group(1), False) else "false",
        s,
    )
    s = re.sub(
        r"needs\.([a-zA-Z0-9_-]+)\.result\s*==\s*'([^']+)'",
        lambda m: "true" if job_results.get(m.group(1), "skipped") == m.group(2) else "false",
        s,
    )
    s = re.sub(
        r"needs\.([a-zA-Z0-9_-]+)\.result\s*!=\s*'([^']+)'",
        lambda m: "true" if job_results.get(m.group(1), "skipped") != m.group(2) else "false",
        s,
    )
    tokens = re.findall(r"&&|\|\||[()!]|true|false", s)
    return _eval_bool_tokens(tokens)


def _simulate_workflow(
    ci_path: Path,
    files: Sequence[str],
    *,
    event_name: str = "pull_request",
    docs_only_latest: bool = False,
    forced_results: Optional[Dict[str, str]] = None,
) -> Tuple[Dict[str, bool], Dict[str, str]]:
    ci_text = ci_path.read_text(encoding="utf-8")
    emit_rules, emit_only_rules = _parse_filter_rules(ci_text)
    flags = _eval_flags(files, emit_rules, emit_only_rules, docs_only_latest=docs_only_latest)
    jobs_cfg = _parse_jobs(ci_text)
    overrides = forced_results or {}

    results: Dict[str, str] = {"changes": "success"}
    pending = [name for name in jobs_cfg if name != "changes"]
    while pending:
        progressed = False
        for name in list(pending):
            needs, raw_if = jobs_cfg[name]
            if not all(dep in results for dep in needs):
                continue
            uses_always = "always()" in raw_if or "cancelled()" in raw_if
            if not uses_always and any(results[dep] != "success" for dep in needs):
                results[name] = "skipped"
            else:
                ran = _eval_gh_expr(raw_if, flags, results, event_name)
                if ran:
                    results[name] = overrides.get(name, "success")
                else:
                    results[name] = "skipped"
            pending.remove(name)
            progressed = True
        assert progressed, f"Cyclic or unresolved needs in workflow: {pending}"
    return flags, results


CONTROL_CASES: List[Tuple[str, List[str]]] = [
    ("pr3301_pr3309_neo4j_bolt", ["CHANGELOG.md", "graphistry/bolt_util.py", "graphistry/tests/test_bolt_util.py"]),
    ("neo4j_docker_only", ["docker/test-cpu-local-neo4j-only.sh"]),
    ("schema_json_only", ["schemas/gfql.schema.json"]),
    ("schema_py_only", ["graphistry/schema.py"]),
    ("schema_rst_only", ["docs/source/gfql/schema.rst"]),
    ("docs_test_rst_only", ["docs/source/gfql/builtin_calls.rst"]),
    ("networkx_docs_only", ["docs/source/api/plugins/compute/networkx.rst"]),
    ("build_manifest_only", ["MANIFEST.in"]),
    ("build_py_typed_only", ["CHANGELOG.md", "graphistry/py.typed"]),
    ("benchmarks_readme_only", ["benchmarks/gfql/README.md"]),
    ("benchmarks_py_only", ["CHANGELOG.md", "benchmarks/gfql/bench.py"]),
    ("plugin_igraph_only", ["CHANGELOG.md", "graphistry/plugins/igraph.py", "graphistry/tests/plugins/test_igraph.py"]),
    ("graphviz_only", ["CHANGELOG.md", "graphistry/plotter.py", "graphistry/tests/test_graphviz.py"]),
    ("gfql_only", ["CHANGELOG.md", "graphistry/compute/gfql/merge.py"]),
    ("mixed_core_and_plugin", ["CHANGELOG.md", "graphistry/PlotterBase.py", "graphistry/plugins/igraph.py"]),
    ("core_only", ["CHANGELOG.md", "graphistry/pygraphistry.py"]),
    ("docs_only", ["CHANGELOG.md", "README.md", "test/db/tigergraph/README.md"]),
]


@pytest.mark.parametrize(("case_name", "files"), CONTROL_CASES, ids=[c[0] for c in CONTROL_CASES])
def test_every_selected_consumer_has_its_artifact_producers(case_name: str, files: List[str]) -> None:
    flags, results = _simulate_workflow(CI_WORKFLOW, files, event_name="pull_request")

    if results["changed-line-coverage"] == "success":
        assert results["generate-lockfiles"] == "success", f"{case_name}: missing lockfiles"
        assert results["test-core-python"] == "success", f"{case_name}: missing python-coverage-core-py3.14"
        assert results["test-gfql-core"] == "success", f"{case_name}: missing gfql-coverage-audit-py3.12"
        assert results["test-polars"] == "success", f"{case_name}: missing polars-coverage-py3.12"

    if case_name == "pr3301_pr3309_neo4j_bolt":
        assert results["changed-line-coverage"] == "success"
        assert results["test-core-python"] == "success"

    if case_name == "docs_only":
        assert results["generate-lockfiles"] == "skipped"
        assert results["changed-line-coverage"] == "skipped"
        assert results["test-core-python"] == "skipped"

    if flags["docs_test"]:
        assert results["generate-lockfiles"] == "success", f"{case_name}: test-cpu-backend-doc-examples needs lockfiles"
        assert results["test-cpu-backend-doc-examples"] == "success"
    if flags["benchmarks"]:
        assert results["generate-lockfiles"] == "success", f"{case_name}: gfql-benchmarks needs lockfiles"
        assert results["gfql-benchmarks"] == "success"


def test_changed_line_coverage_keeps_strict_threshold_and_event_semantics() -> None:
    ci_text = CI_WORKFLOW.read_text(encoding="utf-8")
    assert "--min-percent 80" in ci_text

    for event_name in ("push", "workflow_dispatch", "schedule"):
        _, results = _simulate_workflow(CI_WORKFLOW, ["graphistry/pygraphistry.py"], event_name=event_name)
        assert results["changed-line-coverage"] == "skipped"
        assert results["generate-lockfiles"] == "success"
        assert results["test-core-python"] == "success"
        assert results["test-gfql-core"] == "success"
        assert results["test-polars"] == "success"


def test_changed_line_coverage_skips_instead_of_artifact_crash_when_producer_fails() -> None:
    for failing_producer in ("test-core-python", "test-gfql-core", "test-polars", "generate-lockfiles"):
        _, results = _simulate_workflow(
            CI_WORKFLOW,
            ["graphistry/pygraphistry.py"],
            event_name="pull_request",
            forced_results={failing_producer: "failure"},
        )
        assert results["changed-line-coverage"] == "skipped"
