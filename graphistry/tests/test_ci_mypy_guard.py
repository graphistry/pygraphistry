"""Pins for bin/ci/ci_mypy_guard.py: what the ratchet must fail on, and what it must not."""

import importlib.util
import json
import os
import sys
from typing import Any, Dict, List

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GUARD_PATH = os.path.join(REPO_ROOT, "bin", "ci", "ci_mypy_guard.py")
BASELINE_PATH = os.path.join(REPO_ROOT, "bin", "ci", "ci_mypy_baseline.json")


pytestmark = pytest.mark.skipif(
    not os.path.exists(GUARD_PATH), reason="guard script is not shipped in the installed package"
)


def _load_guard() -> Any:
    spec = importlib.util.spec_from_file_location("ci_mypy_guard", GUARD_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


GUARD = _load_guard() if os.path.exists(GUARD_PATH) else None


def diagnostic(path: str, line: int = 1, severity: str = "error") -> Dict[str, Any]:
    return {
        "file": os.path.join(REPO_ROOT, path),
        "line": line,
        "column": 0,
        "message": "synthetic mypy finding at %s:%d" % (path, line),
        "hint": None,
        "code": "operator",
        "severity": severity,
    }


def version_entry(errors: Dict[str, int], files_checked: int = 400) -> Dict[str, Any]:
    return {"mypy_version": "2.4.1", "files_checked": files_checked, "errors": errors}


def run(tmp_path, diagnostics: List[Dict[str, Any]], errors: Dict[str, int],
        argv: Any = (), files_checked: int = 400) -> int:
    report_path = tmp_path / "mypy.jsonl"
    report_path.write_text(
        "\n".join(json.dumps(item) for item in diagnostics) + "\n", encoding="utf-8"
    )
    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_text(
        json.dumps({"versions": {"3.12": version_entry(errors, 400)}}), encoding="utf-8"
    )
    return GUARD.main(
        [
            "--from-json", str(report_path),
            "--baseline", str(baseline_path),
            "--python-version", "3.12",
            "--files-checked", str(files_checked),
        ] + list(argv)
    )


def test_a_new_error_in_a_file_with_no_budget_fails(tmp_path):
    found = [diagnostic("graphistry/a.py")]
    assert run(tmp_path, found, {}) == 1


def test_an_error_within_its_file_budget_passes(tmp_path):
    found = [diagnostic("graphistry/a.py")]
    assert run(tmp_path, found, {"graphistry/a.py": 1}) == 0


def test_one_more_error_than_the_budget_fails(tmp_path):
    found = [diagnostic("graphistry/a.py", 1), diagnostic("graphistry/a.py", 2)]
    assert run(tmp_path, found, {"graphistry/a.py": 1}) == 1


def test_a_budget_does_not_carry_across_files(tmp_path):
    """Moved code is new code: b.py may not spend a.py's allowance."""
    found = [diagnostic("graphistry/b.py")]
    assert run(tmp_path, found, {"graphistry/a.py": 1}) == 1


def test_notes_do_not_count_as_errors(tmp_path):
    found = [diagnostic("graphistry/a.py", severity="note")]
    assert run(tmp_path, found, {}) == 0


def test_an_improvement_passes_but_strict_demands_the_baseline_be_relocked(tmp_path):
    found: List[Dict[str, Any]] = []
    assert run(tmp_path, found, {"graphistry/a.py": 2}) == 0
    assert run(tmp_path, found, {"graphistry/a.py": 2}, ["--strict"]) == 1


def test_report_always_exits_zero_even_over_budget(tmp_path):
    found = [diagnostic("graphistry/a.py")]
    assert run(tmp_path, found, {}, ["--report"]) == 0


def test_a_missing_python_version_is_not_a_silent_pass(tmp_path):
    found: List[Dict[str, Any]] = []
    assert run(tmp_path, found, {}) == 0
    report_path = tmp_path / "empty.jsonl"
    report_path.write_text("", encoding="utf-8")
    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_text(json.dumps({"versions": {}}), encoding="utf-8")
    assert GUARD.main(
        ["--from-json", str(report_path), "--baseline", str(baseline_path),
         "--python-version", "3.9", "--files-checked", "400"]
    ) == 1


def test_a_run_that_sees_far_fewer_files_is_a_collapsed_gate_not_an_improvement(tmp_path):
    """Widening mypy.ini's exclude must not quiet this gate."""
    assert run(tmp_path, [], {}, files_checked=150) == 1


def test_writing_a_baseline_records_the_mypy_and_scope(tmp_path):
    out = tmp_path / "baseline.json"
    GUARD.write_baseline(str(out), "3.12", {"graphistry/a.py": 2}, 366, "2.4.1")
    written = json.loads(out.read_text(encoding="utf-8"))
    assert written["versions"]["3.12"] == version_entry({"graphistry/a.py": 2}, 366)
    assert "2.4.1" in written["_comment"] or "mypy" in written["_comment"]


def test_writing_one_version_keeps_the_other_versions(tmp_path):
    out = tmp_path / "baseline.json"
    GUARD.write_baseline(str(out), "3.11", {"graphistry/a.py": 1}, 366, "2.4.1")
    GUARD.write_baseline(str(out), "3.12", {"graphistry/b.py": 2}, 366, "2.4.1")
    written = json.loads(out.read_text(encoding="utf-8"))
    assert set(written["versions"]) == {"3.11", "3.12"}
    assert written["versions"]["3.11"]["errors"] == {"graphistry/a.py": 1}


@pytest.mark.skipif(not os.path.exists(BASELINE_PATH), reason="baseline is not shipped")
def test_the_committed_baseline_covers_the_whole_ci_matrix():
    with open(BASELINE_PATH, "r", encoding="utf-8") as handle:
        baseline = json.load(handle)
    assert set(baseline["versions"]) == {"3.8", "3.9", "3.10", "3.11", "3.12", "3.13", "3.14"}
    for entry in baseline["versions"].values():
        assert entry["mypy_version"], "the baseline must record the mypy that produced it"
        assert entry["files_checked"] > 0
        assert entry["errors"], "a baseline entry that records no debt is suspicious"
