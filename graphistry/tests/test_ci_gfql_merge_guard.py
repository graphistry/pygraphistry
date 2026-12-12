"""Tests for the GFQL nullable-payload merge guard."""

import importlib.util
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
GUARD_PATH = REPO_ROOT / "bin" / "ci" / "ci_gfql_merge_guard.py"
SPEC = importlib.util.spec_from_file_location("ci_gfql_merge_guard", str(GUARD_PATH))
assert SPEC is not None and SPEC.loader is not None
GUARD = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = GUARD
SPEC.loader.exec_module(GUARD)


@pytest.mark.parametrize("how", ["left", "outer", "right"])
def test_direct_nullable_payload_merge_modes_are_flagged(how):
    source = f'def f(left, right):\n    return left.merge(right, how="{how}")\n'
    findings = GUARD.analyze_source(source, "graphistry/compute/gfql/sample.py")
    assert [(finding.line, finding.how) for finding in findings] == [(2, how)]


def test_positional_outer_join_is_flagged():
    findings = GUARD.analyze_source(
        'def f(left, right):\n    return left.merge(right, "outer")\n',
        "graphistry/compute/gfql/sample.py",
    )
    assert [(finding.line, finding.how) for finding in findings] == [(2, "outer")]


@pytest.mark.parametrize(
    "source",
    [
        'left.merge(right)\n',
        'left.merge(right, how="inner")\n',
        'left.join(right, how="left")\n',
    ],
)
def test_inner_default_and_non_merge_join_pass(source):
    assert GUARD.analyze_source(source, "graphistry/compute/gfql/sample.py") == []


def test_shared_helper_is_the_allowed_merge_seam():
    source = 'left.merge(right, how="outer")\n'
    assert GUARD.analyze_source(source, "graphistry/compute/gfql/merge.py") == []


def test_repository_scan_ignores_tests_and_reports_repo_relative_paths(tmp_path):
    root = tmp_path / "graphistry" / "compute" / "gfql"
    (root / "row").mkdir(parents=True)
    (root / "tests").mkdir()
    (root / "row" / "bad.py").write_text('x.merge(y, how="left")\n', encoding="utf-8")
    (root / "tests" / "test_bad.py").write_text('x.merge(y, how="right")\n', encoding="utf-8")

    findings = GUARD.scan_tree(root)
    assert [(finding.path, finding.line, finding.how) for finding in findings] == [
        ("graphistry/compute/gfql/row/bad.py", 1, "left")
    ]
