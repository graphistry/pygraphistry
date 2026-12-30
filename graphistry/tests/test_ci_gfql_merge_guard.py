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


@pytest.mark.parametrize(
    ("source", "expected_how"),
    [
        ('left.merge(right, how=how)\n', "dynamic"),
        ('left.merge(right, how="inner" if keep_all else "left")\n', "left"),
        ('left.merge(right, **kwargs)\n', "dynamic"),
        ('left.merge(right, **{"how": "left"})\n', "left"),
        ('left.merge(right, *args)\n', "dynamic"),
        ('left.merge(right, "inner" if use_inner else "cross")\n', None),
        ('pd.merge(left, right, "left")\n', "left"),
        ('pd.merge(left, right, how=how)\n', "dynamic"),
        ('pd.merge(left, right, **{"how": "outer"})\n', "outer"),
        ('pd.merge(left, right, how="inner", **kwargs)\n', "dynamic"),
        ('left.merge(right, **{mode_key: "left"})\n', "dynamic"),
        ('left.merge(right, **{"h" + "ow": "outer"})\n', "outer"),
    ],
)
def test_dynamic_and_module_merge_modes_are_classified(source, expected_how):
    findings = GUARD.analyze_source(source, "graphistry/compute/gfql/sample.py")
    if expected_how is None:
        assert findings == []
    else:
        assert [(finding.line, finding.how) for finding in findings] == [(1, expected_how)]


def test_literal_kwargs_default_and_safe_modes_pass():
    for source in (
        "left.merge(right)\n",
        'left.merge(right, **{"how": "inner"})\n',
        'left.merge(right, **{"how": "cross", "on": "k"})\n',
        'left.merge(right, **{"cross": "cross", "on": "k"})\n',
        'left.merge(right, **{"on": "k"})\n',
        "pd.merge(left, right)\n",
        'pd.merge(left, right, how="cross")\n',
    ):
        assert GUARD.analyze_source(source, "graphistry/compute/gfql/sample.py") == []


def test_documented_safe_exemption_requires_nonempty_reason():
    allowed = (
        'out = left.merge(right, on="k", how="left")  '
        "# gfql-merge-guard-ok: complete 1:1 group keys from same groupby\n"
    )
    assert GUARD.analyze_source(allowed, "graphistry/compute/gfql_fast_paths.py") == []

    allowed_above = (
        "# gfql-merge-guard-ok: complete 1:1 group keys from same groupby\n"
        'out = left.merge(right, on="k", how="left")\n'
    )
    assert GUARD.analyze_source(allowed_above, "graphistry/compute/gfql_fast_paths.py") == []

    missing_reason = 'out = left.merge(right, on="k", how="left")  # gfql-merge-guard-ok:\n'
    findings = GUARD.analyze_source(missing_reason, "graphistry/compute/gfql_fast_paths.py")
    assert [(f.line, f.how) for f in findings] == [(1, "left")]

    bare_tag = 'out = left.merge(right, on="k", how="left")  # gfql-merge-guard-ok\n'
    findings_bare = GUARD.analyze_source(bare_tag, "graphistry/compute/gfql_fast_paths.py")
    assert [(f.line, f.how) for f in findings_bare] == [(1, "left")]


def test_guard_scans_sibling_gfql_modules_and_plugins(tmp_path):
    (tmp_path / "graphistry" / "compute" / "gfql").mkdir(parents=True)
    (tmp_path / "graphistry" / "compute" / "dataframe").mkdir(parents=True)
    (tmp_path / "graphistry" / "plugins").mkdir(parents=True)
    (tmp_path / "graphistry" / "compute" / "gfql_unified.py").write_text(
        'x.merge(y, how="left")\n', encoding="utf-8"
    )
    (tmp_path / "graphistry" / "compute" / "gfql_fast_paths.py").write_text(
        'x.merge(y, how="outer")\n', encoding="utf-8"
    )
    (tmp_path / "graphistry" / "plugins" / "igraph.py").write_text(
        'x.merge(y, how="left")\n', encoding="utf-8"
    )
    (tmp_path / "graphistry" / "plugins" / "graphviz.py").write_text(
        'x.merge(y, how="right")\n', encoding="utf-8"
    )

    findings = GUARD.scan_repo(tmp_path)
    assert [(f.path, f.line, f.how) for f in findings] == [
        ("graphistry/compute/gfql_fast_paths.py", 1, "outer"),
        ("graphistry/compute/gfql_unified.py", 1, "left"),
        ("graphistry/plugins/graphviz.py", 1, "right"),
        ("graphistry/plugins/igraph.py", 1, "left"),
    ]


def test_pandas_precision_oracle_verifies_helper_semantics():
    assert GUARD.verify_pandas_precision_oracle(require_pandas=True) == []

