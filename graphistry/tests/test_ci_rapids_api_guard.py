"""Tests for the low-level cuDF API boundary guard."""

import importlib.util
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
GUARD_PATH = REPO_ROOT / "bin" / "ci" / "ci_rapids_api_guard.py"
SPEC = importlib.util.spec_from_file_location("ci_rapids_api_guard", str(GUARD_PATH))
assert SPEC is not None and SPEC.loader is not None
GUARD = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = GUARD
SPEC.loader.exec_module(GUARD)


@pytest.mark.parametrize("source", [
    "import pylibcudf\n",
    "import pylibcudf as plc\nplc.join.left_join()\n",
    "from pylibcudf.join import left_join as join\njoin()\n",
    "def f(frame):\n    return frame.to_pylibcudf()\n",
    "def f(frame):\n    return cudf.Series.from_pylibcudf(frame)\n",
])
def test_low_level_pylibcudf_surface_is_flagged(source):
    findings = GUARD.analyze_source(source, "sample.py")
    assert findings
    assert {finding.rule for finding in findings} == {"pylibcudf"}


@pytest.mark.parametrize("source", [
    'import importlib\nimportlib.import_module("pylibcudf")\n',
    'import importlib as il\nil.import_module("pylibcudf.join")\n',
    'from importlib import import_module as load\nload("pylibcudf.join")\n',
    '__import__("pylibcudf.join")\n',
])
def test_dynamic_pylibcudf_imports_are_flagged(source):
    findings = GUARD.analyze_source(source, "sample.py")
    assert len(findings) == 1
    assert findings[0].rule == "pylibcudf"


def test_dynamic_import_of_an_unrelated_module_passes():
    source = 'from importlib import import_module\nimport_module("polars")\n'
    assert GUARD.analyze_source(source, "sample.py") == []


@pytest.mark.parametrize("source", [
    'import cudf\ncudf.set_option("mode.pandas_compatible", True)\n',
    'import cudf as cf\ncf.options.get_option("mode.pandas_compatible")\n',
    'from cudf import set_option as configure\nconfigure("mode.pandas_compatible", True)\n',
    'from cudf.options import get_option as read_option\nread_option("mode.pandas_compatible")\n',
    'import cudf.options as options\noptions.option_context("mode.pandas_compatible", True)\n',
    'import cudf\noptions = cudf.options\noptions.set_option("mode.pandas_compatible", True)\n',
    'from cudf import *\nget_option("mode.pandas_compatible")\n',
    'import cudf\nKEY = "mode.pandas_compatible"\nread = cudf.get_option\nread(KEY)\n',
])
def test_cudf_pandas_compatible_option_calls_are_flagged(source):
    findings = GUARD.analyze_source(source, "sample.py")
    assert len(findings) == 1
    assert findings[0].rule == "pandas-compatible-mode"


def test_option_context_can_name_more_than_one_key():
    source = 'import cudf\nwith cudf.option_context("mode.string_storage", "python", "mode.pandas_compatible", True):\n    pass\n'
    findings = GUARD.analyze_source(source, "sample.py")
    assert [finding.line for finding in findings] == [2]


@pytest.mark.parametrize("source", [
    '# import pylibcudf\nMESSAGE = "cudf.get_option(\\\"mode.pandas_compatible\\\")"\n',
    'import pandas as pd\npd.option_context("mode.string_storage", "python")\n',
    'class Options:\n    def get_option(self, key):\n        return key\n\nOptions().get_option("mode.pandas_compatible")\n',
])
def test_lexical_text_unrelated_options_and_local_methods_pass(source):
    assert GUARD.analyze_source(source, "sample.py") == []


def test_parse_errors_fail_closed_with_a_line():
    findings = GUARD.analyze_source("def broken(:\n", "broken.py")
    assert len(findings) == 1
    assert findings[0].rule == "parse"
    assert findings[0].line == 1


def test_invalid_source_bytes_fail_closed_at_line_one():
    findings = GUARD.analyze_source("\x00", "nul.py")
    assert len(findings) == 1
    assert findings[0].rule == "parse"
    assert findings[0].line == 1


def test_the_compatibility_seam_is_the_only_source_exception():
    source = "import pylibcudf as plc\nplc.join.left_join()\n"
    assert GUARD.analyze_source(source, "compute/gfql/cudf_compat.py") == []


def test_global_mode_remains_forbidden_inside_the_compatibility_seam():
    source = 'import cudf\ncudf.set_option("mode.pandas_compatible", True)\n'
    findings = GUARD.analyze_source(source, "compute/gfql/cudf_compat.py")
    assert [(finding.line, finding.rule) for finding in findings] == [(2, "pandas-compatible-mode")]


def test_repository_scan_excludes_tests_and_reports_product_paths(tmp_path):
    root = tmp_path / "graphistry"
    (root / "compute" / "gfql").mkdir(parents=True)
    (root / "tests").mkdir()
    (root / "compute" / "gfql" / "bad.py").write_text("import pylibcudf\n", encoding="utf-8")
    (root / "tests" / "test_bad.py").write_text("import pylibcudf\n", encoding="utf-8")

    findings = GUARD.scan_tree(root)
    assert [(finding.path, finding.line) for finding in findings] == [("graphistry/compute/gfql/bad.py", 1)]
