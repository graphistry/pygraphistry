"""Regression tests for mypy with optional ML packages installed (#574)."""

import importlib.util
import re
import sys
from pathlib import Path
from typing import Any, List

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
_FORBIDDEN_MYPY_CODES = re.compile(r"\[(misc|assignment|return-value|valid-type|name-defined)\]$")
_CHECKED_PREFIXES = ("graphistry/feature_utils.py:", "graphistry/Plottable.py:")
_OPTIONAL_ML_MODULES = (
    "sklearn",
    "sklearn.base",
    "sklearn.pipeline",
    "sklearn.preprocessing",
    "sentence_transformers",
    "skrub",
    "dirty_cat",
    "umap",
    "cugraph",
)


def _write_optional_ml_stubs(stubs_dir: Path) -> None:
    """Create minimal package stubs so mypy resolves optional ML imports as real classes."""
    files = {
        "sklearn/__init__.py": "",
        "sklearn/pipeline.py": "class Pipeline: ...\n",
        "sklearn/preprocessing.py": "class FunctionTransformer: ...\n",
        "sklearn/base.py": "class BaseEstimator: ...\nclass TransformerMixin: ...\n",
        "sentence_transformers/__init__.py": "class SentenceTransformer: ...\n",
        "skrub/__init__.py": (
            "class TableVectorizer: ...\n"
            "class GapEncoder: ...\n"
            "class SimilarityEncoder: ...\n"
        ),
        "umap/__init__.py": "class UMAP: ...\n",
        "cugraph/__init__.py": (
            "class Graph: ...\n"
            "class MultiGraph(Graph): ...\n"
            "class BiPartiteGraph(Graph): ...\n"
        ),
    }
    for rel_path, content in files.items():
        path = stubs_dir / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")


def _find_type_assignment_errors(mypy_stdout: str) -> List[str]:
    """Filter mypy output to assignment/type-form errors on feature_utils and Plottable.

    Minimal class stubs omit unrelated methods and classes (e.g., KBinsDiscretizer,
    fit_transform), so this checks the #574 error codes instead of requiring exit code 0.
    """
    matches: List[str] = []
    for raw_line in mypy_stdout.splitlines():
        line = raw_line.replace("\\", "/")
        if line.startswith(_CHECKED_PREFIXES) and _FORBIDDEN_MYPY_CODES.search(line):
            matches.append(line)
    return matches


def test_feature_utils_and_plottable_mypy_with_optional_ml_stubs(
    tmp_path: Path,
    monkeypatch,
) -> None:
    mypy_api = pytest.importorskip("mypy.api")
    stubs_dir = tmp_path / "stubs"
    cache_dir = tmp_path / "mypy_cache"
    _write_optional_ml_stubs(stubs_dir)

    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setenv("MYPYPATH", str(stubs_dir))

    stdout, stderr, exit_code = mypy_api.run(
        [
            "--config-file",
            str(REPO_ROOT / "mypy.ini"),
            "--no-incremental",
            "--cache-dir",
            str(cache_dir),
            "graphistry/feature_utils.py",
            "graphistry/Plottable.py",
        ]
    )

    assert exit_code in (0, 1), f"mypy failed unexpectedly (exit {exit_code}):\n{stderr}\n{stdout}"
    assert "Found " in stdout or "Success:" in stdout, f"unexpected mypy output:\n{stdout}"
    assert _find_type_assignment_errors(stdout) == []


def test_feature_utils_imports_without_optional_ml_packages(monkeypatch) -> None:
    pytest.importorskip("numpy")
    pytest.importorskip("pandas")

    for module_name in _OPTIONAL_ML_MODULES:
        monkeypatch.setitem(sys.modules, module_name, None)

    module_path = REPO_ROOT / "graphistry" / "feature_utils.py"
    spec = importlib.util.spec_from_file_location("graphistry._feature_utils_no_ml_probe", module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(spec.name, None)

    assert module.Pipeline is Any
    assert module.SentenceTransformer is Any
    assert module.TableVectorizer is Any
    assert module.FunctionTransformer is Any
    assert isinstance(module.process_nodes_dataframes.__annotations__["return"], str)
    assert callable(module.process_nodes_dataframes)


def test_resolve_y_and_resolve_X_accept_pandas_and_cudf_frames(monkeypatch) -> None:
    pytest.importorskip("numpy")
    pd = pytest.importorskip("pandas")
    from graphistry import feature_utils

    df = pd.DataFrame({"a": [1, 2]})
    assert feature_utils.resolve_y(None, df) is df
    assert feature_utils.resolve_X(None, df) is df

    fake_cudf = object()
    monkeypatch.setattr(feature_utils, "is_cudf_df", lambda obj: obj is fake_cudf)
    assert feature_utils.resolve_y(None, fake_cudf) is fake_cudf  # type: ignore[arg-type]
    assert feature_utils.resolve_X(None, fake_cudf) is fake_cudf  # type: ignore[arg-type]


def test_group_columns_by_dtypes_and_embedding_transform() -> None:
    pytest.importorskip("numpy")
    pd = pytest.importorskip("pandas")
    from graphistry import feature_utils

    df = pd.DataFrame({"a": [1, 2], "b": [0.5, 1.5]})
    groups = feature_utils.group_columns_by_dtypes(df, verbose=False)
    assert all(isinstance(cols, list) for cols in groups.values())
    assert sorted(col for cols in groups.values() for col in cols) == ["a", "b"]

    emb = feature_utils.Embedding(df)
    transformed = emb.fit_transform(2)
    assert isinstance(transformed, pd.DataFrame)
    assert list(transformed.columns) == ["emb_0", "emb_1"]
    assert len(transformed) == 2
