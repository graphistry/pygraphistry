"""Cross-engine contract tests for Cypher ``left()`` and ``right()`` (#3341).

Oracles are written directly as literals and cover ASCII, BMP Unicode, supplementary
codepoints, empty strings, nulls, zero and overlong lengths, the inclusive 32-bit
signed integer bound, ``WHERE`` filtering, literal calls, invalid bounds, and
explicitly unsupported cases (dynamic length, null length per #3340, non-string input,
and wrong arity).
"""
import math
from typing import Any, List, Optional

import pandas as pd
import pytest

import graphistry
from graphistry.compute.exceptions import GFQLCallExecutionError, GFQLValidationError

pl = pytest.importorskip("polars")

ALL_ENGINES = ["pandas", "polars", "polars-lazy", "cudf", "polars-gpu"]
CPU_ENGINES = ["pandas", "polars", "polars-lazy"]

FIXTURE_IDS = [1, 2, 3, 4, 5, 6]
FIXTURE_STRINGS: List[Optional[str]] = ["hello", "λ", "aßδ", "😀ab", "", None]
FIXTURE_INTS = [1, 2, 3, 4, 5, 6]
FIXTURE_EDGES = pd.DataFrame({"src": [1], "dst": [2]})


def _require_engine(engine: str) -> None:
    if engine == "cudf":
        pytest.importorskip("cudf", reason="cudf engine lane requires a GPU box")
    if engine == "polars-gpu":
        pytest.importorskip("cudf", reason="polars-gpu lane requires a GPU box")
        import importlib.util

        if importlib.util.find_spec("cudf_polars") is None:
            pytest.skip("polars-gpu lane requires cudf_polars")


def _engine_arg(engine: str) -> str:
    return "polars" if engine == "polars-lazy" else engine


def _frame(pdf: pd.DataFrame, engine: str) -> Any:
    if engine == "polars":
        return pl.from_pandas(pdf)
    if engine == "polars-lazy":
        return pl.from_pandas(pdf).lazy()
    if engine == "cudf":
        import cudf

        return cudf.from_pandas(pdf)
    if engine == "polars-gpu":
        return pl.from_pandas(pdf)
    return pdf


def _make_graph(engine: str, *, object_strings: bool = False) -> Any:
    nodes_pdf = pd.DataFrame(
        {
            "id": FIXTURE_IDS,
            "s": pd.Series(FIXTURE_STRINGS, dtype=object)
            if object_strings
            else pd.Series(FIXTURE_STRINGS),
            "k": FIXTURE_INTS,
        }
    )
    return (
        graphistry.nodes(_frame(nodes_pdf, engine), "id")
        .edges(_frame(FIXTURE_EDGES, engine), "src", "dst")
    )


def _normalize_optional_str(values: List[Any]) -> List[Optional[str]]:
    out: List[Optional[str]] = []
    for v in values:
        if v is None or v is pd.NA:
            out.append(None)
        elif isinstance(v, float) and math.isnan(v):
            out.append(None)
        else:
            out.append(v)
    return out


def _col_values(result: Any, col: str, engine: str) -> List[Any]:
    tbl = result._nodes
    if isinstance(tbl, pl.LazyFrame):
        tbl = tbl.collect()
    if isinstance(tbl, pl.DataFrame):
        return tbl[col].to_list()
    if hasattr(tbl, "to_pandas"):
        tbl = tbl.to_pandas()
    return tbl[col].tolist()


@pytest.mark.parametrize("engine", ALL_ENGINES)
@pytest.mark.parametrize(
    "expr,expected",
    [
        ("left(n.s, 2)", ["he", "λ", "aß", "😀a", "", None]),
        ("right(n.s, 2)", ["lo", "λ", "ßδ", "ab", "", None]),
        ("LEFT(n.s, 2)", ["he", "λ", "aß", "😀a", "", None]),
        ("RIGHT(n.s, 2)", ["lo", "λ", "ßδ", "ab", "", None]),
        ("left(n.s, 0)", ["", "", "", "", "", None]),
        ("right(n.s, 0)", ["", "", "", "", "", None]),
        ("left(n.s, 100)", ["hello", "λ", "aßδ", "😀ab", "", None]),
        ("right(n.s, 100)", ["hello", "λ", "aßδ", "😀ab", "", None]),
        ("left(n.s, 2147483647)", ["hello", "λ", "aßδ", "😀ab", "", None]),
        ("right(n.s, 2147483647)", ["hello", "λ", "aßδ", "😀ab", "", None]),
    ],
)
def test_left_right_projection(
    engine: str, expr: str, expected: List[Optional[str]]
) -> None:
    _require_engine(engine)
    if engine == "cudf":
        pytest.skip("cuDF backend for left()/right() is not verified without GPU hardware")
    g = _make_graph(engine)
    out = g.gfql(f"MATCH (n) RETURN n.id AS id, {expr} AS v ORDER BY id", engine=_engine_arg(engine))
    assert _col_values(out, "id", engine) == FIXTURE_IDS
    assert _normalize_optional_str(_col_values(out, "v", engine)) == expected


@pytest.mark.parametrize(
    "expr,expected",
    [
        ("left(n.s, 2)", ["he", "λ", "aß", "😀a", "", None]),
        ("right(n.s, 2)", ["lo", "λ", "ßδ", "ab", "", None]),
        ("right(n.s, 0)", ["", "", "", "", "", None]),
    ],
)
def test_left_right_projection_pandas_object_dtype(
    expr: str, expected: List[Optional[str]]
) -> None:
    g = _make_graph("pandas", object_strings=True)
    out = g.gfql(f"MATCH (n) RETURN n.id AS id, {expr} AS v ORDER BY id", engine="pandas")
    assert _normalize_optional_str(_col_values(out, "v", "pandas")) == expected


@pytest.mark.parametrize("engine", CPU_ENGINES)
@pytest.mark.parametrize(
    "where_clause,expected_ids",
    [
        ("left(n.s, 2) = 'he'", [1]),
        ("right(n.s, 2) = 'ßδ'", [3]),
        ("right(n.s, 2) ENDS WITH 'b' AND n.id >= 2", [4]),
        ("left(n.s, 0) = ''", [1, 2, 3, 4, 5]),
        ("right(n.s, 0) = ''", [1, 2, 3, 4, 5]),
    ],
)
def test_left_right_where_filtering(
    engine: str, where_clause: str, expected_ids: List[int]
) -> None:
    g = _make_graph(engine)
    out = g.gfql(f"MATCH (n) WHERE {where_clause} RETURN n.id AS id ORDER BY id", engine=_engine_arg(engine))
    assert _col_values(out, "id", engine) == expected_ids


@pytest.mark.parametrize("engine", CPU_ENGINES)
@pytest.mark.parametrize(
    "expr,expected",
    [
        ("left('hello', 2)", "he"),
        ("right('hello', 2)", "lo"),
        ("left('hello', 0)", ""),
        ("right('hello', 0)", ""),
        ("left('😀ab', 1)", "😀"),
        ("right('aßδ', 2)", "ßδ"),
        ("left(null, 2)", None),
        ("right(null, 2)", None),
    ],
)
def test_left_right_literal_inputs(
    engine: str, expr: str, expected: Optional[str]
) -> None:
    g = _make_graph(engine)
    out = g.gfql(f"MATCH (n) WHERE n.id = 1 RETURN {expr} AS v", engine=_engine_arg(engine))
    assert _normalize_optional_str(_col_values(out, "v", engine)) == [expected]


@pytest.mark.parametrize("engine", CPU_ENGINES)
@pytest.mark.parametrize(
    "expr",
    [
        "left(n.s, -1)",
        "right(n.s, -1)",
        "left(n.s, 2147483648)",
        "right(n.s, 2147483648)",
        "left(n.s, 1.5)",
        "right(n.s, 1.5)",
        "left(n.s, true)",
        "right(n.s, false)",
        "left(n.s, '2')",
        "right(n.s, '2')",
    ],
)
def test_left_right_invalid_length_raises(engine: str, expr: str) -> None:
    g = _make_graph(engine)
    with pytest.raises((ValueError, GFQLCallExecutionError, GFQLValidationError)):
        g.gfql(f"MATCH (n) RETURN n.id AS id, {expr} AS v ORDER BY id", engine=_engine_arg(engine))


@pytest.mark.parametrize("engine", CPU_ENGINES)
@pytest.mark.parametrize(
    "expr",
    [
        "left(n.s, -1)",
        "right(n.s, 2147483648)",
    ],
)
def test_left_right_invalid_length_in_where_raises(engine: str, expr: str) -> None:
    g = _make_graph(engine)
    with pytest.raises((ValueError, GFQLCallExecutionError, GFQLValidationError)):
        g.gfql(f"MATCH (n) WHERE {expr} = 'a' RETURN n.id AS id", engine=_engine_arg(engine))


@pytest.mark.parametrize("engine", CPU_ENGINES)
@pytest.mark.parametrize(
    "expr",
    [
        "left(n.s, n.k)",
        "right(n.s, n.k)",
        "left(n.s, null)",
        "right(n.s, null)",
        "left(n.k, 2)",
        "right(n.k, 2)",
        "left(n.s)",
        "right(n.s, 1, 2)",
    ],
)
def test_left_right_unsupported_forms_raise(engine: str, expr: str) -> None:
    g = _make_graph(engine)
    with pytest.raises((NotImplementedError, ValueError, GFQLCallExecutionError, GFQLValidationError)):
        g.gfql(f"MATCH (n) RETURN n.id AS id, {expr} AS v ORDER BY id", engine=_engine_arg(engine))
