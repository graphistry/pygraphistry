"""Follow-up to #3182: untyped ``WHERE r.type IN [...]`` on ``label__`` flag tables.

When relationship types live as boolean ``label__<TYPE>`` columns (no scalar ``type``
column), ``WHERE r.type IN ['R', 'S']`` without a typed pattern lowered to
``{"type": is_in(['R', 'S'])}``. ``resolve_filter_column`` only mapped raw ``str`` values
onto ``label__<TYPE>`` columns, so both pandas and Polars emitted an absent-column warning
and returned zero rows.
"""
import warnings

import pandas as pd
import pytest

import graphistry

from .polars_test_utils import to_pandas_any

pl = pytest.importorskip("polars")

ALL_ENGINES = ["pandas", "polars", "cudf", "polars-gpu"]


def _require_engine(engine: str) -> None:
    if engine == "cudf":
        pytest.importorskip("cudf", reason="cudf engine lane requires a GPU box (--gpus all)")
    if engine == "polars-gpu":
        pytest.importorskip("cudf", reason="polars-gpu lane requires a GPU box (--gpus all)")
        import importlib.util
        if importlib.util.find_spec("cudf_polars") is None:
            pytest.skip("polars-gpu lane requires cudf_polars (RAPIDS 26.02+ image)")


def _frame(pdf: pd.DataFrame, engine: str):
    if engine in ("polars", "polars-gpu"):
        return pl.from_pandas(pdf)
    if engine == "cudf":
        import cudf
        return cudf.from_pandas(pdf)
    return pdf


FLAG_NODES = pd.DataFrame({"id": [1, 2, 3, 4, 5]})
FLAG_EDGES = pd.DataFrame({
    "src": [1, 1, 1, 1],
    "dst": [2, 3, 4, 5],
    "w": [1, 5, 9, 7],
    "label__R": [True, False, True, False],
    "label__S": [False, True, True, False],
})
FLAG_EDGES_WITH_NULL = pd.DataFrame({
    "src": [1, 1, 1, 1],
    "dst": [2, 3, 4, 5],
    "w": [1, 5, 9, 7],
    "label__R": pd.Series([True, None, True, False], dtype="boolean"),
    "label__S": pd.Series([False, False, True, None], dtype="boolean"),
})
SCALAR_EDGES = pd.DataFrame({
    "src": [1, 1, 1, 1],
    "dst": [2, 3, 4, 5],
    "w": [1, 5, 9, 7],
    "type": ["R", "S", "R", "S"],
})


def _run(engine: str, edges: pd.DataFrame, query: str) -> list:
    _require_engine(engine)
    g = (
        graphistry
        .nodes(_frame(FLAG_NODES, engine), "id")
        .edges(_frame(edges, engine), "src", "dst")
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = g.gfql(query, engine=engine)
    absent_warnings = [str(w.message) for w in caught if "absent" in str(w.message)]
    assert absent_warnings == [], f"unexpected absent-column warnings: {absent_warnings}"
    return list(to_pandas_any(out._nodes)["v"])


@pytest.mark.parametrize("engine", ALL_ENGINES)
def test_untyped_where_type_in_on_flag_table(engine):
    q = "MATCH (a {id: 1})-[r]->(b) WHERE r.type IN ['R', 'S'] RETURN b.id AS v ORDER BY v"
    assert _run(engine, FLAG_EDGES, q) == [2, 3, 4]


@pytest.mark.parametrize("engine", ALL_ENGINES)
def test_untyped_where_type_in_partial_and_missing_flags(engine):
    q_partial = "MATCH (a {id: 1})-[r]->(b) WHERE r.type IN ['R', 'MISSING'] RETURN b.id AS v ORDER BY v"
    q_missing = "MATCH (a {id: 1})-[r]->(b) WHERE r.type IN ['MISSING'] RETURN b.id AS v ORDER BY v"
    assert _run(engine, FLAG_EDGES, q_partial) == [2, 4]
    assert _run(engine, FLAG_EDGES, q_missing) == []


@pytest.mark.parametrize("engine", ALL_ENGINES)
def test_untyped_where_type_in_null_flags_do_not_match(engine):
    q = "MATCH (a {id: 1})-[r]->(b) WHERE r.type IN ['R', 'S'] RETURN b.id AS v ORDER BY v"
    assert _run(engine, FLAG_EDGES_WITH_NULL, q) == [2, 4]


@pytest.mark.parametrize("engine", ALL_ENGINES)
def test_untyped_where_type_in_scalar_type_column_control(engine):
    q = "MATCH (a {id: 1})-[r]->(b) WHERE r.type IN ['R', 'S'] RETURN b.id AS v ORDER BY v"
    assert _run(engine, SCALAR_EDGES, q) == [2, 3, 4, 5]
