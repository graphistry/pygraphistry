"""Follow-up to #3182: ``WHERE r.type = 'R' AND (<OR>)`` on ``label__`` flag tables.

When relationship types live as boolean ``label__<TYPE>`` columns (no scalar ``type``
column), pairing ``r.type = 'R'`` with a parenthesized ``OR`` kept the whole ``WHERE``
in the row pipeline, where ``r.type`` resolved to null with an absent-property warning
and returned no rows on both pandas and Polars.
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
SCALAR_EDGES = pd.DataFrame({
    "src": [1, 1, 1, 1],
    "dst": [2, 3, 4, 5],
    "w": [1, 5, 9, 7],
    "type": ["R", "S", "R", "S"],
})

QUERY = "MATCH (a {id: 1})-[r]->(b) WHERE r.type = 'R' AND (r.w > 1 OR r.w < 0) RETURN b.id AS v ORDER BY v"
TYPED_QUERY = "MATCH (a {id: 1})-[r:R]->(b) WHERE r.type = 'R' AND (r.w > 1 OR r.w < 0) RETURN b.id AS v ORDER BY v"
CONTRADICTORY_QUERY = "MATCH (a {id: 1})-[r:R]->(b) WHERE r.type = 'S' AND (r.w > 1 OR r.w < 0) RETURN b.id AS v ORDER BY v"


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
def test_where_type_eq_with_or_on_flag_table(engine):
    assert _run(engine, FLAG_EDGES, QUERY) == [4]


@pytest.mark.parametrize("engine", ALL_ENGINES)
def test_typed_pattern_where_type_eq_with_or_on_flag_table(engine):
    assert _run(engine, FLAG_EDGES, TYPED_QUERY) == [4]


@pytest.mark.parametrize("engine", ALL_ENGINES)
def test_where_type_eq_with_or_scalar_controls(engine):
    assert _run(engine, SCALAR_EDGES, QUERY) == [4]
    assert _run(engine, SCALAR_EDGES, CONTRADICTORY_QUERY) == []
