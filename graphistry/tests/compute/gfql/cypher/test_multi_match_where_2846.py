"""Every MATCH clause's WHERE applies when several required clauses carry one (#2846)."""
from itertools import product

import pandas as pd
import pytest

import graphistry
from graphistry.compute.gfql.cypher.parser import parse_cypher
from graphistry.tests.gpu_lanes import CUDF_LANE, POLARS_GPU_LANE


_ENGINES = ["pandas", "cudf", "polars", "polars-gpu"]
_X = {1: 0, 2: 1, 3: 2, 4: 1, 5: 0}
_EDGES = [(1, 2), (1, 3), (2, 3), (3, 4), (4, 5), (4, 1)]
_SOURCES = {s for s, _ in _EDGES}

_WHERE_A = {
    "a.id > 1": lambda a: a > 1,
    "a.x = 1 AND a.id < 3": lambda a: _X[a] == 1 and a < 3,
    "a.x = 1 OR a.id = 1": lambda a: _X[a] == 1 or a == 1,
    "NOT a.x = 0": lambda a: _X[a] != 0,
    "(a)-->({x: 2})": lambda a: any(s == a and _X[d] == 2 for s, d in _EDGES),
}
_WHERE_B = {
    "b.id > 2": lambda b: b > 2,
    "b.x = 0 OR b.id = 3": lambda b: _X[b] == 0 or b == 3,
    "NOT (b)-->()": lambda b: b not in _SOURCES,
}


def _graph(engine):
    if engine in {"polars", "polars-gpu"}:
        pytest.importorskip("polars", reason=f"{engine} engine lane requires Polars")
    if engine == "cudf" and not CUDF_LANE:
        pytest.skip("cudf tests need TEST_CUDF=1")
    if engine == "polars-gpu" and not POLARS_GPU_LANE:
        pytest.skip("requires actual polars-gpu")
    nodes = pd.DataFrame({"id": list(_X), "x": list(_X.values())})
    edges = pd.DataFrame(_EDGES, columns=["s", "d"])
    if engine == "cudf":
        import cudf
        nodes, edges = cudf.from_pandas(nodes), cudf.from_pandas(edges)
    elif engine in {"polars", "polars-gpu"}:
        import polars as pl
        nodes, edges = pl.from_pandas(nodes), pl.from_pandas(edges)
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


def _rows(query, engine):
    frame = _graph(engine).gfql(query, engine=engine)._nodes
    if hasattr(frame, "to_pandas"):
        frame = frame.to_pandas()
    return frame.to_dict("records")


@pytest.mark.parametrize("engine", _ENGINES)
@pytest.mark.parametrize("where_a,where_b", list(product(_WHERE_A, _WHERE_B)))
def test_both_wheres_filter(engine, where_a, where_b):
    expected = sorted((a, b) for a, b in _EDGES if _WHERE_A[where_a](a) and _WHERE_B[where_b](b))
    query = f"MATCH (a) WHERE {where_a} MATCH (a)-->(b) WHERE {where_b} RETURN "

    assert sorted((row["k"], row["j"]) for row in _rows(query + "a.id AS k, b.id AS j", engine)) == expected
    assert _rows(query + "count(b) AS c", engine) == [{"c": len(expected)}]


@pytest.mark.parametrize("engine", _ENGINES)
def test_parameter_and_negated_wheres_filter(engine):
    query = "MATCH (a) WHERE a.x = $x OR a.id = 1 MATCH (a)-->(b) WHERE NOT b.x = 1 RETURN a.id AS k, b.id AS j"
    frame = _graph(engine).gfql(query, params={"x": 1}, engine=engine)._nodes
    frame = frame.to_pandas() if hasattr(frame, "to_pandas") else frame
    assert sorted(zip(frame["k"], frame["j"])) == [(1, 3), (2, 3), (4, 1), (4, 5)]


@pytest.mark.parametrize("engine", _ENGINES)
def test_three_wheres_filter(engine):
    query = "MATCH (a) WHERE a.id > 1 MATCH (a) WHERE a.x = 1 MATCH (a)-->(b) WHERE b.id < 4 RETURN a.id AS k, b.id AS j"
    assert sorted((row["k"], row["j"]) for row in _rows(query, engine)) == [(2, 3), (4, 1)]


@pytest.mark.parametrize("engine", _ENGINES)
@pytest.mark.parametrize("bound,present", [(2, True), (5, False)])
def test_optional_where_after_a_carrying_with(engine, bound, present):
    query = f"MATCH (a {{id: 1}}) WITH a OPTIONAL MATCH (a)-->(b) WHERE b.id > {bound} RETURN count(b) > 0 AS present"
    assert _rows(query, engine) == [{"present": present}]


def test_optional_match_keeps_its_own_where():
    query = parse_cypher("MATCH (a) WHERE a.id = 1 OPTIONAL MATCH (a)-->(b) WHERE b.id > 2 RETURN a.id, b.id")
    assert query.where == query.matches[1].where
