"""Grouped whole-entity keys preserve row identity instead of collapsing to null."""
from graphistry.tests.gpu_lanes import POLARS_GPU_LANE
from graphistry.tests.gpu_lanes import CUDF_LANE

from collections import Counter

import os

import pandas as pd
import pytest

import graphistry

try:
    import polars
except ImportError:
    polars = None

ENGINES = [
    "pandas",
    pytest.param("polars", marks=pytest.mark.skipif(polars is None, reason="polars not installed")),
    pytest.param(
        "polars-gpu",
        marks=[
            pytest.mark.skipif(polars is None, reason="polars not installed"),
            pytest.mark.skipif(
                not POLARS_GPU_LANE,
                reason="requires actual polars-gpu",
            ),
        ],
    ),
    pytest.param(
        "cudf",
        marks=pytest.mark.skipif(
            not CUDF_LANE, reason="cudf tests need TEST_CUDF=1"
        ),
    ),
]

NODES = pd.DataFrame({"id": ["a", "b1", "b2"], "label__L": [True, False, False]})
EDGES = pd.DataFrame({"s": ["a", "a"], "d": ["b1", "b2"], "type": ["A", "A"]})
CONVERGING_NODES = pd.DataFrame(
    {"id": ["a", "c", "b1", "b2"], "label__L": [True, True, False, False]}
)
CONVERGING_EDGES = pd.DataFrame(
    {"s": ["a", "c", "a"], "d": ["b1", "b1", "b2"], "type": ["A", "A", "A"]}
)


def _graph(engine):
    if engine in {"polars", "polars-gpu"}:
        pl = pytest.importorskip("polars")
        nodes, edges = pl.from_pandas(NODES), pl.from_pandas(EDGES)
    elif engine == "cudf":
        cudf = pytest.importorskip("cudf")
        nodes, edges = cudf.from_pandas(NODES), cudf.from_pandas(EDGES)
    else:
        nodes, edges = NODES.copy(), EDGES.copy()
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


def _converging_graph(engine):
    if engine in {"polars", "polars-gpu"}:
        pl = pytest.importorskip("polars")
        nodes, edges = pl.from_pandas(CONVERGING_NODES), pl.from_pandas(CONVERGING_EDGES)
    elif engine == "cudf":
        cudf = pytest.importorskip("cudf")
        nodes, edges = cudf.from_pandas(CONVERGING_NODES), cudf.from_pandas(CONVERGING_EDGES)
    else:
        nodes, edges = CONVERGING_NODES.copy(), CONVERGING_EDGES.copy()
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


def _run(engine, query, graph_factory=_graph):
    frame = graph_factory(engine).gfql(query, engine=engine)._nodes
    if hasattr(frame, "to_pandas"):
        frame = frame.to_pandas()
    if isinstance(frame, pd.DataFrame):
        rows = frame.to_dict(orient="records")
        columns = frame.columns.tolist()
    else:
        rows = frame.to_dicts()
        columns = frame.columns
    return columns, rows


def _identity_counts(columns, rows, alias="a"):
    assert not any(str(column).startswith("__cypher_reentry_") for column in columns)
    return Counter(
        (row.get(f"{alias}.id", row.get(alias)), int(row["n"]))
        for row in rows
        if isinstance(row, dict)
    )


@pytest.mark.parametrize("engine", ENGINES)
def test_whole_node_group_key_preserves_identity(engine):
    result = _run(engine, "MATCH (a:L)-[rel]->(b) RETURN a, count(*) AS n")
    assert _identity_counts(*result) == Counter({("a", 2): 1})


@pytest.mark.parametrize("engine", ENGINES)
def test_whole_node_group_key_preserves_identity_after_with(engine):
    result = _run(
        engine,
        "MATCH (a:L)-[rel]->(b) WITH a MATCH (a)-[rel]->(b) RETURN a, count(*) AS n",
    )
    assert _identity_counts(*result) == Counter({("a", 4): 1})


@pytest.mark.parametrize("engine", ENGINES)
def test_distinct_whole_node_group_key_preserves_identity(engine):
    result = _run(engine, "MATCH (a:L)-[rel]->(b) RETURN DISTINCT a, count(*) AS n")
    assert _identity_counts(*result) == Counter({("a", 2): 1})


@pytest.mark.parametrize("engine", ENGINES)
def test_whole_relationship_group_keys_stay_identity_distinct(engine):
    query = "MATCH (a:L)-[rel]->(b) RETURN rel, count(*) AS n"
    if engine in {"polars", "polars-gpu"}:
        with pytest.raises(NotImplementedError, match="row op 'with_'"):
            _run(engine, query)
        return
    result = _run(engine, query)
    assert _identity_counts(*result, alias="rel") == Counter({("[:A]", 1): 2})


@pytest.mark.parametrize("engine", ENGINES)
def test_converging_end_alias_group_keys_preserve_identity(engine):
    result = _run(
        engine,
        "MATCH (a:L)-[r]->(b) RETURN b, count(*) AS n",
        graph_factory=_converging_graph,
    )
    assert _identity_counts(*result, alias="b") == Counter({("b1", 2), ("b2", 1)})


@pytest.mark.parametrize("engine", ENGINES)
def test_converging_end_alias_group_keys_preserve_identity_after_with(engine):
    result = _run(
        engine,
        "MATCH (a:L)-[r]->(b) WITH b "
        "MATCH (b)<-[r2]-(c) RETURN b, count(*) AS n",
        graph_factory=_converging_graph,
    )
    assert _identity_counts(*result, alias="b") == Counter({("b1", 4), ("b2", 1)})


def _lone_node_graph(engine, id_column):
    nodes = pd.DataFrame({id_column: [1, 2, 3], "p": [1, 1, 2]})
    edges = pd.DataFrame({"s": [1], "d": [2]})
    if engine in {"polars", "polars-gpu"}:
        pl = pytest.importorskip("polars")
        nodes, edges = pl.from_pandas(nodes), pl.from_pandas(edges)
    elif engine == "cudf":
        cudf = pytest.importorskip("cudf")
        nodes, edges = cudf.from_pandas(nodes), cudf.from_pandas(edges)
    return graphistry.nodes(nodes, id_column).edges(edges, "s", "d")


@pytest.mark.parametrize("id_column", ["id", "nid"])
@pytest.mark.parametrize("query", [
    "MATCH (a) WITH a, count(*) AS c RETURN a.{id} AS out, c AS n",
    "MATCH (a) WITH a AS x, count(*) AS c RETURN x.{id} AS out, c AS n",
    "MATCH (a) WITH a AS x, count(*) AS c WITH x, c RETURN x.{id} AS out, c AS n",
    "MATCH (a) WITH a, count(*) AS c WITH a, sum(c) AS s RETURN a.{id} AS out, s AS n",
])
@pytest.mark.parametrize("engine", ENGINES)
def test_lone_node_group_key_keeps_node_id(engine, query, id_column):
    query = query.format(id=id_column)

    def graph_factory(engine_name):
        return _lone_node_graph(engine_name, id_column)

    if engine in {"polars", "polars-gpu"}:
        with pytest.raises(NotImplementedError):
            _run(engine, query, graph_factory=graph_factory)
        return
    columns, rows = _run(engine, query, graph_factory=graph_factory)
    assert columns == ["out", "n"]
    assert sorted((row["out"], row["n"]) for row in rows) == [(1, 1), (2, 1), (3, 1)]


DATAFRAME_ENGINES = ["pandas", pytest.param("cudf", marks=pytest.mark.skipif(not CUDF_LANE, reason="cudf tests need TEST_CUDF=1"))]


@pytest.mark.parametrize("ids", [[1, 2, 3], ["n1", "n2", "n3"]], ids=["integer", "string"])
@pytest.mark.parametrize("tail, expected", [
    ("WITH a, count(*) AS c WITH a, sum(c) + 1 AS s RETURN a.id AS out, s AS n", [(0, 2), (1, 2), (2, 2)]),
    ("WITH a, count(*) AS c WHERE a.id = $second RETURN a.id AS out, c AS n", [(1, 1)]),
    ("WITH a, count(*) AS c ORDER BY a.id DESC LIMIT 1 RETURN a.id AS out, c AS n", [(2, 1)]),
    ("WITH a, count(*) AS c WITH DISTINCT a, c RETURN a.id AS out, c AS n", [(0, 1), (1, 1), (2, 1)]),
], ids=["expression-over-aggregate", "where", "order-limit", "distinct"])
@pytest.mark.parametrize("engine", DATAFRAME_ENGINES)
def test_node_id_survives_later_clauses(engine, tail, expected, ids):
    nodes, edges = pd.DataFrame({"id": ids, "p": [1, 1, 2]}), pd.DataFrame({"s": ids[:1], "d": ids[1:2]})
    if engine == "cudf":
        cudf = pytest.importorskip("cudf")
        nodes, edges = cudf.from_pandas(nodes), cudf.from_pandas(edges)
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    table = g.gfql("MATCH (a) " + tail, engine=engine, params={"second": ids[1]})._nodes
    table = table.to_pandas() if hasattr(table, "to_pandas") else table
    assert list(table.columns) == ["out", "n"]
    assert sorted(zip(table["out"], table["n"])) == [(ids[row], n) for row, n in expected]


@pytest.mark.parametrize("engine", DATAFRAME_ENGINES)
def test_return_star_shows_the_node_and_no_internal_column(engine):
    table = _lone_node_graph(engine, "id").gfql("MATCH (a) WITH a, count(*) AS c RETURN *", engine=engine)._nodes
    assert list(table.columns) == ["a", "c"]
