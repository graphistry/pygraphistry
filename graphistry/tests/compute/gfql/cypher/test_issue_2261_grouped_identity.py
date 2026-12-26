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


NODE_P1, NODE_P2 = "({p: 1})", "({p: 2})"


@pytest.mark.parametrize("id_column", ["id", "nid"])
@pytest.mark.parametrize("tail, columns, expected", [
    ("WITH a, count(*) AS c RETURN a, sum(c) AS s",
     ["a", "s"], [(NODE_P1, 1), (NODE_P1, 1), (NODE_P2, 1)]),
    ("WITH a, count(*) AS c RETURN a, sum(c) + 1 AS s",
     ["a", "s"], [(NODE_P1, 2), (NODE_P1, 2), (NODE_P2, 2)]),
    ("WITH a AS b, count(*) AS c RETURN b, sum(c) AS s",
     ["b", "s"], [(NODE_P1, 1), (NODE_P1, 1), (NODE_P2, 1)]),
    ("WITH a, count(*) AS c RETURN DISTINCT a",
     ["a"], [(NODE_P1,), (NODE_P1,), (NODE_P2,)]),
    ("WITH a, count(*) AS c RETURN DISTINCT a AS x, c",
     ["x", "c"], [(NODE_P1, 1), (NODE_P1, 1), (NODE_P2, 1)]),
    ("WITH a, a AS b, count(*) AS c RETURN DISTINCT a, b",
     ["a", "b"], [(NODE_P1, NODE_P1), (NODE_P1, NODE_P1), (NODE_P2, NODE_P2)]),
    ("WITH a, count(*) AS c RETURN count(DISTINCT a) AS v",
     ["v"], [(3,)]),
    ("WITH a, count(*) AS c RETURN c, count(DISTINCT a) AS v",
     ["c", "v"], [(1, 3)]),
    ("WITH a, count(*) AS c RETURN a, count(DISTINCT a) AS v",
     ["a", "v"], [(NODE_P1, 1), (NODE_P1, 1), (NODE_P2, 1)]),
    ("WITH a, count(*) AS c RETURN count(DISTINCT a) AS v, count(DISTINCT a) AS w",
     ["v", "w"], [(3, 3)]),
    ("WITH a, count(*) AS c WITH a, count(DISTINCT a) AS v RETURN a, v",
     ["a", "v"], [(NODE_P1, 1), (NODE_P1, 1), (NODE_P2, 1)]),
    ("WITH a, count(*) AS c RETURN a AS b, count(DISTINCT a) AS v",
     ["b", "v"], [(NODE_P1, 1), (NODE_P1, 1), (NODE_P2, 1)]),
    ("WITH a, count(*) AS c WITH a, sum(c) AS s RETURN DISTINCT a",
     ["a"], [(NODE_P1,), (NODE_P1,), (NODE_P2,)]),
    ("WITH a, count(*) AS c WITH a AS b, sum(c) AS s RETURN b, sum(s) AS t",
     ["b", "t"], [(NODE_P1, 1), (NODE_P1, 1), (NODE_P2, 1)]),
    ("WITH a, count(*) AS c WHERE c > 0 RETURN a, sum(c) AS s ORDER BY s",
     ["a", "s"], [(NODE_P1, 1), (NODE_P1, 1), (NODE_P2, 1)]),
    ("WITH a, count(*) AS c ORDER BY c RETURN DISTINCT a",
     ["a"], [(NODE_P1,), (NODE_P1,), (NODE_P2,)]),
], ids=[
    "regroup", "expression-over-aggregate", "rename", "distinct", "distinct-scalar",
    "two-nodes", "count-distinct", "grouped-count-distinct",
    "node-and-count-distinct", "count-distinct-twice", "with-node-and-count-distinct",
    "renamed-node-and-count-distinct", "chain-distinct",
    "chain-regroup", "where-order", "order-distinct",
])
@pytest.mark.parametrize("engine", ENGINES)
def test_equal_property_nodes_stay_apart_after_grouped_with(engine, tail, columns, expected, id_column):
    graph = _lone_node_graph(engine, id_column)
    table = graph.gfql("MATCH (a) " + tail, engine=engine)._nodes
    table = table.to_pandas() if hasattr(table, "to_pandas") else table
    assert list(table.columns) == columns
    assert sorted(table.itertuples(index=False, name=None)) == expected


@pytest.mark.parametrize("tail, column, expected", [
    ("RETURN a, sum(c) AS s", "s", [1, 1, 1]),
    ("RETURN DISTINCT a", "a", ["()", "()", "()"]),
    ("RETURN count(DISTINCT a) AS v", "v", [3]),
], ids=["regroup", "distinct", "count-distinct"])
@pytest.mark.parametrize("engine", ENGINES)
def test_nodes_with_only_an_id_stay_apart_after_grouped_with(engine, tail, column, expected):
    nodes, edges = pd.DataFrame({"id": [1, 2, 3]}), pd.DataFrame({"s": [1], "d": [2]})
    if engine in {"polars", "polars-gpu"}:
        pl = pytest.importorskip("polars")
        nodes, edges = pl.from_pandas(nodes), pl.from_pandas(edges)
    elif engine == "cudf":
        cudf = pytest.importorskip("cudf")
        nodes, edges = cudf.from_pandas(nodes), cudf.from_pandas(edges)
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    table = g.gfql("MATCH (a) WITH a, count(*) AS c " + tail, engine=engine)._nodes
    table = table.to_pandas() if hasattr(table, "to_pandas") else table
    assert table[column].tolist() == expected


@pytest.mark.parametrize("engine", DATAFRAME_ENGINES)
def test_two_node_relationship_match_regroups_by_identity(engine):
    nodes = pd.DataFrame({"id": [1, 2, 3], "p": [1, 1, 2]})
    edges = pd.DataFrame({"s": [1, 2, 3], "d": [2, 3, 1]})
    if engine == "cudf":
        cudf = pytest.importorskip("cudf")
        nodes, edges = cudf.from_pandas(nodes), cudf.from_pandas(edges)
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    query = "MATCH (a)-[r]->(b) WITH a, b, count(*) AS c RETURN count(DISTINCT a) AS x, count(DISTINCT b) AS y"
    table = g.gfql(query, engine=engine)._nodes
    table = table.to_pandas() if hasattr(table, "to_pandas") else table
    assert table.to_dict(orient="records") == [{"x": 3, "y": 3}]
