"""``WITH a MATCH`` seeds only the carried alias: comma patterns and shortestPath see every other node (#2904)."""
from __future__ import annotations

import pandas as pd
import pytest

import graphistry
from graphistry.tests.gpu_lanes import CUDF_LANE

ENGINES = ["pandas", pytest.param("cudf", marks=pytest.mark.skipif(not CUDF_LANE, reason="cuDF lane off: set TEST_CUDF=1"))]
ONE = "MATCH (a:Person {id:'p1'}) WITH a "


def _graph(engine):
    nodes = pd.DataFrame({"id": ["p1", "p2", "p3"], "label__Person": [True] * 3})
    edges = pd.DataFrame({"s": ["p1", "p2"], "d": ["p2", "p3"], "type": ["KNOWS"] * 2})
    if engine == "cudf":
        cudf = pytest.importorskip("cudf")
        nodes, edges = cudf.from_pandas(nodes), cudf.from_pandas(edges)
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


def _rows(engine, query):
    out = _graph(engine).gfql(query, engine=engine)._nodes
    out = out.to_pandas() if engine == "cudf" else out
    return out.to_dict(orient="records")


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("pattern", [
    "MATCH (b:Person {id:'p3'}), path = shortestPath((a)-[:KNOWS*]->(b)) ",
    "MATCH path = shortestPath((a)-[:KNOWS*]->(b:Person {id:'p3'})) ",
    "MATCH path = shortestPath((b:Person {id:'p3'})<-[:KNOWS*]-(a)) ",
    "OPTIONAL MATCH path = shortestPath((a)-[:KNOWS*]->(b:Person {id:'p3'})) ",
], ids=["comma", "single", "carried-last", "optional"])
def test_shortest_path_after_with_reaches_a_node_that_was_not_carried(engine, pattern):
    assert _rows(engine, ONE + pattern + "RETURN length(path) AS hops") == [{"hops": 2}]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("pattern", ["(a), (b:Person {id:'p3'})", "(b:Person {id:'p3'}), (a)"], ids=["carried-first", "carried-last"])
def test_a_comma_pattern_after_with_joins_the_carried_rows_to_every_match(engine, pattern):
    assert _rows(engine, ONE + f"MATCH {pattern} RETURN a.id AS a_id, b.id AS b_id") == [{"a_id": "p1", "b_id": "p3"}]


@pytest.mark.parametrize("engine", ENGINES)
def test_every_carried_row_is_joined_and_the_filter_on_it_holds(engine):
    query = ("MATCH (a:Person) WHERE a.id <> 'p3' WITH a MATCH (a), (b:Person {id:'p3'}) "
             "RETURN a.id AS a_id, b.id AS b_id ORDER BY a_id")

    assert _rows(engine, query) == [{"a_id": "p1", "b_id": "p3"}, {"a_id": "p2", "b_id": "p3"}]


@pytest.mark.parametrize("engine", ENGINES)
def test_without_with_and_before_with_are_unchanged(engine):
    both = "MATCH (a:Person {id:'p1'}), (b:Person {id:'p3'}), path = shortestPath((a)-[:KNOWS*]->(b)) "
    assert _rows(engine, both + "RETURN length(path) AS hops") == [{"hops": 2}]
    assert _rows(engine, ONE + "MATCH (a)-[:KNOWS*]->(b:Person {id:'p3'}) RETURN b.id AS b_id") == [{"b_id": "p3"}]
