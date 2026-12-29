"""First-party TCK-style pins for parallel edges under staged two-hop traversal."""

import pandas as pd
import pytest

import graphistry
from graphistry.tests.compute.gfql.routes.switch import routes_off
from graphistry.tests.compute.gfql.test_endpoint_closure_matrix import (
    ALL_ENGINES, _bind, _require_engine,
)


def _parallel_edges():
    return pd.DataFrame({
        "eid": [100, 101, 102, 103],
        "s": [0, 0, 1, 1],
        "d": [1, 1, 20, 21],
        "kind": ["keep", "drop", "keep", "keep"],
    })


def _graph(engine):
    nodes = pd.DataFrame({
        "id": [0, 1, 2, 20, 21],
        "kind": ["source", "middle", "right", "target-a", "target-b"],
    })
    return _bind(engine, nodes, _parallel_edges()).bind(edge="eid")


def _rows(frame):
    source = frame.to_pandas() if hasattr(frame, "to_pandas") else frame
    return sorted(tuple(row.values()) for row in source.to_dict("records"))


@pytest.mark.parametrize("engine", ALL_ENGINES)
def test_parallel_same_endpoint_edges_keep_path_multiplicity(engine):
    _require_engine(engine)
    graph = _graph(engine)
    query = (
        "MATCH (a)-[e1 {kind: 'keep'}]->(m)-[e2 {kind: 'keep'}]->(c) "
        "WHERE a.id = 0 AND m.id = 1 "
        "RETURN e1.eid AS first_edge, c.id AS target ORDER BY first_edge, target"
    )
    assert _rows(graph.gfql(query, engine=engine)._nodes) == [(100, 20), (100, 21)]


@pytest.mark.parametrize("engine", ALL_ENGINES)
def test_parallel_same_endpoint_distinct_and_count(engine):
    _require_engine(engine)
    graph = _graph(engine)
    distinct = (
        "MATCH (a)-[e1 {kind: 'keep'}]->(m)-[e2 {kind: 'keep'}]->(c) "
        "WHERE a.id = 0 AND m.id = 1 "
        "RETURN DISTINCT c.id AS target ORDER BY target"
    )
    count = (
        "MATCH (a)-[e1 {kind: 'keep'}]->(m)-[e2 {kind: 'keep'}]->(c) "
        "WHERE a.id = 0 AND m.id = 1 "
        "RETURN count(*) AS paths"
    )
    assert _rows(graph.gfql(distinct, engine=engine)._nodes) == [(20,), (21,)]
    assert _rows(graph.gfql(count, engine=engine)._nodes) == [(2,)]


@pytest.mark.parametrize("engine", ALL_ENGINES)
def test_parallel_same_endpoint_failing_edge_control(engine):
    _require_engine(engine)
    graph = _graph(engine)
    query = (
        "MATCH (a)-[e1 {kind: 'absent'}]->(m)-[e2 {kind: 'keep'}]->(c) "
        "WHERE a.id = 0 AND m.id = 1 "
        "RETURN e1.eid AS first_edge, c.id AS target"
    )
    assert _rows(graph.gfql(query, engine=engine)._nodes) == []


@pytest.mark.parametrize("engine", ALL_ENGINES)
def test_parallel_same_endpoint_route_off_parity(engine):
    _require_engine(engine)
    graph = _graph(engine)
    query = (
        "MATCH (a)-[e1 {kind: 'keep'}]->(m)-[e2 {kind: 'keep'}]->(c) "
        "WHERE a.id = 0 AND m.id = 1 "
        "RETURN e1.eid AS first_edge, c.id AS target ORDER BY first_edge, target"
    )
    expected = _rows(graph.gfql(query, engine=engine)._nodes)
    with routes_off(["cypher-fast"]):
        assert _rows(graph.gfql(query, engine=engine)._nodes) == expected
