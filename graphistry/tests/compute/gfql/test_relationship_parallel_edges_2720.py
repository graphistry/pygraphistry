"""Independent first-party pins for exact parallel-edge relationship multiplicity."""

import pandas as pd
import pytest

from graphistry.tests.compute.gfql.routes.switch import routes_off
from graphistry.tests.compute.gfql.test_endpoint_closure_matrix import (
    ALL_ENGINES, _bind, _require_engine,
)


def _edges(second_t=1):
    return pd.DataFrame({
        "eid": [100, 101, 102, 103],
        "s": [0, 0, 1, 1],
        "d": [1, 1, 2, 3],
        "t": [1, 2, second_t, second_t],
    })


def _graph(engine):
    return _bind(engine, pd.DataFrame({"id": [0, 1, 2, 3]}), _edges())


def _rows(frame):
    source = frame.to_pandas() if hasattr(frame, "to_pandas") else frame
    return sorted(tuple(row.values()) for row in source.to_dict("records"))


@pytest.mark.parametrize("engine", ALL_ENGINES)
def test_relationship_comparison_projected_multiset(engine):
    _require_engine(engine)
    graph = _graph(engine)
    query = "MATCH ()-[r1]->(n)-[r2]->() WHERE r1.t = r2.t RETURN r1.t AS value"
    assert _rows(graph.gfql(query, engine=engine)._nodes) == [(1,), (1,)]


@pytest.mark.parametrize("engine", ALL_ENGINES)
def test_relationship_comparison_distinct_and_count(engine):
    _require_engine(engine)
    graph = _graph(engine)
    distinct = (
        "MATCH ()-[r1]->(n)-[r2]->() WHERE r1.t = r2.t "
        "RETURN count(DISTINCT r1.t) AS values"
    )
    count = "MATCH ()-[r1]->(n)-[r2]->() WHERE r1.t = r2.t RETURN count(*) AS paths"
    assert _rows(graph.gfql(distinct, engine=engine)._nodes) == [(1,)]
    assert _rows(graph.gfql(count, engine=engine)._nodes) == [(2,)]


@pytest.mark.parametrize("engine", ALL_ENGINES)
def test_relationship_comparison_no_match_control(engine):
    _require_engine(engine)
    graph = _graph(engine)
    query = "MATCH ()-[r1]->(n)-[r2]->() WHERE r1.t = 3 AND r2.t = 3 RETURN r1.t AS value"
    assert _rows(graph.gfql(query, engine=engine)._nodes) == []
    count = "MATCH ()-[r1]->(n)-[r2]->() WHERE r1.t = 3 AND r2.t = 3 RETURN count(*) AS paths"
    assert _rows(graph.gfql(count, engine=engine)._nodes) == [(0,)]


@pytest.mark.parametrize("engine", ALL_ENGINES)
def test_relationship_comparison_exact_equality_no_match_and_route_off(engine):
    _require_engine(engine)
    graph = _bind(engine, pd.DataFrame({"id": [0, 1, 2, 3]}), _edges(second_t=3))
    projected = "MATCH ()-[r1]->(n)-[r2]->() WHERE r1.t = r2.t RETURN r1.t AS value"
    distinct = "MATCH ()-[r1]->(n)-[r2]->() WHERE r1.t = r2.t RETURN count(DISTINCT r1.t) AS values"
    count = "MATCH ()-[r1]->(n)-[r2]->() WHERE r1.t = r2.t RETURN count(*) AS paths"
    assert _rows(graph.gfql(projected, engine=engine)._nodes) == []
    assert _rows(graph.gfql(distinct, engine=engine)._nodes) == [(0,)]
    assert _rows(graph.gfql(count, engine=engine)._nodes) == [(0,)]
    with routes_off(["edge-where-semijoin"]):
        assert _rows(graph.gfql(projected, engine=engine)._nodes) == []
        assert _rows(graph.gfql(distinct, engine=engine)._nodes) == [(0,)]
        assert _rows(graph.gfql(count, engine=engine)._nodes) == [(0,)]


@pytest.mark.parametrize("engine", ALL_ENGINES)
def test_relationship_comparison_route_off(engine):
    _require_engine(engine)
    graph = _graph(engine)
    query = "MATCH ()-[r1]->(n)-[r2]->() WHERE r1.t = r2.t RETURN r1.t AS value"
    expected = _rows(graph.gfql(query, engine=engine)._nodes)
    for route in ("edge-where-semijoin",):
        with routes_off([route]):
            assert _rows(graph.gfql(query, engine=engine)._nodes) == expected
