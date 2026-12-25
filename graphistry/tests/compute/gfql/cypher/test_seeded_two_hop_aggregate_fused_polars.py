"""Parity and gating tests for the seeded two-hop Polars aggregate plans."""
import pandas as pd
import pytest

import graphistry
import graphistry.compute.gfql_unified as gfql_unified
from graphistry.tests.compute.gfql.engagement import fast_path_decisions

Q_L1 = 'MATCH (a {id: "a"})-[]->(b)-[]->(c) RETURN count(DISTINCT c.id) AS reached'
Q_L2_BODY = 'MATCH (p {id: "a"})-[r1 {active: true}]->(c1)-[r2 {active: true}]->(c2) '
Q_L2 = Q_L2_BODY + 'WHERE r1.type = "CONTROLS" AND r2.type = "OWNS" RETURN c2.id AS target, count(*) AS paths ORDER BY paths DESC, target ASC LIMIT 20'


def _frames(empty_edges=False, dup_nodes=False):
    nodes = pd.DataFrame({
        "id": ["a", "b", "c", "d", "e"], "kind": ["Person", "Company", "Company", "Person", "Company"],
        "active": [True, False, True, False, None], "score": [1, 2, 3, None, 5]})
    edges = pd.DataFrame({
        "src": ["a", "a", "a", "b", "b", "c", "c", "d", "e", "a", "a"],
        "dst": ["b", "b", "c", "c", "a", "d", "d", "d", "d", "a", "e"],
        "type": ["R", "R", "R", "OWNS", "R", "R", "R", "R", "OWNS", "R", "CONTROLS"],
        "active": [True, True, True, True, False, True, True, True, True, True, True]})
    if dup_nodes:
        nodes = pd.concat([nodes, nodes.iloc[[0]]], ignore_index=True)
    return nodes, edges.iloc[:0].copy() if empty_edges else edges


def _graph(engine="polars", **kwargs):
    nodes, edges = _frames(**kwargs)
    if engine in ("polars", "cudf"):
        mod = pytest.importorskip(engine)
        nodes, edges = mod.from_pandas(nodes), mod.from_pandas(edges)
    return graphistry.nodes(nodes, "id").edges(edges, "src", "dst")


def _run_full(graph, query):
    names = ("_execute_seeded_typed_hop_fast_path", "_execute_two_hop_count_fast_path",
             "_execute_seeded_node_lookup_fast_path")
    originals = {name: getattr(gfql_unified, name) for name in names}
    try:
        for name in names:
            setattr(gfql_unified, name, lambda *a, **k: None)
        return graph.gfql(query, engine="polars")
    finally:
        for name, fn in originals.items():
            setattr(gfql_unified, name, fn)


def _canon(result):
    nodes = result._nodes.to_pandas()
    nodes.columns = [str(c) for c in nodes.columns]
    return nodes if not len(nodes.columns) else nodes.sort_values(list(nodes.columns)).reset_index(drop=True)


def _assert_parity(graph, query):
    fast, full = graph.gfql(query, engine="polars"), _run_full(graph, query)
    pd.testing.assert_frame_equal(_canon(fast), _canon(full))
    assert list(fast._edges.columns) == list(full._edges.columns)
    assert len(fast._edges) == len(full._edges) == 0


QUERIES = [
    Q_L1, Q_L2,
    'MATCH (a {id: "a"})<-[]-(b)<-[]-(c) RETURN count(DISTINCT c.id) AS reached',
    'MATCH (a {id: "a"})<-[]-(b)-[]->(c) RETURN count(DISTINCT c.id) AS reached',
    'MATCH (a {id: "a"})-[{active: true}]->(b)-[{type: "R"}]->(c) RETURN count(DISTINCT c.id) AS reached',
    'MATCH (a {id: "a"})-[]->(b {kind: "Company"})-[]->(c {active: true}) RETURN count(DISTINCT c.id) AS reached',
    'MATCH (a {id: "a"})-[]->(b)-[]->(c) RETURN count(DISTINCT c.score) AS reached',
    Q_L2_BODY + 'WHERE r1.type = "R" AND r2.type = "R" RETURN c2.kind AS target, count(*) AS paths ORDER BY target ASC, paths DESC LIMIT 20',
]


@pytest.mark.route_engaged("cypher-fast")
@pytest.mark.parametrize("query,path", [(Q_L1, "two_hop_count"), (Q_L2, "seeded_typed_hop")])
def test_polars_paths_engage(query, path):
    assert fast_path_decisions(_graph("polars"), query, engine="polars").get(path) is True


@pytest.mark.parametrize("engine", ["pandas", "cudf"])
@pytest.mark.parametrize("query,path", [(Q_L1, "two_hop_count"), (Q_L2, "seeded_typed_hop")])
def test_non_polars_engines_decline(engine, query, path):
    assert fast_path_decisions(_graph(engine), query, engine=engine).get(path) is False


@pytest.mark.parametrize("kwargs", [{}, {"empty_edges": True}, {"dup_nodes": True}])
@pytest.mark.parametrize("query", QUERIES)
def test_fast_matches_full_pipeline(kwargs, query):
    _assert_parity(_graph("polars", **kwargs), query)


def test_base_results_match_independent_counts():
    graph = _graph("polars")
    assert graph.gfql(Q_L1, engine="polars")._nodes.to_dicts() == [{"reached": 5}]
    assert graph.gfql(Q_L2, engine="polars")._nodes.to_dicts() == [{"target": "d", "paths": 1}]
    empty = _graph("polars", empty_edges=True)
    assert empty.gfql(Q_L1, engine="polars")._nodes.to_dicts() == [{"reached": 0}]


@pytest.mark.parametrize("query", [
    'MATCH (p {id: "a"})-[r1]->(c1)-[r2]->(c2) RETURN c2.id AS target, count(*) AS paths ORDER BY paths DESC LIMIT 20',
    'MATCH (p {id: "a"})-[r1]->(c1)-[r2]->(c2) RETURN c2.id AS target, count(*) AS paths LIMIT 20',
    Q_L1 + ' ORDER BY reached LIMIT 5',
])
def test_unsupported_suffixes_decline_and_match_full(query):
    graph = _graph("polars")
    decisions = fast_path_decisions(graph, query, engine="polars")
    assert decisions.get("two_hop_count") is False and decisions.get("seeded_typed_hop") is False
    pd.testing.assert_frame_equal(_canon(graph.gfql(query, engine="polars")), _canon(_run_full(graph, query)))
