"""Preserve incoming binding multiplicity in OPTIONAL MATCH shortestPath with WHERE (#2809)."""
import pandas as pd
import pytest

import graphistry
from graphistry.tests.gpu_lanes import CUDF_LANE


_ENGINES = ["pandas", "cudf"]


def _make_graph(engine, *, nodes_df=None, edges_df=None):
    if engine == "cudf" and not CUDF_LANE:
        pytest.skip("cudf tests need TEST_CUDF=1")
    if nodes_df is None:
        nodes_df = pd.DataFrame({
            "id": ["a1", "b1", "b2", "b3"],
            "kind": ["A", "B", "B", "B"],
            "score": [None, 1.0, 2.0, None],
        })
    if edges_df is None:
        edges_df = pd.DataFrame({
            "s": ["a1", "a1", "a1"],
            "d": ["b1", "b2", "b3"],
            "type": ["R", "R", "R"],
        })
    if engine == "cudf":
        import cudf

        nodes_df = cudf.from_pandas(nodes_df)
        edges_df = cudf.from_pandas(edges_df)
    return graphistry.nodes(nodes_df, "id").edges(edges_df, "s", "d")


def _rows(g, query, engine):
    df = g.gfql(query, engine=engine)._nodes
    if engine == "cudf":
        df = df.to_pandas()
    out = []
    for rec in df.to_dict("records"):
        norm = {}
        for k, v in rec.items():
            if pd.isna(v):
                norm[k] = None
            elif isinstance(v, float) and v.is_integer():
                norm[k] = int(v)
            else:
                norm[k] = v
        out.append(norm)
    return out


@pytest.mark.parametrize("engine", _ENGINES)
def test_optional_shortest_path_rejects_all_paths_keeps_every_incoming_binding(engine):
    g = _make_graph(engine)
    q = (
        "MATCH (a {kind:'A'}), (b {kind:'B'}) "
        "OPTIONAL MATCH p = shortestPath((a)-[:R*]->(b)) "
        "WHERE length(p) = 99 "
        "RETURN a.id AS aid, b.id AS bid, length(p) AS hops, p IS NULL AS missing "
        "ORDER BY aid, bid"
    )
    assert _rows(g, q, engine) == [
        {"aid": "a1", "bid": "b1", "hops": None, "missing": True},
        {"aid": "a1", "bid": "b2", "hops": None, "missing": True},
        {"aid": "a1", "bid": "b3", "hops": None, "missing": True},
    ]


@pytest.mark.parametrize("engine", _ENGINES)
def test_optional_shortest_path_rejects_some_paths_null_extends_only_rejected(engine):
    g = _make_graph(engine)
    q = (
        "MATCH (a {kind:'A'}), (b {kind:'B'}) "
        "OPTIONAL MATCH p = shortestPath((a)-[:R*]->(b)) "
        "WHERE length(p) <= 1 AND b.id <> 'b2' "
        "RETURN a.id AS aid, b.id AS bid, length(p) AS hops, p IS NULL AS missing "
        "ORDER BY aid, bid"
    )
    assert _rows(g, q, engine) == [
        {"aid": "a1", "bid": "b1", "hops": 1, "missing": False},
        {"aid": "a1", "bid": "b2", "hops": None, "missing": True},
        {"aid": "a1", "bid": "b3", "hops": 1, "missing": False},
    ]


@pytest.mark.parametrize("engine", _ENGINES)
def test_optional_shortest_path_literal_predicate_does_not_drop_required_node(engine):
    g = _make_graph(engine)
    q = (
        "MATCH (a {kind:'A'}), (b {kind:'B'}) "
        "OPTIONAL MATCH p = shortestPath((a)-[:R*]->(b)) "
        "WHERE b.id <> 'b2' "
        "RETURN a.id AS aid, b.id AS bid, length(p) AS hops, p IS NULL AS missing "
        "ORDER BY aid, bid"
    )
    assert _rows(g, q, engine) == [
        {"aid": "a1", "bid": "b1", "hops": 1, "missing": False},
        {"aid": "a1", "bid": "b2", "hops": None, "missing": True},
        {"aid": "a1", "bid": "b3", "hops": 1, "missing": False},
    ]


@pytest.mark.parametrize("engine", _ENGINES)
def test_optional_shortest_path_three_valued_logic_and_disconnected_source(engine):
    nodes = pd.DataFrame({
        "id": ["a1", "a2", "b1", "b2", "b3"],
        "kind": ["A", "A", "B", "B", "B"],
        "score": [None, None, 1.0, 2.0, None],
    })
    edges = pd.DataFrame({"s": ["a1", "a1"], "d": ["b1", "b2"], "type": ["R", "R"]})
    g = _make_graph(engine, nodes_df=nodes, edges_df=edges)
    q = (
        "MATCH (a {kind:'A'}), (b {kind:'B'}) "
        "OPTIONAL MATCH p = shortestPath((a)-[:R*]->(b)) "
        "WHERE length(p) = 1 AND b.score = 1 "
        "RETURN a.id AS aid, b.id AS bid, length(p) AS hops, p IS NULL AS missing "
        "ORDER BY aid, bid"
    )
    assert _rows(g, q, engine) == [
        {"aid": "a1", "bid": "b1", "hops": 1, "missing": False},
        {"aid": "a1", "bid": "b2", "hops": None, "missing": True},
        {"aid": "a1", "bid": "b3", "hops": None, "missing": True},
        {"aid": "a2", "bid": "b1", "hops": None, "missing": True},
        {"aid": "a2", "bid": "b2", "hops": None, "missing": True},
        {"aid": "a2", "bid": "b3", "hops": None, "missing": True},
    ]


@pytest.mark.parametrize("engine", _ENGINES)
def test_optional_shortest_path_zero_incoming_bindings_returns_empty(engine):
    g = _make_graph(engine)
    q = (
        "MATCH (a {kind:'NONE'}), (b {kind:'B'}) "
        "OPTIONAL MATCH p = shortestPath((a)-[:R*]->(b)) "
        "WHERE length(p) = 99 "
        "RETURN a.id AS aid, b.id AS bid, length(p) AS hops"
    )
    assert _rows(g, q, engine) == []


@pytest.mark.parametrize("engine", _ENGINES)
def test_plain_shortest_path_where_still_drops_unmatched_rows(engine):
    g = _make_graph(engine)
    q = (
        "MATCH (a {kind:'A'}), (b {kind:'B'}) "
        "MATCH p = shortestPath((a)-[:R*]->(b)) "
        "WHERE length(p) = 99 "
        "RETURN a.id AS aid, b.id AS bid, length(p) AS hops"
    )
    assert _rows(g, q, engine) == []


@pytest.mark.parametrize("engine", _ENGINES)
def test_optional_shortest_path_grouped_count_preserves_multiplicity(engine):
    g = _make_graph(engine)
    q = (
        "MATCH (a {kind:'A'}), (b {kind:'B'}) "
        "OPTIONAL MATCH p = shortestPath((a)-[:R*]->(b)) "
        "WHERE length(p) = 99 "
        "RETURN a.id AS aid, count(*) AS c, count(length(p)) AS matched "
        "ORDER BY aid"
    )
    assert _rows(g, q, engine) == [
        {"aid": "a1", "c": 3, "matched": 0},
    ]
