"""Staged converging two-hop CPU-Polars route and pandas parity."""

from pathlib import Path

import pandas as pd
import pytest

import graphistry
from graphistry.tests.compute.gfql.engagement import fast_path_decisions

pl = pytest.importorskip("polars")


def _graph(
    tmp_path: Path, *, lazy: bool = False,
):
    nodes = pl.DataFrame({
        "id": list(range(6)),
        "kind": ["A", "X", "B", "Y", "Z", "MISSING"],
    })
    edges = pl.DataFrame({
        "src": [0, 2, 0, 0, 2, 3],
        "dst": [1, 1, 1, 4, 4, 4],
        "edge_type": ["T", "T", "T", "T", "T", "T"],
    })
    if lazy:
        node_path = tmp_path / "converging-nodes.parquet"
        edge_path = tmp_path / "converging-edges.parquet"
        nodes.write_parquet(node_path)
        edges.write_parquet(edge_path)
        node_frame, edge_frame = pl.scan_parquet(node_path), pl.scan_parquet(edge_path)
    else:
        node_frame, edge_frame = nodes, edges
    return nodes, edges, graphistry.nodes(node_frame, "id").edges(edge_frame, "src", "dst")


def _query(a_ids: str, b_ids: str, *, suffix: str = "ORDER BY entity_id LIMIT 1000") -> str:
    return (
        "MATCH (a)-[e1 {edge_type: 'T'}]->(x)<-[e2 {edge_type: 'T'}]-(b) "
        f"WHERE a.id IN {a_ids} AND b.id IN {b_ids} "
        f"RETURN DISTINCT x.id AS entity_id {suffix}"
    )


def _assert_pandas_parity(graph, nodes: pl.DataFrame, query: str) -> pl.DataFrame:
    expected = graphistry.nodes(nodes.to_pandas(), "id").edges(
        graph._edges.to_pandas(), "src", "dst"
    ).gfql(query, engine="pandas", language="cypher")._nodes
    actual = graph.gfql(query, engine="polars", language="cypher")._nodes
    actual_records = actual.to_dicts()
    expected_records = expected.to_dict("records")
    assert actual_records == expected_records
    return actual


def test_seeded_converging_matches_pandas_and_engages(tmp_path):
    nodes, _, graph = _graph(tmp_path)
    query = _query("[0]", "[0, 2]")
    actual = _assert_pandas_parity(graph, nodes, query)
    assert actual["entity_id"].to_list() == [1, 4]
    assert fast_path_decisions(graph, query, engine="polars")[
        "seeded_lazy_converging"
    ] is True


def test_same_relationship_is_excluded(tmp_path):
    nodes = pl.DataFrame({"id": [0, 1], "kind": ["A", "X"]})
    edges = pl.DataFrame({"src": [0], "dst": [1], "edge_type": ["T"]})
    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    query = _query("[0]", "[0]")
    actual = graph.gfql(query, engine="polars", language="cypher")._nodes
    assert actual.height == 0


def test_parallel_relationships_are_included(tmp_path):
    nodes = pl.DataFrame({"id": [0, 1], "kind": ["A", "X"]})
    edges = pl.DataFrame({
        "src": [0, 0], "dst": [1, 1], "edge_type": ["T", "T"],
    })
    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    query = _query("[0]", "[0]")
    actual = graph.gfql(query, engine="polars", language="cypher")._nodes
    assert actual["entity_id"].to_list() == [1]


def test_relationship_identity_is_original_edge_row(tmp_path):
    nodes = pl.DataFrame({"id": [0, 1, 2], "kind": list("AXB")})
    edges = pl.DataFrame({
        "src": [2, 0],
        "dst": [1, 1],
        "edge_type": ["T", "T"],
    })
    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    query = _query("[0]", "[2]")
    actual = graph.gfql(query, engine="polars", language="cypher")._nodes
    assert actual["entity_id"].to_list() == [1]


def test_missing_seed_middle_or_target_is_empty(tmp_path):
    nodes, _, graph = _graph(tmp_path)
    for query in (_query("[5]", "[0, 2]"), _query("[0]", "[5]")):
        assert graph.gfql(query, engine="polars", language="cypher")._nodes.height == 0
    missing_x = (
        "MATCH (a)-[e1 {edge_type: 'T'}]->(x {kind: 'MISSING'})<-"
        "[e2 {edge_type: 'T'}]-(b) WHERE a.id IN [0] AND b.id IN [0, 2] "
        "RETURN DISTINCT x.id AS entity_id"
    )
    assert graph.gfql(missing_x, engine="polars", language="cypher")._nodes.height == 0


def test_order_and_limit_use_distinct_entities(tmp_path):
    nodes, _, graph = _graph(tmp_path)
    query = _query("[0]", "[0, 2]", suffix="ORDER BY entity_id DESC LIMIT 1")
    actual = _assert_pandas_parity(graph, nodes, query)
    assert actual["entity_id"].to_list() == [4]


def test_lazy_parquet_matches_eager(tmp_path):
    nodes, _, lazy_graph = _graph(tmp_path, lazy=True)
    query = _query("[0]", "[0, 2]")
    eager_nodes, _, eager_graph = _graph(tmp_path)
    expected = eager_graph.gfql(query, engine="polars", language="cypher")._nodes
    actual = lazy_graph.gfql(query, engine="polars", language="cypher")._nodes
    assert actual.to_dicts() == expected.to_dicts()
    assert actual.to_dicts() == [{"entity_id": 1}, {"entity_id": 4}]
    assert nodes.height == 6
