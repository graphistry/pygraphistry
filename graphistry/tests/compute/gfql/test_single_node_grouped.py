"""Boundaries for fused required single-node grouped aggregates."""

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

import graphistry
from graphistry.compute.ast import ASTCall
from graphistry.compute.gfql.cypher.lowering import compile_cypher_query
from graphistry.compute.gfql.cypher.parser import parse_cypher
from graphistry.compute.gfql.lazy import ExecutionTarget, target_mode
from graphistry.compute.gfql.lazy.engine.polars.chain_specializations.single_node_grouped import (
    try_execute_single_node_grouped_aggregate,
)
from graphistry.tests.compute.gfql.engagement import fast_path_decisions

pl = pytest.importorskip("polars")


def _graph(tmp_path: Path, *, lazy: bool = False):
    nodes = pl.DataFrame({
        "id": [1, 2, 3, 4],
        "kind": ["b", "a", "a", None],
        "status": [2, 2, 1, 1],
        "score": [1, None, 2, None],
    })
    if lazy:
        path = tmp_path / "single-node-grouped.parquet"
        nodes.write_parquet(path)
        nodes = pl.scan_parquet(path)
    return nodes, graphistry.nodes(nodes, "id")


def _run(graph, query: str, engine: str = "polars"):
    return graph.gfql(query, engine=engine, language="cypher")._nodes


def _assert_pandas(graph, nodes: pl.DataFrame, query: str):
    materialized = nodes.collect() if isinstance(nodes, pl.LazyFrame) else nodes
    expected = graphistry.nodes(materialized.to_pandas(), "id").gfql(query, engine="pandas", language="cypher")._nodes
    actual = _run(graph, query)
    expected_rows = [{key: (None if pd.isna(value) else value) for key, value in row.items()} for row in expected.to_dict("records")]
    actual_rows = [{key: (None if pd.isna(value) else value) for key, value in row.items()} for row in actual.to_dicts()]
    assert actual_rows == expected_rows
    return actual_rows


def _decline(graph, query: str):
    compiled = compile_cypher_query(parse_cypher(query))
    return try_execute_single_node_grouped_aggregate(
        graph, compiled, SimpleNamespace(route="row_pipeline"),
        engine="polars", policy=None, start_nodes=None,
    )


@pytest.mark.parametrize("lazy", [False, True])
def test_count_required_node_matches_pandas_and_engages(tmp_path, lazy):
    nodes, graph = _graph(tmp_path, lazy=lazy)
    query = (
        "MATCH (n) WHERE n.id IN [1, 2, 3, 4] "
        "RETURN n.kind AS kind, count(n) AS total ORDER BY kind ASC"
    )
    actual_rows = _assert_pandas(graph, nodes, query)
    assert actual_rows == [{"kind": "a", "total": 2}, {"kind": "b", "total": 1}, {"kind": None, "total": 1}]
    assert fast_path_decisions(graph, query, engine="polars")[
        "single_node_grouped_aggregate"
    ] is True


@pytest.mark.parametrize("lazy", [False, True])
def test_count_star_and_property_null_semantics_match_pandas(tmp_path, lazy):
    nodes, graph = _graph(tmp_path, lazy=lazy)
    star = (
        "MATCH (n) WHERE n.id IN [1, 2, 3, 4] "
        "RETURN n.kind AS kind, count(*) AS total ORDER BY kind ASC"
    )
    prop = (
        "MATCH (n) WHERE n.id IN [1, 2, 3, 4] "
        "RETURN n.kind AS kind, count(n.score) AS total ORDER BY kind ASC"
    )
    assert _assert_pandas(graph, nodes, star) == [
        {"kind": "a", "total": 2}, {"kind": "b", "total": 1}, {"kind": None, "total": 1},
    ]
    assert _assert_pandas(graph, nodes, prop) == [
        {"kind": "a", "total": 1}, {"kind": "b", "total": 1}, {"kind": None, "total": 0},
    ]


@pytest.mark.parametrize("lazy", [False, True])
def test_multi_key_order_tie_breaker_skip_and_limit(tmp_path, lazy):
    nodes, graph = _graph(tmp_path, lazy=lazy)
    query = (
        "MATCH (n) WHERE n.id IN [1, 2, 3, 4] RETURN n.kind AS kind, n.status AS status, "
        "count(n) AS total ORDER BY total DESC, kind ASC, status DESC"
    )
    assert _assert_pandas(graph, nodes, query) == [
        {"kind": "a", "status": 2, "total": 1}, {"kind": "a", "status": 1, "total": 1},
        {"kind": "b", "status": 2, "total": 1},
        {"kind": None, "status": 1, "total": 1},
    ]
    paged = query + " SKIP 1 LIMIT 1"
    assert _assert_pandas(graph, nodes, paged) == [
        {"kind": "a", "status": 1, "total": 1},
    ]


def test_empty_grouped_match_is_zero_rows():
    nodes = pl.DataFrame({"id": [1], "kind": ["a"]})
    graph = graphistry.nodes(nodes, "id")
    query = "MATCH (n {kind: 'missing'}) RETURN n.kind AS kind, count(n) AS total"
    assert _assert_pandas(graph, nodes, query) == []


def test_count_distinct_declines_and_matches_pandas(tmp_path):
    nodes, graph = _graph(tmp_path)
    query = (
        "MATCH (n) WHERE n.id IN [1, 2, 3, 4] "
        "RETURN n.kind AS kind, count(DISTINCT n.status) AS total ORDER BY kind ASC"
    )
    assert _assert_pandas(graph, nodes, query) == [
        {"kind": "a", "total": 2}, {"kind": "b", "total": 1}, {"kind": None, "total": 1},
    ]


def test_temporal_constructor_group_key_declines(tmp_path):
    nodes = pl.DataFrame({
        "id": [1, 2],
        "date_str": ["plain", "date({year: 2020})"],
    })
    graph = graphistry.nodes(nodes, "id")
    query = (
        "MATCH (n) RETURN n.date_str AS value, count(n) AS total "
        "ORDER BY value ASC"
    )
    assert _decline(graph, query) is None
    with pytest.raises(Exception):
        _run(graph, query)


def test_optional_match_and_gpu_decline(tmp_path):
    _, graph = _graph(tmp_path)
    assert _decline(graph, "OPTIONAL MATCH (n) RETURN n.kind AS kind, count(n) AS total") is None
    query = "MATCH (n) RETURN n.kind AS kind, count(n) AS total"
    with target_mode(ExecutionTarget.GPU):
        assert _decline(graph, query) is None


@pytest.mark.parametrize("route", ["polars-single-node", "cypher-fast"])
def test_route_off_declines_and_matches_pandas(tmp_path, route):
    nodes, graph = _graph(tmp_path)
    query = "MATCH (n) RETURN n.kind AS kind, count(n) AS total ORDER BY kind ASC"
    from graphistry.tests.compute.gfql.routes.switch import routes_off
    with routes_off([route]):
        seen = fast_path_decisions(graph, query, engine="polars")
        assert seen.get("single_node_grouped_aggregate") is not True
    actual = _run(graph, query).to_dicts()
    assert [{key: (None if pd.isna(value) else value) for key, value in row.items()} for row in actual] == [
        {"kind": "a", "total": 2}, {"kind": "b", "total": 1}, {"kind": None, "total": 1},
    ]
