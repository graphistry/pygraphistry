"""Staged converging two-hop CPU-Polars route and pandas parity."""

from pathlib import Path
from dataclasses import replace as replace_dataclass
import math

import pandas as pd
import pytest
from types import SimpleNamespace

import graphistry
from graphistry.compute.gfql.cypher.lowering import compile_cypher_query
from graphistry.compute.gfql.cypher.parser import parse_cypher
from graphistry.compute.ast import ASTCall
from graphistry.compute.gfql.lazy import ExecutionTarget, target_mode
from graphistry.compute.gfql.lazy.engine.polars.hop_parquet import (
    _MAX_PREDICATE_IDS,
    _filter_ids,
)
from graphistry.compute.gfql.lazy.engine.polars.chain_specializations.seeded_converging import (
    try_execute_seeded_converging_two_hop,
    _project_items,
    _suffix_allowed,
)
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
        graph._edges.collect().to_pandas() if isinstance(graph._edges, pl.LazyFrame) else graph._edges.to_pandas(),
        "src", "dst",
    ).gfql(query, engine="pandas", language="cypher")._nodes
    actual = graph.gfql(query, engine="polars", language="cypher")._nodes
    actual_records = actual.to_dicts()
    expected_records = expected.to_dict("records")
    assert actual_records == expected_records
    return actual


def _decline(graph, query: str, *, row_pipeline: bool = True):
    compiled = compile_cypher_query(parse_cypher(query))
    route = "row_pipeline" if row_pipeline else "same_path"
    return try_execute_seeded_converging_two_hop(
        graph, compiled, SimpleNamespace(route=route),
        engine="polars", policy=None, context=SimpleNamespace(), start_nodes=None,
    )


def _admit(graph, compiled, route: str = "row_pipeline"):
    return try_execute_seeded_converging_two_hop(
        graph, compiled, SimpleNamespace(route=route),
        engine="polars", policy=None, context=SimpleNamespace(), start_nodes=None,
    )


def test_helper_declines_invalid_plans_and_schemas():
    _, _, graph = _graph(Path("/tmp"))
    query = _query("[0]", "[2]")
    compiled = compile_cypher_query(parse_cypher(query))
    assert _admit(graph, compiled, route="invalid") is None
    nodes_alias, e1, x_alias, e2, b_alias, rows, select = compiled.chain.chain[:7]
    nodes_alias._name = "src"
    assert _admit(graph, compiled) is None
    nodes_alias._name = "a"
    e1._name = "src"
    assert _admit(graph, compiled) is None
    e1._name = "e1"
    e1.edge_match = {"missing": "T"}
    assert _admit(graph, compiled) is None
    e1.edge_match = {"edge_type": "T"}
    nodes_alias.filter_dict = {"missing": 0}
    assert _admit(graph, compiled) is None
    nodes_alias.filter_dict = {"id": {"type": "IsIn", "options": [0]}}
    select.params["items"] = [("entity_id", "b.id")]
    assert _admit(graph, compiled) is None


def test_helper_declines_empty_seed_and_projects_temporal_text(tmp_path):
    nodes, _, graph = _graph(tmp_path)
    assert _decline(graph, _query("[5]", "[2]")) is not None
    nodes = nodes.with_columns(pl.lit("date({year: 2020})").alias("date"))
    graph = graphistry.nodes(nodes, "id").edges(graph._edges, "src", "dst")
    query = (
        "MATCH (a)-[e1 {edge_type: 'T'}]->(x)<-[e2 {edge_type: 'T'}]-(b) "
        "WHERE a.id IN [0] AND b.id IN [2] "
        "RETURN DISTINCT x.date AS entity_id ORDER BY entity_id LIMIT 1"
    )
    assert _decline(graph, query) is None


def test_filter_id_boundaries():
    empty = _filter_ids(pl.LazyFrame({"id": [0]}), "id", pl.Series("id", []))
    assert empty.limit(1).collect().height == 0
    ids = pl.Series("id", [1, 2, 5, 100])
    semi = _filter_ids(pl.LazyFrame({"id": [0, 2, 90, 100]}), "id", ids)
    assert semi.collect()["id"].to_list() == [2, 100]


def test_suffix_order_boundaries():
    distinct = ASTCall("distinct", {})
    order = ASTCall("order_by", {"keys": [("entity_id", "asc")]})
    skip = ASTCall("skip", {"value": 1})
    limit = ASTCall("limit", {"value": 2})
    assert _suffix_allowed([distinct, order, skip, limit])
    assert not _suffix_allowed([])
    assert not _suffix_allowed([order])
    assert not _suffix_allowed([distinct, order, limit, skip])
    assert not _suffix_allowed([distinct, skip, order])


def test_projection_item_boundaries():
    schema = pl.Schema({"id": pl.Int64})
    assert _project_items(ASTCall("select", {}), "x", schema) is None
    assert _project_items(ASTCall("select", {"items": []}), None, schema) is None
    assert _project_items(ASTCall("select", {"items": ["bad"]}), "x", schema) is None
    assert _project_items(ASTCall("select", {"items": [("out", "b.id")]}), "x", schema) is None
    assert _project_items(ASTCall("select", {"items": [("out", "x.missing")]}), "x", schema) is None
    assert _project_items(ASTCall("select", {"items": [("out", "x.id")]}), "x", schema) == [
        ("out", "dst", "id")
    ]


@pytest.mark.route_engaged("cypher-fast")
def test_seeded_converging_matches_pandas_and_engages(tmp_path):
    nodes, _, graph = _graph(tmp_path)
    query = _query("[0]", "[0, 2]")
    actual = _assert_pandas_parity(graph, nodes, query)
    assert actual["entity_id"].to_list() == [1, 4]
    assert fast_path_decisions(graph, query, engine="polars")[
        "seeded_lazy_converging"
    ] is True


@pytest.mark.route_engaged("cypher-fast")
@pytest.mark.parametrize("seed_side", ["a", "b"])
def test_one_sided_seeded_converging_matches_pandas_and_engages(tmp_path, seed_side):
    nodes, _, graph = _graph(tmp_path, lazy=True)
    a_ids = "[0]" if seed_side == "a" else ""
    b_ids = "[0, 2]" if seed_side == "b" else ""
    predicate = f"a.id IN {a_ids}" if seed_side == "a" else f"b.id IN {b_ids}"
    query = (
        "MATCH (a)-[e1 {edge_type: 'T'}]->(x)<-[e2 {edge_type: 'T'}]-(b) "
        f"WHERE {predicate} "
        "RETURN DISTINCT x.id AS entity_id ORDER BY entity_id LIMIT 1000"
    )
    actual = _assert_pandas_parity(graph, nodes, query)
    assert actual["entity_id"].to_list() == [1, 4]
    assert fast_path_decisions(graph, query, engine="polars")[
        "seeded_lazy_converging"
    ] is True


def test_one_sided_dangling_endpoint_and_filtered_unseeded_decline(tmp_path):
    nodes = pl.DataFrame({"id": [0, 1], "kind": ["A", "X"]})
    edges = pl.DataFrame({
        "src": [0, 2], "dst": [1, 1], "edge_type": ["T", "T"],
    })
    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    query = (
        "MATCH (a)-[e1 {edge_type: 'T'}]->(x)<-[e2 {edge_type: 'T'}]-(b) "
        "WHERE a.id IN [0] "
        "RETURN DISTINCT x.id AS entity_id ORDER BY entity_id LIMIT 1000"
    )
    assert _assert_pandas_parity(graph, nodes, query).height == 0
    filtered_query = query.replace("-(b)", "-(b {kind: 'X'})")
    assert _decline(graph, filtered_query) is None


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


def test_semi_join_applies_id_range_before_join(monkeypatch):
    monkeypatch.setattr("graphistry.compute.gfql.lazy.engine.polars.hop_parquet._MAX_PREDICATE_IDS", 1)
    ids = pl.Series("id", [1, 2])
    filtered = _filter_ids(pl.LazyFrame({"id": [0, 1, 2, 3]}), "id", ids)
    assert filtered.collect()["id"].to_list() == [1, 2]


def test_dtype_mismatch_and_gpu_target_decline():
    nodes = pl.DataFrame({"id": pl.Series([0, 1, 2], dtype=pl.Int32)})
    edges = pl.DataFrame({"src": [0, 2], "dst": [1, 1], "edge_type": ["T", "T"]})
    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    query = _query("[0]", "[2]")
    assert _decline(graph, query, row_pipeline=False) is None
    nodes = nodes.with_columns(pl.col("id").cast(pl.Int64))
    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    with target_mode(ExecutionTarget.GPU):
        assert _decline(graph, query) is None


def test_unselective_seed_and_nonconverging_direction_decline(tmp_path):
    _, _, graph = _graph(tmp_path)
    assert _decline(graph, "MATCH (a)-[e1]->(x)<-[e2]-(b) RETURN DISTINCT x.id AS entity_id") is None
    query = "MATCH (a {id: 0})-[e1]->(x)-[e2]->(b {id: 2}) RETURN DISTINCT x.id AS entity_id"
    seen = fast_path_decisions(graph, query, engine="polars")
    assert seen.get("seeded_lazy_converging") is not True


def test_cypher_fast_route_off_declines(tmp_path, monkeypatch):
    _, _, graph = _graph(tmp_path)
    monkeypatch.setenv("GFQL_ROUTES_OFF", "cypher-fast")
    query = _query("[0]", "[0, 2]")
    seen = fast_path_decisions(graph, query, engine="polars")
    assert seen.get("seeded_lazy_converging") is not True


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


def test_skip_beyond_rows_and_zero_limit(tmp_path):
    nodes, _, graph = _graph(tmp_path)
    skip_query = _query("[0]", "[0, 2]", suffix="ORDER BY entity_id SKIP 10")
    zero_query = _query("[0]", "[0, 2]", suffix="ORDER BY entity_id LIMIT 0")
    assert _assert_pandas_parity(graph, nodes, skip_query).height == 0
    assert _assert_pandas_parity(graph, nodes, zero_query).height == 0


def test_order_by_desc_with_tie_breaker_matches_pandas(tmp_path):
    nodes = pl.DataFrame({"id": [0, 1, 2, 3], "kind": ["A", "X", "Y", "B"]})
    edges = pl.DataFrame({
        "src": [0, 0, 3, 3], "dst": [1, 2, 1, 2], "edge_type": ["T", "T", "T", "T"],
    })
    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    query = (
        "MATCH (a)-[e1 {edge_type: 'T'}]->(x)<-[e2 {edge_type: 'T'}]-(b) "
        "WHERE a.id IN [0] AND b.id IN [3] "
        "RETURN DISTINCT x.kind AS kind, x.id AS entity_id "
        "ORDER BY kind DESC, entity_id ASC"
    )
    actual = _assert_pandas_parity(graph, nodes, query)
    assert actual.rows() == [("Y", 2), ("X", 1)]


def test_identical_seed_sets_exclude_same_relationship():
    nodes = pl.DataFrame({"id": [0, 1], "kind": ["A", "X"]})
    edges = pl.DataFrame({"src": [0, 0], "dst": [1, 1], "edge_type": ["T", "T"]})
    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    actual = graph.gfql(_query("[0]", "[0]"), engine="polars", language="cypher")._nodes
    assert actual["entity_id"].to_list() == [1]


def test_null_ids_and_endpoints_match_pandas():
    nodes = pl.DataFrame({"id": [0, 1, 2, None], "kind": ["A", "X", "B", "NULL"]})
    edges = pl.DataFrame({
        "src": [0, 2, 3, None], "dst": [1, 1, 1, None], "edge_type": ["T", "T", "T", "T"],
    })
    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    actual = _assert_pandas_parity(graph, nodes, _query("[0]", "[2]"))
    assert actual["entity_id"].to_list() == [1]


def test_large_frontier_semi_join_matches_pandas(tmp_path, monkeypatch):
    from graphistry.compute.gfql.lazy.engine.polars import hop_parquet

    nodes = pl.DataFrame({"id": list(range(8)), "kind": [f"X{i}" for i in range(8)]})
    edges = pl.DataFrame({
        "src": [0] * 4 + [7] * 4, "dst": [1, 2, 3, 4] * 2, "edge_type": ["T"] * 8,
    })
    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    monkeypatch.setattr(
        "graphistry.compute.gfql.lazy.engine.polars.hop_parquet._MAX_PREDICATE_IDS", 1,
    )
    assert hop_parquet._MAX_PREDICATE_IDS == 1
    actual = _assert_pandas_parity(graph, nodes, _query("[0]", "[7]"))
    assert actual["entity_id"].to_list() == [1, 2, 3, 4]


def test_edge_where_declines_and_matches_general_path(tmp_path):
    nodes, _, graph = _graph(tmp_path)
    query = (
        "MATCH (a {id: 0})-[e1 {edge_type: 'T'}]->(x)<-[e2 {edge_type: 'T'}]-(b {id: 2}) "
        "WHERE e1.edge_type = 'T' RETURN DISTINCT x.id AS entity_id"
    )
    actual = graph.gfql(query, engine="polars", language="cypher")._nodes
    expected = graphistry.nodes(nodes.to_pandas(), "id").edges(
        graph._edges.to_pandas(), "src", "dst"
    ).gfql(query, engine="pandas", language="cypher")._nodes
    assert actual.to_dicts() == expected.to_dict("records")
    seen = fast_path_decisions(graph, query, engine="polars")
    assert seen.get("seeded_lazy_converging") is not True


def _random_multigraph(seed: int, id_dtype: str):
    import numpy as np

    rng = np.random.default_rng(seed)
    if id_dtype == "int64":
        ids = list(range(30))
        dangling = 999
    else:
        ids = [f"node-{index}" for index in range(30)]
        dangling = "missing"
    sources = [int(value) for value in rng.integers(0, 30, 76)] + [0, 0, 2, None]
    destinations = [int(value) for value in rng.integers(0, 30, 76)] + [0, 0, 2, 1]
    sources[79] = dangling
    edge_types = ["T" if value % 2 == 0 else "U" for value in range(80)]
    if id_dtype == "int64":
        edge_sources = [None if value is None else value for value in sources]
        edge_destinations = destinations
        node_ids = ids + [None]
    else:
        edge_sources = [None if value is None else f"node-{value}" for value in sources]
        edge_destinations = [f"node-{value}" for value in destinations]
        node_ids = ids + [None]
    nodes = pl.DataFrame({
        "id": pl.Series(node_ids, dtype=pl.Int64 if id_dtype == "int64" else pl.String),
        "x_kind": [f"kind-{index % 3}" for index in range(len(node_ids))],
    })
    edges = pl.DataFrame({
        "src": pl.Series(edge_sources, dtype=pl.Int64 if id_dtype == "int64" else pl.String),
        "dst": pl.Series(edge_destinations, dtype=pl.Int64 if id_dtype == "int64" else pl.String),
        "edge_type": edge_types,
        "weight": [float(index) for index in range(80)],
    })
    return nodes, edges


def _random_converging_query(id_dtype: str, seed: int, variant: int):
    if id_dtype == "int64":
        left, right = "[0, 1, 2]", "[0, 2, 3]"
        scalar_left, scalar_right = 0, 2
    else:
        left, right = "['node-0', 'node-1', 'node-2']", "['node-0', 'node-2', 'node-3']"
        scalar_left, scalar_right = "'node-0'", "'node-2'"
    if variant == 0:
        return (f"MATCH (a)-[e1 {{edge_type: 'T'}}]->(x)<-[e2 {{edge_type: 'U'}}]-(b) "
                f"WHERE a.id IN {left} AND b.id IN {right} "
                "RETURN DISTINCT x.x_kind AS entity, x.id AS entity_id "
                "ORDER BY entity, entity_id"), True
    if variant == 1:
        return (f"MATCH (a)-[e1 {{edge_type: 'T'}}]->(x)<-[e2 {{edge_type: 'U'}}]-(b) "
                f"WHERE a.id = {scalar_left} RETURN DISTINCT x.id AS entity_id"), False
    if variant == 2:
        return (f"MATCH (a)-[e1 {{edge_type: 'T'}}]->(x {{x_kind: 'kind-1'}})<-[e2 {{edge_type: 'T'}}]-(b) "
                f"WHERE b.id = {scalar_right} RETURN DISTINCT x.id AS entity_id"), False
    if variant == 3:
        return (f"MATCH (a)-[e1]->(x)<-[e2]-(b) WHERE a.id IN {left} AND b.id IN {right} "
                "RETURN DISTINCT x.id AS entity_id ORDER BY entity_id"), True
    return (f"MATCH (a)-[e1]->(x)<-[e2]-(b) WHERE a.id IN {left} AND b.id IN {right} "
            "RETURN DISTINCT x.id AS entity_id ORDER BY entity_id SKIP 1 LIMIT 5"), True


def _normalized_rows(frame):
    frame = frame.to_pandas() if hasattr(frame, "to_pandas") else frame
    rows = []
    source = frame.to_dicts() if isinstance(frame, pl.DataFrame) else frame.to_dict("records")
    for row in source:
        rows.append(tuple(None if value is None or (isinstance(value, float) and math.isnan(value)) else value for value in row.values()))
    return rows


@pytest.mark.parametrize("variant", [0, 1, 2, 3, 4])
@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("id_dtype", ["int64", "string"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_randomized_multigraph_converging_parity(tmp_path, seed, id_dtype, lazy, variant):
    nodes, edges = _random_multigraph(seed, id_dtype)
    if lazy:
        node_path, edge_path = tmp_path / f"nodes-{seed}.parquet", tmp_path / f"edges-{seed}.parquet"
        nodes.write_parquet(node_path)
        edges.write_parquet(edge_path)
        graph = graphistry.nodes(pl.scan_parquet(node_path), "id").edges(
            pl.scan_parquet(edge_path), "src", "dst"
        )
        oracle_nodes, oracle_edges = nodes, edges
    else:
        graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
        oracle_nodes, oracle_edges = nodes, edges
    query, ordered = _random_converging_query(id_dtype, seed, variant)
    pandas_graph = graphistry.nodes(oracle_nodes.to_pandas(), "id").edges(
        oracle_edges.to_pandas(), "src", "dst"
    )
    actual = graph.gfql(query, engine="polars", language="cypher")._nodes
    expected = pandas_graph.gfql(query, engine="pandas", language="cypher")._nodes
    actual_rows, expected_rows = _normalized_rows(actual), _normalized_rows(expected)
    if not ordered:
        actual_rows, expected_rows = sorted(actual_rows, key=repr), sorted(expected_rows, key=repr)
    assert actual_rows == expected_rows
    from graphistry.tests.compute.gfql.routes.switch import routes_off

    with routes_off(["cypher-fast"]):
        fallback = graph.gfql(query, engine="polars", language="cypher")._nodes
    fallback_rows = _normalized_rows(fallback)
    if not ordered:
        fallback_rows = sorted(fallback_rows, key=repr)
    assert fallback_rows == actual_rows
