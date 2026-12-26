"""Parity and gating tests for the seeded two-hop Polars aggregate plans."""
from copy import deepcopy
import warnings

import pandas as pd
import pytest

import graphistry
import graphistry.compute.gfql_unified as gfql_unified
from graphistry.Engine import Engine
from graphistry.compute.ast import ASTNode
from graphistry.compute.chain import Chain
from graphistry.compute.gfql.cypher.api import compile_cypher
from graphistry.compute.gfql_fast_paths import (
    _seeded_two_hop_distinct_count_polars,
    _seeded_two_hop_grouped_aggregate_polars,
)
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


def test_grouped_plan_reuses_one_edge_across_separate_match_clauses():
    pl = pytest.importorskip("polars")
    graph = graphistry.nodes(
        pl.DataFrame({"id": ["a", "b"], "kind": ["Person", "Company"]}), "id"
    ).edges(
        pl.DataFrame({"src": ["a"], "dst": ["b"], "type": ["R"], "active": [True]}),
        "src", "dst",
    )
    query = (
        'MATCH (p {id: "a"})-[r1 {type: "R"}]->(c1) '
        'MATCH (q {id: "a"})-[r2 {type: "R"}]->(c1) '
        'RETURN c1.id AS target, count(*) AS paths ORDER BY paths DESC, target ASC LIMIT 20'
    )
    out = _seeded_two_hop_grouped_aggregate_polars(
        graph, _compiled_ops(query), requested_engine=Engine.POLARS)
    assert out is not None
    assert out._nodes.to_dicts() == [{"target": "b", "paths": 1}]
    pd.testing.assert_frame_equal(_canon(out), _canon(graph.gfql(query, engine="polars")))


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


Q_L1_NAMED = 'MATCH (a {id: "a"})-[r1]->(b)-[r2]->(c) RETURN count(DISTINCT c.id) AS reached'


def _compiled_ops(query):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return [deepcopy(op) for op in compile_cypher(query).chain.chain]


def _add_column(ops, index, field, value):
    ops[0].params["binding_ops"][index][field] = value


def _with_node_col(graph, name):
    pl = pytest.importorskip("polars")
    graph._nodes = graph._nodes.with_columns(pl.lit(1).alias(name))
    return graph


def _with_edge_col(graph, name):
    pl = pytest.importorskip("polars")
    graph._edges = graph._edges.with_columns(pl.lit(1).alias(name))
    return graph


def _mixed_endpoint_graph():
    pl = pytest.importorskip("polars")
    nodes = pl.DataFrame({
        "id": ["a", "b", "c"], "kind": ["Person", "Company", "Company"],
        "active": [True, True, True], "score": [1, 2, 3]})
    edges = pl.DataFrame({
        "src": [1, 2], "dst": [2, 3], "type": ["R", "R"], "active": [True, True]})
    return graphistry.nodes(nodes, "id").edges(edges, "src", "dst")


DISTINCT_SHAPE_DECLINES = [
    ("non_call_op", lambda ops: ops.__setitem__(5, ASTNode(name="b"))),
    ("wrong_rows_function", lambda ops: setattr(ops[5], "function", "filter")),
    ("non_nodes_table", lambda ops: ops[5].params.update(table="edges")),
    ("multi_hop_edge", lambda ops: setattr(ops[1], "hops", 2)),
    ("undirected_edge", lambda ops: setattr(ops[1], "direction", "undirected")),
    ("duplicate_alias", lambda ops: setattr(ops[0], "_name", "b")),
    ("rows_source_mismatch", lambda ops: ops[5].params.update(source="b")),
    ("label_only_seed", lambda ops: setattr(ops[0], "filter_dict", {"label__x": "Person"})),
    ("non_dict_mid_filter", lambda ops: setattr(ops[2], "filter_dict", "bad")),
    ("non_dict_edge_match", lambda ops: setattr(ops[1], "edge_match", "bad")),
    ("select_items_wrong_len", lambda ops: ops[6].params.update(items=[("__cypher_group__", 1)])),
    ("malformed_select_item", lambda ops: ops[6].params.update(
        items=[("__cypher_group__", 1), ("__cypher_agg__",)])),
    ("unknown_select_item", lambda ops: ops[6].params.update(
        items=[("__cypher_group__", 1), ("other", "c.id")])),
    ("agg_ref_without_property", lambda ops: ops[6].params.update(
        items=[("__cypher_group__", 1), ("__cypher_agg__", "c")])),
    ("agg_ref_wrong_alias", lambda ops: ops[6].params.update(
        items=[("__cypher_group__", 1), ("__cypher_agg__", "zz.id")])),
    ("wrong_group_keys", lambda ops: ops[7].params.update(keys=["other"])),
    ("missing_aggregations", lambda ops: ops[7].params.update(aggregations=[])),
    ("malformed_aggregation", lambda ops: ops[7].params.update(
        aggregations=[("reached", "count_distinct")])),
    ("non_distinct_aggregation", lambda ops: ops[7].params.update(
        aggregations=[("reached", "count", "__cypher_agg__")])),
    ("final_items_wrong_len", lambda ops: ops[8].params.update(items=[])),
    ("final_projection_mismatch", lambda ops: ops[8].params.update(items=[("reached", "other")])),
]


@pytest.mark.parametrize(
    "mutate", [mutate for _, mutate in DISTINCT_SHAPE_DECLINES],
    ids=[name for name, _ in DISTINCT_SHAPE_DECLINES])
def test_distinct_plan_declines_on_lowered_shape_mismatch(mutate):
    graph = _graph("polars")
    ops = _compiled_ops(Q_L1)
    mutate(ops)
    chain = Chain(ops, validate=False)
    assert _seeded_two_hop_distinct_count_polars(
        graph, chain, requested_engine=Engine.POLARS) is None


def test_distinct_plan_declines_missing_property():
    graph = _graph("polars")
    query = 'MATCH (a {id: "a"})-[]->(b)-[]->(c) RETURN count(DISTINCT c.nope) AS reached'
    chain = Chain(_compiled_ops(query), validate=False)
    assert _seeded_two_hop_distinct_count_polars(
        graph, chain, requested_engine=Engine.POLARS) is None


def test_distinct_plan_declines_non_polars_frames_and_metadata():
    pytest.importorskip("polars")
    chain = Chain(_compiled_ops(Q_L1), validate=False)
    pandas_graph = _graph("pandas")
    assert _seeded_two_hop_distinct_count_polars(
        pandas_graph, chain, requested_engine=Engine.POLARS) is None
    graph = _graph("polars")
    graph._source = None
    assert _seeded_two_hop_distinct_count_polars(
        graph, chain, requested_engine=Engine.POLARS) is None
    graph = _graph("polars")
    graph._source = "missing"
    assert _seeded_two_hop_distinct_count_polars(
        graph, chain, requested_engine=Engine.POLARS) is None


def test_distinct_plan_declines_mismatched_endpoint_dtypes():
    chain = Chain(_compiled_ops(Q_L1), validate=False)
    assert _seeded_two_hop_distinct_count_polars(
        _mixed_endpoint_graph(), chain, requested_engine=Engine.POLARS) is None


def test_distinct_plan_declines_alias_and_internal_column_collisions():
    chain = Chain(_compiled_ops(Q_L1), validate=False)
    assert _seeded_two_hop_distinct_count_polars(
        _with_node_col(_graph("polars"), "a"), chain, requested_engine=Engine.POLARS) is None
    named_chain = Chain(_compiled_ops(Q_L1_NAMED), validate=False)
    assert _seeded_two_hop_distinct_count_polars(
        _with_edge_col(_graph("polars"), "r1"), named_chain,
        requested_engine=Engine.POLARS) is None
    assert _seeded_two_hop_distinct_count_polars(
        _with_node_col(_graph("polars"), "__gfql_s2h_seed__"), chain,
        requested_engine=Engine.POLARS) is None


GROUPED_SHAPE_DECLINES = [
    ("non_call_op", lambda ops: ops.__setitem__(0, ASTNode(name="p"))),
    ("wrong_rows_function", lambda ops: setattr(ops[0], "function", "filter")),
    ("non_nodes_table", lambda ops: ops[0].params.update(table="edges")),
    ("malformed_binding_ops", lambda ops: ops[0].params.update(binding_ops=[])),
    ("bad_binding_op_type", lambda ops: ops[0].params["binding_ops"].__setitem__(
        0, deepcopy(ops[0].params["binding_ops"][1]))),
    ("multi_hop_edge", lambda ops: _add_column(ops, 1, "hops", 2)),
    ("undirected_edge", lambda ops: _add_column(ops, 1, "direction", "undirected")),
    ("duplicate_alias", lambda ops: _add_column(ops, 2, "name", "p")),
    ("label_only_seed", lambda ops: _add_column(ops, 0, "filter_dict", {"label__x": "Person"})),
    ("select_not_extending", lambda ops: ops[1].params.pop("extend")),
    ("empty_select_items", lambda ops: ops[1].params.update(items=[])),
    ("malformed_select_item", lambda ops: ops[1].params.update(items=[("target",)])),
    ("non_string_select_name", lambda ops: ops[1].params.update(items=[(1, "c2.id")])),
    ("unknown_select_alias", lambda ops: ops[1].params.update(items=[("target", "zz.id")])),
    ("duplicate_select_name", lambda ops: ops[1].params.update(
        items=[("target", "c2.id"), ("target", "c2.kind")])),
    ("empty_group_keys", lambda ops: ops[2].params.update(keys=[])),
    ("group_key_not_selected", lambda ops: ops[2].params.update(keys=["missing"])),
    ("empty_aggregations", lambda ops: ops[2].params.update(aggregations=[])),
    ("malformed_aggregation", lambda ops: ops[2].params.update(aggregations=[("paths",)])),
    ("non_count_aggregation", lambda ops: ops[2].params.update(aggregations=[("paths", "sum")])),
    ("aggregation_collides_group_key", lambda ops: ops[2].params.update(
        aggregations=[("target", "count")])),
    ("non_call_suffix", lambda ops: ops.__setitem__(3, ASTNode(name="x"))),
    ("empty_order_keys", lambda ops: ops[3].params.update(keys=[])),
    ("malformed_order_item", lambda ops: ops[3].params.update(keys=[("paths",)])),
    ("bad_order_direction", lambda ops: ops[3].params.update(keys=[("paths", "sideways")])),
    ("negative_limit", lambda ops: ops[4].params.update(value=-1)),
    ("unsupported_suffix_call", lambda ops: setattr(ops[4], "function", "tail")),
]


@pytest.mark.parametrize(
    "mutate", [mutate for _, mutate in GROUPED_SHAPE_DECLINES],
    ids=[name for name, _ in GROUPED_SHAPE_DECLINES])
def test_grouped_plan_declines_on_lowered_shape_mismatch(mutate):
    graph = _graph("polars")
    ops = _compiled_ops(Q_L2)
    mutate(ops)
    assert _seeded_two_hop_grouped_aggregate_polars(
        graph, ops, requested_engine=Engine.POLARS) is None


def test_grouped_plan_declines_without_ordering():
    graph = _graph("polars")
    ops = _compiled_ops(Q_L2)
    ops.pop(3)
    assert _seeded_two_hop_grouped_aggregate_polars(
        graph, ops, requested_engine=Engine.POLARS) is None


def test_grouped_plan_declines_non_polars_frames_and_metadata():
    pytest.importorskip("polars")
    ops = _compiled_ops(Q_L2)
    pandas_graph = _graph("pandas")
    assert _seeded_two_hop_grouped_aggregate_polars(
        pandas_graph, ops, requested_engine=Engine.POLARS) is None
    graph = _graph("polars")
    graph._source = None
    assert _seeded_two_hop_grouped_aggregate_polars(
        graph, ops, requested_engine=Engine.POLARS) is None
    graph = _graph("polars")
    graph._source = "missing"
    assert _seeded_two_hop_grouped_aggregate_polars(
        graph, ops, requested_engine=Engine.POLARS) is None


def test_grouped_plan_declines_mismatched_endpoint_dtypes():
    assert _seeded_two_hop_grouped_aggregate_polars(
        _mixed_endpoint_graph(), _compiled_ops(Q_L2),
        requested_engine=Engine.POLARS) is None


def test_grouped_plan_declines_alias_and_internal_column_collisions():
    ops = _compiled_ops(Q_L2)
    assert _seeded_two_hop_grouped_aggregate_polars(
        _with_node_col(_graph("polars"), "p"), ops,
        requested_engine=Engine.POLARS) is None
    assert _seeded_two_hop_grouped_aggregate_polars(
        _with_edge_col(_graph("polars"), "r1"), ops,
        requested_engine=Engine.POLARS) is None
    assert _seeded_two_hop_grouped_aggregate_polars(
        _with_node_col(_graph("polars"), "__gfql_s2h_n0__"), ops,
        requested_engine=Engine.POLARS) is None


def test_grouped_plan_declines_missing_property():
    ops = _compiled_ops(Q_L2)
    ops[1].params["items"] = [("target", "c2.nope")]
    assert _seeded_two_hop_grouped_aggregate_polars(
        _graph("polars"), ops, requested_engine=Engine.POLARS) is None


def test_grouped_plan_declines_non_plain_string_target_dtype():
    pl = pytest.importorskip("polars")
    graph = _graph("polars")
    graph._nodes = graph._nodes.with_columns(
        pl.col("kind").cast(pl.Categorical).alias("kind"))
    ops = _compiled_ops(Q_L2)
    ops[1].params["items"] = [("target", "c2.kind")]
    assert _seeded_two_hop_grouped_aggregate_polars(
        graph, ops, requested_engine=Engine.POLARS) is None
