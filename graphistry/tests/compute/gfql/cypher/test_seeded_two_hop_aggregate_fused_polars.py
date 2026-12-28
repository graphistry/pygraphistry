"""Parity and gating tests for the seeded two-hop Polars aggregate plans."""
from copy import deepcopy
import warnings

import pandas as pd
import pytest

import graphistry
import graphistry.compute.gfql_unified as gfql_unified
from graphistry.Engine import Engine
from graphistry.compute.ast import ASTCall, ASTNode
from graphistry.compute.chain import Chain
from graphistry.compute.gfql.cypher.api import compile_cypher
from graphistry.compute.gfql.index import index_trace
from graphistry.compute.gfql.index.api import with_index_policy
from graphistry.compute.gfql.lazy import ExecutionTarget, target_mode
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


def _simple_graph(nodes, edges):
    pl = pytest.importorskip("polars")
    return graphistry.nodes(pl.DataFrame(nodes), "id").edges(pl.DataFrame(edges), "src", "dst")


TRAIL_CASES = [
    ("reverse_first_single_edge",
     {"id": ["a", "b"]}, {"src": ["b"], "dst": ["a"]},
     'MATCH (a {id: "a"})<-[]-(b)-[]->(c) RETURN count(DISTINCT c.id) AS reached', 0),
    ("forward_first_single_edge",
     {"id": ["a", "b"]}, {"src": ["a"], "dst": ["b"]},
     'MATCH (a {id: "a"})-[]->(b)<-[]-(c) RETURN count(DISTINCT c.id) AS reached', 0),
    ("single_self_loop",
     {"id": ["a"]}, {"src": ["a"], "dst": ["a"]},
     'MATCH (a {id: "a"})-[]->(b)-[]->(c) RETURN count(DISTINCT c.id) AS reached', 0),
    ("parallel_self_loops",
     {"id": ["a"]}, {"src": ["a", "a"], "dst": ["a", "a"]},
     'MATCH (a {id: "a"})-[]->(b)-[]->(c) RETURN count(DISTINCT c.id) AS reached', 1),
]


@pytest.mark.parametrize("name,nodes,edges,query,expected", TRAIL_CASES)
def test_distinct_plan_enforces_trail_uniqueness(name, nodes, edges, query, expected):
    graph = _simple_graph(nodes, edges)
    out = _seeded_two_hop_distinct_count_polars(
        graph, Chain(_compiled_ops(query), validate=False), requested_engine=Engine.POLARS)
    assert out is not None
    assert out._nodes.to_dicts() == [{"reached": expected}]


@pytest.mark.parametrize("name,nodes,edges,query,expected", TRAIL_CASES)
@pytest.mark.route_engaged("cypher-fast")
def test_gfql_returns_trail_correct_counts(name, nodes, edges, query, expected):
    graph = _simple_graph(nodes, edges)
    assert graph.gfql(query, engine="polars")._nodes.to_dicts() == [{"reached": expected}]


def test_distinct_plan_reports_fixture_reverse_count():
    graph = _graph("polars")
    query = 'MATCH (a {id: "a"})<-[]-(b)-[]->(c) RETURN count(DISTINCT c.id) AS reached'
    out = _seeded_two_hop_distinct_count_polars(
        graph, Chain(_compiled_ops(query), validate=False), requested_engine=Engine.POLARS)
    assert out is not None and out._nodes.to_dicts() == [{"reached": 3}]


def test_distinct_plan_allows_edge_reuse_across_relationship_scopes():
    graph = _simple_graph({"id": ["a", "b"]}, {"src": ["b"], "dst": ["a"]})
    query = 'MATCH (a {id: "a"})<-[]-(b)-[]->(c) RETURN count(DISTINCT c.id) AS reached'
    ops = _compiled_ops(query)
    ops[0].params["binding_ops"][3]["relationship_scope"] = 1
    out = _seeded_two_hop_distinct_count_polars(
        graph, Chain(ops, validate=False), requested_engine=Engine.POLARS)
    assert out is not None and out._nodes.to_dicts() == [{"reached": 1}]
    sep_query = 'MATCH (a {id: "a"})<-[]-(b) MATCH (b)-[]->(c) RETURN count(DISTINCT c.id) AS reached'
    sep_ops = _compiled_ops(sep_query)
    sep_out = _seeded_two_hop_distinct_count_polars(
        graph, Chain(sep_ops, validate=False), requested_engine=Engine.POLARS)
    assert sep_out is not None and sep_out._nodes.to_dicts() == [{"reached": 1}]
    where_query = 'MATCH (a)-[]->(b)-[]->(c) WHERE a.id = "a" RETURN count(DISTINCT c.id) AS reached'
    where_out = _seeded_two_hop_distinct_count_polars(
        _graph("polars"), Chain(_compiled_ops(where_query), validate=False), requested_engine=Engine.POLARS)
    assert where_out is not None and where_out._nodes.to_dicts() == [{"reached": 5}]


@pytest.mark.parametrize("nan_target,expected", [(True, 0), (False, 1)])
def test_distinct_plan_excludes_nan_float64_values(nan_target, expected):
    score_e = float("nan") if nan_target else 2.0
    nodes = {"id": ["a", "b", "c", "d", "e"], "score": [0.0, 0.0, 0.0, float("nan"), score_e]}
    edges = {"src": ["a", "a", "b", "c"], "dst": ["b", "c", "d", "e"]}
    graph = _simple_graph(nodes, edges)
    query = 'MATCH (a {id: "a"})-[]->(b)-[]->(c) RETURN count(DISTINCT c.score) AS reached'
    out = _seeded_two_hop_distinct_count_polars(
        graph, Chain(_compiled_ops(query), validate=False), requested_engine=Engine.POLARS)
    assert out is not None and out._nodes.to_dicts() == [{"reached": expected}]
    assert _canon(out).equals(_canon(_run_full(graph, query)))


def _has_duplicate_frames(duplicate):
    pl = pytest.importorskip("polars")
    nodes = pl.DataFrame({
        "id": ["a", "b", "b", "c", "c"] if duplicate else ["a", "b", "c"],
        "label__Company": [False, True, False, True, False] if duplicate else [False, True, True],
        "kind": ["P", "C1", "C2", "D1", "D2"] if duplicate else ["P", "C1", "D1"],
        "active": [True] * (5 if duplicate else 3),
    })
    edges = pl.DataFrame({
        "src": ["a", "a", "b", "b", "b", "b"] if duplicate else ["a", "b"],
        "dst": ["b", "b", "c", "c", "c", "c"] if duplicate else ["b", "c"],
        "type": ["HAS_Company"] * (6 if duplicate else 2),
        "active": [True] * (6 if duplicate else 2),
    })
    return graphistry.nodes(nodes, "id").edges(edges, "src", "dst")


def test_distinct_plan_declines_has_label_with_duplicate_node_ids():
    query = ('MATCH (a {id: "a"})-[r1 {type: "HAS_Company"}]->(b)-[r2 {type: "HAS_Company"}]->(c) '
             'RETURN count(DISTINCT c.kind) AS reached')
    ops = _compiled_ops(query)
    dup_graph = _has_duplicate_frames(True)
    assert _seeded_two_hop_distinct_count_polars(
        dup_graph, Chain(ops, validate=False), requested_engine=Engine.POLARS) is None
    unique_graph = _has_duplicate_frames(False)
    out = _seeded_two_hop_distinct_count_polars(
        unique_graph, Chain(ops, validate=False), requested_engine=Engine.POLARS)
    assert out is not None and out._nodes.to_dicts() == [{"reached": 1}]


def test_grouped_plan_declines_has_label_with_duplicate_node_ids():
    query = ('MATCH (p {id: "a"})-[r1 {active: true}]->(c1)-[r2 {active: true}]->(c2) '
             'WHERE r1.type = "HAS_Company" AND r2.type = "HAS_Company" '
             'RETURN c2.id AS target, count(*) AS paths ORDER BY paths DESC, target ASC LIMIT 20')
    ops = _compiled_ops(query)
    dup_graph = _has_duplicate_frames(True)
    assert _seeded_two_hop_grouped_aggregate_polars(
        dup_graph, ops, requested_engine=Engine.POLARS) is None
    assert dup_graph.gfql(query, engine="polars")._nodes.to_dicts() == [{"target": "c", "paths": 8}]
    unique_graph = _has_duplicate_frames(False)
    out = _seeded_two_hop_grouped_aggregate_polars(
        unique_graph, ops, requested_engine=Engine.POLARS)
    assert out is not None and out._nodes.to_dicts() == [{"target": "c", "paths": 1}]


def test_both_helpers_decline_gpu_engine_and_gpu_target():
    ops = _compiled_ops(Q_L2)
    graph = _graph("polars")
    chain = Chain(_compiled_ops(Q_L1), validate=False)
    assert _seeded_two_hop_distinct_count_polars(
        graph, chain, requested_engine=Engine.POLARS_GPU) is None
    assert _seeded_two_hop_grouped_aggregate_polars(
        graph, ops, requested_engine=Engine.POLARS_GPU) is None
    with target_mode(ExecutionTarget.GPU):
        assert _seeded_two_hop_distinct_count_polars(
            graph, chain, requested_engine=Engine.POLARS) is None
        assert _seeded_two_hop_grouped_aggregate_polars(
            graph, ops, requested_engine=Engine.POLARS) is None


def _helpers(graph):
    """``(distinct count answered, grouped count answered)`` by the fused plans, called directly."""
    chain = Chain(_compiled_ops(Q_L1), validate=False)
    return (
        _seeded_two_hop_distinct_count_polars(graph, chain, requested_engine=Engine.POLARS) is not None,
        _seeded_two_hop_grouped_aggregate_polars(graph, _compiled_ops(Q_L2), requested_engine=Engine.POLARS) is not None,
    )


def _indexed(graph):
    return graph.gfql_index_edges("forward", engine="polars")


@pytest.mark.route_engaged("cypher-fast")
def test_the_grouped_count_defers_to_a_resident_index_and_the_distinct_count_does_not():
    plain = _graph("polars")
    assert _helpers(plain) == (True, True)
    assert _helpers(_indexed(plain)) == (True, False)


@pytest.mark.route_engaged("cypher-fast")
@pytest.mark.parametrize("policy,grouped", [("off", True), ("use", False), ("auto", False), ("force", False)])
def test_the_grouped_count_follows_the_index_policy_on_an_indexed_graph(policy, grouped):
    assert _helpers(with_index_policy(_indexed(_graph("polars")), policy)) == (True, grouped)


@pytest.mark.route_engaged("cypher-fast")
@pytest.mark.parametrize("policy,grouped", [("off", True), ("use", True), ("auto", False), ("force", False)])
def test_the_grouped_count_follows_the_index_policy_without_an_index(policy, grouped):
    assert _helpers(with_index_policy(_graph("polars"), policy)) == (True, grouped)


def _int_graph(engine="polars"):
    """A chain 1 -> 2 -> ... -> 54 with a hub 0 -> {10, 20, 30}, integer ids."""
    nodes = pd.DataFrame({"id": list(range(55))})
    edges = pd.DataFrame({
        "src": list(range(1, 54)) + [0, 0, 0], "dst": list(range(2, 55)) + [10, 20, 30], "type": "R", "active": True})
    if engine == "polars":
        polars = pytest.importorskip("polars")
        nodes, edges = polars.from_pandas(nodes), polars.from_pandas(edges)
    return graphistry.nodes(nodes, "id").edges(edges, "src", "dst")


Q_INT_GROUPED = (
    "MATCH (p {{id: {seed}}})-[r1 {{active: true}}]->(c1)-[r2 {{active: true}}]->(c2) WHERE r1.type = \"R\" AND r2.type = \"R\" "
    "RETURN c2.id AS target, count(*) AS paths ORDER BY paths DESC, target ASC LIMIT 20"
)


@pytest.mark.route_engaged("cypher-fast")
@pytest.mark.parametrize("seed", [1, 0], ids=["one edge out", "hub"])
def test_a_grouped_count_on_an_indexed_graph_is_left_to_the_index_policy(seed):
    query = Q_INT_GROUPED.format(seed=seed)
    indexed = _int_graph().gfql_index_all(engine="polars")
    with index_trace() as steps:
        got = _canon(indexed.gfql(query, engine="polars"))
    records = [(step["served"], step["reason"]) for step in steps if step.get("seam") == "seeded_typed_hop"]
    assert (False, "deferred to the index policy") in records and not any(served for served, _ in records)
    pd.testing.assert_frame_equal(got, _canon(_int_graph().gfql(query, engine="polars")))
    expected = _int_graph("pandas").gfql(query, engine="pandas")._nodes
    assert got.to_dict("records") == expected.sort_values(list(expected.columns)).to_dict("records")
    assert len(got) > 0


@pytest.mark.route_engaged("cypher-fast", "indexed-kernel")
def test_a_low_degree_grouped_count_on_an_indexed_graph_is_answered_from_the_index():
    with index_trace() as steps:
        _int_graph().gfql_index_all(engine="polars").gfql(Q_INT_GROUPED.format(seed=1), engine="polars")
    assert any(step.get("seam") == "connected_bindings" and step.get("served") for step in steps)


@pytest.mark.route_engaged("cypher-fast")
@pytest.mark.parametrize("name,nodes,edges,query,expected", TRAIL_CASES)
def test_an_indexed_graph_counts_trails_like_a_plain_one(name, nodes, edges, query, expected):
    indexed = _simple_graph(nodes, edges).gfql_index_all(engine="polars")
    assert indexed.gfql(query, engine="polars")._nodes.to_dicts() == [{"reached": expected}]


def test_the_grouped_count_drops_a_reused_relationship_on_every_path():
    nodes = pd.DataFrame({"id": [0, 1, 2, 3]})
    edges = pd.DataFrame({"src": [1, 1, 2, 1], "dst": [1, 2, 3, 3], "type": "R", "active": True})  # 1 -> 1 is a self loop
    polars = pytest.importorskip("polars")
    plain = graphistry.nodes(polars.from_pandas(nodes), "id").edges(polars.from_pandas(edges), "src", "dst")
    query = Q_INT_GROUPED.format(seed=1)
    expected = [{"target": 3, "paths": 2}, {"target": 2, "paths": 1}]
    assert plain.gfql(query, engine="polars")._nodes.to_dicts() == expected
    assert plain.gfql_index_all(engine="polars").gfql(query, engine="polars")._nodes.to_dicts() == expected
    assert graphistry.nodes(nodes, "id").edges(edges, "src", "dst").gfql(query, engine="pandas")._nodes.to_dict("records") == expected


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
    ("non_call_op", lambda ops: ops.__setitem__(0, ASTNode(name="b"))),
    ("wrong_rows_function", lambda ops: setattr(ops[0], "function", "filter")),
    ("non_nodes_table", lambda ops: ops[0].params.update(table="edges")),
    ("malformed_binding_ops", lambda ops: ops[0].params.update(binding_ops=[])),
    ("bad_binding_op_type", lambda ops: ops[0].params["binding_ops"].__setitem__(
        0, deepcopy(ops[0].params["binding_ops"][1]))),
    ("multi_hop_edge", lambda ops: _add_column(ops, 1, "hops", 2)),
    ("undirected_edge", lambda ops: _add_column(ops, 1, "direction", "undirected")),
    ("duplicate_alias", lambda ops: _add_column(ops, 0, "name", "b")),
    ("label_only_seed", lambda ops: _add_column(ops, 0, "filter_dict", {"label__x": "Person"})),
    ("select_items_wrong_len", lambda ops: ops[1].params.update(items=[("__cypher_group__", 1)])),
    ("malformed_select_item", lambda ops: ops[1].params.update(
        items=[("__cypher_group__", 1), ("__cypher_agg__",)])),
    ("unknown_select_item", lambda ops: ops[1].params.update(
        items=[("__cypher_group__", 1), ("other", "c.id")])),
    ("agg_ref_without_property", lambda ops: ops[1].params.update(
        items=[("__cypher_group__", 1), ("__cypher_agg__", "c")])),
    ("agg_ref_wrong_alias", lambda ops: ops[1].params.update(
        items=[("__cypher_group__", 1), ("__cypher_agg__", "zz.id")])),
    ("wrong_group_keys", lambda ops: ops[2].params.update(keys=["other"])),
    ("missing_aggregations", lambda ops: ops[2].params.update(aggregations=[])),
    ("malformed_aggregation", lambda ops: ops[2].params.update(
        aggregations=[("reached", "count_distinct")])),
    ("non_distinct_aggregation", lambda ops: ops[2].params.update(
        aggregations=[("reached", "count", "__cypher_agg__")])),
    ("final_items_wrong_len", lambda ops: ops[3].params.update(items=[])),
    ("final_projection_mismatch", lambda ops: ops[3].params.update(items=[("reached", "other")])),
    ("rows_alias_prefilters", lambda ops: ops[0].params.update(alias_prefilters={"a": []})),
    ("rows_attach_prop_columns", lambda ops: ops[0].params.update(attach_prop_columns={"c": ["kind"]})),
    ("rows_attach_prop_aliases_mismatch", lambda ops: ops[0].params.update(attach_prop_aliases=["b"])),
    ("rows_attach_prop_aliases_empty", lambda ops: ops[0].params.update(attach_prop_aliases=[])),
    ("rows_attach_prop_aliases_none", lambda ops: ops[0].params.update(attach_prop_aliases=None)),
    ("rows_attach_prop_aliases_bad_type", lambda ops: ops[0].params.update(attach_prop_aliases="c")),
    ("rows_extra_param", lambda ops: ops[0].params.update(alias_endpoints={"a": "src"})),
    ("empty_node_alias", lambda ops: _add_column(ops, 0, "name", "")),
    ("non_string_node_alias", lambda ops: _add_column(ops, 0, "name", 1)),
    ("wrong_group_function", lambda ops: setattr(ops[2], "function", "filter")),
    ("wrong_final_function", lambda ops: setattr(ops[3], "function", "with_")),
    ("agg_expr_alias_mismatch", lambda ops: ops[2].params.update(
        aggregations=[("reached", "count_distinct", "other")])),
    ("empty_agg_alias", lambda ops: ops[2].params.update(
        aggregations=[("", "count_distinct", "__cypher_agg__")])),
    ("select_extra_param", lambda ops: ops[1].params.update(extend=True)),
    ("group_extra_param", lambda ops: ops[2].params.update(key_prefixes={})),
    ("final_extra_param", lambda ops: ops[3].params.update(extend=True)),
    ("seed_node_query", lambda ops: _add_column(ops, 0, "query", "id == 'a'")),
    ("middle_node_query", lambda ops: _add_column(ops, 2, "query", "id != 'z'")),
    ("edge_source_match", lambda ops: _add_column(ops, 1, "source_node_match", {"kind": "Company"})),
    ("edge_destination_match", lambda ops: _add_column(ops, 3, "destination_node_match", {"kind": "Company"})),
    ("edge_source_query", lambda ops: _add_column(ops, 1, "source_node_query", "id != 'z'")),
    ("edge_destination_query", lambda ops: _add_column(ops, 3, "destination_node_query", "id != 'z'")),
    ("edge_query", lambda ops: _add_column(ops, 1, "edge_query", "active == true")),
    ("edge_zero_hop_seed", lambda ops: _add_column(ops, 1, "include_zero_hop_seed", True)),
    ("repeated_edge_alias", lambda ops: (
        _add_column(ops, 1, "name", "r"), _add_column(ops, 3, "name", "r"))),
]


DISTINCT_NINE_OP_DECLINES = [
    ("non_call_op", lambda ops: ops.__setitem__(5, ASTNode(name="b"))),
    ("wrong_rows_function", lambda ops: setattr(ops[5], "function", "filter")),
    ("non_nodes_table", lambda ops: ops[5].params.update(table="edges")),
    ("rows_source_mismatch", lambda ops: ops[5].params.update(source="b")),
    ("rows_extra_param", lambda ops: ops[5].params.update(binding_ops=[])),
    ("non_node_end_op", lambda ops: ops.__setitem__(4, ASTCall("rows", {}))),
    ("duplicate_alias", lambda ops: setattr(ops[0], "_name", "b")),
    ("non_dict_mid_filter", lambda ops: setattr(ops[2], "filter_dict", "bad")),
    ("non_dict_edge_match", lambda ops: setattr(ops[1], "edge_match", "bad")),
    ("edge_prune_endpoints", lambda ops: setattr(ops[1], "prune_to_endpoints", True)),
]


@pytest.mark.parametrize(
    "mutate", [mutate for _, mutate in DISTINCT_NINE_OP_DECLINES],
    ids=[name for name, _ in DISTINCT_NINE_OP_DECLINES])
def test_distinct_nine_op_plan_declines_on_lowered_shape_mismatch(mutate):
    graph = _graph("polars")
    sep_query = 'MATCH (a {id: "a"})-[]->(b) MATCH (b)-[]->(c) RETURN count(DISTINCT c.id) AS reached'
    ops = _compiled_ops(sep_query)
    mutate(ops)
    chain = Chain(ops, validate=False)
    assert _seeded_two_hop_distinct_count_polars(
        graph, chain, requested_engine=Engine.POLARS) is None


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
    ("rows_alias_prefilters", lambda ops: ops[0].params.update(alias_prefilters={"p": []})),
    ("rows_attach_prop_aliases", lambda ops: ops[0].params.update(attach_prop_aliases=["c2"])),
    ("rows_attach_columns_uncovered", lambda ops: ops[0].params.update(
        attach_prop_columns={"r1": ["kind"]})),
    ("rows_attach_columns_unknown_alias", lambda ops: ops[0].params.update(
        attach_prop_columns={"zz": ["type"]})),
    ("rows_attach_columns_malformed", lambda ops: ops[0].params.update(
        attach_prop_columns=["r1"])),
    ("rows_attach_columns_empty", lambda ops: ops[0].params.update(
        attach_prop_columns={})),
    ("rows_attach_columns_none", lambda ops: ops[0].params.update(
        attach_prop_columns=None)),
    ("rows_attach_columns_non_list_cols", lambda ops: ops[0].params.update(
        attach_prop_columns={"r1": "type"})),
    ("rows_extra_param", lambda ops: ops[0].params.update(alias_endpoints={"p": "src"})),
    ("non_string_group_key", lambda ops: ops[2].params.update(keys=[1])),
    ("empty_group_key_list", lambda ops: ops[2].params.update(keys=[])),
    ("select_extra_param", lambda ops: ops[1].params.update(drop=["x"])),
    ("group_extra_param", lambda ops: ops[2].params.update(key_prefixes={})),
    ("order_extra_param", lambda ops: ops[3].params.update(limit=1)),
    ("duplicate_order_key", lambda ops: ops[3].params.update(
        keys=[("paths", "desc"), ("paths", "asc")])),
    ("non_string_order_key", lambda ops: ops[3].params.update(keys=[(1, "asc")])),
    ("malformed_order_nonpair", lambda ops: ops[3].params.update(keys=[("paths",)])),
    ("bool_limit", lambda ops: ops[4].params.update(value=True)),
    ("limit_extra_param", lambda ops: ops[4].params.update(offset=1)),
    ("seed_node_query", lambda ops: _add_column(ops, 0, "query", "id == 'a'")),
    ("middle_node_query", lambda ops: _add_column(ops, 2, "query", "id != 'z'")),
    ("edge_source_match", lambda ops: _add_column(ops, 1, "source_node_match", {"kind": "Company"})),
    ("edge_destination_match", lambda ops: _add_column(ops, 3, "destination_node_match", {"kind": "Company"})),
    ("edge_source_query", lambda ops: _add_column(ops, 1, "source_node_query", "id != 'z'")),
    ("edge_destination_query", lambda ops: _add_column(ops, 3, "destination_node_query", "id != 'z'")),
    ("edge_query", lambda ops: _add_column(ops, 1, "edge_query", "active == true")),
    ("edge_zero_hop_seed", lambda ops: _add_column(ops, 1, "include_zero_hop_seed", True)),
    ("repeated_edge_alias", lambda ops: (
        _add_column(ops, 1, "name", "r"), _add_column(ops, 3, "name", "r"))),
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
