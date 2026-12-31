"""Polars single-pass filtered undirected one-hop parity, including graphs that already
carry the ``n`` / ``e`` / ``m`` alias columns from an earlier stage.

Every value pin compares the exact node and edge frames against the same engine's
general chain (all routes off) and the node/edge sets against the pandas chain.
"""
import math
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd
import pytest

import graphistry
import graphistry.compute.gfql.lazy.engine.polars.chain as pchain
import graphistry.compute.gfql.lazy.engine.polars.chain_specializations.hotpaths as hot
from graphistry.compute.ast import ASTObject, e_undirected, n
from graphistry.compute.gfql.identifiers import cypher_pipeline, shadow_restore_column
from graphistry.compute.predicates.numeric import ge
from graphistry.tests.compute.gfql.routes.switch import routes_off

pl = pytest.importorskip("polars")

NODES = pd.DataFrame({
    "key": [1, 2, 3, 4, 5],
    "degree": [2, 3, 1, 1, 1],
})
EDGES = pd.DataFrame({
    "s": [1, 1, 2, 3, 3, 4],
    "d": [2, 3, 3, 1, 1, 5],
    "eid": [0, 1, 2, 3, 4, 5],
})


def _ops(named: bool, degree_cutoff: int = 2) -> List[ASTObject]:
    return [
        n({"degree": ge(degree_cutoff)}, name="n" if named else None),
        e_undirected(name="e" if named else None),
        n(name="m" if named else None),
    ]


def _graph(nodes: pd.DataFrame, edges: pd.DataFrame, edge_bind: Optional[str] = "eid", lazy: bool = False, chunked: bool = False):
    node_frame, edge_frame = pl.from_pandas(nodes), pl.from_pandas(edges)
    if chunked and node_frame.height > 1:
        half = node_frame.height // 2
        node_frame = pl.concat([node_frame.slice(0, half), node_frame.slice(half)], rechunk=False)
        edge_half = edge_frame.height // 2
        edge_frame = pl.concat([edge_frame.slice(0, edge_half), edge_frame.slice(edge_half)], rechunk=False)
    graph = graphistry.nodes(node_frame, "key").edges(edge_frame, "s", "d", edge_bind)
    if lazy:
        graph = graph.nodes(node_frame.lazy(), "key").edges(edge_frame.lazy(), "s", "d", edge_bind)
    return graph


def _general(graph, ops: Sequence[ASTObject], cypher: bool = False):
    with routes_off(["polars-plain", "polars-seeded"]):
        if cypher:
            with cypher_pipeline():
                return graph.gfql(ops, engine="polars", index_policy="off")
        return graph.gfql(ops, engine="polars", index_policy="off")


def _signature(graph) -> Tuple[List[Tuple], List[Tuple]]:
    def rows(frame) -> List[Tuple]:
        data = frame.to_pandas() if hasattr(frame, "to_pandas") else frame
        columns = sorted(data.columns)

        def norm(value):
            if value is None:
                return None
            if isinstance(value, float) and math.isnan(value):
                return None
            if value is pd.NA or value is pd.NaT:
                return None
            return value.item() if hasattr(value, "item") else value

        return sorted((tuple(norm(row[col]) for col in columns) for _, row in data.iterrows()), key=repr)

    return rows(graph._nodes), rows(graph._edges)


def _case_frames(name: str) -> Tuple[pd.DataFrame, pd.DataFrame, Optional[str], bool, bool]:
    if name == "fresh":
        return NODES, EDGES, "eid", False, False
    if name == "alias-tail":
        return NODES.assign(n=True, m=True), EDGES.assign(e=True), "eid", False, False
    if name == "alias-middle":
        nodes = pd.DataFrame({"n": ["x0", "x1", "x2", "x3", "x4"], "key": [1, 2, 3, 4, 5],
                              "degree": [2, 3, 1, 1, 1], "m": [10, 20, 30, 40, 50]})
        edges = pd.DataFrame({"s": [1, 1, 2, 3, 3, 4], "e": ["a", "b", "c", "d", "e", "f"],
                              "d": [2, 3, 3, 1, 1, 5], "eid": [0, 1, 2, 3, 4, 5]})
        return nodes, edges, "eid", False, False
    if name == "alias-restore":
        edges = EDGES.assign(e=False, **{shadow_restore_column("e"): [0.5] * len(EDGES)})
        return NODES.assign(n=False, m=False), edges, "eid", False, False
    if name == "dangling":
        edges = pd.DataFrame({"s": [1, 9], "d": [2, 1], "eid": [0, 1]})
        return NODES, edges, "eid", False, False
    if name == "self-loop":
        edges = pd.concat([EDGES, pd.DataFrame({"s": [1, 2], "d": [1, 1], "eid": [6, 7]})], ignore_index=True)
        return NODES, edges, "eid", False, False
    if name == "null-ids":
        nodes = pd.DataFrame({"key": [1.0, None, 2.0, 3.0], "degree": [2, 3, 1, 1]})
        edges = pd.DataFrame({"s": [1.0, None, 2.0, 3.0], "d": [2.0, 2.0, None, 1.0], "eid": [0, 1, 2, 3]})
        return nodes, edges, "eid", False, False
    if name == "single-null-id":
        nodes = pd.DataFrame({"key": [1.0, float("nan"), 2.0], "degree": [2, 2, 1]})
        edges = pd.DataFrame({"s": [1.0, float("nan")], "d": [2.0, 2.0], "eid": [0, 1]})
        return nodes, edges, "eid", False, False
    if name == "dup-node-ids":
        nodes = pd.concat([NODES, NODES.iloc[[0]].assign(degree=9)], ignore_index=True)
        return nodes, EDGES, "eid", False, False
    if name == "str-ids":
        nodes = NODES.assign(key=NODES["key"].map(lambda v: f"n{v}"))
        edges = EDGES.assign(s=EDGES["s"].map(lambda v: f"n{v}"), d=EDGES["d"].map(lambda v: f"n{v}"))
        return nodes, edges, "eid", False, False
    if name == "empty-edges":
        return NODES, EDGES.iloc[0:0], "eid", False, False
    if name == "chunked":
        return NODES, EDGES, "eid", False, True
    if name == "lazy":
        return NODES, EDGES, "eid", True, False
    if name == "no-edge-id":
        return NODES, EDGES.drop(columns=["eid"]), None, False, False
    raise AssertionError(name)


CASES = [
    "fresh", "alias-tail", "alias-middle", "alias-restore", "dangling", "self-loop",
    "null-ids", "single-null-id", "dup-node-ids", "str-ids", "empty-edges", "chunked", "lazy",
    "no-edge-id",
]


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("named", [False, True], ids=["unnamed", "named"])
@pytest.mark.parametrize("cypher", [False, True], ids=["op-list", "cypher-pipeline"])
def test_single_pass_matches_the_general_chain_exactly(case, named, cypher):
    nodes, edges, edge_bind, lazy, chunked = _case_frames(case)
    graph = _graph(nodes, edges, edge_bind, lazy=lazy, chunked=chunked)
    ops = _ops(named)

    def run(target):
        if cypher:
            with cypher_pipeline():
                return target.gfql(ops, engine="polars", index_policy="off")
        return target.gfql(ops, engine="polars", index_policy="off")

    served = run(graph)
    general = _general(graph, ops, cypher=cypher)
    from polars.testing import assert_frame_equal
    assert_frame_equal(served._nodes, general._nodes)
    assert_frame_equal(served._edges, general._edges)


@pytest.mark.parametrize("case", ["fresh", "alias-tail", "dangling", "self-loop", "str-ids"])
@pytest.mark.parametrize("named", [False, True], ids=["unnamed", "named"])
def test_single_pass_matches_the_pandas_chain_sets(case, named):
    nodes, edges, edge_bind, _, _ = _case_frames(case)
    ops = _ops(named)
    actual = _graph(nodes, edges, edge_bind).gfql(ops, engine="polars", index_policy="off")
    reference = graphistry.nodes(nodes, "key").edges(edges, "s", "d", edge_bind).gfql(
        ops, engine="pandas", index_policy="off")
    assert _signature(actual) == _signature(reference)


def _flags(graph, column: str) -> Dict[object, bool]:
    frame = graph._nodes.to_pandas()
    return {row["key"]: bool(row[column]) for _, row in frame.iterrows()}


@pytest.mark.route_engaged("polars-plain")
def test_role_flags_follow_far_ids_and_self_loops():
    nodes = pd.DataFrame({"key": [1, 2, 3, 4, 5], "degree": [2, 1, 1, 1, 2]})
    graph = _graph(nodes, EDGES, "eid")
    served = hot._plain_single_hop_polars(graph, _ops(True))
    assert served is not None
    assert _flags(served, "n") == {1: True, 2: False, 3: False, 4: False, 5: True}
    assert _flags(served, "m") == {1: False, 2: True, 3: True, 4: True, 5: False}
    assert sorted(served._edges["eid"].to_list()) == [0, 1, 3, 4, 5]

    loop_nodes = pd.DataFrame({"key": [0, 1], "degree": [2, 1]})
    loop_edges = pd.DataFrame({"s": [0, 0], "d": [0, 1], "eid": [0, 1]})
    looped = hot._plain_single_hop_polars(_graph(loop_nodes, loop_edges, "eid"), _ops(True, 2))
    assert looped is not None
    assert _flags(looped, "n") == {0: True, 1: False}
    assert _flags(looped, "m") == {0: True, 1: True}


@pytest.mark.route_engaged("polars-plain")
def test_alias_collision_reorders_columns_like_the_general_chain():
    nodes, edges, edge_bind, _, _ = _case_frames("alias-middle")
    served = _graph(nodes, edges, edge_bind).gfql(_ops(True), engine="polars", index_policy="off")
    general = _general(_graph(nodes, edges, edge_bind), _ops(True))
    assert list(served._nodes.columns) == list(general._nodes.columns) == ["key", "degree", "n", "m"]
    assert list(served._edges.columns) == list(general._edges.columns) == ["s", "d", "eid", "e"]


@pytest.mark.route_engaged("polars-plain")
def test_existing_edge_alias_keeps_shadowed_values_under_cypher_pipeline():
    edges = EDGES.assign(e=["keep0", "keep1", "keep2", "keep3", "keep4", "keep5"])
    graph = _graph(NODES, edges, "eid")
    with cypher_pipeline():
        served = hot._plain_single_hop_polars(graph, _ops(True))
    assert served is not None
    restore = shadow_restore_column("e")
    assert list(served._edges.columns) == ["s", "d", "eid", restore, "e"]
    assert served._edges[restore].to_list() == ["keep0", "keep1", "keep2", "keep3", "keep4"]
    assert served._edges["e"].to_list() == [True] * 5


@pytest.mark.route_engaged("polars-plain")
def test_stage_three_serves_after_stage_one_on_the_same_graph():
    graph = _graph(NODES, EDGES, "eid")
    query = (
        "GRAPH g1 = GRAPH { MATCH (n)-[e]-(m) WHERE n.degree >= 2 } "
        "GRAPH { USE g1 MATCH (n)-[e]-(m) WHERE n.degree >= 1 }"
    )
    served: List[bool] = []
    real = pchain._plain_single_hop_polars

    def spy(*args, **kwargs):
        out = real(*args, **kwargs)
        served.append(out is not None)
        return out

    original = pchain._plain_single_hop_polars
    pchain._plain_single_hop_polars = spy
    try:
        fast = graph.gfql(query, engine="polars", index_policy="off")
    finally:
        pchain._plain_single_hop_polars = original
    assert served == [True, True]
    with routes_off(["polars-plain", "polars-seeded"]):
        general = graph.gfql(query, engine="polars", index_policy="off")
    from polars.testing import assert_frame_equal
    assert_frame_equal(fast._nodes, general._nodes)
    assert_frame_equal(fast._edges, general._edges)
    assert list(fast._nodes.columns) == ["key", "degree", "n", "m"]
    assert list(fast._edges.columns) == ["s", "d", "eid", "e"]


@pytest.mark.route_engaged("polars-plain")
def test_stage_three_serves_after_a_pagerank_call():
    pytest.importorskip("igraph", reason="PageRank CALL requires optional python-igraph")
    graph = _graph(NODES, EDGES, "eid")
    stage_one = (
        "GRAPH g1 = GRAPH { MATCH (n)-[e]-(m) WHERE n.degree >= 2 } "
        "GRAPH { USE g1 CALL graphistry.igraph.pagerank.write() }"
    )
    stage_three = "GRAPH { MATCH (n)-[e]-(m) WHERE n.degree >= 1 }"
    served: List[bool] = []
    real = pchain._plain_single_hop_polars

    def spy(*args, **kwargs):
        out = real(*args, **kwargs)
        served.append(out is not None)
        return out

    pchain._plain_single_hop_polars = spy
    try:
        first = graph.gfql(stage_one, engine="polars", index_policy="off")
        third = first.gfql(stage_three, engine="polars", index_policy="off")
    finally:
        pchain._plain_single_hop_polars = real
    assert served == [True, True]
    with routes_off(["polars-plain", "polars-seeded"]):
        general_first = graph.gfql(stage_one, engine="polars", index_policy="off")
        general_third = general_first.gfql(stage_three, engine="polars", index_policy="off")
    from polars.testing import assert_frame_equal
    assert_frame_equal(first._nodes, general_first._nodes)
    assert_frame_equal(first._edges, general_first._edges)
    assert_frame_equal(third._nodes, general_third._nodes)
    assert_frame_equal(third._edges, general_third._edges)
    assert list(third._nodes.columns) == ["key", "degree", "pagerank", "n", "m"]
    assert list(third._edges.columns) == ["s", "d", "eid", "e"]


@pytest.mark.parametrize("edge_ids", [[0, 0, 1, 1, 2, 2], [0, None, None, 1, 2, 3], [0, None, 1, 2, 3, 4]],
                         ids=["duplicate", "two-null", "one-null"])
def test_non_unique_or_null_bound_edge_ids_decline_to_the_general_chain(edge_ids):
    edges = EDGES.assign(eid=pd.Series(edge_ids, dtype="Int64"))
    graph = _graph(NODES, edges, "eid")
    assert hot._plain_single_hop_polars(graph, _ops(True)) is None
    served = graph.gfql(_ops(True), engine="polars", index_policy="off")
    general = _general(graph, _ops(True))
    from polars.testing import assert_frame_equal
    assert_frame_equal(served._nodes, general._nodes)
    assert_frame_equal(served._edges, general._edges)


def test_edge_alias_on_the_edge_binding_is_rejected_upstream():
    edges = EDGES.assign(e=True)
    graph = _graph(NODES, edges, "e")
    assert hot._plain_single_hop_polars(graph, _ops(True)) is None
    from graphistry.compute.exceptions import GFQLValidationError

    with pytest.raises(GFQLValidationError):
        graph.gfql(_ops(True), engine="polars", index_policy="off")


def test_duplicate_node_alias_declines():
    ops = [
        n({"degree": ge(2)}, name="n"),
        e_undirected(name="e"),
        n(name="n"),
    ]
    assert hot._plain_single_hop_polars(_graph(NODES, EDGES, "eid"), ops) is None


def test_resident_index_and_forced_policy_decline():
    graph = _graph(NODES, EDGES, "eid")
    assert hot._plain_single_hop_polars(graph, _ops(True)) is not None
    forced = graph.bind()
    forced._gfql_index_policy = "force"
    assert hot._plain_single_hop_polars(forced, _ops(True)) is None
    indexed = graph.gfql_index_all(engine="polars")
    assert hot._plain_single_hop_polars(indexed, _ops(True)) is None


def test_gpu_target_declines_the_undirected_seeded_shape(monkeypatch):
    from graphistry.compute.gfql import lazy
    from graphistry.compute.gfql.lazy import ExecutionTarget

    monkeypatch.setattr(lazy, "active_target", lambda: ExecutionTarget.GPU)
    assert hot._plain_single_hop_polars(_graph(NODES, EDGES, "eid"), _ops(True)) is None


def test_edge_endpoint_dtypes_are_aligned_and_restored():
    nodes = pl.from_pandas(NODES)
    edges = pl.from_pandas(EDGES).with_columns(pl.col("s", "d").cast(pl.Int32))
    graph = graphistry.nodes(nodes, "key").edges(edges, "s", "d", "eid")
    served = hot._plain_single_hop_polars(graph, _ops(True))
    assert served is not None
    assert served._edges.schema["s"] == pl.Int32 and served._edges.schema["d"] == pl.Int32
    general = _general(graph, _ops(True))
    from polars.testing import assert_frame_equal
    assert_frame_equal(served._nodes, general._nodes)
    assert_frame_equal(served._edges, general._edges)
