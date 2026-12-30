"""Unit and route-off parity tests for the cuDF filtered-undirected 1-hop fast path (PR-A).

The admission and index-policy tests run on CPU. The cuDF helper and route-off parity tests
(including all W12743 item 1129 edge cases: single-null is_unique node ID, self-loop hop_nodes,
adjacent-seed alias_n0, and colliding existing alias column reorder) skip cleanly when cuDF/GPU
is unavailable and run under `TEST_CUDF=1 pytest`.
"""
from __future__ import annotations

import math
import os
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import pandas as pd
import pytest

from graphistry.Engine import Engine
from graphistry.Plottable import Plottable
from graphistry.compute.ast import ASTEdge, ASTNode, ASTObject
from graphistry.compute.chain_specializations import admission, hotpaths
from graphistry.compute.gfql.index.api import index_policy_may_serve, with_index_policy
from graphistry.compute.gfql_unified import gfql as run_gfql
from graphistry.compute.predicates.numeric import ge
from graphistry.tests.gpu_lanes import CUDF_LANE

NODE_ID = "id"
SRC = "src"
DST = "dst"
SEED_FILTER: Dict[str, object] = {"score": ge(5.0)}


def _ops(
    *,
    n0_filter: Optional[Dict[str, object]] = None,
    n2_filter: Optional[Dict[str, object]] = None,
    direction: Literal["forward", "reverse", "undirected"] = "undirected",
    n0_name: Optional[str] = "n",
    e1_name: Optional[str] = "e",
    n2_name: Optional[str] = "m",
    edge_match: Optional[Dict[str, object]] = None,
    n0_query: Optional[str] = None,
    n2_query: Optional[str] = None,
) -> List[ASTObject]:
    return [
        ASTNode(filter_dict=n0_filter, name=n0_name, query=n0_query),
        ASTEdge(direction=direction, edge_match=edge_match, name=e1_name),
        ASTNode(filter_dict=n2_filter, name=n2_name, query=n2_query),
    ]


def test_admission_admits_cudf_filtered_undirected_hop() -> None:
    ops = _ops(n0_filter=SEED_FILTER)
    assert admission.native_fast_path_admits(ops, Engine.CUDF, None) == "undirected-one-hop"
    assert admission.native_fast_path_admits(
        _ops(n0_filter=SEED_FILTER, n0_name=None, e1_name=None, n2_name=None),
        Engine.CUDF,
        None,
    ) == "undirected-one-hop"


@pytest.mark.parametrize("engine", [e for e in Engine if e != Engine.CUDF])
def test_admission_declines_other_engines(engine: Engine) -> None:
    ops = _ops(n0_filter=SEED_FILTER)
    assert admission.native_fast_path_admits(ops, engine, None) is None


def test_admission_directed_never_returns_new_shape() -> None:
    directions: Tuple[Literal["forward", "reverse"], ...] = ("forward", "reverse")
    for direction in directions:
        shape = admission.native_fast_path_admits(
            _ops(n0_filter=SEED_FILTER, direction=direction), Engine.CUDF, None
        )
        assert shape != "undirected-one-hop"


def test_admission_declines_edge_match_n2_filter_query_windows() -> None:
    assert admission.native_fast_path_admits(
        _ops(n0_filter=SEED_FILTER, edge_match={"w": 1}), Engine.CUDF, None
    ) is None
    assert admission.native_fast_path_admits(
        _ops(n0_filter=SEED_FILTER, n2_filter={"score": ge(1.0)}), Engine.CUDF, None
    ) is None
    assert admission.native_fast_path_admits(
        _ops(n0_filter=SEED_FILTER, n0_query="MATCH (n) RETURN n"), Engine.CUDF, None
    ) is None
    assert admission.native_fast_path_admits(
        _ops(n0_filter=SEED_FILTER, n2_query="MATCH (n) RETURN n"), Engine.CUDF, None
    ) is None
    edge_zero = ASTEdge(direction="undirected", name="e", include_zero_hop_seed=True)
    assert admission.native_fast_path_admits(
        [ASTNode(filter_dict=SEED_FILTER, name="n"), edge_zero, ASTNode(name="m")],
        Engine.CUDF,
        None,
    ) is None
    edge_prune = ASTEdge(direction="undirected", name="e", prune_to_endpoints=True)
    assert admission.native_fast_path_admits(
        [ASTNode(filter_dict=SEED_FILTER, name="n"), edge_prune, ASTNode(name="m")],
        Engine.CUDF,
        None,
    ) is None


def test_admission_declines_start_nodes_and_duplicate_aliases() -> None:
    assert admission.native_fast_path_admits(
        _ops(n0_filter=SEED_FILTER), Engine.CUDF, pd.DataFrame({NODE_ID: [1]})
    ) is None
    assert admission.native_fast_path_admits(
        _ops(n0_filter=SEED_FILTER, n0_name="x", n2_name="x"), Engine.CUDF, None
    ) is None
    assert admission.native_fast_path_admits(
        _ops(n0_filter=SEED_FILTER, n0_name="x", e1_name="x"), Engine.CUDF, None
    ) is None


def test_admission_multifilter_is_admitted() -> None:
    ops = _ops(n0_filter={"score": ge(5.0), "degree": ge(1.0)})
    assert admission.native_fast_path_admits(ops, Engine.CUDF, None) == "undirected-one-hop"


def _cudf():
    if not CUDF_LANE:
        pytest.skip("cuDF lane runs with TEST_CUDF=1")
    cudf = pytest.importorskip("cudf")
    try:
        cudf.Series([1]).sum()
    except Exception as exc:  # pragma: no cover - GPU-less CPU boxes
        pytest.skip(f"cudf GPU unavailable: {exc}")
    return cudf


def _graph(cudf, nodes_rows: Sequence[Tuple[int, float]], edges_rows: Sequence[Tuple[int, int]]) -> Plottable:
    import graphistry

    node_frame = cudf.DataFrame({
        NODE_ID: cudf.Series([row[0] for row in nodes_rows]),
        "score": cudf.Series([row[1] for row in nodes_rows], dtype="float64"),
    })
    edge_frame = cudf.DataFrame({
        SRC: cudf.Series([row[0] for row in edges_rows], dtype=node_frame[NODE_ID].dtype),
        DST: cudf.Series([row[1] for row in edges_rows], dtype=node_frame[NODE_ID].dtype),
    })
    return graphistry.edges(edge_frame, SRC, DST).nodes(node_frame, NODE_ID)


def _call_helper(
    g: Plottable,
    n0: Optional[ASTNode] = None,
    e1: Optional[ASTEdge] = None,
    n2: Optional[ASTNode] = None,
) -> Optional[Plottable]:
    n0 = n0 or ASTNode(filter_dict=SEED_FILTER, name="n")
    e1 = e1 or ASTEdge(direction="undirected", name="e")
    n2 = n2 or ASTNode(name="m")
    return hotpaths._filtered_undirected_hop_cudf(
        g, n0, e1, n2, SRC, DST, NODE_ID, n0._name, e1._name, n2._name
    )


def _flag_map(frame, alias: str) -> Dict[object, bool]:
    return dict(zip(frame[NODE_ID].to_pylist(), frame[alias].to_pylist()))


def _sorted_records(frame, sort_keys: Sequence[str]):
    pdf = frame.to_pandas()
    records = pdf.to_dict("records")
    return sorted(records, key=lambda row: tuple(str(row[key]) for key in sort_keys))


def _assert_route_off_parity(
    g: Plottable, monkeypatch: pytest.MonkeyPatch, ops: Optional[List[ASTObject]] = None
) -> Tuple[Plottable, Plottable]:
    import graphistry.compute.chain as chain_mod

    chain_ops = ops or [
        ASTNode(filter_dict=SEED_FILTER, name="n"),
        ASTEdge(direction="undirected", name="e"),
        ASTNode(name="m"),
    ]
    calls: List[bool] = []
    real = chain_mod._try_chain_fast_path

    def spy(g_in, q_ops, engine_concrete, start_nodes=None):
        out = real(g_in, q_ops, engine_concrete, start_nodes)
        calls.append(out is not None)
        return out

    monkeypatch.setattr(chain_mod, "_try_chain_fast_path", spy)
    fast = run_gfql(g, chain_ops, engine="cudf")
    if not os.environ.get("GFQL_ROUTES_OFF"):
        assert calls and any(calls), "expected cuDF filtered-undirected fast path to engage"

    monkeypatch.setattr(chain_mod, "_try_chain_fast_path", lambda *a, **k: None)
    slow = run_gfql(g, chain_ops, engine="cudf")

    assert list(fast._nodes.columns) == list(slow._nodes.columns)
    assert list(fast._edges.columns) == list(slow._edges.columns)
    assert _sorted_records(fast._nodes, [NODE_ID]) == _sorted_records(slow._nodes, [NODE_ID])
    assert _sorted_records(fast._edges, [SRC, DST]) == _sorted_records(slow._edges, [SRC, DST])
    return fast, slow


@pytest.mark.parametrize("policy", ["auto", "force"])
def test_index_policy_may_serve_is_a_non_bypass_guard(policy: Literal["auto", "force"]) -> None:
    cudf = _cudf()
    g = _graph(cudf, [(1, 10.0), (2, 10.0), (3, 1.0)], [(1, 3), (2, 3)])
    assert index_policy_may_serve(g) is False
    g_policy = with_index_policy(g, policy)
    assert index_policy_may_serve(g_policy) is True
    assert _call_helper(g_policy) is None
    assert _call_helper(g) is not None


def test_far_ids_only_n2_alias() -> None:
    cudf = _cudf()
    g = _graph(cudf, [(1, 10.0), (2, 10.0), (3, 1.0)], [(1, 3)])
    out = _call_helper(g)
    assert out is not None
    nodes = out._nodes
    assert list(nodes[NODE_ID].to_pylist()) == [1, 3]
    assert _flag_map(nodes, "n") == {1: True, 3: False}
    assert _flag_map(nodes, "m") == {1: False, 3: True}
    assert list(out._edges[SRC].to_pylist()) == [1]
    assert list(out._edges["e"].to_pylist()) == [True]


def test_w12743_route_parity_single_null_node_id(monkeypatch: pytest.MonkeyPatch) -> None:
    """Single-null node ID (Series.is_unique == True) matches generic chain fallback."""
    cudf = _cudf()
    import graphistry

    node_frame = cudf.DataFrame({
        NODE_ID: cudf.Series([1.0, float("nan"), 2.0], dtype="float64"),
        "score": cudf.Series([10.0, 10.0, 1.0], dtype="float64"),
    })
    edge_frame = cudf.DataFrame({
        SRC: cudf.Series([1.0, float("nan")], dtype="float64"),
        DST: cudf.Series([2.0, 2.0], dtype="float64"),
    })
    assert node_frame[NODE_ID].is_unique
    g = graphistry.edges(edge_frame, SRC, DST).nodes(node_frame, NODE_ID)
    fast, _ = _assert_route_off_parity(g, monkeypatch)
    vals = list(fast._nodes[NODE_ID].to_pylist())
    assert vals == [1.0, 2.0]
    assert not any(isinstance(v, float) and math.isnan(v) for v in vals)


def test_w12743_route_parity_self_loop_hop_nodes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Self-loop on a seed produces one node row with n=True, m=True matching generic chain."""
    cudf = _cudf()
    g = _graph(cudf, [(0, 10.0), (1, 1.0)], [(0, 0)])
    fast, _ = _assert_route_off_parity(g, monkeypatch)
    assert list(fast._nodes[NODE_ID].to_pylist()) == [0]
    assert _flag_map(fast._nodes, "n") == {0: True}
    assert _flag_map(fast._nodes, "m") == {0: True}


def test_w12743_route_parity_adjacent_seeds_alias_n0(monkeypatch: pytest.MonkeyPatch) -> None:
    """Adjacent seeds (0-1) + non-seed neighbor (0-2) preserve exact n/m flags."""
    cudf = _cudf()
    g = _graph(cudf, [(0, 10.0), (1, 8.0), (2, 1.0)], [(0, 1), (0, 2)])
    fast, _ = _assert_route_off_parity(g, monkeypatch)
    assert _flag_map(fast._nodes, "n") == {0: True, 1: True, 2: False}
    assert _flag_map(fast._nodes, "m") == {0: True, 1: True, 2: True}


def test_w12743_route_parity_colliding_existing_aliases(monkeypatch: pytest.MonkeyPatch) -> None:
    """Colliding existing n, m, e columns are overwritten with bools and reordered to tail."""
    cudf = _cudf()
    import graphistry

    node_frame = cudf.DataFrame({
        NODE_ID: cudf.Series([0, 1, 2]),
        "n": cudf.Series(["old0", "old1", "old2"]),
        "score": cudf.Series([10.0, 1.0, 1.0], dtype="float64"),
        "m": cudf.Series([99, 98, 97]),
    })
    edge_frame = cudf.DataFrame({
        SRC: cudf.Series([0]),
        "e": cudf.Series(["olde"]),
        DST: cudf.Series([1]),
    })
    g = graphistry.edges(edge_frame, SRC, DST).nodes(node_frame, NODE_ID)
    fast, _ = _assert_route_off_parity(g, monkeypatch)
    assert list(fast._nodes.columns) == [NODE_ID, "score", "n", "m"]
    assert list(fast._edges.columns) == [SRC, DST, "e"]
    assert _flag_map(fast._nodes, "n") == {0: True, 1: False}
    assert _flag_map(fast._nodes, "m") == {0: False, 1: True}
    assert list(fast._edges["e"].to_pylist()) == [True]


def test_empty_edges_and_empty_seeds_preserve_alias_schema() -> None:
    cudf = _cudf()
    for g in (
        _graph(cudf, [(1, 10.0), (3, 1.0)], []),
        _graph(cudf, [(1, 1.0), (3, 0.5)], [(1, 3)]),
    ):
        out = _call_helper(g)
        assert out is not None
        assert len(out._nodes) == 0 and len(out._edges) == 0
        assert list(out._nodes.columns) == [NODE_ID, "n", "m", "score"]
        assert list(out._edges.columns) == ["e", SRC, DST]
        assert str(out._nodes["n"].dtype) == "bool"
        assert str(out._nodes["m"].dtype) == "bool"
        assert str(out._edges["e"].dtype) == "bool"


def test_duplicate_node_ids_and_missing_endpoints() -> None:
    cudf = _cudf()
    g_dup = _graph(cudf, [(1, 10.0), (1, 9.0), (3, 1.0)], [(1, 3)])
    assert _call_helper(g_dup) is None

    g_missing = _graph(cudf, [(1, 10.0), (3, 1.0)], [(1, 99), (1, 3)])
    out = _call_helper(g_missing)
    assert out is not None
    assert list(zip(out._edges[SRC].to_pylist(), out._edges[DST].to_pylist())) == [(1, 3)]
    assert list(out._nodes[NODE_ID].to_pylist()) == [1, 3]


def test_bound_edge_multifilter_and_non_range_index(monkeypatch: pytest.MonkeyPatch) -> None:
    cudf = _cudf()
    g = _graph(cudf, [(1, 10.0), (2, 10.0), (3, 1.0)], [(1, 3), (2, 3)])
    n0_multi = ASTNode(filter_dict={"score": ge(5.0), "id": ge(2)}, name="n")
    _assert_route_off_parity(
        g, monkeypatch, [n0_multi, ASTEdge(direction="undirected", name="e"), ASTNode(name="m")]
    )

    bound = g.bind().edges(g._edges.assign(eid=cudf.Series([10, 20])), SRC, DST, "eid")
    _assert_route_off_parity(bound, monkeypatch)
    e1_collide = ASTEdge(direction="undirected", name="eid")
    assert _call_helper(bound, e1=e1_collide) is None

    reindexed_nodes = g._nodes.set_index(cudf.Index([10, 20, 30]))
    assert _call_helper(g.nodes(reindexed_nodes)) is None


def test_route_off_parity_string_ids_and_cypher(monkeypatch: pytest.MonkeyPatch) -> None:
    cudf = _cudf()
    import graphistry

    node_frame = cudf.DataFrame({
        NODE_ID: cudf.Series(["a", "b", "c", "d"]),
        "score": cudf.Series([10.0, 10.0, 1.0, 0.5], dtype="float64"),
    })
    edge_frame = cudf.DataFrame({
        SRC: cudf.Series(["a", "b", "c", "a"]),
        DST: cudf.Series(["c", "c", "d", "a"]),
    })
    g = graphistry.edges(edge_frame, SRC, DST).nodes(node_frame, NODE_ID)
    _assert_route_off_parity(g, monkeypatch)
