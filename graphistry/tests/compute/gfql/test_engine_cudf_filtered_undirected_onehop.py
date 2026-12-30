"""Unit and route-off parity tests for the cuDF filtered-undirected 1-hop fast path (PR-A).

The admission tests run on CPU. The cuDF helper, Cypher shadow-restore, bound-edge column-order,
dtype-decline, and route-off parity tests skip cleanly when cuDF/GPU is unavailable and run under
`TEST_CUDF=1 pytest`.
"""
from __future__ import annotations

import math
import os
import sys
import types
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import pandas as pd
import pytest

from graphistry.Engine import Engine, EngineAbstract
from graphistry.Plottable import Plottable
from graphistry.compute.ast import ASTEdge, ASTNode, ASTObject
from graphistry.compute.chain_specializations import admission, hotpaths
from graphistry.compute.gfql import identifiers as gfql_identifiers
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
    hops: Optional[int] = 1,
    min_hops: Optional[int] = None,
    max_hops: Optional[int] = None,
) -> List[ASTObject]:
    return [
        ASTNode(filter_dict=n0_filter, name=n0_name, query=n0_query),
        ASTEdge(
            direction=direction,
            edge_match=edge_match,
            name=e1_name,
            hops=hops,
            min_hops=min_hops,
            max_hops=max_hops,
        ),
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


def test_admission_declines_edge_match_n2_filter_query_windows_and_unbounded_hops() -> None:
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
    assert admission.native_fast_path_admits(
        _ops(n0_filter=SEED_FILTER, hops=None), Engine.CUDF, None
    ) is None
    assert admission.native_fast_path_admits(
        _ops(n0_filter=SEED_FILTER, min_hops=1, max_hops=1), Engine.CUDF, None
    ) is None
    assert admission.native_fast_path_admits(
        _ops(n0_filter=SEED_FILTER, min_hops=1), Engine.CUDF, None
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


def _tolist(series) -> List[object]:
    return list(series.to_pandas().tolist())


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
    return dict(zip(_tolist(frame[NODE_ID]), [bool(v) for v in _tolist(frame[alias])]))


def _norm_val(v: object) -> object:
    if v is pd.NA or (isinstance(v, float) and math.isnan(v)):
        return None
    return v


def _sorted_records(frame, sort_keys: Sequence[str]):
    pdf = frame.to_pandas()
    records = [{k: _norm_val(v) for k, v in row.items()} for row in pdf.to_dict("records")]
    return sorted(records, key=lambda row: tuple(str(row[key]) for key in sort_keys))


def _assert_route_off_parity(
    g: Plottable,
    monkeypatch: pytest.MonkeyPatch,
    ops: Optional[List[ASTObject]] = None,
    *,
    expect_engaged: bool = True,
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

    with monkeypatch.context() as mp:
        mp.setattr(chain_mod, "_try_chain_fast_path", spy)
        fast = run_gfql(g, chain_ops, engine="cudf")
        if expect_engaged and not os.environ.get("GFQL_ROUTES_OFF"):
            assert calls and any(calls), "expected cuDF filtered-undirected fast path to engage"
        mp.setattr(chain_mod, "_try_chain_fast_path", lambda *a, **k: None)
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
    assert _tolist(nodes[NODE_ID]) == [1, 3]
    assert _flag_map(nodes, "n") == {1: True, 3: False}
    assert _flag_map(nodes, "m") == {1: False, 3: True}
    assert _tolist(out._edges[SRC]) == [1]
    assert _tolist(out._edges["e"]) == [True]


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
    vals = _tolist(fast._nodes[NODE_ID])
    assert len(vals) == 2 and set(vals) == {1.0, 2.0}
    assert not any(isinstance(v, float) and math.isnan(v) for v in vals)


def test_w12743_route_parity_self_loop_hop_nodes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Self-loop on a seed produces one node row with n=True, m=True matching generic chain."""
    cudf = _cudf()
    g = _graph(cudf, [(0, 10.0), (1, 1.0)], [(0, 0)])
    fast, _ = _assert_route_off_parity(g, monkeypatch)
    assert _tolist(fast._nodes[NODE_ID]) == [0]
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
    assert _tolist(fast._edges["e"]) == [True]


def test_cypher_shadow_restore_edge_and_node_alias_collisions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cypher RETURN reading shadowed edge or cross-alias node properties matches general path."""
    cudf = _cudf()
    import graphistry
    import graphistry.compute.chain as chain_mod

    nf_edge = cudf.DataFrame({NODE_ID: [0, 1, 2], "score": [10.0, 1.0, 1.0]})
    ef_edge = cudf.DataFrame({SRC: [1, 0], DST: [2, 1], "e": ["WRONG_EDGE", "RIGHT_EDGE"]})
    g_edge = graphistry.edges(ef_edge, SRC, DST).nodes(nf_edge, NODE_ID)
    q_edge = "MATCH (n)-[e]-(m) WHERE n.score >= 5.0 RETURN e.e"
    fast_edge = run_gfql(g_edge, q_edge, engine="cudf")
    with monkeypatch.context() as mp:
        mp.setattr(chain_mod, "_try_chain_fast_path", lambda *a, **k: None)
        slow_edge = run_gfql(g_edge, q_edge, engine="cudf")
    assert _sorted_records(fast_edge._nodes, ["e.e"]) == [{"e.e": "RIGHT_EDGE"}]
    assert _sorted_records(fast_edge._nodes, ["e.e"]) == _sorted_records(slow_edge._nodes, ["e.e"])

    nf_node = cudf.DataFrame({
        NODE_ID: [0, 1, 2],
        "score": [10.0, 1.0, 1.0],
        "m": ["real_m_0", "real_m_1", "real_m_2"],
    })
    ef_node = cudf.DataFrame({SRC: [1, 0], DST: [2, 1]})
    g_node = graphistry.edges(ef_node, SRC, DST).nodes(nf_node, NODE_ID)
    q_node = "MATCH (n)-[e]-(m) WHERE n.score >= 5.0 WITH n RETURN n.m"
    fast_node = run_gfql(g_node, q_node, engine="cudf")
    with monkeypatch.context() as mp:
        mp.setattr(chain_mod, "_try_chain_fast_path", lambda *a, **k: None)
        slow_node = run_gfql(g_node, q_node, engine="cudf")
    assert _sorted_records(fast_node._nodes, ["n.m"]) == [{"n.m": "real_m_0"}]
    assert _sorted_records(fast_node._nodes, ["n.m"]) == _sorted_records(slow_node._nodes, ["n.m"])


def test_bound_edge_column_order_all_layouts_and_duplicate_edge_id_decline(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bound g._edge keeps edge ID as column 0 across named/unnamed/colliding/empty and declines duplicate edge IDs."""
    cudf = _cudf()
    import graphistry

    nf = cudf.DataFrame({NODE_ID: [1, 2, 3], "score": [10.0, 10.0, 1.0]})
    for ef, ops in (
        (
            cudf.DataFrame({SRC: [1, 2], DST: [3, 3], "eid": [10, 20]}),
            _ops(n0_filter=SEED_FILTER),
        ),
        (
            cudf.DataFrame({SRC: [1, 2], DST: [3, 3], "eid": [10, 20]}),
            _ops(n0_filter=SEED_FILTER, n0_name=None, e1_name=None, n2_name=None),
        ),
        (
            cudf.DataFrame({"eid": [10, 20], SRC: [1, 2], DST: [3, 3]}),
            _ops(n0_filter=SEED_FILTER),
        ),
        (
            cudf.DataFrame({SRC: [1, 2], "e": ["x", "y"], DST: [3, 3], "eid": [10, 20]}),
            _ops(n0_filter=SEED_FILTER),
        ),
        (
            cudf.DataFrame({SRC: [1, 2], DST: [3, 3], "eid": [10, 20]}),
            _ops(n0_filter={"score": ge(99.0)}),
        ),
    ):
        g = graphistry.edges(ef, SRC, DST, "eid").nodes(nf, NODE_ID)
        _assert_route_off_parity(g, monkeypatch, ops)

    ef_dup = cudf.DataFrame({"eid": [100, 100], SRC: [1, 2], DST: [2, 3], "w": [1, 2]})
    g_dup = graphistry.edges(ef_dup, SRC, DST, "eid").nodes(
        cudf.DataFrame({NODE_ID: [1, 2, 3], "score": [10.0, 1.0, 1.0]}), NODE_ID
    )
    assert _call_helper(g_dup) is None
    _assert_route_off_parity(g_dup, monkeypatch, expect_engaged=False)


def test_list_categorical_unbounded_hops_and_cross_frame_aliases(monkeypatch: pytest.MonkeyPatch) -> None:
    """List/Categorical node IDs and unbounded hops=None decline safely; legal cross-frame aliases serve."""
    cudf = _cudf()
    import graphistry

    g_list = graphistry.edges(
        cudf.DataFrame({SRC: cudf.Series([[1]]), DST: cudf.Series([[2]])}), SRC, DST
    ).nodes(
        cudf.DataFrame({NODE_ID: cudf.Series([[1], [2]]), "score": [10.0, 1.0]}), NODE_ID
    )
    assert _call_helper(g_list) is None
    _assert_route_off_parity(g_list, monkeypatch, expect_engaged=False)

    c1 = cudf.CategoricalDtype(["a", "b", "c"], ordered=True)
    c2 = cudf.CategoricalDtype(["c", "b", "a"], ordered=True)
    g_cat = graphistry.edges(
        cudf.DataFrame({SRC: cudf.Series(["a", "b"], dtype=c2), DST: cudf.Series(["b", "c"], dtype=c2)}),
        SRC,
        DST,
    ).nodes(
        cudf.DataFrame({NODE_ID: cudf.Series(["a", "b", "c"], dtype=c1), "score": [10.0, 1.0, 1.0]}),
        NODE_ID,
    )
    assert _call_helper(g_cat) is None

    g_chain = _graph(cudf, [(0, 10.0), (1, 1.0), (2, 1.0)], [(0, 1), (1, 2)])
    fast_unb, slow_unb = _assert_route_off_parity(
        g_chain, monkeypatch, _ops(n0_filter=SEED_FILTER, hops=None), expect_engaged=False
    )
    assert set(_tolist(fast_unb._nodes[NODE_ID])) == {0, 1, 2}
    assert set(_tolist(slow_unb._nodes[NODE_ID])) == {0, 1, 2}
    _assert_route_off_parity(
        g_chain, monkeypatch, _ops(n0_filter=SEED_FILTER, min_hops=1, max_hops=1), expect_engaged=False
    )
    _assert_route_off_parity(
        g_chain, monkeypatch, _ops(n0_filter=SEED_FILTER, min_hops=1), expect_engaged=False
    )

    _assert_route_off_parity(
        g_chain,
        monkeypatch,
        _ops(n0_filter=SEED_FILTER, n0_name=SRC, e1_name=NODE_ID, n2_name="hop_dst"),
    )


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
    assert list(zip(_tolist(out._edges[SRC]), _tolist(out._edges[DST]))) == [(1, 3)]
    assert _tolist(out._nodes[NODE_ID]) == [1, 3]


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


def test_filtered_undirected_hop_cudf_cpu_unit_coverage(monkeypatch: pytest.MonkeyPatch) -> None:
    import graphistry
    from graphistry.compute import filter_by_dict as filter_by_dict_mod

    class _FakeListDtype:
        pass

    class _FakeStructDtype:
        pass

    fake_cudf = types.SimpleNamespace(
        RangeIndex=pd.RangeIndex,
        ListDtype=_FakeListDtype,
        StructDtype=_FakeStructDtype,
        CategoricalDtype=pd.CategoricalDtype,
        concat=pd.concat,
    )
    orig_filter_by_dict = filter_by_dict_mod.filter_by_dict
    orig_endpoint_isin = hotpaths.endpoint_isin

    def _cpu_filter_by_dict(
        df: pd.DataFrame,
        filter_dict: Optional[Dict[str, object]],
        engine: EngineAbstract = EngineAbstract.AUTO,
    ) -> pd.DataFrame:
        return orig_filter_by_dict(df, filter_dict, EngineAbstract.PANDAS)

    def _cpu_endpoint_isin(series: pd.Series, domain: pd.Series, engine: Engine) -> pd.Series:
        return orig_endpoint_isin(series, domain, Engine.PANDAS)

    monkeypatch.setitem(sys.modules, "cudf", fake_cudf)
    monkeypatch.setattr(filter_by_dict_mod, "filter_by_dict", _cpu_filter_by_dict)
    monkeypatch.setattr(hotpaths, "endpoint_isin", _cpu_endpoint_isin)

    nodes_df = pd.DataFrame({NODE_ID: [1, 2, 3, 4], "score": [10.0, 10.0, 1.0, 0.5]})
    edges_df = pd.DataFrame({SRC: [1, 3, 1, 1], DST: [3, 2, 1, 99]})
    g = graphistry.edges(edges_df, SRC, DST).nodes(nodes_df, NODE_ID)
    n0 = ASTNode(filter_dict=SEED_FILTER, name="n")
    e1 = ASTEdge(direction="undirected", name="e")
    n2 = ASTNode(name="m")

    out = hotpaths._filtered_undirected_hop_cudf(g, n0, e1, n2, SRC, DST, NODE_ID, "n", "e", "m")
    assert out is not None
    assert list(out._nodes.columns) == [NODE_ID, "n", "m", "score"]
    assert list(out._edges.columns) == ["e", SRC, DST]
    assert list(out._nodes[NODE_ID]) == [1, 2, 3]
    assert dict(zip(out._nodes[NODE_ID], out._nodes["n"])) == {1: True, 2: True, 3: False}
    assert dict(zip(out._nodes[NODE_ID], out._nodes["m"])) == {1: True, 2: False, 3: True}
    assert list(zip(out._edges[SRC], out._edges[DST])) == [(1, 3), (3, 2), (1, 1)]

    out_unaliased = hotpaths._filtered_undirected_hop_cudf(
        g, ASTNode(filter_dict=SEED_FILTER), ASTEdge(direction="undirected"), ASTNode(),
        SRC, DST, NODE_ID, None, None, None,
    )
    assert out_unaliased is not None
    assert list(out_unaliased._nodes.columns) == [NODE_ID, "score"]

    g_bound = g.bind().edges(edges_df.assign(eid=[10, 20, 30, 40]), SRC, DST, "eid")
    out_bound = hotpaths._filtered_undirected_hop_cudf(
        g_bound, n0, e1, n2, SRC, DST, NODE_ID, "n", "e", "m"
    )
    assert out_bound is not None
    assert list(out_bound._edges.columns) == ["eid", "e", SRC, DST]

    g_empty = graphistry.edges(edges_df.iloc[0:0], SRC, DST).nodes(nodes_df, NODE_ID)
    out_empty = hotpaths._filtered_undirected_hop_cudf(
        g_empty, n0, e1, n2, SRC, DST, NODE_ID, "n", "e", "m"
    )
    assert out_empty is not None and len(out_empty._nodes) == 0 and len(out_empty._edges) == 0
    assert list(out_empty._nodes.columns) == [NODE_ID, "n", "m", "score"]
    assert list(out_empty._edges.columns) == ["e", SRC, DST]

    from graphistry.compute.gfql.index import api as index_api_mod

    with monkeypatch.context() as idx_mp:
        idx_mp.setattr(index_api_mod, "index_policy_may_serve", lambda _g: True)
        assert hotpaths._filtered_undirected_hop_cudf(g, n0, e1, n2, SRC, DST, NODE_ID, "n", "e", "m") is None
    assert hotpaths._filtered_undirected_hop_cudf(
        graphistry.edges(edges_df, SRC, DST), n0, e1, n2, SRC, DST, NODE_ID, "n", "e", "m"
    ) is None
    assert hotpaths._filtered_undirected_hop_cudf(g, n0, e1, n2, "missing", DST, NODE_ID, "n", "e", "m") is None
    assert hotpaths._filtered_undirected_hop_cudf(g, n0, e1, n2, SRC, SRC, NODE_ID, "n", "e", "m") is None
    assert hotpaths._filtered_undirected_hop_cudf(
        g_bound, n0, ASTEdge(direction="undirected", name="eid"), n2, SRC, DST, NODE_ID, "n", "eid", "m"
    ) is None
    g_dup_eid = g.bind().edges(edges_df.assign(eid=[10, 10, 20, 30]), SRC, DST, "eid")
    assert hotpaths._filtered_undirected_hop_cudf(g_dup_eid, n0, e1, n2, SRC, DST, NODE_ID, "n", "e", "m") is None
    reindexed_nodes = nodes_df.set_index(pd.Index(["r0", "r1", "r2", "r3"]))
    assert not isinstance(reindexed_nodes.index, pd.RangeIndex)
    assert hotpaths._filtered_undirected_hop_cudf(
        g.nodes(reindexed_nodes), n0, e1, n2, SRC, DST, NODE_ID, "n", "e", "m"
    ) is None
    dup_nodes = pd.DataFrame({NODE_ID: [1, 1, 2], "score": [10.0, 9.0, 1.0]})
    assert hotpaths._filtered_undirected_hop_cudf(
        graphistry.edges(edges_df, SRC, DST).nodes(dup_nodes, NODE_ID),
        n0, e1, n2, SRC, DST, NODE_ID, "n", "e", "m",
    ) is None
    cat_nodes = pd.DataFrame({NODE_ID: pd.Categorical(["a", "b"]), "score": [10.0, 1.0]})
    cat_edges = pd.DataFrame({SRC: pd.Categorical(["a"]), DST: pd.Categorical(["b"])})
    assert hotpaths._filtered_undirected_hop_cudf(
        graphistry.edges(cat_edges, SRC, DST).nodes(cat_nodes, NODE_ID),
        n0, e1, n2, SRC, DST, NODE_ID, "n", "e", "m",
    ) is None
    float_edges = pd.DataFrame({SRC: [1.0, 3.0], DST: [3.0, 2.0]})
    assert hotpaths._filtered_undirected_hop_cudf(
        graphistry.edges(float_edges, SRC, DST).nodes(nodes_df, NODE_ID),
        n0, e1, n2, SRC, DST, NODE_ID, "n", "e", "m",
    ) is None
    bool_nodes = pd.DataFrame({NODE_ID: [True, False], "score": [10.0, 1.0]})
    bool_edges = pd.DataFrame({SRC: [True], DST: [False]})
    assert hotpaths._filtered_undirected_hop_cudf(
        graphistry.edges(bool_edges, SRC, DST).nodes(bool_nodes, NODE_ID),
        n0, e1, n2, SRC, DST, NODE_ID, "n", "e", "m",
    ) is None
    assert hotpaths._filtered_undirected_hop_cudf(g, n0, e1, n2, SRC, DST, NODE_ID, "n", "e", "n") is None
    assert hotpaths._filtered_undirected_hop_cudf(g, n0, e1, n2, SRC, DST, NODE_ID, NODE_ID, "e", "m") is None
    assert hotpaths._filtered_undirected_hop_cudf(
        g, ASTNode(filter_dict={"missing": ge(1.0)}, name="n"), e1, n2, SRC, DST, NODE_ID, "n", "e", "m"
    ) is None
    with monkeypatch.context() as shadow_mp:
        shadow_mp.setattr(gfql_identifiers, "shadow_restore_wanted", lambda: True)
        assert hotpaths._filtered_undirected_hop_cudf(
            g, ASTNode(filter_dict=SEED_FILTER, name="score"), e1, n2, SRC, DST, NODE_ID, "score", "e", "m"
        ) is None

    monkeypatch.setattr(hotpaths, "_filtered_undirected_hop_cudf", lambda *a: out)
    import importlib

    compute_mixin_mod = importlib.import_module("graphistry.compute.ComputeMixin")
    monkeypatch.setattr(compute_mixin_mod, "_coerce_input_formats", lambda g_arg, eng: g_arg)
    monkeypatch.setattr(Plottable, "materialize_nodes", lambda self, engine=EngineAbstract.AUTO: self)
    dispatched = hotpaths._try_chain_fast_path(g, [n0, e1, n2], Engine.CUDF)
    assert dispatched is out
