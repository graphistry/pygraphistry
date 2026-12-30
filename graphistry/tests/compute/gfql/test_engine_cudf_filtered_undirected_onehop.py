"""Unit and route-off parity tests for the shared pandas/cuDF filtered-undirected 1-hop fast path.

Admission, pandas parity, and adversarial dtype/index decline tests run on CPU CI. The cuDF arm
skips cleanly when cuDF/GPU is unavailable and runs under `TEST_CUDF=1 pytest`.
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
ADMITTED_ENGINES: Tuple[Engine, ...] = (Engine.PANDAS, Engine.CUDF)
ENGINE_NAMES: Tuple[str, ...] = ("pandas", "cudf")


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


@pytest.mark.parametrize("engine", ADMITTED_ENGINES)
def test_admission_admits_pandas_and_cudf_filtered_undirected_hop(engine: Engine) -> None:
    ops = _ops(n0_filter=SEED_FILTER)
    assert admission.native_fast_path_admits(ops, engine, None) == "undirected-one-hop"
    assert admission.native_fast_path_admits(
        _ops(n0_filter=SEED_FILTER, n0_name=None, e1_name=None, n2_name=None),
        engine,
        None,
    ) == "undirected-one-hop"


@pytest.mark.parametrize("engine", [e for e in Engine if e not in ADMITTED_ENGINES])
def test_admission_declines_other_engines(engine: Engine) -> None:
    ops = _ops(n0_filter=SEED_FILTER)
    assert admission.native_fast_path_admits(ops, engine, None) is None


@pytest.mark.parametrize("engine", ADMITTED_ENGINES)
def test_admission_directed_never_returns_new_shape(engine: Engine) -> None:
    directions: Tuple[Literal["forward", "reverse"], ...] = ("forward", "reverse")
    for direction in directions:
        shape = admission.native_fast_path_admits(
            _ops(n0_filter=SEED_FILTER, direction=direction), engine, None
        )
        assert shape != "undirected-one-hop"


@pytest.mark.parametrize("engine", ADMITTED_ENGINES)
def test_admission_declines_edge_match_n2_filter_query_windows_and_unbounded_hops(engine: Engine) -> None:
    assert admission.native_fast_path_admits(
        _ops(n0_filter=SEED_FILTER, edge_match={"w": 1}), engine, None
    ) is None
    assert admission.native_fast_path_admits(
        _ops(n0_filter=SEED_FILTER, n2_filter={"score": ge(1.0)}), engine, None
    ) is None
    assert admission.native_fast_path_admits(
        _ops(n0_filter=SEED_FILTER, n0_query="MATCH (n) RETURN n"), engine, None
    ) is None
    assert admission.native_fast_path_admits(
        _ops(n0_filter=SEED_FILTER, n2_query="MATCH (n) RETURN n"), engine, None
    ) is None
    assert admission.native_fast_path_admits(
        _ops(n0_filter=SEED_FILTER, hops=None), engine, None
    ) is None
    assert admission.native_fast_path_admits(
        _ops(n0_filter=SEED_FILTER, min_hops=1, max_hops=1), engine, None
    ) is None
    assert admission.native_fast_path_admits(
        _ops(n0_filter=SEED_FILTER, min_hops=1), engine, None
    ) is None
    edge_zero = ASTEdge(direction="undirected", name="e", include_zero_hop_seed=True)
    assert admission.native_fast_path_admits(
        [ASTNode(filter_dict=SEED_FILTER, name="n"), edge_zero, ASTNode(name="m")],
        engine,
        None,
    ) is None
    edge_prune = ASTEdge(direction="undirected", name="e", prune_to_endpoints=True)
    assert admission.native_fast_path_admits(
        [ASTNode(filter_dict=SEED_FILTER, name="n"), edge_prune, ASTNode(name="m")],
        engine,
        None,
    ) is None


@pytest.mark.parametrize("engine", ADMITTED_ENGINES)
def test_admission_declines_start_nodes_and_duplicate_aliases(engine: Engine) -> None:
    assert admission.native_fast_path_admits(
        _ops(n0_filter=SEED_FILTER), engine, pd.DataFrame({NODE_ID: [1]})
    ) is None
    assert admission.native_fast_path_admits(
        _ops(n0_filter=SEED_FILTER, n0_name="x", n2_name="x"), engine, None
    ) is None
    assert admission.native_fast_path_admits(
        _ops(n0_filter=SEED_FILTER, n0_name="x", e1_name="x"), engine, None
    ) is None


@pytest.mark.parametrize("engine", ADMITTED_ENGINES)
def test_admission_multifilter_is_admitted(engine: Engine) -> None:
    ops = _ops(n0_filter={"score": ge(5.0), "degree": ge(1.0)})
    assert admission.native_fast_path_admits(ops, engine, None) == "undirected-one-hop"


def _backend(engine: str):
    if engine == "pandas":
        return pd, Engine.PANDAS
    if not CUDF_LANE:
        pytest.skip("cuDF lane runs with TEST_CUDF=1")
    cudf = pytest.importorskip("cudf")
    try:
        cudf.Series([1]).sum()
    except Exception as exc:  # pragma: no cover - GPU-less CPU boxes
        pytest.skip(f"cudf GPU unavailable: {exc}")
    return cudf, Engine.CUDF


def _tolist(series) -> List[object]:
    pdf = series.to_pandas() if hasattr(series, "to_pandas") else series
    return list(pdf.tolist())


def _graph(df_lib, nodes_rows: Sequence[Tuple[int, float]], edges_rows: Sequence[Tuple[int, int]]) -> Plottable:
    import graphistry

    node_frame = df_lib.DataFrame({
        NODE_ID: df_lib.Series([row[0] for row in nodes_rows], dtype="int64"),
        "score": df_lib.Series([row[1] for row in nodes_rows], dtype="float64"),
    })
    edge_frame = df_lib.DataFrame({
        SRC: df_lib.Series([row[0] for row in edges_rows], dtype=node_frame[NODE_ID].dtype),
        DST: df_lib.Series([row[1] for row in edges_rows], dtype=node_frame[NODE_ID].dtype),
    })
    return graphistry.edges(edge_frame, SRC, DST).nodes(node_frame, NODE_ID)


def _call_helper(
    g: Plottable,
    engine_concrete: Engine,
    n0: Optional[ASTNode] = None,
    e1: Optional[ASTEdge] = None,
    n2: Optional[ASTNode] = None,
) -> Optional[Plottable]:
    n0 = n0 or ASTNode(filter_dict=SEED_FILTER, name="n")
    e1 = e1 or ASTEdge(direction="undirected", name="e")
    n2 = n2 or ASTNode(name="m")
    return hotpaths._filtered_undirected_hop_pandas_cudf(
        g, n0, e1, n2, SRC, DST, NODE_ID, n0._name, e1._name, n2._name, engine_concrete
    )


def _flag_map(frame, alias: str) -> Dict[object, bool]:
    return dict(zip(_tolist(frame[NODE_ID]), [bool(v) for v in _tolist(frame[alias])]))


def _norm_val(v: object) -> object:
    if v is pd.NA or (isinstance(v, float) and math.isnan(v)):
        return None
    return v


def _sorted_records(frame, sort_keys: Sequence[str]):
    pdf = frame.to_pandas() if hasattr(frame, "to_pandas") else frame
    records = [{k: _norm_val(v) for k, v in row.items()} for row in pdf.to_dict("records")]
    return sorted(records, key=lambda row: tuple(str(row[key]) for key in sort_keys))


def _assert_route_off_parity(
    g: Plottable,
    engine: str,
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
        fast = run_gfql(g, chain_ops, engine=engine)
        if expect_engaged and not os.environ.get("GFQL_ROUTES_OFF"):
            assert calls and any(calls), f"expected {engine} filtered-undirected fast path to engage"
        mp.setattr(chain_mod, "_try_chain_fast_path", lambda *a, **k: None)
        slow = run_gfql(g, chain_ops, engine=engine)

    assert list(fast._nodes.columns) == list(slow._nodes.columns)
    assert list(fast._edges.columns) == list(slow._edges.columns)
    assert _sorted_records(fast._nodes, [NODE_ID]) == _sorted_records(slow._nodes, [NODE_ID])
    assert _sorted_records(fast._edges, [SRC, DST]) == _sorted_records(slow._edges, [SRC, DST])
    return fast, slow


@pytest.mark.parametrize("engine", ENGINE_NAMES)
@pytest.mark.parametrize("policy", ["auto", "force"])
def test_index_policy_may_serve_is_a_non_bypass_guard(
    engine: str, policy: Literal["auto", "force"]
) -> None:
    df_lib, eng = _backend(engine)
    g = _graph(df_lib, [(1, 10.0), (2, 10.0), (3, 1.0)], [(1, 3), (2, 3)])
    assert index_policy_may_serve(g) is False
    g_policy = with_index_policy(g, policy)
    assert index_policy_may_serve(g_policy) is True
    assert _call_helper(g_policy, eng) is None
    assert _call_helper(g, eng) is not None


@pytest.mark.parametrize("engine", ENGINE_NAMES)
def test_far_ids_only_n2_alias(engine: str) -> None:
    df_lib, eng = _backend(engine)
    g = _graph(df_lib, [(1, 10.0), (2, 10.0), (3, 1.0)], [(1, 3)])
    out = _call_helper(g, eng)
    assert out is not None
    nodes = out._nodes
    assert _tolist(nodes[NODE_ID]) == [1, 3]
    assert _flag_map(nodes, "n") == {1: True, 3: False}
    assert _flag_map(nodes, "m") == {1: False, 3: True}
    assert _tolist(out._edges[SRC]) == [1]
    assert _tolist(out._edges["e"]) == [True]


@pytest.mark.parametrize("engine", ENGINE_NAMES)
def test_w12743_route_parity_single_null_node_id(engine: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Single-null node ID (Series.is_unique == True) matches generic chain fallback."""
    df_lib, _ = _backend(engine)
    import graphistry

    node_frame = df_lib.DataFrame({
        NODE_ID: df_lib.Series([1.0, float("nan"), 2.0], dtype="float64"),
        "score": df_lib.Series([10.0, 10.0, 1.0], dtype="float64"),
    })
    edge_frame = df_lib.DataFrame({
        SRC: df_lib.Series([1.0, float("nan")], dtype="float64"),
        DST: df_lib.Series([2.0, 2.0], dtype="float64"),
    })
    assert node_frame[NODE_ID].is_unique
    g = graphistry.edges(edge_frame, SRC, DST).nodes(node_frame, NODE_ID)
    fast, _ = _assert_route_off_parity(g, engine, monkeypatch)
    vals = _tolist(fast._nodes[NODE_ID])
    assert len(vals) == 2 and set(vals) == {1.0, 2.0}
    assert not any(isinstance(v, float) and math.isnan(v) for v in vals)


@pytest.mark.parametrize("engine", ENGINE_NAMES)
def test_w12743_route_parity_self_loop_hop_nodes(engine: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Self-loop on a seed produces one node row with n=True, m=True matching generic chain."""
    df_lib, _ = _backend(engine)
    g = _graph(df_lib, [(0, 10.0), (1, 1.0)], [(0, 0)])
    fast, _ = _assert_route_off_parity(g, engine, monkeypatch)
    assert _tolist(fast._nodes[NODE_ID]) == [0]
    assert _flag_map(fast._nodes, "n") == {0: True}
    assert _flag_map(fast._nodes, "m") == {0: True}


@pytest.mark.parametrize("engine", ENGINE_NAMES)
def test_w12743_route_parity_adjacent_seeds_alias_n0(engine: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Adjacent seeds (0-1) + non-seed neighbor (0-2) preserve exact n/m flags."""
    df_lib, _ = _backend(engine)
    g = _graph(df_lib, [(0, 10.0), (1, 8.0), (2, 1.0)], [(0, 1), (0, 2)])
    fast, _ = _assert_route_off_parity(g, engine, monkeypatch)
    assert _flag_map(fast._nodes, "n") == {0: True, 1: True, 2: False}
    assert _flag_map(fast._nodes, "m") == {0: True, 1: True, 2: True}


@pytest.mark.parametrize("engine", ENGINE_NAMES)
def test_w12743_route_parity_colliding_existing_aliases(engine: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Colliding existing n, m, e columns are overwritten with bools and reordered to tail."""
    df_lib, _ = _backend(engine)
    import graphistry

    node_frame = df_lib.DataFrame({
        NODE_ID: df_lib.Series([0, 1, 2]),
        "n": df_lib.Series(["old0", "old1", "old2"]),
        "score": df_lib.Series([10.0, 1.0, 1.0], dtype="float64"),
        "m": df_lib.Series([99, 98, 97]),
    })
    edge_frame = df_lib.DataFrame({
        SRC: df_lib.Series([0]),
        "e": df_lib.Series(["olde"]),
        DST: df_lib.Series([1]),
    })
    g = graphistry.edges(edge_frame, SRC, DST).nodes(node_frame, NODE_ID)
    fast, _ = _assert_route_off_parity(g, engine, monkeypatch)
    assert list(fast._nodes.columns) == [NODE_ID, "score", "n", "m"]
    assert list(fast._edges.columns) == [SRC, DST, "e"]
    assert _flag_map(fast._nodes, "n") == {0: True, 1: False}
    assert _flag_map(fast._nodes, "m") == {0: False, 1: True}
    assert _tolist(fast._edges["e"]) == [True]


@pytest.mark.parametrize("engine", ENGINE_NAMES)
def test_cypher_shadow_restore_edge_and_node_alias_collisions(engine: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Cypher RETURN reading shadowed edge or cross-alias node properties matches general path."""
    df_lib, _ = _backend(engine)
    import graphistry
    import graphistry.compute.chain as chain_mod

    nf_edge = df_lib.DataFrame({NODE_ID: [0, 1, 2], "score": [10.0, 1.0, 1.0]})
    ef_edge = df_lib.DataFrame({SRC: [1, 0], DST: [2, 1], "e": ["WRONG_EDGE", "RIGHT_EDGE"]})
    g_edge = graphistry.edges(ef_edge, SRC, DST).nodes(nf_edge, NODE_ID)
    q_edge = "MATCH (n)-[e]-(m) WHERE n.score >= 5.0 RETURN e.e"
    fast_edge = run_gfql(g_edge, q_edge, engine=engine)
    with monkeypatch.context() as mp:
        mp.setattr(chain_mod, "_try_chain_fast_path", lambda *a, **k: None)
        slow_edge = run_gfql(g_edge, q_edge, engine=engine)
    assert _sorted_records(fast_edge._nodes, ["e.e"]) == [{"e.e": "RIGHT_EDGE"}]
    assert _sorted_records(fast_edge._nodes, ["e.e"]) == _sorted_records(slow_edge._nodes, ["e.e"])

    nf_node = df_lib.DataFrame({
        NODE_ID: [0, 1, 2],
        "score": [10.0, 1.0, 1.0],
        "m": ["real_m_0", "real_m_1", "real_m_2"],
    })
    ef_node = df_lib.DataFrame({SRC: [1, 0], DST: [2, 1]})
    g_node = graphistry.edges(ef_node, SRC, DST).nodes(nf_node, NODE_ID)
    q_node = "MATCH (n)-[e]-(m) WHERE n.score >= 5.0 WITH n RETURN n.m"
    fast_node = run_gfql(g_node, q_node, engine=engine)
    with monkeypatch.context() as mp:
        mp.setattr(chain_mod, "_try_chain_fast_path", lambda *a, **k: None)
        slow_node = run_gfql(g_node, q_node, engine=engine)
    assert _sorted_records(fast_node._nodes, ["n.m"]) == [{"n.m": "real_m_0"}]
    assert _sorted_records(fast_node._nodes, ["n.m"]) == _sorted_records(slow_node._nodes, ["n.m"])


@pytest.mark.parametrize("engine", ENGINE_NAMES)
def test_bound_edge_column_order_all_layouts_and_duplicate_edge_id_decline(
    engine: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bound g._edge keeps edge ID as column 0 across layouts and declines duplicate edge IDs."""
    df_lib, eng = _backend(engine)
    import graphistry

    nf = df_lib.DataFrame({NODE_ID: [1, 2, 3], "score": [10.0, 10.0, 1.0]})
    for ef, ops in (
        (
            df_lib.DataFrame({SRC: [1, 2], DST: [3, 3], "eid": [10, 20]}),
            _ops(n0_filter=SEED_FILTER),
        ),
        (
            df_lib.DataFrame({SRC: [1, 2], DST: [3, 3], "eid": [10, 20]}),
            _ops(n0_filter=SEED_FILTER, n0_name=None, e1_name=None, n2_name=None),
        ),
        (
            df_lib.DataFrame({"eid": [10, 20], SRC: [1, 2], DST: [3, 3]}),
            _ops(n0_filter=SEED_FILTER),
        ),
        (
            df_lib.DataFrame({SRC: [1, 2], "e": ["x", "y"], DST: [3, 3], "eid": [10, 20]}),
            _ops(n0_filter=SEED_FILTER),
        ),
        (
            df_lib.DataFrame({SRC: [1, 2], DST: [3, 3], "eid": [10, 20]}),
            _ops(n0_filter={"score": ge(99.0)}),
        ),
    ):
        g = graphistry.edges(ef, SRC, DST, "eid").nodes(nf, NODE_ID)
        _assert_route_off_parity(g, engine, monkeypatch, ops)

    ef_dup = df_lib.DataFrame({"eid": [100, 100], SRC: [1, 2], DST: [2, 3], "w": [1, 2]})
    g_dup = graphistry.edges(ef_dup, SRC, DST, "eid").nodes(
        df_lib.DataFrame({NODE_ID: [1, 2, 3], "score": [10.0, 1.0, 1.0]}), NODE_ID
    )
    assert _call_helper(g_dup, eng) is None
    _assert_route_off_parity(g_dup, engine, monkeypatch, expect_engaged=False)


@pytest.mark.parametrize("engine", ENGINE_NAMES)
def test_list_categorical_unbounded_hops_and_cross_frame_aliases(
    engine: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """List/Categorical node IDs and unbounded hops decline safely; legal cross-frame aliases serve."""
    df_lib, eng = _backend(engine)
    import graphistry

    g_list = graphistry.edges(
        df_lib.DataFrame({SRC: df_lib.Series([[1]]), DST: df_lib.Series([[2]])}), SRC, DST
    ).nodes(
        df_lib.DataFrame({NODE_ID: df_lib.Series([[1], [2]]), "score": [10.0, 1.0]}), NODE_ID
    )
    assert _call_helper(g_list, eng) is None
    if engine == "cudf":
        _assert_route_off_parity(g_list, engine, monkeypatch, expect_engaged=False)

    c1 = df_lib.CategoricalDtype(["a", "b", "c"], ordered=True)
    c2 = df_lib.CategoricalDtype(["c", "b", "a"], ordered=True)
    g_cat = graphistry.edges(
        df_lib.DataFrame({SRC: df_lib.Series(["a", "b"], dtype=c2), DST: df_lib.Series(["b", "c"], dtype=c2)}),
        SRC,
        DST,
    ).nodes(
        df_lib.DataFrame({NODE_ID: df_lib.Series(["a", "b", "c"], dtype=c1), "score": [10.0, 1.0, 1.0]}),
        NODE_ID,
    )
    assert _call_helper(g_cat, eng) is None

    g_chain = _graph(df_lib, [(0, 10.0), (1, 1.0), (2, 1.0)], [(0, 1), (1, 2)])
    fast_unb, slow_unb = _assert_route_off_parity(
        g_chain, engine, monkeypatch, _ops(n0_filter=SEED_FILTER, hops=None), expect_engaged=False
    )
    assert set(_tolist(fast_unb._nodes[NODE_ID])) == {0, 1, 2}
    assert set(_tolist(slow_unb._nodes[NODE_ID])) == {0, 1, 2}
    _assert_route_off_parity(
        g_chain, engine, monkeypatch, _ops(n0_filter=SEED_FILTER, min_hops=1, max_hops=1), expect_engaged=False
    )
    _assert_route_off_parity(
        g_chain, engine, monkeypatch, _ops(n0_filter=SEED_FILTER, min_hops=1), expect_engaged=False
    )

    _assert_route_off_parity(
        g_chain,
        engine,
        monkeypatch,
        _ops(n0_filter=SEED_FILTER, n0_name=SRC, e1_name=NODE_ID, n2_name="hop_dst"),
    )


@pytest.mark.parametrize("engine", ENGINE_NAMES)
def test_empty_edges_and_empty_seeds_preserve_alias_schema(engine: str) -> None:
    df_lib, eng = _backend(engine)
    for g in (
        _graph(df_lib, [(1, 10.0), (3, 1.0)], []),
        _graph(df_lib, [(1, 1.0), (3, 0.5)], [(1, 3)]),
    ):
        out = _call_helper(g, eng)
        assert out is not None
        assert len(out._nodes) == 0 and len(out._edges) == 0
        assert list(out._nodes.columns) == [NODE_ID, "n", "m", "score"]
        assert list(out._edges.columns) == ["e", SRC, DST]
        assert str(out._nodes["n"].dtype) == "bool"
        assert str(out._nodes["m"].dtype) == "bool"
        assert str(out._edges["e"].dtype) == "bool"


@pytest.mark.parametrize("engine", ENGINE_NAMES)
def test_duplicate_node_ids_and_missing_endpoints(engine: str) -> None:
    df_lib, eng = _backend(engine)
    g_dup = _graph(df_lib, [(1, 10.0), (1, 9.0), (3, 1.0)], [(1, 3)])
    assert _call_helper(g_dup, eng) is None

    g_missing = _graph(df_lib, [(1, 10.0), (3, 1.0)], [(1, 99), (1, 3)])
    out = _call_helper(g_missing, eng)
    assert out is not None
    assert list(zip(_tolist(out._edges[SRC]), _tolist(out._edges[DST]))) == [(1, 3)]
    assert _tolist(out._nodes[NODE_ID]) == [1, 3]


@pytest.mark.parametrize("engine", ENGINE_NAMES)
def test_bound_edge_multifilter_and_non_range_index(engine: str, monkeypatch: pytest.MonkeyPatch) -> None:
    df_lib, eng = _backend(engine)
    g = _graph(df_lib, [(1, 10.0), (2, 10.0), (3, 1.0)], [(1, 3), (2, 3)])
    n0_multi = ASTNode(filter_dict={"score": ge(5.0), "id": ge(2)}, name="n")
    _assert_route_off_parity(
        g, engine, monkeypatch, [n0_multi, ASTEdge(direction="undirected", name="e"), ASTNode(name="m")]
    )

    bound = g.bind().edges(g._edges.assign(eid=df_lib.Series([10, 20])), SRC, DST, "eid")
    _assert_route_off_parity(bound, engine, monkeypatch)
    e1_collide = ASTEdge(direction="undirected", name="eid")
    assert _call_helper(bound, eng, e1=e1_collide) is None

    for bad_idx in (df_lib.RangeIndex(10, 40, 10), df_lib.Index([10, 20, 30]), df_lib.Index([10, 25, 30])):
        reindexed_nodes = g._nodes.set_index(bad_idx)
        assert _call_helper(g.nodes(reindexed_nodes), eng) is None
        _assert_route_off_parity(g.nodes(reindexed_nodes), engine, monkeypatch, expect_engaged=False)


@pytest.mark.parametrize("engine", ENGINE_NAMES)
def test_route_off_parity_string_ids_and_cypher(engine: str, monkeypatch: pytest.MonkeyPatch) -> None:
    df_lib, _ = _backend(engine)
    import graphistry

    node_frame = df_lib.DataFrame({
        NODE_ID: df_lib.Series(["a", "b", "c", "d"]),
        "score": df_lib.Series([10.0, 10.0, 1.0, 0.5], dtype="float64"),
    })
    edge_frame = df_lib.DataFrame({
        SRC: df_lib.Series(["a", "b", "c", "a"]),
        DST: df_lib.Series(["c", "c", "d", "a"]),
    })
    g = graphistry.edges(edge_frame, SRC, DST).nodes(node_frame, NODE_ID)
    _assert_route_off_parity(g, engine, monkeypatch)


def test_pandas_adversarial_dtypes_nullable_na_and_routes_off(monkeypatch: pytest.MonkeyPatch) -> None:
    """Explicit pandas guards: mixed/unhashable object, Categorical, Arrow list, nullable Int64/string + pd.NA, routes-off."""
    import graphistry

    # Mixed object [1, "a"] and [1, True] must decline and match generic fallback.
    for node_ids, edge_src, edge_dst in (
        ([1, "a", "b"], [1, "a"], ["a", "b"]),
        ([1, True, 2], [1, True], [2, 2]),
    ):
        nf = pd.DataFrame({NODE_ID: pd.Series(node_ids, dtype=object), "score": [10.0, 1.0, 1.0]})
        ef = pd.DataFrame({SRC: pd.Series(edge_src, dtype=object), DST: pd.Series(edge_dst, dtype=object)})
        g_mix = graphistry.edges(ef, SRC, DST).nodes(nf, NODE_ID)
        assert _call_helper(g_mix, Engine.PANDAS) is None
        _assert_route_off_parity(g_mix, "pandas", monkeypatch, expect_engaged=False)

    # Matching CategoricalDtype on pandas declines safely and matches generic fallback.
    cat = pd.CategoricalDtype(["a", "b", "c"])
    g_cat = graphistry.edges(
        pd.DataFrame({SRC: pd.Series(["a", "b"], dtype=cat), DST: pd.Series(["b", "c"], dtype=cat)}),
        SRC,
        DST,
    ).nodes(
        pd.DataFrame({NODE_ID: pd.Series(["a", "b", "c"], dtype=cat), "score": [10.0, 1.0, 1.0]}),
        NODE_ID,
    )
    assert _call_helper(g_cat, Engine.PANDAS) is None
    _assert_route_off_parity(g_cat, "pandas", monkeypatch, expect_engaged=False)

    # ArrowDtype (list) declines safely on pandas.
    pa = pytest.importorskip("pyarrow")
    list_dtype = pd.ArrowDtype(pa.list_(pa.int64()))
    g_arrow = graphistry.edges(
        pd.DataFrame({SRC: pd.Series([[1]], dtype=list_dtype), DST: pd.Series([[2]], dtype=list_dtype)}),
        SRC,
        DST,
    ).nodes(
        pd.DataFrame({NODE_ID: pd.Series([[1], [2]], dtype=list_dtype), "score": [10.0, 1.0]}),
        NODE_ID,
    )
    assert _call_helper(g_arrow, Engine.PANDAS) is None

    # Nullable Int64 and StringDtype with pd.NA preserve parity and plain bool alias columns.
    nf_int = pd.DataFrame({NODE_ID: pd.Series([1, pd.NA, 2], dtype="Int64"), "score": [10.0, 10.0, 1.0]})
    ef_int = pd.DataFrame({SRC: pd.Series([1, pd.NA], dtype="Int64"), DST: pd.Series([2, 2], dtype="Int64")})
    g_int = graphistry.edges(ef_int, SRC, DST).nodes(nf_int, NODE_ID)
    fast_int, _ = _assert_route_off_parity(g_int, "pandas", monkeypatch)
    if not os.environ.get("GFQL_ROUTES_OFF"):
        assert str(fast_int._nodes["n"].dtype) == "bool"
        assert str(fast_int._nodes["m"].dtype) == "bool"
        assert str(fast_int._edges["e"].dtype) == "bool"
    else:
        assert pd.api.types.is_bool_dtype(fast_int._nodes["n"].dtype)
        assert pd.api.types.is_bool_dtype(fast_int._nodes["m"].dtype)
        assert pd.api.types.is_bool_dtype(fast_int._edges["e"].dtype)

    nf_str = pd.DataFrame({NODE_ID: pd.Series(["a", pd.NA, "b"], dtype="string"), "score": [10.0, 10.0, 1.0]})
    ef_str = pd.DataFrame({SRC: pd.Series(["a", pd.NA], dtype="string"), DST: pd.Series(["b", "b"], dtype="string")})
    g_str = graphistry.edges(ef_str, SRC, DST).nodes(nf_str, NODE_ID)
    _assert_route_off_parity(g_str, "pandas", monkeypatch)

    # GFQL_ROUTES_OFF=native-fast disables the route and matches exact output.
    g_plain = _graph(pd, [(1, 10.0), (2, 10.0), (3, 1.0)], [(1, 3), (2, 3)])
    with monkeypatch.context() as mp:
        mp.setenv("GFQL_ROUTES_OFF", "native-fast")
        _assert_route_off_parity(g_plain, "pandas", monkeypatch, expect_engaged=False)


def test_filtered_undirected_hop_branch_guards_and_cudf_cpu_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover remaining decline guards and the cuDF RangeIndex/ListDtype branch on CPU CI."""
    import graphistry
    from graphistry.compute import filter_by_dict as filter_by_dict_mod

    nodes_df = pd.DataFrame({NODE_ID: [1, 2, 3], "score": [10.0, 10.0, 1.0]})
    edges_df = pd.DataFrame({SRC: [1, 3], DST: [3, 2]})
    g = graphistry.edges(edges_df, SRC, DST).nodes(nodes_df, NODE_ID)
    n0 = ASTNode(filter_dict=SEED_FILTER, name="n")
    e1 = ASTEdge(direction="undirected", name="e")
    n2 = ASTNode(name="m")

    # Edge-case declines on real pandas frames.
    assert hotpaths._filtered_undirected_hop_pandas_cudf(
        graphistry.edges(edges_df, SRC, DST), n0, e1, n2, SRC, DST, NODE_ID, "n", "e", "m", Engine.PANDAS
    ) is None
    assert hotpaths._filtered_undirected_hop_pandas_cudf(
        g, n0, e1, n2, "missing", DST, NODE_ID, "n", "e", "m", Engine.PANDAS
    ) is None
    assert hotpaths._filtered_undirected_hop_pandas_cudf(
        g, n0, e1, n2, SRC, SRC, NODE_ID, "n", "e", "m", Engine.PANDAS
    ) is None
    float_edges = pd.DataFrame({SRC: [1.0, 3.0], DST: [3.0, 2.0]})
    assert hotpaths._filtered_undirected_hop_pandas_cudf(
        graphistry.edges(float_edges, SRC, DST).nodes(nodes_df, NODE_ID),
        n0, e1, n2, SRC, DST, NODE_ID, "n", "e", "m", Engine.PANDAS,
    ) is None
    bool_nodes = pd.DataFrame({NODE_ID: [True, False], "score": [10.0, 1.0]})
    bool_edges = pd.DataFrame({SRC: [True], DST: [False]})
    assert hotpaths._filtered_undirected_hop_pandas_cudf(
        graphistry.edges(bool_edges, SRC, DST).nodes(bool_nodes, NODE_ID),
        n0, e1, n2, SRC, DST, NODE_ID, "n", "e", "m", Engine.PANDAS,
    ) is None
    assert hotpaths._filtered_undirected_hop_pandas_cudf(
        g, n0, e1, n2, SRC, DST, NODE_ID, "n", "e", "n", Engine.PANDAS
    ) is None
    assert hotpaths._filtered_undirected_hop_pandas_cudf(
        g, n0, e1, n2, SRC, DST, NODE_ID, NODE_ID, "e", "m", Engine.PANDAS
    ) is None
    assert hotpaths._filtered_undirected_hop_pandas_cudf(
        g, ASTNode(filter_dict={"missing": ge(1.0)}, name="n"), e1, n2, SRC, DST, NODE_ID, "n", "e", "m", Engine.PANDAS
    ) is None
    with monkeypatch.context() as shadow_mp:
        shadow_mp.setattr(gfql_identifiers, "shadow_restore_wanted", lambda: True)
        assert hotpaths._filtered_undirected_hop_pandas_cudf(
            g, ASTNode(filter_dict=SEED_FILTER, name="score"), e1, n2, SRC, DST, NODE_ID, "score", "e", "m", Engine.PANDAS
        ) is None

    # Exercise Engine.CUDF branch on CPU CI via lightweight fake cudf module.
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
    orig_filter = filter_by_dict_mod.filter_by_dict
    orig_isin = hotpaths.endpoint_isin
    orig_concat = hotpaths.df_concat
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "cudf", fake_cudf)
        mp.setattr(filter_by_dict_mod, "filter_by_dict", lambda df, fd, eng=EngineAbstract.AUTO: orig_filter(df, fd, EngineAbstract.PANDAS))
        mp.setattr(hotpaths, "endpoint_isin", lambda s, dom, eng: orig_isin(s, dom, Engine.PANDAS))
        mp.setattr(hotpaths, "df_concat", lambda eng: orig_concat(Engine.PANDAS))
        out_cudf = hotpaths._filtered_undirected_hop_pandas_cudf(
            g, n0, e1, n2, SRC, DST, NODE_ID, "n", "e", "m", Engine.CUDF
        )
        assert out_cudf is not None and list(out_cudf._nodes[NODE_ID]) == [1, 2, 3]
        reindexed = nodes_df.set_index(pd.Index(["r0", "r1", "r2"]))
        assert hotpaths._filtered_undirected_hop_pandas_cudf(
            g.nodes(reindexed), n0, e1, n2, SRC, DST, NODE_ID, "n", "e", "m", Engine.CUDF
        ) is None
        cat_nodes = pd.DataFrame({NODE_ID: pd.Categorical(["a", "b"]), "score": [10.0, 1.0]})
        cat_edges = pd.DataFrame({SRC: pd.Categorical(["a"]), DST: pd.Categorical(["b"])})
        assert hotpaths._filtered_undirected_hop_pandas_cudf(
            graphistry.edges(cat_edges, SRC, DST).nodes(cat_nodes, NODE_ID),
            n0, e1, n2, SRC, DST, NODE_ID, "n", "e", "m", Engine.CUDF,
        ) is None
