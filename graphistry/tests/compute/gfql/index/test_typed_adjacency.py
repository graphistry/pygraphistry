"""Explicit relationship-type adjacency must preserve canonical GFQL results."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, TypedDict

import numpy as np
import pandas as pd
import pytest

import graphistry
from graphistry.Engine import Engine
from graphistry.compute.ast import e_forward, e_undirected, n, rows
from graphistry.compute.gfql.index import get_registry, with_index_policy
from graphistry.compute.gfql.index.registry import EDGE_IN_ADJ, EDGE_OUT_ADJ, AdjacencyIndex
from graphistry.compute.gfql.index.types import AdjacencyIndexKind
from graphistry.compute.gfql.index.traverse import _indices_for_direction


def _graph(engine: str):
    nodes = pd.DataFrame({"id": [1, 2, 3, 4, 5]})
    # Duplicate links, two type values, and a competing nonmatching link.
    edges = pd.DataFrame({
        "src": [1, 1, 1, 2, 2, 3, 4, 5],
        "dst": [2, 2, 3, 4, 5, 4, 1, 1],
        "type": ["K", "K", "X", "T", "X", "T", "K", "T"],
    })
    if engine == "polars-gpu":
        pytest.importorskip("cudf_polars")
    if engine in ("polars", "polars-gpu"):
        pl = pytest.importorskip("polars")
        nodes, edges = pl.from_pandas(nodes), pl.from_pandas(edges)
    elif engine == "cudf":
        cudf = pytest.importorskip("cudf")
        nodes, edges = cudf.from_pandas(nodes), cudf.from_pandas(edges)
    return graphistry.bind(node="id", source="src", destination="dst").nodes(nodes).edges(edges)


def _pandas(frame):
    return frame.to_pandas() if hasattr(frame, "to_pandas") else frame


def _assert_same_graph(actual, expected) -> None:
    pd.testing.assert_frame_equal(_pandas(actual._nodes), _pandas(expected._nodes))
    assert (actual._edges is None) == (expected._edges is None)
    if actual._edges is not None:
        pd.testing.assert_frame_equal(_pandas(actual._edges), _pandas(expected._edges))


@pytest.mark.parametrize("engine", ["pandas", "polars", "cudf"])
@pytest.mark.parametrize("query", [
    [n({"id": 1}, name="a"), e_forward({"type": "K"}, name="r"), n(name="b"),
     e_forward({"type": "T"}, name="s"), n(name="c"), rows()],
    [n({"id": 1}), e_forward({"type": "K"}), n()],
    [n({"id": 1}), e_undirected({"type": "K"}), n()],
])
def test_explicit_typed_adjacency_matches_scan(engine: str, query) -> None:
    graph = _graph(engine)
    expected = graph.gfql(query, engine=engine, index_policy="off")
    indexed = graph.gfql_index_all(engine=engine).gfql_index_edges(type_column="type", type_values=["K", "T"], engine=engine)
    actual = indexed.gfql(query, engine=engine, index_policy="force")
    _assert_same_graph(actual, expected)


@pytest.mark.parametrize("engine", ["pandas", "polars", "cudf"])
def test_typed_adjacency_lifecycle_and_fallback(engine: str) -> None:
    graph = _graph(engine)
    indexed = graph.gfql_index_all(engine=engine).gfql_index_edges(type_column="type", type_values=["K"], engine=engine)
    registry = get_registry(indexed)
    edges = indexed._edges
    assert edges is not None
    eng = Engine(engine)

    selected = _indices_for_direction(registry, "forward", edges, ("src", "dst"), eng, {"type": "K"})
    assert selected is not None and selected[0] is registry.typed_adjacencies[("type", "K", EDGE_OUT_ADJ)]
    ordinary = _indices_for_direction(registry, "forward", edges, ("src", "dst"), eng, {"type": "T"})
    assert ordinary is not None and ordinary[0] is registry.get(EDGE_OUT_ADJ)
    both = _indices_for_direction(registry, "undirected", edges, ("src", "dst"), eng, {"type": "K"})
    assert both is not None and len(both) == 2
    assert both[1] is registry.typed_adjacencies[("type", "K", EDGE_IN_ADJ)]

    shown = indexed.show_indexes(engine=engine)
    typed = shown[shown["name"].str.startswith("typed:")]
    assert len(typed) == 2 and typed["valid"].all() and (typed["nbytes"] > 0).all()
    dropped = indexed.drop_index(EDGE_OUT_ADJ)
    assert ("type", "K", EDGE_OUT_ADJ) not in get_registry(dropped).typed_adjacencies
    assert ("type", "K", EDGE_IN_ADJ) in get_registry(dropped).typed_adjacencies

    # A new frame, even of equal shape, invalidates the old source-frame identity.
    stale = indexed.edges(edges.clone() if engine == "polars" else edges.copy())
    assert not stale.show_indexes(engine=engine)["valid"].all()
    stale_selected = _indices_for_direction(get_registry(stale), "forward", stale._edges,
                                            ("src", "dst"), eng, {"type": "K"})
    assert stale_selected is None
    query = [n({"id": 1}), e_forward({"type": "K"}), n()]
    _assert_same_graph(stale.gfql(query, engine=engine, index_policy="force"),
                       stale.gfql(query, engine=engine, index_policy="off"))


@pytest.mark.route_engaged("indexed-kernel")
def test_typed_sidecar_keeps_use_route_when_key_universe_is_sparse() -> None:
    """A smaller typed key set must not make the old served route decline."""
    from graphistry.compute.gfql.index import reset_cost_gate_frac, set_cost_gate_frac, with_index_policy
    from graphistry.compute.gfql.index.bindings import try_indexed_connected_bindings_state

    broad_src = list(range(1000))
    typed_src = [0] * 20 + list(range(1, 21))
    edge_frame = pd.DataFrame({
        "src": broad_src + typed_src,
        "dst": broad_src + list(range(1, 21)) + list(range(1000, 1020)),
        "type": ["X"] * 1000 + ["K"] * 40,
    })
    graph = graphistry.bind(node="id", source="src", destination="dst").nodes(
        pd.DataFrame({"id": list(range(1020))})
    ).edges(edge_frame)
    indexed = with_index_policy(
        graph.gfql_index_all(engine="pandas").gfql_index_edges(type_column="type", type_values=["K"], engine="pandas"),
        "use",
    )
    ops = [n({"id": 0}, name="a"), e_forward({"type": "K"}, name="r"),
           n(name="b"), e_forward({"type": "K"}, name="s"), n(name="c")]
    set_cost_gate_frac(Engine.PANDAS, 0.25)
    try:
        assert try_indexed_connected_bindings_state(indexed, ops, engine=Engine.PANDAS) is not None
        _assert_same_graph(indexed.gfql(ops + [rows()], engine="pandas", index_policy="use"),
                           graph.gfql(ops + [rows()], engine="pandas", index_policy="off"))
    finally:
        reset_cost_gate_frac(Engine.PANDAS)


@pytest.mark.parametrize("values", ["KNOWS", b"KNOWS", [True]])
def test_typed_adjacency_rejects_ambiguous_setup_values(values) -> None:
    with pytest.raises(TypeError, match="edge type index values"):
        _graph("pandas").gfql_index_edges(type_column="type", type_values=values, engine="pandas")


@pytest.mark.parametrize("engine", ["pandas", "polars", "cudf"])
def test_gfql_index_edges_type_selection_consolidated(engine: str) -> None:
    """Typed selection is extra keyword data on the established edges API."""
    graph = _graph(engine)
    indexed = (
        graph.gfql_index_all(engine=engine)
        .gfql_index_edges(type_column="type", type_values=["K", "T"], engine=engine)
    )
    shown = indexed.show_indexes(engine=engine)
    typed = shown[shown["name"].str.startswith("typed:")]
    assert len(typed) == 4 and typed["valid"].all()  # 2 values x 2 directions

    # Default (no type args) builds no sidecars.
    plain = graph.gfql_index_edges(engine=engine)
    assert not get_registry(plain).typed_adjacencies


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_gfql_index_edges_keeps_legacy_direction_engine_positional(engine: str) -> None:
    """The keyword-only typed options do not disturb (direction, engine)."""
    graph = _graph(engine)
    forward = graph.gfql_index_edges("forward", engine)
    registry = get_registry(forward)
    assert registry.get(EDGE_OUT_ADJ) is not None
    assert registry.get(EDGE_IN_ADJ) is None
    assert not registry.typed_adjacencies


@pytest.mark.parametrize("engine", ["pandas", "polars", "cudf"])
def test_gfql_index_edges_type_direction_aware(engine: str) -> None:
    graph = _graph(engine)
    forward_only = (
        graph.gfql_index_all(engine=engine)
        .gfql_index_edges(direction="forward", type_column="type", type_values=["K"], engine=engine)
    )
    registry = get_registry(forward_only)
    edges = forward_only._edges
    assert edges is not None
    eng = Engine(engine)
    assert ("type", "K", EDGE_OUT_ADJ) in registry.typed_adjacencies
    assert ("type", "K", EDGE_IN_ADJ) not in registry.typed_adjacencies
    # A reverse lookup has no live pair, so traversal falls back to ordinary.
    selected = _indices_for_direction(registry, "reverse", edges, ("src", "dst"), eng, {"type": "K"})
    assert selected is not None and selected[0] is registry.get(EDGE_IN_ADJ)


@pytest.mark.parametrize("engine", ["pandas", "polars", "cudf"])
def test_gfql_index_edges_type_validation(engine: str) -> None:
    graph = _graph(engine)
    with pytest.raises(ValueError, match="both type_column and type_values"):
        graph.gfql_index_edges(type_column="type", engine=engine)
    with pytest.raises(ValueError, match="both type_column and type_values"):
        graph.gfql_index_edges(type_values=["K"], engine=engine)
    with pytest.raises(TypeError, match="sequence"):
        graph.gfql_index_edges(type_column="type", type_values="K", engine=engine)
    with pytest.raises(ValueError, match="at least one value"):
        graph.gfql_index_edges(type_column="type", type_values=[], engine=engine)
    with pytest.raises(TypeError, match="strings or integers"):
        graph.gfql_index_edges(type_column="type", type_values=[1.5], engine=engine)
    with pytest.raises(TypeError, match="strings or integers"):
        graph.gfql_index_edges(type_column="type", type_values=[True], engine=engine)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_same_type_two_hop_sidecar_matches_scan(engine: str) -> None:
    """Same-type two-hop exercises relationship-uniqueness and typed sidecars."""
    query = [
        n({"id": 1}, name="a"), e_forward({"type": "K"}, name="r"), n(name="b"),
        e_forward({"type": "K"}, name="s"), n(name="c"),
    ]
    graph = _graph(engine)
    expected = graph.gfql(query, engine=engine, index_policy="off")
    indexed = (
        graph.gfql_index_all(engine=engine)
        .gfql_index_edges(type_column="type", type_values=["K"], engine=engine)
    )
    actual = indexed.gfql(query, engine=engine, index_policy="force")
    _assert_same_graph(actual, expected)


def test_mixed_typed_untyped_two_hop_keeps_int64_edge_positions() -> None:
    """Polars UInt32 sidecar positions must survive #2177's edge-reuse guard."""
    pytest.importorskip("polars")
    import polars as pl

    nodes = pd.DataFrame({"id": [1, 2, 3, 4]})
    edges = pd.DataFrame({
        "src": [1, 2, 3, 2],
        "dst": [2, 3, 4, 4],
        "type": ["K", "T", "T", "K"],
    })
    graph = graphistry.bind(node="id", source="src", destination="dst").nodes(
        pl.from_pandas(nodes),
    ).edges(pl.from_pandas(edges))
    graph = (
        graph.gfql_index_all(engine="polars")
        .gfql_index_edges(type_column="type", type_values=["K"], engine="polars")
    )
    typed = get_registry(graph).typed_adjacencies[("type", "K", EDGE_OUT_ADJ)]
    assert typed.row_positions.dtype.kind == "i" and typed.row_positions.dtype.itemsize == 8
    query = [
        n({"id": 1}, name="a"), e_forward({"type": "K"}, name="r"), n(name="b"),
        e_forward(), n(name="c"), rows(),
    ]
    indexed = graph.gfql(query, engine="polars", index_policy="force")
    expected = graph.gfql(query, engine="polars", index_policy="off")
    _assert_same_graph(indexed, expected)


def _to_engine_frame(df: pd.DataFrame, engine: str):
    if engine == "polars-gpu":
        pytest.importorskip("cudf_polars")
    if engine in ("polars", "polars-gpu"):
        pl = pytest.importorskip("polars")
        return pl.from_pandas(df)
    if engine == "cudf":
        cudf = pytest.importorskip("cudf")
        return cudf.from_pandas(df)
    return df


@pytest.mark.parametrize("engine", ["pandas", "polars", "cudf", "polars-gpu"])
def test_gfql_index_all_preserves_typed_adjacencies_on_unchanged_graph(engine: str) -> None:
    """Ordinary gfql_index_all() builds standard indexes and preserves valid
    optional typed K indexes in both directions (#2734)."""
    nodes = _to_engine_frame(pd.DataFrame({"id": [1, 2, 3, 4]}), engine)
    edges = _to_engine_frame(
        pd.DataFrame({"src": [1, 2, 3], "dst": [2, 3, 4], "kind": ["K", "X", "K"]}),
        engine,
    )
    g = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    g = g.gfql_index_edges("both", engine, type_column="kind", type_values=["K"])
    rebuilt = g.gfql_index_all(engine=engine)

    registry = get_registry(rebuilt)
    assert ("kind", "K", EDGE_OUT_ADJ) in registry.typed_adjacencies
    assert ("kind", "K", EDGE_IN_ADJ) in registry.typed_adjacencies

    eng = Engine(engine)
    fwd = _indices_for_direction(registry, "forward", rebuilt._edges, ("src", "dst"), eng, {"kind": "K"})
    rev = _indices_for_direction(registry, "reverse", rebuilt._edges, ("src", "dst"), eng, {"kind": "K"})
    assert fwd is not None and fwd[0] is registry.typed_adjacencies[("kind", "K", EDGE_OUT_ADJ)]
    assert rev is not None and rev[0] is registry.typed_adjacencies[("kind", "K", EDGE_IN_ADJ)]


@pytest.mark.parametrize("engine", ["pandas", "polars", "cudf", "polars-gpu"])
def test_replacement_edge_frame_does_not_reuse_stale_typed_adjacencies(engine: str) -> None:
    """Binding a replacement frame invalidates stale typed indexes automatically (#2734)."""
    nodes = _to_engine_frame(pd.DataFrame({"id": [1, 2, 3, 4]}), engine)
    edges = _to_engine_frame(
        pd.DataFrame({"src": [1, 2, 3], "dst": [2, 3, 4], "kind": ["K", "X", "K"]}),
        engine,
    )
    g = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    g = g.gfql_index_edges("both", engine, type_column="kind", type_values=["K"])

    replacement_edges = _to_engine_frame(
        pd.DataFrame({"src": [1, 2, 3], "dst": [2, 3, 4], "kind": ["K", "K", "K"]}),
        engine,
    )
    replaced = g.edges(replacement_edges, "src", "dst")
    eng = Engine(engine)
    assert _indices_for_direction(get_registry(replaced), "forward", replaced._edges, ("src", "dst"), eng, {"kind": "K"}) is None
    assert _indices_for_direction(get_registry(replaced), "reverse", replaced._edges, ("src", "dst"), eng, {"kind": "K"}) is None

    for direction, seed_id, expected_ids in (
        ("forward", 2, [3]),
        ("reverse", 3, [2]),
    ):
        seed = _to_engine_frame(pd.DataFrame({"id": [seed_id]}), engine)
        scan = with_index_policy(replaced, "off").hop(
            nodes=seed,
            direction=direction,
            hops=1,
            edge_match={"kind": "K"},
            return_as_wave_front=True,
            engine=engine,
        )
        forced = with_index_policy(replaced, "force").hop(
            nodes=seed,
            direction=direction,
            hops=1,
            edge_match={"kind": "K"},
            return_as_wave_front=True,
            engine=engine,
        )
        assert _pandas(scan._nodes)["id"].tolist() == expected_ids
        assert _pandas(forced._nodes)["id"].tolist() == expected_ids


def test_drop_index_and_gfql_index_all_recovers_after_inplace_membership_edit() -> None:
    """Explicit recovery via drop_index().gfql_index_all() drops stale typed
    sidecars after in-place membership edits, isolates the original registry,
    and allows rebuilding and selecting requested typed indexes afterward (#2734)."""
    edges = pd.DataFrame({"src": [1, 2, 3], "dst": [2, 3, 4], "kind": ["K", "X", "K"]})
    nodes = pd.DataFrame({"id": [1, 2, 3, 4]})
    g = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    g = g.gfql_index_edges("both", "pandas", type_column="kind", type_values=["K"])
    orig_typed = dict(get_registry(g).typed_adjacencies)
    assert len(orig_typed) == 2

    # Mutate type membership in place, then recover explicitly.
    edges["kind"] = ["K", "K", "K"]
    rebuilt = g.drop_index().gfql_index_all(engine="pandas")

    # Original registry must remain isolated and untouched.
    assert get_registry(g).typed_adjacencies == orig_typed
    assert get_registry(rebuilt).typed_adjacencies == {}

    # Both forward and reverse hops must match independent expected IDs and scan.
    for direction, seed_id, expected_ids in (
        ("forward", 2, [3]),
        ("reverse", 3, [2]),
    ):
        scan = with_index_policy(rebuilt, "off").hop(
            nodes=pd.DataFrame({"id": [seed_id]}),
            direction=direction,
            hops=1,
            edge_match={"kind": "K"},
            return_as_wave_front=True,
            engine="pandas",
        )
        forced = with_index_policy(rebuilt, "force").hop(
            nodes=pd.DataFrame({"id": [seed_id]}),
            direction=direction,
            hops=1,
            edge_match={"kind": "K"},
            return_as_wave_front=True,
            engine="pandas",
        )
        assert scan._nodes["id"].tolist() == expected_ids
        assert forced._nodes["id"].tolist() == expected_ids

    # Requesting optional typed indexes afterward must select and use the new sidecars.
    retyped = rebuilt.gfql_index_edges("both", "pandas", type_column="kind", type_values=["K"])
    retyped_reg = get_registry(retyped)
    assert len(retyped_reg.typed_adjacencies) == 2
    fwd = _indices_for_direction(retyped_reg, "forward", retyped._edges, ("src", "dst"), Engine.PANDAS, {"kind": "K"})
    rev = _indices_for_direction(retyped_reg, "reverse", retyped._edges, ("src", "dst"), Engine.PANDAS, {"kind": "K"})
    assert fwd is not None and fwd[0] is retyped_reg.typed_adjacencies[("kind", "K", EDGE_OUT_ADJ)]
    assert rev is not None and rev[0] is retyped_reg.typed_adjacencies[("kind", "K", EDGE_IN_ADJ)]
    for direction, seed_id, expected_ids in (
        ("forward", 2, [3]),
        ("reverse", 3, [2]),
    ):
        scan = with_index_policy(retyped, "off").hop(
            nodes=pd.DataFrame({"id": [seed_id]}),
            direction=direction,
            hops=1,
            edge_match={"kind": "K"},
            return_as_wave_front=True,
            engine="pandas",
        )
        forced = with_index_policy(retyped, "force").hop(
            nodes=pd.DataFrame({"id": [seed_id]}),
            direction=direction,
            hops=1,
            edge_match={"kind": "K"},
            return_as_wave_front=True,
            engine="pandas",
        )
        assert scan._nodes["id"].tolist() == expected_ids
        assert forced._nodes["id"].tolist() == expected_ids


def test_drop_index_and_gfql_index_all_recovers_after_inplace_endpoint_edit() -> None:
    """Explicit recovery via drop_index().gfql_index_all() drops stale typed
    sidecars after in-place src/dst edits, isolates the original registry,
    and allows rebuilding and selecting requested typed indexes afterward (#2734)."""
    edges = pd.DataFrame({"src": [1, 2], "dst": [2, 3], "kind": ["K", "K"]})
    nodes = pd.DataFrame({"id": [1, 2, 3, 4]})
    g = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    g = g.gfql_index_edges("both", "pandas", type_column="kind", type_values=["K"])
    orig_typed = dict(get_registry(g).typed_adjacencies)
    assert len(orig_typed) == 2

    edges["dst"] = [4, 3]
    rebuilt = g.drop_index().gfql_index_all(engine="pandas")
    assert get_registry(g).typed_adjacencies == orig_typed
    assert get_registry(rebuilt).typed_adjacencies == {}

    for direction, seed_id, expected_ids in (
        ("forward", 1, [4]),
        ("reverse", 4, [1]),
    ):
        scan = with_index_policy(rebuilt, "off").hop(
            nodes=pd.DataFrame({"id": [seed_id]}),
            direction=direction,
            hops=1,
            edge_match={"kind": "K"},
            return_as_wave_front=True,
            engine="pandas",
        )
        forced = with_index_policy(rebuilt, "force").hop(
            nodes=pd.DataFrame({"id": [seed_id]}),
            direction=direction,
            hops=1,
            edge_match={"kind": "K"},
            return_as_wave_front=True,
            engine="pandas",
        )
        assert scan._nodes["id"].tolist() == expected_ids
        assert forced._nodes["id"].tolist() == expected_ids

    retyped = rebuilt.gfql_index_edges("both", "pandas", type_column="kind", type_values=["K"])
    retyped_reg = get_registry(retyped)
    assert len(retyped_reg.typed_adjacencies) == 2
    fwd = _indices_for_direction(retyped_reg, "forward", retyped._edges, ("src", "dst"), Engine.PANDAS, {"kind": "K"})
    rev = _indices_for_direction(retyped_reg, "reverse", retyped._edges, ("src", "dst"), Engine.PANDAS, {"kind": "K"})
    assert fwd is not None and fwd[0] is retyped_reg.typed_adjacencies[("kind", "K", EDGE_OUT_ADJ)]
    assert rev is not None and rev[0] is retyped_reg.typed_adjacencies[("kind", "K", EDGE_IN_ADJ)]
    for direction, seed_id, expected_ids in (
        ("forward", 1, [4]),
        ("reverse", 4, [1]),
    ):
        scan = with_index_policy(retyped, "off").hop(
            nodes=pd.DataFrame({"id": [seed_id]}),
            direction=direction,
            hops=1,
            edge_match={"kind": "K"},
            return_as_wave_front=True,
            engine="pandas",
        )
        forced = with_index_policy(retyped, "force").hop(
            nodes=pd.DataFrame({"id": [seed_id]}),
            direction=direction,
            hops=1,
            edge_match={"kind": "K"},
            return_as_wave_front=True,
            engine="pandas",
        )
        assert scan._nodes["id"].tolist() == expected_ids
        assert forced._nodes["id"].tolist() == expected_ids


@pytest.mark.parametrize("engine", ["pandas", "polars", "cudf", "polars-gpu"])
@pytest.mark.parametrize("direction, expected", [("forward", [4]), ("reverse", [2])])
def test_typed_adjacency_swapped_endpoints(engine: str, direction: str, expected: list[int]) -> None:
    graph = _graph(engine)
    indexed = graph.gfql_index_edges("both", engine, type_column="type", type_values=["K"])
    swapped = indexed.bind(source="dst", destination="src")
    seed = graph._nodes.head(1)
    rebuilt = swapped.gfql_index_edges("both", engine, type_column="type", type_values=["K"])
    for candidate in (swapped, rebuilt):
        for policy in ("off", "force"):
            reached = with_index_policy(candidate, policy).hop(
                nodes=seed, hops=1, direction=direction, edge_match={"type": "K"},
                return_as_wave_front=True, engine=engine,
            )
            assert _pandas(reached._nodes)["id"].tolist() == expected
    assert not swapped.show_indexes(engine=engine)["valid"].any()
    assert rebuilt.show_indexes(engine=engine)["valid"].all()
    assert indexed.show_indexes(engine=engine)["valid"].all()


@pytest.mark.parametrize("engine", ["pandas", "polars", "cudf", "polars-gpu"])
def test_typed_adjacency_migrates_both_directions(engine: str) -> None:
    indexed = _graph(engine).gfql_index_edges("both", engine, type_column="type", type_values=["K"])
    edges = indexed._edges
    derived = edges.clone() if engine in ("polars", "polars-gpu") else edges.copy()
    registry = get_registry(indexed).rebind_edges(derived, edges)
    for kind in (EDGE_OUT_ADJ, EDGE_IN_ADJ):
        assert registry.get_typed_adjacency_valid("type", "K", kind, derived, "src", "dst", Engine(engine)) is not None
        assert registry.get_typed_adjacency_valid("type", "K", kind, derived, "dst", "src", Engine(engine)) is None


_DIRECTIONS: tuple[tuple[AdjacencyIndexKind, Literal["src", "dst"]], ...] = (
    (EDGE_OUT_ADJ, "src"),
    (EDGE_IN_ADJ, "dst"),
)


class _EdgeRecord(TypedDict):
    src: float  # NaN for the null endpoint
    dst: float
    type: str
    eid: int


def _skewed_edges(shuffle: bool) -> pd.DataFrame:
    """Hub-heavy typed edges with interleaved types, duplicates and a null endpoint."""
    src = [0] * 12 + [1, 1, 2, 2, 3, None, 4, 4, 5, 6]
    dst = list(range(10, 22)) + [0, 0, 0, 2, 9, 7, 3, 3, 1, None]
    types = (["K", "T", "X"] * 4) + ["K", "K", "T", "K", "X", "K", "T", "T", "K", "T"]
    # Duplicate endpoints: (1, 0, K) twice and (4, 3, T) twice.
    edges = pd.DataFrame({"src": src, "dst": dst, "type": types})
    edges["eid"] = [100 + i for i in range(len(edges))]
    edges = edges.sort_values(["type", "src"], kind="stable", ignore_index=True)  # grouped by type
    if shuffle:
        order = np.random.default_rng(2748).permutation(len(edges))
        edges = edges.iloc[order].reset_index(drop=True)
    # Descending, nonconsecutive labels: a label-for-position mixup cannot pass.
    edges.index = pd.Index([1000 - 7 * i for i in range(len(edges))])
    return edges


def _oracle(records: Sequence[_EdgeRecord], type_value: str, key: Literal["src", "dst"]) -> dict[float, list[int]]:
    """{key value: sorted original row positions} for live edges of one type."""
    groups: dict[float, list[int]] = {}
    for position, record in enumerate(records):
        if record["type"] != type_value or np.isnan(record["src"]) or np.isnan(record["dst"]):
            continue
        groups.setdefault(record[key], []).append(position)
    return {k: sorted(v) for k, v in groups.items()}


def _assert_csr_matches(index: AdjacencyIndex, expected: dict[float, list[int]]) -> None:
    """Check the raw CSR arrays, then compare them with the oracle in both directions."""
    keys = np.asarray(index.keys_sorted)
    offsets = np.asarray(index.group_offsets)
    positions = np.asarray(index.row_positions)
    assert keys.ndim == offsets.ndim == positions.ndim == 1
    assert offsets.dtype.kind in "iu" and positions.dtype.kind in "iu", (offsets.dtype, positions.dtype)
    assert np.all(np.diff(keys) > 0), "keys must be strictly increasing (no duplicates)"
    assert len(offsets) == len(keys) + 1
    assert offsets[0] == 0 and offsets[-1] == len(positions)
    assert np.all(np.diff(offsets) > 0), "every key owns a nonempty group"
    # Oracle -> CSR: same key set in the same order, nothing extra or missing.
    expected_keys = sorted(expected)
    np.testing.assert_array_equal(keys, np.asarray(expected_keys, dtype=keys.dtype))
    # CSR -> oracle: each group holds exactly that key's rows (ties may be in any order).
    for i, key in enumerate(expected_keys):
        assert sorted(positions[offsets[i]:offsets[i + 1]].tolist()) == expected[key], key
    assert len(positions) == sum(len(rows) for rows in expected.values())


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("shuffle", [False, True], ids=["grouped", "shuffled"])
def test_typed_csr_keeps_original_rows_on_skewed_input(engine: str, shuffle: bool) -> None:
    """Typed CSR groups must point at original edge row positions, not filtered-subset rows or labels."""
    source = _skewed_edges(shuffle)
    records: list[_EdgeRecord] = [
        {"src": float(r["src"]), "dst": float(r["dst"]), "type": str(r["type"]), "eid": int(r["eid"])}
        for r in source.to_dict("records")
    ]
    edges = source
    if engine == "polars":
        pl = pytest.importorskip("polars")
        edges = pl.from_pandas(source)
    before = _pandas(edges).copy()
    graph = graphistry.bind(node="id", source="src", destination="dst").edges(edges)

    indexed = graph.gfql_index_edges(type_column="type", type_values=["K", "T"], engine=engine)
    registry = get_registry(indexed)

    for type_value in ("K", "T"):
        for kind, key in _DIRECTIONS:
            index = registry.typed_adjacencies[("type", type_value, kind)]
            _assert_csr_matches(index, _oracle(records, type_value, key))
    # The duplicate (1, 0, K) pair keeps both distinct edge ids.
    out_k = registry.typed_adjacencies[("type", "K", EDGE_OUT_ADJ)]
    keys, offsets = np.asarray(out_k.keys_sorted), np.asarray(out_k.group_offsets)
    i = int(np.searchsorted(keys, 1.0))
    rows = np.asarray(out_k.row_positions)[offsets[i]:offsets[i + 1]]
    assert sorted(source["eid"].to_numpy()[rows].tolist()) == sorted(
        source.loc[(source["src"] == 1) & (source["type"] == "K"), "eid"]
    )
    assert sum(len(v) for v in _oracle(records, "K", "src").values()) == 8
    assert len(_oracle(records, "K", "src")[1.0]) == 2

    pd.testing.assert_frame_equal(_pandas(edges), before)
    pd.testing.assert_frame_equal(source, _skewed_edges(shuffle))


@pytest.mark.parametrize("engine", ["pandas", "polars", "cudf", "polars-gpu", "auto"])
@pytest.mark.parametrize("initial", ["forward", "reverse", "both"])
def test_typed_addition_reuses_each_valid_direction(monkeypatch, engine, initial):
    from graphistry.compute.gfql.index import api

    graph = _graph(engine)
    resolved = api.resolve_index_engine(engine, graph)
    assert resolved == (Engine.PANDAS if engine == "auto" else Engine(engine))
    calls = []
    build = api.build_adjacency_index

    def record(edges, kind, *args, **kwargs):
        calls.append(kind)
        return build(edges, kind, *args, **kwargs)

    monkeypatch.setattr(api, "build_adjacency_index", record)
    first = graph.gfql_index_edges(initial, engine)
    before = get_registry(first)
    kinds = (EDGE_OUT_ADJ, EDGE_IN_ADJ)
    assert calls == [kind for kind in kinds if before.get(kind) is not None]
    calls.clear()
    second = first.gfql_index_edges("both", engine, type_column="type", type_values=["K", "missing"])
    after = get_registry(second)
    assert calls == [kind for kind in kinds if before.get(kind) is None]
    assert get_registry(first) is before
    assert not before.typed_adjacencies
    for kind in kinds:
        if before.get(kind) is not None:
            assert after.get(kind) is before.get(kind)
        typed = after.typed_adjacencies[("type", "K", kind)]
        assert typed.other_values is after.get(kind).other_values
        assert sorted(typed.row_positions.tolist()) == [0, 1, 6]
        assert after.typed_adjacencies[("type", "missing", kind)].row_positions.size == 0
    calls.clear()
    third = second.gfql_index_edges("both", engine, type_column="type", type_values=["T"])
    assert calls == []
    for kind in kinds:
        key = ("type", "K", kind)
        assert get_registry(third).typed_adjacencies[key] is after.typed_adjacencies[key]
    calls.clear()
    third.gfql_index_edges("both", engine)
    assert calls == list(kinds)


@pytest.mark.parametrize("change", [
    {"backend": "cupy"}, {"source_ref": None}, {"edge_id_col": "old_id"},
    {"key_col": "dst"}, {"kind": EDGE_IN_ADJ}, {"engine": Engine.POLARS},
])
def test_typed_addition_rebuilds_only_incompatible_direction(change):
    from dataclasses import replace
    from graphistry.compute.gfql.index.api import set_registry

    prepared = _graph("pandas").gfql_index_edges("both", "pandas")
    before = get_registry(prepared)
    invalid = replace(before.get(EDGE_OUT_ADJ), **change)
    graph = set_registry(prepared, before.with_index(EDGE_OUT_ADJ, invalid))
    result = graph.gfql_index_edges("both", "pandas", type_column="type", type_values=["K"])
    after = get_registry(result)
    assert after.get(EDGE_OUT_ADJ) is not invalid
    assert after.get(EDGE_IN_ADJ) is before.get(EDGE_IN_ADJ)
    assert get_registry(graph).get(EDGE_OUT_ADJ) is invalid
    assert sorted(after.typed_adjacencies[("type", "K", EDGE_OUT_ADJ)].row_positions.tolist()) == [0, 1, 6]


@pytest.mark.parametrize("engine", ["polars", "polars-gpu"])
def test_typed_addition_rejects_lazy_edges_before_schema_resolution(engine):
    from graphistry.compute.gfql.index import GfqlIndexNotImplementedError

    graph = _graph("polars")
    for edges in (graph._edges.lazy(), graph._edges.lazy().select("missing")):
        lazy = graph.edges(edges, "src", "dst")
        with pytest.raises(GfqlIndexNotImplementedError, match="LazyFrame.*collect"):
            lazy.gfql_index_edges("forward", engine, type_column="type", type_values=["K"])
