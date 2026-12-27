"""General single-pass Polars execution for simple filtered and named one-hop chains."""
import importlib.util
import pandas as pd
import pytest

import graphistry
import graphistry.compute.gfql.lazy.engine.polars.chain as pchain
import graphistry.compute.gfql.lazy.engine.polars.chain_specializations.hotpaths as hot
from graphistry.compute.ast import e_forward, e_reverse, e_undirected, n
from graphistry.compute.gfql.index.api import index_trace
from graphistry.tests.compute.gfql.engagement import assert_fast_path
from graphistry.tests.gpu_lanes import POLARS_GPU_LANE

pl = pytest.importorskip("polars")

NODES = pd.DataFrame({
    "id": [0, 1, 2, 3, 4, 5, 8],
    "degree": [3, 2, 1, 0, 9, 2, 0],
})
EDGES = pd.DataFrame({
    "s": [0, 1, 1, 2, 4, 4, 0, None, 5, 5, 0, 1],
    "d": [1, 2, 3, 3, 4, 0, 10, 0, 2, 3, 1, 0],
    "payload": list(range(12)),
})


def _graph(engine):
    nodes, edges = NODES, EDGES
    if engine in ("polars", "polars-gpu"):
        if engine == "polars-gpu":
            cudf = pytest.importorskip("cudf")
            if importlib.util.find_spec("cudf_polars") is None:
                pytest.skip("cudf-polars is unavailable")
            try:
                cudf.from_pandas(NODES.iloc[:1])
            except Exception as error:
                pytest.skip(f"cuDF GPU unavailable: {error}")
        nodes, edges = pl.from_pandas(nodes), pl.from_pandas(edges)
    elif engine == "cudf":
        cudf = pytest.importorskip("cudf")
        try:
            nodes, edges = cudf.from_pandas(nodes), cudf.from_pandas(edges)
        except Exception as error:
            pytest.skip(f"cuDF GPU unavailable: {error}")
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


def _ops(direction, aliases, filters):
    node0 = {"degree": 2} if filters & 1 else None
    edge_filter = {"payload": 2} if filters & 2 else None
    node2 = {"degree": 2} if filters & 4 else None
    names = ("n", "e", "m")
    args = [
        n(node0, name=names[0] if aliases & 1 else None),
        {"forward": e_forward, "reverse": e_reverse, "undirected": e_undirected}[direction](
            edge_filter, name=names[1] if aliases & 2 else None,
        ),
        n(node2, name=names[2] if aliases & 4 else None),
    ]
    return args


def _endpoint_match_ops(direction):
    if direction == "reverse":
        start_degree, source_degree, destination_degree, target_degree = 1, 1, 2, 2
    else:
        start_degree, source_degree, destination_degree, target_degree = 2, 2, 1, 1
    edge_ctor = {"forward": e_forward, "reverse": e_reverse, "undirected": e_undirected}[direction]
    return [
        n({"degree": start_degree}, name="source"),
        edge_ctor(
            {"payload": 1}, name="rel",
            source_node_match={"degree": source_degree},
            destination_node_match={"degree": destination_degree},
        ),
        n({"degree": target_degree}, name="target"),
    ]


def _frame_rows(frame):
    if hasattr(frame, "to_pandas"):
        frame = frame.to_pandas()
    columns = tuple(sorted(frame.columns))

    def normalize(value):
        if pd.isna(value):
            return None
        return value.item() if hasattr(value, "item") else value

    rows = [tuple(normalize(row[column]) for column in columns) for _, row in frame.iterrows()]
    return columns, sorted(rows, key=repr)


def _signature(graph):
    return _frame_rows(graph._nodes), _frame_rows(graph._edges)


@pytest.mark.parametrize("direction", ["forward", "reverse", "undirected"])
@pytest.mark.parametrize("aliases", range(8), ids=[f"aliases-{i}" for i in range(8)])
@pytest.mark.parametrize("filters", range(8), ids=[f"filters-{i}" for i in range(8)])
def test_general_single_pass_matches_pandas_for_direction_alias_and_filter_matrix(direction, aliases, filters):
    ops = _ops(direction, aliases, filters)
    reference = _graph("pandas").gfql(ops, engine="pandas", index_policy="off")
    actual = hot._plain_single_hop_polars(_graph("polars"), ops)
    assert actual is not None
    assert _signature(actual) == _signature(reference)


@pytest.mark.parametrize("engine", ["pandas", "polars", "cudf", "polars-gpu"])
@pytest.mark.parametrize("direction", ["forward", "reverse", "undirected"])
@pytest.mark.parametrize("aliases,filters", [(7, 7), (0, 1), (3, 2), (4, 4)])
def test_four_engine_generalized_one_hop_parity(engine, direction, aliases, filters):
    ops = _ops(direction, aliases, filters)
    reference = _graph("pandas").gfql(ops, engine="pandas", index_policy="off")
    actual = _graph(engine).gfql(ops, engine=engine, index_policy="off")
    assert _signature(actual) == _signature(reference)


@pytest.mark.parametrize("direction", ["forward", "reverse", "undirected"])
def test_endpoint_match_filters_compose_with_node_and_edge_filters(direction):
    ops = _endpoint_match_ops(direction)
    reference = _graph("pandas").gfql(ops, engine="pandas", index_policy="off")
    actual = hot._plain_single_hop_polars(_graph("polars"), ops)
    assert actual is not None
    assert actual._edges is not None and len(actual._edges) > 0
    assert _signature(actual) == _signature(reference)


def test_node_alias_shadowing_keeps_original_property_and_sets_role_marker():
    ops = [n({"degree": 2}, name="degree"), e_undirected(name="rel"), n(name="target")]
    reference = _graph("pandas").gfql(ops, engine="pandas", index_policy="off")
    actual = hot._plain_single_hop_polars(_graph("polars"), ops)
    assert actual is not None
    assert _signature(actual) == _signature(reference)


def test_edge_alias_shadowing_declines_to_canonical_combine():
    ops = [n({"degree": 2}, name="source"), e_undirected({"payload": 2}, name="payload"), n(name="target")]
    graph = _graph("polars")
    assert hot._plain_single_hop_polars(graph, ops) is None
    actual = graph.gfql(ops, engine="polars", index_policy="off")
    reference = _graph("pandas").gfql(ops, engine="pandas", index_policy="off")
    assert _signature(actual) == _signature(reference)


@pytest.mark.route_engaged("polars-plain")
def test_polars_plain_route_dispatches_general_undirected_shape(monkeypatch):
    graph = _graph("polars")
    ops = _endpoint_match_ops("undirected")
    called = []
    responses = []
    original = pchain._plain_single_hop_polars

    def record(*args, **kwargs):
        called.append(True)
        result = original(*args, **kwargs)
        responses.append(result)
        return result

    monkeypatch.setattr(pchain, "_plain_single_hop_polars", record)
    actual = graph.gfql(ops, engine="polars", index_policy="off")
    reference = _graph("pandas").gfql(ops, engine="pandas", index_policy="off")
    assert called
    assert responses and responses[0] is not None
    assert actual._edges is not None and len(actual._edges) > 0
    assert _signature(actual) == _signature(reference)


def test_no_narrow_undirected_route_remains():
    from graphistry.tests.compute.gfql.routes.switch import ROUTES

    assert "polars-undirected-seeded" not in ROUTES
    assert not hasattr(hot, "_undirected_seeded_single_hop_polars")


def test_plain_single_hop_declines_eager_path_for_gpu_target(monkeypatch):
    from graphistry.compute.gfql import lazy
    from graphistry.compute.gfql.lazy import ExecutionTarget

    monkeypatch.setattr(lazy, "active_target", lambda: ExecutionTarget.GPU)
    assert hot._plain_single_hop_polars(_graph("polars"), _ops("forward", aliases=0, filters=0)) is None


def test_gpu_target_one_hop_uses_bounded_lazy_collect_path(monkeypatch):
    from graphistry.compute.gfql import lazy
    from graphistry.compute.gfql.lazy import ExecutionTarget

    graph = _graph("polars")
    ops = _ops("forward", aliases=7, filters=7)
    calls = []

    def collect_all(lazy_frames, *, site=None):
        calls.append(len(lazy_frames))
        return [frame.collect() for frame in lazy_frames]

    monkeypatch.setattr(lazy, "active_target", lambda: ExecutionTarget.GPU)
    monkeypatch.setattr(lazy, "collect_all", collect_all)
    monkeypatch.setattr(lazy, "collect_active", lambda lazy_frame, **kwargs: lazy_frame.collect(engine="cpu"))
    actual = pchain.chain_polars(graph, ops)
    reference = _graph("pandas").gfql(ops, engine="pandas", index_policy="off")

    assert calls
    assert _signature(actual) == _signature(reference)


def _wide_graph(engine, node_dtype="int64"):
    """200 nodes, two seeds, dangling endpoints on both sides, one seed edge only to a missing node."""
    nodes = pd.DataFrame({"id": list(range(200)), "seed": [1 if i in (0, 1, 2) else 0 for i in range(200)]})
    filler = range(150)  # edges among nodes 100-199, which no seed filter matches
    edges = pd.DataFrame({
        "s": [0, 0, 1, 2, 500, 7, 0, 1, 9] + [100 + i % 100 for i in filler],
        "d": [5, 6, 6, 400, 1, 0, 5, 199, 2] + [100 + (i * 7) % 99 for i in filler],
        "payload": list(range(9)) + [100 + i for i in filler],
    })
    if node_dtype == "str":
        nodes["id"] = nodes["id"].astype(str)
        edges[["s", "d"]] = edges[["s", "d"]].astype(str)
    if engine == "polars":
        nodes, edges = pl.from_pandas(nodes), pl.from_pandas(edges)
        if node_dtype in ("int32", "uint32"):
            nodes = nodes.with_columns(pl.col("id").cast(pl.Int32 if node_dtype == "int32" else pl.UInt32))
        if node_dtype == "float_edges":
            edges = edges.with_columns(pl.col("s", "d").cast(pl.Float64))
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


ONE_SIDE = {
    "source": lambda ctor: [n({"seed": 1}, name="a"), ctor(name="r"), n(name="b")],
    "destination": lambda ctor: [n(name="a"), ctor(name="r"), n({"seed": 1}, name="b")],
}


@pytest.mark.parametrize("node_dtype", ["int64", "int32", "uint32", "float_edges", "str"])
@pytest.mark.parametrize("side", sorted(ONE_SIDE))
@pytest.mark.parametrize("ctor", [e_forward, e_reverse], ids=["forward", "reverse"])
def test_one_constrained_endpoint_matches_pandas_with_dangling_edges(ctor, side, node_dtype):
    ops = ONE_SIDE[side](ctor)
    reference = _wide_graph("pandas", node_dtype).gfql(ops, engine="pandas", index_policy="off")
    actual = hot._plain_single_hop_polars(_wide_graph("polars", node_dtype), ops)
    assert actual is not None
    assert _signature(actual) == _signature(reference)
    payload = actual._edges["payload"].to_list()
    assert payload == sorted(payload), "edge input order is preserved"
    assert not ({"400", "500"} & {str(v) for v in actual._nodes["id"].to_list()})


def test_dangling_only_seed_edge_drops_the_seed_node():
    ops = ONE_SIDE["source"](e_forward)
    actual = hot._plain_single_hop_polars(_wide_graph("polars"), ops)
    assert actual._edges["payload"].to_list() == [0, 1, 2, 6, 7]
    assert sorted(actual._nodes["id"].to_list()) == [0, 1, 5, 6, 199]


def _matched_graph(engine, matched):
    """200 nodes, 64 edges; node 0 is the seed, with ``matched`` edges each way, one of them dangling."""
    out = [(0, 10 + i) for i in range(matched - 1)] + [(0, 500)]
    into = [(20 + i, 0) for i in range(matched - 1)] + [(500, 0)]
    rest = [(40 + i % 60, 100 + i) for i in range(64 - 2 * matched)]
    edges = pd.DataFrame(out + into + rest, columns=["s", "d"]).assign(payload=list(range(64)))
    nodes = pd.DataFrame({"id": list(range(200)), "seed": [1] + [0] * 199})
    if engine == "polars":
        nodes, edges = pl.from_pandas(nodes), pl.from_pandas(edges)
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


@pytest.mark.route_engaged("polars-open-endpoint")
@pytest.mark.parametrize("matched, whole_table", [(4, False), (5, True)], ids=["4-of-64", "5-of-64"])
@pytest.mark.parametrize("side", sorted(ONE_SIDE))
@pytest.mark.parametrize("ctor", [e_forward, e_reverse], ids=["forward", "reverse"])
def test_whole_node_table_id_set_only_when_the_filter_keeps_many_edges(ctor, side, matched, whole_table, monkeypatch):
    sizes = []
    original = hot.is_in_ids

    def record(expr, ids, *args, **kwargs):
        sizes.append(len(ids))
        return original(expr, ids, *args, **kwargs)

    monkeypatch.setattr(hot, "is_in_ids", record)
    ops = ONE_SIDE[side](ctor)
    actual = hot._plain_single_hop_polars(_matched_graph("polars", matched), ops)
    reference = _matched_graph("pandas", matched).gfql(ops, engine="pandas", index_policy="off")
    assert _signature(actual) == _signature(reference)
    assert (200 in sizes) is whole_table, sizes


@pytest.mark.route_engaged("polars-plain", "polars-open-endpoint")
@pytest.mark.parametrize("ctor", [e_forward, e_reverse])
def test_crowded_one_hop_checks_only_matching_endpoints(ctor, monkeypatch):
    nodes = pl.DataFrame({"id": [1, 1, 2, 2, 4, 5, 6] + [2] * 65529, "pos": range(65536)})
    edges = pl.DataFrame({
        "s": [1, 1, 1, 1, 1, 4], "d": [2, 70000, 2, None, 5, 6],
        "rare": [True, True, True, True, False, True], "row": range(6),
    })
    src, dst = ("s", "d") if ctor is e_forward else ("d", "s")
    graph = graphistry.nodes(nodes, "id").edges(edges, src, dst)
    sizes = []
    original = hot.is_in_ids

    def record(expr, ids, *args, **kwargs):
        sizes.append(len(ids))
        return original(expr, ids, *args, **kwargs)

    monkeypatch.setattr(hot, "is_in_ids", record)
    with index_trace() as steps:
        result = graph.gfql([n({"pos": 1}), ctor({"rare": True}), n()], engine="polars")
    assert result._edges["row"].to_list() == [0, 2]
    assert result._nodes["pos"].to_list() == [0, 2]
    assert max(sizes) <= 3, sizes  # 1, 2 and the absent 70000
    assert any(s.get("seam") == "hop_open_endpoint" and s.get("served") for s in steps)


@pytest.mark.route_engaged("polars-plain", "polars-open-endpoint")
@pytest.mark.parametrize("node_count, edge_count, hits, reason", [
    (65535, 1, 1, "too many matched edges"),
    (65536, 8192, 512, "one unfiltered endpoint"),
    (65536, 8192, 513, "small matched endpoint set"),
    (65536, 8192, 4096, "small matched endpoint set"),
    (65536, 8192, 4097, "too many matched edges"),
    (131072, 81920, 8192, "small matched endpoint set"),
])
def test_crowded_one_hop_size_boundaries(node_count, edge_count, hits, reason):
    nodes = pl.DataFrame({"id": range(node_count)})
    edges = pl.DataFrame({"s": [0] * hits + [1] * (edge_count - hits), "d": range(edge_count)})
    graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    with index_trace() as steps:
        result = graph.gfql([n({"id": 0}), e_forward(), n()], engine="polars")
    assert result._edges.equals(edges.head(hits))
    assert [s["reason"] for s in steps if s.get("seam") == "hop_open_endpoint"] == [reason]


@pytest.mark.route_engaged("polars-plain", "polars-open-endpoint")
def test_crowded_one_hop_validates_before_node_deduplication():
    # Distinct Int128 values with equal low bits can collapse in older frame.unique() versions.
    ids = pl.Series("id", [1, 1 + 2**64] + [2] * 65534, dtype=pl.Int128)
    nodes = pl.DataFrame({"id": ids, "pos": range(65536)})
    edges = pl.DataFrame({"s": ids.head(1), "d": ids.slice(1, 1)})
    graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    result = graph.gfql([n({"pos": 0}), e_forward(), n()], engine="polars")
    assert result._edges.equals(edges)


@pytest.mark.parametrize("padding", [64, 0], ids=["route", "fallback"])
@pytest.mark.parametrize("side", sorted(ONE_SIDE))
@pytest.mark.parametrize("ctor", [e_forward, e_reverse], ids=["forward", "reverse"])
def test_one_constrained_endpoint_with_null_node_ids_and_duplicate_edges(ctor, side, padding):
    nodes = pd.DataFrame({"id": [0.0, 1.0, 2.0, None, 5.0], "seed": [1, 0, 1, 1, 0]})
    edges = pd.DataFrame({"s": [0.0, 0.0, 5.0, 2.0, None, 9.0] + [5.0] * padding,  # padding matches no seed
                          "d": [5.0, 5.0, 0.0, None, 0.0, 2.0] + [5.0] * padding,
                          "payload": list(range(6 + padding))})
    ops = ONE_SIDE[side](ctor)
    reference = graphistry.nodes(nodes, "id").edges(edges, "s", "d").gfql(ops, engine="pandas", index_policy="off")
    graph = graphistry.nodes(pl.from_pandas(nodes), "id").edges(pl.from_pandas(edges), "s", "d")
    actual = hot._plain_single_hop_polars(graph, ops)
    assert actual is not None
    assert _signature(actual) == _signature(reference)


SEEDED_ONE_HOP = "MATCH (a {seed: 1})-[r1]->(b) RETURN count(DISTINCT b.id) AS n"


@pytest.mark.route_engaged("polars-plain", "polars-open-endpoint")
@pytest.mark.parametrize("query, matched, served", [
    (SEEDED_ONE_HOP, 4, True),
    ("MATCH (a)<-[r1]-(b {seed: 1}) RETURN count(DISTINCT a.id) AS n", 4, True),
    ("MATCH (a {seed: 1})-[r1]->(b {seed: 0}) RETURN count(DISTINCT b.id) AS n", 4, True),
    ("MATCH (a {seed: 1})-[r1]-(b) RETURN count(DISTINCT b.id) AS n", 2, True),
    ("MATCH (a {seed: 1})-[r1]-(b) RETURN count(DISTINCT b.id) AS n", 4, False),
    (SEEDED_ONE_HOP, 5, False),
], ids=["seeded-source", "seeded-reverse", "both-filtered", "undirected-sparse", "undirected-crowded", "weak-filter"])
def test_open_endpoint_route_is_pinned_by_explain(query, matched, served):
    assert_fast_path(_matched_graph("polars", matched), query, "hop_open_endpoint", served=served, engine="polars")
    expected = _matched_graph("pandas", matched).gfql(query, engine="pandas")._nodes
    actual = _matched_graph("polars", matched).gfql(query, engine="polars")._nodes
    assert actual["n"].to_list() == expected["n"].tolist()
    assert dict(actual.schema) == {"n": pl.Int64}


# the pandas reference needs its fast path here: the general path raises KeyError when both ends share a column
@pytest.mark.route_engaged("native-fast")
@pytest.mark.parametrize("padding", [64, 0], ids=["route", "fallback"])
@pytest.mark.parametrize("side", sorted(ONE_SIDE))
@pytest.mark.parametrize("ctor", [e_forward, e_reverse], ids=["forward", "reverse"])
def test_one_constrained_endpoint_with_source_and_destination_on_one_column(ctor, side, padding):
    nodes = pd.DataFrame({"id": [0, 1, 2], "seed": [1, 0, 0]})
    edges = pd.DataFrame({"x": [0, 1, 2, 9] + [1] * padding, "payload": list(range(4 + padding))})  # node 1 is no seed
    ops = ONE_SIDE[side](ctor)
    reference = graphistry.nodes(nodes, "id").edges(edges, "x", "x").gfql(ops, engine="pandas", index_policy="off")
    graph = graphistry.nodes(pl.from_pandas(nodes), "id").edges(pl.from_pandas(edges), "x", "x")
    actual = hot._plain_single_hop_polars(graph, ops)
    assert actual is not None
    assert _signature(actual) == _signature(reference)


@pytest.mark.parametrize("engine", ["cudf", "polars-gpu"])
@pytest.mark.parametrize("side", sorted(ONE_SIDE))
@pytest.mark.parametrize("ctor", [e_forward, e_reverse], ids=["forward", "reverse"])
def test_one_constrained_endpoint_on_gpu_engines_matches_pandas(ctor, side, engine):
    """The GPU target keeps the existing path; cuDF is unaffected by the Polars change."""
    nodes, edges = _wide_graph("pandas")._nodes, _wide_graph("pandas")._edges
    cudf = pytest.importorskip("cudf")
    if engine == "polars-gpu":
        pytest.importorskip("cudf_polars")
        graph = _wide_graph("polars")
    else:
        graph = graphistry.nodes(cudf.from_pandas(nodes), "id").edges(cudf.from_pandas(edges), "s", "d")
    ops = ONE_SIDE[side](ctor)
    reference = _wide_graph("pandas").gfql(ops, engine="pandas", index_policy="off")
    actual = graph.gfql(ops, engine=engine, index_policy="off")
    assert _signature(actual) == _signature(reference)


@pytest.mark.skipif(not POLARS_GPU_LANE, reason="requires TEST_POLARS_GPU=1 and cudf-polars")
def test_open_endpoint_route_is_not_served_under_the_gpu_target():
    with index_trace() as steps:
        _wide_graph("polars").gfql(SEEDED_ONE_HOP, engine="polars-gpu")
    assert not [s for s in steps if s.get("seam") == "hop_open_endpoint" and s.get("served")]


@pytest.mark.route_engaged("polars-plain", "polars-open-endpoint")
def test_followup_gaps123_parity_dangling_aliases():
    from graphistry.compute import e_undirected

    nodes_pd = pd.DataFrame({
        "id": [0, 1, 2, 5] + list(range(10, 80)),
        "label": ["Person", "Person", "Post", "Person"] + ["Person"] * 70,
    })
    edges_pd = pd.DataFrame({
        "s": [0, 0, 1, 0, 2, 99] + [10 + (i % 60) for i in range(80)],
        "d": [0, 5, 0, 99, 5, 0] + [11 + (i % 60) for i in range(80)],
        "kind": ["RARE", "K", "K", "RARE", "RARE", "K"] + ["COMMON"] * 80,
    })
    g_pd = graphistry.nodes(nodes_pd, "id").edges(edges_pd, "s", "d")
    g_pl = graphistry.nodes(pl.from_pandas(nodes_pd), "id").edges(pl.from_pandas(edges_pd), "s", "d")

    cases = [
        ("undir_sparse_alias", [n({"id": 0}, name="a"), e_undirected(), n(name="b")], True),
        ("selective_edge_both_open", [n(), e_forward({"kind": "RARE"}), n()], True),
        ("broad_label_dst", [n({"id": 0, "label": "Person"}), e_forward(), n({"label": "Person"})], True),
        ("broad_label_src_narrow_dst", [n({"label": "Person"}), e_forward(), n({"id": 0, "label": "Person"})], True),
        ("common_edge_both_open_declines", [n(), e_forward({"kind": "COMMON"}), n()], False),
    ]
    for name, ops, expect_served in cases:
        with index_trace() as tr:
            actual = hot._plain_single_hop_polars(g_pl, ops)
        assert actual is not None, name
        seen = [dict(s) for s in tr if dict(s).get("seam") == "hop_open_endpoint"]
        assert seen and seen[0]["served"] is expect_served, (name, seen)
        ref = g_pd.gfql(ops, engine="pandas", index_policy="off")
        assert _signature(actual) == _signature(ref), name


@pytest.mark.route_engaged("polars-plain", "polars-open-endpoint")
def test_followup_empty_graph_and_empty_edge_match_parity():
    empty_nodes_pd = pd.DataFrame({"id": pd.Series([], dtype="int64"), "label": pd.Series([], dtype="object")})
    empty_edges_pd = pd.DataFrame({
        "s": pd.Series([], dtype="int64"),
        "d": pd.Series([], dtype="int64"),
        "kind": pd.Series([], dtype="object"),
    })
    g_empty_pd = graphistry.nodes(empty_nodes_pd, "id").edges(empty_edges_pd, "s", "d")
    g_empty_pl = graphistry.nodes(pl.from_pandas(empty_nodes_pd), "id").edges(pl.from_pandas(empty_edges_pd), "s", "d")

    nonempty_nodes_pd = pd.DataFrame({"id": [0, 1, 2], "label": ["A", "A", "B"]})
    nonempty_edges_pd = pd.DataFrame({"s": [0, 1], "d": [1, 2], "kind": ["K", "K"]})
    g_ne_pd = graphistry.nodes(nonempty_nodes_pd, "id").edges(nonempty_edges_pd, "s", "d")
    g_ne_pl = graphistry.nodes(pl.from_pandas(nonempty_nodes_pd), "id").edges(pl.from_pandas(nonempty_edges_pd), "s", "d")

    ops = [n(), e_forward({"kind": "NO_MATCH"}), n()]
    for name, g_pd, g_pl in (("empty_graph", g_empty_pd, g_empty_pl), ("empty_edge_match", g_ne_pd, g_ne_pl)):
        with index_trace() as tr:
            actual = hot._plain_single_hop_polars(g_pl, ops)
        assert actual is not None, name
        seen = [dict(s) for s in tr if dict(s).get("seam") == "hop_open_endpoint"]
        assert seen and seen[0]["served"] is True, (name, seen)
        ref = g_pd.gfql(ops, engine="pandas", index_policy="off")
        assert _signature(actual) == _signature(ref), name
