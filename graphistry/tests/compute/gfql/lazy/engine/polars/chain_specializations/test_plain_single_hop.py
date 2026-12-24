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
    edges = pd.DataFrame({
        "s": [0, 0, 1, 2, 500, 7, 0, 1, 9],
        "d": [5, 6, 6, 400, 1, 0, 5, 199, 2],
        "payload": list(range(9)),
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


@pytest.mark.route_engaged("polars-open-endpoint")
@pytest.mark.parametrize("side", sorted(ONE_SIDE))
def test_unconstrained_endpoint_never_builds_a_whole_node_table_id_set(side, monkeypatch):
    sizes = []
    original = hot.is_in_ids

    def record(expr, ids, *args, **kwargs):
        sizes.append(len(ids))
        return original(expr, ids, *args, **kwargs)

    monkeypatch.setattr(hot, "is_in_ids", record)
    assert hot._plain_single_hop_polars(_wide_graph("polars"), ONE_SIDE[side](e_forward)) is not None
    assert sizes and max(sizes) < 20, sizes


@pytest.mark.parametrize("side", sorted(ONE_SIDE))
@pytest.mark.parametrize("ctor", [e_forward, e_reverse], ids=["forward", "reverse"])
def test_one_constrained_endpoint_with_null_node_ids_and_duplicate_edges(ctor, side, monkeypatch):
    monkeypatch.setattr(hot, "OPEN_ENDPOINT_MAX_BOUND_SHARE", 1.0)  # tiny graph: keep the route on
    nodes = pd.DataFrame({"id": [0.0, 1.0, 2.0, None, 5.0], "seed": [1, 0, 1, 1, 0]})
    edges = pd.DataFrame({"s": [0.0, 0.0, 5.0, 2.0, None, 9.0], "d": [5.0, 5.0, 0.0, None, 0.0, 2.0],
                          "payload": list(range(6))})
    ops = ONE_SIDE[side](ctor)
    reference = graphistry.nodes(nodes, "id").edges(edges, "s", "d").gfql(ops, engine="pandas", index_policy="off")
    graph = graphistry.nodes(pl.from_pandas(nodes), "id").edges(pl.from_pandas(edges), "s", "d")
    actual = hot._plain_single_hop_polars(graph, ops)
    assert actual is not None
    assert _signature(actual) == _signature(reference)


SEEDED_ONE_HOP = "MATCH (a {seed: 1})-[r1]->(b) RETURN count(DISTINCT b.id) AS n"


@pytest.mark.route_engaged("polars-plain", "polars-open-endpoint")
@pytest.mark.parametrize("query, served", [
    (SEEDED_ONE_HOP, True),
    ("MATCH (a)<-[r1]-(b {seed: 1}) RETURN count(DISTINCT a.id) AS n", True),
    ("MATCH (a {seed: 1})-[r1]->(b {seed: 0}) RETURN count(DISTINCT b.id) AS n", False),
    ("MATCH (a {seed: 1})-[r1]-(b) RETURN count(DISTINCT b.id) AS n", False),
], ids=["seeded-source", "seeded-reverse", "both-filtered", "undirected"])
def test_open_endpoint_route_is_pinned_by_explain(query, served):
    assert_fast_path(_wide_graph("polars"), query, "hop_open_endpoint", served=served, engine="polars")
    expected = _wide_graph("pandas").gfql(query, engine="pandas")._nodes
    actual = _wide_graph("polars").gfql(query, engine="polars")._nodes
    assert actual["n"].to_list() == expected["n"].tolist()
    assert dict(actual.schema) == {"n": pl.Int64}


@pytest.mark.parametrize("seeds, served", [
    pytest.param(4, True, id="at-the-cap", marks=pytest.mark.route_engaged("polars-plain", "polars-open-endpoint")),
    pytest.param(5, False, id="above-the-cap", marks=pytest.mark.route_engaged("polars-plain")),
])
@pytest.mark.parametrize("side", sorted(ONE_SIDE))
def test_open_endpoint_route_needs_a_selective_endpoint(side, seeds, served):
    """200 nodes, so the 2% cap is 4 nodes: a weaker filter keeps the two-set path."""
    def graph(engine):
        base = _wide_graph("pandas")
        nodes = base._nodes.assign(seed=[1 if i < seeds else 0 for i in range(len(base._nodes))])
        edges = base._edges
        if engine == "polars":
            nodes, edges = pl.from_pandas(nodes), pl.from_pandas(edges)
        return graphistry.nodes(nodes, "id").edges(edges, "s", "d")

    query = {"source": "MATCH (a {seed: 1})-[r1]->(b) RETURN count(DISTINCT b.id) AS n",
             "destination": "MATCH (a)-[r1]->(b {seed: 1}) RETURN count(DISTINCT a.id) AS n"}[side]
    assert_fast_path(graph("polars"), query, "hop_open_endpoint", served=served, engine="polars")
    ops = ONE_SIDE[side](e_forward)
    reference = graph("pandas").gfql(ops, engine="pandas", index_policy="off")
    assert _signature(hot._plain_single_hop_polars(graph("polars"), ops)) == _signature(reference)


# the pandas reference needs its fast path here: the general path raises KeyError when both ends share a column
@pytest.mark.route_engaged("native-fast")
@pytest.mark.parametrize("side", sorted(ONE_SIDE))
@pytest.mark.parametrize("ctor", [e_forward, e_reverse], ids=["forward", "reverse"])
def test_one_constrained_endpoint_with_source_and_destination_on_one_column(ctor, side, monkeypatch):
    monkeypatch.setattr(hot, "OPEN_ENDPOINT_MAX_BOUND_SHARE", 1.0)  # tiny graph: keep the route on
    nodes = pd.DataFrame({"id": [0, 1, 2], "seed": [1, 0, 0]})
    edges = pd.DataFrame({"x": [0, 1, 2, 9], "payload": [1, 2, 3, 4]})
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
