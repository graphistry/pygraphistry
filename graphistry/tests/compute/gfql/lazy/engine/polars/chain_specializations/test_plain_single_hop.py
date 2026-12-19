"""General single-pass Polars execution for simple filtered and named one-hop chains."""
import importlib.util
import pandas as pd
import pytest

import graphistry
import graphistry.compute.gfql.lazy.engine.polars.chain as pchain
import graphistry.compute.gfql.lazy.engine.polars.chain_specializations.hotpaths as hot
from graphistry.compute.ast import e_forward, e_reverse, e_undirected, n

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
    monkeypatch.setattr(lazy, "collect", lambda lazy_frame, **kwargs: lazy_frame.collect(engine="cpu"))
    monkeypatch.setattr(lazy, "collect_active", lambda lazy_frame, **kwargs: lazy_frame.collect(engine="cpu"))
    actual = pchain.chain_polars(graph, ops)
    reference = _graph("pandas").gfql(ops, engine="pandas", index_policy="off")

    assert calls
    assert _signature(actual) == _signature(reference)
