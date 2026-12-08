"""Held correctness cases for NetworKit ID mapping and self-loop parity."""

import faulthandler
import os
import sys
import threading
from importlib.metadata import PackageNotFoundError, version as package_version

import pandas as pd
import pytest


def _emit_networkit_hang_guard(request: pytest.FixtureRequest) -> None:
    capmanager = request.config.pluginmanager.get_plugin("capturemanager")
    if capmanager is not None:
        capmanager.suspend_global_capture(in_=False)
    stderr = sys.__stderr__ or sys.stderr
    stderr.write(f"\n[HANG-GUARD] {request.node.nodeid}\n")
    stderr.flush()
    faulthandler.dump_traceback(file=sys.__stderr__ or sys.stderr, all_threads=True)
    (sys.__stderr__ or sys.stderr).flush()
    os._exit(1)


@pytest.fixture(autouse=True)
def _single_thread_networkit(request: pytest.FixtureRequest):
    try:
        import networkit as nk
    except ImportError:
        yield
        return
    if not hasattr(nk, "getMaxNumberOfThreads") or not hasattr(nk, "setNumberOfThreads"):
        yield
        return
    previous_threads = nk.getMaxNumberOfThreads()
    nk.setNumberOfThreads(1)
    hang_guard = threading.Timer(55, _emit_networkit_hang_guard, args=(request,))
    hang_guard.daemon = True
    hang_guard.start()
    faulthandler.dump_traceback_later(60, file=sys.__stderr__ or sys.stderr, exit=True)
    try:
        yield
    finally:
        hang_guard.cancel()
        faulthandler.cancel_dump_traceback_later()
        nk.setNumberOfThreads(previous_threads)


def _require_networkit() -> None:
    """Skip native cases when the optional distribution is not installed."""
    try:
        package_version("networkit")
    except PackageNotFoundError:
        pytest.skip("optional dependency 'networkit' is not installed")


@pytest.mark.parametrize(
    "algorithm",
    ["pagerank", "betweenness", "louvain", "triangles", "connected_components", "degree_centrality"],
)
def test_networkit_noncontiguous_integer_ids_are_preserved(algorithm):
    _require_networkit()
    import graphistry

    nodes = pd.DataFrame({"id": [10, 30, 90, 150]})
    edges = pd.DataFrame({"src": [10, 30], "dst": [30, 90]})
    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    result = graph.compute_networkit(algorithm, directed=False)
    assert result._nodes["id"].tolist() == [10, 30, 90, 150]
    assert len(result._nodes[algorithm]) == len(nodes)


@pytest.mark.parametrize("directed", [False, True])
def test_networkit_betweenness_self_loop_matches_igraph(directed):
    _require_networkit()
    pytest.importorskip("igraph")
    import graphistry

    nodes = pd.DataFrame({"id": ["a", "b", "c", "isolated"]})
    edges = pd.DataFrame({"src": ["a", "a", "b"], "dst": ["a", "b", "c"]})
    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    actual = graph.compute_networkit("betweenness", directed=directed)._nodes.set_index("id")["betweenness"]
    expected = graph.compute_igraph("betweenness", directed=directed)._nodes.set_index("id")["betweenness"]
    pd.testing.assert_series_equal(actual.sort_index(), expected.sort_index(), check_names=False, atol=1e-8, rtol=1e-6)


def test_networkit_connected_components_preserves_isolates():
    _require_networkit()
    import graphistry

    nodes = pd.DataFrame({"id": [10, 30, 90, 150]})
    edges = pd.DataFrame({"src": [10, 30], "dst": [30, 90]})
    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    result = graph.compute_networkit("connected_components")
    groups = result._nodes.groupby("connected_components")["id"].agg(set)
    assert {frozenset(group) for group in groups} == {
        frozenset({10, 30, 90}),
        frozenset({150}),
    }


def test_networkit_degree_centrality_matches_normalized_degrees():
    _require_networkit()
    import graphistry

    nodes = pd.DataFrame({"id": [10, 30, 90, 150]})
    edges = pd.DataFrame({"src": [10, 30], "dst": [30, 90]})
    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    result = graph.compute_networkit(
        "degree_centrality", directed=False, params={"normalized": True}
    )
    scores = result._nodes.set_index("id")["degree_centrality"]
    assert scores.to_dict() == pytest.approx({10: 0.25, 30: 0.5, 90: 0.25, 150: 0.0})


def test_networkit_connected_components_rejects_directed_graph():
    _require_networkit()
    import graphistry

    graph = graphistry.edges(pd.DataFrame({"src": [1], "dst": [2]}), "src", "dst")
    with pytest.raises(ValueError, match="directed=False"):
        graph.compute_networkit("connected_components", directed=True)


def test_networkit_degree_centrality_uses_unique_neighbors_and_ignores_self_loops():
    _require_networkit()
    import graphistry

    nodes = pd.DataFrame({"id": [10, 30, 90]})
    edges = pd.DataFrame({"src": [10, 10, 10], "dst": [30, 30, 10]})
    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    result = graph.compute_networkit(
        "degree_centrality", directed=False, params={"normalized": True}
    )
    scores = result._nodes.set_index("id")["degree_centrality"]
    assert scores.to_dict() == pytest.approx({10: 1 / 3, 30: 1 / 3, 90: 0.0})


def test_networkit_pagerank_rejects_nan_weight_on_algorithm_route():
    _require_networkit()
    import graphistry

    edges = pd.DataFrame({"src": [10], "dst": [30], "weight": [float("nan")]})
    graph = graphistry.edges(edges, "src", "dst")
    with pytest.raises(ValueError, match="finite.*non-negative"):
        graph.compute_networkit("pagerank", weights="weight")


@pytest.mark.parametrize("algorithm", ["pagerank", "betweenness", "louvain"])
@pytest.mark.parametrize("bad_weight", [float("nan"), float("inf")])
def test_networkit_algorithms_reject_nonfinite_weight(algorithm, bad_weight):
    _require_networkit()
    import graphistry

    edges = pd.DataFrame({"src": [10], "dst": [30], "weight": [bad_weight]})
    graph = graphistry.edges(edges, "src", "dst")
    with pytest.raises(ValueError, match="finite.*non-negative"):
        graph.compute_networkit(algorithm, weights="weight")


@pytest.mark.parametrize("shape", ["self-loop", "duplicate-edge"])
def test_networkit_louvain_edge_shapes_return_partition(shape):
    _require_networkit()
    import graphistry

    ids = [10, 30, 90]
    if shape == "self-loop":
        pairs = [(10, 10), (10, 30), (30, 90)]
    else:
        pairs = [(10, 30), (10, 30), (30, 90)]
    edges = pd.DataFrame(pairs, columns=["src", "dst"])
    graph = graphistry.nodes(pd.DataFrame({"id": ids}), "id").edges(edges, "src", "dst")
    result = graph.compute_networkit("louvain", directed=False)
    assert result._nodes["id"].tolist() == ids
    assert len(result._nodes["louvain"]) == len(ids)
    assert (result._nodes["louvain"] >= 0).all()
