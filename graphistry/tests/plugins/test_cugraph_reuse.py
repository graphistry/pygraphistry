"""``with graphistry.cugraph_reuse():`` builds a cuGraph graph once across an enrichment pipeline, and keeps nothing after.

The stand-ins and graphs are those of ``test_cugraph_prebuilt_graph``.
"""
from __future__ import annotations

import gc
import sys
import threading
import weakref
from typing import Any, List

import pytest

import graphistry
from graphistry.plugins import cugraph as plugin
from graphistry.tests.plugins import test_cugraph_prebuilt_graph as stand_in
from graphistry.tests.plugins.test_cugraph_prebuilt_graph import EDGES, _Frame, _column, _graph

builds = stand_in.builds  # the fixture


def _chain(g: Any, *algorithms: str) -> Any:
    for index, algorithm in enumerate(algorithms):
        g = g.compute_cugraph(algorithm, out_col=f"c{index}")
    return g


def test_node_and_edge_algorithms_share_one_build_and_answer_as_without(builds: List[int]) -> None:
    g = _graph(EDGES)
    plain = _chain(g, "betweenness_centrality", "jaccard", "betweenness_centrality")
    assert len(builds) == 3

    builds.clear()
    with graphistry.cugraph_reuse():
        shared = _chain(g, "betweenness_centrality", "jaccard", "betweenness_centrality")

    assert builds == [3]
    assert _column(shared, "c0") == _column(plain, "c0") and _column(shared, "c2") == _column(plain, "c2")
    assert shared._edges["c1"].tolist() == plain._edges["c1"].tolist()


def test_a_second_pipeline_on_the_same_graph_hits_too(builds: List[int]) -> None:
    g = _graph(EDGES)
    with graphistry.cugraph_reuse():
        first = _chain(g, "betweenness_centrality")
        _chain(g, "betweenness_centrality")
        _chain(first, "betweenness_centrality")
    assert builds == [3]


@pytest.mark.parametrize("slots, expected", [(1, 3), (2, 2)])
def test_pagerank_has_its_own_graph_and_needs_its_own_slot(builds: List[int], slots: int, expected: int) -> None:
    g = _graph(EDGES)
    plain = _chain(g, "pagerank", "betweenness_centrality", "pagerank")
    builds.clear()

    with graphistry.cugraph_reuse(max_graphs=slots):
        shared = _chain(g, "pagerank", "betweenness_centrality", "pagerank")

    assert len(builds) == expected
    assert all(_column(shared, c) == _column(plain, c) for c in ("c0", "c1", "c2"))


@pytest.mark.parametrize("change", [
    lambda g: g.edges(_Frame({"s": [3, 3], "d": [0, 1]}), "s", "d"),
    lambda g: g.edges(g._edges.copy(), "s", "d"),
    lambda g: g.nodes(g._nodes.copy(), "id"),
    lambda g: g.bind(source="d", destination="s"),
])
def test_new_frames_or_bindings_build_again(builds: List[int], change: Any) -> None:
    with graphistry.cugraph_reuse(max_graphs=2):
        out = _chain(_graph(EDGES), "betweenness_centrality")
        _chain(change(out), "betweenness_centrality")
    assert len(builds) == 2


def test_binding_a_weight_on_the_same_frames_builds_again(builds: List[int]) -> None:
    g = _graph(EDGES)
    g = g.edges(g._edges.assign(w=1.0), "s", "d")
    with graphistry.cugraph_reuse(max_graphs=2):
        out = _chain(g, "betweenness_centrality")
        _chain(out.bind(edge_weight="w"), "betweenness_centrality")
        _chain(out, "betweenness_centrality")  # without the weight the first graph still stands
    assert len(builds) == 2


def test_direction_is_part_of_the_key(builds: List[int]) -> None:
    g = _graph(EDGES)
    with graphistry.cugraph_reuse():
        g.compute_cugraph("betweenness_centrality")
        g.compute_cugraph("betweenness_centrality", directed=False)
    assert len(builds) == 2


def test_an_output_that_overwrites_a_bound_column_is_not_carried(builds: List[int]) -> None:
    g = _graph(EDGES)
    g = g.edges(g._edges.assign(w=1.0), "s", "d").bind(edge_weight="w")
    with graphistry.cugraph_reuse():
        overwritten = g.compute_cugraph("jaccard", out_col="w")
        g.compute_cugraph("betweenness_centrality")  # the frames it was built from still hit
        assert len(builds) == 1
        overwritten.compute_cugraph("betweenness_centrality")
    assert len(builds) == 2


def test_an_edge_result_that_multiplies_rows_is_not_carried(builds: List[int], monkeypatch: pytest.MonkeyPatch) -> None:
    twice = lambda graph, **kw: _Frame(  # noqa: E731
        {"source": graph.src * 2, "destination": graph.dst * 2, "jaccard_coeff": [0.5] * 2 * len(graph.src)})
    monkeypatch.setattr(sys.modules["cugraph"], "jaccard", twice)
    with graphistry.cugraph_reuse():
        out = _graph(EDGES).compute_cugraph("jaccard")
        assert len(out._edges) == 6
        out.compute_cugraph("betweenness_centrality")
    assert len(builds) == 2


def test_a_graph_passed_in_is_not_kept(builds: List[int]) -> None:
    g = _graph(EDGES)
    other = _graph([[3, 3, 3], [0, 1, 2]]).to_cugraph()
    builds.clear()
    with graphistry.cugraph_reuse():
        g.compute_cugraph("betweenness_centrality", G=other)
        out = g.compute_cugraph("betweenness_centrality")
    assert len(builds) == 1 and _column(out, "betweenness_centrality") == [2.0, 1.0, 0.0, 0.0]


def _record_graphs(monkeypatch: pytest.MonkeyPatch) -> List[Any]:
    made: List[Any] = []
    for name in ("to_cugraph", "to_cugraph_arc_graph"):
        def recording(*args: Any, _build: Any = plugin.__dict__[name], **kwargs: Any) -> Any:
            graph = _build(*args, **kwargs)
            made.append(weakref.ref(graph))
            return graph
        monkeypatch.setattr(plugin, name, recording)
    return made


def test_the_end_of_the_block_releases_the_graph(builds: List[int], monkeypatch: pytest.MonkeyPatch) -> None:
    made = _record_graphs(monkeypatch)
    g = _graph(EDGES)
    with graphistry.cugraph_reuse():
        out = _chain(g, "betweenness_centrality")
        gc.collect()
        assert made[0]() is not None
    gc.collect()
    assert made[0]() is None and out is not None


def test_a_graph_whose_frames_are_gone_is_released_before_the_end(builds: List[int], monkeypatch: pytest.MonkeyPatch) -> None:
    made = _record_graphs(monkeypatch)
    with graphistry.cugraph_reuse(max_graphs=2):
        temporary = _graph([[3], [0]])
        temporary.compute_cugraph("pagerank")
        del temporary
        gc.collect()
        _chain(_graph(EDGES), "betweenness_centrality")
        gc.collect()
        assert made[0]() is None


def test_another_thread_has_no_block(builds: List[int]) -> None:
    g = _graph(EDGES)
    with graphistry.cugraph_reuse():
        g.compute_cugraph("betweenness_centrality")
        worker = threading.Thread(target=lambda: g.compute_cugraph("betweenness_centrality"))
        worker.start()
        worker.join()
        g.compute_cugraph("betweenness_centrality")
    assert len(builds) == 2


def test_outside_a_block_every_call_builds(builds: List[int]) -> None:
    g = _graph(EDGES)
    with graphistry.cugraph_reuse():
        out = _chain(g, "betweenness_centrality")
    _chain(out, "betweenness_centrality", "betweenness_centrality")
    assert len(builds) == 3


def test_a_block_that_keeps_nothing_is_refused() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        with graphistry.cugraph_reuse(max_graphs=0):
            pass
