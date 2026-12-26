"""``with graphistry.cugraph_reuse():`` builds a cuGraph graph once across an enrichment pipeline, and keeps nothing after.

The stand-ins and graphs are those of ``test_cugraph_prebuilt_graph``.
"""
from __future__ import annotations

import builtins
import contextvars
import gc
import sys
import threading
import weakref
from typing import Any, Callable, Iterator, List

import numpy as np
import pandas as pd
import pytest

import graphistry
from graphistry.compute.ast import call
from graphistry.plugins import cugraph as plugin
from graphistry.plugins import cugraph_reuse as reuse_module
from graphistry.plugins.cugraph_reuse import CuGraphReuse, GraphKey, active_reuse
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


def test_a_dropped_graph_is_released_when_another_takes_its_place(
    builds: List[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    made = _record_graphs(monkeypatch)
    with graphistry.cugraph_reuse():
        temporary = _graph([[3], [0]])
        temporary.compute_cugraph("betweenness_centrality")
        del temporary
        _chain(_graph(EDGES), "betweenness_centrality")
        gc.collect()
        assert made[0]() is None and made[1]() is not None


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


def test_cudf_numeric_column_pointer_path_is_exercised_without_pandas() -> None:
    class Values:
        data = type("Data", (), {"ptr": 1234})()
        strides = (8,)

    class Series:
        dtype = np.dtype("int64")
        null_count = 0
        values = Values()

        def __len__(self) -> int:
            return 2

    series: Any = Series()
    column = reuse_module._column(series)
    assert column.array is column.series.values
    assert column.address == (1234, 8)


def test_real_cudf_numeric_column_pointer_path() -> None:
    cudf = pytest.importorskip("cudf")
    column = reuse_module._column(cudf.Series([1, 2], dtype="int64"))
    assert column.address is not None
    assert column.array is not None


def test_carry_does_not_repeat_an_already_seen_memory_state(
    builds: List[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    g = _graph(EDGES)
    with graphistry.cugraph_reuse():
        g.compute_cugraph("betweenness_centrality")
        state = active_reuse()
        assert state is not None
        entry = next(iter(state._entries.values()))
        seen_count = len(entry.seen)
        topology = entry.seen[-1]
        monkeypatch.setattr(reuse_module, "_topology", lambda _: topology)
        state.carry(g, g, [])
        state.carry(g, g, [])
        assert len(entry.seen) == seen_count


def test_carry_ignores_entries_with_different_bindings() -> None:
    g = _graph(EDGES)
    state = CuGraphReuse(max_graphs=2)
    key = GraphKey(False, "Graph", True, "other-source", "d", None)
    state.graph(key, g, object)
    entry = state._entries[key]
    original = entry.seen[0]
    after = g.nodes(_Frame({"id": [10, 11, 12, 13]}), "id")
    state.carry(g, after, [])
    assert len(entry.seen) == 1 and entry.seen[0] is original


def test_cleared_reuse_is_inactive_in_a_copied_context() -> None:
    copied: contextvars.Context
    with graphistry.cugraph_reuse():
        copied = contextvars.copy_context()
        assert active_reuse() is not None
    assert copied.run(active_reuse) is None


def test_carry_declines_when_a_written_column_is_the_after_node_binding(builds: List[int]) -> None:
    before = _graph(EDGES).nodes(None)
    after = before.nodes(_Frame({"id": [0, 1, 2, 3]}), "id")
    with graphistry.cugraph_reuse():
        before.compute_cugraph("betweenness_centrality")
        state = active_reuse()
        assert state is not None
        state.carry(before, after, ["id"])
        after.compute_cugraph("betweenness_centrality")
    assert len(builds) == 2


def _more_algorithms(monkeypatch: pytest.MonkeyPatch) -> None:
    """Weak components, Louvain and a layout on the stand-in."""
    cugraph = sys.modules["cugraph"]

    def vertices(graph: Any) -> List[int]:
        return sorted(set(graph.src) | set(graph.dst) | set(graph.nodes))

    for name, column in (("connected_components", "labels"), ("louvain", "partition")):
        def labels(graph: Any, _column: str = column, **kwargs: Any) -> Any:
            return _Frame({"vertex": vertices(graph), _column: [0] * len(vertices(graph))})
        monkeypatch.setattr(cugraph, name, labels, raising=False)
    monkeypatch.setattr(cugraph, "force_atlas2", lambda graph, **kwargs: _Frame(
        {"vertex": vertices(graph), "x": [1.0] * len(vertices(graph)), "y": [2.0] * len(vertices(graph))}), raising=False)


@pytest.mark.parametrize("slots", [1, 2])
def test_pagerank_components_and_louvain_build_two_graphs(builds: List[int], monkeypatch: pytest.MonkeyPatch, slots: int) -> None:
    _more_algorithms(monkeypatch)
    g = _graph(EDGES)
    with graphistry.cugraph_reuse(max_graphs=slots):
        out = g.compute_cugraph("pagerank")
        out = out.compute_cugraph("connected_components", directed=False)
        out = out.compute_cugraph("louvain", directed=False)
    assert len(builds) == 2  # PageRank's own, and one undirected graph shared by the other two
    assert {"pagerank", "connected_components", "louvain"} <= set(out._nodes.columns)


def test_a_layout_shares_the_graph_and_passes_it_on(builds: List[int], monkeypatch: pytest.MonkeyPatch) -> None:
    _more_algorithms(monkeypatch)
    g = _graph(EDGES)
    with graphistry.cugraph_reuse():
        placed = _chain(g, "betweenness_centrality").layout_cugraph("force_atlas2")
        _chain(placed, "betweenness_centrality")
    assert len(builds) == 1


def test_calls_in_one_gfql_query_share_a_graph(builds: List[int]) -> None:
    g = _graph(EDGES)
    query = [call("compute_cugraph", {"alg": "betweenness_centrality", "out_col": name}) for name in ("a", "b")]
    with graphistry.cugraph_reuse():
        out = g.gfql(query)
    assert len(builds) == 1 and _column(out, "a") == _column(out, "b")


def test_a_cypher_call_result_fed_to_the_next_query_shares_it(builds: List[int]) -> None:
    query = "CALL graphistry.cugraph.betweenness_centrality.write()"
    with graphistry.cugraph_reuse():
        _graph(EDGES).gfql(query).gfql(query)
    assert len(builds) == 1


def test_separate_call_queries_on_one_graph_share_it(builds: List[int]) -> None:
    g = _graph(EDGES)
    query = [call("compute_cugraph", {"alg": "betweenness_centrality"})]
    with graphistry.cugraph_reuse():
        first = g.gfql(query)
        second = g.gfql(query)
    assert len(builds) == 1
    assert _column(first, "betweenness_centrality") == _column(second, "betweenness_centrality")


CYPHER = "CALL graphistry.cugraph.betweenness_centrality.write()"


@pytest.fixture
def shared_columns() -> Iterator[None]:
    """pandas copy-on-write: a derived table shares the columns it did not change, as cuDF does."""
    with pd.option_context("mode.copy_on_write", True):
        yield


@pytest.mark.parametrize("again", [
    lambda g: g.edges(g._edges.assign(score=1)).compute_cugraph("betweenness_centrality"),
    lambda g: g.nodes(g._nodes.assign(score=1)).compute_cugraph("betweenness_centrality"),
    lambda g: g.edges(g._edges.assign(score=1)).nodes(g._nodes.assign(score=1)).compute_cugraph("betweenness_centrality"),
    lambda g: g.gfql(CYPHER).gfql(CYPHER),
    lambda g: g.gfql("GRAPH { " + CYPHER + " }"),
    lambda g: g.gfql("GRAPH g1 = GRAPH { " + CYPHER + " } USE g1 " + CYPHER),
], ids=["edges-assign", "nodes-assign", "both-assign", "cypher-twice", "graph-braces", "graph-then-call"])
def test_derived_tables_and_cypher_pipelines_reuse_the_graph(
    builds: List[int], shared_columns: None, again: Callable[[Any], Any]
) -> None:
    g = _graph(EDGES)
    with graphistry.cugraph_reuse():
        first = g.compute_cugraph("betweenness_centrality")
        out = again(g)
    assert len(builds) == 1
    assert _column(out, "betweenness_centrality") == _column(first, "betweenness_centrality")


def _other_column(frame: Any, name: str) -> Any:
    return frame.assign(**{name: frame[name].iloc[::-1].to_numpy().copy()})


@pytest.mark.parametrize("change", [
    lambda g: g.edges(_other_column(g._edges, "s")),
    lambda g: g.edges(_other_column(g._edges, "d")),
    lambda g: g.edges(g._edges[g._edges["s"] == 0]),
    lambda g: g.edges(g._edges.iloc[:2]),
    lambda g: g.edges(pd.concat([g._edges, g._edges.iloc[:1]]).pipe(_Frame)),
    lambda g: g.nodes(_other_column(g._nodes, "id")),
    lambda g: g.nodes(g._nodes.iloc[:3]),
], ids=["new-source", "new-destination", "filtered", "head", "appended", "new-ids", "fewer-nodes"])
def test_another_topology_builds_again(
    builds: List[int], shared_columns: None, change: Callable[[Any], Any]
) -> None:
    g = _graph(EDGES)
    with graphistry.cugraph_reuse():
        g.compute_cugraph("betweenness_centrality")
        change(g).compute_cugraph("betweenness_centrality")
    assert len(builds) == 2


def test_a_new_weight_column_builds_again(builds: List[int], shared_columns: None) -> None:
    g = _graph(EDGES)
    g = g.edges(g._edges.assign(w=[1.0, 2.0, 3.0])).bind(edge_weight="w")
    with graphistry.cugraph_reuse():
        g.compute_cugraph("betweenness_centrality")
        g.edges(g._edges.assign(score=1)).compute_cugraph("betweenness_centrality")
        assert len(builds) == 1
        g.edges(g._edges.assign(w=[3.0, 2.0, 1.0])).compute_cugraph("betweenness_centrality")
    assert len(builds) == 2


def test_a_strided_view_is_not_the_column_it_starts_at() -> None:
    values = pd.Series([0, 1, 2, 3, 4, 5])
    head, every_other = reuse_module._column(values.iloc[:3]), reuse_module._column(values.iloc[::2])
    assert head.address is not None and every_other.address is not None
    assert head.address[0] == every_other.address[0]
    assert not head.same_memory(every_other) and not head.same_values(every_other)


def _without_address(series: Any) -> Any:
    """A column as cuDF text is: its memory cannot be compared, only its values."""
    return reuse_module.Column(series, None, None)


@pytest.mark.parametrize("copy_on_write", [True, False])
def test_columns_without_an_address_are_compared_by_value(
    builds: List[int], monkeypatch: pytest.MonkeyPatch, copy_on_write: bool
) -> None:
    monkeypatch.setattr(reuse_module, "_column", _without_address)
    with pd.option_context("mode.copy_on_write", copy_on_write):
        g = _graph(EDGES)
        with graphistry.cugraph_reuse():
            g.compute_cugraph("betweenness_centrality")
            g.edges(g._edges.assign(score=1)).compute_cugraph("betweenness_centrality")
            assert len(builds) == 1
            g.edges(_other_column(g._edges, "s")).compute_cugraph("betweenness_centrality")
            assert len(builds) == 2


@pytest.mark.parametrize("column", [reuse_module._column, _without_address], ids=["address", "no-address"])
def test_a_column_replaced_on_the_same_table_never_answers_from_the_old_graph(
    builds: List[int], monkeypatch: pytest.MonkeyPatch, column: Callable[[Any], Any]
) -> None:
    monkeypatch.setattr(reuse_module, "_column", column)
    g = _graph(EDGES)
    with graphistry.cugraph_reuse():
        g.compute_cugraph("betweenness_centrality")
        g._edges["s"] = [1, 1, 0]
        inside = _column(g.compute_cugraph("betweenness_centrality"), "betweenness_centrality")
    assert len(builds) == 2
    assert inside == _column(g.compute_cugraph("betweenness_centrality"), "betweenness_centrality")


def test_copied_columns_with_the_same_values_reuse(builds: List[int]) -> None:
    with pd.option_context("mode.copy_on_write", False):
        g = _graph(EDGES)
        with graphistry.cugraph_reuse():
            g.compute_cugraph("betweenness_centrality")
            g.edges(g._edges.copy()).nodes(g._nodes.copy()).compute_cugraph("betweenness_centrality")
    assert len(builds) == 1


def test_an_entry_remembers_a_bounded_number_of_tables(builds: List[int]) -> None:
    with graphistry.cugraph_reuse():
        _chain(_graph(EDGES), *["betweenness_centrality"] * 20)
        state = active_reuse()
        assert state is not None
        (entry,) = state._entries.values()
        assert len(builds) == 1 and len(entry.seen) <= reuse_module._REMEMBERED + 1


def test_a_nested_block_keeps_its_own_graphs_and_hands_back_the_outer_ones(
    builds: List[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    made = _record_graphs(monkeypatch)
    g = _graph(EDGES)
    with graphistry.cugraph_reuse():
        _chain(g, "betweenness_centrality")
        with graphistry.cugraph_reuse():
            _chain(g, "betweenness_centrality", "betweenness_centrality")
        gc.collect()
        assert made[0]() is not None and made[1]() is None
        _chain(g, "betweenness_centrality")
    assert len(builds) == 2


def test_an_error_in_the_block_releases_the_graphs_and_leaves_no_block(
    builds: List[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    made = _record_graphs(monkeypatch)
    g = _graph(EDGES)
    with pytest.raises(RuntimeError, match="stop"):
        with graphistry.cugraph_reuse():
            _chain(g, "betweenness_centrality")
            raise RuntimeError("stop")
    gc.collect()
    assert made[0]() is None and active_reuse() is None
    _chain(g, "betweenness_centrality")
    assert len(builds) == 2


def test_a_build_that_fails_keeps_nothing(builds: List[int], monkeypatch: pytest.MonkeyPatch) -> None:
    real = plugin.to_cugraph
    g = _graph(EDGES)

    def out_of_memory(*args: Any, **kwargs: Any) -> Any:
        raise MemoryError("out of memory")

    with graphistry.cugraph_reuse():
        monkeypatch.setattr(plugin, "to_cugraph", out_of_memory)
        with pytest.raises(MemoryError):
            _chain(g, "betweenness_centrality")
        monkeypatch.setattr(plugin, "to_cugraph", real)
        _chain(g, "betweenness_centrality", "betweenness_centrality")
    assert len(builds) == 1


@pytest.mark.parametrize("name", ["cugraph", "cudf"])
@pytest.mark.parametrize("error", [ImportError, RuntimeError, AttributeError])
def test_a_missing_or_broken_library_fails_the_same_inside_a_block(
    builds: List[int], monkeypatch: pytest.MonkeyPatch, name: str, error: Any
) -> None:
    g = _graph(EDGES)
    plain_import = builtins.__import__

    def broken(module: str, *args: Any, **kwargs: Any) -> Any:
        if module == name:
            raise error(f"broken {name} install")
        return plain_import(module, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", broken)
    with pytest.raises(error) as outside:
        g.compute_cugraph("betweenness_centrality")
    with pytest.raises(error) as inside:
        with graphistry.cugraph_reuse():
            g.compute_cugraph("betweenness_centrality")

    assert str(inside.value) == str(outside.value) == f"broken {name} install"
    assert active_reuse() is None and builds == []


def test_a_table_the_library_reordered_while_adding_a_result_still_reuses(builds: List[int]) -> None:
    g = _graph(EDGES)
    with graphistry.cugraph_reuse():
        g.compute_cugraph("betweenness_centrality")
        reordered = g.nodes(g._nodes.iloc[::-1].assign(x=1))
        state = active_reuse()
        assert state is not None
        state.carry(g, reordered, ["x"])
        reordered.compute_cugraph("betweenness_centrality")
    assert len(builds) == 1


def test_a_miss_compares_values_with_two_remembered_sets_at_most(
    builds: List[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    compared: List[int] = []
    real = reuse_module.Column.same_values

    def counted(known: Any, wanted: Any) -> bool:
        compared.append(1)
        return real(known, wanted)

    g = _graph(EDGES)
    with graphistry.cugraph_reuse():
        _chain(g, *["betweenness_centrality"] * 12)
        monkeypatch.setattr(reuse_module.Column, "same_values", counted)
        g.edges(_other_column(g._edges, "d")).compute_cugraph("betweenness_centrality")
    assert len(builds) == 2
    assert 0 < len(compared) <= 2 * 3  # source, destination and node id, against two sets


def test_a_copy_of_a_table_the_library_reordered_still_reuses(builds: List[int]) -> None:
    g = _graph(EDGES)
    with graphistry.cugraph_reuse():
        g.compute_cugraph("betweenness_centrality")
        reordered = g.nodes(g._nodes.iloc[::-1].assign(x=1))
        state = active_reuse()
        assert state is not None
        state.carry(g, reordered, ["x"])
        reordered.nodes(reordered._nodes.copy()).compute_cugraph("betweenness_centrality")
    assert len(builds) == 1
