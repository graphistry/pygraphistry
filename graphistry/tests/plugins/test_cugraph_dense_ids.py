"""``renumber=False`` only where cuGraph may take the node ids as they are, with the same answers.

Stand-in cuDF and cuGraph. The stand-in models what the device probe showed: without renumbering every integer from 0 to
the largest id is a vertex, and one on no edge reads as unreached where the default path leaves it null.
"""
from __future__ import annotations

import sys
import types
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest

import graphistry
from graphistry.plugins import cugraph as CG

UNREACHED = 2**31 - 1


class _Series(pd.Series):
    __module__ = "cudf"

    @property
    def _constructor(self):  # type: ignore[override]
        return _Series

    @property
    def _constructor_expanddim(self):  # type: ignore[override]
        return _Frame


class _Frame(pd.DataFrame):
    __module__ = "cudf"

    @property
    def _constructor(self):  # type: ignore[override]
        return _Frame

    @property
    def _constructor_sliced(self):  # type: ignore[override]
        return _Series


@pytest.fixture
def loads(monkeypatch: pytest.MonkeyPatch) -> List[bool]:
    """Install the stand-ins and drop the size floor; one entry per graph load: whether cuGraph renumbered."""
    made: List[bool] = []
    cudf = types.ModuleType("cudf")
    cudf.Series = _Series  # type: ignore[attr-defined]
    cudf.DataFrame = _Frame  # type: ignore[attr-defined]
    cudf.from_pandas = lambda frame, **kwargs: _Frame(frame)  # type: ignore[attr-defined]

    def concat(objs: Any, **kwargs: Any) -> Any:
        joined = pd.concat(objs, **kwargs)
        return _Frame(joined) if isinstance(joined, pd.DataFrame) else _Series(joined)

    cudf.concat = concat  # type: ignore[attr-defined]
    cudf.__version__ = "25.02.02"
    api = types.ModuleType("cudf.api")
    api_types = types.ModuleType("cudf.api.types")
    api_types.is_numeric_dtype = lambda series: bool(pd.api.types.is_numeric_dtype(series.dtype))  # type: ignore[attr-defined]
    cudf.api = api  # type: ignore[attr-defined]
    api.types = api_types  # type: ignore[attr-defined]

    class Graph:
        def __init__(self, directed: bool = True) -> None:
            self.directed, self.added, self.renumber = directed, [], True

        def from_cudf_edgelist(self, frame: Any, source: str, destination: str, renumber: bool = True, **kwargs: Any) -> None:
            self.edges = list(zip(frame[source].tolist(), frame[destination].tolist()))
            self.renumber = renumber
            made.append(renumber)

        def add_nodes_from(self, values: Any) -> None:
            self.added = values.tolist()

        def vertices(self) -> List[int]:
            on_edge = {v for edge in self.edges for v in edge}
            return sorted(on_edge) if self.renumber else list(range(max(on_edge | set(self.added)) + 1))

        def is_multi_gpu(self) -> bool:
            return False

    def search(graph: Graph, start: int) -> Any:
        steps = graph.edges if graph.directed else graph.edges + [(b, a) for a, b in graph.edges]
        if start not in graph.vertices():
            raise ValueError("A provided vertex was not valid")
        distance: Dict[int, int] = {start: 0}
        before: Dict[int, int] = {}
        frontier = [start]
        for here in frontier:
            for a, b in steps:
                if a == here and b not in distance:
                    distance[b], before[b] = distance[here] + 1, here
                    frontier.append(b)
        vertices = graph.vertices()[::-1]  # no order is promised: nothing may rely on one
        return _Frame({"vertex": np.asarray(vertices, dtype=np.int64),
                       "distance": [distance.get(v, UNREACHED) for v in vertices],
                       "predecessor": [before.get(v, -1) for v in vertices]})

    def components(graph: Graph, **kwargs: Any) -> Any:
        parent = {v: v for v in graph.vertices()}

        def root(v: int) -> int:
            while parent[v] != v:
                v = parent[v]
            return v

        for a, b in graph.edges:
            parent[root(a)] = root(b)
        vertices = graph.vertices()
        return _Frame({"vertex": np.asarray(vertices, dtype=np.int64), "labels": [root(v) for v in vertices]})

    cugraph = types.ModuleType("cugraph")
    cugraph.Graph = Graph  # type: ignore[attr-defined]
    cugraph.bfs = lambda graph, start=None, **kwargs: search(graph, start)  # type: ignore[attr-defined]
    cugraph.sssp = lambda graph, source=None, **kwargs: search(graph, source)  # type: ignore[attr-defined]
    cugraph.connected_components = components  # type: ignore[attr-defined]
    cugraph.pagerank = lambda graph, **kwargs: _Frame(  # type: ignore[attr-defined]
        {"vertex": graph.vertices(), "pagerank": [1.0] * len(graph.vertices())})

    for name, module in (("cudf", cudf), ("cudf.api", api), ("cudf.api.types", api_types), ("cugraph", cugraph)):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(CG, "_DENSE_ID_MIN_EDGES", 1)
    return made


# 0 -> 1 -> 2 -> 0, 4 -> 5; 3 and 6 are on no edge (one inside the ids, one the largest)
NODES, SOURCES, DESTINATIONS = [0, 1, 2, 3, 4, 5, 6], [0, 1, 2, 4], [1, 2, 0, 5]


def _graph(node_ids: Any = NODES, src: Any = SOURCES, dst: Any = DESTINATIONS, dtype: Any = np.int64) -> Any:
    edges = _Frame({"s": np.asarray(src, dtype=dtype), "d": np.asarray(dst, dtype=dtype)})
    nodes = _Frame({"id": np.asarray(node_ids, dtype=dtype)})
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


def _values(g: Any, column: str) -> List[Any]:
    frame = pd.DataFrame(g._nodes).sort_values("id")
    return [None if pd.isna(v) else int(v) for v in frame[column]]


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_dense_ids_skip_renumbering_and_answer_as_before(loads: List[bool], dtype: Any) -> None:
    before = _graph(dtype=dtype).compute_cugraph("bfs", params={"start": 0}, renumber=True)
    after = _graph(dtype=dtype).compute_cugraph("bfs", params={"start": 0})

    assert loads == [True, False]
    assert _values(after, "bfs") == _values(before, "bfs") == [0, 1, 2, None, UNREACHED, UNREACHED, None]
    assert _values(after, "predecessor") == _values(before, "predecessor")
    assert len(after._nodes) == len(NODES)


@pytest.mark.parametrize("graph, start", [
    (_graph, 3),  # on no edge
    (_graph, 4),  # source-only: keep renumbering for cuGraph 25.02
    (_graph, 5),  # destination-only: the same
    (_graph, 99),  # no vertex
    (_graph, -1),
    (_graph, 2**40),  # past the edge columns' type
    (lambda: _graph(node_ids=[0, 1, 2, 4, 5], src=[0, 1, 2, 4], dst=[1, 2, 0, 5]), 3),  # a gap inside the ids
    (_graph, "0"),
    (_graph, True),
    (_graph, [0, 1]),
])
def test_a_start_that_is_not_on_an_edge_keeps_renumbering(loads: List[bool], graph: Any, start: Any) -> None:
    try:
        graph().compute_cugraph("bfs", params={"start": start})
    except Exception:  # noqa: BLE001  -- the default path's own refusal
        pass

    assert loads and all(loads)


@pytest.mark.parametrize("change", [
    {"node_ids": [0, 1, 2, 3, 4, 5, 6, 9]},  # eight nodes, so the largest id is past 1.1 times their number
    {"node_ids": [-1, 0, 1, 2, 4, 5]},
    {"dtype": np.int16},
    {"dtype": np.uint64},
])
def test_ids_that_are_not_dense_int32_or_int64_keep_renumbering(loads: List[bool], change: Any) -> None:
    _graph(**change).compute_cugraph("bfs", params={"start": 0})

    assert loads == [True]


def test_below_the_size_floor_nothing_changes(loads: List[bool], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(CG, "_DENSE_ID_MIN_EDGES", 5)
    _graph().compute_cugraph("bfs", params={"start": 0})

    assert loads == [True]


def test_a_broken_cudf_import_keeps_the_renumbered_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "cudf", None)

    assert CG._dense_ids_allow_no_renumber(_graph(), "bfs", "Graph", {"start": 0}, None) is None


def test_no_node_table_and_a_callers_graph_are_left_alone(loads: List[bool]) -> None:
    g = _graph()
    graphistry.edges(g._edges, "s", "d").compute_cugraph("bfs", params={"start": 0})
    mine = g.to_cugraph()
    g.compute_cugraph("bfs", params={"start": 0}, G=mine)

    assert loads == [True, True]


def test_pagerank_never_skips_renumbering(loads: List[bool]) -> None:
    _graph().compute_cugraph("pagerank", renumber=False)

    assert loads == [True]


@pytest.mark.parametrize("renumber", [None, False])
def test_sssp_keeps_renumbering(loads: List[bool], renumber: Any) -> None:
    """SSSP is not opted in: its benefit depends on the degree distribution, which is not checked."""
    _graph().compute_cugraph("sssp", params={"source": 0}, renumber=renumber)

    assert loads == [True]


def test_the_size_floor_is_ten_million_edges() -> None:
    assert CG._DENSE_ID_MIN_EDGES == 10_000_000



@pytest.mark.parametrize("column", ["s", "d"])
def test_an_edge_column_with_nulls_keeps_renumbering(loads: List[bool], monkeypatch: pytest.MonkeyPatch, column: str) -> None:
    monkeypatch.setattr(_Series, "isnull", lambda series: pd.Series([series.name == column]), raising=False)
    _graph().compute_cugraph("bfs", params={"start": 0})

    assert loads == [True]


def test_the_restore_uses_no_cupy(loads: List[bool], monkeypatch: pytest.MonkeyPatch) -> None:
    """A CuPy kernel is compiled at first use; the path must not depend on one."""
    monkeypatch.setitem(sys.modules, "cupy", None)
    out = _graph().compute_cugraph("bfs", params={"start": 0})

    assert loads == [False]
    assert _values(out, "bfs") == [0, 1, 2, None, UNREACHED, UNREACHED, None]


def test_no_unconnected_vertex_leaves_the_solver_columns_untouched(loads: List[bool]) -> None:
    out = _graph(node_ids=[0, 1, 2, 3], src=[0, 1, 2, 0], dst=[1, 2, 3, 0]).compute_cugraph("bfs", params={"start": 0})

    assert loads == [False]
    assert _values(out, "bfs") == [0, 1, 2, 3]
    assert out._nodes["bfs"].dtype.kind == "i" and out._nodes["predecessor"].dtype.kind == "i"


def test_a_bipartite_graph_keeps_renumbering(loads: List[bool], monkeypatch: pytest.MonkeyPatch) -> None:
    cugraph = sys.modules["cugraph"]
    monkeypatch.setattr(cugraph, "BiPartiteGraph", cugraph.Graph, raising=False)
    _graph().compute_cugraph("bfs", params={"start": 0}, kind="BiPartiteGraph")

    assert loads == [True]


def test_pandas_frames_are_left_alone(loads: List[bool], monkeypatch: pytest.MonkeyPatch) -> None:
    cugraph = sys.modules["cugraph"]
    monkeypatch.setattr(cugraph.Graph, "from_pandas_edgelist", cugraph.Graph.from_cudf_edgelist, raising=False)
    monkeypatch.setattr(CG, "_null_unconnected", lambda *args: pytest.fail("restore ran on pandas frames"))
    edges = pd.DataFrame({"s": np.asarray(SOURCES), "d": np.asarray(DESTINATIONS)})
    graphistry.nodes(pd.DataFrame({"id": np.asarray(NODES)}), "id").edges(edges, "s", "d").compute_cugraph(
        "bfs", params={"start": 0})

    assert loads == [True]


def test_another_algorithm_with_a_start_keeps_renumbering(loads: List[bool], monkeypatch: pytest.MonkeyPatch) -> None:
    cugraph = sys.modules["cugraph"]
    monkeypatch.setattr(cugraph, "bfs_edges", cugraph.bfs, raising=False)
    _graph().compute_cugraph("bfs_edges", params={"start": 0})

    assert loads == [True]
