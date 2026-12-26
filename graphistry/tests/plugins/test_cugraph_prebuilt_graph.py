"""A cuGraph graph built once with ``to_cugraph`` serves several ``compute_cugraph`` calls through ``G=``.

Stand-in cuDF and cuGraph; the values are degrees so each answer shows which graph it came from.
"""
from __future__ import annotations

import sys
import types
from typing import Any, List

import pandas as pd
import pytest

import graphistry


class _Series(pd.Series):
    __module__ = "cudf"


class _Frame(pd.DataFrame):
    __module__ = "cudf"

    @property
    def _constructor(self):  # type: ignore[override]
        return _Frame

    @property
    def _constructor_sliced(self):  # type: ignore[override]
        return _Series


@pytest.fixture
def builds(monkeypatch: pytest.MonkeyPatch) -> List[int]:
    """Install the stand-ins; the list gains one entry each time a cuGraph graph is loaded."""
    loaded: List[int] = []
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
            self.src: List[int] = []
            self.dst: List[int] = []
            self.nodes: List[int] = []

        def from_cudf_edgelist(self, frame: Any, source: str = "source", destination: str = "destination", **kwargs: Any) -> None:
            self.src, self.dst = list(frame[source].tolist()), list(frame[destination].tolist())
            loaded.append(len(self.src))

        def add_nodes_from(self, values: Any) -> None:
            self.nodes = list(values.tolist())

        def is_multi_gpu(self) -> bool:
            return False

    def by_vertex(graph: Graph, column: str, ends: List[int]) -> Any:
        vertices = sorted(set(graph.src) | set(graph.dst) | set(graph.nodes))
        return _Frame({"vertex": vertices, column: [float(ends.count(v)) for v in vertices]})

    cugraph = types.ModuleType("cugraph")
    cugraph.Graph = Graph  # type: ignore[attr-defined]
    cugraph.betweenness_centrality = lambda g, **kw: by_vertex(g, "betweenness_centrality", g.src)  # type: ignore[attr-defined]
    cugraph.pagerank = lambda g, **kw: by_vertex(g, "pagerank", g.dst)  # type: ignore[attr-defined]
    cugraph.jaccard = lambda g, **kw: _Frame(  # type: ignore[attr-defined]
        {"source": g.src, "destination": g.dst, "jaccard_coeff": [0.5] * len(g.src)})

    for name, module in (("cudf", cudf), ("cudf.api", api), ("cudf.api.types", api_types), ("cugraph", cugraph)):
        monkeypatch.setitem(sys.modules, name, module)
    return loaded


def _graph(edges: List[List[int]]) -> Any:
    nodes = _Frame({"id": [0, 1, 2, 3]})
    return graphistry.nodes(nodes, "id").edges(_Frame({"s": edges[0], "d": edges[1]}), "s", "d")


def _column(g: Any, name: str) -> List[float]:
    return pd.DataFrame(g._nodes).sort_values("id")[name].tolist()


EDGES = [[0, 0, 1], [1, 2, 2]]


def test_one_prebuilt_graph_serves_node_and_edge_algorithms(builds: List[int]) -> None:
    g = _graph(EDGES)
    G = g.to_cugraph()
    out = (g.compute_cugraph("betweenness_centrality", G=G)
           .compute_cugraph("pagerank", G=G)
           .compute_cugraph("jaccard", G=G))

    assert builds == [3]
    assert _column(out, "betweenness_centrality") == [2.0, 1.0, 0.0, 0.0]
    assert _column(out, "pagerank") == [0.0, 1.0, 2.0, 0.0]
    assert out._edges["jaccard_coeff"].tolist() == [0.5] * 3


def test_without_it_every_call_builds_and_gives_the_same_columns(builds: List[int]) -> None:
    g = _graph(EDGES)
    out = g.compute_cugraph("betweenness_centrality").compute_cugraph("betweenness_centrality", out_col="again")

    assert len(builds) == 2
    assert _column(out, "betweenness_centrality") == _column(out, "again") == [2.0, 1.0, 0.0, 0.0]


def test_the_graph_passed_in_is_the_one_solved(builds: List[int]) -> None:
    """Nothing checks that ``G`` was built from ``g``; the docstring says so."""
    other = _graph([[3, 3, 3], [0, 1, 2]]).to_cugraph()

    out = _graph(EDGES).compute_cugraph("betweenness_centrality", G=other)

    assert _column(out, "betweenness_centrality") == [0.0, 0.0, 0.0, 3.0]


def test_pagerank_without_it_solves_another_graph_when_edges_repeat(builds: List[int]) -> None:
    """Its own graph holds (0, 1) once, weighted, and a self-loop for the node on no edge; ``to_cugraph`` holds every row."""
    g = _graph([[0, 0, 0, 1], [1, 1, 1, 2]])

    g.compute_cugraph("pagerank")
    g.compute_cugraph("pagerank", G=g.to_cugraph())

    assert builds == [3, 4]
