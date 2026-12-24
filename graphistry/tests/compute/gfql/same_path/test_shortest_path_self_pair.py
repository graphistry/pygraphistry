"""A pair that starts and ends on one node: 0 hops with a lower bound of 0, otherwise no path, on every backend."""
from __future__ import annotations

import sys
import types

import numpy as np
import pandas as pd
import pytest

import graphistry
from graphistry.compute.gfql.same_path import native_shortest_path as native

GRAPHS = {
    "directed-cycle": ([0, 1, 2], [1, 2, 0]),
    "self-loop": ([0, 0], [0, 1]),
    "single-edge": ([0], [1]),
    "no-cycle": ([0, 1], [1, 2]),
    "node-on-no-edge": ([1], [2]),
}
# the pattern inside the brackets, and its lower bound as Cypher lowering gives it
PATTERNS = [("*", 0), ("*0..", 0), ("*1..", 1), ("*..3", 1), ("*1..2", 1)]
BACKENDS = ["bfs", "igraph", "cugraph"]


class _Arrow:
    def __init__(self, values):
        self.values = values

    def tolist(self):
        return self.values


def _install_pandas_cugraph(monkeypatch):
    """pandas-backed cudf and a BFS that gives the start 0 and an unreached vertex the int64 maximum."""
    unique = pd.Series.unique
    monkeypatch.setattr(pd.Series, "unique", lambda self: pd.Series(unique(self), dtype=self.dtype))
    monkeypatch.setattr(pd.Series, "to_arrow", lambda self: _Arrow(self.tolist()), raising=False)
    cudf_mod = types.ModuleType("cudf")
    cudf_mod.DataFrame, cudf_mod.Series, cudf_mod.concat = pd.DataFrame, pd.Series, pd.concat  # type: ignore[attr-defined]

    class _Graph:
        def __init__(self, directed=False):
            self.directed = directed

        def from_cudf_edgelist(self, edges, source, destination):
            self.pairs = list(zip(edges[source].tolist(), edges[destination].tolist()))

    def bfs(graph, start):
        both = graph.pairs if graph.directed else graph.pairs + [(y, x) for x, y in graph.pairs]
        vertices = list(dict.fromkeys(v for pair in graph.pairs for v in pair))
        hops, frontier = {start: 0}, [start]
        while frontier:
            step = [y for x, y in both if x in frontier and y not in hops]
            hops.update({y: hops[frontier[0]] + 1 for y in step})
            frontier = step
        far = int(np.iinfo(np.int64).max)
        return pd.DataFrame({"vertex": vertices, "distance": [hops.get(v, far) for v in vertices]})

    cugraph_mod = types.ModuleType("cugraph")
    cugraph_mod.Graph, cugraph_mod.bfs = _Graph, bfs  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "cudf", cudf_mod)
    monkeypatch.setitem(sys.modules, "cugraph", cugraph_mod)


def _use(monkeypatch, backend):
    """Name the backend where the query calls the native code (ordinary queries drop the argument: #2868)."""
    if backend == "cugraph":
        _install_pandas_cugraph(monkeypatch)
    elif backend == "igraph":
        pytest.importorskip("igraph")
    dispatch = native.try_native_shortest_path
    answered = []

    def named(*args, **kwargs):
        out = dispatch(*args, **{**kwargs, "backend": backend})
        answered.append(out is not None)
        return out

    monkeypatch.setattr(native, "try_native_shortest_path", named)
    return answered


def _graph(name):
    src, dst = GRAPHS[name]
    nodes = pd.DataFrame({"id": [0, 1, 2], "label__N": [True] * 3})
    return graphistry.nodes(nodes, "id").edges(pd.DataFrame({"s": src, "d": dst}), "s", "d")


def _hops(frame):
    return [None if pd.isna(v) else int(v) for v in frame["hops"]]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("arrow", ["->", "-"], ids=["directed", "undirected"])
@pytest.mark.parametrize("pattern, lower", PATTERNS, ids=[p for p, _ in PATTERNS])
@pytest.mark.parametrize("name", list(GRAPHS))
def test_a_node_to_itself(monkeypatch, name, pattern, lower, arrow, backend):
    answered = _use(monkeypatch, backend)
    query = (f"MATCH (a {{id: 0}}), (b {{id: 0}}) OPTIONAL MATCH p = shortestPath((a)-[{pattern}]{arrow}(b)) "
             "RETURN length(p) AS hops")

    assert _hops(_graph(name).gfql(query)._nodes) == [0 if lower == 0 else None]
    if backend != "bfs":
        assert answered == [True]  # the native routine answers; no pair is handed to the row search


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("lower", [0, 1])
def test_one_self_pair_does_not_change_the_other_pairs_or_leave_the_native_routine(monkeypatch, backend, lower):
    answered = _use(monkeypatch, backend)
    query = (f"MATCH (a:N), (b:N) OPTIONAL MATCH p = shortestPath((a)-[*{lower}..]->(b)) "
             "RETURN a.id AS src, b.id AS dst, length(p) AS hops")

    out = _graph("directed-cycle").gfql(query)._nodes.sort_values(["src", "dst"])

    wanted = [0 if (a == b and lower == 0) else (None if a == b else (b - a) % 3) for a in range(3) for b in range(3)]
    assert _hops(out) == wanted
    if backend != "bfs":
        assert answered == [True]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("pattern, expected", [("*0..", 0), ("*1..", None)], ids=["from-0", "from-1"])
def test_a_node_to_itself_when_no_edge_matches_the_pattern(monkeypatch, pattern, expected, backend):
    _use(monkeypatch, backend)
    g = _graph("no-cycle")
    g = g.edges(g._edges.assign(type="KNOWS"), "s", "d")
    query = f"MATCH (a {{id: 0}}), (b {{id: 0}}) OPTIONAL MATCH p = shortestPath((a)-[:NOPE{pattern}]->(b)) RETURN length(p) AS hops"

    assert _hops(g.gfql(query)._nodes) == [expected]
