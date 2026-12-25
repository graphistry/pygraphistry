"""Component label readout stays on the device, and the labelled node table is what the host-list path gave.

Weak and strong components, with and without isolates, pandas and stand-in cuDF frames. Expected values are pinned.
"""
from __future__ import annotations

import sys
import types
from typing import Any

import numpy as np
import pandas as pd
import pytest

import graphistry


class _FakeCudfSeries(pd.Series):
    __module__ = "cudf"

    def to_pandas(self) -> pd.Series:
        return pd.Series(self.array, index=self.index, name=self.name)


class _FakeCudfFrame(pd.DataFrame):
    __module__ = "cudf"

    @property
    def _constructor(self):  # type: ignore[override]
        return _FakeCudfFrame

    @property
    def _constructor_sliced(self):  # type: ignore[override]
        return _FakeCudfSeries

    def to_pandas(self) -> pd.DataFrame:
        return pd.DataFrame(self)


def _fake_cudf() -> types.ModuleType:
    module = types.ModuleType("cudf")
    module.Series = _FakeCudfSeries  # type: ignore[attr-defined]
    module.DataFrame = _FakeCudfFrame  # type: ignore[attr-defined]
    module.from_pandas = lambda frame, **kwargs: _FakeCudfFrame(frame)  # type: ignore[attr-defined]
    module.concat = lambda objs, **kwargs: _FakeCudfFrame(pd.concat(objs, **kwargs))  # type: ignore[attr-defined]
    module.__version__ = "25.02.02"
    api = types.ModuleType("cudf.api")
    api_types = types.ModuleType("cudf.api.types")
    api_types.is_numeric_dtype = lambda series: bool(pd.api.types.is_numeric_dtype(series.dtype))  # type: ignore[attr-defined]
    module.api = api  # type: ignore[attr-defined]
    api.types = api_types  # type: ignore[attr-defined]
    return module


def _fake_cugraph(cudf: types.ModuleType) -> types.ModuleType:
    module = types.ModuleType("cugraph")

    class Graph:
        def __init__(self, directed: bool = True) -> None:
            self.directed = bool(directed)
            self.src: list = []
            self.dst: list = []
            self.vertices = None

        def from_cudf_edgelist(self, df: Any, source: str = "source", destination: str = "target", **kwargs: Any) -> None:
            self.src = list(df[source].tolist())
            self.dst = list(df[destination].tolist())

        def from_pandas_edgelist(self, df: Any, source: str = "source", destination: str = "target", **kwargs: Any) -> None:
            self.from_cudf_edgelist(df, source, destination)

        def add_nodes_from(self, values: Any) -> None:
            self.vertices = list(values)

        def is_multi_gpu(self) -> bool:
            return False

    def connected_components(graph: Graph, **kwargs: Any) -> Any:
        if graph.directed:
            raise ValueError("input graph must be undirected")
        vertices = sorted(set(graph.src) | set(graph.dst))  # isolates are omitted, as cuGraph does
        parent = {int(vertex): int(vertex) for vertex in vertices}

        def find(value: int) -> int:
            while parent[value] != value:
                parent[value] = parent[parent[value]]
                value = parent[value]
            return value

        for src, dst in zip(graph.src, graph.dst):
            rs, rd = find(int(src)), find(int(dst))
            if rs != rd:
                parent[rd] = rs
        labels = [find(int(vertex)) for vertex in vertices]
        return cudf.DataFrame({
            "vertex": np.asarray(vertices, dtype=np.int64),
            "labels": np.asarray(labels, dtype=np.int64),
        })

    def strongly_connected_components(graph: Graph, **kwargs: Any) -> Any:
        vertices = sorted(set(graph.src) | set(graph.dst))
        reach = {int(v): {int(v)} for v in vertices}
        for _ in vertices:
            for src, dst in zip(graph.src, graph.dst):
                reach[int(src)] |= reach[int(dst)]
        labels = [min(u for u in reach[int(v)] if int(v) in reach[u]) for v in vertices]
        return cudf.DataFrame({"vertex": np.asarray(vertices, dtype=np.int64), "labels": np.asarray(labels, dtype=np.int64)})

    module.Graph = Graph  # type: ignore[attr-defined]
    module.connected_components = connected_components  # type: ignore[attr-defined]
    module.strongly_connected_components = strongly_connected_components  # type: ignore[attr-defined]
    return module


@pytest.fixture
def fake_modules(monkeypatch: pytest.MonkeyPatch):
    cudf = _fake_cudf()
    cugraph = _fake_cugraph(cudf)
    monkeypatch.setitem(sys.modules, "cudf", cudf)
    monkeypatch.setitem(sys.modules, "cudf.api", cudf.api)
    monkeypatch.setitem(sys.modules, "cudf.api.types", cudf.api.types)
    monkeypatch.setitem(sys.modules, "cugraph", cugraph)
    return cudf, cugraph


def _graph(frame_cls, node_ids, src, dst):
    nodes = frame_cls({"id": np.asarray(node_ids, dtype=np.int64)})
    edges = frame_cls({"s": np.asarray(src, dtype=np.int64), "d": np.asarray(dst, dtype=np.int64)})
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


# a cycle 0-1-2, an arc 3->4 and, with isolates, node 5 on no edge
WITH_ISOLATE = ([0, 1, 2, 3, 4, 5], [0, 1, 2, 3], [1, 2, 0, 4])
ONE_CYCLE = ([0, 1, 2, 3], [0, 1, 2, 3], [1, 2, 3, 0])
ALGORITHMS = {  # name -> options, labels with the isolate, labels of the one cycle
    "connected_components": ({"directed": False}, [0, 0, 0, 3, 3, 4], [0, 0, 0, 0]),
    "strongly_connected_components": ({}, [0, 0, 0, 3, 4, 5], [0, 0, 0, 0]),
}


def _assert_nodes(result, ids, labels, column, dtype="int64"):
    nodes = result._nodes.to_pandas()
    assert list(nodes.columns) == ["id", column]
    assert list(nodes.index) == list(range(len(ids)))
    assert [str(t) for t in nodes.dtypes] == ["int64", dtype]
    assert nodes["id"].tolist() == ids and nodes[column].tolist() == labels


def _count_host_reads(monkeypatch, column):
    """Every way the stand-in column of labels can be copied to the host."""
    reads = []
    for name in ("to_pandas", "to_numpy", "tolist", "to_arrow", "__iter__"):
        plain = getattr(_FakeCudfSeries, name, None) or getattr(pd.Series, name, None)

        def counted(self, *args, _name=name, _plain=plain, **kwargs):
            if self.name == column:
                reads.append(_name)
            return _plain(self, *args, **kwargs) if _plain else None

        monkeypatch.setattr(_FakeCudfSeries, name, counted, raising=False)
    return reads


@pytest.mark.parametrize("algorithm", list(ALGORITHMS))
@pytest.mark.parametrize("frame_kind", ["pandas", "cudf"])
@pytest.mark.parametrize("isolates", [False, True])
def test_component_labels(fake_modules, frame_kind, isolates, algorithm):
    frame_cls = pd.DataFrame if frame_kind == "pandas" else _FakeCudfFrame
    node_ids, src, dst = WITH_ISOLATE if isolates else ONE_CYCLE
    options, with_isolate, cycle = ALGORITHMS[algorithm]

    result = _graph(frame_cls, node_ids, src, dst).compute_cugraph(algorithm, **options)

    _assert_nodes(result, node_ids, with_isolate if isolates else cycle, algorithm)


def test_custom_out_col(fake_modules):
    result = _graph(_FakeCudfFrame, *WITH_ISOLATE).compute_cugraph("connected_components", out_col="component", directed=False)

    _assert_nodes(result, WITH_ISOLATE[0], [0, 0, 0, 3, 3, 4], "component")


@pytest.mark.parametrize("algorithm", list(ALGORITHMS))
def test_the_label_column_is_not_read_to_the_host(fake_modules, monkeypatch, algorithm):
    graph = _graph(_FakeCudfFrame, *WITH_ISOLATE)
    reads = _count_host_reads(monkeypatch, algorithm)

    result = graph.compute_cugraph(algorithm, **ALGORITHMS[algorithm][0])

    assert reads == []
    assert result._nodes.shape == (6, 2)


def test_an_int64_overflow_reads_the_labels_once_and_takes_an_unused_one(fake_modules, monkeypatch):
    cudf, cugraph = fake_modules
    original = cugraph.connected_components
    top = int(np.iinfo(np.int64).max)

    def overflowing(graph, **kwargs):
        frame = original(graph, **kwargs)
        labels = frame["labels"].tolist()
        labels[0] = top
        return cudf.DataFrame({"vertex": frame["vertex"], "labels": np.asarray(labels, dtype=np.int64)})

    monkeypatch.setattr(cugraph, "connected_components", overflowing)
    graph = _graph(_FakeCudfFrame, *WITH_ISOLATE)
    reads = _count_host_reads(monkeypatch, "connected_components")

    result = graph.compute_cugraph("connected_components", directed=False)

    assert reads.count("to_pandas") == 1
    # the next label would not fit int64, so the isolate takes the smallest label no component uses
    _assert_nodes(result, WITH_ISOLATE[0], [top, 0, 0, 3, 3, 1], "connected_components")
