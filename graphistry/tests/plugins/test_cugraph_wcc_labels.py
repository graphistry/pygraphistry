"""WCC label readout stays on the device: compute_cugraph output equals the develop host-list path.

Compares values, dtypes, row order and index against the develop algorithm (host label list passed to
_append_missing_component_nodes) for graphs with and without isolates and for pandas and cuDF frames.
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

    module.Graph = Graph  # type: ignore[attr-defined]
    module.connected_components = connected_components  # type: ignore[attr-defined]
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


def _develop_path(graph, cudf, cugraph, out_col):
    """Develop's WCC write-back: host label list passed to _append_missing_component_nodes."""
    from graphistry.Engine import EngineAbstract
    from graphistry.plugins import cugraph as plugin

    cg = plugin.to_cugraph(graph, directed=False)
    out = cugraph.connected_components(cg)
    if isinstance(out, tuple):
        out = out[0]
    g = graph.materialize_nodes(engine=EngineAbstract.CUDF)
    node = g._node
    out = out.rename(columns={"vertex": node, "labels": out_col})
    component_labels = out[out_col].to_pandas().dropna().tolist()
    out = plugin._append_missing_component_nodes(
        out, g._nodes, node, out_col, component_labels, cudf.Series, cudf.concat
    )
    nodes_out = (
        g._nodes[[column for column in g._nodes.columns if column not in out.columns or column == node]]
        .merge(out, how="left", on=node)
    )
    return g.nodes(nodes_out)


def _assert_same_nodes(actual, expected):
    left = actual._nodes.to_pandas()
    right = expected._nodes.to_pandas()
    assert list(left.columns) == list(right.columns)
    assert list(left.index) == list(right.index)
    assert [str(dtype) for dtype in left.dtypes] == [str(dtype) for dtype in right.dtypes]
    for column in left.columns:
        assert list(left[column]) == list(right[column]), column


@pytest.mark.parametrize("frame_kind", ["pandas", "cudf"])
@pytest.mark.parametrize("isolates", [False, True])
def test_wcc_matches_the_develop_path(fake_modules, frame_kind, isolates):
    cudf, cugraph = fake_modules
    frame_cls = pd.DataFrame if frame_kind == "pandas" else _FakeCudfFrame
    if isolates:
        node_ids, src, dst = [0, 1, 2, 3, 4, 5], [0, 1, 2, 3], [1, 2, 0, 4]
    else:
        node_ids, src, dst = [0, 1, 2, 3], [0, 1, 2, 3], [1, 2, 3, 0]
    graph = _graph(frame_cls, node_ids, src, dst)
    expected = _develop_path(graph, cudf, cugraph, "connected_components")
    actual = graph.compute_cugraph("connected_components", directed=False)
    _assert_same_nodes(actual, expected)
    if isolates:
        labels = dict(zip(actual._nodes["id"].tolist(), actual._nodes["connected_components"].tolist()))
        assert labels[5] == max(labels[0], labels[1], labels[2], labels[3], labels[4]) + 1


def test_wcc_custom_out_col_matches_the_develop_path(fake_modules):
    cudf, cugraph = fake_modules
    graph = _graph(_FakeCudfFrame, [0, 1, 2, 3, 4, 5], [0, 1, 2, 3], [1, 2, 0, 4])
    expected = _develop_path(graph, cudf, cugraph, "component")
    actual = graph.compute_cugraph("connected_components", out_col="component", directed=False)
    _assert_same_nodes(actual, expected)
    assert "component" in actual._nodes.columns


def test_compute_cugraph_passes_the_device_label_max_without_a_host_list(fake_modules, monkeypatch):
    cudf, _ = fake_modules
    from graphistry.plugins import cugraph as plugin

    calls = []
    original = plugin._append_missing_component_nodes

    def spy(out, nodes, node_col, component_col, component_labels, series_factory, concat_factory, **kwargs):
        calls.append({
            "component_labels": component_labels,
            "component_label_max": kwargs.get("component_label_max"),
        })
        return original(
            out, nodes, node_col, component_col, component_labels, series_factory, concat_factory, **kwargs
        )

    monkeypatch.setattr(plugin, "_append_missing_component_nodes", spy)
    graph = _graph(_FakeCudfFrame, [0, 1, 2, 3, 4, 5], [0, 1, 2, 3], [1, 2, 0, 4])
    graph.compute_cugraph("connected_components", directed=False)
    assert len(calls) == 1
    assert calls[0]["component_labels"] is None
    assert calls[0]["component_label_max"] == 3


def test_wcc_int64_overflow_falls_back_to_host_labels_like_develop(fake_modules, monkeypatch):
    cudf, cugraph = fake_modules
    original = cugraph.connected_components

    def overflowing(graph, **kwargs):
        frame = original(graph, **kwargs)
        labels = frame["labels"].tolist()
        labels[0] = int(np.iinfo(np.int64).max)
        return cudf.DataFrame({"vertex": frame["vertex"], "labels": np.asarray(labels, dtype=np.int64)})

    monkeypatch.setattr(cugraph, "connected_components", overflowing)
    graph = _graph(_FakeCudfFrame, [0, 1, 2, 3, 4, 5], [0, 1, 2, 3], [1, 2, 0, 4])
    expected = _develop_path(graph, cudf, cugraph, "connected_components")
    actual = graph.compute_cugraph("connected_components", directed=False)
    _assert_same_nodes(actual, expected)
