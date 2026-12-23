"""Tests for device-side write-back ordering (scatter default, sort fallback) on cuDF frames.

Uses the shared strict fake cuDF/cuGraph/CuPy/RMM modules (pandas/numpy backed) that reject what the real
stack rejected on Spark: exact Graph type, undirected-only connected_components, unordered vertex output,
isolates omitted from WCC, no implicit NumPy conversion of device arrays, and cuDF Series.to_numpy(copy=False).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import graphistry
from graphistry.compute import device_order as DO
from graphistry.compute.ast import call as gfql_call
import strict_fake_cugraph as SF


@pytest.fixture()
def strict():
    previous = SF.install()
    yield SF
    SF.restore(previous)


def _modules():
    import sys

    return sys.modules["cudf"], sys.modules["cugraph"]


def test_ordered_vertex_ids_accepts_dense_and_refuses_other_ids(strict):
    cudf, _ = _modules()
    assert DO.ordered_vertex_ids(pd.Series(np.arange(4, dtype=np.int64))) is True
    assert DO.ordered_vertex_ids(pd.Series([0, 2, 1], dtype=np.int64)) is False
    assert DO.ordered_vertex_ids(pd.Series([0, 1, 1], dtype=np.int64)) is False
    assert DO.ordered_vertex_ids(pd.Series([0.0, 1.0])) is False
    assert DO.ordered_vertex_ids(pd.Series([0, np.nan])) is False
    assert DO.ordered_vertex_ids(pd.Series([], dtype=np.int64)) is False
    assert DO.ordered_vertex_ids(cudf.Series(np.arange(4, dtype=np.int64))) is True
    assert DO.ordered_vertex_ids(cudf.Series(np.asarray([1, 0, 2, 3], dtype=np.int64))) is False
    assert DO.ordered_vertex_ids(None) is False
    assert DO.ordered_vertex_ids([0, 1, 2]) is False  # type: ignore[arg-type]


def test_scatter_dense_columns_orders_by_vertex_and_refuses_ineligible_frames(strict):
    cudf, _ = _modules()
    out = cudf.DataFrame({"id": np.asarray([2, 0, 1], dtype=np.int64), "val": np.asarray([20.0, 0.0, 10.0])})
    scattered = DO.scatter_dense_columns(out, "id")
    assert scattered is not None
    assert list(scattered["id"]) == [0, 1, 2]
    assert list(scattered["val"]) == [0.0, 10.0, 20.0]
    assert isinstance(scattered, cudf.DataFrame)
    assert DO.scatter_dense_columns(pd.DataFrame({"id": [0, 1], "val": [1.0, 2.0]}), "id") is None
    assert DO.scatter_dense_columns(cudf.DataFrame({"id": np.asarray([0, 1, 2]), "val": [1.0, None, 3.0]}), "id") is None
    assert DO.scatter_dense_columns(cudf.DataFrame({"id": np.asarray([0, 0, 1]), "val": [1.0, 2.0, 3.0]}), "id") is None
    assert DO.scatter_dense_columns(cudf.DataFrame({"id": np.asarray([0, 1, 7]), "val": [1.0, 2.0, 3.0]}), "id") is None
    assert DO.scatter_dense_columns(cudf.DataFrame({"id": np.asarray([0.0, 1.0, 2.0])}), "id") is None


def test_device_ordered_output_scatters_and_falls_back_to_sort_then_merge(strict):
    cudf, _ = _modules()
    nodes = cudf.DataFrame({"id": np.arange(3, dtype=np.int64), "meta": ["a", "b", "c"]})
    shuffled = cudf.DataFrame({"id": np.asarray([1, 2, 0], dtype=np.int64), "score": [11.0, 12.0, 10.0]})
    by_scatter = DO.device_ordered_output(nodes, shuffled, "id")
    assert by_scatter is not None and list(by_scatter["score"]) == [10.0, 11.0, 12.0]
    # scatter refuses a null value -> device sort fallback
    with_null = cudf.DataFrame({"id": np.asarray([1, 2, 0], dtype=np.int64), "score": [1.0, None, 3.0]})
    by_sort = DO.device_ordered_output(nodes, with_null, "id")
    assert by_sort is not None
    assert list(by_sort["id"]) == [0, 1, 2]
    # duplicates: scatter refuses and the sorted ids are not dense -> None (caller merges)
    duplicate = cudf.DataFrame({"id": np.asarray([0, 0, 1], dtype=np.int64), "score": [1.0, 2.0, 3.0]})
    assert DO.device_ordered_output(nodes, duplicate, "id") is None


def test_attach_ordered_node_columns_never_uses_to_numpy_copy_false(strict):
    cudf, _ = _modules()
    nodes_base = cudf.DataFrame({"id": np.arange(3, dtype=np.int64), "meta": [1, 2, 3]})
    out = cudf.DataFrame({"id": np.arange(3, dtype=np.int64), "score": [10.0, 11.0, 12.0]})
    with pytest.raises(ValueError):
        out["score"].to_numpy(copy=False)  # strict fake refuses copy=False as cuDF does
    attached = DO.attach_ordered_node_columns(nodes_base, out, "id")
    assert list(attached["id"]) == [0, 1, 2]
    assert list(attached["meta"]) == [1, 2, 3]
    assert [float(value) for value in attached["score"]] == [10.0, 11.0, 12.0]


def _counting_merge(monkeypatch):
    cudf, _ = _modules()
    calls = []
    original = cudf.DataFrame.merge

    def merge(self, *args, **kwargs):
        calls.append(kwargs.get("on", args[1] if len(args) > 1 else None))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(cudf.DataFrame, "merge", merge)
    return calls


def _graph(cudf, node_ids, src, dst):
    nodes = cudf.DataFrame({"id": np.asarray(node_ids, dtype=np.int64), "meta": list(range(len(node_ids)))})
    edges = cudf.DataFrame({"s": np.asarray(src, dtype=np.int64), "d": np.asarray(dst, dtype=np.int64)})
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


def test_wcc_connected_components_node_return_scatters_without_merge(strict, monkeypatch):
    cudf, _ = _modules()
    graph = _graph(cudf, np.arange(6), [0, 1, 2, 3, 0, 2], [1, 2, 0, 4, 1, 2])
    calls = _counting_merge(monkeypatch)
    result = graph.compute_cugraph("connected_components", directed=False)
    assert calls == []
    assert list(result._nodes["id"]) == list(range(6))
    # nodes 0,1,2 and 3,4 are components; the isolate 5 is appended as its own singleton label
    labels = list(result._nodes["connected_components"])
    assert labels[0] == labels[1] == labels[2]
    assert labels[3] == labels[4]
    assert labels[5] not in (labels[0], labels[3])
    assert list(result._nodes["meta"]) == list(range(6))


def test_pagerank_node_return_scatters_without_merge(strict, monkeypatch):
    cudf, _ = _modules()
    graph = _graph(cudf, np.arange(4), [0, 1, 2, 0], [1, 2, 3, 3])
    calls = _counting_merge(monkeypatch)
    result = graph.compute_cugraph("pagerank")
    assert calls == []
    assert list(result._nodes["id"]) == [0, 1, 2, 3]
    scores = [float(value) for value in result._nodes["pagerank"]]
    assert len(scores) == 4 and all(value > 0.0 for value in scores)
    assert abs(sum(scores) - 1.0) < 1e-9


def test_gfql_call_route_uses_the_same_device_order(strict, monkeypatch):
    cudf, _ = _modules()
    graph = _graph(cudf, np.arange(6), [0, 1, 2, 3, 0, 2], [1, 2, 0, 4, 1, 2])
    calls = _counting_merge(monkeypatch)
    result = graph.gfql([gfql_call("compute_cugraph", {"alg": "connected_components", "directed": False})], engine="cudf")
    assert calls == []
    assert list(result._nodes["id"]) == list(range(6))
    labels = list(result._nodes["connected_components"])
    assert labels[0] == labels[1] == labels[2] and labels[3] == labels[4]


def test_non_dense_node_ids_keep_the_keyed_merge(strict, monkeypatch):
    cudf, _ = _modules()
    graph = _graph(cudf, [10, 20, 30, 40], [10, 20], [20, 30])
    calls = _counting_merge(monkeypatch)
    result = graph.compute_cugraph("connected_components", directed=False)
    assert calls, "merge should be used for non-dense node ids"
    assert list(result._nodes["id"]) == [10, 20, 30, 40]


def test_get_degrees_cudf_dense_attach_matches_values_and_uses_device_order(strict, monkeypatch):
    import importlib

    CM = importlib.import_module("graphistry.compute.ComputeMixin")
    cudf, _ = _modules()
    graph = _graph(cudf, np.arange(4), [0, 0, 1, 2], [1, 2, 3, 3])
    seen = []
    original = CM.device_ordered_output

    def counting(nodes_base, out, node_id):
        seen.append(node_id)
        return original(nodes_base, out, node_id)

    monkeypatch.setattr(CM, "device_ordered_output", counting)
    result = graph.get_degrees()
    assert seen == ["id"], "dense cuDF node ids should take the device-ordered attach"
    assert list(result._nodes["id"]) == [0, 1, 2, 3]
    assert list(result._nodes["degree_in"]) == [0, 1, 1, 2]
    assert list(result._nodes["degree_out"]) == [2, 1, 1, 0]
    assert list(result._nodes["degree"]) == [2, 2, 2, 2]
    # non-dense node ids keep the keyed merge path (no device ordering attempted)
    seen.clear()
    other = _graph(cudf, [10, 20, 30, 40], [10, 10, 20, 30], [20, 30, 40, 40])
    result2 = other.get_degrees()
    assert seen == []
    assert list(result2._nodes["id"]) == [10, 20, 30, 40]
    assert list(result2._nodes["degree"]) == [2, 2, 2, 2]


def test_product_path_never_imports_cupy(strict, monkeypatch):
    import builtins
    import sys

    cudf, _ = _modules()
    real_import = builtins.__import__

    def blocking_import(name, *args, **kwargs):
        if name == "cupy" or name.startswith("cupy."):
            raise AssertionError("the device write-back path must not import cupy")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocking_import)
    for name in [key for key in sys.modules if key == "cupy" or key.startswith("cupy.")]:
        monkeypatch.delitem(sys.modules, name)
    nodes = cudf.DataFrame({"id": np.arange(4, dtype=np.int64), "meta": list(range(4))})
    shuffled = cudf.DataFrame({"id": np.asarray([2, 0, 3, 1], dtype=np.int64), "score": [20.0, 0.0, 30.0, 10.0]})
    assert DO.ordered_vertex_ids(nodes["id"]) is True
    assert DO.ordered_vertex_ids(shuffled["id"]) is False
    scattered = DO.scatter_dense_columns(shuffled, "id")
    assert scattered is not None
    assert list(scattered["id"]) == [0, 1, 2, 3]
    assert list(scattered["score"]) == [0.0, 10.0, 20.0, 30.0]
    ordered = DO.device_ordered_output(nodes, shuffled, "id")
    assert ordered is not None and list(ordered["score"]) == [0.0, 10.0, 20.0, 30.0]
    attached = DO.attach_ordered_node_columns(nodes, ordered, "id")
    assert list(attached["meta"]) == [0, 1, 2, 3]
    assert not any(name == "cupy" or name.startswith("cupy.") for name in sys.modules)


def test_bfs_with_unreachable_vertices_takes_sort_fallback(strict, monkeypatch):
    cudf, _ = _modules()
    graph = _graph(cudf, np.arange(6), [0, 1], [1, 2])
    calls = _counting_merge(monkeypatch)
    result = graph.compute_cugraph("bfs", params={"start": 0})
    assert calls == [], "scatter refuses nulls, so the device sort fallback must handle the payload without a merge"
    assert list(result._nodes["id"]) == list(range(6))
    distance = list(result._nodes["bfs"])
    assert [int(value) for value in distance[:3]] == [0, 1, 2]
    assert all(pd.isna(value) for value in distance[3:])
    predecessor = list(result._nodes["predecessor"])
    assert pd.isna(predecessor[0]) and int(predecessor[1]) == 0 and int(predecessor[2]) == 1
    assert all(pd.isna(value) for value in predecessor[3:])


def test_device_order_matches_keyed_merge_result_including_dtypes_and_row_order(strict, monkeypatch):
    import importlib

    PL = importlib.import_module("graphistry.plugins.cugraph")
    cudf, _ = _modules()
    graph = _graph(cudf, np.arange(6), [0, 1, 2, 3, 0, 2], [1, 2, 0, 4, 1, 2])
    device = graph.compute_cugraph("connected_components", directed=False)
    monkeypatch.setattr(PL, "ordered_vertex_ids", lambda ids: False)
    merged = graph.compute_cugraph("connected_components", directed=False)
    assert list(device._nodes["id"]) == list(merged._nodes["id"]) == list(range(6))
    assert list(device._nodes.columns) == list(merged._nodes.columns)
    for column in device._nodes.columns:
        left = device._nodes[column].reset_index(drop=True)
        right = merged._nodes[column].reset_index(drop=True)
        assert str(left.dtype) == str(right.dtype), column
        assert left.equals(right), column


NON_DEFAULT_INDEXES = [
    pytest.param([3, 0, 5, 1, 4, 2], id="shuffled-range"),
    pytest.param(["a", "b", "c", "d", "e", "f"], id="string"),
    pytest.param(list(range(5, 11)), id="offset-range"),
]


def _graph_with_index(cudf, index, src=(0, 1, 2, 3, 0, 2), dst=(1, 2, 0, 4, 1, 2)):
    nodes = cudf.DataFrame(
        {"id": np.arange(6, dtype=np.int64), "meta": list(range(6))},
        index=list(index),
    )
    edges = cudf.DataFrame({
        "s": np.asarray(src, dtype=np.int64),
        "d": np.asarray(dst, dtype=np.int64),
    })
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


def _assert_same_frame(left, right):
    assert list(left.columns) == list(right.columns)
    assert list(left.index) == list(right.index)
    for column in left.columns:
        assert str(left[column].dtype) == str(right[column].dtype), column
        assert left[column].equals(right[column]), column


def test_strict_fake_series_assignment_aligns_on_index_like_cudf(strict):
    cudf, _ = _modules()
    frame = cudf.DataFrame({"id": np.arange(3, dtype=np.int64)}, index=[2, 0, 1])
    frame["v"] = cudf.Series(np.asarray([10, 20, 30], dtype=np.int64))
    assert [int(value) for value in frame["v"]] == [30, 10, 20]
    string_frame = cudf.DataFrame({"id": np.arange(3, dtype=np.int64)}, index=["x", "y", "z"])
    string_frame["v"] = cudf.Series(np.asarray([10, 20, 30], dtype=np.int64))
    assert all(pd.isna(value) for value in string_frame["v"])


@pytest.mark.parametrize("index", NON_DEFAULT_INDEXES)
def test_compute_cugraph_device_order_matches_keyed_merge_with_non_default_node_index(strict, monkeypatch, index):
    import importlib

    PL = importlib.import_module("graphistry.plugins.cugraph")
    cudf, _ = _modules()
    graph = _graph_with_index(cudf, index)
    device = graph.compute_cugraph("connected_components", directed=False)
    monkeypatch.setattr(PL, "ordered_vertex_ids", lambda ids: False)
    merged = graph.compute_cugraph("connected_components", directed=False)
    _assert_same_frame(device._nodes, merged._nodes)


@pytest.mark.parametrize("index", NON_DEFAULT_INDEXES)
def test_gfql_route_device_order_matches_keyed_merge_with_non_default_node_index(strict, monkeypatch, index):
    import importlib

    PL = importlib.import_module("graphistry.plugins.cugraph")
    cudf, _ = _modules()
    graph = _graph_with_index(cudf, index)
    query = [gfql_call("compute_cugraph", {"alg": "connected_components", "directed": False})]
    device = graph.gfql(query, engine="cudf")
    monkeypatch.setattr(PL, "ordered_vertex_ids", lambda ids: False)
    merged = graph.gfql(query, engine="cudf")
    _assert_same_frame(device._nodes, merged._nodes)


@pytest.mark.parametrize("index", NON_DEFAULT_INDEXES)
def test_get_degrees_device_order_matches_keyed_merge_with_non_default_node_index(strict, monkeypatch, index):
    import importlib

    CM = importlib.import_module("graphistry.compute.ComputeMixin")
    cudf, _ = _modules()
    graph = _graph_with_index(cudf, index, src=(0, 1, 2, 3, 0, 4), dst=(1, 2, 0, 4, 1, 5))
    device = graph.get_degrees()
    monkeypatch.setattr(CM, "ordered_vertex_ids", lambda ids: False)
    merged = graph.get_degrees()
    _assert_same_frame(device._nodes, merged._nodes)


def test_strict_fake_install_restore_preserves_none_sentinel_and_absence():
    import strict_fake_cugraph as SF

    target = {"cudf": None, "cudf.api": None, "cudf.api.types": None}
    previous = SF.install(target=target)
    assert target["cudf"] is not None and target["cugraph"] is not None
    SF.restore(previous, target=target)
    assert set(target) == {"cudf", "cudf.api", "cudf.api.types"}
    assert target["cudf"] is None and target["cudf.api"] is None and target["cudf.api.types"] is None
    empty = {}
    previous2 = SF.install(target=empty)
    SF.restore(previous2, target=empty)
    assert empty == {}


def test_strict_fake_install_restore_on_sys_modules_restores_none_sentinel_and_absence(monkeypatch):
    import sys as _sys
    import strict_fake_cugraph as SF

    monkeypatch.setitem(_sys.modules, "cudf", None)
    monkeypatch.delitem(_sys.modules, "cugraph", raising=False)
    monkeypatch.delitem(_sys.modules, "cudf.api", raising=False)
    monkeypatch.delitem(_sys.modules, "cudf.api.types", raising=False)
    previous = SF.install()
    assert _sys.modules["cudf"] is not None and _sys.modules["cugraph"] is not None
    SF.restore(previous)
    assert _sys.modules["cudf"] is None
    assert "cugraph" not in _sys.modules
    assert "cudf.api" not in _sys.modules and "cudf.api.types" not in _sys.modules


def test_pandas_node_table_reaches_cugraph_as_cudf_and_matches_the_keyed_merge(strict, monkeypatch):
    import importlib

    PL = importlib.import_module("graphistry.plugins.cugraph")
    cudf, _ = _modules()
    graph = _graph(cudf, np.arange(4), [0, 1, 2, 0], [1, 2, 3, 3])
    graph = graph.nodes(pd.DataFrame({"id": np.arange(4, dtype=np.int64), "meta": list(range(4))}), "id")
    device = graph.compute_cugraph("pagerank")
    monkeypatch.setattr(PL, "ordered_vertex_ids", lambda ids: False)
    merged = graph.compute_cugraph("pagerank")
    assert isinstance(device._nodes, cudf.DataFrame)
    _assert_same_frame(device._nodes, merged._nodes)


def test_float_node_ids_keep_the_keyed_merge(strict, monkeypatch):
    cudf, _ = _modules()
    nodes = cudf.DataFrame({"id": np.arange(4, dtype=np.float64)})
    edges = cudf.DataFrame({"s": np.asarray([0, 1, 2], dtype=np.float64), "d": np.asarray([1, 2, 3], dtype=np.float64)})
    calls = _counting_merge(monkeypatch)
    result = graphistry.nodes(nodes, "id").edges(edges, "s", "d").compute_cugraph("pagerank")
    assert calls, "merge should be used for non-integer node ids"
    assert list(result._nodes["id"]) == [0.0, 1.0, 2.0, 3.0]


def test_string_node_ids_keep_the_keyed_merge_in_get_degrees(strict, monkeypatch):
    import importlib

    CM = importlib.import_module("graphistry.compute.ComputeMixin")
    cudf, _ = _modules()

    def refuse(*args, **kwargs):
        raise AssertionError("cuDF ordering reached for string ids")

    monkeypatch.setattr(CM, "device_ordered_output", refuse)
    nodes = cudf.DataFrame({"id": ["a", "b", "c"]})
    edges = cudf.DataFrame({"s": ["a", "b"], "d": ["b", "c"]})
    out = graphistry.nodes(nodes, "id").edges(edges, "s", "d").get_degrees()._nodes
    assert list(out["id"]) == ["a", "b", "c"]
    assert [int(value) for value in out["degree"]] == [1, 2, 1]


def test_dense_ids_keep_nulls_and_dtypes_in_the_other_node_columns(strict, monkeypatch):
    import importlib

    PL = importlib.import_module("graphistry.plugins.cugraph")
    cudf, _ = _modules()
    graph = _graph(cudf, np.arange(4), [0, 1, 2, 0], [1, 2, 3, 3])
    graph = graph.nodes(cudf.DataFrame({
        "id": np.arange(4, dtype=np.int64),
        "weight": [1.5, None, 3.0, None],
        "name": ["a", None, "c", "d"],
        "count": pd.array([1, None, 3, None], dtype="Int64"),
    }), "id")
    calls = _counting_merge(monkeypatch)
    device = graph.compute_cugraph("pagerank")
    assert calls == []
    monkeypatch.setattr(PL, "ordered_vertex_ids", lambda ids: False)
    merged = graph.compute_cugraph("pagerank")
    _assert_same_frame(device._nodes, merged._nodes)


@pytest.mark.parametrize("lazy", [False, True])
def test_polars_get_degrees_never_enters_the_cudf_ordering(monkeypatch, lazy):
    import importlib

    pl = pytest.importorskip("polars")
    CM = importlib.import_module("graphistry.compute.ComputeMixin")

    def refuse(*args, **kwargs):
        raise AssertionError("cuDF ordering reached for a polars graph")

    monkeypatch.setattr(CM, "ordered_vertex_ids", refuse)
    monkeypatch.setattr(CM, "device_ordered_output", refuse)
    nodes = pl.DataFrame({"id": [0, 1, 2]})
    edges = pl.DataFrame({"s": [0, 1, 2], "d": [1, 2, 0]})
    graph = graphistry.nodes(nodes.lazy() if lazy else nodes, "id").edges(edges.lazy() if lazy else edges, "s", "d")
    out = graph.get_degrees()._nodes
    out = out.collect() if isinstance(out, pl.LazyFrame) else out
    assert out["degree"].to_list() == [2, 2, 2]


def _sized_columns(monkeypatch, module):
    """Columns of every frame the module asks ``len`` of."""
    sized = []

    def recording_len(value):
        if isinstance(value, pd.DataFrame):
            sized.append(tuple(value.columns))
        return len(value)

    monkeypatch.setattr(module, "len", recording_len, raising=False)
    return sized


def test_get_degrees_does_not_size_a_node_table_it_cannot_reorder(monkeypatch):
    """A Dask series is not a cuDF series, and ``len`` on a Dask frame computes the whole graph."""
    import importlib

    CM = importlib.import_module("graphistry.compute.ComputeMixin")
    graph = graphistry.nodes(pd.DataFrame({"id": [0, 1, 2]}), "id").edges(
        pd.DataFrame({"s": [0, 1, 2], "d": [1, 2, 0]}), "s", "d"
    )
    sized = _sized_columns(monkeypatch, CM)
    graph.get_degrees()
    assert ("id",) not in sized and ("id", "degree_in", "degree_out", "degree") not in sized


def test_compute_cugraph_does_not_size_a_node_table_it_cannot_reorder(strict, monkeypatch):
    import importlib

    PL = importlib.import_module("graphistry.plugins.cugraph")
    cudf, _ = _modules()
    graph = _graph(cudf, np.arange(4), [0, 1, 2, 0], [1, 2, 3, 3])
    monkeypatch.setattr(PL, "is_cudf_series", lambda series: False)
    sized = _sized_columns(monkeypatch, PL)
    result = graph.compute_cugraph("pagerank")
    assert ("id", "meta") not in sized
    assert list(result._nodes["id"]) == [0, 1, 2, 3]
