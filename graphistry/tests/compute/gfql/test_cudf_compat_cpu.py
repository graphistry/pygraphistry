"""CPU-executable contract tests for cuDF compatibility dispatch helpers."""

import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

import graphistry
from graphistry.Engine import Engine
from graphistry.compute.gfql import cudf_compat, datetime_search_index
from graphistry.compute import gfql_fast_paths
from graphistry.compute.gfql.row.pipeline import RowPipelineMixin


@pytest.mark.parametrize(
    "version, legacy_datetime, legacy_nested, legacy_single_match",
    [
        ("25.02.00", True, True, True),
        ("25.08.00", True, True, True),
        ("25.10.00", True, False, False),
        ("25.12.00", True, False, False),
        ("26.02.00", False, False, False),
    ],
)
def test_cudf_compat_selects_capability_apis_from_cached_version(
    monkeypatch, version, legacy_datetime, legacy_nested, legacy_single_match
):
    fake_cudf = ModuleType("cudf")
    fake_cudf.__version__ = version
    fake_cudf.DataFrame = type("DataFrame", (), {})  # the lazy importer gives both classes a from_pandas
    fake_cudf.Series = type("Series", (), {})
    fake_cudf.from_pandas = lambda frame: frame
    monkeypatch.setitem(sys.modules, "cudf", fake_cudf)
    cudf_compat.cudf_version.cache_clear()
    try:
        assert cudf_compat.cudf_version() == tuple(map(int, version.split(".")[:2]))
        assert cudf_compat.uses_legacy_cudf_datetime_apis() is legacy_datetime
        assert cudf_compat.uses_legacy_cudf_nested_literal_broadcast() is legacy_nested
        assert cudf_compat.uses_legacy_cudf_single_match_mask_selection() is legacy_single_match
    finally:
        cudf_compat.cudf_version.cache_clear()


class _FakeAccessor:
    def __init__(self, series):
        self.series = series

    def tz_convert(self, zone):
        self.series.calls.append(("tz_convert", zone))
        return self.series

    def tz_localize(self, zone):
        self.series.calls.append(("tz_localize", zone))
        return self.series

    @property
    def hour(self):
        return _FakeSeries([0, 23], self.series.dtype)

    @property
    def day(self):
        return _FakeSeries([1, 31], self.series.dtype)

    @property
    def year(self):
        return _FakeSeries([2024, 2023], self.series.dtype)

    @property
    def minute(self):
        return _FakeSeries([0, 30], self.series.dtype)

    @property
    def second(self):
        return _FakeSeries([0, 0], self.series.dtype)


class _FakeSeries:
    def __init__(self, values, dtype):
        self.values = np.asarray(values)
        self.dtype = dtype
        self.calls = []

    def __len__(self):
        return len(self.values)

    @property
    def dt(self):
        return _FakeAccessor(self)

    def notna(self):
        return _FakeSeries(np.ones(len(self), dtype=bool), self.dtype)


@pytest.mark.parametrize("legacy", [True, False])
def test_datetime_index_selects_legacy_zone_normalization(monkeypatch, legacy):
    monkeypatch.setattr(datetime_search_index, "_array_module", lambda _series: np)
    monkeypatch.setattr(datetime_search_index, "_is_cudf", lambda _series: True)
    monkeypatch.setattr(datetime_search_index, "_values", lambda series: series.values)
    monkeypatch.setattr(cudf_compat, "uses_legacy_cudf_datetime_apis", lambda: legacy)

    series = _FakeSeries([0, 1], pd.DatetimeTZDtype(unit="ns", tz="UTC"))
    index = datetime_search_index.DatetimeSearchIndex(series, "UTC")

    assert index.day.tolist() == [1, 31]
    expected_calls = [("tz_convert", "UTC")]
    if legacy:
        expected_calls.append(("tz_localize", None))
    assert series.calls == expected_calls


def test_datetime_index_keeps_naive_cudf_dtype_on_legacy_path(monkeypatch):
    monkeypatch.setattr(datetime_search_index, "_array_module", lambda _series: np)
    monkeypatch.setattr(datetime_search_index, "_is_cudf", lambda _series: True)
    monkeypatch.setattr(datetime_search_index, "_values", lambda series: series.values)
    monkeypatch.setattr(cudf_compat, "uses_legacy_cudf_datetime_apis", lambda: True)

    series = _FakeSeries([0, 1], np.dtype("datetime64[ns]"))
    index = datetime_search_index.DatetimeSearchIndex(series, "UTC")

    assert index.day.tolist() == [1, 31]
    assert series.calls == []


class _FakeDeviceArray:
    def __init__(self, values, calls):
        self.values = np.asarray(values)
        self.calls = calls

    def get(self):
        return self.values

    def view(self, dtype):
        self.calls.append(("view", dtype))
        return _FakeDeviceArray(self.values.view(dtype), self.calls)


class _FakeCacheSeries:
    __module__ = "cudf.core.series"

    def __init__(self, values, calls=None):
        self.calls = [] if calls is None else calls
        self.values = _FakeDeviceArray(values, self.calls)
        self.dtype = "datetime64[ns, UTC]"

    def __len__(self):
        return len(self.values.values)

    def astype(self, dtype):
        self.calls.append(("astype", dtype))
        return _FakeCacheSeries(self.values.values.astype(dtype), self.calls)


@pytest.mark.parametrize("legacy", [True, False])
def test_datetime_cache_key_selects_legacy_or_modern_device_extraction(monkeypatch, legacy):
    monkeypatch.setattr(cudf_compat, "uses_legacy_cudf_datetime_apis", lambda: legacy)
    series = _FakeCacheSeries([1, 2])
    key = datetime_search_index._cache_key(series, "UTC")
    assert key is not None
    assert key[1:] == ("datetime64[ns, UTC]", "UTC", 2, "cudf")
    expected_calls = [("astype", "int64")] if legacy else [("view", "int64")]
    assert series.calls == expected_calls


def test_nested_null_leaf_detection_and_arrow_type_concretization():
    assert RowPipelineMixin._gfql_nested_value_has_null_leaf({"k": [1, None]})
    assert not RowPipelineMixin._gfql_nested_value_has_null_leaf({"k": [1, 2]})

    null_types = [
        pa.null(),
        pa.struct([pa.field("k", pa.null())]),
        pa.list_(pa.null()),
        pa.large_list(pa.null()),
        pa.list_(pa.null(), 2),
        pa.map_(pa.string(), pa.null()),
    ]
    for arrow_type in null_types:
        assert RowPipelineMixin._gfql_arrow_type_has_null_leaf(arrow_type, pa)
        concrete = RowPipelineMixin._gfql_arrow_type_concretize_null_leaves(arrow_type, pa)
        assert not RowPipelineMixin._gfql_arrow_type_has_null_leaf(concrete, pa)

    assert not RowPipelineMixin._gfql_arrow_type_has_null_leaf(pa.int64(), pa)
    assert RowPipelineMixin._gfql_arrow_type_concretize_null_leaves(pa.int64(), pa) == pa.int64()


def test_nested_null_broadcast_uses_concrete_arrow_child_type_on_legacy_path(monkeypatch):
    captured = {}
    monkeypatch.setattr(cudf_compat, "uses_legacy_cudf_nested_literal_broadcast", lambda: True)
    monkeypatch.setattr(
        "graphistry.compute.gfql.row.pipeline.resolve_engine",
        lambda _engine, _frame: Engine.CUDF,
    )

    def fake_constructor(engine):
        assert engine is Engine.CUDF

        def construct(values, index=None):
            captured["values"] = values
            captured["index"] = index
            return SimpleNamespace(name=None)

        return construct

    monkeypatch.setattr("graphistry.compute.gfql.row.pipeline.s_cons", fake_constructor)
    frame = pd.DataFrame(index=[4, 5])
    result = RowPipelineMixin._gfql_broadcast_scalar(None, frame, {"k": None})

    assert result.name == "__gfql_tmp_scalar__"
    assert captured["index"].tolist() == [4, 5]
    assert captured["values"].type == pa.struct([pa.field("k", pa.string())])
    assert captured["values"].to_pylist() == [{"k": None}, {"k": None}]


def test_nested_arrow_inference_failure_falls_back_to_pandas_object_column(monkeypatch):
    monkeypatch.setattr(cudf_compat, "uses_legacy_cudf_nested_literal_broadcast", lambda: True)
    monkeypatch.setattr(
        "graphistry.compute.gfql.row.pipeline.resolve_engine",
        lambda _engine, _frame: Engine.CUDF,
    )
    frame = pd.DataFrame(index=[4, 5])
    value = {"k": None, "unsupported": object()}

    result = RowPipelineMixin._gfql_broadcast_scalar(None, frame, value)

    assert result.tolist() == [value, value]


@pytest.mark.parametrize(
    "nodes, start_ids, edges, expected",
    [
        (pd.DataFrame({"id": [1, 2], "is_t": [True, False]}), [1],
         pd.DataFrame({"src": [1], "dst": [2]}), None),
        (pd.DataFrame({"id": [0, 1, 2, 2], "is_t": [False, True, False, True]}), [0],
         pd.DataFrame({"src": [0], "dst": [1]}), None),
        (pd.DataFrame({"id": [1, 2, 2], "is_t": [False, True, False]}), [1],
         pd.DataFrame({"src": [1, 1], "dst": [2, 2]}), [2]),
    ],
)
def test_legacy_cudf_duplicate_destination_narrowing_dispatch(
    monkeypatch, nodes, start_ids, edges, expected
):
    monkeypatch.setattr(cudf_compat, "uses_legacy_cudf_single_match_mask_selection", lambda: True)
    start_nodes = pd.DataFrame({"id": start_ids})
    result = gfql_fast_paths._has_edge_destination_disambiguated_nodes(
        nodes,
        start_nodes,
        edges,
        node_col="id",
        src_col="src",
        dst_col="dst",
        label_col="is_t",
        engine=Engine.CUDF,
    )
    if expected is None:
        assert result is None
    else:
        assert result["id"].tolist() == expected


def test_collect_falls_back_to_pylist_when_scalar_broadcast_fails(monkeypatch):
    def raise_broadcast(self, frame, value):
        raise RuntimeError("no scalar broadcast")

    monkeypatch.setattr(RowPipelineMixin, "_gfql_broadcast_scalar", raise_broadcast)
    nodes = pd.DataFrame({"id": [1, 2, 3], "name": ["a", "b", "c"]})
    edges = pd.DataFrame({"s": [1], "d": [2]})
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    out = g.gfql(
        "MATCH (a) OPTIONAL MATCH (a)-[]->(b) RETURN a.id AS aid, collect(b.name) AS names",
        engine="pandas",
    )._nodes
    names = out.set_index("aid")["names"].to_dict()
    assert names[1] == ["b"]
    assert names[2] == []
    assert names[3] == []
