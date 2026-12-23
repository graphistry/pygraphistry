"""CPU coverage of the cuDF branches touched by the lazy-cuDF import change (P1236).

Installs a stand-in ``cudf`` module in ``sys.modules`` whose DataFrame/Series/Index classes satisfy
``Engine.is_cudf_object`` (the lazy TypeGuard), then drives each helper on its cuDF side so the newly
lazy-imported branches execute without RAPIDS installed.
"""
from __future__ import annotations

import sys
import types
from typing import Any, List, Optional

import pandas as pd
import pytest

import graphistry.embed_utils as embed_utils
from graphistry.Engine import is_cudf_object, is_cudf_series
from graphistry.compute import dataframe_utils as du
from graphistry.gfql.ref import enumerator


class _FakeCudfIndex:
    def __init__(self, values: Any) -> None:
        self.values = pd.Index(list(values))
        self._values_list: List[Any] = list(self.values)

    def dropna(self) -> "_FakeCudfIndex":
        return _FakeCudfIndex([value for value in self._values_list if not pd.isna(value)])

    def unique(self) -> "_FakeCudfIndex":
        return _FakeCudfIndex(pd.unique(pd.Series(self._values_list)).tolist())

    def __len__(self) -> int:
        return len(self._values_list)

    def __iter__(self):
        return iter(self._values_list)


class _FakeCudfSeries:
    def __init__(self, values: Any, name: Optional[str] = None) -> None:
        self._series = pd.Series(list(values), name=name)

    def dropna(self) -> pd.Series:
        return self._series.dropna()

    def unique(self) -> Any:
        return self._series.unique()

    def __len__(self) -> int:
        return len(self._series)

    def __iter__(self):
        return iter(self._series.tolist())


class _FakeCudfDataFrame:
    def __init__(self, data: Any = None, **kwargs: Any) -> None:
        self._frame = pd.DataFrame(data, **kwargs)

    def to_pandas(self) -> pd.DataFrame:
        return pd.DataFrame(self._frame)

    def copy(self) -> "_FakeCudfDataFrame":
        return _FakeCudfDataFrame(self._frame.copy())

    @property
    def columns(self) -> Any:
        return self._frame.columns

    def __len__(self) -> int:
        return len(self._frame)


def _fake_cudf_module() -> types.ModuleType:
    module = types.ModuleType("cudf")
    module.DataFrame = _FakeCudfDataFrame  # type: ignore[attr-defined]
    module.Series = _FakeCudfSeries  # type: ignore[attr-defined]
    module.Index = _FakeCudfIndex  # type: ignore[attr-defined]
    module.__version__ = "25.02.02"
    return module


@pytest.fixture()
def fake_cudf(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    module = _fake_cudf_module()
    monkeypatch.setitem(sys.modules, "cudf", module)
    return module


def test_is_cudf_object_reads_sys_modules_without_importing_cudf(monkeypatch: pytest.MonkeyPatch, fake_cudf: types.ModuleType) -> None:
    assert is_cudf_object(_FakeCudfDataFrame()) is True
    assert is_cudf_object(_FakeCudfSeries([1])) is True
    assert is_cudf_object(_FakeCudfIndex([1])) is True
    assert is_cudf_object(pd.DataFrame({"a": [1]})) is False
    assert is_cudf_series(_FakeCudfSeries([1])) is True
    # module present but without the three types -> not a cuDF module
    monkeypatch.setitem(sys.modules, "cudf", types.ModuleType("cudf"))
    assert is_cudf_object(_FakeCudfDataFrame()) is False
    # no cudf module at all -> False, never an import attempt
    monkeypatch.delitem(sys.modules, "cudf", raising=False)
    assert is_cudf_object(_FakeCudfDataFrame()) is False
    assert "cudf" not in sys.modules


def test_dataframe_utils_cudf_branches(fake_cudf: types.ModuleType) -> None:
    template = _FakeCudfDataFrame({"a": [1]})
    assert du.is_cudf_obj(template) is True
    assert du.is_cudf_obj(pd.DataFrame({"a": [1]})) is False
    built = du.df_cons(template, {"a": [1, 2]})
    assert isinstance(built, _FakeCudfDataFrame) and list(built.to_pandas()["a"]) == [1, 2]
    pd_built = du.df_cons(pd.DataFrame({"a": [1]}), {"a": [1, 2]})
    assert isinstance(pd_built, pd.DataFrame)
    values = du.series_values(_FakeCudfSeries([1, None, 2]))
    assert isinstance(values, _FakeCudfIndex) and list(values) == [1, 2]
    index_values = du.series_values(_FakeCudfIndex([3, None, 3, 4]))
    assert isinstance(index_values, _FakeCudfIndex) and list(index_values) == [3, 4]
    assert list(du.domain_empty(template)) == []
    assert isinstance(du.domain_empty(template), _FakeCudfIndex)
    assert list(du.domain_empty(pd.DataFrame({"a": [1]}))) == []
    same = du.domain_from_values(_FakeCudfIndex([5, 6]))
    assert same is not None and list(same) == [5, 6]
    from_series = du.domain_from_values(_FakeCudfSeries([5, 6]))
    assert isinstance(from_series, _FakeCudfIndex)
    from_template = du.domain_from_values([7, 8], template=template)
    assert isinstance(from_template, _FakeCudfIndex) and list(from_template) == [7, 8]
    assert isinstance(du.domain_from_values(pd.Index([7, 8])), pd.Index)


def test_embed_utils_cudf_nodes_and_edges_conversion(fake_cudf: types.ModuleType) -> None:
    graph = object.__new__(embed_utils.HeterographEmbedModuleMixin)
    graph._nodes = _FakeCudfDataFrame({"id": [0, 1]})
    graph._edges = _FakeCudfDataFrame({"s": [0], "d": [1]})
    with pytest.raises(AttributeError):
        embed_utils.HeterographEmbedModuleMixin.embed(graph, relation="r", inplace=True)
    assert isinstance(graph._nodes, pd.DataFrame) and list(graph._nodes["id"]) == [0, 1]
    assert isinstance(graph._edges, pd.DataFrame) and list(graph._edges["s"]) == [0]


def _graph_for_predict_links() -> Any:
    graph = object.__new__(embed_utils.HeterographEmbedModuleMixin)
    graph._node2id = {"a": 0, "b": 1}
    graph._relation2id = {"r": 0}
    return graph


def test_embed_utils_predict_links_cudf_source_relation_destination(fake_cudf: types.ModuleType) -> None:
    frame = _FakeCudfDataFrame({"source": ["a", "b"]})
    for kwargs in (
        {"source": frame, "relation": None, "destination": None},
        {"source": None, "relation": frame, "destination": None},
        {"source": None, "relation": None, "destination": frame},
    ):
        graph = _graph_for_predict_links()
        with pytest.raises(Exception):
            embed_utils.HeterographEmbedModuleMixin.predict_links(graph, **kwargs)


def test_enumerator_to_pandas_cudf_branch(fake_cudf: types.ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    converted = enumerator._to_pandas(_FakeCudfDataFrame({"a": [1, 2]}))
    assert isinstance(converted, pd.DataFrame) and list(converted["a"]) == [1, 2]
    frame = pd.DataFrame({"a": [1]})
    copied = enumerator._to_pandas(frame)
    assert copied is not frame and list(copied["a"]) == [1]
    # cudf absent -> the cudf branch is skipped and the duck-typed to_pandas path runs
    monkeypatch.delitem(sys.modules, "cudf", raising=False)
    converted2 = enumerator._to_pandas(_FakeCudfDataFrame({"a": [3]}))
    assert isinstance(converted2, pd.DataFrame) and list(converted2["a"]) == [3]
