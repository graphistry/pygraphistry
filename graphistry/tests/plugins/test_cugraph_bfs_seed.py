"""Tests for the numeric BFS seed under cuGraph's non-renumbered _ensure_args rule."""
from __future__ import annotations

import builtins
import gc
import logging
import sys
import types
import weakref
from typing import Any, Optional

import numpy as np
import pandas as pd
import pytest

import graphistry
from graphistry.plugins import cugraph as CG
from graphistry.compute.ast import call as gfql_call

VERSIONS = ("25.02", "26.x")
REFUSALS = {
    "25.02": ("A provided vertex was not valid",),
    "26.x": ("one or more vertices are invalid. Call the method has_vertex ", "to identify the invalid vertices"),
}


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

    def is_numeric_dtype(series: Any) -> bool:
        return bool(pd.api.types.is_numeric_dtype(series.dtype))

    api_types.is_numeric_dtype = is_numeric_dtype  # type: ignore[attr-defined]
    module.api = api  # type: ignore[attr-defined]
    api.types = api_types  # type: ignore[attr-defined]
    return module


class _Harness:
    """Fake cuGraph modelling bfs _ensure_args for int (non-renumbered) and string (renumbered) ids.

    version "25.02": the start vertex must appear in BOTH edgelist columns (source-only and isolated seeds refused,
    message "A provided vertex was not valid"). version "26.x": a source-only start is accepted natively, an
    isolated or absent seed is refused with the two-argument message ("one or more vertices are invalid. Call the
    method has_vertex ", "to identify the invalid vertices").
    """

    def __init__(self, version: str = "25.02", bfs_error: Exception | None = None) -> None:
        self.version = version
        self.bfs_error = bfs_error
        self.edge_dtypes: list = []
        self.edge_kinds: list = []
        self.solver_calls: list = []
        self.raised: list = []

    def make_module(self) -> types.ModuleType:
        harness = self
        module = types.ModuleType("cugraph")

        class Graph:
            def __init__(self, directed: bool = True) -> None:
                self.directed = directed
                self.src: list = []
                self.dst: list = []
                self.vertices = None
                self.edge_dtype = None

            def from_cudf_edgelist(self, df: Any, source: str = "source", destination: str = "target", **kwargs: Any) -> None:
                harness.edge_dtypes.append(str(df[source].dtype))
                is_numeric = bool(pd.api.types.is_numeric_dtype(df[source].dtype))
                is_string = bool(pd.api.types.is_string_dtype(df[source].dtype))
                harness.edge_kinds.append("numeric" if is_numeric else ("string" if is_string else "other"))
                self.edge_dtype = str(df[source].dtype)
                self.src = list(df[source].tolist())
                self.dst = list(df[destination].tolist())

            def from_pandas_edgelist(self, df: Any, source: str = "source", destination: str = "target", **kwargs: Any) -> None:
                self.from_cudf_edgelist(df, source, destination)

            def add_nodes_from(self, values: Any) -> None:
                self.vertices = list(values)

            def is_multi_gpu(self) -> bool:
                return False

        def _start_values(value: Any) -> list:
            if hasattr(value, "tolist"):
                value = value.tolist()
            if isinstance(value, (list, tuple, np.ndarray)):
                return list(value)
            return [value]

        def refuse(error: Exception) -> None:
            harness.raised.append(error)
            raise error

        def bfs(graph: Any, start: Any = 0, **kwargs: Any) -> Any:
            harness.solver_calls.append("bfs")
            values = _start_values(start)
            renumbered = graph.edge_dtype not in ("int32", "int64")

            def key(value: Any) -> Any:
                return str(value) if renumbered else value

            keys = [key(v) for v in values]
            if harness.bfs_error is not None and not renumbered:
                refuse(harness.bfs_error)
            if renumbered:
                endpoints = {key(v) for v in (set(graph.src) | set(graph.dst))}
                if any(k not in endpoints for k in keys):
                    refuse(ValueError(*REFUSALS[harness.version]))
            elif harness.version == "25.02":
                for k in keys:
                    if k not in set(graph.src) or k not in set(graph.dst):
                        refuse(ValueError(*REFUSALS["25.02"]))
            else:
                endpoints = set(graph.src) | set(graph.dst)
                for k in keys:
                    if k not in endpoints:
                        refuse(ValueError(*REFUSALS["26.x"]))
            vertices = list(graph.vertices) if graph.vertices is not None else sorted(set(graph.src) | set(graph.dst))
            adjacency: dict = {}
            for s_edge, d_edge in zip(graph.src, graph.dst):
                adjacency.setdefault(key(s_edge), []).append(key(d_edge))
            first = keys[0]
            dist = {first: 0}
            queue = [first]
            while queue:
                node = queue.pop(0)
                for other in adjacency.get(node, []):
                    if other not in dist:
                        dist[other] = dist[node] + 1
                        queue.append(other)
            # cuGraph hands back the ids it was given: text stays text, renumbered integers stay integers
            integers = graph.edge_dtype.startswith(("int", "uint"))
            out_vertices = [str(v) for v in vertices] if renumbered and not integers else vertices
            return _FakeCudfFrame({
                "vertex": out_vertices,
                "distance": pd.array([dist.get(key(v)) for v in vertices], dtype="Int64"),
                "predecessor": pd.array([None] * len(vertices), dtype="Int64"),
            })

        module.Graph = Graph  # type: ignore[attr-defined]
        module.bfs = bfs  # type: ignore[attr-defined]
        return module


@pytest.fixture(autouse=True)
def _fake_cudf_module(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "cudf", _fake_cudf())
    monkeypatch.setitem(sys.modules, "cudf.api", sys.modules["cudf"].api)
    monkeypatch.setitem(sys.modules, "cudf.api.types", sys.modules["cudf"].api.types)


def _install(monkeypatch: pytest.MonkeyPatch, harness: _Harness) -> None:
    monkeypatch.setitem(sys.modules, "cugraph", harness.make_module())


def _graph(src: Any, dst: Any) -> Any:
    nodes = _FakeCudfFrame({"id": np.arange(6, dtype=np.int64)})
    edges = _FakeCudfFrame({"s": np.asarray(src, dtype=np.int64), "d": np.asarray(dst, dtype=np.int64)})
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


def _distances(result: Any) -> dict:
    return {int(i): d for i, d in zip(result._nodes["id"], result._nodes["bfs"])}


@pytest.mark.parametrize("version", VERSIONS)
def test_source_only_seed_works_on_the_numeric_path(monkeypatch: pytest.MonkeyPatch, version: str) -> None:
    harness = _Harness(version=version)
    _install(monkeypatch, harness)
    graph = _graph([0, 1, 2, 3], [1, 2, 3, 2])  # seed 0 is a source only
    result = graph.compute_cugraph("bfs", params={"start": 0})
    if version == "25.02":
        # one refused numeric attempt plus one numeric rebuild with the self-loop; no string coercion
        assert harness.edge_dtypes == ["int64", "int64"]
        assert harness.solver_calls == ["bfs", "bfs"]
    else:
        # cuGraph 26.x accepts a source-only start natively: one build, one bfs, no rebuild
        assert harness.edge_dtypes == ["int64"]
        assert harness.solver_calls == ["bfs"]
    assert list(result._nodes["id"]) == [0, 1, 2, 3, 4, 5]
    dist = _distances(result)
    assert dist[0] == 0 and dist[1] == 1 and dist[2] == 2 and dist[3] == 3


@pytest.mark.parametrize("version", VERSIONS)
def test_isolated_node_table_seed_works_on_the_numeric_path(monkeypatch: pytest.MonkeyPatch, version: str) -> None:
    harness = _Harness(version=version)
    _install(monkeypatch, harness)
    graph = _graph([1, 2], [2, 1])  # seed 0 is in the node table only
    result = graph.compute_cugraph("bfs", params={"start": 0})
    # one refused numeric attempt plus one numeric rebuild with the self-loop; no string coercion
    assert harness.edge_dtypes == ["int64", "int64"]
    assert harness.solver_calls == ["bfs", "bfs"]
    dist = _distances(result)
    assert dist[0] == 0 and pd.isna(dist[1]) and pd.isna(dist[2])


@pytest.mark.parametrize("version", VERSIONS)
def test_seed_absent_from_edges_and_nodes_raises_without_string_coercion(monkeypatch: pytest.MonkeyPatch, version: str) -> None:
    harness = _Harness(version=version)
    _install(monkeypatch, harness)
    graph = _graph([0, 1], [1, 2])
    with pytest.raises(ValueError) as excinfo:
        graph.compute_cugraph("bfs", params={"start": 9})
    assert excinfo.value is harness.raised[0]  # cuGraph's own exception object, not a rewritten one
    assert type(excinfo.value) is ValueError
    assert excinfo.value.args == REFUSALS[version]
    assert harness.edge_dtypes == ["int64"]  # one attempt, no rebuild, no string coercion
    assert harness.solver_calls == ["bfs"]


class _CuGraphSubclassError(ValueError):
    pass


@pytest.mark.parametrize("version", VERSIONS)
def test_absent_seed_keeps_whatever_error_cugraph_raised(monkeypatch: pytest.MonkeyPatch, version: str) -> None:
    error = _CuGraphSubclassError("some other bfs complaint", 7)
    harness = _Harness(version=version, bfs_error=error)
    _install(monkeypatch, harness)
    with pytest.raises(ValueError) as excinfo:
        _graph([0, 1], [1, 2]).compute_cugraph("bfs", params={"start": 9})
    assert excinfo.value is error
    assert excinfo.value.args == ("some other bfs complaint", 7)
    assert harness.edge_kinds == ["numeric"]


@pytest.mark.parametrize("version", VERSIONS)
def test_gfql_route_bfs_seed_cases(monkeypatch: pytest.MonkeyPatch, version: str) -> None:
    harness = _Harness(version=version)
    _install(monkeypatch, harness)
    query = [gfql_call("compute_cugraph", {"alg": "bfs", "params": {"start": 0}})]
    source_only = _graph([0, 1, 2, 3], [1, 2, 3, 2])
    result = source_only.gfql(query, engine="cudf")
    assert set(harness.edge_dtypes) == {"int64"}  # numeric path only, no string coercion
    assert _distances(result)[3] == 3
    isolated = _graph([1, 2], [2, 1])
    result2 = isolated.gfql(query, engine="cudf")
    assert set(harness.edge_dtypes) == {"int64"}
    assert _distances(result2)[0] == 0
    assert pd.isna(_distances(result2)[1])
    from graphistry.compute.exceptions import GFQLCallExecutionError

    with pytest.raises(GFQLCallExecutionError) as excinfo:
        _graph([0, 1], [1, 2]).gfql([gfql_call("compute_cugraph", {"alg": "bfs", "params": {"start": 9}})],
                                    engine="cudf")
    assert all(part in str(excinfo.value) for part in REFUSALS[version])
    assert set(harness.edge_dtypes) == {"int64"}  # one numeric attempt, no string coercion


@pytest.mark.parametrize("version", VERSIONS)
def test_isolated_seed_distance_zero_and_unreachable_matches_a_reachable_seed(monkeypatch: pytest.MonkeyPatch, version: str) -> None:
    harness = _Harness(version=version)
    _install(monkeypatch, harness)
    reference = _graph([0, 1, 2, 3], [1, 0, 3, 2])  # seed 0 in both endpoints, component {2,3} unreachable
    ref_dist = _distances(reference.compute_cugraph("bfs", params={"start": 0}))
    assert ref_dist[0] == 0 and ref_dist[1] == 1
    assert pd.isna(ref_dist[2]) and pd.isna(ref_dist[3])
    isolated = _graph([1, 2], [2, 1])  # seed 0 in the node table only
    dist = _distances(isolated.compute_cugraph("bfs", params={"start": 0}))
    assert dist[0] == 0
    assert pd.isna(dist[1]) and pd.isna(dist[2])
    for key in (1, 2):
        assert bool(pd.isna(dist[key])) == bool(pd.isna(ref_dist[2]))


@pytest.mark.parametrize("version", VERSIONS)
def test_list_start_behaves_as_on_develop(monkeypatch: pytest.MonkeyPatch, version: str) -> None:
    from graphistry.plugins import cugraph as CG

    harness = _Harness(version=version)
    _install(monkeypatch, harness)
    graph = _graph([0, 1, 2, 3], [1, 2, 3, 2])  # scalar seed 0 is source-only
    seen = []
    original = CG._to_cugraph_build

    def spy(self: Any, *args: Any, **kwargs: Any) -> Any:
        seen.append(kwargs.get("extra_self_loop"))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(CG, "_to_cugraph_build", spy)
    assert CG._bfs_seed_adjustment(graph, {"start": [0]}) == ("ok", None)
    result = graph.compute_cugraph("bfs", params={"start": [0]})
    if version == "25.02":
        assert seen == [None, None]  # initial build + string retry build; never a self-loop
        assert harness.edge_dtypes[0] == "int64"
        assert harness.edge_kinds == ["numeric", "string"]  # develop's numeric-to-string retry
    else:
        assert seen == [None]  # 26.x accepts the source-only start natively
        assert harness.edge_dtypes[0] == "int64"
        assert harness.edge_kinds == ["numeric"]
    assert _distances(result)[0] == 0


@pytest.mark.parametrize("version", VERSIONS)
def test_series_start_behaves_as_on_develop(monkeypatch: pytest.MonkeyPatch, version: str) -> None:
    from graphistry.plugins import cugraph as CG

    harness = _Harness(version=version)
    _install(monkeypatch, harness)
    cudf = sys.modules["cudf"]
    graph = _graph([0, 1, 2, 3], [1, 2, 3, 2])
    start = cudf.Series([0])
    assert CG._bfs_seed_adjustment(graph, {"start": start}) == ("ok", None)
    seen = []
    original = CG._to_cugraph_build

    def spy(self: Any, *args: Any, **kwargs: Any) -> Any:
        seen.append(kwargs.get("extra_self_loop"))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(CG, "_to_cugraph_build", spy)
    result = graph.compute_cugraph("bfs", params={"start": start})
    if version == "25.02":
        assert seen == [None, None]
        assert harness.edge_kinds == ["numeric", "string"]
    else:
        assert seen == [None]
        assert harness.edge_kinds == ["numeric"]
    assert harness.edge_dtypes[0] == "int64"
    assert _distances(result)[0] == 0


@pytest.mark.parametrize("version", VERSIONS)
def test_caller_supplied_graph_behaves_as_on_develop(monkeypatch: pytest.MonkeyPatch, version: str) -> None:
    from graphistry.plugins import cugraph as CG

    harness = _Harness(version=version)
    _install(monkeypatch, harness)
    cudf = sys.modules["cudf"]
    cugraph = sys.modules["cugraph"]
    graph = _graph([0, 1, 2, 3], [1, 2, 3, 2])
    edges = cudf.DataFrame({"s": np.asarray([0, 1, 2, 3], dtype=np.int64),
                            "d": np.asarray([1, 2, 3, 2], dtype=np.int64)})
    G = cugraph.Graph(directed=True)
    G.from_cudf_edgelist(edges, source="s", destination="d")
    G.add_nodes_from(list(range(6)))
    if version == "25.02":
        with pytest.raises(ValueError) as excinfo:
            graph.compute_cugraph("bfs", params={"start": 0}, G=G)
        assert type(excinfo.value) is ValueError
        assert "A provided vertex was not valid" in str(excinfo.value)
    else:
        result = graph.compute_cugraph("bfs", params={"start": 0}, G=G)
        assert _distances(result)[0] == 0


def test_non_integer_id_graph_is_left_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    from graphistry.plugins import cugraph as CG

    harness = _Harness()
    _install(monkeypatch, harness)
    nodes = _FakeCudfFrame({"id": pd.Series(["a", "b", "c"], dtype=object)})
    edges = _FakeCudfFrame({
        "s": pd.Series(["a", "b"], dtype=object),
        "d": pd.Series(["b", "c"], dtype=object),
    })
    graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    assert CG._bfs_seed_adjustment(graph, {"start": "a"}) == ("ok", None)
    seen = []
    original = CG._to_cugraph_build

    def spy(self: Any, *args: Any, **kwargs: Any) -> Any:
        seen.append(kwargs.get("extra_self_loop"))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(CG, "_to_cugraph_build", spy)
    result = graph.compute_cugraph("bfs", params={"start": "a"})
    assert seen == [None]
    assert list(result._nodes["id"]) == ["a", "b", "c"]
    dist = dict(zip(result._nodes["id"].tolist(), result._nodes["bfs"].tolist()))
    assert dist["a"] == 0 and dist["b"] == 1 and dist["c"] == 2


def test_foreign_or_dask_edge_frame_is_left_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    from graphistry.plugins import cugraph as CG

    harness = _Harness()
    _install(monkeypatch, harness)
    graph = _graph([0, 1, 2, 3], [1, 2, 3, 2])

    class DaskLike:
        pass

    graph._edges = DaskLike()
    assert CG._is_cudf_or_pandas_frame(graph._edges) is False
    assert CG._bfs_seed_adjustment(graph, {"start": 0}) == ("ok", None)
    assert CG._bfs_seed_adjustment(graph, {"start": 9}) == ("ok", None)


@pytest.mark.parametrize("version", VERSIONS)
def test_unrelated_bfs_valueerror_falls_back_to_the_string_retry(monkeypatch: pytest.MonkeyPatch, version: str) -> None:
    harness = _Harness(version=version, bfs_error=ValueError("cuGraph: something unrelated to the seed"))
    _install(monkeypatch, harness)
    graph = _graph([0, 1, 2, 3], [1, 0, 3, 2])  # seed 0 is in both endpoint columns
    result = graph.compute_cugraph("bfs", params={"start": 0})
    assert harness.edge_kinds == ["numeric", "string"]  # seed classification does not fire; string retry applies
    assert _distances(result)[0] == 0


@pytest.mark.parametrize("version", VERSIONS)
def test_the_core_function_handles_the_seed_too(monkeypatch: pytest.MonkeyPatch, version: str) -> None:
    """Outside compute_cugraph the library's error is not marked; the numeric seed handling must still see it."""
    harness = _Harness(version=version)
    _install(monkeypatch, harness)
    result = CG.compute_cugraph_core(_graph([1, 2], [2, 1]), "bfs", params={"start": 0})
    assert harness.edge_dtypes == ["int64", "int64"] and _distances(result)[0] == 0

    absent = _Harness(version=version)
    _install(monkeypatch, absent)
    with pytest.raises(ValueError) as excinfo:
        CG.compute_cugraph_core(_graph([0, 1], [1, 2]), "bfs", params={"start": 9})
    assert excinfo.value is absent.raised[0]


@pytest.mark.parametrize("seed", [9, 0], ids=["absent-seed", "retry-fails"])
def test_a_handled_bfs_error_frees_the_graphs_without_a_gc_pass(monkeypatch: pytest.MonkeyPatch, seed: int) -> None:
    _install(monkeypatch, _Harness(version="25.02"))

    def always_refuse(graph: Any, **kwargs: Any) -> Any:  # keeps no reference to what it raises
        raise ValueError(*REFUSALS["25.02"])

    monkeypatch.setattr(sys.modules["cugraph"], "bfs", always_refuse)
    built: list = []
    graph_class = sys.modules["cugraph"].Graph
    original_init = graph_class.__init__

    def tracked_init(self: Any, *args: Any, **kwargs: Any) -> None:
        original_init(self, *args, **kwargs)
        built.append(weakref.ref(self))

    monkeypatch.setattr(graph_class, "__init__", tracked_init)
    graph = _graph([0, 1, 2, 3], [1, 0, 3, 2])
    logging.disable(logging.CRITICAL)  # a captured log record would keep the traceback alive
    gc.disable()
    try:
        try:
            graph.compute_cugraph("bfs", params={"start": seed})
        except ValueError:
            pass
        else:
            raise AssertionError("expected the cuGraph error")
        assert built and [ref() for ref in built] == [None] * len(built)
    finally:
        gc.enable()
        logging.disable(logging.NOTSET)


@pytest.mark.parametrize("error", [ImportError, RuntimeError, AttributeError])
def test_a_cudf_that_cannot_be_imported_holds_no_frames(monkeypatch, error):
    plain_import = builtins.__import__

    def broken(name, *args, **kwargs):
        if name == "cudf":
            raise error("broken cuDF install")
        return plain_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", broken)
    monkeypatch.delitem(sys.modules, "cudf", raising=False)

    assert CG._is_cudf_or_pandas_frame(object()) is False
    assert CG._is_cudf_or_pandas_frame(pd.DataFrame()) is True


@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("start", ["3", 3.0, 3.5, True, "nope"], ids=repr)
def test_a_start_that_is_not_an_integer_behaves_as_on_develop(
    monkeypatch: pytest.MonkeyPatch, version: str, start: Any
) -> None:
    harness = _Harness(version)
    _install(monkeypatch, harness)
    graph = _graph([0, 1, 2, 3], [1, 2, 0, 0])

    assert CG._bfs_seed_adjustment(graph, {"start": start}) == ("ok", None)


@pytest.mark.parametrize("version", VERSIONS)
def test_a_text_start_on_integer_ids_is_still_answered(monkeypatch: pytest.MonkeyPatch, version: str) -> None:
    harness = _Harness(version)
    _install(monkeypatch, harness)

    out = _graph([0, 1, 2, 3], [1, 2, 0, 0]).compute_cugraph("bfs", params={"start": "3"})

    assert {i: int(d) for i, d in _distances(out).items() if pd.notna(d)} == {3: 0, 0: 1, 1: 2, 2: 3}


@pytest.mark.parametrize("dtype, base", [(np.int32, 0), (np.int64, 2**62), (np.uint64, 2**63)])
def test_the_added_row_keeps_the_id_type(monkeypatch: pytest.MonkeyPatch, dtype: Any, base: int) -> None:
    harness = _Harness("25.02")
    _install(monkeypatch, harness)
    nodes = _FakeCudfFrame({"id": np.asarray([base + i for i in range(6)], dtype=dtype)})
    edges = _FakeCudfFrame({
        "s": np.asarray([base, base + 1, base + 2], dtype=dtype),
        "d": np.asarray([base + 1, base + 2, base], dtype=dtype),
    })
    graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d")

    out = graph.compute_cugraph("bfs", params={"start": base + 5})  # on no edge

    assert harness.edge_dtypes == [dtype.__name__, dtype.__name__]
    assert {i: int(d) for i, d in _distances(out).items() if pd.notna(d)} == {base + 5: 0}


@pytest.mark.parametrize("version", VERSIONS)
def test_an_endpoint_missing_from_a_partial_node_table_is_still_a_start(
    monkeypatch: pytest.MonkeyPatch, version: str
) -> None:
    harness = _Harness(version)
    _install(monkeypatch, harness)
    full = _graph([0, 1, 2, 3], [1, 2, 0, 0])
    partial = full.nodes(_FakeCudfFrame({"id": np.asarray([0, 1], dtype=np.int64)}), "id")

    assert CG._bfs_seed_adjustment(partial, {"start": 3}) == ("loop", 3)
    out = partial.compute_cugraph("bfs", params={"start": 3})
    assert {i: int(d) for i, d in _distances(out).items() if pd.notna(d)} == {0: 1, 1: 2}


@pytest.mark.parametrize("start", [True, np.bool_(True), np.float32(3), b"3"], ids=repr)
def test_no_other_type_counts_as_an_integer_start(start: Any) -> None:
    assert CG._bfs_seed_adjustment(_graph([0, 1], [1, 0]), {"start": start}) == ("ok", None)


def test_i_start_is_read_like_start() -> None:
    assert CG._bfs_seed_adjustment(_graph([0, 1, 2], [1, 2, 1]), {"i_start": 0}) == ("loop", 0)


def _loads(monkeypatch: pytest.MonkeyPatch, harness: _Harness) -> list:
    """Every graph load from here on: whether directed, and the column types it was given."""
    _install(monkeypatch, harness)
    graph_class = sys.modules["cugraph"].Graph
    real = graph_class.from_cudf_edgelist
    seen: list = []

    def recording(graph: Any, frame: Any, *args: Any, **kwargs: Any) -> None:
        seen.append((graph.directed, {str(c): str(t) for c, t in frame.dtypes.items()}))
        real(graph, frame, *args, **kwargs)

    monkeypatch.setattr(graph_class, "from_cudf_edgelist", recording)
    return seen


@pytest.mark.parametrize("directed", [True, False])
def test_the_added_row_keeps_the_weight_type_and_the_direction(monkeypatch: pytest.MonkeyPatch, directed: bool) -> None:
    seen = _loads(monkeypatch, _Harness("25.02"))
    graph = _graph([0, 1, 2], [1, 2, 1])
    graph = graph.edges(graph._edges.assign(w=np.asarray([1, 2, 3], dtype=np.float32))).bind(edge_weight="w")

    graph.compute_cugraph("bfs", params={"start": 0}, directed=directed)

    assert seen == [(directed, {"s": "int64", "d": "int64", "w": "float32"})] * 2


def test_a_start_too_large_for_the_edge_ids_widens_them_and_loses_none(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _loads(monkeypatch, _Harness("25.02"))
    nodes = _FakeCudfFrame({"id": np.asarray([0, 1, 2, 2**40], dtype=np.int64)})
    edges = _FakeCudfFrame({"s": np.asarray([0, 1, 2], dtype=np.int32), "d": np.asarray([1, 2, 0], dtype=np.int32)})

    out = graphistry.nodes(nodes, "id").edges(edges, "s", "d").compute_cugraph("bfs", params={"start": 2**40})

    assert seen[-1][1] == {"s": "int64", "d": "int64"}
    assert {i: int(d) for i, d in _distances(out).items() if pd.notna(d)} == {2**40: 0}


def test_a_start_no_added_row_could_hold_is_left_to_develop() -> None:
    nodes = _FakeCudfFrame({"id": np.asarray([-1, 0, 1], dtype=np.int64)})
    edges = _FakeCudfFrame({"s": np.asarray([0, 1], dtype=np.uint64), "d": np.asarray([1, 0], dtype=np.uint64)})

    assert CG._bfs_seed_adjustment(graphistry.nodes(nodes, "id").edges(edges, "s", "d"), {"start": -1}) == ("ok", None)


def test_a_cudf_without_a_dataframe_type_holds_no_frames(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "cudf", types.ModuleType("cudf"))  # as a stray namespace package imports

    assert CG._is_cudf_or_pandas_frame(object()) is False  # type: ignore[arg-type]


@pytest.mark.parametrize("dtype, value, typed", [
    (np.uint64, 2**63 + 5, "uint64"),  # past int64: cuDF builds no column from such a Python int
    (np.int32, 7, "int32"),
    (np.int32, 2**40, "int64"),  # too narrow a signed type is left to widen
    (np.float32, 0, "float32"),  # a weight
])
def test_each_value_of_the_added_row_is_typed_before_the_frame_is_built(dtype: Any, value: int, typed: str) -> None:
    out = CG._one_value(_FakeCudfSeries(np.asarray([1], dtype=dtype)), value)

    assert isinstance(out, np.ndarray) and str(out.dtype) == typed and out[0] == value


def test_an_extension_type_column_keeps_its_type() -> None:
    out = CG._one_value(_FakeCudfSeries(pd.array([1], dtype="UInt64")), 2**63 + 5)

    assert str(out.dtype) == "UInt64" and out[0] == 2**63 + 5


@pytest.mark.parametrize("dtype, value, holds, can_add, typed", [
    ("Int32", 2**40, False, True, "int64"),
    ("UInt64", -1, False, False, None),
    ("Int64", 2**63, False, False, None),
    ("UInt64", 2**63 + 5, True, True, "UInt64"),
])
def test_nullable_integer_extension_bounds(dtype: str, value: int, holds: bool, can_add: bool, typed: Optional[str]) -> None:
    column = _FakeCudfSeries(pd.array([0], dtype=dtype))

    assert CG._type_holds(column, value) is holds
    assert CG._a_row_can_hold(column, value) is can_add
    if typed is not None:
        out = CG._one_value(column, value)
        assert str(out.dtype) == typed and out[0] == value


def test_pyarrow_integer_extension_bounds() -> None:
    pa = pytest.importorskip("pyarrow")
    column = _FakeCudfSeries(pd.array([0], dtype=pd.ArrowDtype(pa.int32())))

    assert CG._type_holds(column, 2**40) is False
    assert CG._a_row_can_hold(column, 2**40) is True
    out = CG._one_value(column, 2**40)
    assert str(out.dtype) == "int64" and out[0] == 2**40


@pytest.mark.parametrize("dtype, value", [(np.int32, 2**40), (np.uint64, -1), (np.int64, 2**63)])
def test_a_value_the_column_cannot_hold_is_not_compared(dtype: Any, value: int) -> None:
    assert CG._any_equals(_FakeCudfSeries(np.asarray([0, 1], dtype=dtype)), value) is False
