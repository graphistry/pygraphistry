"""
Tests for native igraph/cugraph shortest-path backends.

Structure:
- Unit tests for igraph_shortest_path_distances (skipped if igraph not installed)
- Unit tests for try_native_shortest_path fallback behavior
- Integration tests: shortestPath Cypher queries produce correct results
  via igraph, and match BFS fallback output
"""

from __future__ import annotations

import sys
import types
from decimal import Decimal
from typing import cast
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from graphistry.compute.gfql.same_path.native_shortest_path import (
    cugraph_shortest_path_distances,
    igraph_shortest_path_distances,
    try_native_shortest_path,
)
from graphistry.Engine import Engine
from graphistry.compute.gfql.identifiers import WALK_FROM_COL, WALK_TO_COL
from graphistry.tests.gpu_lanes import CUDF_LANE, requires_cudf
from graphistry.tests.test_compute import CGFull

# ---------------------------------------------------------------------------
# Test graph helpers (mirrors pattern in test_lowering.py)
# ---------------------------------------------------------------------------

class _TestGraph(CGFull):
    _dgl_graph = None

    def search_graph(self, query, scale=0.5, top_n=100, thresh=5000, broader=False, inplace=False):
        raise NotImplementedError

    def search(self, query, cols=None, thresh=5000, fuzzy=True, top_n=10):
        raise NotImplementedError

    def embed(self, relation, *args, **kwargs):
        raise NotImplementedError


def _mk_graph(nodes_df: pd.DataFrame, edges_df: pd.DataFrame) -> _TestGraph:
    return cast(_TestGraph, _TestGraph().nodes(nodes_df, "id").edges(edges_df, "s", "d"))


def _chain_graph() -> _TestGraph:
    """Linear chain: 1—2—3—4"""
    return _mk_graph(
        pd.DataFrame({"id": [1, 2, 3, 4]}),
        pd.DataFrame({"s": [1, 2, 3], "d": [2, 3, 4]}),
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _step_pairs(frm, to):
    return pd.DataFrame({WALK_FROM_COL: frm, WALK_TO_COL: to})


def _hops(result, src, tgt):
    """Return hop distance for (src, tgt), or None if unreachable/missing."""
    row = result[(result["__sp_source__"] == src) & (result["__sp_target__"] == tgt)]
    if row.empty:
        return None
    v = row.iloc[0]["__sp_hops__"]
    return None if pd.isna(v) else int(v)


# ---------------------------------------------------------------------------
# igraph unit tests
# ---------------------------------------------------------------------------

class TestIgraphShortestPathDistances:
    @pytest.fixture(autouse=True)
    def _require_igraph(self):
        pytest.importorskip("igraph", reason="igraph not installed")

    @pytest.mark.parametrize(
        ("frm", "to", "sources", "targets", "kwargs", "expected"),
        [
            ([1, 2], [2, 3], [1], [2], {"directed": False}, {(1, 2): 1}),
            ([1, 2], [2, 3], [1], [3], {"directed": False}, {(1, 3): 2}),
            ([1], [2], [1], [3], {"directed": False}, {(1, 3): None}),
            ([1], [2], [1], [1], {"min_hops": 0, "directed": False}, {(1, 1): 0}),
            ([1], [2], [1], [1], {"min_hops": 1, "directed": False}, {(1, 1): None}),
            ([1, 1], [2, 1], [1], [1], {"min_hops": 1, "directed": False}, {(1, 1): 1}),
            ([1, 2], [2, 3], [1], [3], {"max_hops": 1, "directed": False}, {(1, 3): None}),
            ([1], [2], [2], [1], {"directed": False}, {(2, 1): 1}),
            ([1], [2], [2], [1], {"directed": True}, {(2, 1): None}),
            ([1, 2, 3], [2, 3, 1], [1, 1, 2], [2, 3, 3], {"directed": False}, {(1, 2): 1, (1, 3): 1, (2, 3): 1}),
            ([1], [2], [99], [2], {"directed": False}, {(99, 2): None}),
            ([1], [2], [1], [99], {"directed": False}, {(1, 99): None}),
        ],
    )
    def test_distance_cases(self, frm, to, sources, targets, kwargs, expected):
        call_kwargs = dict(kwargs)
        result = igraph_shortest_path_distances(
            _step_pairs(frm, to),
            sources,
            targets,
            max_hops=call_kwargs.pop("max_hops", None),
            **call_kwargs,
        )
        for (src, tgt), hops in expected.items():
            assert _hops(result, src, tgt) == hops

    def test_result_schema(self):
        sp = _step_pairs([1], [2])
        result = igraph_shortest_path_distances(sp, [1], [2], max_hops=None, directed=False)
        assert list(result.columns) == ["__sp_source__", "__sp_target__", "__sp_hops__"]
        assert len(result) == 1


# ---------------------------------------------------------------------------
# try_native_shortest_path wrapper tests
# ---------------------------------------------------------------------------

class TestTryNativeShortestPath:

    def test_returns_result_on_pandas_with_igraph(self):
        pytest.importorskip("igraph", reason="igraph not installed")
        sp = _step_pairs([1, 2], [2, 3])
        result = try_native_shortest_path(
            sp, [1], [3], max_hops=None, directed=False, engine=Engine.PANDAS
        )
        assert result is not None
        assert _hops(result, 1, 3) == 2

    def test_reuses_igraph_graph_state_for_same_cache_key(self):
        pytest.importorskip("igraph", reason="igraph not installed")
        sp = _step_pairs([1, 2], [2, 3])
        cache = {}
        result1 = try_native_shortest_path(
            sp, [1], [3], max_hops=None, directed=False, engine=Engine.PANDAS, cache=cache, cache_key=("graph", 1)
        )
        result2 = try_native_shortest_path(
            sp, [2], [3], max_hops=None, directed=False, engine=Engine.PANDAS, cache=cache, cache_key=("graph", 1)
        )
        assert result1 is not None
        assert result2 is not None
        assert _hops(result1, 1, 3) == 2
        assert _hops(result2, 2, 3) == 1
        assert len(cache) == 1

    def test_returns_none_on_cudf_without_cugraph(self):
        sp = _step_pairs([1], [2])
        with patch.dict(sys.modules, {"cugraph": None}):
            result = try_native_shortest_path(
                sp, [1], [2], max_hops=None, directed=False, engine=Engine.CUDF
            )
        assert result is None

    def test_explicit_cugraph_backend_raises_without_cugraph(self):
        sp = _step_pairs([1], [2])
        with patch.dict(sys.modules, {"cugraph": None}), pytest.raises(ImportError):
            try_native_shortest_path(
                sp, [1], [2], max_hops=None, directed=False,
                engine=Engine.CUDF, backend="cugraph",
            )


# ---------------------------------------------------------------------------
# cugraph graph-cache wiring (CPU-testable via fake cudf/cugraph modules)
# ---------------------------------------------------------------------------

class _FakeArrow:
    def __init__(self, values):
        self._values = list(values)

    def tolist(self):
        return self._values


class _FakeCudfSeries:
    def __init__(self, values):
        self._values = list(values)

    def unique(self):
        return _FakeCudfSeries(dict.fromkeys(self._values))

    def isin(self, other):
        members = set(other._values)
        return _FakeCudfSeries([value in members for value in self._values])

    def __getitem__(self, mask):
        if isinstance(mask, _FakeCudfSeries):
            mask = mask._values
        return _FakeCudfSeries([value for value, include in zip(self._values, mask) if include])

    def to_arrow(self):
        return _FakeArrow(self._values)


class _FakeCudfDataFrame:
    def __init__(self, data):
        self._data = {key: list(values) for key, values in data.items()}

    @property
    def columns(self):
        return list(self._data)

    def __getitem__(self, key):
        return _FakeCudfSeries(self._data[key])


class TestCugraphGraphCache:
    """The graph-build side of the cugraph backend is plain CPU logic; fake
    cudf/cugraph modules pin the build-once-per-cache-key contract without a GPU.
    Requests can also exercise the BFS error boundary with an injected backend."""

    def _fake_modules(self, build_log):
        cudf_mod = types.ModuleType("cudf")
        cudf_mod.DataFrame = _FakeCudfDataFrame  # type: ignore[attr-defined]
        cudf_mod.concat = lambda series, ignore_index=False: _FakeCudfSeries(
            value for part in series for value in part._values
        )  # type: ignore[attr-defined]
        cugraph_mod = types.ModuleType("cugraph")

        class _FakeGraph:
            def __init__(self, directed=False):
                self.directed = directed

            def from_cudf_edgelist(self, edges_gdf, source, destination):
                build_log.append((edges_gdf, source, destination, self.directed))

        cugraph_mod.Graph = _FakeGraph  # type: ignore[attr-defined]
        cugraph_mod.bfs = lambda graph, start: None  # type: ignore[attr-defined]
        return {"cudf": cudf_mod, "cugraph": cugraph_mod}

    def test_same_cache_key_builds_graph_once(self):
        build_log: list = []
        sp = _step_pairs([1, 2], [2, 3])
        cache: dict = {}
        with patch.dict(sys.modules, self._fake_modules(build_log)):
            result1 = cugraph_shortest_path_distances(
                sp, [], [], max_hops=None, directed=True, cache=cache, cache_key="g1"
            )
            result2 = cugraph_shortest_path_distances(
                sp, [], [], max_hops=None, directed=True, cache=cache, cache_key="g1"
            )
        assert len(build_log) == 1
        assert list(cache) == [("cugraph", "g1", True)]
        # empty request -> empty result frame with the canonical schema
        assert result1.columns == ["__sp_source__", "__sp_target__", "__sp_hops__"]
        assert result2.columns == ["__sp_source__", "__sp_target__", "__sp_hops__"]

    def test_graph_built_from_step_pairs_with_directedness(self):
        build_log: list = []
        sp = _step_pairs([1, 2], [2, 3])
        with patch.dict(sys.modules, self._fake_modules(build_log)):
            cugraph_shortest_path_distances(
                sp, [], [], max_hops=None, directed=False, cache={}, cache_key="g1"
            )
        edges_gdf, source, destination, directed = build_log[0]
        assert edges_gdf._data == {"src": [1, 2], "dst": [2, 3]}
        assert (source, destination) == ("src", "dst")
        assert directed is False

    def test_no_cache_key_builds_graph_every_call(self):
        build_log: list = []
        sp = _step_pairs([1], [2])
        with patch.dict(sys.modules, self._fake_modules(build_log)):
            cugraph_shortest_path_distances(sp, [], [], max_hops=None, directed=True)
            cugraph_shortest_path_distances(sp, [], [], max_hops=None, directed=True)
        assert len(build_log) == 2

    def test_distinct_cache_keys_build_separate_graphs(self):
        build_log: list = []
        cache: dict = {}
        with patch.dict(sys.modules, self._fake_modules(build_log)):
            cugraph_shortest_path_distances(
                _step_pairs([1], [2]), [], [], max_hops=None, directed=True, cache=cache, cache_key="g1"
            )
            cugraph_shortest_path_distances(
                _step_pairs([3], [4]), [], [], max_hops=None, directed=True, cache=cache, cache_key="g2"
            )
        assert len(build_log) == 2
        assert set(cache) == {("cugraph", "g1", True), ("cugraph", "g2", True)}

    def test_present_source_bfs_error_propagates_unchanged(self, monkeypatch):
        build_log: list = []
        bfs_sources: list = []
        sentinel = RuntimeError("injected BFS backend failure")
        modules = self._fake_modules(build_log)

        def fail_bfs(graph, start):
            bfs_sources.append(start)
            raise sentinel

        with patch.dict(sys.modules, modules):
            import cugraph

            monkeypatch.setattr(cugraph, "bfs", fail_bfs)
            with pytest.raises(RuntimeError) as exc_info:
                cugraph_shortest_path_distances(
                    _step_pairs(["source"], ["target"]),
                    ["source"],
                    ["target"],
                    max_hops=None,
                    directed=True,
                    cache={},
                    cache_key="present-source-error",
                )

        assert exc_info.value is sentinel
        assert bfs_sources == ["source"]
        assert len(build_log) == 1


@pytest.mark.skipif(not CUDF_LANE, reason="cuGraph failure semantics require TEST_CUDF=1")
@pytest.mark.parametrize("backend", ["cugraph", "auto"])
def test_present_source_bfs_failure_preserves_explicit_error_and_auto_fallback(monkeypatch, backend):
    cudf = pytest.importorskip("cudf")
    cugraph = pytest.importorskip("cugraph")
    step_pairs = cudf.DataFrame({WALK_FROM_COL: ["source"], WALK_TO_COL: ["target"]})
    sources = cudf.Series(["source"])
    targets = cudf.Series(["target"])
    injected_failure = RuntimeError()
    observed_graphs = []

    def fail_bfs(graph, start):
        observed_graphs.append(graph)
        assert start == "source"
        raise injected_failure

    monkeypatch.setattr(cugraph, "bfs", fail_bfs)

    if backend == "cugraph":
        with pytest.raises(RuntimeError) as exc_info:
            try_native_shortest_path(
                step_pairs,
                sources,
                targets,
                max_hops=None,
                directed=True,
                engine=Engine.CUDF,
                backend="cugraph",
            )
        assert exc_info.value is injected_failure
    else:
        result = try_native_shortest_path(
            step_pairs,
            sources,
            targets,
            max_hops=None,
            directed=True,
            engine=Engine.CUDF,
            backend="auto",
        )
        assert result is None

    assert len(observed_graphs) == 1


@pytest.mark.skipif(not CUDF_LANE, reason="cuGraph shortest paths require TEST_CUDF=1")
def test_cugraph_missing_source_and_repeated_requests_keep_pair_multiplicity(monkeypatch):
    cudf = pytest.importorskip("cudf")
    cugraph = pytest.importorskip("cugraph")
    step_pairs = cudf.DataFrame({WALK_FROM_COL: ["a", "b"], WALK_TO_COL: ["b", "c"]})
    sources = cudf.Series(["absent", "a", "a", "a"])
    targets = cudf.Series(["c", "b", "b", "c"])
    original_bfs = cugraph.bfs
    observed_sources = []

    def record_bfs(graph, start):
        observed_sources.append(start)
        return original_bfs(graph, start=start)

    monkeypatch.setattr(cugraph, "bfs", record_bfs)
    result = cugraph_shortest_path_distances(
        step_pairs,
        sources,
        targets,
        max_hops=None,
        directed=True,
    ).to_pandas()

    assert observed_sources == ["a"]
    assert len(result) == 4
    assert result.loc[(result["__sp_source__"] == "absent"), "__sp_hops__"].isna().all()
    assert result.loc[
        (result["__sp_source__"] == "a") & (result["__sp_target__"] == "b"),
        "__sp_hops__",
    ].tolist() == [1, 1]
    assert result.loc[
        (result["__sp_source__"] == "a") & (result["__sp_target__"] == "c"),
        "__sp_hops__",
    ].tolist() == [2]


@pytest.mark.parametrize("dtype", ["int32", "int64"])
def test_cugraph_unreachable_sentinel_is_null_for_each_distance_dtype(monkeypatch, dtype):
    """cuGraph reports an unreachable vertex as the distance dtype's max; int32's is below 2**31."""
    unique = pd.Series.unique
    monkeypatch.setattr(pd.Series, "unique", lambda self: pd.Series(unique(self), dtype=self.dtype))
    monkeypatch.setattr(pd.Series, "to_arrow", lambda self: _FakeArrow(self.tolist()), raising=False)
    cudf_mod = types.ModuleType("cudf")
    cudf_mod.DataFrame, cudf_mod.Series, cudf_mod.concat = pd.DataFrame, pd.Series, pd.concat  # type: ignore[attr-defined]

    class _Graph:
        def __init__(self, directed=False):
            self.directed = directed

        def from_cudf_edgelist(self, edges, source, destination):
            self.edges = edges

    def bfs(graph, start):
        far = int(np.iinfo(dtype).max)
        return pd.DataFrame({"vertex": pd.Series([0, 1, 2, 3], dtype=dtype),
                             "distance": pd.Series([0, 1, far, far], dtype=dtype)})

    cugraph_mod = types.ModuleType("cugraph")
    cugraph_mod.Graph, cugraph_mod.bfs = _Graph, bfs  # type: ignore[attr-defined]
    step_pairs = _step_pairs(pd.Series([0, 1, 2, 3], dtype=dtype), pd.Series([1, 0, 3, 2], dtype=dtype))
    with patch.dict(sys.modules, {"cudf": cudf_mod, "cugraph": cugraph_mod}):
        result = cugraph_shortest_path_distances(
            step_pairs, pd.Series([0, 0], dtype=dtype), pd.Series([1, 3], dtype=dtype),
            max_hops=None, directed=True,
        )
    assert _hops(result, 0, 1) == 1
    assert _hops(result, 0, 3) is None

# issue 2870: two components, and the asked-for pair spans them
_UNCONNECTED = (
    "MATCH (a:Person {id: $a}), (b:Person {id: $b}) "
    "OPTIONAL MATCH p = shortestPath((a)-[*]-(b)) RETURN length(p) AS hops"
)
_UNCONNECTED_PLAIN = (
    "MATCH (a:Person {id: $a}), (b:Person {id: $b}) "
    "MATCH p = shortestPath((a)-[*]-(b)) RETURN length(p) AS hops"
)


def _two_components(ids, frame=pd.DataFrame):
    a, b, c, d = ids
    nodes = frame({"id": list(ids), "label__Person": [True] * 4})
    edges = frame({"s": [a, c], "d": [b, d], "type": ["KNOWS"] * 2})
    return _mk_graph(nodes, edges)


def _install_int32_marker_cugraph(monkeypatch, searches):
    """pandas-backed cudf and a BFS that, like cuGraph on renumbered ids, marks unreached with int32's max."""
    unique = pd.Series.unique
    monkeypatch.setattr(pd.Series, "unique", lambda self: pd.Series(unique(self), dtype=self.dtype))
    monkeypatch.setattr(pd.Series, "to_arrow", lambda self: _FakeArrow(self.tolist()), raising=False)
    cudf_mod = types.ModuleType("cudf")
    cudf_mod.DataFrame, cudf_mod.Series, cudf_mod.concat = pd.DataFrame, pd.Series, pd.concat  # type: ignore[attr-defined]

    class _Graph:
        def __init__(self, directed=False):
            self.directed = directed

        def from_cudf_edgelist(self, edges, source, destination):
            self.ids = edges[source].dtype
            self.pairs = list(zip(edges[source].tolist(), edges[destination].tolist()))

    def bfs(graph, start):
        searches.append(start)
        if graph.ids.kind == "u":  # cugraph/traversal/bfs.py:256, result_df.fillna(-1, inplace=True), seen on 25.02
            raise TypeError(f"Cannot safely cast non-equivalent int to {graph.ids.name}")
        both = graph.pairs if graph.directed else graph.pairs + [(y, x) for x, y in graph.pairs]
        vertices = list(dict.fromkeys(v for pair in graph.pairs for v in pair))
        hops = {start: 0}
        frontier = [start]
        while frontier:
            step = [y for x, y in both if x in frontier and y not in hops]
            hops.update({y: hops[frontier[0]] + 1 for y in step})
            frontier = step
        far = int(np.iinfo(np.int32).max)
        return pd.DataFrame({"vertex": vertices,
                             "distance": pd.Series([hops.get(v, far) for v in vertices], dtype="int32")})

    cugraph_mod = types.ModuleType("cugraph")
    cugraph_mod.Graph, cugraph_mod.bfs = _Graph, bfs  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "cudf", cudf_mod)
    monkeypatch.setitem(sys.modules, "cugraph", cugraph_mod)


@pytest.mark.parametrize("ids", [["a", "b", "c", "d"], [0, 1, 2, 3]], ids=["str", "int"])
def test_public_query_on_an_unconnected_pair_is_null_or_no_row(monkeypatch, ids):
    """With pandas frames "auto" never reaches cuGraph, so name it where the query calls the native code."""
    from graphistry.compute.gfql.same_path import native_shortest_path as native

    dispatch = native.try_native_shortest_path
    monkeypatch.setattr(native, "try_native_shortest_path", lambda *args, **kwargs: dispatch(*args, **{**kwargs, "backend": "cugraph"}))
    searches = []
    _install_int32_marker_cugraph(monkeypatch, searches)
    g = _two_components(ids)
    params = {"a": ids[0], "b": ids[3]}

    optional = g.gfql(_UNCONNECTED, params=params, engine="pandas")._nodes
    plain = g.gfql(_UNCONNECTED_PLAIN, params=params, engine="pandas")._nodes

    assert len(searches) == 2  # both answers came from the cuGraph route
    assert optional["hops"].isna().tolist() == [True]
    assert len(plain) == 0


@requires_cudf
@pytest.mark.parametrize("ids", [["a", "b", "c", "d"], [0, 1, 2, 3]], ids=["str", "int"])
def test_public_query_on_an_unconnected_pair_with_the_default_backend_on_cudf(ids):
    cudf = pytest.importorskip("cudf")
    pytest.importorskip("cugraph")
    g = _two_components(ids, cudf.DataFrame)
    params = {"a": ids[0], "b": ids[3]}

    optional = g.gfql(_UNCONNECTED, params=params, engine="cudf")._nodes
    plain = g.gfql(_UNCONNECTED_PLAIN, params=params, engine="cudf")._nodes

    assert optional["hops"].to_arrow().to_pylist() == [None]
    assert len(plain) == 0


@requires_cudf
@pytest.mark.parametrize("dtype", ["int8", "int16", "int32", "int64", "uint32", "uint64", "str"])
def test_cudf_unreachable_pair_is_null_whatever_the_id_dtype(dtype):
    """cuGraph marks an unreached vertex with a number, and ids it renumbers may change which number."""
    cudf = pytest.importorskip("cudf")
    pytest.importorskip("cugraph")
    ids = [f"n{i}" for i in range(4)] if dtype == "str" else [0, 1, 2, 3]

    def series(values):
        return cudf.Series([ids[v] for v in values], dtype="object" if dtype == "str" else dtype)

    # 0 and 1 reach each other (cuGraph 25.02 wants an incoming edge on the start); nothing leads to 3 from 0
    step_pairs = cudf.DataFrame({WALK_FROM_COL: series([0, 1, 2]), WALK_TO_COL: series([1, 0, 3])})

    result = try_native_shortest_path(
        step_pairs, series([0, 0]), series([1, 3]),
        max_hops=None, directed=True, engine=Engine.CUDF, backend="cugraph",  # explicit: no silent fallback
    )

    hops = dict(zip(result["__sp_target__"].to_arrow().to_pylist(), result["__sp_hops__"].to_arrow().to_pylist()))
    assert hops == {ids[1]: 1, ids[3]: None}


@pytest.mark.skipif(not CUDF_LANE, reason="cuGraph shortest paths require TEST_CUDF=1")
def test_cugraph_destination_only_vertex_is_a_present_source():
    cudf = pytest.importorskip("cudf")
    pytest.importorskip("cugraph")
    step_pairs = cudf.DataFrame({WALK_FROM_COL: ["a", "b"], WALK_TO_COL: ["b", "destination-only"]})

    result = cugraph_shortest_path_distances(
        step_pairs,
        cudf.Series(["destination-only"]),
        cudf.Series(["destination-only"]),
        min_hops=0,
        max_hops=None,
        directed=True,
    ).to_pandas()

    assert result["__sp_hops__"].tolist() == [0]


@pytest.mark.skipif(not CUDF_LANE, reason="cuGraph shortest paths require TEST_CUDF=1")
def test_cugraph_cache_keeps_membership_with_graph_across_requested_sources(monkeypatch):
    cudf = pytest.importorskip("cudf")
    cugraph = pytest.importorskip("cugraph")
    step_pairs = cudf.DataFrame({WALK_FROM_COL: ["a", "b"], WALK_TO_COL: ["b", "c"]})
    original_graph = cugraph.Graph
    graph_builds = []

    def record_graph(*args, **kwargs):
        graph_builds.append(1)
        return original_graph(*args, **kwargs)

    monkeypatch.setattr(cugraph, "Graph", record_graph)
    cache = {}
    first = cugraph_shortest_path_distances(
        step_pairs,
        cudf.Series(["a"]),
        cudf.Series(["c"]),
        max_hops=None,
        directed=True,
        cache=cache,
        cache_key="same-graph",
    ).to_pandas()
    second = cugraph_shortest_path_distances(
        step_pairs,
        cudf.Series(["b"]),
        cudf.Series(["c"]),
        max_hops=None,
        directed=True,
        cache=cache,
        cache_key="same-graph",
    ).to_pandas()

    assert graph_builds == [1]
    assert first["__sp_hops__"].tolist() == [2]
    assert second["__sp_hops__"].tolist() == [1]


# ---------------------------------------------------------------------------
# Integration: Cypher shortestPath via igraph backend
# ---------------------------------------------------------------------------

# OPTIONAL MATCH spelling: plain-MATCH shortestPath drops unreachable rows
# (openCypher; #1903), so the -1 sentinel needs the null-extending clause.
_SP_QUERY = (
    "MATCH (a:Person {id: $a}), (b:Person {id: $b}) "
    "OPTIONAL MATCH path = shortestPath((a)-[:KNOWS*]-(b)) "
    "RETURN CASE path IS NULL WHEN true THEN -1 ELSE length(path) END AS dist"
)


def _mk_person_graph(node_ids, edges_src, edges_dst):
    nodes = pd.DataFrame({"id": node_ids, "label__Person": [True] * len(node_ids)})
    edges = pd.DataFrame({"s": edges_src, "d": edges_dst, "type": ["KNOWS"] * len(edges_src)})
    return _mk_graph(nodes, edges)


class TestCypherShortestPathViaIgraph:
    @pytest.fixture(autouse=True)
    def _require_igraph(self):
        pytest.importorskip("igraph", reason="igraph not installed")


    def _run(self, g, a, b):
        result = g.gfql(_SP_QUERY, params={"a": a, "b": b})
        return result._nodes["dist"].iloc[0]

    def test_connected_length(self):
        # Chain p1—p2—p3: distance 1-to-3 is 2
        g = _mk_person_graph(["p1", "p2", "p3"], ["p1", "p2"], ["p2", "p3"])
        assert self._run(g, "p1", "p3") == 2

    def test_adjacent(self):
        g = _mk_person_graph(["p1", "p2", "p3"], ["p1", "p2"], ["p2", "p3"])
        assert self._run(g, "p1", "p2") == 1

    def test_disconnected_returns_minus_one(self):
        g = _mk_person_graph(["p1", "p2", "p3"], ["p1"], ["p2"])
        assert self._run(g, "p1", "p3") == -1

    def test_self_path_zero(self):
        g = _mk_person_graph(["p1", "p2"], ["p1"], ["p2"])
        assert self._run(g, "p1", "p1") == 0

    def test_parity_with_bfs_fallback(self):
        """igraph result must match BFS for a multi-hop graph."""
        g = _mk_person_graph(
            ["p1", "p2", "p3", "p4", "p5"],
            ["p1", "p1", "p2", "p3"],
            ["p2", "p3", "p4", "p5"],
        )
        # p1→p3→p5 is distance 2
        native = self._run(g, "p1", "p5")

        with patch(
            "graphistry.compute.gfql.row.pipeline.RowPipelineMixin._gfql_shortest_path_scalar_native",
            return_value=None,
        ):
            bfs = self._run(g, "p1", "p5")

        assert native == bfs


class TestNativeShortestPathCacheWiring:
    """#1705 wiring: the row-pipeline caller actually engages the native-graph cache — the built
    igraph is shared across executions on the same graph object, and a functional edge rebind
    (``g.edges(...)``) resets it so distances are never stale (the BLOCKER-1 rebind class)."""

    def _run(self, g, a, b):
        import graphistry  # noqa: F401 (ensures a real Plottable, not a test subclass)
        return g.gfql(_SP_QUERY, params={"a": a, "b": b})._nodes["dist"].iloc[0]

    def test_builds_graph_once_across_executions_and_resets_on_rebind(self):
        pytest.importorskip("igraph")
        import graphistry
        import graphistry.compute.gfql.same_path.native_shortest_path as nsp

        nodes = pd.DataFrame({"id": ["p0", "p1", "p2", "p3", "p4"], "label__Person": [True] * 5})
        edges = pd.DataFrame(
            {"s": ["p0", "p1", "p2", "p3"], "d": ["p1", "p2", "p3", "p4"], "type": ["KNOWS"] * 4}
        )
        g = graphistry.nodes(nodes, "id").edges(edges, "s", "d").bind(edge="type")

        builds = []
        orig = nsp._build_igraph_shortest_path_state

        def counting_build(step_pairs, *, directed):
            builds.append(1)
            return orig(step_pairs, directed=directed)

        with patch.object(nsp, "_build_igraph_shortest_path_state", counting_build):
            assert self._run(g, "p0", "p4") == 4          # p0-p1-p2-p3-p4
            assert len(builds) == 1
            # Same graph object, second execution -> cache HIT, no rebuild.
            assert self._run(g, "p0", "p4") == 4
            assert len(builds) == 1

            # Functional edge rebind to a shorter chain: p0->p4 is now unreachable. The rebound
            # graph is a distinct object with no cache attr, so this must REBUILD (fresh) and
            # return -1 (path is null), never the stale distance 4.
            reduced = pd.DataFrame({"s": ["p0", "p1"], "d": ["p1", "p2"], "type": ["KNOWS"] * 2})
            g2 = g.edges(reduced, "s", "d").bind(edge="type")
            assert self._run(g2, "p0", "p4") == -1
            assert len(builds) == 2

            # The original graph still yields the correct cached distance.
            assert self._run(g, "p0", "p4") == 4
            assert len(builds) == 2


@pytest.mark.parametrize("dtype", ["uint8", "uint32", "uint64"])
def test_unsigned_ids_are_searched_as_signed_and_handed_back_as_given(monkeypatch, dtype):
    """cuGraph 25.02 raises TypeError from bfs on unsigned ids, so they must never reach it unsigned."""
    searches: list = []
    _install_int32_marker_cugraph(monkeypatch, searches)
    step_pairs = _step_pairs(pd.Series([0, 1, 2], dtype=dtype), pd.Series([1, 0, 3], dtype=dtype))

    result = try_native_shortest_path(
        step_pairs, pd.Series([0, 0], dtype=dtype), pd.Series([1, 3], dtype=dtype),
        max_hops=None, directed=True, engine=Engine.CUDF, backend="cugraph",
    )

    assert searches == [0]
    assert result["__sp_source__"].dtype == dtype and result["__sp_target__"].dtype == dtype
    assert _hops(result, 0, 1) == 1 and _hops(result, 0, 3) is None
    assert step_pairs[WALK_FROM_COL].dtype == dtype  # the caller's frame is left alone


@pytest.mark.parametrize("backend", ["cugraph", "auto"])
def test_unsigned_ids_too_large_for_int64_are_declined_by_name_or_to_bfs(monkeypatch, backend):
    searches: list = []
    _install_int32_marker_cugraph(monkeypatch, searches)
    big = 2 ** 63 + 5
    step_pairs = _step_pairs(pd.Series([big, 1], dtype="uint64"), pd.Series([1, big], dtype="uint64"))
    ask = lambda: try_native_shortest_path(  # noqa: E731
        step_pairs, pd.Series([big], dtype="uint64"), pd.Series([1], dtype="uint64"),
        max_hops=None, directed=True, engine=Engine.CUDF, backend=backend,
    )

    if backend == "auto":
        assert ask() is None  # the caller falls back to the dataframe BFS
    else:
        with pytest.raises(ValueError, match="unsigned node ids above the int64 range"):
            ask()
    assert searches == []


@pytest.mark.parametrize("backend", ["cugraph", "auto"])
def test_unsigned_edges_with_ids_that_are_not_integers_are_declined(monkeypatch, backend):
    """Casting 1.5 to int64 would search from node 1."""
    searches: list = []
    _install_int32_marker_cugraph(monkeypatch, searches)
    step_pairs = _step_pairs(pd.Series([1, 2], dtype="uint32"), pd.Series([2, 1], dtype="uint32"))
    ask = lambda: try_native_shortest_path(  # noqa: E731
        step_pairs, pd.Series([1.5]), pd.Series([2.0]),
        max_hops=None, directed=True, engine=Engine.CUDF, backend=backend,
    )

    if backend == "auto":
        assert ask() is None
    else:
        with pytest.raises(ValueError, match="needs integer node ids"):
            ask()
    assert searches == []


@requires_cudf
def test_cudf_unsigned_ids_above_the_int64_range_are_declined_to_bfs():
    cudf = pytest.importorskip("cudf")
    pytest.importorskip("cugraph")
    big = 2 ** 63 + 5
    step_pairs = cudf.DataFrame({WALK_FROM_COL: cudf.Series([big, 1], dtype="uint64"),
                                 WALK_TO_COL: cudf.Series([1, big], dtype="uint64")})
    args = (step_pairs, cudf.Series([big], dtype="uint64"), cudf.Series([1], dtype="uint64"))

    assert try_native_shortest_path(*args, max_hops=None, directed=True, engine=Engine.CUDF) is None
    with pytest.raises(ValueError, match="unsigned node ids above the int64 range"):
        try_native_shortest_path(*args, max_hops=None, directed=True, engine=Engine.CUDF, backend="cugraph")


@requires_cudf
def test_cudf_decimal_seed_next_to_unsigned_edges_is_declined():
    """Casting the seed 1.5 to int64 would search from node 1."""
    cudf = pytest.importorskip("cudf")
    pytest.importorskip("cugraph")
    step_pairs = cudf.DataFrame({WALK_FROM_COL: cudf.Series([1, 2], dtype="uint32"),
                                 WALK_TO_COL: cudf.Series([2, 1], dtype="uint32")})
    seed = cudf.Series([Decimal("1.5")])
    assert str(seed.dtype).lower().startswith("decimal")
    args = (step_pairs, seed, cudf.Series([2], dtype="uint32"))

    assert try_native_shortest_path(*args, max_hops=None, directed=True, engine=Engine.CUDF) is None
    with pytest.raises(ValueError, match="needs integer node ids"):
        try_native_shortest_path(*args, max_hops=None, directed=True, engine=Engine.CUDF, backend="cugraph")
