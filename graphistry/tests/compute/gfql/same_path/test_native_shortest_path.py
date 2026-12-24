"""
Tests for native igraph/cugraph shortest-path backends.

Structure:
- Unit tests for igraph_shortest_path_distances (skipped if igraph not installed)
- Unit tests for try_native_shortest_path fallback behavior
- Integration tests: shortestPath Cypher queries produce correct results
  via igraph, and match BFS fallback output
"""

from __future__ import annotations

import copy
import pickle
import sys
import types
from typing import cast
from unittest.mock import patch

import pandas as pd
import pytest

import graphistry

from graphistry.compute.gfql.same_path import native_shortest_path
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


@pytest.mark.parametrize(
    ("row", "end", "expected"),
    [(0, 3, 1), (2, 0, None)],
    ids=["shorter-path", "target-cut-off"],
)
def test_in_place_edge_edit_is_not_answered_from_the_cached_native_graph(monkeypatch, row, end, expected):
    """An edit inside the bound edge frame keeps its identity, so identity alone cannot validate the cache."""
    pytest.importorskip("igraph")
    import graphistry
    import graphistry.compute.gfql.same_path.native_shortest_path as nsp

    builds: list = []
    build = nsp._build_igraph_shortest_path_state

    def counting_build(step_pairs, *, directed):
        builds.append(1)
        return build(step_pairs, directed=directed)

    monkeypatch.setattr(nsp, "_build_igraph_shortest_path_state", counting_build)
    edges = pd.DataFrame({"s": [0, 1, 2], "d": [1, 2, 3], "eid": [7, 8, 9]})
    g = graphistry.nodes(pd.DataFrame({"id": [0, 1, 2, 3]}), "id").edges(edges, "s", "d").bind(edge="eid")
    query = "MATCH (a {id: 0}), (b {id: 3}) OPTIONAL MATCH p = shortestPath((a)-[*]->(b)) RETURN length(p) AS hops"

    def hops():
        value = g.gfql(query)._nodes["hops"].iloc[0]
        return None if pd.isna(value) else int(value)

    assert [hops(), hops()] == [3, 3]
    assert len(builds) == 1
    g._edges.loc[row, "d"] = end

    assert [hops(), hops()] == [expected, expected]
    assert len(builds) == 2


@pytest.mark.parametrize("directed", [True, False])
def test_cugraph_cached_graph_is_rebuilt_when_the_edge_pairs_change(directed):
    build_log: list = []
    fakes = TestCugraphGraphCache()._fake_modules(build_log)
    cache: dict = {}
    first = _step_pairs([1, 2], [2, 3])
    with patch.dict(sys.modules, fakes):
        for pairs in (first, first.copy(), _step_pairs([1, 2], [2, 4])):
            cugraph_shortest_path_distances(pairs, [], [], max_hops=None, directed=directed, cache=cache, cache_key="g1")
        first.iloc[0, 1] = 9
        cugraph_shortest_path_distances(first, [], [], max_hops=None, directed=directed, cache=cache, cache_key="g1")
    assert len(build_log) == 3




def _counting_igraph_builds(monkeypatch):
    import graphistry.compute.gfql.same_path.native_shortest_path as nsp

    builds: list = []
    build = nsp._build_igraph_shortest_path_state

    def counting_build(step_pairs, *, directed):
        builds.append(1)
        return build(step_pairs, directed=directed)

    monkeypatch.setattr(nsp, "_build_igraph_shortest_path_state", counting_build)
    return builds


def _unbound_chain_graph():
    """p0..p4 in a chain, as a plain Plottable with no edge id bound."""
    import graphistry

    nodes = pd.DataFrame({"id": ["p0", "p1", "p2", "p3", "p4"], "label__Person": [True] * 5})
    edges = pd.DataFrame({"s": ["p0", "p1", "p2", "p3"], "d": ["p1", "p2", "p3", "p4"], "type": ["KNOWS"] * 4})
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


def _dist(graph, a, b):
    return graph.gfql(_SP_QUERY, params={"a": a, "b": b})._nodes["dist"].iloc[0]


def test_graph_without_an_edge_id_builds_its_native_graph_once(monkeypatch):
    pytest.importorskip("igraph")
    builds = _counting_igraph_builds(monkeypatch)
    g = _unbound_chain_graph()

    assert [_dist(g, "p0", "p4") for _ in range(3)] == [4, 4, 4]

    assert len(builds) == 1
    assert "__gfql_edge_index_0__" not in g._edges.columns and g._edge is None


def test_graph_without_an_edge_id_rebuilds_after_a_rebind_and_on_a_result_graph(monkeypatch):
    pytest.importorskip("igraph")
    builds = _counting_igraph_builds(monkeypatch)
    g = _unbound_chain_graph()
    assert _dist(g, "p0", "p4") == 4

    shorter = g.edges(g._edges.iloc[:2], "s", "d")
    assert _dist(shorter, "p0", "p4") == -1
    assert len(builds) == 2

    result = g.gfql("GRAPH { MATCH (x:Person)-[:KNOWS]->(y:Person {id: 'p1'}) }")
    assert len(result._edges) == 1
    assert _dist(result, "p0", "p1") == 1
    assert len(builds) == 3

    # the caller still answers from its own cached graph
    assert _dist(g, "p0", "p4") == 4
    assert len(builds) == 3


def test_native_cache_on_an_unbound_graph_holds_only_edge_pairs():
    """The temporary edge-index column must not be retained on the caller by the cache."""
    pytest.importorskip("igraph")
    g = _unbound_chain_graph()
    assert _dist(g, "p0", "p4") == 4

    cache = g._gfql_native_sp_cache
    frames = [value for value in cache.values() if isinstance(value, pd.DataFrame)]
    pairs = [value[0] for value in cache.values() if isinstance(value, tuple)]
    assert [list(frame.columns) for frame in frames] == [["s", "d", "type"]]
    assert [list(frame.columns) for frame in pairs] == [[WALK_FROM_COL, WALK_TO_COL]]


def test_in_place_edge_edit_is_seen_on_a_graph_without_an_edge_id():
    pytest.importorskip("igraph")
    g = _unbound_chain_graph()
    assert _dist(g, "p0", "p4") == 4
    g._edges.loc[0, "d"] = "p4"
    assert _dist(g, "p0", "p4") == 1
    g._edges.loc[[0, 3], "d"] = ["p1", "p0"]
    assert _dist(g, "p0", "p4") == -1


@pytest.mark.parametrize("bound", [False, True], ids=["no-edge-id", "edge-id"])
def test_graph_that_ran_shortest_path_still_pickles_and_copies(monkeypatch, bound):
    """The native graphs cached on a graph are rebuilt on demand, never serialized."""
    pytest.importorskip("igraph")
    g = _unbound_chain_graph()
    if bound:
        g = g.bind(edge="type")
    assert _dist(g, "p0", "p4") == 4
    builds = _counting_igraph_builds(monkeypatch)

    for clone in (pickle.loads(pickle.dumps(g)), copy.deepcopy(g)):
        assert _dist(clone, "p0", "p4") == 4

    assert len(builds) == 2
    assert _dist(g, "p0", "p4") == 4
    assert len(builds) == 2


@pytest.mark.parametrize("start_small", [False, True], ids=["node-removed", "node-restored"])
def test_node_table_rebind_is_not_answered_from_the_cached_native_graph(start_small):
    """``g.nodes(...)`` keeps the edge frame, but the edges the native graph is built from depend on the nodes."""
    pytest.importorskip("igraph")
    import graphistry

    nodes = pd.DataFrame({"id": [0, 1, 2, 3, 4]})
    without = nodes[nodes.id != 1]
    edges = pd.DataFrame({"s": [0, 1, 0, 3, 4], "d": [1, 2, 3, 4, 2], "eid": [1, 2, 3, 4, 5]})
    query = "MATCH (a {id: 0}), (b {id: 2}) OPTIONAL MATCH p = shortestPath((a)-[*]->(b)) RETURN length(p) AS hops"
    first, second = (without, nodes) if start_small else (nodes, without)
    expected = [3, 2] if start_small else [2, 3]

    def hops(graph):
        return int(graph.gfql(query)._nodes["hops"].iloc[0])

    g = graphistry.nodes(first, "id").edges(edges, "s", "d").bind(edge="eid")
    assert hops(g) == expected[0]
    rebound = g.nodes(second, "id")  # after a query, so the copy carries the cache

    assert [hops(rebound), hops(g)] == [expected[1], expected[0]]


def _reordered(pairs, seed):
    """The same rows in another order under another index, as a device engine may hand them back."""
    out = pairs.sample(frac=1, random_state=seed)
    out.index = out.index + 10 * (seed + 1)
    return out


@pytest.mark.parametrize("backend", ["igraph", "cugraph"])
def test_the_same_pairs_in_another_order_reuse_the_native_graph(monkeypatch, backend):
    build_log: list = []
    if backend == "igraph":
        pytest.importorskip("igraph")
        build = native_shortest_path._build_igraph_shortest_path_state

        def counting_build(step_pairs, *, directed):
            build_log.append(1)
            return build(step_pairs, directed=directed)

        monkeypatch.setattr(native_shortest_path, "_build_igraph_shortest_path_state", counting_build)
        call, fakes = igraph_shortest_path_distances, {}
    else:
        call, fakes = cugraph_shortest_path_distances, TestCugraphGraphCache()._fake_modules(build_log)
    cache: dict = {}
    pairs = _step_pairs([0, 1, 2, 2, 3], [1, 2, 3, 3, 0])

    def ask(frame):
        call(frame, [], [], max_hops=None, directed=True, cache=cache, cache_key="g1")
        return len(build_log)

    with patch.dict(sys.modules, fakes):
        assert [ask(pairs)] + [ask(_reordered(pairs, seed)) for seed in range(3)] == [1, 1, 1, 1]
        # a real change rebuilds, also when only the number of copies of a pair moves
        changed = _step_pairs([0, 1, 2, 3, 3], [1, 2, 3, 0, 0])
        assert [ask(_reordered(changed, 4)), ask(_reordered(changed, 5))] == [2, 2]


def test_pairs_of_mixed_id_types_are_rebuilt_not_refused():
    """Ids with no common order cannot be sorted; another row order then costs a rebuild, never an error."""
    pytest.importorskip("igraph")
    cache: dict = {}
    pairs = _step_pairs([1, "a"], ["a", 2])

    for frame in (pairs, pairs.iloc[::-1]):
        result = igraph_shortest_path_distances(
            frame, [1], [2], max_hops=None, directed=True, cache=cache, cache_key="g1")
        assert _hops(result, 1, 2) == 2


def test_a_query_reuses_the_native_graph_when_the_pairs_come_back_reordered(monkeypatch):
    pytest.importorskip("igraph")
    import graphistry
    from graphistry.compute.gfql.same_path.edge_semantics import EdgeSemantics

    builds: list = []
    build = native_shortest_path._build_igraph_shortest_path_state

    def counting_build(step_pairs, *, directed):
        builds.append(1)
        return build(step_pairs, directed=directed)

    orient = EdgeSemantics.orient_edges
    calls: list = []

    def orient_reordered(self, *args, **kwargs):
        calls.append(1)
        return _reordered(orient(self, *args, **kwargs), len(calls))

    monkeypatch.setattr(native_shortest_path, "_build_igraph_shortest_path_state", counting_build)
    monkeypatch.setattr(EdgeSemantics, "orient_edges", orient_reordered)
    edges = pd.DataFrame({"s": [0, 1, 2], "d": [1, 2, 3], "eid": [7, 8, 9]})
    g = graphistry.nodes(pd.DataFrame({"id": [0, 1, 2, 3]}), "id").edges(edges, "s", "d").bind(edge="eid")
    query = "MATCH (a {id: 0}), (b {id: 3}) OPTIONAL MATCH p = shortestPath((a)-[*]->(b)) RETURN length(p) AS hops"

    assert [g.gfql(query)._nodes["hops"].tolist() for _ in range(3)] == [[3], [3], [3]]
    assert calls and len(builds) == 1


def test_cudf_reuses_the_native_graph_when_the_pairs_come_back_reordered(monkeypatch):
    if not CUDF_LANE:
        pytest.skip("cuDF lane off: set TEST_CUDF=1")
    cudf = pytest.importorskip("cudf")
    cugraph = pytest.importorskip("cugraph")
    build_log: list = []
    graph_class = cugraph.Graph
    monkeypatch.setattr(cugraph, "Graph", lambda *args, **kwargs: (build_log.append(1), graph_class(*args, **kwargs))[1])
    pairs = cudf.DataFrame({WALK_FROM_COL: [0, 1, 2], WALK_TO_COL: [1, 2, 0]})
    cache: dict = {}

    for frame in (pairs, _reordered(pairs, 1), _reordered(pairs, 2)):
        cugraph_shortest_path_distances(
            frame, cudf.Series([0]), cudf.Series([2]), max_hops=None, directed=True, cache=cache, cache_key="g1")

    assert len(build_log) == 1


def test_a_query_without_an_edge_id_reuses_the_native_graph_when_the_pairs_come_back_reordered(monkeypatch):
    pytest.importorskip("igraph")
    import graphistry
    from graphistry.compute.gfql.same_path.edge_semantics import EdgeSemantics

    builds: list = []
    build = native_shortest_path._build_igraph_shortest_path_state

    def counting_build(step_pairs, *, directed):
        builds.append(1)
        return build(step_pairs, directed=directed)

    orient = EdgeSemantics.orient_edges
    calls: list = []

    def orient_reordered(self, *args, **kwargs):
        calls.append(1)
        return _reordered(orient(self, *args, **kwargs), len(calls))

    monkeypatch.setattr(native_shortest_path, "_build_igraph_shortest_path_state", counting_build)
    monkeypatch.setattr(EdgeSemantics, "orient_edges", orient_reordered)
    g = graphistry.nodes(pd.DataFrame({"id": [0, 1, 2, 3]}), "id").edges(
        pd.DataFrame({"s": [0, 1, 2], "d": [1, 2, 3]}), "s", "d")
    query = "MATCH (a {id: 0}), (b {id: 3}) OPTIONAL MATCH p = shortestPath((a)-[*]->(b)) RETURN length(p) AS hops"

    assert [g.gfql(query)._nodes["hops"].tolist() for _ in range(3)] == [[3], [3], [3]]
    assert calls and len(builds) == 1


def test_an_edit_of_the_frame_the_graph_was_built_from_is_seen():
    """The kept pairs are a copy: editing the very frame passed in, with its entry still current, must rebuild."""
    build_log: list = []
    fakes = TestCugraphGraphCache()._fake_modules(build_log)
    cache: dict = {}
    pairs = _step_pairs([0, 1], [1, 2])

    with patch.dict(sys.modules, fakes):
        cugraph_shortest_path_distances(pairs, [], [], max_hops=None, directed=True, cache=cache, cache_key="g1")
        pairs.iloc[0, 1] = 9
        cugraph_shortest_path_distances(pairs, [], [], max_hops=None, directed=True, cache=cache, cache_key="g1")

    assert len(build_log) == 2


def test_an_endpoint_rebind_is_not_answered_from_the_cached_native_graph():
    pytest.importorskip("igraph")
    edges = pd.DataFrame({"s": [0, 2], "d": [2, 1], "eid": [7, 8]})
    g = graphistry.nodes(pd.DataFrame({"id": [0, 1, 2]}), "id").edges(edges, "s", "d").bind(edge="eid")
    query = "MATCH (a {id: 0}), (b {id: 1}) OPTIONAL MATCH p = shortestPath((a)-[*]->(b)) RETURN length(p) AS hops"

    assert g.gfql(query)._nodes["hops"].tolist() == [2]
    reversed_edges = g.bind(source="d", destination="s")  # same frame, so the copy carries the cache
    assert reversed_edges.gfql(query)._nodes["hops"].isna().tolist() == [True]


@requires_cudf
def test_a_cudf_query_reuses_the_native_graph(monkeypatch):
    """A device engine reorders the pairs between calls; the same query must still build the graph once."""
    cudf = pytest.importorskip("cudf")
    cugraph = pytest.importorskip("cugraph")
    from graphistry.compute.gfql.same_path.edge_semantics import EdgeSemantics

    builds: list = []
    load = cugraph.Graph.from_cudf_edgelist
    orient = EdgeSemantics.orient_edges
    calls: list = []

    def orient_reordered(self, *args, **kwargs):  # so few rows keep their order on a device; a large edge set does not
        calls.append(1)
        return _reordered(orient(self, *args, **kwargs), len(calls))

    def counting_load(self, *args, **kwargs):
        builds.append(1)
        return load(self, *args, **kwargs)

    monkeypatch.setattr(cugraph.Graph, "from_cudf_edgelist", counting_load)
    monkeypatch.setattr(EdgeSemantics, "orient_edges", orient_reordered)
    edges = cudf.DataFrame({"s": [0, 1, 2, 3], "d": [1, 2, 3, 0], "eid": [7, 8, 9, 10]})
    g = graphistry.nodes(cudf.DataFrame({"id": [0, 1, 2, 3]}), "id").edges(edges, "s", "d").bind(edge="eid")
    query = "MATCH (a {id: 0}), (b {id: 3}) OPTIONAL MATCH p = shortestPath((a)-[*]->(b)) RETURN length(p) AS hops"

    answers = [g.gfql(query, engine="cudf")._nodes["hops"].to_arrow().to_pylist() for _ in range(3)]

    assert answers == [[3], [3], [3]]
    assert calls and len(builds) == 1
