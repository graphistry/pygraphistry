"""
Tests for native igraph/cugraph shortest-path backends.

Structure:
- Unit tests for igraph_shortest_path_distances (skipped if igraph not installed)
- Unit tests for try_native_shortest_path fallback behavior
- Integration tests: shortestPath Cypher queries produce correct results
  via igraph, and match BFS fallback output
"""

from __future__ import annotations

import importlib.util
import sys
import types
from typing import cast
from unittest.mock import patch

import pandas as pd
import pyarrow as pa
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


# a backend of the other library: the answer has to come back in the caller's frame type
CROSS_ENGINE = [("igraph", Engine.CUDF), ("cugraph", Engine.PANDAS)]


def _cross_engine_frames(engine):
    edges = pd.DataFrame({"s": [0, 1, 3], "d": [1, 2, 0]})  # nothing leads to 3 from 0
    nodes = pd.DataFrame({"id": [0, 1, 2, 3]})
    if engine == Engine.CUDF:
        cudf = pytest.importorskip("cudf")
        return cudf.from_pandas(nodes), cudf.from_pandas(edges)
    return nodes, edges


@requires_cudf
def test_igraph_backend_answers_cudf_frames_in_cudf():
    cudf = pytest.importorskip("cudf")
    pytest.importorskip("igraph")
    nodes, edges = _cross_engine_frames(Engine.CUDF)

    result = try_native_shortest_path(
        edges.rename(columns={"s": WALK_FROM_COL, "d": WALK_TO_COL}),
        nodes["id"].iloc[[0, 0]].reset_index(drop=True), nodes["id"].iloc[[2, 3]].reset_index(drop=True),
        max_hops=None, directed=True, engine=Engine.CUDF, backend="igraph",
    )

    assert isinstance(result, cudf.DataFrame) and result["__sp_hops__"].dtype.kind == "i"
    hops = dict(zip(result["__sp_target__"].to_arrow().to_pylist(), result["__sp_hops__"].to_arrow().to_pylist()))
    assert hops == {2: 2, 3: None}


@requires_cudf
@pytest.mark.parametrize("backend,engine", CROSS_ENGINE)
def test_other_library_backend_runs_a_named_graph_query(backend, engine):
    pytest.importorskip("cudf")
    pytest.importorskip(backend)
    nodes, edges = _cross_engine_frames(engine)

    result = graphistry.nodes(nodes, "id").edges(edges, "s", "d").gfql(
        "GRAPH g1 = GRAPH { MATCH (x)-[r]->(y) } USE g1 "
        "MATCH (a {id: 0}), (b {id: 2}) OPTIONAL MATCH p = shortestPath((a)-[*]->(b)) RETURN length(p) AS hops",
        engine="cudf" if engine == Engine.CUDF else "pandas", shortest_path_backend=backend,
    )

    hops = result._nodes["hops"]
    assert (hops.to_arrow().to_pylist() if engine == Engine.CUDF else hops.tolist()) == [2]


@requires_cudf
def test_igraph_on_cudf_without_igraph_says_so():
    """The RAPIDS images ship without igraph: the request fails on that, not on reading a cuDF series."""
    pytest.importorskip("cudf")
    if importlib.util.find_spec("igraph") is not None:
        pytest.skip("igraph is installed")
    nodes, edges = _cross_engine_frames(Engine.CUDF)

    with pytest.raises(ImportError, match="igraph"):
        try_native_shortest_path(
            edges.rename(columns={"s": WALK_FROM_COL, "d": WALK_TO_COL}), nodes["id"], nodes["id"],
            max_hops=None, directed=True, engine=Engine.CUDF, backend="igraph",
        )


class _NoIterationSeries:
    """A cuDF series as far as this matters: it refuses iteration and offers to_arrow()."""

    def __init__(self, values):
        self.values = list(values)

    def __iter__(self):
        raise TypeError("Series object is not iterable")

    def to_arrow(self):
        return pa.array(self.values)


def test_igraph_reads_columns_that_refuse_iteration():
    pytest.importorskip("igraph")
    step_pairs = {WALK_FROM_COL: _NoIterationSeries([0, 1]), WALK_TO_COL: _NoIterationSeries([1, 2])}

    result = igraph_shortest_path_distances(
        step_pairs, _NoIterationSeries([0, 0]), _NoIterationSeries([2, 9]), max_hops=None, directed=True,
    )

    assert result["__sp_hops__"].tolist()[0] == 2 and pd.isna(result["__sp_hops__"].tolist()[1])


def test_igraph_answer_has_one_row_per_pair_in_request_order():
    pytest.importorskip("igraph")
    step_pairs = pd.DataFrame({WALK_FROM_COL: [0, 1, 5], WALK_TO_COL: [1, 2, 6]})

    result = igraph_shortest_path_distances(
        step_pairs, pd.Series([5, 0, 5, 0]), pd.Series([6, 2, 0, 1]), max_hops=None, directed=True,
    )

    assert result["__sp_source__"].tolist() == [5, 0, 5, 0] and result["__sp_target__"].tolist() == [6, 2, 0, 1]
    assert [None if pd.isna(h) else int(h) for h in result["__sp_hops__"]] == [1, 2, None, 1]


def test_a_pair_asked_for_twice_is_answered_twice():
    """A node carried in several rows asks for the same target again; igraph refuses a repeated target."""
    pytest.importorskip("igraph")
    result = igraph_shortest_path_distances(
        _step_pairs(["a", "b"], ["b", "c"]), pd.Series(["a", "a", "b", "a"]), pd.Series(["c", "c", "c", "b"]),
        max_hops=None, directed=True,
    )
    assert result["__sp_hops__"].tolist() == [2, 2, 1, 1]


_CARRIED_TWICE = ("MATCH (x:P)-[:K]->(a:P) WITH a, x.id AS xid "
                  "MATCH p = shortestPath((a)-[:K*]->(b:P {id: 'p4'})) RETURN xid, length(p) AS hops")


def _p3_is_carried_in_two_rows(frame):
    nodes = frame({"id": ["p1", "p2", "p3", "p4"], "label__P": [True] * 4})
    edges = frame({"s": ["p1", "p2", "p3"], "d": ["p3", "p3", "p4"], "type": ["K"] * 3})
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


@pytest.mark.parametrize("backend", ["auto", "bfs", "igraph"])
def test_a_node_carried_in_two_rows_gives_one_answer_per_row(backend):
    pytest.importorskip("igraph")
    g = _p3_is_carried_in_two_rows(pd.DataFrame)
    g._gfql_shortest_path_backend = backend  # the argument does not reach this form of query yet (#2868)

    out = g.gfql(_CARRIED_TWICE)._nodes

    assert sorted(zip(out["xid"], out["hops"])) == [("p1", 1), ("p2", 1), ("p3", 0)]


def test_the_default_backend_does_not_multiply_the_rows_of_a_carried_node():
    """igraph is not asked about a node with no matching edge, so nothing refused the repeat: 17 rows for 5."""
    pytest.importorskip("igraph")
    nodes = pd.DataFrame({"id": ["p1", "p2", "p3", "p4"], "label__P": [True] * 4})
    edges = pd.DataFrame({"s": ["p1", "p2", "p3", "p1"], "d": ["p3", "p3", "p4", "p2"], "type": ["K", "K", "K", "L"]})
    query = ("MATCH (x:P)-[:K]->(a:P) WITH a, x.id AS xid "
             "MATCH p = shortestPath((a)-[:L*0..]->(b:P)) RETURN xid, b.id AS bid, length(p) AS hops")

    def rows(backend):
        g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
        g._gfql_shortest_path_backend = backend
        out = g.gfql(query)._nodes
        return sorted(zip(out["xid"], out["bid"], out["hops"]))

    assert rows("auto") == rows("bfs")
    assert set(rows("auto")) == {("p1", "p3", 0), ("p2", "p3", 0), ("p3", "p4", 0)}


def test_a_node_listed_twice_with_no_matching_edge_gives_one_answer_per_row():
    nodes = pd.DataFrame({"id": ["p3", "p3", "p4"], "label__P": [True] * 3})
    edges = pd.DataFrame({"s": ["p3"], "d": ["p4"], "type": ["K"]})
    query = ("MATCH (a:P {id: 'p3'}), (b:P {id: 'p4'}) OPTIONAL MATCH p = shortestPath((a)-[:L*]->(b)) "
             "RETURN a.id AS aid, b.id AS bid, length(p) AS hops")

    out = graphistry.nodes(nodes, "id").edges(edges, "s", "d").gfql(query)._nodes

    assert len(out) == 2 and out["hops"].isna().all()


def test_a_native_backend_is_asked_for_each_pair_once(monkeypatch):
    """cuGraph answers a repeated pair repeatedly, and each answer is joined back onto every row that asked."""
    asked: list = []

    def answer_each(step_pairs, sources, targets, **kwargs):
        asked.append(sorted(zip(sources, targets)))
        hops = [1 if source == "p3" else 0 for source in sources]
        return pd.DataFrame({"__sp_source__": sources, "__sp_target__": targets, "__sp_hops__": hops})

    monkeypatch.setattr(native_shortest_path, "try_native_shortest_path", answer_each)

    out = _p3_is_carried_in_two_rows(pd.DataFrame).gfql(_CARRIED_TWICE)._nodes

    assert asked == [[("p3", "p4"), ("p4", "p4")]]
    assert sorted(zip(out["xid"], out["hops"])) == [("p1", 1), ("p2", 1), ("p3", 0)]


@requires_cudf
def test_cudf_a_node_carried_in_two_rows_gives_one_answer_per_row():
    cudf = pytest.importorskip("cudf")
    pytest.importorskip("cugraph")

    out = _p3_is_carried_in_two_rows(cudf.DataFrame).gfql(_CARRIED_TWICE, engine="cudf")._nodes.to_arrow().to_pydict()

    assert sorted(zip(out["xid"], out["hops"])) == [("p1", 1), ("p2", 1), ("p3", 0)]


@pytest.mark.parametrize("ids", [
    pd.Series([2**63 + 1, 2**63 + 2], dtype="uint64"),
    pd.Series([2**53 + 1, None], dtype="Int64"),
    pd.Series([3, 4], dtype="int32"),
    pd.Series(["a", "b"]),
], ids=["uint64", "nullable", "int32", "string"])
def test_the_cudf_answer_keeps_the_callers_id_columns(monkeypatch, ids):
    monkeypatch.setattr(native_shortest_path, "df_to_engine", lambda frame, engine: frame)  # host stand-in for the copy
    answer = pd.DataFrame({"__sp_source__": [0.0, 1.0], "__sp_target__": [0.0, 1.0], "__sp_hops__": [2.0, None]})

    result = native_shortest_path._igraph_answer_in_cudf(answer, ids, ids)

    assert list(result.columns) == ["__sp_source__", "__sp_target__", "__sp_hops__"]
    pd.testing.assert_series_equal(result["__sp_source__"], ids, check_names=False)
    pd.testing.assert_series_equal(result["__sp_target__"], ids, check_names=False)
    assert str(result["__sp_hops__"].dtype) == "Int64" and result["__sp_hops__"].iloc[0] == 2


@requires_cudf
@pytest.mark.parametrize("ids", [
    [2**63 + 1, 2**63 + 2, 2**63 + 3], [2**53 + 1, 2**53 + 2, 2**53 + 3], ["a", "b", "c"],
], ids=["uint64", "above-float", "string"])
def test_igraph_on_cudf_joins_hops_back_to_wide_and_string_ids(ids):
    cudf = pytest.importorskip("cudf")
    pytest.importorskip("igraph")
    nodes = cudf.from_pandas(pd.DataFrame({"id": ids, "k": [0, 1, 2]}))
    edges = cudf.from_pandas(pd.DataFrame({"s": ids[:2], "d": ids[1:]}))

    result = graphistry.nodes(nodes, "id").edges(edges, "s", "d").gfql(
        "GRAPH g1 = GRAPH { MATCH (x)-[r]->(y) } USE g1 "
        "MATCH (a {k: 0}), (b {k: 2}) OPTIONAL MATCH p = shortestPath((a)-[*]->(b)) RETURN length(p) AS hops",
        engine="cudf", shortest_path_backend="igraph",
    )

    assert result._nodes["hops"].to_arrow().to_pylist() == [2]


@pytest.mark.parametrize("unreachable", [False, True], ids=["all-reached", "one-unreached"])
def test_a_nullable_hop_column_from_a_backend_ends_up_as_bfs_would_give_it(monkeypatch, unreachable):
    """What cuDF 26.10 hands back: Int64, with the unreachable pairs as nulls."""
    targets = [1, 2, 3] if unreachable else [1, 2]
    nodes = pd.DataFrame({"id": [0, 1, 2, 3], "wanted": [t in targets for t in range(4)]})
    edges = pd.DataFrame({"s": [0, 1], "d": [1, 2]})
    graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    query = "MATCH (a {id: 0}), (b {wanted: true}), p = shortestPath((a)-[*1..]->(b)) RETURN b.id AS b, length(p) AS hops"
    by_bfs = graph.gfql(query, shortest_path_backend="bfs")._nodes

    def answer(step_pairs, sources, targets_, **kwargs):
        hops = pd.array([None if t == 3 else t for t in targets_.tolist()], dtype="Int64")
        return pd.DataFrame({"__sp_source__": sources.tolist(), "__sp_target__": targets_.tolist(), "__sp_hops__": hops})

    monkeypatch.setattr(native_shortest_path, "try_native_shortest_path", answer)

    result = graph.gfql(query)._nodes

    assert str(result["hops"].dtype) == str(by_bfs["hops"].dtype) == ("float64" if unreachable else "int64")
    assert sorted(zip(result["b"].tolist(), result["hops"].tolist())) == [(1, 1), (2, 2)]
