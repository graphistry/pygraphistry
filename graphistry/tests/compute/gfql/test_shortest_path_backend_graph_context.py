"""Per-call shortest-path backend must survive Cypher graph contexts (#2667)."""

from __future__ import annotations

import sys
import types

import pandas as pd
import pytest

import graphistry
from graphistry.compute import e_forward, n, rows, select
from graphistry.compute.exceptions import ErrorCode, GFQLCallExecutionError, GFQLTypeError
from graphistry.compute.gfql.exec_context import attach_row_exec_context
from graphistry.compute.gfql.identifiers import shortest_path_hops_column
from graphistry.compute import gfql_unified
from graphistry.compute.gfql.same_path import native_shortest_path
from graphistry.Engine import Engine
from graphistry.tests.gpu_lanes import CUDF_LANE, POLARS_GPU_LANE

ENGINES = [
    "pandas",
    pytest.param(
        "cudf",
        marks=pytest.mark.skipif(not CUDF_LANE, reason="cudf tests need TEST_CUDF=1"),
    ),
]

POLARS_ENGINES = [
    "polars",
    pytest.param(
        "polars-gpu",
        marks=pytest.mark.skipif(not POLARS_GPU_LANE, reason="polars-gpu tests need TEST_POLARS_GPU=1"),
    ),
]


def _graph(engine: str):
    nodes = pd.DataFrame({"id": ["p1", "p2", "p3"], "label__Person": [True] * 3})
    edges = pd.DataFrame(
        {
            "s": ["p1", "p2"],
            "d": ["p2", "p3"],
            "type": ["KNOWS", "KNOWS"],
        }
    )
    if engine == "cudf":
        cudf = pytest.importorskip("cudf")
        nodes, edges = cudf.from_pandas(nodes), cudf.from_pandas(edges)
    elif engine in ("polars", "polars-gpu"):
        polars = pytest.importorskip("polars")
        nodes, edges = polars.from_pandas(nodes), polars.from_pandas(edges)
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


def _records(frame, engine: str) -> list[dict]:
    if engine == "cudf":
        frame = frame.to_pandas()
    elif engine in ("polars", "polars-gpu"):
        return frame.to_dicts()
    return frame.to_dict(orient="records")


def _row_suffix_query() -> list:
    hop_col = shortest_path_hops_column("route")
    return [
        n({"id": "p1"}, name="start"),
        e_forward(
            edge_match={"type": "KNOWS"},
            to_fixed_point=True,
            label_node_hops=hop_col,
        ),
        n({"id": "p3"}, name="end"),
        rows(),
        select(items=[("hops", hop_col)]),
    ]


def _record_backend(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    seen: list[str] = []

    def skip_native(*args, **kwargs):
        seen.append(kwargs["backend"])
        return None

    monkeypatch.setattr(native_shortest_path, "try_native_shortest_path", skip_native)
    return seen


@pytest.mark.parametrize("engine", ENGINES)
def test_graph_query_constructor_preserves_bfs_backend(
    engine: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    graph = _graph(engine)
    seen: list[str] = []
    execute_graph_query = gfql_unified._execute_graph_query

    def record_dispatch_backend(base_graph, compiled, **kwargs):
        seen.append(base_graph._gfql_shortest_path_backend)
        return execute_graph_query(base_graph, compiled, **kwargs)

    monkeypatch.setattr(gfql_unified, "_execute_graph_query", record_dispatch_backend)

    graph.gfql(
        "GRAPH { MATCH path = shortestPath((a:Person {id:'p1'})-[:KNOWS*]->(b:Person {id:'p3'})) }",
        engine=engine,
        shortest_path_backend="bfs",
    )

    # Graph-valued constructors do not produce scalar hop counts; pin the
    # backend on their dispatch graph, while the row-query case below pins the
    # value at try_native_shortest_path itself.
    assert seen == ["bfs"]
    assert graph._gfql_shortest_path_backend == "auto"


@pytest.mark.parametrize("engine", ENGINES)
def test_graph_binding_and_use_preserve_bfs_backend(
    engine: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    graph = _graph(engine)
    seen = _record_backend(monkeypatch)

    result = graph.gfql(
        """
        GRAPH g = GRAPH { MATCH (x:Person)-[r:KNOWS]->(y:Person) }
        USE g
        MATCH (a:Person {id:'p1'}), (b:Person {id:'p3'})
        OPTIONAL MATCH path = shortestPath((a)-[:KNOWS*]->(b))
        RETURN length(path) AS hops
        """,
        engine=engine,
        shortest_path_backend="bfs",
    )

    assert _records(result._nodes, engine) == [{"hops": 2}]
    assert seen == ["bfs"]
    assert graph._gfql_shortest_path_backend == "auto"


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize(
    "query",
    [
        "MATCH (a:Person {id:'p1'}), (b:Person {id:'p3'}) "
        "OPTIONAL MATCH path = shortestPath((a)-[:KNOWS*]->(b)) RETURN length(path) AS hops",
        "MATCH path = shortestPath((a:Person {id:'p1'})-[:KNOWS*]->(b:Person {id:'p3'})) RETURN length(path) AS hops",
    ],
    ids=["optional-match", "match"],
)
def test_match_return_query_preserves_the_per_call_backend(
    engine: str, query: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    graph = _graph(engine)
    seen = _record_backend(monkeypatch)

    result = graph.gfql(query, engine=engine, shortest_path_backend="bfs")

    assert seen == ["bfs"]
    assert _records(result._nodes, engine) == [{"hops": 2}]
    assert graph._gfql_shortest_path_backend == "auto"


@pytest.mark.parametrize("engine", ENGINES)
def test_union_query_preserves_the_per_call_backend(engine: str, monkeypatch: pytest.MonkeyPatch) -> None:
    graph = _graph(engine)
    seen = _record_backend(monkeypatch)
    branch = (
        "MATCH (a:Person {id:'p1'}), (b:Person {id:'p3'}) "
        "OPTIONAL MATCH path = shortestPath((a)-[:KNOWS*]->(b)) RETURN length(path) AS hops"
    )

    result = graph.gfql(f"{branch} UNION ALL {branch}", engine=engine, shortest_path_backend="bfs")

    assert seen == ["bfs", "bfs"]
    assert _records(result._nodes, engine) == [{"hops": 2}, {"hops": 2}]


@pytest.mark.parametrize("engine", POLARS_ENGINES)
def test_polars_graph_binding_rows_query_declines_without_fallback(engine: str) -> None:
    graph = _graph(engine)

    with pytest.raises(NotImplementedError, match="does not yet natively support.*rows"):
        graph.gfql(
            """
            GRAPH g = GRAPH { MATCH (x:Person)-[r:KNOWS]->(y:Person) }
            USE g
            MATCH (a:Person {id:'p1'}), (b:Person {id:'p3'})
            OPTIONAL MATCH path = shortestPath((a)-[:KNOWS*]->(b))
            RETURN length(path) AS hops
            """,
            engine=engine,
            shortest_path_backend="bfs",
        )

    assert graph._gfql_shortest_path_backend == "auto"


@pytest.mark.parametrize("engine", ENGINES)
def test_chain_rows_source_and_suffix_preserve_bfs_backend(
    engine: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    graph = _graph(engine)
    seen = _record_backend(monkeypatch)

    result = graph.gfql(
        _row_suffix_query(), engine=engine, shortest_path_backend="bfs"
    )

    assert _records(result._nodes, engine) == [{"hops": 2}]
    assert seen == ["bfs"]
    assert graph._gfql_shortest_path_backend == "auto"


@pytest.mark.parametrize("engine", POLARS_ENGINES)
def test_polars_rows_suffix_declines_without_fallback(engine: str) -> None:
    graph = _graph(engine)

    with pytest.raises(NotImplementedError):
        graph.gfql(
            _row_suffix_query(), engine=engine, shortest_path_backend="bfs"
        )

    assert graph._gfql_shortest_path_backend == "auto"


@pytest.mark.parametrize("engine", POLARS_ENGINES)
def test_row_context_copy_preserves_typed_backend_for_polars_boundary(engine: str) -> None:
    graph = _graph(engine)
    graph._gfql_shortest_path_backend = "bfs"

    attached = attach_row_exec_context(
        graph, start_nodes=None, rows_base_graph=graph
    )

    assert attached is not graph
    assert attached._gfql_shortest_path_backend == "bfs"
    assert graph._gfql_shortest_path_backend == "bfs"


@pytest.mark.parametrize("query", [_row_suffix_query(), [n()]], ids=["shortest-path", "no-shortest-path"])
def test_invalid_shortest_path_backend_is_rejected(query) -> None:
    with pytest.raises(GFQLTypeError, match="unsupported shortest-path backend") as caught:
        _graph("pandas").gfql(query, shortest_path_backend="unknown")
    assert caught.value.code == ErrorCode.E201  # refused at the entry, not from inside execution


def test_unavailable_explicit_igraph_backend_is_not_silently_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "igraph", None)
    with pytest.raises(ImportError):
        native_shortest_path.try_native_shortest_path(
            pd.DataFrame({"__from__": ["p1"], "__to__": ["p2"]}),
            pd.Series(["p1"]),
            pd.Series(["p2"]),
            max_hops=None,
            directed=False,
            engine=Engine.PANDAS,
            backend="igraph",
        )


def test_per_call_backend_reuses_the_native_graph_cached_on_the_caller(monkeypatch: pytest.MonkeyPatch) -> None:
    """The dispatch copy that carries the per-call backend must not keep the cache to itself."""
    pytest.importorskip("igraph")
    builds: list = []
    build = native_shortest_path._build_igraph_shortest_path_state

    def counting_build(step_pairs, *, directed):
        builds.append(1)
        return build(step_pairs, directed=directed)

    monkeypatch.setattr(native_shortest_path, "_build_igraph_shortest_path_state", counting_build)
    graph = _graph("pandas").bind(edge="type")
    query = (
        "MATCH (a:Person {id:'p1'}), (b:Person {id:'p3'}) "
        "OPTIONAL MATCH path = shortestPath((a)-[:KNOWS*]-(b)) RETURN length(path) AS hops"
    )

    for _ in range(2):
        assert _records(graph.gfql(query, shortest_path_backend="igraph")._nodes, "pandas") == [{"hops": 2}]

    assert len(builds) == 1


_MATCH_QUERY = (
    "MATCH (a:Person {id:'p1'}), (b:Person {id:'p3'}) "
    "OPTIONAL MATCH path = shortestPath((a)-[:KNOWS*]->(b)) RETURN length(path) AS hops"
)


@pytest.mark.parametrize("backend", ["igraph", "cugraph"])
def test_a_named_native_backend_is_the_one_an_ordinary_query_calls(backend: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Stand-ins for both native routines, so this runs without either library installed."""
    seen: list[str] = []

    def stand_in(name: str):
        def distances(*args, **kwargs):
            seen.append(name)
            raise ImportError(f"stand-in for {name}")

        return distances

    for name in ("igraph", "cugraph"):
        monkeypatch.setattr(native_shortest_path, f"{name}_shortest_path_distances", stand_in(name))

    # a named backend that cannot run is an error, not a silent fallback
    with pytest.raises(GFQLCallExecutionError, match=f"stand-in for {backend}"):
        _graph("pandas").gfql(_MATCH_QUERY, shortest_path_backend=backend)

    assert seen == [backend]


def test_a_default_call_after_a_named_one_is_default_again(monkeypatch: pytest.MonkeyPatch) -> None:
    graph = _graph("pandas")
    seen = _record_backend(monkeypatch)

    graph.gfql(_MATCH_QUERY, shortest_path_backend="bfs")
    graph.gfql(_MATCH_QUERY)

    assert seen == ["bfs", "auto"]


def test_a_with_match_reentry_query_preserves_the_per_call_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    graph = _graph("pandas")
    seen = _record_backend(monkeypatch)
    query = (
        "MATCH path = shortestPath((a:Person {id:'p1'})-[:KNOWS*]->(b:Person {id:'p3'})) "
        "WITH length(path) AS hops MATCH (m:Person {id:'p2'}) RETURN m.id AS m, hops"
    )

    result = graph.gfql(query, shortest_path_backend="bfs")

    assert seen == ["bfs"]
    assert _records(result._nodes, "pandas") == [{"m": "p2", "hops": 2}]


def _install_pandas_cugraph(monkeypatch: pytest.MonkeyPatch, builds: list) -> None:
    """pandas-backed cudf and a small cuGraph, so the reuse test needs neither igraph nor a GPU."""
    class _Arrow:
        def __init__(self, values):
            self.values = values

        def tolist(self):
            return self.values

    unique = pd.Series.unique
    monkeypatch.setattr(pd.Series, "unique", lambda self: pd.Series(unique(self), dtype=self.dtype))
    monkeypatch.setattr(pd.Series, "to_arrow", lambda self: _Arrow(self.tolist()), raising=False)
    cudf_mod = types.ModuleType("cudf")
    cudf_mod.DataFrame, cudf_mod.Series, cudf_mod.concat = pd.DataFrame, pd.Series, pd.concat  # type: ignore[attr-defined]

    class _Graph:
        def __init__(self, directed=False):
            builds.append(1)

        def from_cudf_edgelist(self, edges, source, destination):
            self.pairs = list(zip(edges[source].tolist(), edges[destination].tolist()))

    def bfs(graph, start):
        hops, frontier = {start: 0}, [start]
        while frontier:
            step = [y for x, y in graph.pairs if x in frontier and y not in hops]
            hops.update({y: hops[frontier[0]] + 1 for y in step})
            frontier = step
        return pd.DataFrame({"vertex": list(hops), "distance": list(hops.values())})

    cugraph_mod = types.ModuleType("cugraph")
    cugraph_mod.Graph, cugraph_mod.bfs = _Graph, bfs  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "cudf", cudf_mod)
    monkeypatch.setitem(sys.modules, "cugraph", cugraph_mod)


def test_a_named_cugraph_backend_reuses_the_native_graph_across_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    builds: list = []
    _install_pandas_cugraph(monkeypatch, builds)
    # with no bound edge id every call derives a new edge frame, so reuse needs one here (see PR 2881)
    graph = _graph("pandas")
    graph = graph.edges(graph._edges.assign(eid=[0, 1]), "s", "d").bind(edge="eid")

    for _ in range(3):
        assert _records(graph.gfql(_MATCH_QUERY, shortest_path_backend="cugraph")._nodes, "pandas") == [{"hops": 2}]

    assert len(builds) == 1


@pytest.mark.parametrize("query", ["MATCH (x:Person) RETURN x.id AS id", _MATCH_QUERY], ids=["no-path", "shortest-path"])
@pytest.mark.parametrize("value", ["unknown", "IGraph", None], ids=["unknown", "wrong-case", "none"])
def test_a_bad_backend_is_refused_before_the_query_is_compiled(query: str, value, monkeypatch: pytest.MonkeyPatch) -> None:
    def never(*args, **kwargs):
        raise AssertionError("compiled a query that should have been refused")

    monkeypatch.setattr(gfql_unified, "_compile_string_query", never)

    with pytest.raises(GFQLTypeError, match="unsupported shortest-path backend"):
        _graph("pandas").gfql(query, shortest_path_backend=value)
