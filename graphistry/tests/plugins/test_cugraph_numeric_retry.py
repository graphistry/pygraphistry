"""Tests for the scoped cuGraph numeric-id string-coercion retry (native cuGraph errors only)."""
from __future__ import annotations

import builtins
import gc
import logging
import sys
import types
import weakref
from typing import Any, List

import numpy as np
import pandas as pd
import pytest

import graphistry
from graphistry.plugins import cugraph as CG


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

    def merge(self, right: Any, *args: Any, **kwargs: Any) -> Any:
        keys = kwargs.get("on")
        for key in [keys] if isinstance(keys, str) else list(keys or []):
            if _kind(self[key]) != _kind(right[key]):
                raise ValueError(f"merge on {self[key].dtype} and {right[key].dtype} columns for key '{key}'")
        return super().merge(right, *args, **kwargs)


def _kind(column: Any) -> str:
    return "number" if pd.api.types.is_numeric_dtype(column.dtype) else "text"


def _concat(objs: Any, **kwargs: Any) -> Any:
    parts = list(objs)
    if isinstance(parts[0], pd.Series):
        columns = [parts]
    else:
        columns = [[frame[name] for frame in parts if name in frame.columns] for name in parts[0].columns]
    if any(len({_kind(column) for column in same}) > 1 for same in columns):
        raise ValueError("All columns must be the same type")
    joined = pd.concat(parts, **kwargs)
    return _FakeCudfSeries(joined) if isinstance(joined, pd.Series) else _FakeCudfFrame(joined)


def _fake_cudf() -> types.ModuleType:
    module = types.ModuleType("cudf")
    module.Series = _FakeCudfSeries  # type: ignore[attr-defined]
    module.DataFrame = _FakeCudfFrame  # type: ignore[attr-defined]
    module.from_pandas = lambda frame, **kwargs: _FakeCudfFrame(frame)  # type: ignore[attr-defined]
    module.concat = _concat  # type: ignore[attr-defined]
    module.__version__ = "25.02.02"
    api = types.ModuleType("cudf.api")
    api_types = types.ModuleType("cudf.api.types")
    api_types.is_numeric_dtype = pd.api.types.is_numeric_dtype  # type: ignore[attr-defined]
    module.api = api  # type: ignore[attr-defined]
    api.types = api_types  # type: ignore[attr-defined]

    def is_numeric_dtype(series: Any) -> bool:
        return bool(pd.api.types.is_numeric_dtype(series.dtype))

    api_types.is_numeric_dtype = is_numeric_dtype
    return module


class _Harness:
    """Fake cuGraph module recording Graph builds and algorithm calls."""

    def __init__(self, *, fail_on_numeric: bool = True, fail_on_string: bool = False,
                 numeric_error: Exception | None = None, string_error: Exception | None = None) -> None:
        self.fail_on_numeric = fail_on_numeric
        self.fail_on_string = fail_on_string
        self.numeric_error = numeric_error
        self.string_error = string_error
        self.edge_dtypes: List[str] = []
        self.edge_kinds: List[str] = []
        self.solver_calls: List[str] = []
        self.layout_calls: List[str] = []

    def make_module(self) -> types.ModuleType:
        harness = self
        module = types.ModuleType("cugraph")

        class Graph:
            def __init__(self, directed: bool = True) -> None:
                self.directed = directed
                self.vertices: Any = None
                self.edge_frame: Any = None
                self.source = "source"
                self.destination = "target"

            def from_cudf_edgelist(self, df: Any, source: str = "source", destination: str = "target", **kwargs: Any) -> None:
                harness.edge_dtypes.append(str(df[source].dtype))
                is_numeric = bool(pd.api.types.is_numeric_dtype(df[source]))
                is_string = bool(pd.api.types.is_string_dtype(df[source]))
                harness.edge_kinds.append("numeric" if is_numeric else ("string" if is_string else "other"))
                if is_numeric and harness.fail_on_numeric:
                    raise (harness.numeric_error if harness.numeric_error is not None
                           else ValueError("cuGraph: vertex identifiers must be strings when numeric ids are unsupported"))
                if (not is_numeric) and harness.fail_on_string:
                    raise (harness.string_error if harness.string_error is not None
                           else ValueError("cuGraph: vertex identifiers must be strings when numeric ids are unsupported"))
                self.source = source
                self.destination = destination
                self.edge_frame = df

            def add_nodes_from(self, values: Any) -> None:
                self.vertices = list(values)

            def vertex_list(self) -> List[Any]:
                if self.vertices is not None:
                    return list(self.vertices)
                frame = self.edge_frame
                return sorted(set(frame[self.source].tolist()) | set(frame[self.destination].tolist()))

            def is_multi_gpu(self) -> bool:
                return False

        def pagerank(graph: Any, **kwargs: Any) -> Any:
            harness.solver_calls.append("pagerank")
            vertices = graph.vertex_list()
            n = len(vertices)
            return _FakeCudfFrame({"vertex": vertices, "pagerank": [1.0 / n] * n})

        def force_atlas2(graph: Any, **kwargs: Any) -> Any:
            harness.layout_calls.append("force_atlas2")
            return _FakeCudfFrame({"vertex": graph.vertices, "x": [1.0] * len(graph.vertices), "y": [2.0] * len(graph.vertices)})

        def per_vertex(name: str, column: str, as_tuple: bool = False) -> Any:
            def solve(graph: Any, **kwargs: Any) -> Any:
                harness.solver_calls.append(name)
                vertices = graph.vertex_list()
                frame = _FakeCudfFrame({"vertex": vertices, column: list(range(len(vertices)))})
                return (frame, 0.5) if as_tuple else frame

            return solve

        module.betweenness_centrality = per_vertex("betweenness_centrality", "betweenness_centrality")  # type: ignore[attr-defined]
        module.louvain = per_vertex("louvain", "partition", as_tuple=True)  # type: ignore[attr-defined]
        module.connected_components = per_vertex("connected_components", "labels")  # type: ignore[attr-defined]
        module.Graph = Graph  # type: ignore[attr-defined]
        module.MultiGraph = Graph  # type: ignore[attr-defined]
        module.BiPartiteGraph = Graph  # type: ignore[attr-defined]
        module.pagerank = pagerank  # type: ignore[attr-defined]
        module.force_atlas2 = force_atlas2  # type: ignore[attr-defined]
        return module


@pytest.fixture(autouse=True)
def _fake_cudf_module(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "cudf", _fake_cudf())
    monkeypatch.setitem(sys.modules, "cudf.api", sys.modules["cudf"].api)
    monkeypatch.setitem(sys.modules, "cudf.api.types", sys.modules["cudf"].api.types)


def _install(monkeypatch: pytest.MonkeyPatch, harness: _Harness) -> None:
    monkeypatch.setitem(sys.modules, "cugraph", harness.make_module())


def _graph(edge_dict: Any, node_ids: Any = None, id_dtype: Any = np.int64) -> Any:
    edges = _FakeCudfFrame(edge_dict)
    if node_ids is None:
        node_ids = np.asarray([10, 20, 30], dtype=id_dtype)
    nodes = _FakeCudfFrame({"id": node_ids})
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


def test_post_solve_valueerror_propagates_without_retry(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    harness = _Harness(fail_on_numeric=False)
    _install(monkeypatch, harness)
    graph = _graph({"s": np.asarray([10, 20], dtype=np.int64), "d": np.asarray([20, 30], dtype=np.int64)})
    original_merge = _FakeCudfFrame.merge

    def failing_merge(self: Any, *args: Any, **kwargs: Any) -> Any:
        raise ValueError("post-solve merge failure")

    monkeypatch.setattr(_FakeCudfFrame, "merge", failing_merge)
    with caplog.at_level(logging.WARNING, logger="graphistry.plugins.cugraph"):
        with pytest.raises(ValueError) as excinfo:
            graph.compute_cugraph("pagerank")
    assert "post-solve merge failure" in str(excinfo.value)
    assert not isinstance(excinfo.value, CG.CuGraphNumericRetryError)
    assert harness.solver_calls == ["pagerank"]
    assert harness.edge_kinds == ["numeric"]
    assert "coercing to strings" not in caplog.text
    monkeypatch.setattr(_FakeCudfFrame, "merge", original_merge)


def test_native_numeric_valueerror_is_retried_on_string_ids(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    harness = _Harness(fail_on_numeric=True)
    _install(monkeypatch, harness)
    graph = _graph({"s": np.asarray([10, 20], dtype=np.int64), "d": np.asarray([20, 30], dtype=np.int64)})
    with caplog.at_level(logging.WARNING, logger="graphistry.plugins.cugraph"):
        result = graph.compute_cugraph("pagerank")
    assert harness.edge_kinds == ["numeric", "string"]
    assert harness.edge_dtypes[0] == "int64"
    assert harness.solver_calls == ["pagerank"]
    assert "coercing to strings and retrying" in caplog.text
    assert str(result._nodes["id"].dtype) == "int64"
    assert sorted(int(value) for value in result._nodes["id"]) == [10, 20, 30]
    assert len(result._nodes) == 3


def test_non_numeric_edges_are_never_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    harness = _Harness(fail_on_numeric=False, fail_on_string=True)
    _install(monkeypatch, harness)
    graph = _graph(
        {"s": np.asarray(["a", "b"], dtype=object), "d": np.asarray(["b", "c"], dtype=object)},
        node_ids=np.asarray(["a", "b", "c"], dtype=object),
    )
    with pytest.raises(ValueError) as excinfo:
        graph.compute_cugraph("pagerank")
    assert "vertex identifiers must be strings" in str(excinfo.value)
    assert type(excinfo.value) is ValueError
    assert harness.edge_kinds == ["string"]
    assert harness.solver_calls == []


def test_retry_failure_reraises_the_original_error(monkeypatch: pytest.MonkeyPatch) -> None:
    harness = _Harness(fail_on_numeric=True, fail_on_string=True)
    _install(monkeypatch, harness)
    graph = _graph({"s": np.asarray([10, 20], dtype=np.int64), "d": np.asarray([20, 30], dtype=np.int64)})
    with pytest.raises(ValueError) as excinfo:
        graph.compute_cugraph("pagerank")
    assert "numeric ids are unsupported" in str(excinfo.value)
    assert harness.edge_kinds == ["numeric", "string"]
    assert harness.edge_dtypes[0] == "int64"
    # the public boundary re-raises the original cuGraph ValueError, not the internal marker subclass
    assert type(excinfo.value) is ValueError
    assert excinfo.value.args == ("cuGraph: vertex identifiers must be strings when numeric ids are unsupported",)


def test_failed_retry_reraises_the_original_two_argument_cugraph_error(monkeypatch: pytest.MonkeyPatch) -> None:
    two_part = ValueError(
        "one or more vertices are invalid. Call the method has_vertex ",
        "to identify the invalid vertices",
    )
    harness = _Harness(fail_on_numeric=True, fail_on_string=True, numeric_error=two_part)
    _install(monkeypatch, harness)
    graph = _graph({"s": np.asarray([10, 20], dtype=np.int64), "d": np.asarray([20, 30], dtype=np.int64)})
    with pytest.raises(ValueError) as excinfo:
        graph.compute_cugraph("pagerank")
    assert type(excinfo.value) is ValueError
    assert excinfo.value.args == two_part.args
    assert harness.edge_kinds == ["numeric", "string"]


def test_not_retryable_native_error_reraises_the_original_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    harness = _Harness(fail_on_numeric=True)
    _install(monkeypatch, harness)
    edges = pd.DataFrame({"s": np.asarray([10, 20], dtype=np.int64), "d": np.asarray([20, 30], dtype=np.int64)})
    nodes = pd.DataFrame({"id": np.asarray([10, 20, 30], dtype=np.int64)})
    graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    assert not CG._is_retryable_cugraph_call(graph)
    with pytest.raises(ValueError) as excinfo:
        graph.compute_cugraph("pagerank")
    assert type(excinfo.value) is ValueError
    assert excinfo.value.args == ("cuGraph: vertex identifiers must be strings when numeric ids are unsupported",)
    assert harness.edge_kinds == ["numeric"]  # no string retry
    assert harness.solver_calls == []


def test_layout_native_numeric_valueerror_is_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    harness = _Harness(fail_on_numeric=True)
    _install(monkeypatch, harness)
    graph = _graph({"s": np.asarray([10, 20], dtype=np.int64), "d": np.asarray([20, 30], dtype=np.int64)})
    result = graph.layout_cugraph("force_atlas2", bind_position=False, play=None)
    assert harness.edge_kinds == ["numeric", "string"]
    assert harness.edge_dtypes[0] == "int64"
    assert harness.layout_calls == ["force_atlas2"]
    assert "x" in result._nodes.columns and "y" in result._nodes.columns
    assert len(result._nodes) == 3


def test_layout_retry_failure_reraises_the_original_error(monkeypatch: pytest.MonkeyPatch) -> None:
    harness = _Harness(fail_on_numeric=True, fail_on_string=True)
    _install(monkeypatch, harness)
    graph = _graph({"s": np.asarray([10, 20], dtype=np.int64), "d": np.asarray([20, 30], dtype=np.int64)})
    with pytest.raises(ValueError) as excinfo:
        graph.layout_cugraph("force_atlas2", bind_position=False, play=None)
    assert type(excinfo.value) is ValueError
    assert excinfo.value.args == ("cuGraph: vertex identifiers must be strings when numeric ids are unsupported",)
    assert harness.edge_kinds == ["numeric", "string"]


def test_registry_lookup_finds_single_and_dask_functions_and_reports_absent_ones() -> None:
    module = types.ModuleType("cugraph")
    module.pagerank = len  # type: ignore[attr-defined]
    assert CG._cugraph_entrypoint(module, "pagerank") is len
    assert CG._find_cugraph_entrypoint(module, "dask.pagerank") is None
    with pytest.raises(AttributeError, match="has no attribute 'louvain'"):
        CG._cugraph_entrypoint(module, "louvain")
    module.dask = types.ModuleType("cugraph.dask")  # type: ignore[attr-defined]
    module.dask.pagerank = max  # type: ignore[attr-defined]
    assert CG._find_cugraph_entrypoint(module, "dask.pagerank") is max
    assert CG._find_cugraph_entrypoint(module, "dask.louvain") is None


def _two_edges(dtype: Any = np.int64) -> Any:
    return {"s": np.asarray([10, 20], dtype=dtype), "d": np.asarray([20, 30], dtype=dtype)}


@pytest.mark.parametrize("call", [
    lambda g: g.to_cugraph(),
    lambda g: CG.to_cugraph_simple_graph(g),
    lambda g: CG.to_cugraph_arc_graph(g),
    lambda g: CG.compute_cugraph_core(g, "pagerank"),
    lambda g: CG.layout_cugraph_core(g, "force_atlas2", bind_position=False, play=None),
], ids=["to_cugraph", "simple_graph", "arc_graph", "compute_core", "layout_core"])
def test_calls_that_never_retry_raise_the_librarys_own_error(monkeypatch: pytest.MonkeyPatch, call: Any) -> None:
    raised = ValueError("first", "second")
    harness = _Harness(fail_on_numeric=True, numeric_error=raised)
    _install(monkeypatch, harness)

    with pytest.raises(ValueError) as excinfo:
        call(_graph(_two_edges()))

    assert excinfo.value is raised and excinfo.value.args == ("first", "second")


@pytest.mark.parametrize("fail_on_string, numeric_edges", [(True, True), (False, False)], ids=["retry-fails-too", "not-retryable"])
def test_a_handled_error_frees_the_graphs_without_a_gc_pass(monkeypatch: pytest.MonkeyPatch, fail_on_string: bool, numeric_edges: bool) -> None:
    """A caller that falls back to something smaller must not wait for the cycle collector to get device memory back."""
    harness = _Harness(fail_on_numeric=True, fail_on_string=fail_on_string)
    _install(monkeypatch, harness)
    built: List[Any] = []
    graph_class = sys.modules["cugraph"].Graph
    original_init = graph_class.__init__

    def tracked_init(self: Any, *args: Any, **kwargs: Any) -> None:
        original_init(self, *args, **kwargs)
        built.append(weakref.ref(self))

    monkeypatch.setattr(graph_class, "__init__", tracked_init)
    if numeric_edges:
        graph = _graph(_two_edges())
    else:
        edges = pd.DataFrame(_two_edges())
        graph = graphistry.nodes(pd.DataFrame({"id": [10, 20, 30]}), "id").edges(edges, "s", "d")
        harness.fail_on_numeric = True
    logging.disable(logging.CRITICAL)  # a captured log record would keep the traceback alive
    gc.disable()
    try:
        try:
            graph.compute_cugraph("pagerank")
        except ValueError as exc:
            assert exc.__context__ is None or type(exc.__context__) is ValueError  # no internal wrapper in the chain
        else:
            raise AssertionError("expected the cuGraph error")
        assert built and [ref() for ref in built] == [None] * len(built)
    finally:
        gc.enable()
        logging.disable(logging.NOTSET)


def _raise_on_numeric_once(state: List[str], values: Any) -> None:
    numeric = pd.api.types.is_numeric_dtype(pd.Series(list(values)))
    state.append("numeric" if numeric else "string")
    if numeric:
        raise ValueError("numeric ids refused here")


@pytest.mark.parametrize("step", ["constructor", "add_nodes_from", "algorithm"])
def test_an_error_from_any_cugraph_call_is_retried(monkeypatch: pytest.MonkeyPatch, step: str) -> None:
    harness = _Harness(fail_on_numeric=False)
    _install(monkeypatch, harness)
    module = sys.modules["cugraph"]
    seen: List[str] = []
    if step == "constructor":
        original_init = module.Graph.__init__

        def init(self: Any, *args: Any, **kwargs: Any) -> None:
            seen.append("call")
            if len(seen) == 1:
                raise ValueError("constructor refused")
            original_init(self, *args, **kwargs)

        monkeypatch.setattr(module.Graph, "__init__", init)
    elif step == "add_nodes_from":
        original_add = module.Graph.add_nodes_from

        def add(self: Any, values: Any) -> None:
            _raise_on_numeric_once(seen, values)
            original_add(self, values)

        monkeypatch.setattr(module.Graph, "add_nodes_from", add)
    else:
        original_solve = module.pagerank

        def solve(graph: Any, **kwargs: Any) -> Any:
            _raise_on_numeric_once(seen, graph.vertex_list())
            return original_solve(graph, **kwargs)

        monkeypatch.setattr(module, "pagerank", solve)

    # "pagerank" builds its own arc graph; add_nodes_from is on the plain to_cugraph route
    if step == "add_nodes_from":
        module.betweenness_centrality = lambda graph, **kwargs: _FakeCudfFrame(  # type: ignore[attr-defined]
            {"vertex": graph.vertex_list(), "betweenness_centrality": [0.0] * len(graph.vertex_list())})
        result = _graph(_two_edges()).compute_cugraph("betweenness_centrality")
    else:
        result = _graph(_two_edges()).compute_cugraph("pagerank")

    assert len(seen) == 2 and len(result._nodes) == 3


def test_a_pandas_edgelist_error_is_the_librarys_own(monkeypatch: pytest.MonkeyPatch) -> None:
    raised = ValueError("pandas loader refused")
    harness = _Harness(fail_on_numeric=False)
    _install(monkeypatch, harness)

    def refuse(self: Any, *args: Any, **kwargs: Any) -> None:
        raise raised

    monkeypatch.setattr(sys.modules["cugraph"].Graph, "from_pandas_edgelist", refuse, raising=False)
    graph = graphistry.nodes(pd.DataFrame({"id": [10, 20, 30]}), "id").edges(pd.DataFrame(_two_edges()), "s", "d")

    with pytest.raises(ValueError) as excinfo:
        graph.compute_cugraph("betweenness_centrality")

    assert excinfo.value is raised


@pytest.mark.parametrize("branch", ["edge_algorithm", "graph_returning", "layout"])
def test_our_own_post_processing_error_is_not_retried_on_any_branch(monkeypatch: pytest.MonkeyPatch, branch: str) -> None:
    harness = _Harness(fail_on_numeric=False)
    _install(monkeypatch, harness)
    module = sys.modules["cugraph"]
    calls: List[str] = []

    def fail(*args: Any, **kwargs: Any) -> Any:
        raise ValueError("our post-processing")

    graph = _graph(_two_edges())
    if branch == "edge_algorithm":
        module.jaccard = lambda built, **kwargs: (calls.append("jaccard"), _FakeCudfFrame(  # type: ignore[attr-defined]
            {"source": [10], "destination": [20], "jaccard_coeff": [1.0]}))[1]
        monkeypatch.setattr(_FakeCudfFrame, "merge", fail)
        method, args = graph.compute_cugraph, ("jaccard",)
    elif branch == "graph_returning":
        class _Returned:
            source_columns = "src"
            destination_columns = "dst"

        module.minimum_spanning_tree = lambda built, **kwargs: (calls.append("mst"), _Returned())[1]  # type: ignore[attr-defined]
        monkeypatch.setattr(CG, "from_cugraph", fail)
        method, args = graph.compute_cugraph, ("minimum_spanning_tree",)
    else:
        original_layout = module.force_atlas2
        module.force_atlas2 = lambda built, **kwargs: (calls.append("layout"), original_layout(built, **kwargs))[1]  # type: ignore[attr-defined]
        monkeypatch.setattr(_FakeCudfFrame, "merge", fail)
        method, args = graph.layout_cugraph, ("force_atlas2",)

    with pytest.raises(ValueError, match="our post-processing"):
        method(*args)

    assert len(calls) == 1 and harness.edge_kinds == ["numeric"]


def test_the_retry_restores_a_32_bit_id_dtype(monkeypatch: pytest.MonkeyPatch) -> None:
    harness = _Harness(fail_on_numeric=True)
    _install(monkeypatch, harness)

    result = _graph(_two_edges(np.int32), id_dtype=np.int32).compute_cugraph("pagerank")

    assert harness.edge_dtypes[0] == "int32" and harness.edge_kinds == ["numeric", "string"]
    assert str(result._nodes["id"].dtype) == "int32" and str(result._edges["s"].dtype) == "int32"


# the routes a real stack lost when only cuGraph's own errors retried: int64 edge ids against a text node table
LOST_ON_TEXT_NODES = [
    ("pagerank", {}), ("betweenness_centrality", {}), ("louvain", {"directed": False}),
    ("connected_components", {"directed": False}), ("layout", {}),
]


def _text_node_graph() -> Any:
    edges = {"s": np.asarray([10, 20], dtype=np.int64), "d": np.asarray([20, 30], dtype=np.int64)}
    return _graph(edges, node_ids=np.asarray(["10", "20", "30", "40"], dtype=object))


def _run_route(graph: Any, route: str, options: Any) -> Any:
    return graph.layout_cugraph("force_atlas2") if route == "layout" else graph.compute_cugraph(route, **options)


@pytest.mark.parametrize("route, options", LOST_ON_TEXT_NODES, ids=[r for r, _ in LOST_ON_TEXT_NODES])
def test_text_node_ids_over_numeric_edges_are_cast_first_and_solved_once(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, route: str, options: Any
) -> None:
    harness = _Harness(fail_on_numeric=False)  # the library takes numeric ids; it is our merge that cannot
    _install(monkeypatch, harness)

    with caplog.at_level(logging.WARNING, logger="graphistry.plugins.cugraph"):
        result = _run_route(_text_node_graph(), route, options)

    assert harness.edge_kinds == ["numeric"]  # one build: the node ids were cast, the edges left as they are
    assert len(harness.solver_calls) + len(harness.layout_calls) == 1
    assert "coercing to strings and retrying" not in caplog.text
    assert str(result._edges["s"].dtype) == "int64"
    assert str(result._nodes["id"].dtype) == "int64" and sorted(result._nodes["id"].tolist())[:3] == [10, 20, 30]


@pytest.mark.parametrize("edge_dtype, node_ids", [
    (np.int64, np.asarray([10, 20, 30], dtype=np.int64)),
    (np.int32, np.asarray([10, 20, 30], dtype=np.int64)),
    (np.int64, np.asarray([10.0, 20.0, 30.0], dtype=np.float64)),
], ids=["same-kind", "int32-over-int64", "int64-over-float64"])
def test_numeric_ids_are_not_cast(monkeypatch: pytest.MonkeyPatch, edge_dtype: Any, node_ids: Any) -> None:
    harness = _Harness(fail_on_numeric=False)
    _install(monkeypatch, harness)
    edges = {"s": np.asarray([10, 20], dtype=edge_dtype), "d": np.asarray([20, 30], dtype=edge_dtype)}

    _graph(edges, node_ids=node_ids).compute_cugraph("pagerank")

    assert harness.edge_kinds == ["numeric"]


def test_a_cast_graph_that_cugraph_rejects_is_retried_like_any_numeric_graph(monkeypatch: pytest.MonkeyPatch) -> None:
    harness = _Harness(fail_on_numeric=True)
    _install(monkeypatch, harness)

    result = _text_node_graph().compute_cugraph("pagerank")

    assert harness.edge_kinds == ["numeric", "string"]
    assert str(result._nodes["id"].dtype) == "int64"


def test_the_id_kind_check_reads_dtypes_only(monkeypatch: pytest.MonkeyPatch) -> None:
    graph = _text_node_graph()
    scanned: List[str] = []
    for name in ("unique", "nunique", "isin", "astype", "to_pandas"):
        monkeypatch.setattr(_FakeCudfSeries, name, lambda self, *a, _name=name, **k: scanned.append(_name))

    assert CG._node_ids_are_text_over_numeric_edges(graph) is True
    assert scanned == []


def _install_path_solvers(monkeypatch: pytest.MonkeyPatch, harness: _Harness, source_marker: Any) -> None:
    """bfs and sssp as cuGraph shapes them: predecessors are vertex ids, in the dtype the graph was built with."""
    module = harness.make_module()

    def solve(graph: Any, **kwargs: Any) -> Any:
        harness.solver_calls.append("path")
        frame = graph.edge_frame
        vertices = sorted(set(frame[graph.source].tolist()) | set(frame[graph.destination].tolist()))  # those on an edge
        predecessors = pd.Series([source_marker, *vertices[:-1]], dtype=graph.edge_frame[graph.source].dtype)
        return _FakeCudfFrame({"vertex": vertices, "distance": list(range(len(vertices))), "predecessor": predecessors})

    module.bfs = module.sssp = solve  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "cugraph", module)


def _path_graph(edge_dtype: Any, node_ids: List[str]) -> Any:
    edges = {"s": np.asarray([10, 20], dtype=edge_dtype), "d": np.asarray([20, 30], dtype=edge_dtype)}
    return _graph(edges, node_ids=np.asarray(node_ids, dtype=object))


def _install_searches(monkeypatch: pytest.MonkeyPatch, harness: _Harness) -> None:
    """bfs and sssp as cuGraph checks them: the start must be a vertex, compared by value against the graph's ids."""
    _install(monkeypatch, harness)
    module = sys.modules["cugraph"]

    def solve(graph: Any, **kwargs: Any) -> Any:
        frame = graph.edge_frame
        vertices = sorted(set(frame[graph.source].tolist()) | set(frame[graph.destination].tolist()))
        start = kwargs.get("source", kwargs.get("start"))
        if start not in vertices:
            raise ValueError(f"Vertex {start} is not valid")
        harness.solver_calls.append("path")
        return _FakeCudfFrame({"vertex": pd.Series(vertices, dtype=frame[graph.source].dtype),
                               "distance": list(range(len(vertices))),
                               "predecessor": pd.Series([-1, *vertices[:-1]], dtype="int64")})

    module.bfs = module.sssp = module.shortest_path = solve  # type: ignore[attr-defined]


@pytest.mark.parametrize("alg, params", [("sssp", {"source": 10}), ("shortest_path", {"source": 10}), ("bfs", {"start": 10})])
def test_an_integer_start_works_over_a_text_node_table(monkeypatch: pytest.MonkeyPatch, alg: str, params: Any) -> None:
    harness = _Harness(fail_on_numeric=False)
    _install_searches(monkeypatch, harness)

    nodes = _text_node_graph().compute_cugraph(alg, params=params)._nodes.sort_values("id")

    assert harness.edge_kinds == ["numeric"] and harness.solver_calls == ["path"]
    assert pd.api.types.is_numeric_dtype(nodes["predecessor"].dtype) and nodes["predecessor"].tolist()[:3] == [-1, 10, 20]
    assert pd.isna(nodes[alg].tolist()[3]) and pd.isna(nodes["predecessor"].tolist()[3])  # node 40: no edge


@pytest.mark.parametrize("fail_on_numeric", [False, True], ids=["cast", "retry"])
def test_a_layout_keeps_its_bindings_and_play(monkeypatch: pytest.MonkeyPatch, fail_on_numeric: bool) -> None:
    harness = _Harness(fail_on_numeric=fail_on_numeric)
    _install(monkeypatch, harness)

    result = _text_node_graph().layout_cugraph("force_atlas2", x_out_col="px", y_out_col="py", play=3)

    assert (result._point_x, result._point_y) == ("px", "py") and result._url_params["play"] == 3
    assert {"px", "py"} <= set(result._nodes.columns)


@pytest.mark.parametrize("ids, edge_dtype", [
    (["010", "20", "30"], np.int64), (["10.0", "20", "3e1"], np.int64), (["+10", "0020", "30.00"], np.int32),
    (["10", "20", "30"], np.float64), (["10.0", "20.0", "30"], np.float64), (["10", "20", "30"], np.uint32),
], ids=["leading-zero", "decimal-spellings", "signs-int32", "float-edges", "float-edges-spelled", "uint32"])
def test_text_node_ids_match_the_edges_by_number(monkeypatch: pytest.MonkeyPatch, ids: List[str], edge_dtype: Any) -> None:
    harness = _Harness(fail_on_numeric=False)
    _install(monkeypatch, harness)
    edges = {"s": np.asarray([10, 20], dtype=edge_dtype), "d": np.asarray([20, 30], dtype=edge_dtype)}

    result = _graph(edges, node_ids=np.asarray(ids, dtype=object)).compute_cugraph("betweenness_centrality")

    nodes = result._nodes.sort_values("id")
    assert str(nodes["id"].dtype) == str(np.dtype(edge_dtype)) and nodes["id"].tolist() == [10, 20, 30]
    assert nodes["betweenness_centrality"].notna().all()


@pytest.mark.parametrize("bad, edge_dtype", [
    ("a", np.int64), ("", np.int64), ("10.5", np.int64), ("9223372036854775808", np.int64),
    ("2147483648", np.int32), ("-1", np.uint32), ("18446744073709551616", np.uint64), ("x", np.float64),
    ("30\n", np.int64), ("9007199254740993.0", np.int64),
])
def test_a_text_id_that_cannot_be_an_edge_id_raises_before_the_solve(
    monkeypatch: pytest.MonkeyPatch, bad: str, edge_dtype: Any
) -> None:
    harness = _Harness(fail_on_numeric=False)
    _install(monkeypatch, harness)
    edges = {"s": np.asarray([10, 20], dtype=edge_dtype), "d": np.asarray([20, 30], dtype=edge_dtype)}

    with pytest.raises(ValueError) as excinfo:
        _graph(edges, node_ids=np.asarray(["10", "20", bad], dtype=object)).compute_cugraph("pagerank")

    assert "node id column 'id'" in str(excinfo.value) and repr(bad) in str(excinfo.value)
    assert harness.edge_kinds == [] and harness.solver_calls == []


@pytest.mark.parametrize("edge_dtype, top", [(np.int64, 2 ** 63 - 1), (np.uint64, 2 ** 64 - 1), (np.uint64, 2 ** 63 + 5)])
def test_large_ids_are_cast_exactly(edge_dtype: Any, top: int) -> None:
    low = -5 if np.dtype(edge_dtype).kind == "i" else 0
    ids = _FakeCudfSeries([str(top), str(low), None], dtype=object)

    out = CG._text_ids_as_numbers(ids, np.dtype(edge_dtype), "id")

    assert out.isna().tolist() == [False, False, True]  # pandas floats this column, cuDF does not: values checked below
    whole = CG._text_ids_as_numbers(ids.dropna(), np.dtype(edge_dtype), "id")
    assert str(whole.dtype) == str(np.dtype(edge_dtype)) and [int(v) for v in whole] == [top, low]


def test_a_null_node_id_stays_null(monkeypatch: pytest.MonkeyPatch) -> None:
    ids = _FakeCudfSeries(["10", None, "30"], dtype=object)

    out = CG._text_ids_as_numbers(ids, np.dtype("int64"), "id")

    assert out.isna().tolist() == [False, True, False] and out.dropna().tolist() == [10, 30]


def test_categorical_text_node_ids_are_matched(monkeypatch: pytest.MonkeyPatch) -> None:
    harness = _Harness(fail_on_numeric=False)
    _install(monkeypatch, harness)
    ids = pd.Categorical(["10", "20", "30"])

    result = _graph(_two_edges(), node_ids=ids).compute_cugraph("pagerank")

    assert harness.edge_kinds == ["numeric"] and sorted(result._nodes["id"].tolist()) == [10, 20, 30]
    assert result._nodes["pagerank"].notna().all()


def test_endpoint_columns_of_two_kinds_are_not_rescued_in_undirected_pagerank(monkeypatch: pytest.MonkeyPatch) -> None:
    """Our own concat of the two directions refuses them; that error is not cuGraph's, so nothing is retried."""
    harness = _Harness(fail_on_numeric=False)
    _install(monkeypatch, harness)
    edges = {"s": np.asarray([10, 20], dtype=np.int64), "d": np.asarray(["20", "30"], dtype=object)}

    with pytest.raises(ValueError, match="same type"):
        _graph(edges).compute_cugraph("pagerank", directed=False)

    assert harness.solver_calls == []


def test_a_node_column_named_like_a_result_column_is_left_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    harness = _Harness(fail_on_numeric=False)
    _install(monkeypatch, harness)
    edges = _FakeCudfFrame(_two_edges())
    nodes = _FakeCudfFrame({"predecessor": np.asarray(["10", "20", "30"], dtype=object)})

    result = graphistry.nodes(nodes, "predecessor").edges(edges, "s", "d").compute_cugraph("betweenness_centrality")

    assert sorted(result._nodes["predecessor"].tolist()) == [10, 20, 30]


def test_edge_algorithms_do_not_cast_the_node_table(monkeypatch: pytest.MonkeyPatch) -> None:
    harness = _Harness(fail_on_numeric=False)
    _install(monkeypatch, harness)
    sys.modules["cugraph"].jaccard = lambda built, **kwargs: _FakeCudfFrame(  # type: ignore[attr-defined]
        {"source": [10], "destination": [20], "jaccard_coeff": [1.0]})

    result = _text_node_graph().compute_cugraph("jaccard")

    assert result._nodes["id"].tolist() == ["10", "20", "30", "40"]


def _refuse_numbers_once(seen: List[str], graph: Any) -> None:
    numeric = pd.api.types.is_numeric_dtype(graph.edge_frame[graph.source])
    seen.append("numeric" if numeric else "string")
    if numeric:
        raise ValueError("numeric ids refused here")


@pytest.mark.parametrize("branch", ["edge_algorithm", "graph_returning", "distributed", "layout"])
def test_a_cugraph_error_is_retried_on_every_branch(monkeypatch: pytest.MonkeyPatch, branch: str) -> None:
    harness = _Harness(fail_on_numeric=False)
    _install(monkeypatch, harness)
    module = sys.modules["cugraph"]
    seen: List[str] = []
    graph = _graph(_two_edges())
    if branch == "edge_algorithm":
        def jaccard(built: Any, **kwargs: Any) -> Any:
            _refuse_numbers_once(seen, built)
            return _FakeCudfFrame({"source": ["10"], "destination": ["20"], "jaccard_coeff": [1.0]})

        module.jaccard = jaccard  # type: ignore[attr-defined]
        graph.compute_cugraph("jaccard")
    elif branch == "graph_returning":
        class _Returned:
            source_columns = "src"
            destination_columns = "dst"

        def tree(built: Any, **kwargs: Any) -> Any:
            _refuse_numbers_once(seen, built)
            return _Returned()

        module.minimum_spanning_tree = tree  # type: ignore[attr-defined]
        monkeypatch.setattr(CG, "from_cugraph", lambda self, *a, **k: self)
        monkeypatch.setattr(CG, "_restore_graph_return_edge_attrs", lambda res, *a, **k: res)
        graph.compute_cugraph("minimum_spanning_tree")
    elif branch == "distributed":
        class _Lazy:
            def __init__(self, frame: Any) -> None:
                self.frame = frame

            def compute(self) -> Any:
                return self.frame

        def pagerank(built: Any, **kwargs: Any) -> Any:
            _refuse_numbers_once(seen, built)
            vertices = built.vertex_list()
            return _Lazy(_FakeCudfFrame({"vertex": vertices, "pagerank": [1.0] * len(vertices)}))

        module.dask = types.SimpleNamespace(pagerank=pagerank)  # type: ignore[attr-defined]
        monkeypatch.setattr(module.Graph, "is_multi_gpu", lambda self: True)
        graph.compute_cugraph("pagerank")
    else:
        original = module.force_atlas2

        def layout(built: Any, **kwargs: Any) -> Any:
            _refuse_numbers_once(seen, built)
            return original(built, **kwargs)

        module.force_atlas2 = layout  # type: ignore[attr-defined]
        graph.layout_cugraph("force_atlas2")

    assert seen == ["numeric", "string"]


@pytest.mark.parametrize("method", ["compute", "layout"])
def test_a_retry_that_fails_differently_keeps_the_first_error_as_its_cause(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, method: str
) -> None:
    second = RuntimeError("second")
    harness = _Harness(fail_on_numeric=True, fail_on_string=True, numeric_error=ValueError("first"), string_error=second)
    _install(monkeypatch, harness)
    graph = _graph(_two_edges())

    with caplog.at_level(logging.WARNING, logger="graphistry.plugins.cugraph"), pytest.raises(RuntimeError) as excinfo:
        graph.compute_cugraph("pagerank") if method == "compute" else graph.layout_cugraph("force_atlas2")

    assert excinfo.value is second and str(excinfo.value.__cause__) == "first"
    assert "(first)" in caplog.text


@pytest.mark.parametrize("call", [
    lambda g: g.compute_cugraph("pagerank"),
    lambda g: g.layout_cugraph("force_atlas2"),
], ids=["compute", "layout"])
def test_a_retry_without_a_node_table_returns_numeric_ids(monkeypatch: pytest.MonkeyPatch, call: Any) -> None:
    harness = _Harness(fail_on_numeric=True)
    _install(monkeypatch, harness)
    module = sys.modules["cugraph"]
    original = module.force_atlas2

    def layout(built: Any, **kwargs: Any) -> Any:
        vertices = built.vertex_list()
        built.vertices = vertices
        return original(built, **kwargs)

    module.force_atlas2 = layout  # type: ignore[attr-defined]

    result = call(graphistry.edges(_FakeCudfFrame(_two_edges()), "s", "d"))

    assert harness.edge_kinds[-1] == "string" and str(result._edges["s"].dtype) == "int64"
    assert str(result._nodes[result._node].dtype) == "int64" and sorted(result._nodes[result._node].tolist()) == [10, 20, 30]


@pytest.mark.parametrize("error", [ImportError, RuntimeError, AttributeError, OSError])
@pytest.mark.parametrize("fault", ["import", "attribute"])
def test_a_broken_cudf_does_not_raise_from_the_checks_at_entry(monkeypatch: pytest.MonkeyPatch, error: Any, fault: str) -> None:
    class Broken(types.ModuleType):
        def __getattr__(self, name: str) -> Any:
            raise error("broken cuDF")

    plain_import = builtins.__import__

    def broken_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name.split(".")[0] == "cudf":
            raise error("broken cuDF")
        return plain_import(name, *args, **kwargs)

    if fault == "import":
        monkeypatch.setattr(builtins, "__import__", broken_import)
    else:
        monkeypatch.setitem(sys.modules, "cudf", Broken("cudf"))
    edges = pd.DataFrame({"s": [0, 1], "d": [1, 2]})
    no_nodes = graphistry.edges(edges, "s", "d")
    text_nodes = no_nodes.nodes(pd.DataFrame({"id": ["0", "1", "2"]}), "id")
    numeric_nodes = no_nodes.nodes(pd.DataFrame({"id": [0, 1, 2]}), "id")

    for g in (no_nodes, numeric_nodes, text_nodes):
        assert CG._node_ids_are_text_over_numeric_edges(g) is False
        assert CG._is_retryable_cugraph_call(g) is False


def _cast(edge_dict: Any, nodes: Any) -> Any:
    g = graphistry.edges(_FakeCudfFrame(edge_dict), "s", "d").nodes(nodes, "id")
    assert CG._node_ids_are_text_over_numeric_edges(g) is True
    return CG._with_node_ids_as_edge_ids(g)._nodes["id"]


@pytest.mark.parametrize("edge_dtype", [np.int64, np.uint64])
def test_pandas_text_ids_with_a_null_keep_large_values_exact(edge_dtype: Any) -> None:
    large = int(np.iinfo(edge_dtype).max)
    ids = _cast({"s": np.asarray([large], dtype=edge_dtype), "d": np.asarray([large - 1], dtype=edge_dtype)},
                pd.DataFrame({"id": [str(large), str(large - 1), None]}))

    assert ids.dtype.kind in "iu" and ids.iloc[:2].tolist() == [large, large - 1] and ids.isna().tolist() == [False, False, True]


def test_bool_edges_are_not_a_type_to_cast_text_ids_to(monkeypatch: pytest.MonkeyPatch) -> None:
    g = _graph({"s": np.asarray([True, False]), "d": np.asarray([False, True])}, np.asarray(["0", "1"], dtype=object))

    assert CG._node_ids_are_text_over_numeric_edges(g) is False


def test_mixed_integer_edge_types_cast_to_the_type_that_holds_both() -> None:
    ids = _cast({"s": np.asarray([1], dtype=np.int32), "d": np.asarray([5_000_000_000], dtype=np.int64)},
                _FakeCudfFrame({"id": np.asarray(["1", "5000000000"], dtype=object)}))

    assert ids.dtype == np.int64 and ids.tolist() == [1, 5_000_000_000]


def test_signed_with_unsigned_64_bit_edges_is_not_cast() -> None:
    g = _graph({"s": np.asarray([1], dtype=np.uint64), "d": np.asarray([2], dtype=np.int64)}, np.asarray(["1", "2"], dtype=object))

    assert CG._node_ids_are_text_over_numeric_edges(g) is False


@pytest.mark.filterwarnings("ignore:overflow encountered in cast:RuntimeWarning")  # pandas warns as it casts 1e40
@pytest.mark.parametrize("text, dtype", [("\u0662", np.int64), ("\u0662.0", np.float64), ("1e40", np.float32), ("-1e400", np.float64)])
def test_text_that_is_no_id_of_the_edge_type_is_refused_with_our_message(text: str, dtype: Any) -> None:
    edges = {"s": np.asarray([1], dtype=dtype), "d": np.asarray([2], dtype=dtype)}

    with pytest.raises(ValueError, match="which is not an id of the edge id type"):
        _cast(edges, _FakeCudfFrame({"id": np.asarray(["1", text], dtype=object)}))


@pytest.mark.parametrize("ids", [["1", "5000000000"], [1, 5_000_000_000]], ids=["text-nodes", "int-nodes"])
def test_the_text_retry_keeps_each_edge_columns_type_on_mixed_integer_edges(monkeypatch: pytest.MonkeyPatch, ids: List[Any]) -> None:
    _install(monkeypatch, _Harness())  # cuGraph refuses the numeric graph, so the text retry runs
    nodes = np.asarray(ids, dtype=object if isinstance(ids[0], str) else np.int64)
    g = _graph({"s": np.asarray([1], dtype=np.int32), "d": np.asarray([5_000_000_000], dtype=np.int64)}, nodes)

    out = g.compute_cugraph("pagerank")

    assert (out._edges["s"].dtype, out._edges["d"].dtype, out._nodes["id"].dtype) == (np.int32, np.int64, np.int64)
    assert out._edges["d"].tolist() == [5_000_000_000] and sorted(out._nodes["id"].tolist()) == [1, 5_000_000_000]
