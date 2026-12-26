from importlib.metadata import PackageNotFoundError, version
import pandas as pd
import pytest
from itertools import product
from inspect import signature

def require_dispatch_dependency(dependency: str) -> None:
    distributions = {
        "scipy": ("scipy",),
        "graphblas": ("python-graphblas",),
        "networkit": ("networkit",),
    }
    for distribution in distributions[dependency]:
        try:
            version(distribution)
            break
        except PackageNotFoundError:
            continue
    else:
        pytest.skip(f"{dependency} dispatch tests require its installed distribution")

    module = pytest.importorskip(dependency)
    if dependency == "networkit" and not hasattr(module, "Graph"):
        pytest.skip("NetworKit dispatch tests require the native Graph API")


from graphistry.Engine import Engine
from graphistry.compute.exceptions import GFQLValidationError
from graphistry.plugins.dispatch import _select_backend
from graphistry.tests.gpu_lanes import CUDF_LANE, POLARS_GPU_LANE

GPU_MATRIX_EXPECTED_BACKENDS = (
    "igraph", "scipy", "graphblas", "networkit", "cugraph"
)
GPU_MATRIX_EXPECTED_UNAVAILABLE_BACKENDS = ()


@pytest.mark.parametrize(
    "engine,available,expected",
    [
        (Engine.PANDAS, ("igraph", "scipy", "graphblas"), "graphblas"),
        (Engine.POLARS, ("igraph", "scipy", "networkit"), "scipy"),
        (Engine.PANDAS, ("networkit", "igraph"), "networkit"),
        (Engine.CUDF, ("cugraph", "graphblas"), "cugraph"),
        (Engine.POLARS_GPU, ("cugraph", "scipy"), "cugraph"),
    ],
)
def test_auto_dispatch_uses_engine_and_preference(engine, available, expected):
    assert _select_backend(engine, "auto", available) == expected


def test_auto_dispatch_fails_when_engine_has_no_supported_backend():
    with pytest.raises(GFQLValidationError, match="PageRank backend 'cugraph' is unavailable"):
        _select_backend(Engine.CUDF, "auto", ("scipy", "igraph"))
    with pytest.raises(GFQLValidationError, match="PageRank backend 'auto' is unavailable"):
        _select_backend(Engine.PANDAS, "auto", ())


def test_auto_dispatch_propagates_backend_compute_error_without_fallback(monkeypatch):
    """Backend availability selects an implementation; compute errors stay visible."""
    from graphistry.plugins import dispatch

    class BackendFailure(RuntimeError):
        pass

    failure = BackendFailure("graphblas kernel failed")
    fallback_calls = []

    class FakeGraph:
        _edges = object()
        _nodes = None
        _node = "node"
        _source = "src"
        _destination = "dst"

        def compute_graphblas(self, *args, **kwargs):
            raise failure

        def compute_scipy(self, *args, **kwargs):
            fallback_calls.append((args, kwargs))
            return self

    monkeypatch.setattr(dispatch, "_available_backends", lambda: ("graphblas", "scipy"))
    with pytest.raises(BackendFailure, match="graphblas kernel failed") as exc:
        dispatch.compute_pagerank(FakeGraph(), engine=Engine.PANDAS)

    assert exc.value is failure
    assert fallback_calls == []


def test_auto_dispatch_forwards_call_options_to_selected_cpu_backend(monkeypatch):
    from graphistry.plugins import dispatch

    calls = []

    class FakeGraph:
        _edges = object()
        _nodes = None
        _node = "node"
        _source = "src"
        _destination = "dst"

        def compute_graphblas(self, *args, **kwargs):
            calls.append((args, kwargs))
            return self

    monkeypatch.setattr(dispatch, "_available_backends", lambda: ("graphblas", "scipy"))
    graph = FakeGraph()
    result = dispatch.compute_pagerank(
        graph, engine=Engine.PANDAS, directed=False, damping=0.9, max_iter=17, tol=1e-5,
    )

    assert result is graph
    assert calls == [(("pagerank",), {
        "out_col": None,
        "directed": False,
        "params": {"damping": 0.9, "tol": 1e-5, "max_iter": 17},
    })]


def test_explicit_backend_import_error_does_not_fall_back(monkeypatch):
    from graphistry.plugins import dispatch

    fallback_calls = []

    class FakeGraph:
        _edges = object()
        _nodes = None
        _node = "node"
        _source = "src"
        _destination = "dst"

        def compute_scipy(self, *args, **kwargs):
            raise ImportError("scipy is unavailable")

        def compute_graphblas(self, *args, **kwargs):
            fallback_calls.append((args, kwargs))
            return self

    monkeypatch.setattr(dispatch, "_available_backends", lambda: ("graphblas",))
    with pytest.raises(GFQLValidationError, match="PageRank backend 'scipy' is unavailable") as exc:
        dispatch.compute_pagerank(FakeGraph(), backend="scipy", engine=Engine.PANDAS)

    assert isinstance(exc.value.__cause__, ImportError)
    assert fallback_calls == []


def test_compute_pagerank_uses_scipy_and_supports_local_cypher():
    require_dispatch_dependency("scipy")
    pytest.importorskip("igraph")

    import graphistry
    from graphistry.compute.ast import call

    edges = pd.DataFrame({"src": ["a", "b", "c"], "dst": ["b", "c", "a"]})
    g = graphistry.edges(edges, "src", "dst").materialize_nodes()
    expected = g.compute_igraph("pagerank")
    result = g.compute_pagerank(backend="scipy")
    assert result._nodes is not None
    assert result._nodes["pagerank"].sum() == pytest.approx(1.0)
    pd.testing.assert_series_equal(
        result._nodes.set_index("id")["pagerank"].sort_index(),
        expected._nodes.set_index("id")["pagerank"].sort_index(),
        check_names=False, check_dtype=False, atol=1e-6, rtol=1e-6,
    )

    automatic = g.compute_pagerank()
    assert automatic._nodes is not None
    assert automatic._nodes["pagerank"].sum() == pytest.approx(1.0)
    pd.testing.assert_series_equal(
        automatic._nodes.set_index("id")["pagerank"].sort_index(),
        expected._nodes.set_index("id")["pagerank"].sort_index(),
        check_names=False, check_dtype=False, atol=1e-6, rtol=1e-6,
    )

    rows = g.gfql([call("compute_pagerank", {"backend": "scipy"})])
    assert rows._nodes is not None
    assert rows._nodes["pagerank"].sum() == pytest.approx(1.0)
    pd.testing.assert_series_equal(
        rows._nodes.set_index("id")["pagerank"].sort_index(),
        expected._nodes.set_index("id")["pagerank"].sort_index(),
        check_names=False, check_dtype=False, atol=1e-6, rtol=1e-6,
    )

    cypher = g.gfql("CALL graphistry.pagerank({backend: 'scipy'}) YIELD nodeId, pagerank RETURN nodeId, pagerank")
    assert cypher._nodes is not None and len(cypher._nodes) == 3
    assert set(cypher._nodes.columns) == {"nodeId", "pagerank"}
    cypher_scores = cypher._nodes.set_index("nodeId")["pagerank"].sort_index()
    assert cypher_scores.sum() == pytest.approx(1.0)
    expected_scores = expected._nodes.set_index("id")["pagerank"].sort_index()
    pd.testing.assert_series_equal(
        cypher_scores, expected_scores, check_names=False, check_dtype=False, atol=1e-6, rtol=1e-6,
    )

    written = g.gfql("CALL graphistry.pagerank.write({backend: 'scipy'})")
    assert written._edges is not None and len(written._edges) == 3


def test_cypher_pagerank_dispatch_routes_options_to_selected_backend(monkeypatch):
    import graphistry
    import graphistry.plugins.dispatch as dispatch

    calls = []

    def compute_scipy(self, alg, *, out_col=None, directed=True, params=None):
        calls.append((alg, out_col, directed, params))
        assert self._nodes is not None
        return self.nodes(
            self._nodes.assign(**{out_col or alg: [0.75, 0.25]}), self._node
        )

    monkeypatch.setattr(dispatch, "_available_backends", lambda: ("scipy",))
    graph = graphistry.edges(
        pd.DataFrame({"src": ["a", "b"], "dst": ["b", "a"]}), "src", "dst"
    ).materialize_nodes()
    monkeypatch.setattr(type(graph), "compute_scipy", compute_scipy)

    graph.gfql(
        "CALL graphistry.pagerank({backend: 'scipy', out_col: 'rank', directed: false, "
        "damping: 0.9, max_iter: 17, tol: 0.0001}) "
        "YIELD nodeId, rank RETURN nodeId, rank ORDER BY nodeId"
    )

    assert calls == [
        ("pagerank", "rank", False, {"damping": 0.9, "tol": 0.0001, "max_iter": 17})
    ]


def test_compute_pagerank_uses_igraph_supported_parameters():
    pytest.importorskip("igraph")

    import graphistry

    edges = pd.DataFrame({"src": ["a", "b", "c"], "dst": ["b", "c", "a"]})
    g = graphistry.edges(edges, "src", "dst").materialize_nodes()
    result = g.compute_pagerank(backend="igraph")
    assert result._nodes is not None
    assert result._nodes["pagerank"].sum() == pytest.approx(1.0)
    expected = g.compute_igraph("pagerank")
    pd.testing.assert_series_equal(
        result._nodes.set_index("id")["pagerank"].sort_index(),
        expected._nodes.set_index("id")["pagerank"].sort_index(),
        check_names=False, check_dtype=False, atol=1e-6, rtol=1e-6,
    )

    with pytest.raises(ValueError, match="does not support parameters.*tol"):
        g.compute_pagerank(backend="igraph", params={"tol": 1e-8})
    with pytest.raises(ValueError, match="does not support tol or max_iter"):
        g.compute_pagerank(backend="igraph", tol=1e-8)
    with pytest.raises(ValueError, match="does not support tol or max_iter"):
        g.compute_pagerank(backend="igraph", max_iter=50)


@pytest.mark.parametrize(
    "backend,dependency",
    [("graphblas", "graphblas"), ("scipy", "scipy"), ("networkit", "networkit")],
)
def test_compute_pagerank_uses_each_explicit_cpu_backend(backend, dependency):
    require_dispatch_dependency(dependency)
    pytest.importorskip("igraph")

    import graphistry

    edges = pd.DataFrame({"src": ["a", "b", "c"], "dst": ["b", "c", "a"]})
    g = graphistry.edges(edges, "src", "dst").materialize_nodes()
    result = g.compute_pagerank(backend=backend)
    assert result._nodes is not None
    assert result._nodes["pagerank"].sum() == pytest.approx(1.0, rel=1e-5)
    expected = g.compute_igraph("pagerank")
    pd.testing.assert_series_equal(
        result._nodes.set_index("id")["pagerank"].sort_index(),
        expected._nodes.set_index("id")["pagerank"].sort_index(),
        check_names=False, check_dtype=False, atol=1e-5, rtol=1e-5,
    )


@pytest.mark.skipif(
    __import__("os").environ.get("TEST_CUGRAPH") != "1",
    reason="Requires TEST_CUGRAPH=1 on a CUDA host",
)
def test_compute_pagerank_cugraph_binds_weight_column():
    pytest.importorskip("cugraph")
    pytest.importorskip("cudf")

    import graphistry

    edges = pd.DataFrame({
        "src": ["a", "a", "b", "c"],
        "dst": ["b", "c", "c", "a"],
        "weight": [3.0, 1.0, 2.0, 4.0],
    })
    g = graphistry.edges(edges, "src", "dst").materialize_nodes()
    result = g.compute_pagerank(backend="cugraph", engine="cudf", weights="weight")
    assert result._nodes is not None
    assert result._nodes["pagerank"].sum() == pytest.approx(1.0, rel=1e-5)


def test_compute_pagerank_polars_gfql_does_not_bridge(monkeypatch):
    pytest.importorskip("polars")
    require_dispatch_dependency("scipy")
    pytest.importorskip("igraph")

    import polars as pl
    import graphistry
    from graphistry.compute.ast import call
    from graphistry.compute.gfql.call import executor

    edges = pl.DataFrame({"src": ["a", "b", "c"], "dst": ["b", "c", "a"]})
    g = graphistry.edges(edges, "src", "dst").materialize_nodes(engine="polars")

    def reject_bridge(*args, **kwargs):
        pytest.fail("native Polars PageRank attempted an off-engine frame bridge")

    monkeypatch.setattr(executor, "_bridge_graph_for_offengine_call", reject_bridge)
    result = g.gfql([call("compute_pagerank", {"backend": "scipy"})], engine="polars")
    assert isinstance(result._nodes, pl.DataFrame)
    assert result._nodes["pagerank"].sum() == pytest.approx(1.0)
    expected = g.compute_igraph("pagerank")
    pd.testing.assert_series_equal(
        result._nodes.to_pandas().set_index("id")["pagerank"].sort_index(),
        expected._nodes.to_pandas().set_index("id")["pagerank"].sort_index(),
        check_names=False, check_dtype=False, atol=1e-6, rtol=1e-6,
    )


def test_compute_pagerank_rejects_cugraph_weight_sequences():
    import graphistry

    edges = pd.DataFrame({"src": ["a", "b", "c"], "dst": ["b", "c", "a"]})
    g = graphistry.edges(edges, "src", "dst").materialize_nodes()
    with pytest.raises(ValueError, match="weights to be an edge-column name"):
        g.compute_pagerank(backend="cugraph", weights=[1.0, 1.0, 1.0])


def test_dispatch_rejects_node_id_collision_and_backend_independent_types():
    import graphistry

    edges = pd.DataFrame({"src": ["a", "b"], "dst": ["b", "a"]})
    g = graphistry.edges(edges, "src", "dst").materialize_nodes()
    for backend in ("igraph", "scipy", "graphblas", "networkit", "cugraph"):
        with pytest.raises(ValueError, match="cannot overwrite the node ID"):
            g.compute_pagerank(backend=backend, out_col=g._node)
        with pytest.raises(ValueError, match="directed must be a bool"):
            g.compute_pagerank(backend=backend, directed="false")
        with pytest.raises(ValueError, match="damping must be a non-bool number"):
            g.compute_pagerank(backend=backend, params={"damping": True})

    default_collision = graphistry.nodes(pd.DataFrame({"pagerank": ["a", "b"]}), "pagerank").edges(
        pd.DataFrame({"src": ["a", "b"], "dst": ["b", "a"]}), "src", "dst"
    )
    with pytest.raises(ValueError, match="cannot overwrite the node ID"):
        default_collision.compute_pagerank(backend="scipy")


def test_bare_cypher_pagerank_projects_native_polars_frames():
    pytest.importorskip("polars")
    require_dispatch_dependency("scipy")
    pytest.importorskip("igraph")

    import polars as pl
    import graphistry

    edges = pl.DataFrame({"src": ["a", "b", "c"], "dst": ["b", "c", "a"]})
    graph = graphistry.edges(edges, "src", "dst").materialize_nodes(engine="polars")
    result = graph.gfql(
        "CALL graphistry.pagerank({backend: 'scipy'}) YIELD nodeId, pagerank RETURN nodeId, pagerank",
        engine="polars",
    )
    assert isinstance(result._nodes, pl.DataFrame)
    assert result._nodes["pagerank"].sum() == pytest.approx(1.0)
    expected = graph.compute_igraph("pagerank")
    pd.testing.assert_series_equal(
        result._nodes.to_pandas().set_index("nodeId")["pagerank"].sort_index(),
        expected._nodes.to_pandas().set_index("id")["pagerank"].sort_index(),
        check_names=False, check_dtype=False, atol=1e-6, rtol=1e-6,
    )


@pytest.mark.parametrize(
    "backend,procedure,dependency",
    [
        ("graphblas", "graphistry.graphblas.pagerank", "graphblas"),
        ("networkit", "graphistry.networkit.pagerank", "networkit"),
    ],
)
def test_backend_cypher_pagerank_matches_igraph_on_native_polars(
    backend, procedure, dependency
):
    require_dispatch_dependency(dependency)
    pytest.importorskip("igraph")
    pl = pytest.importorskip("polars")
    import graphistry

    edges = pl.DataFrame({"src": ["a", "a", "b", "c"], "dst": ["b", "c", "c", "a"]})
    graph = graphistry.edges(edges, "src", "dst").materialize_nodes(engine="polars")
    result = graph.gfql(
        f"CALL {procedure}({{directed: false}}) YIELD nodeId, pagerank "
        "RETURN nodeId, pagerank",
        engine="polars",
    )
    expected = graph.compute_igraph("pagerank", directed=False)
    assert isinstance(result._nodes, pl.DataFrame)
    actual_scores = result._nodes.to_pandas().set_index("nodeId")["pagerank"].to_dict()
    expected_scores = expected._nodes.to_pandas().set_index("id")["pagerank"].to_dict()
    assert actual_scores.keys() == expected_scores.keys()
    for node_id, score in expected_scores.items():
        assert actual_scores[node_id] == pytest.approx(score, abs=1e-5, rel=1e-5), (backend, node_id)


@pytest.mark.parametrize("backend,dependency", [("scipy", "scipy"), ("graphblas", "graphblas")])
def test_dispatch_rejects_negative_weights_before_duplicate_aggregation(backend, dependency):
    require_dispatch_dependency(dependency)
    import graphistry

    edges = pd.DataFrame({"src": ["a", "a", "b"], "dst": ["b", "b", "c"]})
    graph = graphistry.edges(edges, "src", "dst").materialize_nodes()
    with pytest.raises(ValueError, match="finite and non-negative"):
        graph.compute_pagerank(backend=backend, weights=[-1.0, 1.0, 1.0])


def test_auto_dispatch_skips_import_broken_graphblas(monkeypatch):
    import graphistry.plugins.dispatch as dispatch
    from graphistry.plugins import backends
    from types import ModuleType

    imported = []
    scipy_stub = ModuleType("scipy")
    igraph_stub = ModuleType("igraph")

    def import_with_broken_graphblas(module):
        imported.append(module)
        if module == "graphblas":
            raise ImportError("broken optional backend")
        if module == "scipy":
            return scipy_stub
        if module == "igraph":
            return igraph_stub
        raise ImportError("not installed")

    monkeypatch.setattr(backends, "import_module", import_with_broken_graphblas)
    monkeypatch.setattr(backends, "version", lambda _distribution: "test")
    available = dispatch._available_backends()
    assert available == ("scipy", "igraph")
    assert "graphblas" in imported
    assert "scipy" in imported
    assert dispatch._select_backend(Engine.PANDAS, "auto", available) == "scipy"


def test_auto_dispatch_skips_import_broken_networkit_with_install_hint(monkeypatch):
    import graphistry.plugins.dispatch as dispatch
    from graphistry.plugins import backends

    imported = []

    def import_with_broken_networkit(module):
        imported.append(module)
        if module == "networkit":
            raise ImportError("libnetworkit.so is unavailable")
        raise ImportError("optional backend is not installed")

    monkeypatch.setattr(backends, "import_module", import_with_broken_networkit)
    available = dispatch._available_backends()

    assert available == ()
    assert "networkit" in imported
    with pytest.raises(
        GFQLValidationError,
        match="PageRank backend 'auto' is unavailable",
    ):
        dispatch._select_backend(Engine.PANDAS, "auto", available)


def test_auto_dispatch_uses_igraph_when_graphblas_and_scipy_are_unavailable(monkeypatch):
    import graphistry.plugins.dispatch as dispatch
    from graphistry.plugins import backends
    from types import ModuleType

    igraph_stub = ModuleType("igraph")

    def import_without_graphblas_or_scipy(module):
        if module in {"graphblas", "scipy"}:
            raise ImportError(f"{module} intentionally unavailable in this test")
        if module == "igraph":
            return igraph_stub
        raise ImportError("not installed")

    monkeypatch.setattr(backends, "import_module", import_without_graphblas_or_scipy)
    monkeypatch.setattr(backends, "version", lambda _distribution: "test")
    available = dispatch._available_backends()
    assert available == ("igraph",)
    assert dispatch._select_backend(Engine.PANDAS, "auto", available) == "igraph"


def test_cypher_pagerank_rejects_polars_gpu_dispatch_without_native_capability(monkeypatch):
    pytest.importorskip("polars")
    import polars as pl
    import graphistry
    import graphistry.plugins.dispatch as dispatch
    from graphistry.compute.gfql.cypher.call_procedures import compile_cypher_call, execute_cypher_call
    from graphistry.compute.gfql.cypher.parser import parse_cypher

    selected_engines = []
    monkeypatch.setattr(
        dispatch,
        "_select_backend",
        lambda engine, backend, available: selected_engines.append(engine),
    )
    edges = pl.DataFrame({"src": ["a", "b", "c"], "dst": ["b", "c", "a"]})
    graph = graphistry.edges(edges, "src", "dst").materialize_nodes(engine="polars")
    call_clause = parse_cypher(
        "CALL graphistry.pagerank() YIELD nodeId, pagerank RETURN nodeId, pagerank"
    ).call
    compiled = compile_cypher_call(call_clause)
    with pytest.raises(NotImplementedError, match="no native polars-gpu capability"):
        execute_cypher_call(graph, compiled, engine=Engine.POLARS_GPU)
    assert selected_engines == []


def test_pagerank_gpu_engine_strict_mode_does_not_fall_back_to_cpu():
    pytest.importorskip("polars")
    import polars as pl
    import graphistry
    from graphistry.compute.gfql.lazy import set_call_mode
    from graphistry.compute.gfql.call.executor import execute_call

    edges = pl.DataFrame({"src": ["a", "b"], "dst": ["b", "a"]})
    graph = graphistry.edges(edges, "src", "dst").materialize_nodes(engine="polars")
    set_call_mode("strict")
    try:
        with pytest.raises(NotImplementedError, match="no native GPU capability"):
            execute_call(graph, "compute_pagerank", {}, Engine.POLARS_GPU)
    finally:
        set_call_mode(None)


def test_dispatch_boundary_parameter_matrix(monkeypatch):
    """Check real native-frame inputs and output contracts across 192 cases."""
    import importlib

    import graphistry
    import graphistry.plugins.dispatch as dispatch

    frame_builders = {
        "pandas": lambda: pd.DataFrame({"src": ["a", "b"], "dst": ["b", "a"], "weight": [2.0, 1.0]}),
    }
    try:
        import polars as pl
    except ImportError:
        pl = None
    if pl is not None:
        frame_builders["polars"] = lambda: pl.DataFrame(
            {"src": ["a", "b"], "dst": ["b", "a"], "weight": [2.0, 1.0]}
        )
        frame_builders["polars-gpu"] = frame_builders["polars"]
    try:
        import cudf
        # Importability alone is insufficient: cudf can be installed on a CPU host.
        cudf.DataFrame({"probe": [1]})
    except ImportError:
        cudf = None
    except Exception as exc:
        if type(exc).__name__ == "CUDARuntimeError" and "no cuda-capable device" in str(exc).lower():
            cudf = None
        else:
            raise
    if cudf is not None:
        frame_builders["cudf"] = lambda: cudf.DataFrame(
            {"src": ["a", "b"], "dst": ["b", "a"], "weight": [2.0, 1.0]}
        )

    backends = ("auto", "igraph", "scipy", "graphblas", "networkit", "cugraph")
    engines = ("pandas", "polars", "cudf", "polars-gpu")
    dimensions = product(
        backends,
        engines,
        (False, True),
        (False, True),
        (False, True),
    )
    computed_count = 0
    unavailable_count = 0
    actual_backend_by_engine = {}
    preparation_paths = []

    def engine_key(engine):
        value = engine.value if isinstance(engine, Engine) else engine
        return Engine.CUDF.value if value == Engine.POLARS_GPU.value else value

    available_backends = set(dispatch._available_backends())
    if cudf is None:
        available_backends.discard("cugraph")
    test_cudf_enabled = CUDF_LANE
    unavailable_by_backend = {}

    if test_cudf_enabled:
        from graphistry.compute.gfql.lazy import polars_gpu_available

        assert cudf is not None, "TEST_CUDF=1 requires importable cuDF on the GPU lane"
        assert pl is not None, "TEST_CUDF=1 requires importable Polars on the GPU lane"
        import cugraph  # noqa: F401
        assert set(GPU_MATRIX_EXPECTED_BACKENDS) <= available_backends, (
            GPU_MATRIX_EXPECTED_BACKENDS, sorted(available_backends)
        )
        assert set(GPU_MATRIX_EXPECTED_UNAVAILABLE_BACKENDS).isdisjoint(available_backends), (
            GPU_MATRIX_EXPECTED_UNAVAILABLE_BACKENDS, sorted(available_backends)
        )
    if POLARS_GPU_LANE:
        from graphistry.compute.gfql.lazy import polars_gpu_available

        assert polars_gpu_available(), "TEST_POLARS_GPU=1 requires an operational Polars GPU engine"

    if not available_backends:
        no_backend_unavailable = 0
        graph = graphistry.edges(
            pd.DataFrame({"src": ["a", "b"], "dst": ["b", "a"], "weight": [2.0, 1.0]}),
            "src", "dst",
        ).materialize_nodes()
        for _backend, engine, directed, with_weights, explicit_output in dimensions:
            with pytest.raises(GFQLValidationError) as exc_info:
                graph.compute_pagerank(
                    backend="auto",
                    engine=engine,
                    directed=directed,
                    out_col="score" if explicit_output else None,
                    weights="weight" if with_weights else None,
                )
            message = str(exc_info.value)
            if engine in ("cudf", "polars-gpu"):
                assert "PageRank backend 'cugraph' is unavailable" in message
                assert "Install RAPIDS cuGraph" in message
            else:
                assert "PageRank backend 'auto' is unavailable" in message
                assert "Install an optional backend" in message
                assert "graphistry[scipy]" in message
            no_backend_unavailable += 1
        assert computed_count == 0
        unavailable_count = no_backend_unavailable
        assert computed_count + unavailable_count == 192
        assert unavailable_count == 192
        print(
            "dispatch matrix: 0/192 computed-and-compared; "
            "192/192 expected-unavailable; 0 expected-error; reason=no backend installed"
        )
        return

    for cpu_backend in ("igraph", "scipy", "graphblas", "networkit"):
        plugin = importlib.import_module(f"graphistry.plugins.{cpu_backend}")
        if cpu_backend == "scipy":
            plugin = importlib.import_module("graphistry.plugins.scipy._conversion")
        elif cpu_backend == "graphblas":
            plugin = importlib.import_module("graphistry.plugins.graphblas._conversion")
        elif cpu_backend == "networkit":
            plugin = importlib.import_module("graphistry.plugins.networkit._api")
        original_prepare = plugin.prepare_dense_graph_input

        def record_dense_preparation(graph, *args, _backend=cpu_backend, _prepare=original_prepare, **kwargs):
            data = _prepare(graph, *args, **kwargs)
            preparation_paths.append(
                (_backend, type(graph._edges).__module__.split(".")[0], type(data.pairs).__module__.split(".")[0])
            )
            return data

        monkeypatch.setattr(plugin, "prepare_dense_graph_input", record_dense_preparation)
    original_select_backend = dispatch._select_backend

    def record_backend(engine, backend, available):
        selected = original_select_backend(engine, backend, available)
        actual_backend_by_engine[(engine_key(engine), backend)] = selected
        return selected

    monkeypatch.setattr(dispatch, "_select_backend", record_backend)

    for backend, engine, directed, with_weights, explicit_output in dimensions:
        if backend != "auto" and backend not in available_backends:
            if test_cudf_enabled:
                assert backend in GPU_MATRIX_EXPECTED_UNAVAILABLE_BACKENDS, (
                    backend, sorted(available_backends)
                )
            unavailable_count += 1
            unavailable_by_backend[backend] = unavailable_by_backend.get(backend, 0) + 1
            continue
        if backend == "auto" and engine in ("cudf", "polars-gpu") and "cugraph" not in available_backends:
            assert not test_cudf_enabled, "TEST_CUDF=1 requires cuGraph for GPU auto dispatch"
            unavailable_count += 1
            continue
        if engine == "polars-gpu":
            if not POLARS_GPU_LANE:
                unavailable_count += 1
                continue
        elif engine == "cudf" and cudf is None:
            assert not test_cudf_enabled, "TEST_CUDF=1 requires importable cuDF on the GPU lane"
            unavailable_count += 1
            continue
        elif engine == "polars" and pl is None:
            assert not test_cudf_enabled, "TEST_CUDF=1 requires importable Polars on the GPU lane"
            unavailable_count += 1
            continue

        edges = frame_builders[engine]()
        graph = graphistry.edges(edges, "src", "dst").materialize_nodes(engine=engine)
        input_frame = graph._edges
        assert type(input_frame).__module__.split(".")[0] == {
            "pandas": "pandas", "polars": "polars", "cudf": "cudf", "polars-gpu": "polars",
        }[engine]

        output = "score" if explicit_output else None
        weights = "weight" if with_weights else None
        path_count_before = len(preparation_paths)
        actual = graph.compute_pagerank(
            backend=backend,
            engine=engine,
            directed=directed,
            out_col=output,
            weights=weights,
        )

        value_column = output or "pagerank"
        selected_backend = actual_backend_by_engine[(engine_key(dispatch.resolve_engine(engine)), backend)]
        expected_backend = original_select_backend(
            dispatch.resolve_engine(engine), backend, dispatch._available_backends()
        )
        assert selected_backend == expected_backend
        output_root_module = type(actual._nodes).__module__.split(".")[0]
        edge_output_module = type(actual._edges).__module__.split(".")[0]
        input_frame_module = type(input_frame).__module__.split(".")[0]
        expected_output_module = (
            input_frame_module if input_frame_module == "polars" else "cudf"
        ) if selected_backend == "cugraph" else input_frame_module
        assert output_root_module == expected_output_module, (
            backend, engine, selected_backend, output_root_module, expected_output_module
        )
        assert edge_output_module == expected_output_module, (
            backend, engine, selected_backend, edge_output_module, expected_output_module
        )
        if selected_backend in ("igraph", "scipy", "graphblas", "networkit"):
            assert len(preparation_paths) == path_count_before + 1
            called_backend, input_frame_module, pair_array_module = preparation_paths[-1]
            assert called_backend == selected_backend
            expected_backend_input_module = "cudf" if engine == "polars-gpu" else type(input_frame).__module__.split(".")[0]
            assert input_frame_module == expected_backend_input_module
            assert pair_array_module == "numpy"
        else:
            assert selected_backend == "cugraph"
        expected = graph.compute_igraph(
            "pagerank",
            out_col=output,
            directed=directed,
            params={"weights": weights} if weights is not None else {},
        )
        actual_nodes = actual._nodes.to_pandas() if output_root_module == "cudf" else (
            actual._nodes.to_pandas() if output_root_module == "polars" else actual._nodes
        )
        expected_nodes = expected._nodes.to_pandas() if type(expected._nodes).__module__.split(".")[0] != "pandas" else expected._nodes
        actual_scores = actual_nodes.set_index(actual._node)[value_column].to_dict()
        expected_scores = expected_nodes.set_index(expected._node)[value_column].to_dict()
        assert actual_scores.keys() == expected_scores.keys()
        for node_id, score in expected_scores.items():
            assert actual_scores[node_id] == pytest.approx(score, abs=1e-5, rel=1e-5)
        computed_count += 1
    assert computed_count + unavailable_count == 192
    if test_cudf_enabled:
        enabled_engines = len(engines) - int(not POLARS_GPU_LANE)
        expected_computed = (1 + len(GPU_MATRIX_EXPECTED_BACKENDS)) * enabled_engines * 8
        expected_unavailable = len(GPU_MATRIX_EXPECTED_UNAVAILABLE_BACKENDS) * len(engines) * 8
        if not POLARS_GPU_LANE:
            expected_unavailable += (1 + len(GPU_MATRIX_EXPECTED_BACKENDS)) * 8
        assert computed_count == expected_computed, (computed_count, expected_computed)
        assert unavailable_count == expected_unavailable, (unavailable_count, expected_unavailable)
    print(
        f"dispatch matrix: {computed_count}/192 computed-and-compared; "
        f"{unavailable_count}/192 expected-unavailable; 0 expected-error; 0 failures"
    )
    if test_cudf_enabled:
        print(
            "dispatch GPU-lane contract: "
            f"available_backends={','.join(GPU_MATRIX_EXPECTED_BACKENDS)}; "
            f"named_unavailable={unavailable_by_backend}; "
            "cuDF, cuGraph, Polars, and Polars GPU imports/probes passed"
        )


def test_plottable_networkit_protocol_signature_matches_runtime_keywords():
    from graphistry.Plottable import Plottable

    protocol_signature = signature(Plottable.compute_networkit)
    assert list(protocol_signature.parameters) == [
        "self", "alg", "out_col", "directed", "weights", "damping", "tol",
        "max_iter", "k", "normalized", "params",
    ]
    assert protocol_signature.parameters["directed"].default is None
    assert protocol_signature.parameters["damping"].default == 0.85
    assert protocol_signature.parameters["tol"].default is None  # omitted; compute_networkit resolves it to 1e-9
    assert protocol_signature.parameters["max_iter"].default is None
    assert protocol_signature.parameters["k"].default is None
    assert protocol_signature.parameters["normalized"].default is False


def test_compute_pagerank_rejects_unknown_backend_with_supported_values(monkeypatch):
    from graphistry.plugins import dispatch

    monkeypatch.setattr(dispatch, "_available_backends", lambda: ("scipy",))
    graph = type("Graph", (), {
        "_edges": object(), "_nodes": None, "_node": "node",
        "_source": "src", "_destination": "dst",
    })()

    with pytest.raises(ValueError, match="backend must be one of .*got 'mystery'"):
        dispatch.compute_pagerank(graph, backend="mystery", engine=Engine.PANDAS)


def test_compute_pagerank_rejects_bool_max_iter(monkeypatch):
    from graphistry.plugins import dispatch

    monkeypatch.setattr(dispatch, "_available_backends", lambda: ("scipy",))
    graph = type("Graph", (), {
        "_edges": object(), "_nodes": None, "_node": "node",
        "_source": "src", "_destination": "dst",
    })()

    with pytest.raises(ValueError, match="max_iter must be a non-bool positive integer"):
        dispatch.compute_pagerank(graph, max_iter=True, engine=Engine.PANDAS)


def test_compute_pagerank_routes_to_explicit_networkit_without_importing_backend(monkeypatch):
    from graphistry.plugins import dispatch

    monkeypatch.setattr(dispatch, "_available_backends", lambda: ())
    calls = []

    class Graph:
        _edges = object()
        _nodes = None
        _node = "node"
        _source = "src"
        _destination = "dst"

        def compute_networkit(self, *args, **kwargs):
            calls.append((args, kwargs))
            return self

    graph = Graph()
    result = dispatch.compute_pagerank(graph, backend="networkit", engine=Engine.PANDAS)

    assert result is graph
    assert calls == [(("pagerank",), {
        "out_col": None,
        "directed": True,
        "weights": None,
        "params": {"damping": 0.85, "tol": 1e-6, "max_iter": 100},
    })]


@pytest.mark.parametrize(
    "input_family,engine,expected_family",
    [
        ("pandas", "auto", "pandas"),
        ("pandas", "pandas", "pandas"),
        ("pandas", "polars", "pandas"),
        ("polars", "auto", "polars"),
        ("polars", "pandas", "pandas"),
        ("polars", "polars", "polars"),
    ],
)
def test_pagerank_frame_family_by_input_and_engine(monkeypatch, input_family, engine, expected_family):
    """Pin the CPU-reachable frame-family contract at the PageRank entry point."""
    import graphistry
    from graphistry.plugins import dispatch

    if input_family == "polars":
        pl = pytest.importorskip("polars")

    monkeypatch.setattr(dispatch, "_available_backends", lambda: ("scipy",))
    compute_input_families = []

    def compute_scipy(self, *args, **kwargs):
        compute_input_families.append(
            "polars" if "polars" in type(self._nodes).__module__ else "pandas"
        )
        return self

    if input_family == "polars":
        nodes = pl.DataFrame({"id": ["a", "b"]})
        edges = pl.DataFrame({"src": ["a", "b"], "dst": ["b", "a"]})
    else:
        nodes = pd.DataFrame({"id": ["a", "b"]})
        edges = pd.DataFrame({"src": ["a", "b"], "dst": ["b", "a"]})
    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")

    resolved = type(graph).compute_scipy
    assert resolved.__qualname__ == "compute_scipy"
    assert resolved.__module__ == "graphistry.plugins.scipy"
    monkeypatch.setattr(type(graph), "compute_scipy", compute_scipy)
    graph.compute_scipy()
    assert compute_input_families == [input_family]
    compute_input_families.clear()

    result = graph.compute_pagerank(engine=engine)

    result_family = "polars" if "polars" in type(result._nodes).__module__ else "pandas"
    assert result_family == expected_family
    assert compute_input_families == [expected_family]


@pytest.mark.parametrize("input_family", ["pandas", "polars"])
@pytest.mark.parametrize(
    ("node_binding", "out_col"),
    [(None, "id"), ("id", "id"), ("src", "src"), ("dst", "dst")],
    ids=["edges-only-materialized-id", "bound-id", "bound-source", "bound-destination"],
)
def test_pagerank_dispatch_rejects_effective_node_id_output_column(
    input_family, node_binding, out_col
):
    require_dispatch_dependency("scipy")
    import graphistry

    pl = pytest.importorskip("polars") if input_family == "polars" else None
    edges = {"src": ["a", "b"], "dst": ["b", "a"]}
    nodes = {node_binding: ["a", "b"]} if node_binding is not None else None
    if input_family == "polars":
        edges = pl.DataFrame(edges)
        nodes = pl.DataFrame(nodes) if nodes is not None else None
    else:
        edges = pd.DataFrame(edges)
        nodes = pd.DataFrame(nodes) if nodes is not None else None

    graph = graphistry.edges(edges, "src", "dst")
    if nodes is not None:
        graph = graph.nodes(nodes, node_binding)

    with pytest.raises(
        ValueError,
        match=rf"PageRank output column '{out_col}' cannot overwrite the node ID column",
    ):
        graph.compute_pagerank(backend="scipy", out_col=out_col)


def test_compute_pagerank_rejects_unhandled_backend_selection(monkeypatch):
    from graphistry.plugins import dispatch

    monkeypatch.setattr(dispatch, "_available_backends", lambda: ())
    monkeypatch.setattr(dispatch, "_select_backend", lambda *args, **kwargs: "mystery")
    graph = type("Graph", (), {
        "_edges": object(), "_nodes": None, "_node": "node",
        "_source": "src", "_destination": "dst",
    })()

    with pytest.raises(AssertionError, match="Unhandled PageRank backend .mystery."):
        dispatch.compute_pagerank(graph, engine=Engine.PANDAS)


@pytest.mark.parametrize("backend,dependency", [("scipy", "scipy"), ("graphblas", "graphblas")])
def test_cypher_direct_cpu_pagerank_procedure_matches_igraph(backend, dependency):
    require_dispatch_dependency(dependency)
    pytest.importorskip("igraph")
    import graphistry
    edges = pd.DataFrame({"src": ["a", "b", "a"], "dst": ["b", "a", "c"]})
    graph = graphistry.edges(edges, "src", "dst").materialize_nodes()

    rows = graph.gfql(
        f"CALL graphistry.{backend}.pagerank() YIELD nodeId, pagerank "
        "RETURN nodeId, pagerank ORDER BY nodeId"
    )
    expected = graph.compute_igraph("pagerank")

    assert rows._nodes is not None
    assert rows._nodes["nodeId"].tolist() == ["a", "b", "c"]
    pd.testing.assert_series_equal(
        rows._nodes.set_index("nodeId")["pagerank"].sort_index(),
        expected._nodes.set_index("id")["pagerank"].sort_index(),
        check_names=False, check_dtype=False, atol=1e-6, rtol=1e-6,
    )
