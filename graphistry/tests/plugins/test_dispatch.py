import pandas as pd
import pytest
from itertools import product
from inspect import signature

from graphistry.Engine import Engine
from graphistry.plugins.dispatch import _select_backend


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
    with pytest.raises(ImportError, match="requires cuGraph"):
        _select_backend(Engine.CUDF, "auto", ("scipy", "igraph"))
    with pytest.raises(ImportError, match="CPU PageRank requires"):
        _select_backend(Engine.PANDAS, "auto", ())


def test_compute_pagerank_uses_scipy_and_supports_local_cypher():
    pytest.importorskip("scipy")

    import graphistry
    from graphistry.compute.ast import call

    edges = pd.DataFrame({"src": ["a", "b", "c"], "dst": ["b", "c", "a"]})
    g = graphistry.edges(edges, "src", "dst").materialize_nodes()
    result = g.compute_pagerank(backend="scipy")
    assert result._nodes is not None
    assert result._nodes["pagerank"].sum() == pytest.approx(1.0)

    automatic = g.compute_pagerank()
    assert automatic._nodes is not None
    assert automatic._nodes["pagerank"].sum() == pytest.approx(1.0)

    rows = g.gfql([call("compute_pagerank", {"backend": "scipy"})])
    assert rows._nodes is not None
    assert rows._nodes["pagerank"].sum() == pytest.approx(1.0)

    cypher = g.gfql("CALL graphistry.pagerank({backend: 'scipy'}) YIELD nodeId, pagerank RETURN nodeId, pagerank")
    assert cypher._nodes is not None and len(cypher._nodes) == 3
    assert set(cypher._nodes.columns) == {"nodeId", "pagerank"}

    written = g.gfql("CALL graphistry.pagerank.write({backend: 'scipy'})")
    assert written._edges is not None and len(written._edges) == 3


def test_compute_pagerank_uses_igraph_supported_parameters():
    pytest.importorskip("igraph")

    import graphistry

    edges = pd.DataFrame({"src": ["a", "b", "c"], "dst": ["b", "c", "a"]})
    g = graphistry.edges(edges, "src", "dst").materialize_nodes()
    result = g.compute_pagerank(backend="igraph")
    assert result._nodes is not None
    assert result._nodes["pagerank"].sum() == pytest.approx(1.0)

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
    pytest.importorskip(dependency)

    import graphistry

    edges = pd.DataFrame({"src": ["a", "b", "c"], "dst": ["b", "c", "a"]})
    g = graphistry.edges(edges, "src", "dst").materialize_nodes()
    result = g.compute_pagerank(backend=backend)
    assert result._nodes is not None
    assert result._nodes["pagerank"].sum() == pytest.approx(1.0, rel=1e-5)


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
    pytest.importorskip("scipy")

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


def test_compute_pagerank_rejects_cugraph_weight_sequences():
    import graphistry

    edges = pd.DataFrame({"src": ["a", "b", "c"], "dst": ["b", "c", "a"]})
    g = graphistry.edges(edges, "src", "dst").materialize_nodes()
    with pytest.raises(ValueError, match="weights to be an edge column name"):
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
        with pytest.raises(ValueError, match="damping must be a number"):
            g.compute_pagerank(backend=backend, params={"damping": True})

    default_collision = graphistry.nodes(pd.DataFrame({"pagerank": ["a", "b"]}), "pagerank").edges(
        pd.DataFrame({"src": ["a", "b"], "dst": ["b", "a"]}), "src", "dst"
    )
    with pytest.raises(ValueError, match="cannot overwrite the node ID"):
        default_collision.compute_pagerank(backend="scipy")


def test_bare_cypher_pagerank_projects_native_polars_frames():
    pytest.importorskip("polars")
    pytest.importorskip("scipy")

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


@pytest.mark.parametrize("backend,dependency", [("scipy", "scipy"), ("graphblas", "graphblas")])
def test_dispatch_rejects_negative_weights_before_duplicate_aggregation(backend, dependency):
    pytest.importorskip(dependency)
    import graphistry

    edges = pd.DataFrame({"src": ["a", "a", "b"], "dst": ["b", "b", "c"]})
    graph = graphistry.edges(edges, "src", "dst").materialize_nodes()
    with pytest.raises(ValueError, match="finite and non-negative"):
        graph.compute_pagerank(backend=backend, weights=[-1.0, 1.0, 1.0])


def test_auto_dispatch_skips_import_broken_graphblas(monkeypatch):
    import graphistry.plugins.dispatch as dispatch

    real_import = dispatch.importlib.import_module
    imported = []

    def import_with_broken_graphblas(module):
        imported.append(module)
        if module == "graphblas":
            raise ImportError("broken optional backend")
        if module in {"scipy", "igraph"}:
            return real_import(module)
        raise ImportError("not installed")

    monkeypatch.setattr(dispatch.importlib, "import_module", import_with_broken_graphblas)
    assert dispatch._available_backends() == ("scipy", "igraph")
    assert "graphblas" in imported
    assert dispatch._select_backend(Engine.PANDAS, "auto", dispatch._available_backends()) == "scipy"


def test_cypher_pagerank_forwards_polars_gpu_engine_to_dispatch(monkeypatch):
    pytest.importorskip("polars")
    pytest.importorskip("scipy")
    import polars as pl
    import graphistry
    import graphistry.plugins.dispatch as dispatch
    import graphistry.graph_bridge as graph_bridge

    selected_engines = []

    def select(engine, backend, available):
        selected_engines.append(engine)
        return "scipy"

    monkeypatch.setattr(dispatch, "_available_backends", lambda: ("scipy",))
    monkeypatch.setattr(dispatch, "_select_backend", select)
    monkeypatch.setattr(graph_bridge, "graph_frames_to_engine", lambda graph, engine: graph)
    edges = pl.DataFrame({"src": ["a", "b", "c"], "dst": ["b", "c", "a"]})
    graph = graphistry.edges(edges, "src", "dst").materialize_nodes(engine="polars")
    from graphistry.compute.gfql.cypher.call_procedures import compile_cypher_call, execute_cypher_call
    from graphistry.compute.gfql.cypher.parser import parse_cypher

    call_clause = parse_cypher(
        "CALL graphistry.pagerank() YIELD nodeId, pagerank RETURN nodeId, pagerank"
    ).call
    compiled = compile_cypher_call(call_clause)
    result = execute_cypher_call(graph, compiled, engine=Engine.POLARS_GPU)
    assert selected_engines == [Engine.CUDF]
    assert isinstance(result._nodes, pl.DataFrame)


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


def test_dispatch_boundary_parameter_matrix():
    """Check 192 backend × engine × direction × weight × output combinations."""
    import graphistry

    edges = pd.DataFrame({"src": ["a", "b"], "dst": ["b", "a"], "weight": [2.0, 1.0]})
    graph = graphistry.edges(edges, "src", "dst").materialize_nodes()
    backends = ("auto", "igraph", "scipy", "graphblas", "networkit", "cugraph")
    engines = ("pandas", "polars", "cudf", "polars-gpu")
    dimensions = product(
        backends,
        engines,
        (False, True),
        (False, True),
        (False, True),
    )
    parity_count = 0
    named_error_count = 0
    for backend, engine, directed, with_weights, explicit_output in dimensions:
        output = "score" if explicit_output else None
        weights = "weight" if with_weights else None
        try:
            actual = graph.compute_pagerank(
                backend=backend,
                engine=engine,
                directed=directed,
                out_col=output,
                weights=weights,
            )
        except (ImportError, NotImplementedError) as exc:
            message = str(exc).lower()
            assert any(token in message for token in (
                "requires", "require ", "not installed", "not available", "unavailable", "no module named",
                "polars-gpu", "cudf", "cugraph", "gpu execution declines",
            )), (backend, engine, directed, with_weights, explicit_output, repr(exc))
            named_error_count += 1
            continue
        except Exception as exc:
            if type(exc).__name__ != "CUDARuntimeError" or "cuda" not in str(exc).lower():
                raise
            named_error_count += 1
            continue

        expected = graph.compute_igraph(
            "pagerank",
            out_col=output,
            directed=directed,
            params={"weights": weights} if weights is not None else {},
        )
        value_column = output or "pagerank"
        actual_scores = actual._nodes.set_index(actual._node)[value_column].to_dict()
        expected_scores = expected._nodes.set_index(expected._node)[value_column].to_dict()
        assert actual_scores.keys() == expected_scores.keys()
        for node_id, score in expected_scores.items():
            assert actual_scores[node_id] == pytest.approx(score, abs=1e-5, rel=1e-5)
        parity_count += 1
    assert parity_count + named_error_count == 192
    print(
        f"dispatch matrix: {parity_count}/192 parity comparisons; "
        f"{named_error_count}/192 named optional-backend/GPU errors; 0 failures"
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
    assert protocol_signature.parameters["tol"].default == 1e-9
    assert protocol_signature.parameters["max_iter"].default is None
    assert protocol_signature.parameters["k"].default is None
    assert protocol_signature.parameters["normalized"].default is False
