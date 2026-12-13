"""Tests for the optional SciPy graph plugin."""
from graphistry.tests.gpu_lanes import CUDF_LANE

import builtins
import importlib.util
import inspect
import os
from importlib import metadata

import pandas as pd
import pytest

@pytest.fixture(autouse=True)
def _skip_tests_when_scipy_distribution_is_absent(request):
    if request.node.name.partition("[")[0] == "test_compute_scipy_reports_missing_optional_dependency":
        return
    try:
        metadata.version("scipy")
    except metadata.PackageNotFoundError:
        pytest.skip("SciPy plugin tests require SciPy")


def _graph():
    import graphistry

    edges = pd.DataFrame({"src": ["a", "b", "a"], "dst": ["b", "c", "c"]})
    return graphistry.edges(edges, "src", "dst").materialize_nodes()


def test_to_scipy_and_pagerank_match_igraph():
    pytest.importorskip("scipy")
    pytest.importorskip("igraph")
    graph = _graph()

    matrix = graph.to_scipy()
    assert matrix.shape == (3, 3)
    assert matrix.nnz == 3

    scipy_result = graph.compute_scipy()._nodes.set_index("id")["pagerank"]
    igraph_result = graph.compute_igraph("pagerank")._nodes.set_index("id")["pagerank"]
    pd.testing.assert_series_equal(scipy_result.sort_index(), igraph_result.sort_index(), check_names=False, atol=1e-5)


def test_scipy_pagerank_defaults_to_directed_edges():
    pytest.importorskip("scipy")
    pytest.importorskip("igraph")
    import graphistry

    edges = pd.DataFrame({"src": ["a", "a", "b", "c"], "dst": ["b", "c", "c", "d"]})
    graph = graphistry.edges(edges, "src", "dst").materialize_nodes()
    default = graph.compute_scipy()._nodes.set_index("id")["pagerank"].sort_index()
    directed = graph.compute_igraph("pagerank", directed=True)._nodes.set_index("id")["pagerank"].sort_index()
    undirected = graph.compute_igraph("pagerank", directed=False)._nodes.set_index("id")["pagerank"].sort_index()

    pd.testing.assert_series_equal(default, directed, check_names=False, atol=1e-5, rtol=1e-5)
    assert not default.equals(undirected)


@pytest.mark.parametrize(("algorithm", "expected_type"), [("pagerank", "float64")])
def test_scipy_algorithm_schema_matches_runtime_dtype(algorithm, expected_type):
    pytest.importorskip("scipy")
    from graphistry.compute.gfql.ir.types import ScalarType
    from graphistry.compute.gfql.schema_effects import schema_effect_for_call

    result = _graph().compute_scipy(algorithm)
    assert result._nodes is not None
    effect = schema_effect_for_call("compute_scipy", {"alg": algorithm})
    assert effect is not None
    actual_dtype = str(result._nodes[algorithm].dtype)
    assert actual_dtype == expected_type
    assert effect.adds_node_properties[algorithm] == ScalarType(actual_dtype)


def test_compute_scipy_reports_missing_optional_dependency(monkeypatch):
    graph = _graph()
    real_import = builtins.__import__

    def no_scipy(name, *args, **kwargs):
        if name == "scipy":
            raise ImportError("blocked for test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_scipy)
    with pytest.raises(ImportError, match="requires SciPy"):
        graph.compute_scipy()


def test_plottable_scipy_signature_exposes_params():
    from graphistry.Plottable import Plottable

    assert "params" in inspect.signature(Plottable.compute_scipy).parameters


def test_scipy_pagerank_cypher_call_and_write():
    pytest.importorskip("scipy")
    graph = _graph()
    rows = graph.gfql(
        "CALL graphistry.scipy.pagerank({params: {damping: 0.8}}) "
        "YIELD nodeId, pagerank RETURN nodeId, pagerank"
    )
    assert rows._nodes is not None
    assert {"nodeId", "pagerank"}.issubset(rows._nodes.columns)

    written = graph.gfql("CALL graphistry.scipy.pagerank.write({out_col: 'pr'})")
    assert written._nodes is not None
    assert "pr" in written._nodes.columns


def test_compute_scipy_keeps_polars_frames_native(monkeypatch):
    pytest.importorskip("scipy")
    pl = pytest.importorskip("polars")
    import graphistry
    import graphistry.compute.engine_coercion as coercion

    edges = pl.DataFrame({"src": ["a", "b", "a"], "dst": ["b", "c", "c"]})
    graph = graphistry.edges(edges, "src", "dst").materialize_nodes(engine="polars")
    conversions = []

    def record_bridge(*args, **kwargs):
        conversions.append((args, kwargs))
        raise AssertionError("SciPy attempted an engine dataframe conversion")

    monkeypatch.setattr(coercion, "df_to_engine", record_bridge)
    result = graph.compute_scipy()
    assert isinstance(result._nodes, pl.DataFrame)
    assert isinstance(result._edges, pl.DataFrame)
    assert conversions == []


def test_compute_scipy_prepares_graph_once(monkeypatch):
    pytest.importorskip("scipy")
    from graphistry.plugins.scipy import _conversion

    prepare = _conversion.prepare_dense_graph_input
    calls = []

    def count_prepare(*args, **kwargs):
        calls.append(None)
        return prepare(*args, **kwargs)

    monkeypatch.setattr(_conversion, "prepare_dense_graph_input", count_prepare)
    _graph().compute_scipy(directed=False, params={"weights": (1.0, 2.0, 3.0)})
    assert len(calls) == 1


def test_scipy_rejects_negative_raw_weights_before_duplicate_aggregation():
    pytest.importorskip("scipy")
    import graphistry

    edges = pd.DataFrame({"src": ["a", "a", "b"], "dst": ["b", "b", "c"]})
    graph = graphistry.edges(edges, "src", "dst").materialize_nodes()
    with pytest.raises(ValueError, match="finite and non-negative"):
        graph.compute_scipy(weights=[-1.0, 1.0, 1.0])


@pytest.mark.parametrize("algorithm", ["eigenvector_centrality", "katz_centrality"])
def test_scipy_centralities_reject_negative_parallel_raw_weight(algorithm):
    pytest.importorskip("scipy")
    import graphistry

    edges = pd.DataFrame({"src": ["a", "a"], "dst": ["b", "b"]})
    graph = graphistry.edges(edges, "src", "dst").materialize_nodes()
    with pytest.raises(ValueError, match="finite and non-negative"):
        graph.compute_scipy(algorithm, weights=[-1.0, 2.0])


def test_scipy_personalized_pagerank_rejects_none_vector():
    pytest.importorskip("scipy")
    with pytest.raises(ValueError, match="non-null vector"):
        _graph().compute_scipy(
            "personalized_pagerank", params={"personalization": None}
        )


def test_scipy_schema_effects_use_result_column_types():
    from graphistry.compute.gfql.ir.types import ScalarType
    from graphistry.compute.gfql.schema_effects import (
        schema_effect_for_call,
        schema_effect_for_procedure_output,
    )

    components = schema_effect_for_call(
        "compute_scipy", {"alg": "connected_components"}
    )
    structural_rank = schema_effect_for_call(
        "compute_scipy", {"alg": "structural_rank"}
    )
    assert components is not None
    assert components.adds_node_properties == {"labels": ScalarType("int64")}
    assert structural_rank is not None
    assert structural_rank.adds_node_properties == {
        "structural_rank": ScalarType("int64")
    }
    for algorithm in ("shortest_path", "dijkstra", "bellman_ford", "johnson", "floyd_warshall"):
        effect = schema_effect_for_call("compute_scipy", {"alg": algorithm})
        assert effect is not None
        assert effect.adds_node_properties == {"distance": ScalarType("float64")}

    pair_result = schema_effect_for_call("compute_scipy", {"alg": "maximum_flow"})
    assert pair_result is not None
    assert pair_result.adds_edge_properties == {
        "flow": ScalarType("int64"),
        "flow_value": ScalarType("int64"),
    }

    yen = schema_effect_for_procedure_output(
        backend="scipy",
        algorithm="yen",
        row_kind="edge",
        value_columns=("path_index", "step", "distance"),
    )
    assert yen is not None
    assert yen.adds_edge_properties == {
        "path_index": ScalarType("int64"),
        "step": ScalarType("int64"),
        "distance": ScalarType("float64"),
    }


def test_scipy_matrix_conversion_preserves_general_signed_weights():
    pytest.importorskip("scipy")
    import graphistry

    edges = pd.DataFrame({"src": ["a", "b"], "dst": ["b", "c"]})
    graph = graphistry.edges(edges, "src", "dst").materialize_nodes()
    matrix = graph.to_scipy(weights=[-1.0, 2.0])
    assert matrix.shape == (3, 3)
    assert sorted(matrix.data.tolist()) == [-1.0, 2.0]


def test_scipy_undirected_pagerank_matches_igraph_with_duplicate_and_reciprocal_edges():
    pytest.importorskip("scipy")
    pytest.importorskip("igraph")
    import graphistry

    edges = pd.DataFrame({
        "src": ["a", "a", "b", "b", "c", "a"],
        "dst": ["b", "b", "a", "c", "b", "c"],
    })
    graph = graphistry.edges(edges, "src", "dst").materialize_nodes()
    actual = graph.compute_scipy(directed=False)._nodes.set_index("id")["pagerank"]
    expected = graph.compute_igraph("pagerank", directed=False)._nodes.set_index("id")["pagerank"]
    pd.testing.assert_series_equal(actual.sort_index(), expected.sort_index(), check_names=False, atol=1e-5)


@pytest.mark.parametrize("input_family", ["pandas", "polars"])
@pytest.mark.parametrize(
    ("node_binding", "out_col"),
    [(None, "id"), ("id", "id"), ("src", "src"), ("dst", "dst")],
    ids=["edges-only-materialized-id", "bound-id", "bound-source", "bound-destination"],
)
def test_scipy_pagerank_rejects_node_id_output_column(input_family, node_binding, out_col):
    pytest.importorskip("scipy")
    import graphistry

    edges = {"src": ["a", "b"], "dst": ["b", "a"]}
    nodes = {node_binding: ["a", "b"]} if node_binding is not None else None
    if input_family == "polars":
        pl = pytest.importorskip("polars")
        edges = pl.DataFrame(edges)
        nodes = pl.DataFrame(nodes) if nodes is not None else None
    else:
        edges = pd.DataFrame(edges)
        nodes = pd.DataFrame(nodes) if nodes is not None else None

    graph = graphistry.edges(edges, "src", "dst")
    if nodes is not None:
        graph = graph.nodes(nodes, node_binding)

    effective = graph.materialize_nodes() if graph._nodes is None else graph
    original = effective._nodes[out_col]
    before = original.to_list() if hasattr(original, "to_list") else original.tolist()
    try:
        result = graph.compute_scipy(out_col=out_col)
    except ValueError as exc:
        assert f"PageRank output column '{out_col}' cannot overwrite the node ID column" in str(exc)
    else:
        overwritten = result._nodes[out_col]
        after = overwritten.to_list() if hasattr(overwritten, "to_list") else overwritten.tolist()
        pytest.fail(f"node ID was overwritten: column={out_col!r}, before={before!r}, after={after!r}")


@pytest.mark.parametrize(
    ("weight_dtype", "weight_values"),
    [
        ("int8", [100, 60, 1, 1, 1]),
        ("uint8", [200, 100, 1, 1, 1]),
        ("bool", [True, True, True, True, True]),
    ],
)
def test_scipy_pagerank_narrow_weight_aggregation_matches_igraph(weight_dtype, weight_values):
    pytest.importorskip("scipy")
    pytest.importorskip("igraph")
    import graphistry
    import numpy as np

    edges = pd.DataFrame(
        {
            "src": ["a", "a", "a", "b", "c"],
            "dst": ["b", "b", "c", "a", "a"],
            "weight": np.asarray(weight_values, dtype=weight_dtype),
        }
    )
    graph = graphistry.edges(edges, "src", "dst").materialize_nodes()

    actual = graph.compute_scipy("pagerank", weights="weight")._nodes.set_index("id")["pagerank"]
    expected = graph.compute_igraph("pagerank", params={"weights": "weight"})._nodes.set_index("id")["pagerank"]

    np.testing.assert_allclose(actual.sort_index(), expected.sort_index(), rtol=1e-6, atol=1e-8)


@pytest.mark.skipif(not CUDF_LANE, reason="Requires TEST_CUDF=1 on a CUDA host")
def test_compute_scipy_supports_cudf_frames():
    pytest.importorskip("scipy")
    cudf = pytest.importorskip("cudf")
    graphistry = pytest.importorskip("graphistry")
    from graphistry.tests.plugins._gpu_engine_roundtrip import assert_pagerank_result

    edges = cudf.DataFrame({"src": ["a", "b", "a"], "dst": ["b", "c", "c"]})
    graph = graphistry.edges(edges, "src", "dst").materialize_nodes()
    result = graph.compute_scipy("pagerank")
    assert isinstance(result._nodes, cudf.DataFrame)
    assert isinstance(result._edges, cudf.DataFrame)
    assert_pagerank_result(result, cudf.DataFrame)


def test_compute_scipy_supports_polars_gpu_frames():
    pytest.importorskip("scipy")
    pytest.importorskip("cudf", reason="polars-gpu requires the RAPIDS CUDA stack")
    if importlib.util.find_spec("cudf_polars") is None:
        pytest.skip("polars-gpu requires cudf_polars (RAPIDS 26.02+ image)")
    pl = pytest.importorskip("polars")
    import graphistry
    from graphistry.tests.plugins._gpu_engine_roundtrip import assert_scipy_pagerank_roundtrip

    # raise_on_fail makes this a real GPU collect: an unsupported plan cannot silently fall back.
    edges = pl.DataFrame({"src": ["a", "b", "a"], "dst": ["b", "c", "c"]})
    gpu_edges = edges.lazy().collect(engine=pl.GPUEngine(raise_on_fail=True))
    assert isinstance(gpu_edges, pl.DataFrame)
    graph = graphistry.edges(gpu_edges, "src", "dst").materialize_nodes(engine="polars")
    assert_scipy_pagerank_roundtrip(graph, pl.DataFrame)
