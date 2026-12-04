"""Tests for the optional GraphBLAS graph plugin."""

import builtins
import os
import pandas as pd
import pytest


def _graph():
    import graphistry

    edges = pd.DataFrame({"src": ["a", "b", "c"], "dst": ["b", "c", "a"]})
    return graphistry.edges(edges, "src", "dst").materialize_nodes()


@pytest.mark.parametrize("input_family", ["pandas", "polars"])
@pytest.mark.parametrize(
    ("node_binding", "out_col"),
    [(None, "id"), ("id", "id"), ("src", "src"), ("dst", "dst")],
    ids=["edges-only-materialized-id", "bound-id", "bound-source", "bound-destination"],
)
def test_graphblas_pagerank_rejects_node_id_output_column(input_family, node_binding, out_col):
    pytest.importorskip("graphblas")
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
        result = graph.compute_graphblas("pagerank", out_col=out_col)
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
def test_graphblas_pagerank_narrow_weight_aggregation_matches_igraph(weight_dtype, weight_values):
    pytest.importorskip("graphblas")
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

    actual = graph.compute_graphblas("pagerank", weights="weight")._nodes.set_index("id")["pagerank"]
    expected = graph.compute_igraph("pagerank", params={"weights": "weight"})._nodes.set_index("id")["pagerank"]

    np.testing.assert_allclose(actual.sort_index(), expected.sort_index(), rtol=1e-6, atol=1e-8)


def test_graphblas_signature_documents_automatic_direction_default():
    import inspect
    from graphistry.Plottable import Plottable
    from graphistry.plugins.graphblas import compute_graphblas

    assert inspect.signature(Plottable.compute_graphblas).parameters["directed"].default is None
    assert inspect.signature(compute_graphblas).parameters["directed"].default is None


def test_graphblas_pagerank_matches_igraph():
    pytest.importorskip("graphblas")
    pytest.importorskip("igraph")
    graph = _graph()

    matrix = graph.to_graphblas(directed=False)
    assert matrix.shape == (3, 3)
    actual = graph.compute_graphblas("pagerank", directed=False)._nodes.set_index("id")["pagerank"]
    expected = graph.compute_igraph("pagerank", directed=False)._nodes.set_index("id")["pagerank"]
    pd.testing.assert_series_equal(actual.sort_index(), expected.sort_index(), check_names=False, atol=1e-5)


def test_graphblas_pagerank_defaults_to_directed_edges():
    pytest.importorskip("graphblas")
    pytest.importorskip("igraph")
    import graphistry

    edges = pd.DataFrame({"src": ["a", "a", "b", "c"], "dst": ["b", "c", "c", "d"]})
    graph = graphistry.edges(edges, "src", "dst").materialize_nodes()
    default = graph.compute_graphblas("pagerank")._nodes.set_index("id")["pagerank"].sort_index()
    directed = graph.compute_igraph("pagerank", directed=True)._nodes.set_index("id")["pagerank"].sort_index()
    undirected = graph.compute_igraph("pagerank", directed=False)._nodes.set_index("id")["pagerank"].sort_index()

    pd.testing.assert_series_equal(default, directed, check_names=False, atol=1e-5, rtol=1e-5)
    assert not default.equals(undirected)


def test_graphblas_undirected_pagerank_matches_igraph_with_duplicate_and_reciprocal_edges():
    pytest.importorskip("graphblas")
    pytest.importorskip("igraph")
    import graphistry

    edges = pd.DataFrame({
        "src": ["a", "a", "b", "b", "c", "a"],
        "dst": ["b", "b", "a", "c", "b", "c"],
    })
    graph = graphistry.edges(edges, "src", "dst").materialize_nodes()
    actual = graph.compute_graphblas("pagerank", directed=False)._nodes.set_index("id")["pagerank"]
    expected = graph.compute_igraph("pagerank", directed=False)._nodes.set_index("id")["pagerank"]
    pd.testing.assert_series_equal(actual.sort_index(), expected.sort_index(), check_names=False, atol=1e-5)


def test_graphblas_rejects_negative_raw_weights_before_duplicate_aggregation():
    pytest.importorskip("graphblas")
    import graphistry

    edges = pd.DataFrame({"src": ["a", "a", "b"], "dst": ["b", "b", "c"]})
    graph = graphistry.edges(edges, "src", "dst").materialize_nodes()
    with pytest.raises(ValueError, match="finite and non-negative"):
        graph.compute_graphblas("pagerank", weights=[-1.0, 1.0, 1.0])


def test_graphblas_matrix_conversion_preserves_general_signed_weights():
    pytest.importorskip("graphblas")
    import graphistry

    edges = pd.DataFrame({"src": ["a", "a", "b"], "dst": ["b", "c", "c"]})
    graph = graphistry.edges(edges, "src", "dst").materialize_nodes()
    matrix = graph.to_graphblas(weights=[-1.0, 1.0, 1.0])
    assert matrix.shape == (3, 3)
    rows, cols, values = matrix.to_coo()
    actual = {(int(row), int(col)): float(value) for row, col, value in zip(rows, cols, values)}
    node_ids = graph._nodes["id"].tolist()
    positions = {node_id: index for index, node_id in enumerate(node_ids)}
    expected = {
        (positions[edge.src], positions[edge.dst]): weight
        for edge, weight in zip(edges.itertuples(index=False), [-1.0, 1.0, 1.0])
    }
    assert actual == expected
    with pytest.raises(ValueError, match="finite and non-negative"):
        graph.compute_graphblas("pagerank", weights=[-1.0, 1.0, 1.0])


def test_graphblas_sandia_masked_triangle_counts():
    pytest.importorskip("graphblas")
    import graphistry
    from graphistry.compute.gfql.ir.types import ScalarType
    from graphistry.compute.gfql.schema_effects import schema_effect_for_call

    edges = pd.DataFrame({"src": ["a", "b", "c", "a"], "dst": ["b", "c", "a", "b"]})
    graph = graphistry.edges(edges, "src", "dst").materialize_nodes()
    result = graph.compute_graphblas("triangles")
    counts = result._nodes.set_index("id")["triangles"].to_dict()
    assert counts == {"a": 1, "b": 1, "c": 1}
    assert result._nodes["triangles"].dtype == "int64"
    effect = schema_effect_for_call("compute_graphblas", {"alg": "triangles"})
    assert effect is not None
    assert effect.adds_node_properties["triangles"] == ScalarType(str(result._nodes["triangles"].dtype))


@pytest.mark.parametrize(
    ("algorithm", "expected_type"),
    [("pagerank", "float64"), ("triangles", "int64")],
)
def test_graphblas_algorithm_schema_matches_runtime_dtype(algorithm, expected_type):
    pytest.importorskip("graphblas")
    from graphistry.compute.gfql.ir.types import ScalarType
    from graphistry.compute.gfql.schema_effects import schema_effect_for_call

    result = _graph().compute_graphblas(algorithm)
    assert result._nodes is not None
    effect = schema_effect_for_call("compute_graphblas", {"alg": algorithm})
    assert effect is not None
    actual_dtype = str(result._nodes[algorithm].dtype)
    assert actual_dtype == expected_type
    assert effect.adds_node_properties[algorithm] == ScalarType(actual_dtype)


def test_graphblas_triangle_count_ignores_self_loops():
    pytest.importorskip("graphblas")
    import graphistry

    edges = pd.DataFrame({"src": ["a", "b", "c", "a"], "dst": ["b", "c", "a", "a"]})
    graph = graphistry.edges(edges, "src", "dst").materialize_nodes()
    result = graph.compute_graphblas("triangles", directed=False)
    counts = result._nodes.set_index("id")["triangles"].to_dict()
    assert counts == {"a": 1, "b": 1, "c": 1}


def test_graphblas_triangle_counts_preserve_polars_node_output():
    pl = pytest.importorskip("polars")
    pytest.importorskip("graphblas")
    import graphistry

    edges = pl.DataFrame(
        {"src": ["a", "b", "c", "a"], "dst": ["b", "c", "a", "b"]}
    )
    graph = graphistry.edges(edges, "src", "dst").materialize_nodes(engine="polars")
    result = graph.compute_graphblas("triangles", directed=False)

    assert isinstance(result._nodes, pl.DataFrame)
    assert isinstance(result._edges, pl.DataFrame)
    assert result._nodes["triangles"].dtype == pl.Int64
    counts = result._nodes.to_pandas().set_index("id")["triangles"].sort_index()
    assert counts.to_dict() == {"a": 1, "b": 1, "c": 1}


@pytest.mark.skipif(os.environ.get("TEST_CUDF") != "1", reason="Requires TEST_CUDF=1 on a CUDA host")
def test_graphblas_triangle_counts_preserve_cudf_node_output():
    cudf = pytest.importorskip("cudf")
    pytest.importorskip("graphblas")
    import graphistry

    edges = cudf.DataFrame(
        {"src": ["a", "b", "c", "a"], "dst": ["b", "c", "a", "b"]}
    )
    graph = graphistry.edges(edges, "src", "dst").materialize_nodes(engine="cudf")
    result = graph.compute_graphblas("triangles", directed=False)

    assert isinstance(result._nodes, cudf.DataFrame)
    assert isinstance(result._edges, cudf.DataFrame)
    assert str(result._nodes["triangles"].dtype) == "int64"
    counts = result._nodes.to_pandas().set_index("id")["triangles"].sort_index()
    assert counts.to_dict() == {"a": 1, "b": 1, "c": 1}


def test_compute_graphblas_prepares_graph_once(monkeypatch):
    pytest.importorskip("graphblas")
    from graphistry.plugins import graphblas as plugin

    prepare = plugin.prepare_dense_graph_input
    calls = []

    def count_prepare(*args, **kwargs):
        calls.append(None)
        return prepare(*args, **kwargs)

    monkeypatch.setattr(plugin, "prepare_dense_graph_input", count_prepare)
    _graph().compute_graphblas("pagerank", directed=False)
    assert len(calls) == 1

    calls.clear()
    _graph().compute_graphblas("triangles", directed=False)
    assert len(calls) == 1


def test_graphblas_pagerank_cypher_call_and_write():
    pytest.importorskip("graphblas")
    graph = _graph()
    rows = graph.gfql(
        "CALL graphistry.graphblas.pagerank({directed: false, params: {damping: 0.8}}) "
        "YIELD nodeId, pagerank RETURN nodeId, pagerank"
    )
    assert rows._nodes is not None and {"nodeId", "pagerank"}.issubset(rows._nodes.columns)
    written = graph.gfql("CALL graphistry.graphblas.triangles.write({directed: false})")
    assert written._nodes is not None and "triangles" in written._nodes.columns
    assert written._nodes["triangles"].dtype == "int64"

    from graphistry.compute.gfql.ir.types import ScalarType
    from graphistry.compute.gfql.schema_effects import schema_effect_for_procedure_output

    declared = schema_effect_for_procedure_output(
        backend="graphblas",
        algorithm="triangles",
        row_kind="node",
        value_columns=("triangles",),
    )
    assert declared is not None
    assert declared.adds_node_properties == {"triangles": ScalarType(str(written._nodes["triangles"].dtype))}


def test_graphblas_rejects_directed_triangle_counts():
    with pytest.raises(ValueError, match="directed=False"):
        _graph().compute_graphblas("triangles", directed=True)


def test_graphblas_rejects_weighted_triangle_counts():
    pytest.importorskip("graphblas")

    with pytest.raises(ValueError, match="weights"):
        _graph().compute_graphblas("triangles", directed=False, weights=[1.0, 1.0, 1.0])


def test_graphblas_reports_missing_optional_dependency(monkeypatch):
    real_import = builtins.__import__

    def missing_graphblas(name, *args, **kwargs):
        if name == "graphblas":
            raise ImportError("blocked for test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", missing_graphblas)
    with pytest.raises(ImportError, match="require python-graphblas"):
        _graph().to_graphblas()


def test_compute_graphblas_keeps_polars_frames_native():
    pytest.importorskip("graphblas")
    pl = pytest.importorskip("polars")
    import graphistry

    edges = pl.DataFrame({"src": ["a", "b", "c"], "dst": ["b", "c", "a"]})
    graph = graphistry.edges(edges, "src", "dst").materialize_nodes(engine="polars")
    result = graph.compute_graphblas("pagerank", directed=False)
    expected = graph.compute_igraph("pagerank", directed=False)
    assert isinstance(result._nodes, pl.DataFrame)
    assert isinstance(result._edges, pl.DataFrame)
    actual_scores = result._nodes.to_pandas().set_index("id")["pagerank"].sort_index()
    expected_scores = expected._nodes.to_pandas().set_index("id")["pagerank"].sort_index()
    pd.testing.assert_series_equal(
        actual_scores, expected_scores, check_names=False, check_dtype=False, atol=1e-5, rtol=1e-5
    )


@pytest.mark.skipif(os.environ.get("TEST_CUDF") != "1", reason="Requires TEST_CUDF=1 on a CUDA host")
def test_compute_graphblas_supports_cudf_frames():
    pytest.importorskip("graphblas")
    cudf = pytest.importorskip("cudf")
    import graphistry

    edges = cudf.DataFrame({"src": ["a", "b", "c"], "dst": ["b", "c", "a"]})
    graph = graphistry.edges(edges, "src", "dst").materialize_nodes()
    ranked = graph.compute_graphblas("pagerank", directed=False)
    triangles = graph.compute_graphblas("triangles", directed=False)
    assert isinstance(ranked._nodes, cudf.DataFrame)
    assert isinstance(ranked._edges, cudf.DataFrame)
    assert isinstance(triangles._nodes, cudf.DataFrame)
    assert triangles._nodes["triangles"].sum() == 3
