"""Tests for the optional GraphBLAS graph plugin."""
from graphistry.tests.gpu_lanes import CUDF_LANE

import builtins
import importlib.util
import os
from importlib import metadata

import pandas as pd
import numpy as np
import pytest


@pytest.fixture(autouse=True)
def _skip_tests_when_graphblas_distribution_is_absent(request):
    if request.node.name.partition("[")[0] == "test_graphblas_reports_missing_optional_dependency":
        return
    try:
        metadata.version("python-graphblas")
    except metadata.PackageNotFoundError:
        pytest.skip("GraphBLAS plugin tests require python-graphblas")


def _graph():
    import graphistry

    edges = pd.DataFrame({"src": ["a", "b", "c"], "dst": ["b", "c", "a"]})
    return graphistry.edges(edges, "src", "dst").materialize_nodes()


def test_graphblas_result_normalizers_cover_mapping_contracts():
    from graphistry.plugins.graphblas._algorithms import (
        _all_pairs_bellman_ford,
        _node_bool_values,
        _node_float_values,
        _node_int_values,
        _node_values,
        _pair_float_values,
    )

    np.testing.assert_array_equal(
        _node_values({0: 1.5, 2: 3.0, 8: 99.0}, 4),
        np.asarray([1.5, 0.0, 3.0, 0.0]),
    )
    np.testing.assert_array_equal(
        _node_float_values({1: 2, 9: 5}, 3, missing=-1.0),
        np.asarray([-1.0, 2.0, -1.0]),
    )
    np.testing.assert_array_equal(
        _node_bool_values({0: True, 5: True}, 3),
        np.asarray([True, False, False]),
    )
    np.testing.assert_array_equal(
        _node_int_values({2: 7, 9: 8}, 4),
        np.asarray([-1, -1, 7, -1]),
    )
    np.testing.assert_array_equal(
        _pair_float_values({0: {1: 2.5}, 2: {0: 4}}, 3),
        np.asarray([[0.0, 2.5, 0.0], [0.0, 0.0, 0.0], [4.0, 0.0, 0.0]]),
    )
    with pytest.raises(TypeError, match="must return a matrix or nested mapping"):
        _pair_float_values(object(), 2)

    class Algorithms:
        @staticmethod
        def single_source_bellman_ford_path_length(_graph, source):
            return {source: 0, (source + 1) % 3: 1.0}

    np.testing.assert_array_equal(
        _all_pairs_bellman_ford(Algorithms, object(), 3),
        np.asarray([[0.0, 1.0, np.inf], [np.inf, 0.0, 1.0], [1.0, np.inf, 0.0]]),
    )


def test_graphblas_common_neighbors_maps_original_ids_and_cypher_write():
    pytest.importorskip("graphblas")
    pytest.importorskip("graphblas_algorithms")
    nx = pytest.importorskip("networkx")
    import graphistry
    from graphistry.compute.gfql.ir.types import ScalarType
    from graphistry.compute.gfql.schema_effects import schema_effect_for_call

    nodes = pd.DataFrame({"id": ["left", "right", "shared", "other"]})
    edges = pd.DataFrame({"src": ["left", "left", "right", "right"], "dst": ["shared", "other", "shared", "other"]})
    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    reference = nx.Graph()
    reference.add_nodes_from(nodes["id"])
    reference.add_edges_from(edges.itertuples(index=False, name=None))

    result = graph.compute_graphblas("common_neighbors", params={"u": "left", "v": "right"})
    actual = set(result._nodes.loc[result._nodes["common_neighbors"], "id"])
    assert actual == set(nx.common_neighbors(reference, "left", "right")) == {"shared", "other"}
    effect = schema_effect_for_call("compute_graphblas", {"alg": "common_neighbors", "params": {"u": "left", "v": "right"}})
    assert effect is not None
    assert effect.adds_node_properties["common_neighbors"] == ScalarType("bool")

    rows = graph.gfql(
        "CALL graphistry.graphblas.common_neighbors({params: {u: 'left', v: 'right'}}) "
        "YIELD nodeId, common_neighbors RETURN nodeId, common_neighbors"
    )
    assert set(rows._nodes.loc[rows._nodes["common_neighbors"], "nodeId"]) == actual
    written = graph.gfql("CALL graphistry.graphblas.common_neighbors.write({params: {u: 'left', v: 'right'}})")
    assert set(written._nodes.loc[written._nodes["common_neighbors"], "id"]) == actual
    with pytest.raises(ValueError, match="requires directed=False"):
        graph.compute_graphblas("common_neighbors", directed=True, params={"u": "left", "v": "right"})
    with pytest.raises(ValueError, match="unweighted"):
        graph.compute_graphblas("common_neighbors", weights=[1.0] * len(edges), params={"u": "left", "v": "right"})


def test_graphblas_jaccard_scores_explicit_original_id_pairs_and_cypher():
    pytest.importorskip("graphblas")
    pytest.importorskip("graphblas_algorithms")
    nx = pytest.importorskip("networkx")
    import graphistry
    from graphistry.compute.gfql.ir.types import ScalarType
    from graphistry.compute.gfql.schema_effects import schema_effect_for_call

    nodes = pd.DataFrame({"id": ["a", "b", "c", "d", "e"]})
    edges = pd.DataFrame({"src": ["a", "b", "c", "a", "d"], "dst": ["b", "c", "d", "d", "e"]})
    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    reference = nx.Graph()
    reference.add_nodes_from(nodes["id"])
    reference.add_edges_from(edges.itertuples(index=False, name=None))
    ebunch = [["a", "c"], ["a", "e"], ["b", "e"]]
    expected = {(source, target): score for source, target, score in nx.jaccard_coefficient(reference, ebunch=ebunch)}

    result = graph.compute_graphblas("jaccard", params={"ebunch": ebunch})
    actual = result._edges.set_index(["src", "dst"])["jaccard"].to_dict()
    assert actual == pytest.approx(expected)
    effect = schema_effect_for_call("compute_graphblas", {"alg": "jaccard", "params": {"ebunch": ebunch}})
    assert effect is not None
    assert effect.adds_edge_properties["jaccard"] == ScalarType("float64")

    cypher = graph.gfql(
        "CALL graphistry.graphblas.jaccard({params: {ebunch: [['a', 'c'], ['a', 'e'], ['b', 'e']]}}) "
        "YIELD source, destination, jaccard RETURN source, destination, jaccard"
    )
    cypher_values = cypher._nodes.set_index(["source", "destination"])["jaccard"].to_dict()
    assert cypher_values == pytest.approx(expected)
    written = graph.gfql("CALL graphistry.graphblas.jaccard.write({params: {ebunch: [['a', 'c'], ['a', 'e'], ['b', 'e']]}})")
    assert written._edges.set_index(["src", "dst"])["jaccard"].to_dict() == pytest.approx(expected)
    with pytest.raises(ValueError, match="requires directed=False"):
        graph.compute_graphblas("jaccard", directed=True, params={"ebunch": ebunch})


@pytest.mark.parametrize("edges", [
    [("a", "b"), ("b", "b"), ("c", "b"), ("a", "a"), ("c", "a")],
    [("a", "b"), ("b", "c"), ("c", "d"), ("d", "a"), ("a", "a"), ("c", "c")],
    [("a", "b"), ("b", "a"), ("b", "c"), ("c", "d"), ("d", "a"), ("a", "c")],
    [("a", "b"), ("a", "b"), ("b", "c"), ("c", "d"), ("d", "a"), ("a", "c")],
])
def test_graphblas_square_clustering_counts_each_node_pair_once(edges):
    pytest.importorskip("graphblas")
    pytest.importorskip("graphblas_algorithms")
    nx = pytest.importorskip("networkx")
    import graphistry

    graph = graphistry.edges(pd.DataFrame(edges, columns=["src", "dst"]), "src", "dst").materialize_nodes()
    nodes = graph.compute_graphblas("square_clustering")._nodes
    expected = nx.square_clustering(nx.Graph([(src, dst) for src, dst in edges if src != dst]))

    assert dict(zip(nodes["id"], nodes["square_clustering"])) == pytest.approx(expected)


@pytest.mark.parametrize("edges", [
    [("a", "b"), ("b", "c"), ("c", "a"), ("c", "d"), ("b", "a"), ("d", "c")],
    [("a", "b"), ("a", "b"), ("b", "c"), ("c", "a"), ("c", "d")],
])
def test_graphblas_bethe_hessian_counts_each_node_pair_once(edges):
    pytest.importorskip("graphblas")
    pytest.importorskip("graphblas_algorithms")
    nx = pytest.importorskip("networkx")
    pytest.importorskip("scipy")
    import graphistry

    graph = graphistry.edges(pd.DataFrame(edges, columns=["src", "dst"]), "src", "dst").materialize_nodes()
    entries = graph.compute_graphblas("bethe_hessian_matrix", params={"r": 2.0})._edges
    ids = sorted(graph._nodes["id"])
    expected = nx.bethe_hessian_matrix(nx.Graph(edges), r=2.0, nodelist=ids).toarray()
    actual = entries.pivot(index="src", columns="dst", values="bethe_hessian_matrix").loc[ids, ids]

    np.testing.assert_allclose(actual.fillna(0).to_numpy(), expected)


def test_graphblas_core_number_maps_original_node_ids_and_rejects_unsupported_graphs():
    pytest.importorskip("graphblas")
    pytest.importorskip("graphblas_algorithms")
    nx = pytest.importorskip("networkx")
    import graphistry
    from graphistry.compute.gfql.ir.types import ScalarType
    from graphistry.compute.gfql.schema_effects import schema_effect_for_call

    nodes = pd.DataFrame({"id": ["a", "b", "c", "d"]})
    edges = pd.DataFrame({"src": ["a", "b", "c", "a"], "dst": ["b", "c", "a", "d"]})
    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    reference = nx.Graph()
    reference.add_nodes_from(nodes["id"])
    reference.add_edges_from(edges.itertuples(index=False, name=None))
    expected = nx.core_number(reference)

    result = graph.compute_graphblas("core_number")
    actual = result._nodes.set_index("id")["core_number"].to_dict()
    assert actual == expected
    effect = schema_effect_for_call("compute_graphblas", {"alg": "core_number"})
    assert effect is not None
    assert effect.adds_node_properties["core_number"] == ScalarType("int64")
    rows = graph.gfql("CALL graphistry.graphblas.core_number() YIELD nodeId, core_number RETURN nodeId, core_number")
    assert rows._nodes.set_index("nodeId")["core_number"].to_dict() == expected
    with pytest.raises(ValueError, match="requires directed=False"):
        graph.compute_graphblas("core_number", directed=True)
    with pytest.raises(ValueError, match="does not accept weights"):
        graph.compute_graphblas("core_number", weights=[1.0] * len(edges))


@pytest.mark.parametrize(
    ("algorithm", "directed"),
    [
        ("adjacency_matrix", False),
        ("laplacian_matrix", False),
        ("normalized_laplacian_matrix", False),
        ("modularity_matrix", False),
        ("directed_modularity_matrix", True),
        ("bethe_hessian_matrix", False),
    ],
)
def test_graphblas_sparse_matrix_results_map_dense_pairs_and_cypher(algorithm, directed):
    pytest.importorskip("graphblas")
    pytest.importorskip("graphblas_algorithms")
    nx = pytest.importorskip("networkx")
    import graphistry
    from graphistry.compute.gfql.ir.types import ScalarType
    from graphistry.compute.gfql.schema_effects import (
        schema_effect_for_call,
        schema_effect_for_procedure_output,
    )

    nodes = pd.DataFrame({"id": ["a", "b", "c", "isolated"]})
    edges = pd.DataFrame({"src": ["a", "b", "c"], "dst": ["b", "c", "a"]})
    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    reference = nx.DiGraph() if directed else nx.Graph()
    reference.add_nodes_from(nodes["id"])
    reference.add_edges_from(edges.itertuples(index=False, name=None))
    node_ids = list(nodes["id"])
    expected_matrix = getattr(nx, algorithm)(reference, nodelist=node_ids)
    if hasattr(expected_matrix, "toarray"):
        expected_matrix = expected_matrix.toarray()
    expected_matrix = np.asarray(expected_matrix, dtype=np.float64)

    result = graph.compute_graphblas(algorithm, directed=directed)
    assert result._edges is not None
    assert result._edges[algorithm].dtype == "float64"
    actual = result._edges.set_index(["src", "dst"])[algorithm]
    expected = {
        (node_ids[row], node_ids[column]): expected_matrix[row, column]
        for row in range(len(node_ids))
        for column in range(len(node_ids))
    }
    np.testing.assert_allclose([actual[key] for key in expected], list(expected.values()))

    effect = schema_effect_for_call("compute_graphblas", {"alg": algorithm})
    assert effect is not None
    assert effect.adds_edge_properties[algorithm] == ScalarType("float64")
    procedure_effect = schema_effect_for_procedure_output(
        backend="graphblas", algorithm=algorithm, row_kind="edge", value_columns=[algorithm]
    )
    assert procedure_effect is not None
    assert procedure_effect.adds_edge_properties[algorithm] == ScalarType("float64")

    rows = graph.gfql(
        f"CALL graphistry.graphblas.{algorithm}({{directed: {'true' if directed else 'false'}}}) "
        f"YIELD source, destination, {algorithm} RETURN source, destination, {algorithm}"
    )
    assert rows._nodes is not None
    cypher_values = rows._nodes.set_index(["source", "destination"])[algorithm].to_dict()
    np.testing.assert_allclose([cypher_values[key] for key in expected], list(expected.values()))
    written = graph.gfql(f"CALL graphistry.graphblas.{algorithm}.write({{directed: {'true' if directed else 'false'}}})")
    assert written._edges is not None
    assert len(written._edges) == len(node_ids) ** 2


@pytest.mark.parametrize("center", [True, False])
def test_graphblas_ego_graph_preserves_original_node_and_edge_rows(center):
    pytest.importorskip("graphblas")
    pytest.importorskip("graphblas_algorithms")
    nx = pytest.importorskip("networkx")
    import graphistry

    nodes = pd.DataFrame({"id": ["a", "b", "c", "d"], "label": [1, 2, 3, 4]})
    edges = pd.DataFrame(
        {
            "src": ["a", "b", "c", "a"],
            "dst": ["b", "c", "d", "d"],
            "edge_id": [10, 11, 12, 13],
        }
    )
    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    reference = nx.DiGraph()
    reference.add_nodes_from(nodes["id"])
    reference.add_edges_from(edges[["src", "dst"]].itertuples(index=False, name=None))
    expected = nx.ego_graph(reference, "b", radius=1, center=center)

    result = graph.compute_graphblas("ego_graph", params={"n": "b", "radius": 1, "center": center})
    assert set(result._nodes["id"]) == set(expected.nodes)
    expected_pairs = set(expected.edges)
    actual_pairs = set(result._edges[["src", "dst"]].itertuples(index=False, name=None))
    assert actual_pairs == expected_pairs
    assert set(result._edges["edge_id"]) == {
        row.edge_id for row in edges.itertuples(index=False) if (row.src, row.dst) in expected_pairs
    }

    written = graph.gfql("CALL graphistry.graphblas.ego_graph.write({params: {n: 'b', radius: 1}})")
    assert set(written._nodes["id"]) == set(nx.ego_graph(reference, "b", radius=1).nodes)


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
        assert f"output column '{out_col}' cannot overwrite the node ID column" in str(exc)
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


def test_graphblas_pagerank_documents_backend_tolerance_contracts():
    import inspect
    from graphistry.plugins.graphblas import compute_graphblas


    doc = inspect.getdoc(compute_graphblas)
    assert doc is not None
    assert "absolute global-L1 residual ``tol``" in doc
    assert "below ``N * tol``" in doc


def test_graphblas_pagerank_matches_igraph():
    pytest.importorskip("graphblas")
    pytest.importorskip("igraph")
    graph = _graph()

    matrix = graph.to_graphblas(directed=False)
    assert matrix.shape == (3, 3)
    actual = graph.compute_graphblas("pagerank", directed=False)._nodes.set_index("id")["pagerank"]
    expected = graph.compute_igraph("pagerank", directed=False)._nodes.set_index("id")["pagerank"]
    pd.testing.assert_series_equal(actual.sort_index(), expected.sort_index(), check_names=False, atol=1e-5)


def test_graphblas_personalized_pagerank_maps_original_node_ids_and_matches_networkx():
    pytest.importorskip("graphblas")
    pytest.importorskip("graphblas_algorithms")
    import graphistry

    edges = pd.DataFrame({"src": ["a", "a", "b", "c"], "dst": ["b", "c", "c", "a"]})
    graph = graphistry.edges(edges, "src", "dst").materialize_nodes()
    actual = graph.compute_graphblas(
        "personalized_pagerank",
        directed=True,
        params={"personalization": {"a": 1.0}},
    )._nodes.set_index("id")["personalized_pagerank"]

    import networkx as nx

    reference = nx.DiGraph()
    reference.add_edges_from(edges.itertuples(index=False, name=None))
    expected = nx.pagerank(reference, personalization={"a": 1.0})
    assert actual.to_dict() == pytest.approx(expected)
    rows = graph.gfql(
        "CALL graphistry.graphblas.personalized_pagerank({params: "
        "{personalization: {a: 1.0}}}) YIELD nodeId, personalized_pagerank "
        "RETURN nodeId, personalized_pagerank"
    )
    assert rows._nodes is not None
    assert rows._nodes.set_index("nodeId")["personalized_pagerank"].to_dict() == pytest.approx(expected)
    written = graph.gfql("CALL graphistry.graphblas.personalized_pagerank.write({params: {personalization: {a: 1.0}}})")
    assert written._nodes is not None
    assert written._nodes.set_index("id")["personalized_pagerank"].to_dict() == pytest.approx(expected)


def test_graphblas_personalized_pagerank_requires_valid_personalization():
    pytest.importorskip("graphblas")
    pytest.importorskip("graphblas_algorithms")
    import graphistry

    graph = graphistry.edges(pd.DataFrame({"src": ["a"], "dst": ["b"]}), "src", "dst").materialize_nodes()
    with pytest.raises(ValueError, match="non-empty params.personalization"):
        graph.compute_graphblas("personalized_pagerank", params={})
    with pytest.raises(ValueError, match="unknown node IDs"):
        graph.compute_graphblas("personalized_pagerank", params={"personalization": {"missing": 1.0}})
    with pytest.raises(ValueError, match="finite and non-negative"):
        graph.compute_graphblas("personalized_pagerank", params={"personalization": {"a": -1.0}})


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

    edges = pd.DataFrame(
        {
            "src": ["a", "a", "b", "b", "c", "a"],
            "dst": ["b", "b", "a", "c", "b", "c"],
        }
    )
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


def _parallel_edge_graphs(directed):
    """Two a->b edges (2 and 3) beside the detour a->d->b (2 + 2)."""
    nx = pytest.importorskip("networkx")
    import graphistry

    edges = pd.DataFrame(
        {
            "src": ["a", "a", "a", "d", "b"],
            "dst": ["b", "b", "d", "b", "c"],
            "weight": [2.0, 3.0, 2.0, 2.0, 1.0],
        }
    )
    reference = nx.from_pandas_edgelist(
        edges, "src", "dst", "weight", create_using=nx.MultiDiGraph if directed else nx.MultiGraph
    )
    return graphistry.edges(edges, "src", "dst").materialize_nodes(), reference


@pytest.mark.parametrize("weights", [None, "weight"])
@pytest.mark.parametrize("directed", [True, False])
def test_graphblas_distances_use_the_lightest_parallel_edge(directed, weights):
    pytest.importorskip("graphblas")
    pytest.importorskip("graphblas_algorithms")
    nx = pytest.importorskip("networkx")
    graph, reference = _parallel_edge_graphs(directed)
    expected = {
        (source, target): float(distance)
        for source, row in nx.all_pairs_bellman_ford_path_length(reference, weight=weights or "absent")
        for target, distance in row.items()
    }

    single_source = graph.compute_graphblas(
        "single_source_bellman_ford_path_length", directed=directed, weights=weights, params={"source": "a"}
    )._nodes.set_index("id")["single_source_bellman_ford_path_length"]
    assert single_source.to_dict() == {target: expected[("a", target)] for target in "abcd"}

    length = graph.compute_graphblas(
        "bellman_ford_path_length", directed=directed, weights=weights, params={"source": "a", "target": "c"}
    )._nodes.loc[0, "bellman_ford_path_length"]
    assert length == expected[("a", "c")]

    for algorithm, column in [
        ("all_pairs_bellman_ford_path_length", "all_pairs_bellman_ford_path_length"),
        ("floyd_warshall", "floyd_warshall"),
        ("floyd_warshall_predecessor_and_distance", "distance"),
    ]:
        pairs = graph.compute_graphblas(algorithm, directed=directed, weights=weights)._edges
        assert {
            (source, target): distance
            for source, target, distance in zip(pairs["src"], pairs["dst"], pairs[column])
            if np.isfinite(distance)
        } == expected, algorithm


@pytest.mark.parametrize("directed", [True, False])
def test_graphblas_shortest_paths_take_the_lightest_parallel_edge(directed):
    pytest.importorskip("graphblas")
    pytest.importorskip("graphblas_algorithms")
    nx = pytest.importorskip("networkx")
    graph, reference = _parallel_edge_graphs(directed)

    path = graph.compute_graphblas(
        "bellman_ford_path", directed=directed, weights="weight", params={"source": "a", "target": "c"}
    )._nodes.set_index("id")["bellman_ford_path"]
    assert path[path >= 0].sort_values().index.tolist() == ["a", "b", "c"]

    betweenness = graph.compute_graphblas(
        "betweenness_centrality", directed=directed, weights="weight"
    )._nodes.set_index("id")["betweenness_centrality"]
    assert betweenness.to_dict() == pytest.approx(nx.betweenness_centrality(reference, weight="weight"))

    ego = graph.compute_graphblas(
        "ego_graph", directed=directed, weights="weight", params={"n": "a", "radius": 2}
    )
    assert set(ego._nodes["id"]) == set(nx.ego_graph(reference, "a", radius=2, distance="weight"))


def test_graphblas_negative_edge_cycle_checks_the_lightest_parallel_edge():
    pytest.importorskip("graphblas")
    pytest.importorskip("graphblas_algorithms")
    import graphistry

    edges = pd.DataFrame({"src": ["a", "a", "b"], "dst": ["b", "b", "a"], "weight": [4.0, -1.0, 0.5]})
    graph = graphistry.edges(edges, "src", "dst").materialize_nodes()
    result = graph.compute_graphblas("negative_edge_cycle", weights="weight")
    assert bool(result._nodes.loc[0, "negative_edge_cycle"])


def test_graphblas_strength_weights_still_sum_parallel_edges():
    pytest.importorskip("graphblas")
    pytest.importorskip("graphblas_algorithms")
    graph, _reference = _parallel_edge_graphs(True)

    matrix = graph.compute_graphblas("adjacency_matrix", directed=True, weights="weight")._edges
    entries = matrix.set_index(["src", "dst"])["adjacency_matrix"]
    assert entries[("a", "b")] == 5.0


@pytest.mark.parametrize("algorithm", ["eigenvector_centrality", "katz_centrality"])
def test_graphblas_centralities_reject_negative_raw_parallel_weights(algorithm):
    pytest.importorskip("graphblas")
    pytest.importorskip("graphblas_algorithms")
    import graphistry

    edges = pd.DataFrame({"src": ["a", "a", "b"], "dst": ["b", "b", "c"]})
    graph = graphistry.edges(edges, "src", "dst").materialize_nodes()
    with pytest.raises(ValueError, match="finite and non-negative"):
        graph.compute_graphblas(algorithm, weights=[-1.0, 2.0, 1.0])


@pytest.mark.parametrize(
    ("directed", "edges", "node_ids"),
    [
        (True, [("a", "b", 2.0), ("b", "c", 3.0)], ["a", "b", "c"]),
        (False, [("a", "b", 2.0), ("b", "c", 3.0)], ["a", "b", "c"]),
        (True, [("a", "b", 2.0), ("b", "c", 3.0)], ["a", "b", "c", "z"]),
    ],
)
def test_graphblas_weighted_katz_matches_closed_form(directed, edges, node_ids):
    pytest.importorskip("graphblas")
    pytest.importorskip("graphblas_algorithms")
    import graphistry

    nodes = pd.DataFrame({"id": node_ids})
    edge_frame = pd.DataFrame(edges, columns=["src", "dst", "weight"])
    graph = graphistry.nodes(nodes, "id").edges(edge_frame, "src", "dst")
    alpha, beta = 0.01, 1.0
    result = graph.compute_graphblas(
        "katz_centrality", directed=directed, weights="weight",
        params={"alpha": alpha, "beta": beta, "max_iter": 1000, "tol": 1e-9},
    )
    values = result._nodes.set_index("id")["katz_centrality"].reindex(node_ids).to_numpy(dtype=np.float64)
    adjacency = np.zeros((len(node_ids), len(node_ids)), dtype=np.float64)
    id_to_index = {node: i for i, node in enumerate(node_ids)}
    for source, target, weight in edges:
        i, j = id_to_index[source], id_to_index[target]
        adjacency[i, j] += weight
        if not directed:
            adjacency[j, i] += weight
    raw = np.linalg.solve(np.eye(len(node_ids)) - alpha * adjacency.T, beta * np.ones(len(node_ids)))
    expected = raw / np.linalg.norm(raw)
    np.testing.assert_allclose(values, expected, atol=1e-6, rtol=1e-6)


def test_graphblas_unweighted_scalar_beta_matches_dense_beta_vector():
    pytest.importorskip("graphblas")
    pytest.importorskip("graphblas_algorithms")
    import graphblas as gb
    import graphblas_algorithms as ga
    import graphistry
    from graphistry.plugins.graphblas._algorithms import _node_values
    from graphistry.plugins.graphblas._conversion import _to_graphblas_with_data

    graph = graphistry.nodes(pd.DataFrame({"id": ["a", "b", "c"]}), "id").edges(
        pd.DataFrame({"src": ["a", "b"], "dst": ["b", "c"]}), "src", "dst"
    )
    params = {"alpha": 0.01, "beta": 1.0, "max_iter": 1000, "tol": 1e-9}
    adjacency, data = _to_graphblas_with_data(graph, True, None)
    beta_vector = gb.Vector.from_dense(
        np.full(len(data.row_vids), params["beta"], dtype=np.float64), dtype=gb.dtypes.FP64
    )
    baseline = ga.katz_centrality(ga.DiGraph(adjacency), **{**params, "beta": beta_vector})
    baseline_values = _node_values(baseline, len(data.row_vids))
    result = graph.compute_graphblas("katz_centrality", directed=True, params=params)
    actual = result._nodes.set_index("id").loc[["a", "b", "c"], "katz_centrality"].to_numpy(dtype=np.float64)
    np.testing.assert_array_equal(actual, baseline_values)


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
    assert sorted(actual.values()) == [-1.0, 1.0, 1.0]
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
    assert [counts[node_id] for node_id in ("a", "b", "c")] == [1.0, 1.0, 1.0]
    assert result._nodes["triangles"].dtype == "int64"
    effect = schema_effect_for_call("compute_graphblas", {"alg": "triangles"})
    assert effect is not None
    assert effect.adds_node_properties["triangles"] == ScalarType(str(result._nodes["triangles"].dtype))


def test_graphblas_square_clustering_matches_networkx_and_cypher_schema():
    pytest.importorskip("graphblas")
    pytest.importorskip("graphblas_algorithms")
    import graphistry
    import networkx as nx
    from graphistry.compute.gfql.ir.types import ScalarType
    from graphistry.compute.gfql.schema_effects import schema_effect_for_call

    edges = pd.DataFrame({"src": ["a", "b", "c", "d", "a"], "dst": ["b", "c", "d", "a", "c"]})
    graph = graphistry.edges(edges, "src", "dst").materialize_nodes()
    result = graph.compute_graphblas("square_clustering", out_col="sq", directed=False)

    reference = nx.Graph()
    reference.add_edges_from(edges.itertuples(index=False, name=None))
    expected = nx.square_clustering(reference)
    actual = result._nodes.set_index("id")["sq"].to_dict()
    assert actual.keys() == expected.keys()
    np.testing.assert_allclose([actual[node] for node in expected], [expected[node] for node in expected])

    effect = schema_effect_for_call("compute_graphblas", {"alg": "square_clustering"})
    assert effect is not None
    assert effect.adds_node_properties["square_clustering"] == ScalarType("float64")
    rows = graph.gfql(
        "CALL graphistry.graphblas.square_clustering() YIELD nodeId, square_clustering RETURN nodeId, square_clustering"
    )
    assert set(rows._nodes["nodeId"]) == set(expected)
    written = graph.gfql("CALL graphistry.graphblas.square_clustering.write()")
    assert written._nodes is not None
    assert "square_clustering" in written._nodes

    with pytest.raises(ValueError, match="requires directed=False"):
        graph.compute_graphblas("square_clustering", directed=True)
    with pytest.raises(ValueError, match="unweighted"):
        graph.compute_graphblas("square_clustering", weights=[1.0] * len(edges))


def test_graphblas_total_triangles_matches_networkx_and_cypher_schema():
    pytest.importorskip("graphblas")
    pytest.importorskip("graphblas_algorithms")
    import graphistry
    import networkx as nx
    from graphistry.compute.gfql.ir.types import ScalarType
    from graphistry.compute.gfql.schema_effects import (
        schema_effect_for_call,
        schema_effect_for_procedure_output,
    )

    edges = pd.DataFrame({"src": ["a", "b", "c", "d", "a"], "dst": ["b", "c", "d", "a", "c"]})
    graph = graphistry.edges(edges, "src", "dst").materialize_nodes()
    result = graph.compute_graphblas("total_triangles")
    reference = nx.Graph()
    reference.add_edges_from(edges.itertuples(index=False, name=None))
    expected = sum(nx.triangles(reference).values()) // 3

    assert int(result._nodes.loc[0, "total_triangles"]) == expected == 2
    assert result._nodes["total_triangles"].dtype == "int64"
    effect = schema_effect_for_call("compute_graphblas", {"alg": "total_triangles"})
    assert effect is not None
    assert effect.adds_node_properties["total_triangles"] == ScalarType("int64")
    procedure_effect = schema_effect_for_procedure_output(
        backend="graphblas",
        algorithm="total_triangles",
        row_kind="node",
        value_columns=["total_triangles"],
    )
    assert procedure_effect is not None
    assert procedure_effect.adds_node_properties["total_triangles"] == ScalarType("int64")
    rows = graph.gfql(
        "CALL graphistry.graphblas.total_triangles() YIELD nodeId, total_triangles RETURN nodeId, total_triangles"
    )
    assert int(rows._nodes.loc[0, "total_triangles"]) == expected
    written = graph.gfql("CALL graphistry.graphblas.total_triangles.write()")
    assert int(written._nodes.loc[0, "total_triangles"]) == expected

    with pytest.raises(ValueError, match="requires directed=False"):
        graph.compute_graphblas("total_triangles", directed=True)
    with pytest.raises(ValueError, match="unweighted"):
        graph.compute_graphblas("total_triangles", weights=[1.0] * len(edges))


def test_graphblas_node_connected_component_matches_networkx_and_cypher_schema():
    pytest.importorskip("graphblas")
    pytest.importorskip("graphblas_algorithms")
    nx = pytest.importorskip("networkx")
    import graphistry
    from graphistry.compute.gfql.ir.types import ScalarType
    from graphistry.compute.gfql.schema_effects import schema_effect_for_call

    edges = pd.DataFrame({"src": ["a", "b", "d"], "dst": ["b", "c", "e"]})
    nodes = pd.DataFrame({"id": ["a", "b", "c", "d", "e", "isolate"]})
    graph = graphistry.edges(edges, "src", "dst").nodes(nodes, "id")
    reference = nx.Graph()
    reference.add_nodes_from(nodes["id"])
    reference.add_edges_from(edges.itertuples(index=False, name=None))

    expected_nodes = nx.node_connected_component(reference, "b")
    expected = {node: node in expected_nodes for node in nodes["id"]}
    result = graph.compute_graphblas("node_connected_component", params={"n": "b"})
    actual = result._nodes.set_index("id")["node_connected_component"].to_dict()
    assert actual == expected
    assert result._nodes["node_connected_component"].dtype == "bool"

    effect = schema_effect_for_call("compute_graphblas", {"alg": "node_connected_component"})
    assert effect is not None
    assert effect.adds_node_properties["node_connected_component"] == ScalarType("bool")
    rows = graph.gfql(
        "CALL graphistry.graphblas.node_connected_component({params: {n: 'b'}}) "
        "YIELD nodeId, node_connected_component RETURN nodeId, node_connected_component"
    )
    assert rows._nodes is not None
    assert rows._nodes.set_index("nodeId")["node_connected_component"].to_dict() == expected
    written = graph.gfql("CALL graphistry.graphblas.node_connected_component.write({params: {n: 'b'}})")
    assert written._nodes is not None
    assert written._nodes.set_index("id")["node_connected_component"].to_dict() == expected

    with pytest.raises(ValueError, match="requires directed=False"):
        graph.compute_graphblas("node_connected_component", directed=True, params={"n": "b"})
    with pytest.raises(ValueError, match="does not accept weights"):
        graph.compute_graphblas("node_connected_component", weights=[1.0] * len(edges), params={"n": "b"})


def test_graphblas_connected_components_matches_networkx_and_cypher_schema():
    pytest.importorskip("graphblas")
    pytest.importorskip("graphblas_algorithms")
    nx = pytest.importorskip("networkx")
    import graphistry
    from graphistry.compute.gfql.ir.types import ScalarType
    from graphistry.compute.gfql.schema_effects import (
        schema_effect_for_call,
        schema_effect_for_procedure_output,
    )

    edges = pd.DataFrame({"src": ["a", "b", "d"], "dst": ["b", "c", "e"]})
    nodes = pd.DataFrame({"id": ["a", "b", "c", "d", "e", "isolate"]})
    graph = graphistry.edges(edges, "src", "dst").nodes(nodes, "id")
    reference = nx.Graph()
    reference.add_nodes_from(nodes["id"])
    reference.add_edges_from(edges.itertuples(index=False, name=None))
    expected_components = [frozenset(component) for component in nx.connected_components(reference)]

    result = graph.compute_graphblas("connected_components")
    actual = result._nodes.set_index("id")["connected_components"]
    assert actual.dtype == "int64"
    assert set(actual.unique()) == {0, 1, 2}
    for left in nodes["id"]:
        for right in nodes["id"]:
            assert (actual[left] == actual[right]) == any(
                left in component and right in component for component in expected_components
            )

    effect = schema_effect_for_call("compute_graphblas", {"alg": "connected_components"})
    assert effect is not None
    assert effect.adds_node_properties["connected_components"] == ScalarType("int64")
    procedure_effect = schema_effect_for_procedure_output(
        backend="graphblas",
        algorithm="connected_components",
        row_kind="node",
        value_columns=["connected_components"],
    )
    assert procedure_effect is not None
    assert procedure_effect.adds_node_properties["connected_components"] == ScalarType("int64")
    rows = graph.gfql(
        "CALL graphistry.graphblas.connected_components() YIELD nodeId, connected_components "
        "RETURN nodeId, connected_components"
    )
    assert rows._nodes is not None
    assert rows._nodes["connected_components"].dtype == "int64"
    written = graph.gfql("CALL graphistry.graphblas.connected_components.write()")
    assert written._nodes is not None
    assert written._nodes["connected_components"].dtype == "int64"

    with pytest.raises(ValueError, match="requires directed=False"):
        graph.compute_graphblas("connected_components", directed=True)
    with pytest.raises(ValueError, match="does not accept weights"):
        graph.compute_graphblas("connected_components", weights=[1.0] * len(edges))


def test_graphblas_single_source_shortest_path_length_matches_networkx_and_cypher_schema():
    pytest.importorskip("graphblas")
    pytest.importorskip("graphblas_algorithms")
    nx = pytest.importorskip("networkx")
    import graphistry
    from graphistry.compute.gfql.ir.types import ScalarType
    from graphistry.compute.gfql.schema_effects import (
        schema_effect_for_call,
        schema_effect_for_procedure_output,
    )

    edges = pd.DataFrame({"src": ["a", "b"], "dst": ["b", "c"]})
    nodes = pd.DataFrame({"id": ["a", "b", "c", "isolated"]})
    graph = graphistry.edges(edges, "src", "dst").nodes(nodes, "id")
    reference = nx.DiGraph()
    reference.add_nodes_from(nodes["id"])
    reference.add_edges_from(edges.itertuples(index=False, name=None))

    def expected(cutoff=None):
        lengths = nx.single_source_shortest_path_length(reference, "a", cutoff=cutoff)
        return {node: lengths.get(node, -1) for node in nodes["id"]}

    result = graph.compute_graphblas("single_source_shortest_path_length", params={"source": "a"})
    actual = result._nodes.set_index("id")["single_source_shortest_path_length"]
    assert actual.dtype == "int64"
    assert actual.to_dict() == expected()

    cutoff_result = graph.compute_graphblas("single_source_shortest_path_length", params={"source": "a", "cutoff": 1})
    assert cutoff_result._nodes.set_index("id")["single_source_shortest_path_length"].to_dict() == expected(1)

    effect = schema_effect_for_call("compute_graphblas", {"alg": "single_source_shortest_path_length"})
    assert effect is not None
    assert effect.adds_node_properties["single_source_shortest_path_length"] == ScalarType("int64")
    procedure_effect = schema_effect_for_procedure_output(
        backend="graphblas",
        algorithm="single_source_shortest_path_length",
        row_kind="node",
        value_columns=["single_source_shortest_path_length"],
    )
    assert procedure_effect is not None
    assert procedure_effect.adds_node_properties["single_source_shortest_path_length"] == ScalarType("int64")
    rows = graph.gfql(
        "CALL graphistry.graphblas.single_source_shortest_path_length({params: {source: 'a'}}) "
        "YIELD nodeId, single_source_shortest_path_length "
        "RETURN nodeId, single_source_shortest_path_length"
    )
    assert rows._nodes is not None
    assert rows._nodes.set_index("nodeId")["single_source_shortest_path_length"].to_dict() == expected()
    written = graph.gfql("CALL graphistry.graphblas.single_source_shortest_path_length.write({params: {source: 'a'}})")
    assert written._nodes is not None
    assert written._nodes["single_source_shortest_path_length"].dtype == "int64"

    with pytest.raises(ValueError, match="requires params.source"):
        graph.compute_graphblas("single_source_shortest_path_length")
    with pytest.raises(ValueError, match="params.cutoff >= 0"):
        graph.compute_graphblas("single_source_shortest_path_length", params={"source": "a", "cutoff": -1})
    with pytest.raises(ValueError, match="does not accept weights"):
        graph.compute_graphblas("single_source_shortest_path_length", weights=[1.0] * len(edges), params={"source": "a"})


def test_graphblas_single_target_shortest_path_length_matches_networkx_and_cypher_schema():
    pytest.importorskip("graphblas")
    pytest.importorskip("graphblas_algorithms")
    nx = pytest.importorskip("networkx")
    import graphistry
    from graphistry.compute.gfql.ir.types import ScalarType
    from graphistry.compute.gfql.schema_effects import (
        schema_effect_for_call,
        schema_effect_for_procedure_output,
    )

    edges = pd.DataFrame({"src": ["a", "b"], "dst": ["b", "c"]})
    nodes = pd.DataFrame({"id": ["a", "b", "c", "isolated"]})
    graph = graphistry.edges(edges, "src", "dst").nodes(nodes, "id")
    reference = nx.DiGraph()
    reference.add_nodes_from(nodes["id"])
    reference.add_edges_from(edges.itertuples(index=False, name=None))

    def expected(cutoff=None):
        lengths = nx.single_target_shortest_path_length(reference, "c", cutoff=cutoff)
        return {node: lengths.get(node, -1) for node in nodes["id"]}

    algorithm = "single_target_shortest_path_length"
    result = graph.compute_graphblas(algorithm, params={"target": "c"})
    actual = result._nodes.set_index("id")[algorithm]
    assert actual.dtype == "int64"
    assert actual.to_dict() == expected()
    cutoff_result = graph.compute_graphblas(algorithm, params={"target": "c", "cutoff": 1})
    assert cutoff_result._nodes.set_index("id")[algorithm].to_dict() == expected(1)

    effect = schema_effect_for_call("compute_graphblas", {"alg": algorithm})
    assert effect is not None
    assert effect.adds_node_properties[algorithm] == ScalarType("int64")
    procedure_effect = schema_effect_for_procedure_output(
        backend="graphblas", algorithm=algorithm, row_kind="node", value_columns=[algorithm]
    )
    assert procedure_effect is not None
    assert procedure_effect.adds_node_properties[algorithm] == ScalarType("int64")
    rows = graph.gfql(
        "CALL graphistry.graphblas.single_target_shortest_path_length({params: {target: 'c'}}) "
        "YIELD nodeId, single_target_shortest_path_length "
        "RETURN nodeId, single_target_shortest_path_length"
    )
    assert rows._nodes is not None
    assert rows._nodes.set_index("nodeId")[algorithm].to_dict() == expected()
    written = graph.gfql("CALL graphistry.graphblas.single_target_shortest_path_length.write({params: {target: 'c'}})")
    assert written._nodes is not None
    assert written._nodes[algorithm].dtype == "int64"

    with pytest.raises(ValueError, match="requires params.target"):
        graph.compute_graphblas(algorithm)
    with pytest.raises(ValueError, match="params.cutoff >= 0"):
        graph.compute_graphblas(algorithm, params={"target": "c", "cutoff": -1})
    with pytest.raises(ValueError, match="does not accept weights"):
        graph.compute_graphblas(algorithm, weights=[1.0] * len(edges), params={"target": "c"})


def test_graphblas_single_source_bellman_ford_path_length_matches_networkx_and_cypher_schema():
    pytest.importorskip("graphblas")
    pytest.importorskip("graphblas_algorithms")
    nx = pytest.importorskip("networkx")
    import graphistry
    from graphistry.compute.gfql.ir.types import ScalarType
    from graphistry.compute.gfql.schema_effects import (
        schema_effect_for_call,
        schema_effect_for_procedure_output,
    )

    edges = pd.DataFrame({"src": ["a", "a", "b"], "dst": ["b", "c", "c"], "weight": [2.0, 5.0, -4.0]})
    nodes = pd.DataFrame({"id": ["a", "b", "c", "isolated"]})
    graph = graphistry.edges(edges, "src", "dst").nodes(nodes, "id")
    reference = nx.DiGraph()
    reference.add_nodes_from(nodes["id"])
    reference.add_weighted_edges_from(edges[["src", "dst", "weight"]].itertuples(index=False, name=None))
    algorithm = "single_source_bellman_ford_path_length"
    expected_map = nx.single_source_bellman_ford_path_length(reference, "a", weight="weight")
    expected = {node: expected_map.get(node, np.inf) for node in nodes["id"]}

    result = graph.compute_graphblas(algorithm, weights="weight", params={"source": "a"})
    actual = result._nodes.set_index("id")[algorithm]
    assert actual.dtype == "float64"
    for node, distance in expected.items():
        assert actual[node] == distance

    effect = schema_effect_for_call("compute_graphblas", {"alg": algorithm})
    assert effect is not None
    assert effect.adds_node_properties[algorithm] == ScalarType("float64")
    procedure_effect = schema_effect_for_procedure_output(
        backend="graphblas", algorithm=algorithm, row_kind="node", value_columns=[algorithm]
    )
    assert procedure_effect is not None
    assert procedure_effect.adds_node_properties[algorithm] == ScalarType("float64")
    rows = graph.gfql(
        "CALL graphistry.graphblas.single_source_bellman_ford_path_length("
        "{weights: 'weight', params: {source: 'a'}}) "
        "YIELD nodeId, single_source_bellman_ford_path_length "
        "RETURN nodeId, single_source_bellman_ford_path_length"
    )
    assert rows._nodes is not None
    assert rows._nodes.set_index("nodeId")[algorithm].to_dict() == expected
    written = graph.gfql(
        "CALL graphistry.graphblas.single_source_bellman_ford_path_length.write({weights: 'weight', params: {source: 'a'}})"
    )
    assert written._nodes is not None
    assert written._nodes[algorithm].dtype == "float64"

    with pytest.raises(ValueError, match="requires params.source"):
        graph.compute_graphblas(algorithm, weights="weight")
    with pytest.raises(ValueError, match="finite numeric cutoff"):
        graph.compute_graphblas(algorithm, weights="weight", params={"source": "a", "cutoff": np.nan})


def test_graphblas_bellman_ford_path_and_length_and_negative_edge_cycle_match_networkx():
    pytest.importorskip("graphblas")
    pytest.importorskip("graphblas_algorithms")
    nx = pytest.importorskip("networkx")
    import graphistry
    from graphistry.compute.gfql.ir.types import ScalarType
    from graphistry.compute.gfql.schema_effects import (
        schema_effect_for_call,
        schema_effect_for_procedure_output,
    )

    edges = pd.DataFrame({"src": ["a", "a", "b"], "dst": ["b", "c", "c"], "weight": [2.0, 5.0, -4.0]})
    nodes = pd.DataFrame({"id": ["a", "b", "c", "isolated"]})
    graph = graphistry.edges(edges, "src", "dst").nodes(nodes, "id")
    reference = nx.DiGraph()
    reference.add_nodes_from(nodes["id"])
    reference.add_weighted_edges_from(edges[["src", "dst", "weight"]].itertuples(index=False, name=None))

    path = nx.bellman_ford_path(reference, "a", "c", weight="weight")
    positions = graph.compute_graphblas(
        "bellman_ford_path", weights="weight", params={"source": "a", "target": "c"}
    )._nodes.set_index("id")["bellman_ford_path"]
    assert positions.dtype == "int64"
    assert positions.to_dict() == {"a": 0, "b": 1, "c": 2, "isolated": -1}
    assert path == ["a", "b", "c"]
    path_effect = schema_effect_for_call("compute_graphblas", {"alg": "bellman_ford_path"})
    assert path_effect is not None
    assert path_effect.adds_node_properties["bellman_ford_path"] == ScalarType("int64")
    path_procedure_effect = schema_effect_for_procedure_output(
        backend="graphblas",
        algorithm="bellman_ford_path",
        row_kind="node",
        value_columns=["bellman_ford_path"],
    )
    assert path_procedure_effect is not None
    assert path_procedure_effect.adds_node_properties["bellman_ford_path"] == ScalarType("int64")
    path_rows = graph.gfql(
        "CALL graphistry.graphblas.bellman_ford_path({weights: 'weight', "
        "params: {source: 'a', target: 'c'}}) YIELD nodeId, bellman_ford_path "
        "RETURN nodeId, bellman_ford_path"
    )
    assert path_rows._nodes is not None
    assert path_rows._nodes.set_index("nodeId")["bellman_ford_path"].to_dict() == positions.to_dict()
    path_written = graph.gfql(
        "CALL graphistry.graphblas.bellman_ford_path.write({weights: 'weight', params: {source: 'a', target: 'c'}})"
    )
    assert path_written._nodes is not None
    assert path_written._nodes.set_index("id")["bellman_ford_path"].to_dict() == positions.to_dict()

    algorithm = "bellman_ford_path_length"
    length = graph.compute_graphblas(algorithm, weights="weight", params={"source": "a", "target": "c"})
    assert float(length._nodes.loc[0, algorithm]) == nx.bellman_ford_path_length(reference, "a", "c", weight="weight")
    effect = schema_effect_for_call("compute_graphblas", {"alg": algorithm})
    assert effect is not None
    assert effect.adds_node_properties[algorithm] == ScalarType("float64")
    procedure_effect = schema_effect_for_procedure_output(
        backend="graphblas", algorithm=algorithm, row_kind="node", value_columns=[algorithm]
    )
    assert procedure_effect is not None
    assert procedure_effect.adds_node_properties[algorithm] == ScalarType("float64")
    rows = graph.gfql(
        "CALL graphistry.graphblas.bellman_ford_path_length({weights: 'weight', "
        "params: {source: 'a', target: 'c'}}) YIELD bellman_ford_path_length "
        "RETURN bellman_ford_path_length"
    )
    assert rows._nodes is not None
    assert float(rows._nodes.loc[0, algorithm]) == -2.0
    written = graph.gfql(
        "CALL graphistry.graphblas.bellman_ford_path_length.write({weights: 'weight', params: {source: 'a', target: 'c'}})"
    )
    assert written._nodes is not None
    assert float(written._nodes.loc[0, algorithm]) == -2.0

    cycle_edges = pd.concat(
        [edges, pd.DataFrame({"src": ["c"], "dst": ["b"], "weight": [1.0]})],
        ignore_index=True,
    )
    cycle_graph = graphistry.edges(cycle_edges, "src", "dst").nodes(nodes, "id")
    cycle_reference = nx.DiGraph(reference)
    cycle_reference.add_edge("c", "b", weight=1.0)
    algorithm = "negative_edge_cycle"
    cycle_result = cycle_graph.compute_graphblas(algorithm, weights="weight")
    assert bool(cycle_result._nodes.loc[0, algorithm])
    assert nx.negative_edge_cycle(cycle_reference, weight="weight")
    cycle_effect = schema_effect_for_call("compute_graphblas", {"alg": algorithm})
    assert cycle_effect is not None
    assert cycle_effect.adds_node_properties[algorithm] == ScalarType("bool")
    cycle_procedure_effect = schema_effect_for_procedure_output(
        backend="graphblas", algorithm=algorithm, row_kind="node", value_columns=[algorithm]
    )
    assert cycle_procedure_effect is not None
    assert cycle_procedure_effect.adds_node_properties[algorithm] == ScalarType("bool")
    cycle_rows = cycle_graph.gfql(
        "CALL graphistry.graphblas.negative_edge_cycle({weights: 'weight'}) "
        "YIELD negative_edge_cycle RETURN negative_edge_cycle"
    )
    assert cycle_rows._nodes is not None
    assert bool(cycle_rows._nodes.loc[0, algorithm])
    cycle_written = cycle_graph.gfql("CALL graphistry.graphblas.negative_edge_cycle.write({weights: 'weight'})")
    assert cycle_written._nodes is not None
    assert bool(cycle_written._nodes.loc[0, algorithm])


def test_graphblas_all_pairs_shortest_path_length_matches_networkx_and_returns_pair_edges():
    pytest.importorskip("graphblas")
    pytest.importorskip("graphblas_algorithms")
    nx = pytest.importorskip("networkx")
    import graphistry
    from graphistry.compute.gfql.ir.types import ScalarType
    from graphistry.compute.gfql.schema_effects import (
        schema_effect_for_call,
        schema_effect_for_procedure_output,
    )

    edges = pd.DataFrame({"src": ["a", "b"], "dst": ["b", "c"]})
    nodes = pd.DataFrame({"id": ["a", "b", "c", "isolated"]})
    graph = graphistry.edges(edges, "src", "dst").nodes(nodes, "id")
    reference = nx.DiGraph()
    reference.add_nodes_from(nodes["id"])
    reference.add_edges_from(edges.itertuples(index=False, name=None))
    algorithm = "all_pairs_shortest_path_length"
    expected = {
        (source, destination): nx.single_source_shortest_path_length(reference, source).get(destination, -1)
        for source in nodes["id"]
        for destination in nodes["id"]
    }

    result = graph.compute_graphblas(algorithm)
    actual = result._edges.set_index(["src", "dst"])[algorithm]
    assert actual.dtype == "int64"
    assert actual.to_dict() == expected
    effect = schema_effect_for_call("compute_graphblas", {"alg": algorithm})
    assert effect is not None
    assert effect.adds_edge_properties[algorithm] == ScalarType("int64")
    procedure_effect = schema_effect_for_procedure_output(
        backend="graphblas", algorithm=algorithm, row_kind="edge", value_columns=[algorithm]
    )
    assert procedure_effect is not None
    assert procedure_effect.adds_edge_properties[algorithm] == ScalarType("int64")
    rows = graph.gfql(
        "CALL graphistry.graphblas.all_pairs_shortest_path_length() "
        "YIELD source, destination, all_pairs_shortest_path_length "
        "RETURN source, destination, all_pairs_shortest_path_length"
    )
    assert rows._nodes is not None
    assert rows._nodes.set_index(["source", "destination"])[algorithm].to_dict() == expected
    written = graph.gfql("CALL graphistry.graphblas.all_pairs_shortest_path_length.write()")
    assert written._edges is not None
    assert written._edges.set_index(["src", "dst"])[algorithm].to_dict() == expected

    cutoff_result = graph.compute_graphblas(algorithm, params={"cutoff": 1})
    cutoff_expected = {
        (source, destination): nx.single_source_shortest_path_length(reference, source, cutoff=1).get(destination, -1)
        for source in nodes["id"]
        for destination in nodes["id"]
    }
    assert cutoff_result._edges.set_index(["src", "dst"])[algorithm].to_dict() == cutoff_expected
    with pytest.raises(ValueError, match="does not accept weights"):
        graph.compute_graphblas(algorithm, weights=[1.0] * len(edges))


def test_graphblas_all_pairs_bellman_ford_path_length_matches_networkx_and_cypher():
    pytest.importorskip("graphblas")
    pytest.importorskip("graphblas_algorithms")
    nx = pytest.importorskip("networkx")
    import graphistry
    from graphistry.compute.gfql.ir.types import ScalarType
    from graphistry.compute.gfql.schema_effects import (
        schema_effect_for_call,
        schema_effect_for_procedure_output,
    )

    edges = pd.DataFrame({"src": ["a", "a", "b", "c"], "dst": ["b", "c", "c", "d"]})
    nodes = pd.DataFrame({"id": ["a", "b", "c", "d", "isolated"]})
    weights = [2.0, 5.0, -1.0, 2.0]
    graph = graphistry.edges(edges, "src", "dst").nodes(nodes, "id")
    reference = nx.DiGraph()
    reference.add_nodes_from(nodes["id"])
    reference.add_weighted_edges_from(
        (source, destination, weight)
        for (source, destination), weight in zip(edges.itertuples(index=False, name=None), weights, strict=True)
    )
    algorithm = "all_pairs_bellman_ford_path_length"

    result = graph.compute_graphblas(algorithm, directed=True, weights=weights)
    assert result._edges is not None
    distances = result._edges.set_index(["src", "dst"])[algorithm]
    expected = {
        (source, destination): row.get(destination, np.inf)
        for source, row in nx.all_pairs_bellman_ford_path_length(reference)
        for destination in nodes["id"]
    }
    assert len(distances) == len(nodes) ** 2
    for pair, distance in expected.items():
        assert distances.loc[pair] == pytest.approx(distance)
    assert distances.dtype == "float64"
    with pytest.raises(ValueError, match="finite numbers"):
        graph.compute_graphblas(algorithm, directed=True, weights=[2.0, np.inf, -1.0, 2.0])

    effect = schema_effect_for_call("compute_graphblas", {"alg": algorithm})
    assert effect is not None
    assert effect.adds_edge_properties[algorithm] == ScalarType("float64")
    procedure_effect = schema_effect_for_procedure_output(
        backend="graphblas", algorithm=algorithm, row_kind="edge", value_columns=[algorithm]
    )
    assert procedure_effect is not None
    assert procedure_effect.adds_edge_properties == effect.adds_edge_properties

    rows = graph.gfql(
        "CALL graphistry.graphblas.all_pairs_bellman_ford_path_length() "
        "YIELD source, destination, all_pairs_bellman_ford_path_length "
        "RETURN source, destination, all_pairs_bellman_ford_path_length"
    )
    assert rows._nodes is not None
    assert len(rows._nodes) == len(nodes) ** 2
    written = graph.gfql("CALL graphistry.graphblas.all_pairs_bellman_ford_path_length.write()")
    assert written._edges is not None
    assert len(written._edges) == len(nodes) ** 2


def test_graphblas_floyd_warshall_matches_networkx_and_returns_weighted_pair_edges():
    pytest.importorskip("graphblas")
    pytest.importorskip("graphblas_algorithms")
    nx = pytest.importorskip("networkx")
    import graphistry
    from graphistry.compute.gfql.ir.types import ScalarType
    from graphistry.compute.gfql.schema_effects import (
        schema_effect_for_call,
        schema_effect_for_procedure_output,
    )

    edges = pd.DataFrame({"src": ["a", "a", "b"], "dst": ["b", "c", "c"], "weight": [2.0, 5.0, 1.0]})
    nodes = pd.DataFrame({"id": ["a", "b", "c", "isolated"]})
    graph = graphistry.edges(edges, "src", "dst").nodes(nodes, "id")
    reference = nx.DiGraph()
    reference.add_nodes_from(nodes["id"])
    reference.add_weighted_edges_from(edges[["src", "dst", "weight"]].itertuples(index=False, name=None))
    algorithm = "floyd_warshall"
    expected_distances = nx.floyd_warshall(reference, weight="weight")
    expected = {
        (source, destination): expected_distances[source][destination] for source in nodes["id"] for destination in nodes["id"]
    }

    result = graph.compute_graphblas(algorithm, weights="weight")
    actual = result._edges.set_index(["src", "dst"])[algorithm]
    assert actual.dtype == "float64"
    assert actual.to_dict() == expected
    effect = schema_effect_for_call("compute_graphblas", {"alg": algorithm})
    assert effect is not None
    assert effect.adds_edge_properties[algorithm] == ScalarType("float64")
    procedure_effect = schema_effect_for_procedure_output(
        backend="graphblas", algorithm=algorithm, row_kind="edge", value_columns=[algorithm]
    )
    assert procedure_effect is not None
    assert procedure_effect.adds_edge_properties[algorithm] == ScalarType("float64")
    rows = graph.gfql(
        "CALL graphistry.graphblas.floyd_warshall({weights: 'weight'}) "
        "YIELD source, destination, floyd_warshall RETURN source, destination, floyd_warshall"
    )
    assert rows._nodes is not None
    assert rows._nodes.set_index(["source", "destination"])[algorithm].to_dict() == expected
    written = graph.gfql("CALL graphistry.graphblas.floyd_warshall.write({weights: 'weight'})")
    assert written._edges is not None
    assert written._edges.set_index(["src", "dst"])[algorithm].to_dict() == expected

    negative_edges = edges.copy()
    negative_edges.loc[0, "weight"] = -1.0
    negative_graph = graphistry.edges(negative_edges, "src", "dst").nodes(nodes, "id")
    with pytest.raises(ValueError, match="non-negative"):
        negative_graph.compute_graphblas(algorithm, weights="weight")


def test_graphblas_floyd_warshall_predecessors_and_distances_match_networkx():
    pytest.importorskip("graphblas")
    pytest.importorskip("graphblas_algorithms")
    nx = pytest.importorskip("networkx")
    import graphistry
    from graphistry.compute.gfql.ir.types import ScalarType
    from graphistry.compute.gfql.schema_effects import (
        schema_effect_for_call,
        schema_effect_for_procedure_output,
    )

    edges = pd.DataFrame({"src": ["a", "b"], "dst": ["b", "c"], "weight": [2.0, 1.0]})
    nodes = pd.DataFrame({"id": ["a", "b", "c", "isolated"]})
    graph = graphistry.edges(edges, "src", "dst").nodes(nodes, "id")
    reference = nx.DiGraph()
    reference.add_nodes_from(nodes["id"])
    reference.add_weighted_edges_from(edges[["src", "dst", "weight"]].itertuples(index=False, name=None))
    predecessors, distances = nx.floyd_warshall_predecessor_and_distance(reference, weight="weight")
    algorithm = "floyd_warshall_predecessor_and_distance"
    result = graph.compute_graphblas(algorithm, weights="weight")
    assert result._edges is not None
    assert result._edges["predecessor_index"].dtype == "int64"
    assert result._edges["distance"].dtype == "float64"
    actual = result._edges.set_index(["src", "dst"])
    dense_index = {node: index for index, node in enumerate(nodes["id"])}
    for source in nodes["id"]:
        for destination in nodes["id"]:
            row = actual.loc[(source, destination)]
            expected_predecessor = predecessors.get(source, {}).get(destination)
            assert int(row["predecessor_index"]) == (-1 if expected_predecessor is None else dense_index[expected_predecessor])
            assert float(row["distance"]) == distances[source][destination]

    effect = schema_effect_for_call("compute_graphblas", {"alg": algorithm})
    assert effect is not None
    assert effect.adds_edge_properties["predecessor_index"] == ScalarType("int64")
    assert effect.adds_edge_properties["distance"] == ScalarType("float64")
    procedure_effect = schema_effect_for_procedure_output(
        backend="graphblas",
        algorithm=algorithm,
        row_kind="edge",
        value_columns=["predecessor_index", "distance"],
    )
    assert procedure_effect is not None
    assert procedure_effect.adds_edge_properties == effect.adds_edge_properties
    rows = graph.gfql(
        "CALL graphistry.graphblas.floyd_warshall_predecessor_and_distance({weights: 'weight'}) "
        "YIELD source, destination, predecessor_index, distance "
        "RETURN source, destination, predecessor_index, distance"
    )
    assert rows._nodes is not None
    assert rows._nodes[["predecessor_index", "distance"]].equals(result._edges[["predecessor_index", "distance"]])
    written = graph.gfql("CALL graphistry.graphblas.floyd_warshall_predecessor_and_distance.write({weights: 'weight'})")
    assert written._edges is not None
    assert written._edges[["predecessor_index", "distance"]].equals(result._edges[["predecessor_index", "distance"]])
    with pytest.raises(ValueError, match="multiple columns"):
        graph.compute_graphblas(algorithm, weights="weight", out_col="distance")


def test_graphblas_lowest_common_ancestor_marks_node_and_matches_networkx():
    pytest.importorskip("graphblas")
    pytest.importorskip("graphblas_algorithms")
    nx = pytest.importorskip("networkx")
    import graphistry
    from graphistry.compute.gfql.ir.types import ScalarType
    from graphistry.compute.gfql.schema_effects import (
        schema_effect_for_call,
        schema_effect_for_procedure_output,
    )

    edges = pd.DataFrame({"src": ["a", "a", "b", "c"], "dst": ["b", "c", "d", "d"]})
    nodes = pd.DataFrame({"id": ["a", "b", "c", "d", "isolated"]})
    graph = graphistry.edges(edges, "src", "dst").nodes(nodes, "id")
    reference = nx.DiGraph()
    reference.add_nodes_from(nodes["id"])
    reference.add_edges_from(edges.itertuples(index=False, name=None))
    algorithm = "lowest_common_ancestor"
    expected_lca = nx.lowest_common_ancestor(reference, "b", "c")
    result = graph.compute_graphblas(algorithm, params={"node1": "b", "node2": "c"})
    actual = result._nodes.set_index("id")[algorithm]
    assert actual.dtype == "bool"
    assert actual.to_dict() == {node: node == expected_lca for node in nodes["id"]}

    no_common = graph.compute_graphblas(algorithm, params={"node1": "b", "node2": "isolated"})
    assert not no_common._nodes[algorithm].any()
    defaulted = graph.compute_graphblas(algorithm, params={"node1": "b", "node2": "isolated", "default": "isolated"})
    assert defaulted._nodes.set_index("id").loc["isolated", algorithm]

    effect = schema_effect_for_call("compute_graphblas", {"alg": algorithm})
    assert effect is not None
    assert effect.adds_node_properties[algorithm] == ScalarType("bool")
    procedure_effect = schema_effect_for_procedure_output(
        backend="graphblas", algorithm=algorithm, row_kind="node", value_columns=[algorithm]
    )
    assert procedure_effect is not None
    assert procedure_effect.adds_node_properties[algorithm] == ScalarType("bool")
    rows = graph.gfql(
        "CALL graphistry.graphblas.lowest_common_ancestor({params: {node1: 'b', node2: 'c'}}) "
        "YIELD nodeId, lowest_common_ancestor RETURN nodeId, lowest_common_ancestor"
    )
    assert rows._nodes is not None
    assert rows._nodes.set_index("nodeId")[algorithm].to_dict() == actual.to_dict()
    written = graph.gfql("CALL graphistry.graphblas.lowest_common_ancestor.write({params: {node1: 'b', node2: 'c'}})")
    assert written._nodes is not None
    assert written._nodes.set_index("id")[algorithm].to_dict() == actual.to_dict()
    with pytest.raises(ValueError, match="directed=True"):
        graph.compute_graphblas(algorithm, directed=False, params={"node1": "b", "node2": "c"})


@pytest.mark.parametrize("algorithm", ["complement", "reverse"])
def test_graphblas_graph_transforms_match_networkx_and_cypher_write(algorithm):
    pytest.importorskip("graphblas")
    pytest.importorskip("graphblas_algorithms")
    nx = pytest.importorskip("networkx")
    import graphistry

    edges = pd.DataFrame({"src": ["a", "b"], "dst": ["b", "c"]})
    nodes = pd.DataFrame({"id": ["a", "b", "c", "isolated"]})
    graph = graphistry.edges(edges, "src", "dst").nodes(nodes, "id")
    reference = nx.DiGraph()
    reference.add_nodes_from(nodes["id"])
    reference.add_edges_from(edges.itertuples(index=False, name=None))
    expected_graph = nx.complement(reference) if algorithm == "complement" else reference.reverse(copy=True)

    result = graph.compute_graphblas(algorithm, directed=True)
    actual_edges = set(result._edges[["src", "dst"]].itertuples(index=False, name=None))
    expected_edges = set(expected_graph.edges())
    assert actual_edges == expected_edges
    assert set(result._nodes["id"]) == set(nodes["id"])

    written = graph.gfql(f"CALL graphistry.graphblas.{algorithm}.write()")
    assert written._edges is not None
    assert set(written._edges[["src", "dst"]].itertuples(index=False, name=None)) == expected_edges
    assert set(written._nodes["id"]) == set(nodes["id"])
    with pytest.raises(ValueError, match="does not accept out_col"):
        graph.compute_graphblas(algorithm, directed=True, out_col="result")
    with pytest.raises(ValueError, match="does not accept weights"):
        graph.compute_graphblas(algorithm, directed=True, weights=[1.0] * len(edges))


def test_graphblas_number_of_isolates_matches_networkx_and_cypher_schema():
    pytest.importorskip("graphblas")
    pytest.importorskip("graphblas_algorithms")
    nx = pytest.importorskip("networkx")
    import graphistry
    from graphistry.compute.gfql.ir.types import ScalarType
    from graphistry.compute.gfql.schema_effects import (
        schema_effect_for_call,
        schema_effect_for_procedure_output,
    )

    edges = pd.DataFrame({"src": ["a", "b"], "dst": ["b", "c"]})
    nodes = pd.DataFrame({"id": ["a", "b", "c", "isolated-1", "isolated-2"]})
    graph = graphistry.edges(edges, "src", "dst").nodes(nodes, "id")
    reference = nx.Graph()
    reference.add_nodes_from(nodes["id"])
    reference.add_edges_from(edges.itertuples(index=False, name=None))
    expected = nx.number_of_isolates(reference)

    result = graph.compute_graphblas("number_of_isolates")
    assert int(result._nodes.loc[0, "number_of_isolates"]) == expected == 2
    assert result._nodes["number_of_isolates"].dtype == "int64"
    effect = schema_effect_for_call("compute_graphblas", {"alg": "number_of_isolates"})
    assert effect is not None
    assert effect.adds_node_properties["number_of_isolates"] == ScalarType("int64")
    procedure_effect = schema_effect_for_procedure_output(
        backend="graphblas",
        algorithm="number_of_isolates",
        row_kind="node",
        value_columns=["number_of_isolates"],
    )
    assert procedure_effect is not None
    assert procedure_effect.adds_node_properties["number_of_isolates"] == ScalarType("int64")
    rows = graph.gfql(
        "CALL graphistry.graphblas.number_of_isolates() YIELD nodeId, number_of_isolates RETURN nodeId, number_of_isolates"
    )
    assert rows._nodes is not None
    assert int(rows._nodes.loc[0, "number_of_isolates"]) == expected
    written = graph.gfql("CALL graphistry.graphblas.number_of_isolates.write()")
    assert written._nodes is not None
    assert int(written._nodes.loc[0, "number_of_isolates"]) == expected


@pytest.mark.parametrize("algorithm", ["inter_community_edges", "intra_community_edges"])
def test_graphblas_community_edge_metrics_match_networkx_and_cypher(algorithm):
    pytest.importorskip("graphblas")
    pytest.importorskip("graphblas_algorithms")
    nx = pytest.importorskip("networkx")
    import graphistry

    edges = pd.DataFrame({"src": ["a", "b", "c"], "dst": ["b", "c", "d"]})
    nodes = pd.DataFrame({"id": ["a", "b", "c", "d", "isolated"]})
    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    partition = [{"a", "b"}, {"c", "d"}, {"isolated"}]
    reference = nx.Graph()
    reference.add_nodes_from(nodes["id"])
    reference.add_edges_from(edges.itertuples(index=False, name=None))
    community_by_node = {
        node: community_index
        for community_index, community in enumerate(partition)
        for node in community
    }
    inter_edges = sum(
        community_by_node[source] != community_by_node[target]
        for source, target in reference.edges
    )
    expected = (
        inter_edges
        if algorithm == "inter_community_edges"
        else reference.number_of_edges() - inter_edges
    )

    result = graph.compute_graphblas(algorithm, directed=False, params={"partition": partition})
    assert int(result._nodes.loc[0, algorithm]) == expected
    assert result._nodes[algorithm].dtype == "int64"

    query = (
        f"CALL graphistry.graphblas.{algorithm}({{params: "
        "{partition: [['a', 'b'], ['c', 'd'], ['isolated']]}}) "
        f"YIELD nodeId, {algorithm} RETURN nodeId, {algorithm}"
    )
    cypher = graph.gfql(query)
    assert cypher._nodes is not None
    assert int(cypher._nodes.loc[0, algorithm]) == expected
    with pytest.raises(ValueError, match="unknown node IDs"):
        graph.compute_graphblas(algorithm, directed=False, params={"partition": [{"unknown"}]})
    with pytest.raises(ValueError, match="must be disjoint"):
        graph.compute_graphblas(algorithm, directed=False, params={"partition": [{"a", "b"}, {"b", "c", "d", "isolated"}]})


def test_graphblas_is_isolate_matches_networkx_and_cypher_schema():
    pytest.importorskip("graphblas")
    pytest.importorskip("graphblas_algorithms")
    nx = pytest.importorskip("networkx")
    import graphistry
    from graphistry.compute.gfql.ir.types import ScalarType
    from graphistry.compute.gfql.schema_effects import (
        schema_effect_for_call,
        schema_effect_for_procedure_output,
    )

    edges = pd.DataFrame({"src": ["a", "b"], "dst": ["b", "c"]})
    nodes = pd.DataFrame({"id": ["a", "b", "c", "isolated"]})
    graph = graphistry.edges(edges, "src", "dst").nodes(nodes, "id")
    reference = nx.Graph()
    reference.add_nodes_from(nodes["id"])
    reference.add_edges_from(edges.itertuples(index=False, name=None))

    for node in nodes["id"]:
        result = graph.compute_graphblas("is_isolate", params={"n": node})
        expected = nx.is_isolate(reference, node)
        assert bool(result._nodes.loc[0, "is_isolate"]) is expected
    assert bool(graph.compute_graphblas("is_isolate", params={"n": "isolated"})._nodes.loc[0, "is_isolate"])
    assert not bool(graph.compute_graphblas("is_isolate", params={"n": "a"})._nodes.loc[0, "is_isolate"])

    effect = schema_effect_for_call("compute_graphblas", {"alg": "is_isolate"})
    assert effect is not None
    assert effect.adds_node_properties["is_isolate"] == ScalarType("bool")
    procedure_effect = schema_effect_for_procedure_output(
        backend="graphblas",
        algorithm="is_isolate",
        row_kind="node",
        value_columns=["is_isolate"],
    )
    assert procedure_effect is not None
    assert procedure_effect.adds_node_properties["is_isolate"] == ScalarType("bool")
    rows = graph.gfql(
        "CALL graphistry.graphblas.is_isolate({params: {n: 'isolated'}}) YIELD nodeId, is_isolate RETURN nodeId, is_isolate"
    )
    assert rows._nodes is not None
    assert bool(rows._nodes.loc[0, "is_isolate"])
    written = graph.gfql("CALL graphistry.graphblas.is_isolate.write({params: {n: 'isolated'}})")
    assert written._nodes is not None
    assert bool(written._nodes.loc[0, "is_isolate"])


def test_graphblas_isolates_marks_original_nodes_and_cypher_schema():
    pytest.importorskip("graphblas")
    pytest.importorskip("graphblas_algorithms")
    nx = pytest.importorskip("networkx")
    import graphistry
    from graphistry.compute.gfql.ir.types import ScalarType
    from graphistry.compute.gfql.schema_effects import schema_effect_for_call

    edges = pd.DataFrame({"src": ["a", "b"], "dst": ["b", "c"]})
    nodes = pd.DataFrame({"id": ["a", "b", "c", "isolated"]})
    graph = graphistry.edges(edges, "src", "dst").nodes(nodes, "id")
    reference = nx.DiGraph()
    reference.add_nodes_from(nodes["id"])
    reference.add_edges_from(edges.itertuples(index=False, name=None))
    expected_isolates = set(nx.isolates(reference))
    expected = {node: node in expected_isolates for node in nodes["id"]}

    result = graph.compute_graphblas("isolates", directed=True)
    actual = result._nodes.set_index("id")["isolates"].to_dict()
    assert actual == expected
    assert result._nodes["isolates"].dtype == "bool"
    effect = schema_effect_for_call("compute_graphblas", {"alg": "isolates"})
    assert effect is not None
    assert effect.adds_node_properties["isolates"] == ScalarType("bool")
    rows = graph.gfql("CALL graphistry.graphblas.isolates() YIELD nodeId, isolates RETURN nodeId, isolates")
    assert rows._nodes is not None
    assert rows._nodes.set_index("nodeId")["isolates"].to_dict() == expected
    written = graph.gfql("CALL graphistry.graphblas.isolates.write()")
    assert written._nodes is not None
    assert written._nodes.set_index("id")["isolates"].to_dict() == expected


@pytest.mark.parametrize(
    ("algorithm", "source", "reference_fn"),
    [("ancestors", "c", "ancestors"), ("descendants", "a", "descendants")],
)
def test_graphblas_ancestors_descendants_match_networkx_and_cypher(algorithm, source, reference_fn):
    pytest.importorskip("graphblas")
    pytest.importorskip("graphblas_algorithms")
    nx = pytest.importorskip("networkx")
    import graphistry
    from graphistry.compute.gfql.ir.types import ScalarType
    from graphistry.compute.gfql.schema_effects import schema_effect_for_call

    edges = pd.DataFrame({"src": ["a", "b", "x"], "dst": ["b", "c", "y"]})
    graph = graphistry.edges(edges, "src", "dst").materialize_nodes()
    reference = nx.DiGraph()
    reference.add_edges_from(edges.itertuples(index=False, name=None))
    expected_nodes = getattr(nx, reference_fn)(reference, source)
    expected = {node: node in expected_nodes for node in reference.nodes}
    result = graph.compute_graphblas(algorithm, directed=True, params={"source": source})
    actual = result._nodes.set_index("id")[algorithm].to_dict()
    assert actual == expected
    assert result._nodes[algorithm].dtype == "bool"
    effect = schema_effect_for_call("compute_graphblas", {"alg": algorithm})
    assert effect is not None
    assert effect.adds_node_properties[algorithm] == ScalarType("bool")
    rows = graph.gfql(
        f"CALL graphistry.graphblas.{algorithm}({{params: {{source: '{source}'}}}}) "
        f"YIELD nodeId, {algorithm} RETURN nodeId, {algorithm}"
    )
    assert rows._nodes is not None
    assert rows._nodes.set_index("nodeId")[algorithm].to_dict() == expected
    written = graph.gfql(f"CALL graphistry.graphblas.{algorithm}.write({{params: {{source: '{source}'}}}})")
    assert written._nodes is not None
    assert written._nodes.set_index("id")[algorithm].to_dict() == expected


def test_graphblas_is_weakly_connected_matches_networkx_and_cypher_schema():
    pytest.importorskip("graphblas")
    pytest.importorskip("graphblas_algorithms")
    nx = pytest.importorskip("networkx")
    import graphistry
    from graphistry.compute.gfql.ir.types import ScalarType
    from graphistry.compute.gfql.schema_effects import (
        schema_effect_for_call,
        schema_effect_for_procedure_output,
    )

    edges = pd.DataFrame({"src": ["a", "b", "d"], "dst": ["b", "c", "e"]})
    nodes = pd.DataFrame({"id": ["a", "b", "c", "d", "e"]})
    graph = graphistry.edges(edges, "src", "dst").nodes(nodes, "id")
    reference = nx.DiGraph()
    reference.add_nodes_from(nodes["id"])
    reference.add_edges_from(edges.itertuples(index=False, name=None))

    result = graph.compute_graphblas("is_weakly_connected", directed=True)
    expected = nx.is_weakly_connected(reference)
    assert expected is False
    assert bool(result._nodes.loc[0, "is_weakly_connected"]) is expected
    effect = schema_effect_for_call("compute_graphblas", {"alg": "is_weakly_connected"})
    assert effect is not None
    assert effect.adds_node_properties["is_weakly_connected"] == ScalarType("bool")
    procedure_effect = schema_effect_for_procedure_output(
        backend="graphblas",
        algorithm="is_weakly_connected",
        row_kind="node",
        value_columns=["is_weakly_connected"],
    )
    assert procedure_effect is not None
    assert procedure_effect.adds_node_properties["is_weakly_connected"] == ScalarType("bool")
    rows = graph.gfql(
        "CALL graphistry.graphblas.is_weakly_connected() YIELD nodeId, is_weakly_connected RETURN nodeId, is_weakly_connected"
    )
    assert rows._nodes is not None
    assert bool(rows._nodes.loc[0, "is_weakly_connected"]) is expected
    written = graph.gfql("CALL graphistry.graphblas.is_weakly_connected.write()")
    assert written._nodes is not None
    assert bool(written._nodes.loc[0, "is_weakly_connected"]) is expected


def test_graphblas_is_dominating_set_matches_networkx_and_cypher_schema():
    pytest.importorskip("graphblas")
    pytest.importorskip("graphblas_algorithms")
    nx = pytest.importorskip("networkx")
    import graphistry
    from graphistry.compute.gfql.ir.types import ScalarType
    from graphistry.compute.gfql.schema_effects import (
        schema_effect_for_call,
        schema_effect_for_procedure_output,
    )

    edges = pd.DataFrame({"src": ["a", "b", "d", "e"], "dst": ["b", "c", "e", "f"]})
    nodes = pd.DataFrame({"id": ["a", "b", "c", "d", "e", "f"]})
    graph = graphistry.edges(edges, "src", "dst").nodes(nodes, "id")
    reference = nx.Graph()
    reference.add_nodes_from(nodes["id"])
    reference.add_edges_from(edges.itertuples(index=False, name=None))

    for nbunch in (["b", "e"], ["b"]):
        result = graph.compute_graphblas("is_dominating_set", params={"nbunch": nbunch})
        expected = nx.is_dominating_set(reference, nbunch)
        assert bool(result._nodes.loc[0, "is_dominating_set"]) is expected
    assert bool(graph.compute_graphblas("is_dominating_set", params={"nbunch": ["b", "e"]})._nodes.loc[0, "is_dominating_set"])
    with pytest.raises(ValueError, match="requires directed=False"):
        graph.compute_graphblas("is_dominating_set", directed=True, params={"nbunch": ["b", "e"]})
    with pytest.raises(ValueError, match="unknown node IDs"):
        graph.compute_graphblas("is_dominating_set", params={"nbunch": ["missing"]})

    effect = schema_effect_for_call("compute_graphblas", {"alg": "is_dominating_set"})
    assert effect is not None
    assert effect.adds_node_properties["is_dominating_set"] == ScalarType("bool")
    procedure_effect = schema_effect_for_procedure_output(
        backend="graphblas",
        algorithm="is_dominating_set",
        row_kind="node",
        value_columns=["is_dominating_set"],
    )
    assert procedure_effect is not None
    assert procedure_effect.adds_node_properties["is_dominating_set"] == ScalarType("bool")
    rows = graph.gfql(
        "CALL graphistry.graphblas.is_dominating_set({params: {nbunch: ['b', 'e']}}) "
        "YIELD nodeId, is_dominating_set RETURN nodeId, is_dominating_set"
    )
    assert rows._nodes is not None
    assert bool(rows._nodes.loc[0, "is_dominating_set"])
    written = graph.gfql("CALL graphistry.graphblas.is_dominating_set.write({params: {nbunch: ['b', 'e']}})")
    assert written._nodes is not None
    assert bool(written._nodes.loc[0, "is_dominating_set"])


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


def test_graphblas_k_truss_defaults_to_undirected_graph_result():
    pytest.importorskip("graphblas")
    pytest.importorskip("graphblas_algorithms")
    import graphistry

    edges = pd.DataFrame(
        {
            "edge_id": ["ab", "bc", "ca", "cd", "da"],
            "src": ["a", "b", "c", "c", "d"],
            "dst": ["b", "c", "a", "d", "a"],
        }
    )
    graph = graphistry.edges(edges, "src", "dst", "edge_id").materialize_nodes()
    result = graph.compute_graphblas("k_truss", params={"k": 3})
    assert result._edges is not None
    assert set(zip(result._edges["src"], result._edges["dst"])) == {
        ("a", "b"), ("b", "c"), ("c", "a"), ("c", "d"), ("d", "a")
    }
    assert set(result._edges["edge_id"]) == {"ab", "bc", "ca", "cd", "da"}


def test_graphblas_triangle_counts_preserve_polars_node_output():
    pl = pytest.importorskip("polars")
    pytest.importorskip("graphblas")
    import graphistry

    edges = pl.DataFrame({"src": ["a", "b", "c", "a"], "dst": ["b", "c", "a", "b"]})
    graph = graphistry.edges(edges, "src", "dst").materialize_nodes(engine="polars")
    result = graph.compute_graphblas("triangles", directed=False)

    assert isinstance(result._nodes, pl.DataFrame)
    assert isinstance(result._edges, pl.DataFrame)
    assert result._nodes["triangles"].dtype == pl.Int64
    counts = result._nodes.to_pandas().set_index("id")["triangles"].sort_index()
    assert counts.to_dict() == {"a": 1, "b": 1, "c": 1}


@pytest.mark.skipif(not CUDF_LANE, reason="Requires TEST_CUDF=1 on a CUDA host")
def test_graphblas_triangle_counts_preserve_cudf_node_output():
    cudf = pytest.importorskip("cudf")
    pytest.importorskip("graphblas")
    import graphistry

    edges = cudf.DataFrame({"src": ["a", "b", "c", "a"], "dst": ["b", "c", "a", "b"]})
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

    from graphistry.plugins.graphblas import _conversion

    monkeypatch.setattr(plugin, "prepare_dense_graph_input", count_prepare)
    monkeypatch.setattr(_conversion, "prepare_dense_graph_input", count_prepare)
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


def test_graphblas_cypher_rejects_duplicate_weights_locations():
    pytest.importorskip("graphblas")
    from graphistry.compute.exceptions import GFQLValidationError

    graph = _graph()
    with pytest.raises(GFQLValidationError, match="cannot repeat the same algorithm parameter"):
        graph.gfql(
            "CALL graphistry.graphblas.pagerank({weights: 'weight', "
            "params: {weights: [1, 2, 3]}}) YIELD nodeId, pagerank RETURN nodeId, pagerank"
        )


def test_graphblas_api_rejects_duplicate_weights_locations():
    with pytest.raises(ValueError, match="both at top level and in params"):
        _graph().compute_graphblas("pagerank", weights=[1.0, 2.0, 3.0], params={"weights": [3.0, 2.0, 1.0]})


def test_graphblas_algorithm_rejects_non_boolean_direction():
    with pytest.raises(ValueError, match="directed must be a bool"):
        _graph().compute_graphblas("average_clustering", directed=1)


@pytest.mark.parametrize("algorithm", ["clustering", "average_clustering", "transitivity", "is_connected"])
def test_graphblas_undirected_algorithms_have_usable_default(algorithm):
    pytest.importorskip("graphblas")
    pytest.importorskip("graphblas_algorithms")
    result = _graph().compute_graphblas(algorithm)
    assert result._nodes is not None


def test_graphblas_scalar_metric_rejects_synthetic_node_id_output_name():
    pytest.importorskip("graphblas")
    pytest.importorskip("graphblas_algorithms")
    with pytest.raises(ValueError, match="synthetic graph-metric node ID"):
        _graph().compute_graphblas("average_clustering", out_col="__graph_metric__")


def test_graphblas_path_and_s_metric_scalars_match_networkx_and_schema():
    pytest.importorskip("graphblas")
    pytest.importorskip("graphblas_algorithms")
    nx = pytest.importorskip("networkx")
    import graphistry
    from graphistry.compute.gfql.ir.types import ScalarType
    from graphistry.compute.gfql.schema_effects import schema_effect_for_call

    edges = pd.DataFrame({"src": [0, 1, 1, 2], "dst": [1, 2, 0, 3]})
    graph = graphistry.edges(edges, "src", "dst").materialize_nodes()
    reference = nx.Graph()
    reference.add_edges_from(edges.itertuples(index=False, name=None))

    has_path = graph.compute_graphblas("has_path", directed=False, params={"source": 0, "target": 3})
    assert has_path._nodes is not None
    assert bool(has_path._nodes.loc[0, "has_path"])
    has_path_effect = schema_effect_for_call("compute_graphblas", {"alg": "has_path"})
    assert has_path_effect is not None
    assert has_path_effect.adds_node_properties["has_path"] == ScalarType("bool")

    metric = graph.compute_graphblas("s_metric", directed=False)
    assert metric._nodes is not None
    assert float(metric._nodes.loc[0, "s_metric"]) == pytest.approx(nx.s_metric(reference))

    efficiency = graph.compute_graphblas("efficiency", directed=False, params={"u": 0, "v": 3})
    assert efficiency._nodes is not None
    assert float(efficiency._nodes.loc[0, "efficiency"]) == pytest.approx(nx.efficiency(reference, 0, 3))

    rows = graph.gfql(
        "CALL graphistry.graphblas.has_path({directed: false, params: {source: 0, target: 3}}) "
        "YIELD nodeId, has_path RETURN nodeId, has_path"
    )
    assert rows._nodes is not None
    assert bool(rows._nodes.loc[0, "has_path"])
    written = graph.gfql("CALL graphistry.graphblas.s_metric.write({directed: false})")
    assert written._nodes is not None
    assert float(written._nodes.loc[0, "s_metric"]) == pytest.approx(nx.s_metric(reference))
    rows = graph.gfql(
        "CALL graphistry.graphblas.efficiency({directed: false, params: {u: 0, v: 3}}) "
        "YIELD nodeId, efficiency RETURN nodeId, efficiency"
    )
    assert rows._nodes is not None
    assert float(rows._nodes.loc[0, "efficiency"]) == pytest.approx(nx.efficiency(reference, 0, 3))


def test_graphblas_reciprocity_and_mutual_weight_match_networkx_and_cypher():
    pytest.importorskip("graphblas")
    pytest.importorskip("graphblas_algorithms")
    nx = pytest.importorskip("networkx")
    import graphistry
    from graphistry.compute.gfql.ir.types import ScalarType
    from graphistry.compute.gfql.schema_effects import schema_effect_for_call

    edges = pd.DataFrame({"src": ["a", "b", "b"], "dst": ["b", "a", "c"], "weight": [2.0, 3.0, 1.0]})
    graph = graphistry.edges(edges, "src", "dst").materialize_nodes()
    reference = nx.DiGraph()
    reference.add_weighted_edges_from(edges.itertuples(index=False, name=None))

    actual = graph.compute_graphblas("reciprocity", directed=True)._nodes.set_index("id")["reciprocity"]
    expected = {node: nx.reciprocity(reference, nodes=[node])[node] for node in reference}
    assert actual.to_dict() == pytest.approx(expected)
    with pytest.raises(ValueError, match="unsupported GraphBLAS reciprocity parameters"):
        graph.compute_graphblas("reciprocity", directed=True, params={"mask": object()})

    overall = graph.compute_graphblas("overall_reciprocity", directed=True)
    assert float(overall._nodes.loc[0, "overall_reciprocity"]) == pytest.approx(nx.overall_reciprocity(reference))
    mutual = graph.compute_graphblas("mutual_weight", directed=True, weights="weight", params={"u": "a", "v": "b"})
    assert float(mutual._nodes.loc[0, "mutual_weight"]) == pytest.approx(5.0)
    with pytest.raises(ValueError) as missing_mutual_parameter:
        graph.compute_graphblas("mutual_weight", directed=True, weights="weight", params={"v": "b"})
    assert str(missing_mutual_parameter.value) == "GraphBLAS mutual_weight requires params.u and params.v."
    missing_mutual = graph.compute_graphblas(
        "mutual_weight", directed=True, weights="weight", params={"u": "missing", "v": "b"}
    )
    assert float(missing_mutual._nodes.loc[0, "mutual_weight"]) == 0.0

    reciprocity_effect = schema_effect_for_call("compute_graphblas", {"alg": "reciprocity"})
    assert reciprocity_effect is not None
    assert reciprocity_effect.adds_node_properties["reciprocity"] == ScalarType("float64")
    overall_effect = schema_effect_for_call("compute_graphblas", {"alg": "overall_reciprocity"})
    assert overall_effect is not None
    assert overall_effect.adds_node_properties["overall_reciprocity"] == ScalarType("float64")

    rows = graph.gfql("CALL graphistry.graphblas.reciprocity() YIELD nodeId, reciprocity RETURN nodeId, reciprocity")
    assert rows._nodes is not None
    assert rows._nodes.set_index("nodeId")["reciprocity"].to_dict() == pytest.approx(expected)
    written = graph.gfql("CALL graphistry.graphblas.reciprocity.write()")
    assert written._nodes is not None
    assert written._nodes.set_index("id")["reciprocity"].to_dict() == pytest.approx(expected)

    rows = graph.gfql(
        "CALL graphistry.graphblas.overall_reciprocity() YIELD nodeId, overall_reciprocity RETURN nodeId, overall_reciprocity"
    )
    assert rows._nodes is not None
    assert float(rows._nodes.loc[0, "overall_reciprocity"]) == pytest.approx(nx.overall_reciprocity(reference))
    written = graph.gfql("CALL graphistry.graphblas.overall_reciprocity.write()")
    assert written._nodes is not None
    assert float(written._nodes.loc[0, "overall_reciprocity"]) == pytest.approx(nx.overall_reciprocity(reference))
    rows = graph.gfql(
        "CALL graphistry.graphblas.mutual_weight({weights: 'weight', "
        "params: {u: 'a', v: 'b'}}) "
        "YIELD nodeId, mutual_weight RETURN nodeId, mutual_weight"
    )
    assert rows._nodes is not None
    assert float(rows._nodes.loc[0, "mutual_weight"]) == pytest.approx(5.0)
    written = graph.gfql("CALL graphistry.graphblas.mutual_weight.write({weights: 'weight', params: {u: 'a', v: 'b'}})")
    assert written._nodes is not None
    assert float(written._nodes.loc[0, "mutual_weight"]) == pytest.approx(5.0)


def test_graphblas_is_simple_path_maps_node_ids_and_matches_networkx_and_cypher():
    pytest.importorskip("graphblas")
    pytest.importorskip("graphblas_algorithms")
    nx = pytest.importorskip("networkx")
    import graphistry
    from graphistry.compute.gfql.ir.types import ScalarType
    from graphistry.compute.gfql.schema_effects import schema_effect_for_call

    edges = pd.DataFrame({"src": ["a", "b", "c"], "dst": ["b", "c", "a"]})
    graph = graphistry.edges(edges, "src", "dst").materialize_nodes()
    reference = nx.DiGraph()
    reference.add_edges_from(edges.itertuples(index=False, name=None))

    params = {"nodes": ["a", "b", "c"]}
    actual = graph.compute_graphblas("is_simple_path", directed=True, params=params)
    assert bool(actual._nodes.loc[0, "is_simple_path"])
    assert nx.is_simple_path(reference, params["nodes"])
    assert not bool(
        graph.compute_graphblas("is_simple_path", directed=True, params={"nodes": ["a", "b", "a"]})._nodes.loc[
            0, "is_simple_path"
        ]
    )
    assert not bool(
        graph.compute_graphblas("is_simple_path", directed=True, params={"nodes": ["a", "missing"]})._nodes.loc[
            0, "is_simple_path"
        ]
    )
    with pytest.raises(ValueError, match="params.nodes as a list or tuple"):
        graph.compute_graphblas("is_simple_path", directed=True, params={"nodes": "abc"})

    effect = schema_effect_for_call("compute_graphblas", {"alg": "is_simple_path"})
    assert effect is not None
    assert effect.adds_node_properties["is_simple_path"] == ScalarType("bool")

    rows = graph.gfql(
        "CALL graphistry.graphblas.is_simple_path({params: {nodes: ['a', 'b', 'c']}}) "
        "YIELD nodeId, is_simple_path RETURN nodeId, is_simple_path"
    )
    assert rows._nodes is not None
    assert bool(rows._nodes.loc[0, "is_simple_path"])
    written = graph.gfql("CALL graphistry.graphblas.is_simple_path.write({params: {nodes: ['a', 'b', 'c']}})")
    assert written._nodes is not None
    assert bool(written._nodes.loc[0, "is_simple_path"])


def test_graphblas_descendants_at_distance_marks_original_nodes_and_matches_networkx():
    pytest.importorskip("graphblas")
    pytest.importorskip("graphblas_algorithms")
    nx = pytest.importorskip("networkx")
    import graphistry
    from graphistry.compute.gfql.ir.types import ScalarType
    from graphistry.compute.gfql.schema_effects import schema_effect_for_call

    edges = pd.DataFrame({"src": ["a", "a", "b"], "dst": ["b", "d", "c"]})
    graph = graphistry.edges(edges, "src", "dst").materialize_nodes()
    reference = nx.DiGraph()
    reference.add_edges_from(edges.itertuples(index=False, name=None))
    actual = graph.compute_graphblas(
        "descendants_at_distance", directed=True, params={"source": "a", "distance": 2}
    )._nodes.set_index("id")["descendants_at_distance"]
    expected_nodes = nx.descendants_at_distance(reference, "a", 2)
    expected = {node: node in expected_nodes for node in reference.nodes()}
    assert actual.to_dict() == expected
    assert bool(
        graph.compute_graphblas("descendants_at_distance", directed=True, params={"source": "a", "distance": 0})
        ._nodes.set_index("id")
        .loc["a", "descendants_at_distance"]
    )
    with pytest.raises(ValueError, match="params.distance >= 0"):
        graph.compute_graphblas("descendants_at_distance", directed=True, params={"source": "a", "distance": -1})
    with pytest.raises(ValueError, match="does not accept weights"):
        graph.compute_graphblas(
            "descendants_at_distance",
            directed=True,
            weights=[1.0, 1.0, 1.0],
            params={"source": "a", "distance": 2},
        )

    effect = schema_effect_for_call("compute_graphblas", {"alg": "descendants_at_distance"})
    assert effect is not None
    assert effect.adds_node_properties["descendants_at_distance"] == ScalarType("bool")
    rows = graph.gfql(
        "CALL graphistry.graphblas.descendants_at_distance({params: {source: 'a', distance: 2}}) "
        "YIELD nodeId, descendants_at_distance RETURN nodeId, descendants_at_distance"
    )
    assert rows._nodes is not None
    assert rows._nodes.set_index("nodeId")["descendants_at_distance"].to_dict() == expected
    written = graph.gfql("CALL graphistry.graphblas.descendants_at_distance.write({params: {source: 'a', distance: 2}})")
    assert written._nodes is not None
    assert written._nodes.set_index("id")["descendants_at_distance"].to_dict() == expected


def test_graphblas_bfs_layers_matches_networkx_and_cypher_schema():
    pytest.importorskip("graphblas")
    pytest.importorskip("graphblas_algorithms")
    nx = pytest.importorskip("networkx")
    import graphistry
    from graphistry.compute.gfql.ir.types import ScalarType
    from graphistry.compute.gfql.schema_effects import schema_effect_for_call

    edges = pd.DataFrame({"src": ["a", "a", "b", "d"], "dst": ["b", "d", "c", "e"]})
    nodes = pd.DataFrame({"id": ["a", "b", "c", "d", "e", "isolated"]})
    graph = graphistry.edges(edges, "src", "dst").nodes(nodes, "id")
    reference = nx.DiGraph()
    reference.add_nodes_from(nodes["id"])
    reference.add_edges_from(edges.itertuples(index=False, name=None))
    expected = {node: -1 for node in nodes["id"]}
    for layer_index, layer in enumerate(nx.bfs_layers(reference, sources=["a", "d"])):
        for node in layer:
            expected[node] = layer_index

    result = graph.compute_graphblas("bfs_layers", directed=True, params={"sources": ["a", "d"]})
    actual = result._nodes.set_index("id")["bfs_layers"].to_dict()
    assert actual == expected
    assert result._nodes["bfs_layers"].dtype == "int64"
    with pytest.raises(ValueError, match="unknown node IDs"):
        graph.compute_graphblas("bfs_layers", directed=True, params={"sources": ["missing"]})
    source_params = {"sources": ["a", "d"]}
    edge_weights = [1.0] * len(edges)
    with pytest.raises(ValueError, match="does not accept weights"):
        graph.compute_graphblas("bfs_layers", directed=True, weights=edge_weights, params=source_params)

    effect = schema_effect_for_call("compute_graphblas", {"alg": "bfs_layers"})
    assert effect is not None
    assert effect.adds_node_properties["bfs_layers"] == ScalarType("int64")
    rows = graph.gfql(
        "CALL graphistry.graphblas.bfs_layers({params: {sources: ['a', 'd']}}) "
        "YIELD nodeId, bfs_layers RETURN nodeId, bfs_layers"
    )
    assert rows._nodes is not None
    assert rows._nodes.set_index("nodeId")["bfs_layers"].to_dict() == expected
    written = graph.gfql("CALL graphistry.graphblas.bfs_layers.write({params: {sources: ['a', 'd']}})")
    assert written._nodes is not None
    assert written._nodes.set_index("id")["bfs_layers"].to_dict() == expected


def test_graphblas_hits_returns_two_node_scores_with_networkx_and_cypher_parity():
    pytest.importorskip("graphblas")
    pytest.importorskip("graphblas_algorithms")
    nx = pytest.importorskip("networkx")
    import graphistry
    from graphistry.compute.gfql.ir.types import ScalarType
    from graphistry.compute.gfql.schema_effects import (
        schema_effect_for_call,
        schema_effect_for_procedure_output,
    )

    edges = pd.DataFrame({"src": ["a", "a", "b"], "dst": ["b", "c", "c"]})
    nodes = pd.DataFrame({"id": ["a", "b", "c", "isolated"]})
    graph = graphistry.edges(edges, "src", "dst").nodes(nodes, "id")
    reference = nx.DiGraph()
    reference.add_nodes_from(nodes["id"])
    reference.add_edges_from(edges.itertuples(index=False, name=None))
    expected_hubs, expected_authorities = nx.hits(reference, max_iter=1000, tol=1e-12)

    result = graph.compute_graphblas("hits", directed=True)
    scores = result._nodes.set_index("id")
    assert scores["hubs"].to_dict() == pytest.approx(expected_hubs, abs=1e-7)
    assert scores["authorities"].to_dict() == pytest.approx(expected_authorities, abs=1e-7)
    assert scores["hubs"].dtype == "float64"
    assert scores["authorities"].dtype == "float64"
    with pytest.raises(ValueError, match="does not accept out_col"):
        graph.compute_graphblas("hits", directed=True, out_col="score")
    with pytest.raises(ValueError, match="does not accept weights"):
        graph.compute_graphblas("hits", directed=True, weights=[1.0] * len(edges))

    effect = schema_effect_for_call("compute_graphblas", {"alg": "hits"})
    assert effect is not None
    assert effect.adds_node_properties == {"hubs": ScalarType("float64"), "authorities": ScalarType("float64")}
    procedure_effect = schema_effect_for_procedure_output(
        backend="graphblas",
        algorithm="hits",
        row_kind="node",
        value_columns=["hubs", "authorities"],
    )
    assert procedure_effect is not None
    assert procedure_effect.adds_node_properties == effect.adds_node_properties
    rows = graph.gfql("CALL graphistry.graphblas.hits() YIELD nodeId, hubs, authorities RETURN nodeId, hubs, authorities")
    assert rows._nodes is not None
    row_scores = rows._nodes.set_index("nodeId")
    assert row_scores["hubs"].to_dict() == pytest.approx(expected_hubs, abs=1e-7)
    assert row_scores["authorities"].to_dict() == pytest.approx(expected_authorities, abs=1e-7)
    written = graph.gfql("CALL graphistry.graphblas.hits.write()")
    assert written._nodes is not None
    written_scores = written._nodes.set_index("id")
    assert written_scores["hubs"].to_dict() == pytest.approx(expected_hubs, abs=1e-7)
    assert written_scores["authorities"].to_dict() == pytest.approx(expected_authorities, abs=1e-7)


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
    pd.testing.assert_series_equal(actual_scores, expected_scores, check_names=False, check_dtype=False, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not CUDF_LANE, reason="Requires TEST_CUDF=1 on a CUDA host")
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
    from graphistry.tests.plugins._gpu_engine_roundtrip import (
        assert_graph_frame_family,
        assert_pagerank_result,
    )

    assert_pagerank_result(ranked, cudf.DataFrame)
    assert_graph_frame_family(triangles, cudf.DataFrame)
    assert triangles._nodes["triangles"].sum() == 3


@pytest.mark.skipif(not CUDF_LANE, reason="Requires TEST_CUDF=1 on a CUDA host")
def test_compute_graphblas_supports_polars_gpu_frames():
    pytest.importorskip("graphblas")
    pytest.importorskip("cudf", reason="polars-gpu requires the RAPIDS CUDA stack")
    if importlib.util.find_spec("cudf_polars") is None:
        pytest.skip("polars-gpu requires cudf_polars (RAPIDS 26.02+ image)")
    pl = pytest.importorskip("polars")
    import graphistry
    from graphistry.tests.plugins._gpu_engine_roundtrip import (
        assert_graph_frame_family,
        assert_pagerank_result,
    )

    # raise_on_fail makes this a real GPU collect: an unsupported plan cannot silently fall back.
    edges = pl.DataFrame({"src": ["a", "b", "c"], "dst": ["b", "c", "a"]})
    gpu_edges = edges.lazy().collect(engine=pl.GPUEngine(raise_on_fail=True))
    assert isinstance(gpu_edges, pl.DataFrame)
    graph = graphistry.edges(gpu_edges, "src", "dst").materialize_nodes(engine="polars")
    ranked = graph.compute_graphblas("pagerank", directed=False)
    triangles = graph.compute_graphblas("triangles", directed=False)
    assert_pagerank_result(ranked, pl.DataFrame)
    assert_graph_frame_family(triangles, pl.DataFrame)
    assert triangles._nodes["triangles"].sum() == 3


def test_graphblas_google_matrix_matches_networkx_and_returns_bounded_pair_edges():
    pytest.importorskip("graphblas")
    pytest.importorskip("graphblas_algorithms")
    nx = pytest.importorskip("networkx")
    import graphistry
    from graphistry.compute.gfql.ir.types import ScalarType
    from graphistry.compute.gfql.schema_effects import (
        schema_effect_for_call,
        schema_effect_for_procedure_output,
    )

    edges = pd.DataFrame({"src": ["a", "a", "b", "c"], "dst": ["b", "c", "c", "a"]})
    nodes = pd.DataFrame({"id": ["a", "b", "c", "isolated"]})
    graph = graphistry.edges(edges, "src", "dst").nodes(nodes, "id")
    reference = nx.DiGraph()
    reference.add_nodes_from(nodes["id"])
    reference.add_edges_from(edges.itertuples(index=False, name=None))

    def assert_matches(result, personalization=None, *, row_table="edges"):
        table = result._nodes if row_table == "nodes" else result._edges
        assert table is not None
        endpoint_columns = ["source", "destination"] if row_table == "nodes" else ["src", "dst"]
        actual = table.set_index(endpoint_columns)["google_matrix"]
        expected_matrix = nx.google_matrix(
            reference,
            alpha=0.9,
            personalization=personalization,
        )
        expected = {
            (source, destination): expected_matrix[row, column]
            for row, source in enumerate(nodes["id"])
            for column, destination in enumerate(nodes["id"])
        }
        assert actual.dtype == "float64"
        np.testing.assert_allclose(
            [actual[key] for key in expected], list(expected.values()), rtol=1e-12, atol=1e-12
        )

    personalization = {"b": 2.0, "isolated": 1.0}
    params = {"alpha": 0.9, "personalization": personalization}
    result = graph.compute_graphblas("google_matrix", params=params)
    assert_matches(result, personalization)
    assert len(result._edges) == len(nodes) ** 2

    effect = schema_effect_for_call("compute_graphblas", {"alg": "google_matrix"})
    assert effect is not None
    assert effect.adds_edge_properties["google_matrix"] == ScalarType("float64")
    procedure_effect = schema_effect_for_procedure_output(
        backend="graphblas", algorithm="google_matrix", row_kind="edge", value_columns=["google_matrix"]
    )
    assert procedure_effect is not None
    assert procedure_effect.adds_edge_properties["google_matrix"] == ScalarType("float64")

    rows = graph.gfql(
        "CALL graphistry.graphblas.google_matrix({params: {alpha: 0.9}}) "
        "YIELD source, destination, google_matrix "
        "RETURN source, destination, google_matrix"
    )
    assert rows._nodes is not None
    assert_matches(rows, row_table="nodes")
    written = graph.gfql("CALL graphistry.graphblas.google_matrix.write({params: {alpha: 0.9}})")
    assert written._edges is not None
    assert_matches(written)

    large_nodes = pd.DataFrame({"id": range(1001)})
    large_edges = pd.DataFrame({"src": pd.Series(dtype="int64"), "dst": pd.Series(dtype="int64")})
    large_graph = graphistry.nodes(large_nodes, "id").edges(large_edges, "src", "dst")
    with pytest.raises(ValueError, match="limited to at most 1,000,000"):
        large_graph.compute_graphblas("google_matrix")
    with pytest.raises(ValueError, match="does not accept params.nodelist"):
        graph.compute_graphblas("google_matrix", params={"nodelist": list(nodes["id"])})
    with pytest.raises(ValueError, match="alpha must be finite"):
        graph.compute_graphblas("google_matrix", params={"alpha": float("nan")})


def test_graphblas_tournament_matrix_matches_networkx_and_cypher():
    pytest.importorskip("graphblas")
    pytest.importorskip("graphblas_algorithms")
    nx = pytest.importorskip("networkx")
    import graphistry
    from graphistry.compute.gfql.ir.types import ScalarType
    from graphistry.compute.gfql.schema_effects import (
        schema_effect_for_call,
        schema_effect_for_procedure_output,
    )

    nodes = pd.DataFrame({"id": ["a", "b", "c"]})
    edges = pd.DataFrame({"src": ["a", "b", "c"], "dst": ["b", "c", "a"]})
    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    reference = nx.DiGraph()
    reference.add_nodes_from(nodes["id"])
    reference.add_edges_from(edges.itertuples(index=False, name=None))
    adjacency = nx.to_numpy_array(reference, nodelist=nodes["id"])
    expected_matrix = adjacency - adjacency.T

    def assert_matches(edges, source_col="src", destination_col="dst"):
        actual = (
            edges.pivot(index=source_col, columns=destination_col, values="tournament_matrix")
            .loc[nodes["id"], nodes["id"]]
            .to_numpy(dtype=np.float64)
        )
        np.testing.assert_array_equal(actual, expected_matrix)

    result = graph.compute_graphblas("tournament_matrix")
    assert result._edges is not None
    assert_matches(result._edges)
    effect = schema_effect_for_call("compute_graphblas", {"alg": "tournament_matrix"})
    assert effect is not None
    assert effect.adds_edge_properties["tournament_matrix"] == ScalarType("float64")
    procedure_effect = schema_effect_for_procedure_output(
        backend="graphblas",
        algorithm="tournament_matrix",
        row_kind="edge",
        value_columns=["tournament_matrix"],
    )
    assert procedure_effect is not None
    assert procedure_effect.adds_edge_properties["tournament_matrix"] == ScalarType("float64")
    rows = graph.gfql(
        "CALL graphistry.graphblas.tournament_matrix() "
        "YIELD source, destination, tournament_matrix "
        "RETURN source, destination, tournament_matrix"
    )
    assert rows._nodes is not None
    assert_matches(rows._nodes, "source", "destination")
    written = graph.gfql("CALL graphistry.graphblas.tournament_matrix.write()")
    assert written._edges is not None
    assert_matches(written._edges)

    with pytest.raises(ValueError, match="requires directed=True"):
        graph.compute_graphblas("tournament_matrix", directed=False)
    with pytest.raises(ValueError, match="does not accept edge weights"):
        graph.compute_graphblas("tournament_matrix", weights=[1.0] * len(edges))
    non_tournament = graphistry.nodes(nodes, "id").edges(edges.iloc[:2], "src", "dst")
    with pytest.raises(ValueError, match="requires a directed tournament"):
        non_tournament.compute_graphblas("tournament_matrix")


def test_graphblas_node_and_edge_boundaries_map_original_node_ids():
    pytest.importorskip("graphblas")
    pytest.importorskip("graphblas_algorithms")
    nx = pytest.importorskip("networkx")
    import graphistry
    from graphistry.compute.gfql.ir.types import ScalarType
    from graphistry.compute.gfql.schema_effects import (
        schema_effect_for_call,
        schema_effect_for_procedure_output,
    )

    nodes = pd.DataFrame({"id": ["a", "b", "c", "outside"]})
    edges = pd.DataFrame({"edge_id": [1, 2, 3, 4], "src": ["a", "a", "b", "c"], "dst": ["b", "c", "c", "a"]})
    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst", "edge_id")
    reference = nx.DiGraph()
    reference.add_nodes_from(nodes["id"])
    reference.add_edges_from(edges[["src", "dst"]].itertuples(index=False, name=None))
    selected = {"a"}

    edge_result = graph.compute_graphblas("edge_boundary", params={"nbunch1": ["a"], "nbunch2": ["b", "c"]})
    expected_edges = set(nx.edge_boundary(reference, selected, {"b", "c"}))
    assert set(map(tuple, edge_result._edges[["src", "dst"]].to_numpy())) == expected_edges
    assert set(edge_result._edges["edge_id"]) == {1, 2}
    assert schema_effect_for_call("compute_graphblas", {"alg": "edge_boundary"}) is not None
    assert (
        schema_effect_for_procedure_output(backend="graphblas", algorithm="edge_boundary", row_kind="graph", value_columns=[])
        is not None
    )
    edge_rows = graph.gfql(
        "CALL graphistry.graphblas.edge_boundary({params: {nbunch1: ['a'], nbunch2: ['b', 'c']}}) "
        "YIELD source, destination RETURN source, destination"
    )
    assert set(map(tuple, edge_rows._nodes[["source", "destination"]].to_numpy())) == expected_edges
    edge_written = graph.gfql("CALL graphistry.graphblas.edge_boundary.write({params: {nbunch1: ['a'], nbunch2: ['b', 'c']}})")
    assert set(map(tuple, edge_written._edges[["src", "dst"]].to_numpy())) == expected_edges

    undirected_reference = reference.to_undirected()
    node_result = graph.compute_graphblas("node_boundary", directed=False, params={"nbunch1": ["a"]})
    expected_boundary = set(nx.node_boundary(undirected_reference, selected))
    actual = node_result._nodes.set_index("id")["node_boundary"].to_dict()
    assert actual == {node: node in expected_boundary for node in nodes["id"]}
    effect = schema_effect_for_call("compute_graphblas", {"alg": "node_boundary"})
    assert effect is not None
    assert effect.adds_node_properties["node_boundary"] == ScalarType("bool")
    node_rows = graph.gfql(
        "CALL graphistry.graphblas.node_boundary({directed: false, params: {nbunch1: ['a']}}) "
        "YIELD nodeId, node_boundary RETURN nodeId, node_boundary"
    )
    assert node_rows._nodes.set_index("nodeId")["node_boundary"].to_dict() == actual
    node_written = graph.gfql("CALL graphistry.graphblas.node_boundary.write({directed: false, params: {nbunch1: ['a']}})")
    assert node_written._nodes.set_index("id")["node_boundary"].to_dict() == actual

    with pytest.raises(ValueError, match="node collection"):
        graph.compute_graphblas("node_boundary")
    with pytest.raises(ValueError, match="unknown node IDs"):
        graph.compute_graphblas("edge_boundary", params={"nbunch1": ["missing"]})
    with pytest.raises(ValueError, match="does not accept edge weights"):
        graph.compute_graphblas("edge_boundary", weights="edge_id", params={"nbunch1": ["a"]})


@pytest.mark.parametrize(
    "algorithm",
    [
        "cut_size",
        "volume",
        "normalized_cut_size",
        "conductance",
        "edge_expansion",
        "mixing_expansion",
        "node_expansion",
        "boundary_expansion",
    ],
)
def test_graphblas_cut_metrics_map_original_node_ids_and_cypher(algorithm):
    pytest.importorskip("graphblas")
    pytest.importorskip("graphblas_algorithms")
    nx = pytest.importorskip("networkx")
    import graphistry
    from graphistry.compute.gfql.ir.types import ScalarType
    from graphistry.compute.gfql.schema_effects import schema_effect_for_call

    nodes = pd.DataFrame({"id": ["a", "b", "c", "d", "isolated"]})
    edges = pd.DataFrame({"src": ["a", "b", "c"], "dst": ["b", "c", "a"]})
    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    reference = nx.Graph()
    reference.add_nodes_from(nodes["id"])
    reference.add_edges_from(edges.itertuples(index=False, name=None))
    selected = {"a", "b"}
    partition_metrics = {"cut_size", "normalized_cut_size", "conductance", "edge_expansion", "mixing_expansion"}
    selected_t = {"c"}
    params = {"S": sorted(selected)}
    if algorithm in partition_metrics:
        params["T"] = sorted(selected_t)

    result = graph.compute_graphblas(algorithm, directed=False, params=params)
    expected = (
        getattr(nx, algorithm)(reference, selected, selected_t)
        if algorithm in partition_metrics
        else getattr(nx, algorithm)(reference, selected)
    )
    assert float(result._nodes.loc[0, algorithm]) == pytest.approx(float(expected))
    effect = schema_effect_for_call("compute_graphblas", {"alg": algorithm})
    assert effect is not None
    assert effect.adds_node_properties[algorithm] == ScalarType("float64")

    params_literal = "{S: ['a', 'b'], T: ['c']}" if algorithm in partition_metrics else "{S: ['a', 'b']}"
    rows = graph.gfql(
        f"CALL graphistry.graphblas.{algorithm}({{directed: false, params: {params_literal}}}) "
        f"YIELD nodeId, {algorithm} RETURN nodeId, {algorithm}"
    )
    assert float(rows._nodes.loc[0, algorithm]) == pytest.approx(float(expected))
    written = graph.gfql(f"CALL graphistry.graphblas.{algorithm}.write({{directed: false, params: {params_literal}}})")
    assert float(written._nodes.loc[0, algorithm]) == pytest.approx(float(expected))

    with pytest.raises(ValueError, match="requires params.S"):
        graph.compute_graphblas(algorithm, directed=False)
    with pytest.raises(ValueError, match="unknown node IDs"):
        graph.compute_graphblas(algorithm, directed=False, params={"S": ["missing"]})

    if algorithm in partition_metrics:
        cut_result = graph.compute_graphblas(algorithm, directed=False, params={"S": ["a", "b"], "T": ["c"]})
        assert float(cut_result._nodes.loc[0, algorithm]) == pytest.approx(float(expected))
        if algorithm in {"cut_size", "normalized_cut_size", "conductance", "edge_expansion", "mixing_expansion"}:
            complement = set(nodes["id"]) - selected
            default_t_result = graph.compute_graphblas(algorithm, directed=False, params={"S": ["a", "b"]})
            default_t_expected = getattr(nx, algorithm)(reference, selected, complement)
            assert float(default_t_result._nodes.loc[0, algorithm]) == pytest.approx(float(default_t_expected))
        with pytest.raises(ValueError, match="unknown node IDs"):
            graph.compute_graphblas(algorithm, directed=False, params={"S": ["a"], "T": ["missing"]})
    if algorithm not in {"cut_size", "volume"}:
        with pytest.raises(ValueError, match="does not accept edge weights"):
            graph.compute_graphblas(algorithm, directed=False, weights=[1.0] * len(edges), params=params)
    if algorithm in {"normalized_cut_size", "conductance", "edge_expansion", "mixing_expansion", "node_expansion", "boundary_expansion"}:
        with pytest.raises(ValueError, match="does not support is_weighted=True"):
            graph.compute_graphblas(algorithm, directed=False, params={"S": ["a", "b"], "is_weighted": True})


def test_graphblas_directed_cut_metrics_default_t_to_complement():
    pytest.importorskip("graphblas")
    pytest.importorskip("graphblas_algorithms")
    nx = pytest.importorskip("networkx")
    import graphistry

    nodes = pd.DataFrame({"id": ["a", "b", "c", "d"]})
    edges = pd.DataFrame({"src": ["a", "b", "c"], "dst": ["b", "c", "a"]})
    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    reference = nx.DiGraph()
    reference.add_nodes_from(nodes["id"])
    reference.add_edges_from(edges.itertuples(index=False, name=None))
    selected = {"a", "b"}
    complement = set(nodes["id"]) - selected

    for algorithm in ("cut_size", "edge_expansion", "mixing_expansion"):
        actual = graph.compute_graphblas(algorithm, params={"S": sorted(selected)})
        expected = getattr(nx, algorithm)(reference, selected, complement)
        assert float(actual._nodes.loc[0, algorithm]) == pytest.approx(float(expected))


def test_graphblas_complement_cap_precedes_backend_complement(monkeypatch):
    pytest.importorskip("graphblas")
    ga = pytest.importorskip("graphblas_algorithms")
    import graphistry

    nodes = pd.DataFrame({"id": range(1415)})
    edges = pd.DataFrame({"src": pd.Series(dtype="int64"), "dst": pd.Series(dtype="int64")})
    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")

    def backend_must_not_run(*args, **kwargs):
        raise AssertionError("complement backend called before output-cap check")

    monkeypatch.setattr(ga, "complement", backend_must_not_run)
    with pytest.raises(ValueError, match="limited to at most 1,000,000"):
        graph.compute_graphblas("complement")


@pytest.mark.parametrize(
    ("edges", "node_ids"),
    [
        ([("a", "b")], ["a", "b"]),
        ([("a", "b")], ["a", "b", "z"]),
        ([("a", "b"), ("b", "a")], ["a", "b", "z"]),
    ],
)
def test_graphblas_unweighted_katz_matches_closed_form(edges, node_ids):
    pytest.importorskip("graphblas")
    pytest.importorskip("graphblas_algorithms")
    import graphistry

    nodes = pd.DataFrame({"id": node_ids})
    edge_frame = pd.DataFrame(edges, columns=["src", "dst"])
    graph = graphistry.nodes(nodes, "id").edges(edge_frame, "src", "dst")
    alpha, beta = 0.01, 1.0
    actual = graph.compute_graphblas(
        "katz_centrality",
        directed=True,
        params={"alpha": alpha, "beta": beta, "max_iter": 1000, "tol": 1e-9},
    )._nodes.set_index("id")["katz_centrality"].reindex(node_ids).to_numpy(dtype=np.float64)

    adjacency = np.zeros((len(node_ids), len(node_ids)), dtype=np.float64)
    id_to_index = {node: index for index, node in enumerate(node_ids)}
    for source, target in edges:
        adjacency[id_to_index[source], id_to_index[target]] += 1.0
    raw = np.linalg.solve(np.eye(len(node_ids)) - alpha * adjacency.T, beta * np.ones(len(node_ids)))
    expected = raw / np.linalg.norm(raw)
    np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-6)
