"""Component algorithms exposed by the optional SciPy plugin."""

from importlib import metadata

import pandas as pd
import numpy as np
import pytest

try:
    metadata.version("scipy")
except metadata.PackageNotFoundError:
    pytest.skip("SciPy plugin tests require SciPy", allow_module_level=True)


def _graph():
    import graphistry

    edges = pd.DataFrame({"src": ["a", "b", "b", "d"], "dst": ["b", "a", "c", "e"]})
    return graphistry.edges(edges, "src", "dst").materialize_nodes()


@pytest.mark.parametrize(
    ("algorithm", "expected"),
    [
        ("connected_components", {"a": 0, "b": 0, "c": 0, "d": 1, "e": 1}),
        ("strongly_connected_components", {"a": 0, "b": 0, "c": 1, "d": 2, "e": 3}),
    ],
)
def test_scipy_components_match_networkx(algorithm, expected):
    pytest.importorskip("scipy")
    pytest.importorskip("networkx")

    actual = _graph().compute_scipy(algorithm)._nodes.set_index("id")["labels"]
    for left, right in expected.items():
        for other, other_label in expected.items():
            assert (actual[left] == actual[other]) == (right == other_label)


def test_scipy_components_cypher_call_and_write():
    pytest.importorskip("scipy")
    graph = _graph()
    rows = graph.gfql(
        "CALL graphistry.scipy.connected_components() "
        "YIELD nodeId, labels RETURN nodeId, labels"
    )
    assert rows._nodes is not None
    assert {"nodeId", "labels"}.issubset(rows._nodes.columns)

    written = graph.gfql("CALL graphistry.scipy.strongly_connected_components.write({out_col: 'scc'})")
    assert written._nodes is not None
    assert "scc" in written._nodes.columns


def test_scipy_components_keep_zero_weight_edges_as_topology():
    pytest.importorskip("scipy")
    import graphistry

    edges = pd.DataFrame({"src": ["a"], "dst": ["b"], "weight": [0.0]})
    graph = graphistry.edges(edges, "src", "dst").materialize_nodes()
    labels = graph.compute_scipy("connected_components")._nodes.set_index("id")["labels"]
    assert labels["a"] == labels["b"]


@pytest.mark.parametrize("algorithm", ["breadth_first_order", "depth_first_order"])
def test_scipy_traversal_orders_mark_reachable_nodes(algorithm):
    pytest.importorskip("scipy")
    graph = _graph()
    result = graph.compute_scipy(algorithm, params={"start": "a"})
    order = result._nodes.set_index("id")["order"]
    assert order["a"] == 0
    assert sorted(order.loc[["a", "b", "c"]].tolist()) == [0, 1, 2]
    assert order["d"] == -1
    assert order["e"] == -1

    from graphistry.compute.gfql.ir.types import ScalarType
    from graphistry.compute.gfql.schema_effects import schema_effect_for_call

    effect = schema_effect_for_call(
        "compute_scipy", {"alg": algorithm, "params": {"start": "a"}}
    )
    assert effect is not None
    assert effect.adds_node_properties["order"] == ScalarType("int64")


def test_scipy_breadth_first_order_cypher_call_and_write():
    pytest.importorskip("scipy")
    graph = _graph()
    rows = graph.gfql(
        "CALL graphistry.scipy.breadth_first_order({params: {start: 'a'}, out_col: 'visit_order'}) "
        "YIELD nodeId, visit_order RETURN nodeId, visit_order"
    )
    assert rows._nodes is not None
    assert {"nodeId", "visit_order"}.issubset(rows._nodes.columns)

    written = graph.gfql(
        "CALL graphistry.scipy.depth_first_order.write({params: {start: 'a'}, out_col: 'dfs_order'})"
    )
    assert written._nodes is not None
    assert "dfs_order" in written._nodes.columns


@pytest.mark.parametrize("algorithm", ["breadth_first_tree", "depth_first_tree"])
def test_scipy_traversal_tree_returns_reachable_edges_and_cypher_write(algorithm):
    pytest.importorskip("scipy")
    graph = _graph()
    result = graph.compute_scipy(algorithm, params={"start": "a"})
    assert result._edges is not None
    assert set(zip(result._edges["src"], result._edges["dst"])) <= {
        ("a", "b"), ("b", "a"), ("b", "c")
    }
    assert len(result._edges) == 2
    written = graph.gfql(
        f"CALL graphistry.scipy.{algorithm}.write({{params: {{start: 'a'}}}})"
    )
    assert written._edges is not None
    assert len(written._edges) == 2


def test_scipy_reverse_cuthill_mckee_returns_a_node_permutation():
    pytest.importorskip("scipy")
    graph = _graph()
    result = graph.compute_scipy("reverse_cuthill_mckee")
    order = result._nodes.set_index("id")["order"]
    assert sorted(order.tolist()) == list(range(len(order)))
    assert result.gfql(
        "CALL graphistry.scipy.reverse_cuthill_mckee({out_col: 'visit_order'}) "
        "YIELD nodeId, visit_order RETURN nodeId, visit_order"
    )._nodes is not None


@pytest.mark.parametrize("directed", [True, False])
def test_scipy_degree_centrality_matches_networkx(directed):
    pytest.importorskip("scipy")
    nx = pytest.importorskip("networkx")
    graph = _graph()
    reference = nx.DiGraph() if directed else nx.Graph()
    reference.add_nodes_from(["a", "b", "c", "d", "e"])
    reference.add_edges_from([("a", "b"), ("b", "a"), ("b", "c"), ("d", "e")])

    actual = graph.compute_scipy("degree_centrality", directed=directed)._nodes.set_index("id")[
        "degree_centrality"
    ]
    expected = pd.Series(nx.degree_centrality(reference))
    pd.testing.assert_series_equal(actual.sort_index(), expected.sort_index(), check_names=False)


def test_scipy_degree_centrality_cypher_call_and_write():
    pytest.importorskip("scipy")
    graph = _graph()
    rows = graph.gfql(
        "CALL graphistry.scipy.degree_centrality() "
        "YIELD nodeId, degree_centrality RETURN nodeId, degree_centrality"
    )
    assert rows._nodes is not None
    assert {"nodeId", "degree_centrality"}.issubset(rows._nodes.columns)
    written = graph.gfql(
        "CALL graphistry.scipy.degree_centrality.write({out_col: 'degree_score'})"
    )
    assert written._nodes is not None
    assert "degree_score" in written._nodes.columns


@pytest.mark.parametrize(
    ("algorithm", "reference_function"),
    [
        ("in_degree_centrality", "in_degree_centrality"),
        ("out_degree_centrality", "out_degree_centrality"),
    ],
)
def test_scipy_directional_degree_centrality_matches_networkx(algorithm, reference_function):
    pytest.importorskip("scipy")
    nx = pytest.importorskip("networkx")
    graph = _graph()
    reference = nx.DiGraph()
    reference.add_nodes_from(["a", "b", "c", "d", "e"])
    reference.add_edges_from([("a", "b"), ("b", "a"), ("b", "c"), ("d", "e")])
    expected = getattr(nx, reference_function)(reference)
    actual = graph.compute_scipy(algorithm)._nodes.set_index("id")[algorithm]
    pd.testing.assert_series_equal(
        actual.sort_index(), pd.Series(expected).sort_index(), check_names=False
    )
    rows = graph.gfql(
        f"CALL graphistry.scipy.{algorithm}() YIELD nodeId, {algorithm} "
        f"RETURN nodeId, {algorithm}"
    )
    assert rows._nodes is not None
    assert algorithm in rows._nodes.columns


def test_scipy_personalized_pagerank_matches_networkx_and_cypher():
    pytest.importorskip("scipy")
    nx = pytest.importorskip("networkx")
    graph = _graph()
    node_ids = graph._nodes["id"].tolist()
    personalization = [3.0 if node == "c" else 1.0 if node == "a" else 0.0 for node in node_ids]
    reference = nx.DiGraph()
    reference.add_nodes_from(node_ids)
    reference.add_edges_from([("a", "b"), ("b", "a"), ("b", "c"), ("d", "e")])
    expected = nx.pagerank(
        reference, alpha=0.85, personalization=dict(zip(node_ids, personalization))
    )

    result = graph.compute_scipy(
        "personalized_pagerank", params={"personalization": personalization}
    )
    actual = result._nodes.set_index("id")["personalized_pagerank"]
    pd.testing.assert_series_equal(
        actual.sort_index(), pd.Series(expected).sort_index(), check_names=False, atol=1e-5, rtol=1e-5
    )
    rows = graph.gfql(
        "CALL graphistry.scipy.personalized_pagerank({params: {personalization: [1, 0, 0, 0, 0]}}) "
        "YIELD nodeId, personalized_pagerank RETURN nodeId, personalized_pagerank"
    )
    assert rows._nodes is not None
    assert "personalized_pagerank" in rows._nodes.columns
    written = graph.gfql(
        "CALL graphistry.scipy.personalized_pagerank.write({"
        "params: {personalization: [1, 0, 0, 0, 0]}, out_col: 'personalized_score'})"
    )
    assert written._nodes is not None
    assert "personalized_score" in written._nodes.columns


@pytest.mark.parametrize(
    "algorithm",
    ["shortest_path", "dijkstra", "bellman_ford", "johnson", "floyd_warshall"],
)
def test_scipy_single_source_shortest_paths_match_networkx(algorithm):
    pytest.importorskip("scipy")
    nx = pytest.importorskip("networkx")
    graph = _graph()
    reference = nx.DiGraph()
    reference.add_nodes_from(["a", "b", "c", "d", "e"])
    reference.add_edges_from([("a", "b"), ("b", "a"), ("b", "c"), ("d", "e")])

    result = graph.compute_scipy(algorithm, params={"source": "a"})
    actual = result._nodes.set_index("id")["distance"]
    expected = nx.single_source_shortest_path_length(reference, "a")
    for node in reference:
        expected_distance = float(expected.get(node, float("inf")))
        assert actual[node] == expected_distance
    from graphistry.compute.gfql.ir.types import ScalarType
    from graphistry.compute.gfql.schema_effects import schema_effect_for_call

    effect = schema_effect_for_call("compute_scipy", {"alg": algorithm})
    assert effect is not None
    assert effect.adds_node_properties["distance"] == ScalarType("float64")


def test_scipy_bellman_ford_accepts_negative_edges_and_dijkstra_rejects_them():
    pytest.importorskip("scipy")
    import graphistry

    edges = pd.DataFrame({"src": ["a", "b"], "dst": ["b", "c"]})
    graph = graphistry.edges(edges, "src", "dst").materialize_nodes()
    weighted = graph.compute_scipy("bellman_ford", params={"source": "a", "weights": [-2, 1]})
    distances = weighted._nodes.set_index("id")["distance"]
    assert distances["a"] == 0
    assert distances["b"] == -2
    assert distances["c"] == -1
    with pytest.raises(ValueError, match="non-negative"):
        graph.compute_scipy("dijkstra", params={"source": "a", "weights": [-2, 1]})


def test_scipy_dijkstra_cypher_call_and_write():
    pytest.importorskip("scipy")
    graph = _graph()
    rows = graph.gfql(
        "CALL graphistry.scipy.dijkstra({params: {source: 'a'}}) "
        "YIELD nodeId, distance RETURN nodeId, distance"
    )
    assert rows._nodes is not None
    assert {"nodeId", "distance"}.issubset(rows._nodes.columns)
    written = graph.gfql(
        "CALL graphistry.scipy.shortest_path.write({params: {source: 'a'}, out_col: 'dist'})"
    )
    assert written._nodes is not None
    assert "dist" in written._nodes.columns


def test_scipy_minimum_spanning_tree_returns_graph_and_cypher_edges():
    pytest.importorskip("scipy")
    graph = _graph()
    tree = graph.compute_scipy("minimum_spanning_tree")
    assert tree._nodes is not None
    assert len(tree._edges) == 3
    assert tree._source == graph._source
    assert tree._destination == graph._destination

    rows = graph.gfql(
        "CALL graphistry.scipy.minimum_spanning_tree() "
        "YIELD source, destination RETURN source, destination"
    )
    assert rows._nodes is not None
    assert len(rows._nodes) == 3
    written = graph.gfql("CALL graphistry.scipy.minimum_spanning_tree.write()")
    assert written._edges is not None
    assert len(written._edges) == 3


def test_scipy_yen_returns_ranked_paths_and_cypher_edges():
    csgraph = pytest.importorskip("scipy.sparse.csgraph")
    if not hasattr(csgraph, "yen"):
        pytest.skip("SciPy yen requires scipy>=1.14.0")
    import graphistry

    edges = pd.DataFrame({"eid": [10, 11, 12], "src": ["a", "b", "a"], "dst": ["b", "c", "c"]})
    graph = graphistry.edges(edges, "src", "dst", edge="eid").materialize_nodes()
    params = {"source": "a", "sink": "c", "K": 2}
    result = graph.compute_scipy("yen", params=params, weights=[1, 1, 5])
    assert result._edges is not None
    assert result._edge is None
    assert len(result._edges) == 3
    by_path = result._edges.groupby("path_index")["distance"].first().to_dict()
    assert by_path == {0: 2.0, 1: 5.0}
    rows = graph.gfql(
        "CALL graphistry.scipy.yen({params: {source: 'a', sink: 'c', K: 2}}) "
        "YIELD source, destination, path_index, step, distance "
        "RETURN source, destination, path_index, step, distance"
    )
    assert rows._nodes is not None
    assert len(rows._nodes) == 3
    written = graph.gfql(
        "CALL graphistry.scipy.yen.write({params: {source: 'a', sink: 'c', K: 2}})"
    )
    assert written._edges is not None
    assert len(written._edges) == 3


def test_scipy_reconstruct_path_returns_tree_edges_and_cypher_write():
    pytest.importorskip("scipy")
    import graphistry

    nodes = pd.DataFrame({"id": ["a", "b", "c", "d"]})
    edges = pd.DataFrame({"src": ["a", "b", "c"], "dst": ["b", "c", "d"]})
    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    result = graph.compute_scipy("reconstruct_path", params={"predecessors": [-9999, 0, 1, 2]})
    assert result._edges is not None
    assert list(zip(result._edges["src"], result._edges["dst"])) == [
        ("a", "b"), ("b", "c"), ("c", "d")
    ]
    written = graph.gfql(
        "CALL graphistry.scipy.reconstruct_path.write({params: {predecessors: [-9999, 0, 1, 2]}})"
    )
    assert written._edges is not None
    assert len(written._edges) == 3


def test_scipy_reconstruct_path_keeps_minimum_weight_parallel_edge_row():
    pytest.importorskip("scipy")
    import graphistry

    nodes = pd.DataFrame({"id": ["a", "b"]})
    edges = pd.DataFrame(
        {
            "edge_id": ["heavier", "lighter"],
            "src": ["a", "a"],
            "dst": ["b", "b"],
            "weight": [5.0, 1.0],
        }
    )
    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst", edge="edge_id")

    result = graph.compute_scipy(
        "reconstruct_path", params={"predecessors": [-9999, 0]}, weights="weight"
    )

    assert result._edges is not None
    assert result._edges["edge_id"].tolist() == ["lighter"]


@pytest.mark.parametrize("predecessors", [[-1, 0], [-9999, 2]])
def test_scipy_reconstruct_path_rejects_invalid_predecessor_indices(predecessors):
    pytest.importorskip("scipy")
    import graphistry

    nodes = pd.DataFrame({"id": ["a", "b"]})
    edges = pd.DataFrame({"src": ["a"], "dst": ["b"]})
    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    with pytest.raises(ValueError, match="valid node indices"):
        graph.compute_scipy("reconstruct_path", params={"predecessors": predecessors})


@pytest.mark.parametrize(
    ("algorithm", "endpoint", "params", "weights"),
    [
        ("maximum_flow", "flow", {"source": "s", "sink": "t"}, [1, 1]),
        ("laplacian", "laplacian", None, None),
    ],
)
def test_scipy_synthetic_edge_columns_cannot_overwrite_endpoint_bindings(
    algorithm, endpoint, params, weights
):
    pytest.importorskip("scipy")
    import graphistry

    edges = pd.DataFrame({endpoint: ["s", "s"], "dst": ["a", "t"]})
    graph = graphistry.edges(edges, endpoint, "dst").materialize_nodes()
    with pytest.raises(ValueError, match="cannot overwrite.*edge endpoint"):
        graph.compute_scipy(algorithm, params=params, weights=weights)


def test_scipy_construct_dist_matrix_returns_pair_rows_and_cypher():
    pytest.importorskip("scipy")
    import graphistry

    nodes = pd.DataFrame({"id": ["a", "b", "c"]})
    edges = pd.DataFrame({"eid": [10, 11], "src": ["a", "b"], "dst": ["b", "c"]})
    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst", edge="eid")
    predecessors = [[-9999, 0, 1], [-9999, -9999, 1], [-9999, -9999, -9999]]
    result = graph.compute_scipy(
        "construct_dist_matrix", params={"predecessors": predecessors, "null_value": 99}
    )
    assert result._edges is not None
    assert result._edge is None
    assert len(result._edges) == 9
    pair = result._edges.set_index(["src", "dst"])["distance"]
    assert pair.loc[("a", "c")] == 2
    assert pair.loc[("b", "c")] == 1
    rows = graph.gfql(
        "CALL graphistry.scipy.construct_dist_matrix({params: {"
        "predecessors: [[-9999, 0, 1], [-9999, -9999, 1], [-9999, -9999, -9999]], "
        "null_value: 99}}) YIELD source, destination, distance "
        "RETURN source, destination, distance"
    )
    assert rows._nodes is not None
    assert len(rows._nodes) == 9


def test_scipy_maximum_flow_returns_flow_edges_and_cypher_write():
    pytest.importorskip("scipy")
    import graphistry

    nodes = pd.DataFrame({"id": ["s", "a", "b", "t"]})
    edges = pd.DataFrame(
        {"eid": [10, 11, 12, 13], "src": ["s", "s", "a", "b"], "dst": ["a", "b", "t", "t"]}
    )
    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst", edge="eid")
    result = graph.compute_scipy("maximum_flow", params={"source": "s", "sink": "t"}, weights=[2, 1, 2, 1])
    assert result._edges is not None
    assert result._edge is None
    assert set(result._edges["flow_value"]) == {3}
    source_flow = result._edges.loc[result._edges["src"] == "s", "flow"].sum()
    assert int(source_flow) == 3
    rows = graph.gfql(
        "CALL graphistry.scipy.maximum_flow({params: {source: 's', sink: 't'}, weights: [2, 1, 2, 1]}) "
        "YIELD source, destination, flow, flow_value RETURN source, destination, flow, flow_value"
    )
    assert rows._nodes is not None
    written = graph.gfql(
        "CALL graphistry.scipy.maximum_flow.write({params: {source: 's', sink: 't'}, weights: [2, 1, 2, 1]})"
    )
    assert written._edges is not None
    assert set(written._edges["flow_value"]) == {3}


def test_scipy_laplacian_matches_native_matrix_and_cypher():
    scipy_sparse = pytest.importorskip("scipy.sparse")
    laplacian = pytest.importorskip("scipy.sparse.csgraph").laplacian
    import graphistry

    nodes = pd.DataFrame({"id": ["a", "b", "c"]})
    edges = pd.DataFrame({"eid": [10, 11], "src": ["a", "b"], "dst": ["b", "c"]})
    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst", edge="eid")
    result = graph.compute_scipy("laplacian", directed=False)
    assert result._edge is None
    expected = laplacian(scipy_sparse.csr_matrix([[0, 1, 0], [1, 0, 1], [0, 1, 0]]))
    actual = result._edges["laplacian"].to_numpy().reshape(3, 3)
    np.testing.assert_allclose(actual, expected.toarray())
    rows = graph.gfql(
        "CALL graphistry.scipy.laplacian({directed: false}) "
        "YIELD source, destination, laplacian RETURN source, destination, laplacian"
    )
    assert rows._nodes is not None
    assert len(rows._nodes) == 9


@pytest.mark.parametrize("algorithm", ["eigenvector_centrality", "katz_centrality"])
def test_scipy_sparse_centrality_matches_networkx_and_cypher(algorithm):
    pytest.importorskip("scipy")
    nx = pytest.importorskip("networkx")
    import graphistry

    nodes = pd.DataFrame({"id": ["a", "b", "c", "d"]})
    edges = pd.DataFrame({"src": ["a", "b", "c"], "dst": ["b", "c", "d"]})
    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    reference = nx.Graph()
    reference.add_nodes_from(nodes["id"])
    reference.add_edges_from(edges.itertuples(index=False, name=None))
    if algorithm == "eigenvector_centrality":
        expected = nx.eigenvector_centrality(reference, max_iter=1000, tol=1e-9)
        params = {"max_iter": 1000, "tol": 1e-9}
    else:
        expected = nx.katz_centrality(reference, alpha=0.1, beta=1.0, normalized=True)
        params = {"alpha": 0.1, "beta": 1.0, "normalized": True}
    result = graph.compute_scipy(algorithm, directed=False, params=params)
    actual = result._nodes.set_index("id")[algorithm]
    pd.testing.assert_series_equal(
        actual.sort_index(), pd.Series(expected).sort_index(), check_names=False, atol=1e-5, rtol=1e-5
    )
    rows = graph.gfql(
        f"CALL graphistry.scipy.{algorithm}({{directed: false}}) "
        f"YIELD nodeId, {algorithm} RETURN nodeId, {algorithm}"
    )
    assert rows._nodes is not None
    assert algorithm in rows._nodes.columns
    written = graph.gfql(
        f"CALL graphistry.scipy.{algorithm}.write({{directed: false, out_col: 'score'}})"
    )
    assert written._nodes is not None
    assert "score" in written._nodes.columns


def test_scipy_maximum_bipartite_matching_returns_matching_edges():
    pytest.importorskip("scipy")
    import graphistry

    nodes = pd.DataFrame({"id": ["l1", "l2", "r1", "r2"]})
    edges = pd.DataFrame(
        {"eid": [10, 11, 12], "src": ["l1", "l1", "l2"], "dst": ["r1", "r2", "r1"]}
    )
    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst", edge="eid")
    result = graph.compute_scipy(
        "maximum_bipartite_matching", params={"left_nodes": ["l1", "l2"]}
    )
    assert result._edges is not None
    assert result._edge is None
    assert len(result._edges) == 2
    assert set(result._edges["src"]) == {"l1", "l2"}
    rows = graph.gfql(
        "CALL graphistry.scipy.maximum_bipartite_matching({params: {left_nodes: ['l1', 'l2']}}) "
        "YIELD source, destination RETURN source, destination"
    )
    assert rows._nodes is not None
    assert len(rows._nodes) == 2
    written = graph.gfql(
        "CALL graphistry.scipy.maximum_bipartite_matching.write({"
        "params: {left_nodes: ['l1', 'l2']}})"
    )
    assert written._edges is not None
    assert len(written._edges) == 2


def test_scipy_min_weight_full_bipartite_matching_returns_minimum_cost_pairs():
    pytest.importorskip("scipy")
    import graphistry

    nodes = pd.DataFrame({"id": ["l1", "l2", "r1", "r2"]})
    edges = pd.DataFrame(
        {"eid": [10, 11, 12], "src": ["l1", "l1", "l2"], "dst": ["r1", "r2", "r1"]}
    )
    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst", edge="eid")
    weights = [2, 4, 1]
    result = graph.compute_scipy(
        "min_weight_full_bipartite_matching",
        params={"left_nodes": ["l1", "l2"]},
        weights=weights,
    )
    assert result._edges is not None
    assert result._edge is None
    assert set(zip(result._edges["src"], result._edges["dst"])) == {
        ("l1", "r2"), ("l2", "r1")
    }
    assert result._edges["weight"].sum() == 5
    rows = graph.gfql(
        "CALL graphistry.scipy.min_weight_full_bipartite_matching({"
        "params: {left_nodes: ['l1', 'l2']}, weights: [2, 4, 1]}) "
        "YIELD source, destination, weight RETURN source, destination, weight"
    )
    assert rows._nodes is not None
    assert rows._nodes["weight"].sum() == 5
    written = graph.gfql(
        "CALL graphistry.scipy.min_weight_full_bipartite_matching.write({"
        "params: {left_nodes: ['l1', 'l2']}, weights: [2, 4, 1]})"
    )
    assert written._edges is not None
    assert written._edges["weight"].sum() == 5


def test_scipy_structural_rank_is_one_row_cypher_result():
    pytest.importorskip("scipy")
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import structural_rank
    import graphistry

    nodes = pd.DataFrame({"id": ["a", "b", "c"]})
    edges = pd.DataFrame({"src": ["a", "b"], "dst": ["b", "c"]})
    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    result = graph.compute_scipy("structural_rank")
    expected = structural_rank(csr_matrix([[0, 1, 0], [0, 0, 1], [0, 0, 0]]))
    assert result._nodes is not None
    assert result._nodes["structural_rank"].tolist() == [expected]
    assert result._edges is not None and len(result._edges) == 0
    rows = graph.gfql(
        "CALL graphistry.scipy.structural_rank() "
        "YIELD nodeId, structural_rank RETURN nodeId, structural_rank"
    )
    assert rows._nodes is not None
    assert rows._nodes["structural_rank"].tolist() == [expected]
