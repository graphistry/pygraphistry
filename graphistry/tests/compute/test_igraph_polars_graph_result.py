"""Graph-returning igraph algorithms round-trip across bound dataframe engines."""
from graphistry.tests.gpu_lanes import CUDF_LANE

import os

import pandas as pd
import pytest

import graphistry


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("ids", [[0, 1, 2], ["a", "b", "c"]], ids=["int64", "string"])
@pytest.mark.parametrize("algorithm", ["spanning_tree", "gomory_hu_tree"])
def test_compute_igraph_graph_result_round_trip(engine, ids, algorithm):
    pytest.importorskip("igraph")
    node_values = pd.DataFrame({"id": ids})
    edge_values = pd.DataFrame({"src": ids[:-1], "dst": ids[1:]})
    if engine == "polars":
        pl = pytest.importorskip("polars")
        node_values = pl.from_pandas(node_values)
        edge_values = pl.from_pandas(edge_values)

    graph = graphistry.nodes(node_values, "id").edges(edge_values, "src", "dst")
    result = graph.compute_igraph(algorithm, directed=False)

    expected_frame = pl.DataFrame if engine == "polars" else pd.DataFrame
    assert isinstance(result._nodes, expected_frame)
    assert isinstance(result._edges, expected_frame)
    node_count = result._nodes.height if engine == "polars" else len(result._nodes)
    edge_count = result._edges.height if engine == "polars" else len(result._edges)
    assert node_count == 3
    assert edge_count <= 2
    assert set(result._nodes.columns) == {"id"}
    expected_edge_columns = {"src", "dst"}
    if algorithm == "gomory_hu_tree":
        expected_edge_columns.add("flow")
    assert set(result._edges.columns) == expected_edge_columns


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_compute_igraph_graph_result_preserves_edge_id(engine):
    pytest.importorskip("igraph")
    node_values = pd.DataFrame({"id": [0, 1, 2]})
    edge_values = pd.DataFrame(
        {"src": [0, 1], "dst": [1, 2], "eid": [10, 11], "label": ["x", "y"]}
    )
    if engine == "polars":
        pl = pytest.importorskip("polars")
        node_values = pl.from_pandas(node_values)
        edge_values = pl.from_pandas(edge_values)

    graph = graphistry.nodes(node_values, "id").edges(edge_values, "src", "dst", "eid")
    result = graph.compute_igraph("spanning_tree", directed=False)

    assert isinstance(result._nodes, type(node_values))
    assert isinstance(result._edges, type(edge_values))
    assert set(result._nodes.columns) == {"id"}
    assert set(result._edges.columns) == {"src", "dst", "eid", "label"}
    assert len(result._nodes) == 3
    assert len(result._edges) == 2


@pytest.mark.parametrize("algorithm", ["spanning_tree", "gomory_hu_tree"])
def test_compute_igraph_graph_result_collects_lazy_polars_inputs(algorithm):
    pl = pytest.importorskip("polars")
    pytest.importorskip("igraph")
    graph = graphistry.nodes(
        pl.DataFrame({"id": [0, 1, 2]}).lazy(), "id"
    ).edges(pl.DataFrame({"src": [0, 1], "dst": [1, 2]}).lazy(), "src", "dst")

    result = graph.compute_igraph(algorithm, directed=False)

    assert isinstance(result._nodes, pl.DataFrame)
    assert isinstance(result._edges, pl.DataFrame)
    assert result._nodes.height == 3
    assert result._edges.height <= 2


@pytest.mark.parametrize("ids", [[0, 1, 2, 3, 4], ["a", "b", "c", "d", "e"]], ids=["int64", "string"])
def test_gomory_hu_polars_all_null_carried_weight_keeps_input_dtype(ids):
    pl = pytest.importorskip("polars")
    pytest.importorskip("igraph")
    edge_rows = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 2), (2, 4)]
    edges = pl.DataFrame(
        {
            "src": [ids[src] for src, _ in edge_rows],
            "dst": [ids[dst] for _, dst in edge_rows],
            "weight": pl.Series("weight", [1.0, 2.0, 1.5, 3.0, 0.5, 2.5], dtype=pl.Float64),
        }
    )
    nodes = pl.DataFrame({"id": ids})

    result = graphistry.nodes(nodes, "id").edges(edges, "src", "dst").compute_igraph(
        "gomory_hu_tree", directed=False
    )

    assert result._edges.schema["weight"] == pl.Float64
    assert result._edges["weight"].null_count() == len(result._edges)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("ids", [[0, 1, 2], ["a", "b", "c"]], ids=["int64", "string"])
def test_from_igraph_load_edges_without_nodes_compares_polars_dtype(engine, ids):
    igraph = pytest.importorskip("igraph")
    node_values = pd.DataFrame({"id": ids})
    edge_values = pd.DataFrame({"src": ids[:-1], "dst": ids[1:]})
    if engine == "polars":
        pl = pytest.importorskip("polars")
        node_values = pl.from_pandas(node_values)
        edge_values = pl.from_pandas(edge_values)

    graph = graphistry.nodes(node_values, "id").edges(edge_values, "src", "dst")
    ig = igraph.Graph(n=3, edges=[(0, 1), (1, 2)])
    ig.vs["marker"] = ["a", "b", "c"]
    if isinstance(ids[0], str):
        ig.vs["name"] = ids

    result = graph.from_igraph(ig, load_nodes=False, merge_if_existing=False)

    assert set(result._nodes.columns) == {"id"}
    assert set(result._edges.columns) == {"src", "dst"}
    assert len(result._nodes) == 3
    assert len(result._edges) == 2


def test_series_dtypes_equal_preserves_pandas_dtype_name_semantics():
    from graphistry.Engine import series_dtypes_equal

    left = pd.Series(pd.Categorical(["a"], categories=["a", "b"]))
    right = pd.Series(pd.Categorical(["a"], categories=["a", "c"]))

    assert left.dtype.name == right.dtype.name == "category"
    assert left.dtype != right.dtype
    assert series_dtypes_equal(left, right)


@pytest.mark.skipif(
    not CUDF_LANE,
    reason="cuDF dtype parity requires TEST_CUDF=1 and a CUDA device",
)
def test_series_dtypes_equal_cudf_name_semantics():
    cudf = pytest.importorskip("cudf")
    from graphistry.Engine import series_dtypes_equal

    left = cudf.Series([1], dtype="int64")
    right = pd.Series([1], dtype="int64")

    assert series_dtypes_equal(left, right)
