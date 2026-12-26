"""Host-only pandas/Polars × ID-type × direction matrix for SciPy PageRank."""

from importlib import metadata

import pandas as pd
import pytest

import graphistry


@pytest.fixture(autouse=True)
def _skip_tests_when_scipy_distribution_is_absent():
    try:
        metadata.version("scipy")
    except metadata.PackageNotFoundError:
        pytest.skip("SciPy amplification tests require SciPy")

IDS = ([0, 1, 2, 3, 4], ["a", "b", "c", "d", "e"])
EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 2), (2, 4)]
SHAPES = (
    "empty_graph",
    "nodes_without_edges",
    "edges_without_node_table",
    "noncontiguous_ids",
    "null_attribute",
    "single_node",
    "duplicate_edges_self_loops",
)


def _graph(engine, ids):
    polars = pytest.importorskip("polars") if engine == "polars" else None
    values = list(ids)
    nodes = pd.DataFrame({"id": values, "rank_hint": [1, 2, 3, 4, 5]})
    edges = pd.DataFrame(
        {
            "src": [values[a] for a, _ in EDGES],
            "dst": [values[b] for _, b in EDGES],
            "weight": [1.0, 2.0, 1.5, 3.0, 0.5, 2.5],
        }
    )
    if engine == "polars":
        nodes, edges = polars.from_pandas(nodes), polars.from_pandas(edges)
    return graphistry.nodes(nodes, "id").edges(edges, "src", "dst")


def _shape_graph(engine, shape):
    if shape == "empty_graph":
        nodes = pd.DataFrame({"id": pd.Series([], dtype="int64"), "label": pd.Series([], dtype="object")})
        edges = pd.DataFrame({"src": pd.Series([], dtype="int64"), "dst": pd.Series([], dtype="int64")})
    elif shape == "nodes_without_edges":
        nodes = pd.DataFrame({"id": [0, 1, 2], "label": ["a", "b", "c"]})
        edges = pd.DataFrame({"src": pd.Series([], dtype="int64"), "dst": pd.Series([], dtype="int64")})
    elif shape == "edges_without_node_table":
        nodes = None
        edges = pd.DataFrame({"src": [10, 30, 90], "dst": [30, 90, 150]})
    elif shape == "noncontiguous_ids":
        nodes = pd.DataFrame({"id": [10, 30, 90, 150], "label": ["a", "b", "c", "d"]})
        edges = pd.DataFrame({"src": [10, 30, 90], "dst": [30, 90, 150]})
    elif shape == "null_attribute":
        nodes = pd.DataFrame({"id": [0, 1, 2, 3], "label": ["a", None, "c", "d"]})
        edges = pd.DataFrame({"src": [0, 1, 2], "dst": [1, 2, 3]})
    elif shape == "single_node":
        nodes = pd.DataFrame({"id": [0], "label": ["only"]})
        edges = pd.DataFrame({"src": pd.Series([], dtype="int64"), "dst": pd.Series([], dtype="int64")})
    elif shape == "duplicate_edges_self_loops":
        nodes = pd.DataFrame({"id": [0, 1, 2, 3], "label": ["a", "b", "c", "d"]})
        edges = pd.DataFrame({"src": [0, 0, 0, 1, 2], "dst": [0, 1, 1, 2, 2]})
    else:
        raise AssertionError(shape)
    if engine == "polars":
        polars = pytest.importorskip("polars")
        edges = polars.from_pandas(edges)
        if nodes is not None:
            nodes = polars.from_pandas(nodes)
    graph = graphistry.edges(edges, "src", "dst")
    return graph.nodes(nodes, "id") if nodes is not None else graph


@pytest.mark.parametrize("ids", IDS, ids=["int64", "string"])
@pytest.mark.parametrize("directed", [False, True], ids=["undirected", "directed"])
def test_scipy_pagerank_polars_matches_pandas(ids, directed):
    pytest.importorskip("scipy")
    polars = pytest.importorskip("polars")
    results = {}
    for engine in ("pandas", "polars"):
        results[engine] = _graph(engine, ids).compute_scipy(directed=directed)
        expected = pd.DataFrame if engine == "pandas" else polars.DataFrame
        assert isinstance(results[engine]._nodes, expected)
        assert isinstance(results[engine]._edges, expected)

    pandas_nodes = results["pandas"]._nodes.sort_values("id").reset_index(drop=True)
    polars_nodes = results["polars"]._nodes.to_pandas().sort_values("id").reset_index(drop=True)
    pd.testing.assert_frame_equal(polars_nodes, pandas_nodes, check_dtype=False, rtol=1e-9, atol=1e-11)
    pandas_edges = results["pandas"]._edges.sort_values(["src", "dst"]).reset_index(drop=True)
    polars_edges = results["polars"]._edges.to_pandas().sort_values(["src", "dst"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(polars_edges, pandas_edges, check_dtype=False)


@pytest.mark.parametrize("shape", SHAPES)
def test_scipy_pagerank_edge_shapes_match_pandas(shape):
    pytest.importorskip("scipy")
    polars = pytest.importorskip("polars")
    results = {}
    for engine in ("pandas", "polars"):
        result = _shape_graph(engine, shape).compute_scipy(directed=True)
        expected = pd.DataFrame if engine == "pandas" else polars.DataFrame
        assert isinstance(result._nodes, expected)
        assert isinstance(result._edges, expected)
        results[engine] = result
    pandas_nodes = results["pandas"]._nodes.sort_values("id").reset_index(drop=True)
    polars_nodes = results["polars"]._nodes.to_pandas().sort_values("id").reset_index(drop=True)
    pd.testing.assert_frame_equal(polars_nodes, pandas_nodes, check_dtype=False, rtol=1e-9, atol=1e-11)
