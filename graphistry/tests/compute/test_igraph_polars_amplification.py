"""Host-only paired matrix for igraph's Polars input and output contracts."""

import random

import pandas as pd
import pytest

import graphistry
from graphistry.plugins.igraph import compute_algs


IDS = ([0, 1, 2, 3, 4], ["a", "b", "c", "d", "e"])
ALGORITHMS = sorted(set(compute_algs))
EDGES_TEMPLATE = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 2), (2, 4)]
EDGE_SHAPES = (
    "empty_graph",
    "nodes_without_edges",
    "edges_without_node_table",
    "noncontiguous_ids",
    "null_attribute",
    "single_node",
)


def _graph(engine, ids):
    pl = pytest.importorskip("polars") if engine == "polars" else None
    id_values = list(ids)
    nodes = pd.DataFrame({"id": id_values, "weight": [1, 2, 3, 4, 5]})
    edges = pd.DataFrame(
        {
            "src": [id_values[a] for a, _ in EDGES_TEMPLATE],
            "dst": [id_values[b] for _, b in EDGES_TEMPLATE],
            "weight": [1.0, 2.0, 1.5, 3.0, 0.5, 2.5],
        }
    )
    if engine == "polars":
        nodes, edges = pl.from_pandas(nodes), pl.from_pandas(edges)
    return graphistry.nodes(nodes, "id").edges(edges, "src", "dst")


def _edge_shape_graph(engine, shape):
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
    else:
        raise AssertionError(shape)
    if engine == "polars":
        pl = pytest.importorskip("polars")
        edges = pl.from_pandas(edges)
        if nodes is not None:
            nodes = pl.from_pandas(nodes)
    graph = graphistry.edges(edges, "src", "dst")
    return graph.nodes(nodes, "id") if nodes is not None else graph


def _canonical(frame):
    out = frame.to_pandas() if type(frame).__module__.startswith("polars") else frame.copy()
    out = out.reset_index(drop=True)
    if len(out.columns):
        out = out.reindex(sorted(out.columns), axis=1)
        keys = list(out.columns)
        out = out.assign(**{f"__sort_{i}": out[c].astype(str) for i, c in enumerate(keys)})
        out = out.sort_values([f"__sort_{i}" for i in range(len(keys))], kind="stable")
        out = out.drop(columns=[f"__sort_{i}" for i in range(len(keys))]).reset_index(drop=True)
    return out


def _assert_canonical_frames_equal(left, right, *, rtol=1e-8, atol=1e-10):
    assert left.columns.tolist() == right.columns.tolist()
    assert len(left) == len(right)
    for column in left.columns:
        left_nulls = left[column].isna()
        right_nulls = right[column].isna()
        assert left_nulls.tolist() == right_nulls.tolist(), column
        if bool(left_nulls.all()) and bool(right_nulls.all()):
            continue
        pd.testing.assert_series_equal(
            left[column], right[column],
            check_dtype=True,
            check_exact=False,
            rtol=rtol,
            atol=atol,
            check_names=True,
        )


@pytest.mark.parametrize("algorithm", ALGORITHMS)
@pytest.mark.parametrize("ids", IDS, ids=["int64", "string"])
@pytest.mark.parametrize("directed", [False, True], ids=["undirected", "directed"])
def test_compute_igraph_polars_matches_pandas(algorithm, ids, directed):
    igraph = pytest.importorskip("igraph")
    pl = pytest.importorskip("polars")
    results = {}
    expected_directed_error = {
        "community_fastgreedy": (NotImplementedError, "Fast greedy community detection works on undirected graphs only"),
        "community_multilevel": (ValueError, "input graph must be undirected"),
        "gomory_hu_tree": (igraph.InternalError, "Gomory-Hu tree can only be calculated for undirected graphs"),
    }
    directed_errors = {}
    for engine in ("pandas", "polars"):
        igraph.set_random_number_generator(random.Random(20261130))
        graph = _graph(engine, ids)
        if directed and algorithm in expected_directed_error:
            error_type, message_fragment = expected_directed_error[algorithm]
            with pytest.raises(error_type) as exc_info:
                graph.compute_igraph(algorithm, directed=directed)
            assert message_fragment in str(exc_info.value)
            directed_errors[engine] = (type(exc_info.value), str(exc_info.value))
            continue
        results[engine] = graph.compute_igraph(algorithm, directed=directed)
        expected = pd.DataFrame if engine == "pandas" else pl.DataFrame
        assert isinstance(results[engine]._nodes, expected)
        assert isinstance(results[engine]._edges, expected)

    if directed and algorithm in expected_directed_error:
        assert directed_errors["pandas"] == directed_errors["polars"]
        return

    _assert_canonical_frames_equal(_canonical(results["polars"]._nodes), _canonical(results["pandas"]._nodes))
    _assert_canonical_frames_equal(_canonical(results["polars"]._edges), _canonical(results["pandas"]._edges))


@pytest.mark.parametrize("shape", EDGE_SHAPES)
@pytest.mark.parametrize("algorithm", ["pagerank", "spanning_tree", "articulation_points"])
@pytest.mark.parametrize("directed", [False, True], ids=["undirected", "directed"])
def test_compute_igraph_edge_shapes_match_pandas(shape, algorithm, directed):
    igraph = pytest.importorskip("igraph")
    results = {}
    failures = {}
    for engine in ("pandas", "polars"):
        try:
            igraph.set_random_number_generator(random.Random(20261130))
            results[engine] = _edge_shape_graph(engine, shape).compute_igraph(algorithm, directed=directed)
            expected = pd.DataFrame if engine == "pandas" else pytest.importorskip("polars").DataFrame
            assert isinstance(results[engine]._nodes, expected)
            assert isinstance(results[engine]._edges, expected)
        except Exception as exc:
            failures[engine] = (type(exc).__name__, str(exc))
    if failures:
        pytest.fail(f"edge shape {shape}/{algorithm}/{directed}: {failures}")
    _assert_canonical_frames_equal(_canonical(results["polars"]._nodes), _canonical(results["pandas"]._nodes))
    _assert_canonical_frames_equal(_canonical(results["polars"]._edges), _canonical(results["pandas"]._edges))
