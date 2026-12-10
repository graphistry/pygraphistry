"""Real igraph/SciPy dispatch across Polars shapes and generic CALL."""

from importlib.metadata import PackageNotFoundError, version
import pandas as pd
import pytest

def require_dispatch_dependency(dependency: str) -> None:
    distribution = {"scipy": "scipy", "graphblas": "python-graphblas"}.get(dependency)
    if distribution is not None:
        try:
            version(distribution)
        except PackageNotFoundError:
            pytest.skip(f"{dependency} dispatch tests require {distribution}")
    pytest.importorskip(dependency)


import graphistry

def _frames(shape):
    if shape == "empty_graph":
        return pd.DataFrame({"id": pd.Series([], dtype="int64"), "label": pd.Series([], dtype="object")}), pd.DataFrame({"src": pd.Series([], dtype="int64"), "dst": pd.Series([], dtype="int64")}), True
    if shape == "nodes_without_edges":
        return pd.DataFrame({"id": [0, 1, 2], "label": ["a", "b", "c"]}), pd.DataFrame({"src": pd.Series([], dtype="int64"), "dst": pd.Series([], dtype="int64")}), True
    if shape == "edges_without_node_table":
        return None, pd.DataFrame({"src": [10, 30, 90], "dst": [30, 90, 150]}), False
    if shape == "noncontiguous_ids":
        return pd.DataFrame({"id": [10, 30, 90, 150], "label": ["a", "b", "c", "d"]}), pd.DataFrame({"src": [10, 30, 90], "dst": [30, 90, 150]}), True
    if shape == "null_attribute":
        return pd.DataFrame({"id": [0, 1, 2, 3], "label": ["a", None, "c", "d"]}), pd.DataFrame({"src": [0, 1, 2], "dst": [1, 2, 3]}), True
    if shape == "single_node":
        return pd.DataFrame({"id": [0], "label": ["only"]}), pd.DataFrame({"src": pd.Series([], dtype="int64"), "dst": pd.Series([], dtype="int64")}), True
    if shape == "duplicate_edges_self_loops":
        return pd.DataFrame({"id": [0, 1, 2, 3], "label": ["a", "b", "c", "d"]}), pd.DataFrame({"src": [0, 0, 0, 1, 2], "dst": [0, 1, 1, 2, 2]}), True
    raise AssertionError(shape)


def _graph(engine, shape):
    polars = pytest.importorskip("polars") if engine == "polars" else None
    nodes, edges, has_nodes = _frames(shape)
    if engine == "polars":
        edges = polars.from_pandas(edges)
        if nodes is not None:
            nodes = polars.from_pandas(nodes)
    graph = graphistry.edges(edges, "src", "dst")
    return graph.nodes(nodes, "id") if has_nodes and nodes is not None else graph


def _score_map(frame, id_col):
    values = frame.to_pandas() if type(frame).__module__.startswith("polars") else frame
    return dict(zip(values[id_col].tolist(), values["pagerank"].tolist()))


@pytest.mark.parametrize(
    "shape",
    [
        "empty_graph",
        "nodes_without_edges",
        "edges_without_node_table",
        "noncontiguous_ids",
        "null_attribute",
        "single_node",
        "duplicate_edges_self_loops",
    ],
)
def test_dispatch_backends_and_generic_call_cover_polars_shapes(shape):
    require_dispatch_dependency("scipy")
    pytest.importorskip("igraph")
    polars = pytest.importorskip("polars")
    outputs = {}
    for engine in ("pandas", "polars"):
        graph = _graph(engine, shape)
        frame_type = pd.DataFrame if engine == "pandas" else polars.DataFrame
        for backend in ("igraph", "scipy", "auto"):
            direct = graph.compute_pagerank(backend=backend, directed=True)
            assert isinstance(direct._nodes, frame_type)
            assert isinstance(direct._edges, frame_type)
            outputs[(engine, backend, "direct")] = _score_map(direct._nodes, "id")

            rows = graph.gfql(
                "CALL graphistry.pagerank({backend: '" + backend + "'}) "
                "YIELD nodeId, pagerank RETURN nodeId, pagerank",
                engine="polars" if engine == "polars" else "pandas",
            )
            assert isinstance(rows._nodes, frame_type)
            assert isinstance(rows._edges, frame_type)
            outputs[(engine, backend, "call")] = _score_map(rows._nodes, "nodeId")

    reference = outputs[("pandas", "igraph", "direct")]
    for actual in outputs.values():
        assert set(actual) == set(reference)
        assert actual == pytest.approx(reference, rel=1e-5, abs=1e-8)
