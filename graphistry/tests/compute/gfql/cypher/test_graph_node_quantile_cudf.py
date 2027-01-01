"""Standalone cuDF public-query checks for graph-local nodeQuantile filters."""
from __future__ import annotations

from collections import Counter
import importlib.util
import unittest


QUERY = "GRAPH { MATCH (n)-[e]-(m) WHERE n.score >= nodeQuantile(n.score, $q) }"


def _run_query(scores, score_dtype, edges, q):
    import cudf
    import graphistry

    node_ids = list(range(len(scores)))
    nodes = cudf.DataFrame({
        "id": cudf.Series(node_ids, dtype="int64"),
        "score": cudf.Series(scores, dtype=score_dtype),
    })
    edge_frame = cudf.DataFrame({
        "src": cudf.Series([edge[0] for edge in edges], dtype="int64"),
        "dst": cudf.Series([edge[1] for edge in edges], dtype="int64"),
    })
    graph = graphistry.nodes(nodes, "id").edges(edge_frame, "src", "dst")
    assert isinstance(graph._nodes, cudf.DataFrame)
    assert isinstance(graph._edges, cudf.DataFrame)

    result = graph.gfql(QUERY, params={"q": q}, engine="cudf")
    assert isinstance(result._nodes, cudf.DataFrame)
    assert isinstance(result._edges, cudf.DataFrame)
    return result


def _assert_result(result, expected_seeds, expected_nodes, expected_edges):
    host_nodes = result._nodes.to_pandas()
    host_edges = result._edges.to_pandas()
    mask = host_nodes["n"].fillna(False).astype(bool)
    seeds = sorted(int(value) for value in host_nodes.loc[mask, "id"].tolist())
    nodes = sorted(int(value) for value in host_nodes["id"].tolist())
    edges = Counter(
        (int(src), int(dst))
        for src, dst in zip(host_edges["src"].tolist(), host_edges["dst"].tolist())
    )
    assert seeds == sorted(expected_seeds)
    assert nodes == sorted(expected_nodes)
    assert edges == Counter(expected_edges)


def _result_identity(result):
    host_nodes = result._nodes.to_pandas()
    host_edges = result._edges.to_pandas()
    mask = host_nodes["n"].fillna(False).astype(bool)
    seeds = sorted(int(value) for value in host_nodes.loc[mask, "id"].tolist())
    nodes = sorted(int(value) for value in host_nodes["id"].tolist())
    edges = Counter(
        (int(src), int(dst))
        for src, dst in zip(host_edges["src"].tolist(), host_edges["dst"].tolist())
    )
    return seeds, nodes, edges


@unittest.skipUnless(importlib.util.find_spec("cudf") is not None, "cuDF is not installed")
def test_cudf_node_quantile_high_odd_duplicate_edges() -> None:
    boundary = 2 ** 53
    result = _run_query(
        [boundary, boundary + 1, boundary + 4],
        "int64",
        [(0, 1), (1, 2), (1, 2)],
        0.5,
    )
    _assert_result(result, [1, 2], [0, 1, 2], [(0, 1), (1, 2), (1, 2)])


@unittest.skipUnless(importlib.util.find_spec("cudf") is not None, "cuDF is not installed")
def test_cudf_node_quantile_nullable_high_q_half() -> None:
    boundary = 2 ** 53
    chain = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)]
    result = _run_query(
        [boundary + 1, None, boundary + 2, boundary + 3, None, boundary + 4],
        "int64",
        chain,
        0.5,
    )
    _assert_result(result, [3, 5], [2, 3, 4, 5], [(2, 3), (3, 4), (4, 5)])


@unittest.skipUnless(importlib.util.find_spec("cudf") is not None, "cuDF is not installed")
def test_cudf_node_quantile_q0_endpoint() -> None:
    boundary = 2 ** 53
    chain = [(0, 1), (1, 2), (2, 3)]
    result = _run_query(
        [boundary + 1, boundary + 2, boundary + 3, boundary + 4],
        "int64",
        chain,
        0.0,
    )
    _assert_result(result, [0, 1, 2, 3], [0, 1, 2, 3], chain)


@unittest.skipUnless(importlib.util.find_spec("cudf") is not None, "cuDF is not installed")
def test_cudf_node_quantile_q1_endpoint() -> None:
    boundary = 2 ** 53
    chain = [(0, 1), (1, 2), (2, 3)]
    result = _run_query(
        [boundary + 1, boundary + 2, boundary + 3, boundary + 4],
        "int64",
        chain,
        1.0,
    )
    _assert_result(result, [3], [2, 3], [(2, 3)])


@unittest.skipUnless(importlib.util.find_spec("cudf") is not None, "cuDF is not installed")
def test_cudf_node_quantile_inclusive_ties() -> None:
    chain = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)]
    result = _run_query([1, None, 2, 2, None, 4], "int64", chain, 0.5)
    _assert_result(
        result,
        [2, 3, 5],
        [1, 2, 3, 4, 5],
        [(1, 2), (2, 3), (3, 4), (4, 5)],
    )


@unittest.skipUnless(importlib.util.find_spec("cudf") is not None, "cuDF is not installed")
def test_cudf_node_quantile_float_neighbors() -> None:
    chain = [(0, 1), (1, 2), (2, 3)]
    result = _run_query([0.1, 0.2, 0.3, 0.4], "float64", chain, 0.5)
    _assert_result(result, [2, 3], [1, 2, 3], [(1, 2), (2, 3)])


@unittest.skipUnless(importlib.util.find_spec("cudf") is not None, "cuDF is not installed")
def test_cudf_node_quantile_auto_default_matches_pinned_probe_on_off() -> None:
    from unittest.mock import patch

    import cudf
    import graphistry
    import graphistry.compute.gfql_unified as unified

    scores = [1.0, 2.0, 3.0, 2.0]
    edges = [(0, 1), (1, 2), (2, 3), (1, 3)]
    node_ids = list(range(len(scores)))
    nodes = cudf.DataFrame({
        "id": cudf.Series(node_ids, dtype="int64"),
        "score": cudf.Series(scores, dtype="float64"),
    })
    edge_frame = cudf.DataFrame({
        "src": cudf.Series([edge[0] for edge in edges], dtype="int64"),
        "dst": cudf.Series([edge[1] for edge in edges], dtype="int64"),
    })
    graph = graphistry.nodes(nodes, "id").edges(edge_frame, "src", "dst")

    pinned = graph.gfql(QUERY, params={"q": 0.5}, engine="cudf")
    expected = _result_identity(pinned)
    assert expected[0], "pinned cuDF nodeQuantile must select at least one seed"
    for probe in (False, True):
        with patch.object(unified, "_polars_gpu_probe", lambda probe=probe: probe):
            got = graph.gfql(QUERY, params={"q": 0.5})
        assert isinstance(got._nodes, cudf.DataFrame)
        assert isinstance(got._edges, cudf.DataFrame)
        assert _result_identity(got) == expected
