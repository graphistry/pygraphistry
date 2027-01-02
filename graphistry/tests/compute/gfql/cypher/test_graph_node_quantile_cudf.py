"""Standalone cuDF public-query checks for graph-scope percentileCont cutoff filters."""
from __future__ import annotations

from collections import Counter
import importlib.util
import unittest


QUERY = (
    "GRAPH { MATCH (s) WITH percentileCont(s.score, $q) AS cutoff "
    "MATCH (n)-[e]-(m) WHERE n.score >= cutoff }"
)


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


def _run_aggregate_query(query, columns, id_col, edges, params):
    import cudf
    import graphistry

    nodes = cudf.DataFrame({
        name: cudf.Series(values, dtype=dtype) for name, (values, dtype) in columns.items()
    })
    edge_frame = cudf.DataFrame({
        "src": cudf.Series([edge[0] for edge in edges], dtype="int64"),
        "dst": cudf.Series([edge[1] for edge in edges], dtype="int64"),
    })
    graph = graphistry.nodes(nodes, id_col).edges(edge_frame, "src", "dst")
    result = graph.gfql(query, params=params, engine="cudf")
    assert isinstance(result._nodes, cudf.DataFrame)
    assert isinstance(result._edges, cudf.DataFrame)
    return result


@unittest.skipUnless(importlib.util.find_spec("cudf") is not None, "cuDF is not installed")
def test_cudf_aggregate_max_equality_ties() -> None:
    query = (
        "GRAPH { MATCH (s) WITH max(s.score) AS cutoff "
        "MATCH (n)-[e]-(m) WHERE n.score = cutoff }"
    )
    result = _run_aggregate_query(
        query,
        {"id": ([0, 1, 2], "int64"), "score": ([1.0, 3.0, 3.0], "float64")},
        "id",
        [(0, 1), (1, 2)],
        {},
    )
    _assert_result(result, [1, 2], [0, 1, 2], [(0, 1), (1, 2)])


@unittest.skipUnless(importlib.util.find_spec("cudf") is not None, "cuDF is not installed")
def test_cudf_aggregate_stdev_vs_stdevp_target() -> None:
    node_columns = {
        "id": ([0, 1], "int64"),
        "spread": ([0.0, 2.0], "float64"),
        "score": ([1.2, 1.5], "float64"),
    }
    sample = _run_aggregate_query(
        "GRAPH { MATCH (s) WITH stDev(s.spread) AS cutoff "
        "MATCH (n)-[e]-(m) WHERE n.score >= cutoff }",
        node_columns, "id", [(0, 1)], {},
    )
    pop = _run_aggregate_query(
        "GRAPH { MATCH (s) WITH stDevP(s.spread) AS cutoff "
        "MATCH (n)-[e]-(m) WHERE n.score >= cutoff }",
        node_columns, "id", [(0, 1)], {},
    )
    _assert_result(sample, [1], [0, 1], [(0, 1)])
    _assert_result(pop, [0, 1], [0, 1], [(0, 1)])


@unittest.skipUnless(importlib.util.find_spec("cudf") is not None, "cuDF is not installed")
def test_cudf_aggregate_reversed_operand_avg() -> None:
    query = (
        "GRAPH { MATCH (s) WITH avg(s.score) AS cutoff "
        "MATCH (n)-[e]-(m) WHERE cutoff <= n.score }"
    )
    result = _run_aggregate_query(
        query,
        {"id": ([0, 1, 2], "int64"), "score": ([1.0, 2.0, 6.0], "float64")},
        "id",
        [(0, 1), (1, 2)],
        {},
    )
    # avg = 3.0; cutoff <= score -> only node 2 (6.0)
    _assert_result(result, [2], [1, 2], [(1, 2)])


@unittest.skipUnless(importlib.util.find_spec("cudf") is not None, "cuDF is not installed")
def test_cudf_graph_percentile_exact_integer_masks() -> None:
    import operator
    import cudf
    import graphistry

    # The observed rounded neighbors 4 and 8 must be present to detect mask drift.
    base = 2**53
    offsets = [1, 4, 5, 5, 5, 8, 9, 9, None]
    values = [None if x is None else base + x for x in offsets]
    nodes = cudf.DataFrame({"id": list(range(9)), "score": cudf.Series(values, dtype="int64")})
    assert nodes["score"].to_arrow().to_pylist() == values
    pairs = [(i, 8) for i in range(8)] + [(1, 8), (2, 8), (5, 8), (6, 8)]
    edges = cudf.DataFrame({"src": [x for x, _ in pairs], "dst": [y for _, y in pairs]})
    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    for q, lower, higher in [(0.25, 4, 5), (0.5, 5, 5), (0.75, 8, 9), (0.99, 9, 9)]:
        for op, cmp, rank in [(">=", operator.ge, higher), ("<", operator.lt, higher),
                              (">", operator.gt, lower), ("<=", operator.le, lower)]:
            query = QUERY.replace(" >= ", " " + op + " ")
            winners = {i for i, x in enumerate(offsets) if x is not None and cmp(x, rank)}
            out = graph.gfql(query, engine="cudf", params={"q": q})
            assert isinstance(out._nodes, cudf.DataFrame) and isinstance(out._edges, cudf.DataFrame)
            ids = out._nodes["id"].to_arrow().to_pylist()
            mask = out._nodes["n"].to_arrow().to_pylist()
            expected_pairs = Counter(e for e in pairs if e[0] in winners)
            assert sorted(ids) == sorted({i for e in expected_pairs for i in e}), (op, q)
            assert mask == [i in winners for i in ids], (op, q)
            actual = zip(out._edges["src"].to_arrow().to_pylist(), out._edges["dst"].to_arrow().to_pylist())
            assert Counter(actual) == expected_pairs, (op, q)


@unittest.skipUnless(importlib.util.find_spec("cudf") is not None, "cuDF is not installed")
def test_cudf_graph_percentile_linear_neighbors() -> None:
    import math
    import cudf
    import graphistry

    for dtype, q, cutoff in [
        ("float32", 0.125, 0.125),
        ("float64", 0.125, float.fromhex("0x1.ffffffffffff0p-4")),
        ("float32", 0.99, float.fromhex("0x1.134395199999ap+3")),
        ("float64", 0.99, float.fromhex("0x1.134395810624dp+3")),
    ]:
        price = cudf.Series([-1.1, 8.7, None, None, None], dtype=dtype)
        rating = [math.nextafter(cutoff, -math.inf), cutoff, cutoff, math.nextafter(cutoff, math.inf), None]
        nodes = cudf.DataFrame({"id": list(range(5)), "price": price, "rating": cudf.Series(rating, dtype="float64")})
        edges = cudf.DataFrame({"src": [0, 1, 1, 2, 3], "dst": [4] * 5})
        graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
        for op, wins in [(">=", [1, 2, 3]), ("=", [1, 2])]:
            query = ("GRAPH { MATCH (s) WITH percentileCont(s.price, $q) AS cutoff "
                     "MATCH (n)-[e]-(m) WHERE n.rating " + op + " cutoff }")
            out = graph.gfql(query, engine="cudf", params={"q": q})
            assert isinstance(out._nodes, cudf.DataFrame) and isinstance(out._edges, cudf.DataFrame)
            ids = out._nodes["id"].to_arrow().to_pylist()
            assert sorted(ids) == wins + [4], (dtype, q, op)
            assert out._nodes["n"].to_arrow().to_pylist() == [i in wins for i in ids]
            actual = zip(out._edges["src"].to_arrow().to_pylist(), out._edges["dst"].to_arrow().to_pylist())
            assert Counter(actual) == Counter((i, 4) for i in wins + [1])
