"""Aggregates over an unmatched OPTIONAL MATCH see its null row, or are rejected (#2845)."""
import numpy as np
import pandas as pd
import pytest

import graphistry
from graphistry.compute.exceptions import GFQLValidationError
from graphistry.tests.compute.gfql.engagement import assert_fast_path
from graphistry.tests.gpu_lanes import CUDF_LANE, POLARS_GPU_LANE


_REJECTED = r"unsupported-cypher-query.*for this optional-arm shape"


def _runner(engine):
    """Build a query runner over a three-node graph where only node 1 has outgoing edges."""
    if engine in {"polars", "polars-gpu"}:
        pytest.importorskip("polars", reason=f"{engine} engine lane requires Polars")
    if engine == "cudf" and not CUDF_LANE:
        pytest.skip("cudf tests need TEST_CUDF=1")
    if engine == "polars-gpu" and not POLARS_GPU_LANE:
        pytest.skip("requires actual polars-gpu")
    nodes = pd.DataFrame({"id": [1, 2, 3], "x": [0, 5, 5]})
    edges = pd.DataFrame({"s": [1, 1], "d": [2, 3]})
    if engine == "cudf":
        import cudf
        nodes, edges = cudf.from_pandas(nodes), cudf.from_pandas(edges)
    elif engine in {"polars", "polars-gpu"}:
        import polars as pl
        nodes, edges = pl.from_pandas(nodes), pl.from_pandas(edges)
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")

    def _run(query):
        frame = g.gfql(query, engine=engine)._nodes
        if hasattr(frame, "to_pandas"):
            frame = frame.to_pandas()
        return frame.to_dict("records")

    return _run


@pytest.fixture(params=["pandas", "cudf", "polars", "polars-gpu"])
def run(request):
    return _runner(request.param)


@pytest.fixture(params=["pandas", "cudf"])
def run_path(request):
    """Polars has no shortestPath support, so these queries run on the pandas-like engines only."""
    return _runner(request.param)


def _plain(rows):
    """Turn NaN into None and arrays into lists, so rows compare by value."""
    def value(cell):
        if isinstance(cell, (list, tuple, np.ndarray)):
            return list(cell)
        return None if pd.isna(cell) else cell
    return [{key: value(cell) for key, cell in row.items()} for row in rows]


@pytest.mark.parametrize("match,rows", [
    ("(a {id: 2})-[r]->(b)", 1),
    ("(a {id: 1})-[r]->(b)", 2),
    ("(a)-[r]->(b) WHERE b.x > 9", 1),
    ("(n {id: 9})", 1),
    ("(n)", 3),
    ("(a {id: 2})-->(b)-->(c)", 1),
    ("(a)-->(b)-->(c)", 1),
    ("(a {id: 1})-->(b)<--(c)", 1),
])
def test_count_star_over_a_leading_optional_match(run, match, rows):
    assert run(f"OPTIONAL MATCH {match} RETURN count(*) AS c") == [{"c": rows}]
    assert run(f"OPTIONAL MATCH {match} RETURN count(*) > 1 AS many") == [{"many": rows > 1}]
    assert run(f"OPTIONAL MATCH {match} RETURN count(*) AS c SKIP 1") == []
    assert run(f"OPTIONAL MATCH {match} RETURN count(*)") == [{"count(*)": rows}]


def test_aggregates_that_skip_nulls_keep_their_results(run):
    assert run("OPTIONAL MATCH (a {id: 2})-[r]->(b) RETURN count(b) AS c, count(*) AS s") == [{"c": 0, "s": 1}]
    assert run("MATCH (a {id: 2}) OPTIONAL MATCH (a)-[r]->(b) UNWIND [1, 2] AS u RETURN count(b) AS c") == [{"c": 0}]
    assert run("MATCH (a {id: 1}) UNWIND [1, 2] AS u RETURN count(*) AS c") == [{"c": 2}]


@pytest.mark.parametrize("query", [
    "OPTIONAL MATCH (a {id: 2})-[r]->(b) RETURN count(true) AS c",
    "OPTIONAL MATCH (a {id: 2})-[r]->(b) UNWIND [1] AS u RETURN count(*) AS c",
    "MATCH (a {id: 2}) OPTIONAL MATCH (a)-[r]->(b) UNWIND [1] AS u RETURN count(*) AS c",
    "MATCH (a {id: 2}) OPTIONAL MATCH (a)-[r]->(b) UNWIND [1] AS u RETURN count(u) AS c",
    "UNWIND [1] AS x MATCH (a {id: 2}) OPTIONAL MATCH (a)-->(b) RETURN count(a) > 0 AS present",
    "OPTIONAL MATCH (a) WHERE a.id = 3 MATCH (a)-->(b) WHERE b.id > 0 RETURN count(b) AS c",
])
def test_shapes_that_would_lose_the_null_row_are_rejected(run, query):
    with pytest.raises(GFQLValidationError, match=_REJECTED):
        run(query)


def test_grouped_aggregates_over_a_matched_leading_optional_match_keep_working(run):
    query = "OPTIONAL MATCH (n) RETURN n.x AS x, count(n) AS c, count(*) AS s, count(true) AS t ORDER BY x"
    assert run(query) == [{"x": 0, "c": 1, "s": 1, "t": 1}, {"x": 5, "c": 2, "s": 2, "t": 2}]


@pytest.mark.parametrize("keyword,edges,count", [
    ("OPTIONAL MATCH", [(1, 2), (1, 3), (2, 3), (3, 2)], 4),
    ("OPTIONAL MATCH", [(1, 2), (1, 3)], 1),
    ("MATCH", [(1, 2), (1, 3)], 0),
])
def test_two_hop_count_star_counts_matches_or_the_null_row(keyword, edges, count):
    g = graphistry.nodes(pd.DataFrame({"id": [1, 2, 3]}), "id").edges(pd.DataFrame(edges, columns=["s", "d"]), "s", "d")
    query = f"{keyword} (a)-->(b)-->(c) RETURN count(*) AS c"
    assert g.gfql(query, engine="pandas")._nodes.to_dict("records") == [{"c": count}]


@pytest.mark.route_engaged("cypher-fast")
@pytest.mark.parametrize("keyword", ["OPTIONAL MATCH", "MATCH"])
def test_two_hop_count_star_uses_the_fast_path(keyword):
    g = graphistry.nodes(pd.DataFrame({"id": [1, 2, 3]}), "id").edges(pd.DataFrame({"s": [1, 1], "d": [2, 3]}), "s", "d")
    assert_fast_path(g, f"{keyword} (a)-->(b)-->(c) RETURN count(*) AS c", "two_hop_count", served=True)


def test_a_null_empty_row_does_not_affect_a_plain_match(run):
    assert run("MATCH (a) RETURN NOT (max(a.x) > 9) AS v") == [{"v": True}]


def test_match_after_a_leading_optional_match_drops_the_null_row(run):
    assert run("OPTIONAL MATCH (a {id: 1}) MATCH (a)-->(b) RETURN count(*) AS c") == [{"c": 2}]
    assert run("OPTIONAL MATCH (a {id: 99}) MATCH (a)-->(b) RETURN count(*) AS c") == [{"c": 0}]
    assert run("OPTIONAL MATCH (a {id: 1}) MATCH (a)-->(b) RETURN a.id AS k, count(b) AS c") == [{"k": 1, "c": 2}]


def test_grouped_aggregates_over_unwound_constants_keep_working(run):
    query = "OPTIONAL MATCH (n) UNWIND [1, 2] AS u RETURN u, count(n) AS c ORDER BY u"
    assert run(query) == [{"u": 1, "c": 3}, {"u": 2, "c": 3}]


@pytest.mark.parametrize("match,count", [("(n)", 3), ("(n {id: 99})", 0), ("(n {id: 3})", 0)])
def test_unwinding_a_list_of_the_optional_node_loses_no_row(match, count):
    nodes = pd.DataFrame({"id": [1, 2, 3], "tags": [["p", "q"], ["p"], []]})
    g = graphistry.nodes(nodes, "id").edges(pd.DataFrame({"s": [1], "d": [2]}), "s", "d")
    out = g.gfql(f"OPTIONAL MATCH {match} UNWIND n.tags AS t RETURN count(*) AS c", engine="pandas")._nodes
    assert out.to_dict("records") == [{"c": count}]


def test_optional_match_after_with_keeps_its_own_null_extension(run):
    prefix = "MATCH (a) WITH a, a.id AS i OPTIONAL MATCH (a)-->(b)"
    assert run(f"{prefix} RETURN i, count(b) AS c ORDER BY i") == [{"i": 1, "c": 2}, {"i": 2, "c": 0}, {"i": 3, "c": 0}]
    assert run(f"{prefix} RETURN i, count(*) AS c ORDER BY i") == [{"i": 1, "c": 2}, {"i": 2, "c": 1}, {"i": 3, "c": 1}]


_UNMATCHED = "OPTIONAL MATCH (a {id: 2})-[r]->(b)"


@pytest.mark.parametrize("returns,row", [
    ("b.x AS k, count(*) AS c", {"k": None, "c": 1}),
    ("b.x AS k, count(true) AS c", {"k": None, "c": 1}),
    ("b.x AS k, count(b) AS c", {"k": None, "c": 0}),
    ("b.x AS k, count(b.id) AS c", {"k": None, "c": 0}),
    ("b.x AS k, count(DISTINCT b.id) AS c", {"k": None, "c": 0}),
    ("a.x AS k, count(b) AS c", {"k": None, "c": 0}),
    ("b.x AS k, sum(b.id) AS s, collect(b.id) AS l, max(b.id) AS m", {"k": None, "s": 0, "l": [], "m": None}),
    ("b.x AS k, sum(coalesce(b.id, 7)) AS s", {"k": None, "s": 7}),
    ("b.x AS k, count(*) + 1 AS c", {"k": None, "c": 2}),
    ("b.x, count(*)", {"b.x": None, "count(*)": 1}),
    ("coalesce(b.x, 'none') AS k, count(*) AS c", {"k": "none", "c": 1}),
    ("b.x IS NULL AS k, count(*) AS c", {"k": True, "c": 1}),
    ("labels(b) AS k, count(*) AS c", {"k": None, "c": 1}),
    ("1 AS k, count(*) AS c", {"k": 1, "c": 1}),
    ("b.x AS k, count(*) AS c ORDER BY c DESC LIMIT 5", {"k": None, "c": 1}),
])
def test_grouped_aggregates_over_an_unmatched_leading_optional_match(run, returns, row):
    assert _plain(run(f"{_UNMATCHED} RETURN {returns}")) == [row]


@pytest.mark.parametrize("match,key", [
    ("(n {id: 9})", "n.x"),
    ("(n) WHERE n.x > 99", "n.x"),
    ("(a)-[r]->(b) WHERE b.x > 99", "b.x"),
    ("(a)-->(b)-->(c)", "c.x"),
    ("(a {id: 2})-[r]->(b)", "r.d"),
])
def test_every_unmatched_pattern_yields_one_null_group(run, match, key):
    rows = _plain(run(f"OPTIONAL MATCH {match} RETURN {key} AS k, count(*) AS c"))
    assert rows == [{"k": None, "c": 1}]
    assert isinstance(rows[0]["c"], (int, np.integer))


def test_grouping_by_an_unmatched_whole_node():
    out = _plain(_runner("pandas")("OPTIONAL MATCH (n {id: 9}) RETURN n, count(*) AS c, count(n) AS m"))
    assert out == [{"n": None, "c": 1, "m": 0}]


@pytest.mark.parametrize("page", ["SKIP 1", "LIMIT 0"])
def test_paging_can_drop_the_null_group(run, page):
    assert run(f"{_UNMATCHED} RETURN b.x AS k, count(*) AS c {page}") == []


def test_grouped_aggregates_without_a_null_row_are_unchanged(run):
    assert run("MATCH (a {id: 2})-[r]->(b) RETURN b.x AS k, count(*) AS c") == []
    assert run("OPTIONAL MATCH (a {id: 1})-[r]->(b) RETURN b.x AS k, count(*) AS c") == [{"k": 5, "c": 2}]


@pytest.mark.route_engaged("cypher-fast")
@pytest.mark.parametrize("label,row", [("Tag", {"k": 5, "c": 2}), ("Gone", {"k": None, "c": 0})])
def test_grouped_count_fast_path_also_yields_the_null_group(label, row):
    nodes = pd.DataFrame({"id": [1, 2, 3], "x": [0, 5, 5], "label__Tag": [False, True, True], "label__Gone": [False] * 3})
    g = graphistry.nodes(nodes, "id").edges(pd.DataFrame({"s": [1, 1], "d": [2, 3]}), "s", "d")
    query = f"OPTIONAL MATCH (a)-->(b:{label}) RETURN b.x AS k, count(a) AS c"
    assert_fast_path(g, query, "single_hop_grouped_aggregate", served=True)
    assert _plain(g.gfql(query, engine="pandas")._nodes.to_dict("records")) == [row]


_NO_PATH = "OPTIONAL MATCH p = shortestPath((a {id: 2})-[*]->(b {id: 3}))"


@pytest.mark.parametrize("returns,row", [
    ("count(*) AS c", {"c": 1}),
    ("count(true) AS c", {"c": 1}),
    ("count(b) AS c", {"c": 0}),
    ("count(a) AS c, count(*) AS s", {"c": 0, "s": 1}),
    ("count(length(p)) AS c", {"c": 0}),
    ("count(b) > 0 AS found", {"found": False}),
    ("sum(b.x) AS s, collect(b.x) AS l", {"s": 0, "l": []}),
    ("sum(coalesce(b.x, 7)) AS s", {"s": 7}),
    ("b.x AS k, count(*) AS c", {"k": None, "c": 1}),
    ("length(p) AS k, count(*) AS c", {"k": None, "c": 1}),
    ("b, count(*) AS c", {"b": None, "c": 1}),
    ("DISTINCT b.x AS k", {"k": None}),
    ("a.id AS a, b.id AS b, length(p) AS hops, p IS NULL AS missing",
     {"a": None, "b": None, "hops": None, "missing": True}),
])
def test_leading_optional_shortest_path_without_a_path_is_one_null_row(run_path, returns, row):
    assert _plain(run_path(f"{_NO_PATH} RETURN {returns}")) == [row]
    missing_endpoint = "OPTIONAL MATCH p = shortestPath((a {id: 9})-[*]->(b {id: 3}))"
    assert _plain(run_path(f"{missing_endpoint} RETURN {returns}")) == [row]


def test_leading_optional_shortest_path_counts_only_connected_pairs(run_path):
    match = "OPTIONAL MATCH p = shortestPath((a)-[*1..]->(b))"
    assert run_path(f"{match} RETURN count(*) AS c, count(b) AS b") == [{"c": 2, "b": 2}]
    assert run_path(f"{match} RETURN a.id AS a, count(*) AS c") == [{"a": 1, "c": 2}]
    assert run_path(f"{match} RETURN a.id AS a, b.id AS b ORDER BY b") == [{"a": 1, "b": 2}, {"a": 1, "b": 3}]


def test_where_on_a_leading_optional_shortest_path_can_leave_the_null_row(run_path):
    match = "OPTIONAL MATCH p = shortestPath((a {id: 1})-[*]->(b {id: 3})) WHERE length(p) = 99"
    assert run_path(f"{match} RETURN count(*) AS c, count(b) AS b") == [{"c": 1, "b": 0}]


@pytest.mark.parametrize("returns", [
    "count(*) AS c", "count(b) AS c", "sum(b.x) AS c", "count(b) > 0 AS c", "a.x AS k, count(length(p)) AS c",
    "sum(coalesce(length(p), 7)) AS c",
])
def test_aggregates_over_an_endpoint_the_optional_path_introduces_are_rejected(run_path, returns):
    with pytest.raises(GFQLValidationError, match=_REJECTED):
        run_path(f"MATCH (a {{id: 2}}) OPTIONAL MATCH p = shortestPath((a)-[*]->(b {{id: 3}})) RETURN {returns}")


@pytest.mark.parametrize("source,count", [(1, 1), (2, 0)])
def test_aggregates_that_read_only_the_path_keep_working(run_path, source, count):
    match = f"MATCH (a {{id: {source}}}) OPTIONAL MATCH p = shortestPath((a)-[*]->(b {{id: 3}}))"
    assert run_path(f"{match} RETURN count(length(p)) AS c") == [{"c": count}]


def test_optional_shortest_path_between_bound_endpoints_keeps_both_nodes(run_path):
    match = "MATCH (a {id: 2}), (b {id: 3}) OPTIONAL MATCH p = shortestPath((a)-[*]->(b))"
    assert run_path(f"{match} RETURN count(b) AS b, count(*) AS s, count(length(p)) AS p") == [{"b": 1, "s": 1, "p": 0}]
    assert run_path(f"{match} RETURN b.x AS k, count(*) AS c") == [{"k": 5, "c": 1}]
