"""Aggregates over an unmatched OPTIONAL MATCH see its null row, or are rejected (#2845)."""
import pandas as pd
import pytest

import graphistry
from graphistry.compute.exceptions import GFQLValidationError
from graphistry.tests.compute.gfql.engagement import assert_fast_path
from graphistry.tests.gpu_lanes import CUDF_LANE, POLARS_GPU_LANE


_REJECTED = r"unsupported-cypher-query.*for this optional-arm shape"


@pytest.fixture(params=["pandas", "cudf", "polars", "polars-gpu"])
def run(request):
    engine = request.param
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
