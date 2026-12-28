"""An aggregating RETURN keeps the column order written in the query (#2968)."""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd
import pytest

import graphistry
from graphistry.tests.compute.gfql.engagement import fast_path_decisions

ENGINES = ["pandas", "polars", "cudf", "polars-gpu"]

NODES = pd.DataFrame({"id": [1, 2, 3], "city": ["NY", "SF", "NY"], "age": [10, 20, 30]})
EDGES = pd.DataFrame({"s": [1, 1, 2], "d": [2, 3, 3], "w": [1, 2, 3]})

QUERIES = [
    ("MATCH (n) RETURN count(n) AS c, n.city AS city", ["c", "city"]),
    ("MATCH (n) RETURN n.city AS city, count(n) AS c", ["city", "c"]),
    ("MATCH (n) RETURN count(n) AS c, n.city AS city, sum(n.age) AS s", ["c", "city", "s"]),
    ("MATCH (n) RETURN count(n) AS c, n.city AS city ORDER BY city", ["c", "city"]),
    ("MATCH (n) RETURN sum(n.age) AS s, n.city AS city ORDER BY s DESC LIMIT 1", ["s", "city"]),
    ("MATCH (n) RETURN count(n) + 1 AS c1, n.city AS city", ["c1", "city"]),
    ("MATCH (n) RETURN count(n) + 1 AS c1, n.city AS city, sum(n.age) AS s", ["c1", "city", "s"]),
    ("MATCH (n) RETURN DISTINCT count(n) AS c, n.city AS city", ["c", "city"]),
    ("MATCH (n) RETURN count(n) + 1 AS c1, sum(n.age) AS s", ["c1", "s"]),
    ("MATCH (a)-[r]->(b) RETURN count(b) AS c, a.city AS city", ["c", "city"]),
    ("MATCH (a)-[r]->(b) RETURN sum(r.w) AS s, a.id AS id, b.city AS city", ["s", "id", "city"]),
    ("MATCH (a) OPTIONAL MATCH (a)-[r]->(b) RETURN count(b) AS c, a.id AS id", ["c", "id"]),
    ("MATCH (n) WITH n.city AS city, n.age AS age RETURN max(age) AS m, city", ["m", "city"]),
    ("MATCH (n) WITH n.city AS city, n.age AS age RETURN max(age) + 1 AS m, city", ["m", "city"]),
    ("MATCH (n) WITH n RETURN count(n) AS c, n.city AS city", ["c", "city"]),
    ("MATCH (n) WITH count(n) AS c, n.city AS city RETURN c, city", ["c", "city"]),
    ("UNWIND [1, 1, 2] AS x RETURN count(x) AS c, x", ["c", "x"]),
    ("MATCH (n) WHERE n.age > 99 RETURN count(n) + 1 AS c1, sum(n.age) AS s", ["c1", "s"]),
    ("MATCH (n) WHERE n.age > 99 RETURN count(n) AS c, n.city AS city", ["c", "city"]),
    ("MATCH (n) RETURN count(*), n.city", ["count(*)", "n.city"]),
    ("MATCH (n) RETURN count(n) AS `n people`, n.city AS `the city`", ["n people", "the city"]),
    ("MATCH (n) RETURN count(n) AS c, n", ["c", "n"]),
    ("MATCH (a)-[r]->(b) RETURN sum(r.w) AS s, a, count(b) AS c", ["s", "a.id", "a.city", "a.age", "c"]),
]

# (aggregate written last, aggregate written first): the same rows, served by the same fast path.
FAST_PATH_PAIRS = [
    (
        "MATCH (a {city: 'NY'})-[{w: 1}]->(b) RETURN b.city AS city, count(*) AS c ORDER BY city LIMIT 2",
        "MATCH (a {city: 'NY'})-[{w: 1}]->(b) RETURN count(*) AS c, b.city AS city ORDER BY city LIMIT 2",
    ),
    (
        "MATCH (n) RETURN n.city AS city, count(n) AS c ORDER BY city",
        "MATCH (n) RETURN count(n) AS c, n.city AS city ORDER BY city",
    ),
    (
        "MATCH (a)-[r1]->(b)<-[r2]-(c) WHERE r1.d = r2.d RETURN r1.w AS w, count(*) AS c ORDER BY w",
        "MATCH (a)-[r1]->(b)<-[r2]-(c) WHERE r1.d = r2.d RETURN count(*) AS c, r1.w AS w ORDER BY w",
    ),
]


# A RETURN after a grouped WITH that computes, renames or repeats a column is not a reorder.
PROJECTIONS_AFTER_WITH = [
    ("RETURN city, c, c + 1 AS d", {"city": ["NY", "SF"], "c": [2, 1], "d": [3, 2]}),
    ("RETURN c, city, 7 AS d", {"c": [2, 1], "city": ["NY", "SF"], "d": [7, 7]}),
    ("RETURN city, c, city AS city2", {"city": ["NY", "SF"], "c": [2, 1], "city2": ["NY", "SF"]}),
    ("RETURN c", {"c": [2, 1]}),
    ("RETURN c, city", {"c": [2, 1], "city": ["NY", "SF"]}),
]


def _frame(df: pd.DataFrame, engine: str) -> Any:
    if engine in ("polars", "polars-gpu"):
        return pytest.importorskip("polars").from_pandas(df)
    return pytest.importorskip("cudf").from_pandas(df) if engine == "cudf" else df


def _graph(engine: str) -> Any:
    if engine == "polars-gpu":
        pytest.importorskip("cudf_polars")
    return graphistry.nodes(_frame(NODES, engine), "id").edges(_frame(EDGES, engine), "s", "d")


def _records(result: Any) -> List[Dict[str, Any]]:
    frame = result if isinstance(result, pd.DataFrame) else result.to_pandas()
    return frame.to_dict("records")


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("query,expected", QUERIES, ids=[query for query, _ in QUERIES])
def test_aggregating_return_keeps_written_column_order(query: str, expected: List[str], engine: str) -> None:
    assert list(_graph(engine).gfql(query, engine=engine)._nodes.columns) == expected


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("keys_first,aggregate_first", FAST_PATH_PAIRS, ids=["one-hop", "one-node", "two-hop"])
def test_written_order_keeps_rows_and_fast_path(keys_first: str, aggregate_first: str, engine: str) -> None:
    graph = _graph(engine)
    expected = graph.gfql(keys_first, engine=engine)._nodes
    actual = graph.gfql(aggregate_first, engine=engine)._nodes
    assert list(actual.columns) == list(expected.columns)[::-1]
    assert _records(actual) == _records(expected)
    assert fast_path_decisions(graph, aggregate_first, engine=engine) == fast_path_decisions(graph, keys_first, engine=engine)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("match,group", [
    ("MATCH (n)", "WITH n.city AS city, count(n) AS c"),
    ("MATCH (a)-[{w: 1}]->(n)", "WITH n.city AS city, count(n) AS c"),
], ids=["one-node", "one-hop"])
@pytest.mark.parametrize("returned,expected", PROJECTIONS_AFTER_WITH, ids=[returned for returned, _ in PROJECTIONS_AFTER_WITH])
def test_projection_after_a_grouped_with_keeps_every_column(
    match: str, group: str, returned: str, expected: Dict[str, List[Any]], engine: str,
) -> None:
    result = _graph(engine).gfql(f"{match} {group} ORDER BY city LIMIT 2 {returned}", engine=engine)._nodes
    frame = result if isinstance(result, pd.DataFrame) else result.to_pandas()
    assert list(frame.columns) == list(expected)
    if match == "MATCH (n)":
        assert frame.to_dict("list") == expected
