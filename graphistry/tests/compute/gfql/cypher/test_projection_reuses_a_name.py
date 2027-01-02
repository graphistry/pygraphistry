"""A projection may give the name of an incoming column to another value, also when that value is never null (#3021)."""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd
import pytest

import graphistry

ENGINES = ["pandas", "polars", "cudf", "polars-gpu"]

NODES = pd.DataFrame({"id": [1, 2, 3, 4], "team": ["x", "x", "y", "y"], "age": [10, None, 30, 40]})
EDGES = pd.DataFrame({"s": [1, 2, 3], "d": [2, 3, 4]})

QUERIES = [
    ("MATCH (n) WITH n.age AS age RETURN count(age) AS age", {"age": [3]}),
    ("MATCH (n) WITH n.team AS team, n.age AS age RETURN team, count(age) AS age ORDER BY team", {"team": ["x", "y"], "age": [1, 2]}),
    ("MATCH (n) WITH n.team AS team, count(n) AS c RETURN c AS team", {"team": [2, 2]}),
    ("MATCH (n) WITH n.team AS team, count(n.age) AS c RETURN c AS team, team AS c ORDER BY c", {"team": [1, 2], "c": ["x", "y"]}),
    ("MATCH (n) WITH n.team AS team, n.age AS age WITH team, count(age) AS age WHERE age > 1 RETURN team, age", {"team": ["y"], "age": [2]}),
    ("MATCH (n) WITH n.age AS age RETURN DISTINCT 1 AS age", {"age": [1]}),
    ("UNWIND [5, 5, 6] AS x WITH x, count(*) AS c RETURN c AS x ORDER BY x", {"x": [1, 2]}),
]


def _frame(df: pd.DataFrame, engine: str) -> Any:
    if engine in ("polars", "polars-gpu"):
        return pytest.importorskip("polars").from_pandas(df)
    return pytest.importorskip("cudf").from_pandas(df) if engine == "cudf" else df


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("query,expected", QUERIES, ids=[query for query, _ in QUERIES])
def test_projection_reuses_the_name_of_an_incoming_column(query: str, expected: Dict[str, List[Any]], engine: str) -> None:
    if engine == "polars-gpu":
        pytest.importorskip("cudf_polars")
    graph = graphistry.nodes(_frame(NODES, engine), "id").edges(_frame(EDGES, engine), "s", "d")
    result = graph.gfql(query, engine=engine)._nodes
    frame = result if isinstance(result, pd.DataFrame) else result.to_pandas()
    assert frame.to_dict("list") == expected
