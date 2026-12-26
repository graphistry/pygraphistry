"""An aggregating RETURN that includes a whole node keeps every other column it names."""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd
import pytest

import graphistry

ENGINES = ["pandas", "polars", "cudf", "polars-gpu"]

NODES = pd.DataFrame({"id": [1, 2, 3], "city": ["NY", "SF", "LA"], "age": [10, 20, 30]})
EDGES = pd.DataFrame({"s": [1, 1, 2, 2], "d": [2, 3, 3, 3], "w": [5, 6, 7, 7]})

A = {"a.id": [1, 1, 2], "a.city": ["NY", "NY", "SF"], "a.age": [10, 10, 20]}

QUERIES = [
    ("RETURN a, b.city AS bcity, count(b) AS c ORDER BY c, bcity DESC", {**A, "bcity": ["SF", "LA", "LA"], "c": [1, 1, 2]}),
    ("RETURN count(b) AS c, b.city AS bcity, a ORDER BY c, bcity DESC", {"c": [1, 1, 2], "bcity": ["SF", "LA", "LA"], **A}),
    ("RETURN a, r.w AS w, count(b) AS c ORDER BY w", {**A, "w": [5, 6, 7], "c": [1, 1, 2]}),
    ("RETURN a, b.city AS city, count(b) AS c ORDER BY c, city DESC", {**A, "city": ["SF", "LA", "LA"], "c": [1, 1, 2]}),
    ("RETURN a, b.city AS bcity, count(b) + 1 AS c1 ORDER BY c1, bcity DESC", {**A, "bcity": ["SF", "LA", "LA"], "c1": [2, 2, 3]}),
    ("RETURN a, sum(r.w) * 2 AS twice, count(b) AS c ORDER BY twice", {
        "a.id": [1, 2], "a.city": ["NY", "SF"], "a.age": [10, 20], "twice": [22, 28], "c": [2, 2]}),
    ("RETURN a, a.city, count(b) AS c ORDER BY a.city", {
        "a.id": [1, 2], "a.city": ["NY", "SF"], "a.age": [10, 20], "c": [2, 2]}),
    ("RETURN a, b, r.w AS w, count(r) AS c ORDER BY w", {
        **A, "b.id": [2, 3, 3], "b.city": ["SF", "LA", "LA"], "b.age": [20, 30, 30], "w": [5, 6, 7], "c": [1, 1, 2]}),
]


def _frame(df: pd.DataFrame, engine: str) -> Any:
    if engine in ("polars", "polars-gpu"):
        return pytest.importorskip("polars").from_pandas(df)
    return pytest.importorskip("cudf").from_pandas(df) if engine == "cudf" else df


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("returned,expected", QUERIES, ids=[returned for returned, _ in QUERIES])
def test_whole_node_group_keeps_every_named_column(returned: str, expected: Dict[str, List[Any]], engine: str) -> None:
    if engine == "polars-gpu":
        pytest.importorskip("cudf_polars")
    graph = graphistry.nodes(_frame(NODES, engine), "id").edges(_frame(EDGES, engine), "s", "d")
    result = graph.gfql(f"MATCH (a)-[r]->(b) {returned}", engine=engine)._nodes
    frame = result if isinstance(result, pd.DataFrame) else result.to_pandas()
    assert frame.to_dict("list") == expected
    assert list(frame.columns) == list(expected)
