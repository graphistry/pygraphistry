"""An aggregate returned next to a node keeps its value when its name is also a property of that node (#2984)."""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd
import pytest

import graphistry

ENGINES = ["pandas", "polars", "cudf", "polars-gpu"]

NODES = pd.DataFrame({"id": [1, 2, 3], "city": ["NY", "SF", "LA"], "age": [10, 20, 30]})
EDGES = pd.DataFrame({"s": [1, 1, 2], "d": [2, 3, 3], "w": [5, 6, 7]})

QUERIES = [
    ("MATCH (a)-[r]->(b) RETURN a, count(b) AS city ORDER BY city", {"city": [1, 2]}),
    ("MATCH (a)-[r]->(b) RETURN a, count(b) AS id ORDER BY id", {"id": [1, 2]}),
    ("MATCH (a)-[r]->(b) RETURN a, sum(r.w) AS age, max(b.age) AS city ORDER BY age", {"age": [7, 11], "city": [30, 30]}),
    ("MATCH (a)-[r]->(b) RETURN a, count(b) AS n ORDER BY n", {"n": [1, 2]}),
]


def _frame(df: pd.DataFrame, engine: str) -> Any:
    if engine in ("polars", "polars-gpu"):
        return pytest.importorskip("polars").from_pandas(df)
    return pytest.importorskip("cudf").from_pandas(df) if engine == "cudf" else df


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("query,expected", QUERIES, ids=[query for query, _ in QUERIES])
def test_aggregate_named_like_a_node_property_keeps_its_value(query: str, expected: Dict[str, List[int]], engine: str) -> None:
    if engine == "polars-gpu":
        pytest.importorskip("cudf_polars")
    graph = graphistry.nodes(_frame(NODES, engine), "id").edges(_frame(EDGES, engine), "s", "d")
    result = graph.gfql(query, engine=engine)._nodes
    frame = result if isinstance(result, pd.DataFrame) else result.to_pandas()
    assert {name: frame[name].tolist() for name in expected} == expected
    assert frame["a.city"].tolist() == ["SF", "NY"]
