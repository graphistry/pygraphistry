"""``MATCH (a) OPTIONAL MATCH (a)-[r]->(b)`` returns every row and real nodes when ``RETURN`` names a whole node."""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd
import pytest

import graphistry

ENGINES = ["pandas", "polars", "cudf", "polars-gpu"]

NODES = pd.DataFrame({"id": [1, 2, 3], "city": ["NY", "SF", "LA"]})
EDGES = pd.DataFrame({"s": [1, 1, 2], "d": [2, 3, 3], "w": [5, 6, 7]})

# One row per edge, then node 3, which has no edge.
A = {"a.id": [1, 1, 2, 3], "a.city": ["NY", "NY", "SF", "LA"]}
B = {"b.id": [2, 3, 3, None], "b.city": ["SF", "LA", "LA", None]}

QUERIES = [
    ("MATCH (a) OPTIONAL MATCH (a)-[r]->(b) RETURN a, b", {**A, **B}),
    ("MATCH (a) OPTIONAL MATCH (a)-[r]->(b) RETURN b", B),
    ("MATCH (a) OPTIONAL MATCH (a)-[r]->(b) RETURN a", A),
    ("MATCH (a) OPTIONAL MATCH (a)-[r]->(b) RETURN b.city AS bcity, a", {"bcity": B["b.city"], **A}),
    ("MATCH (a) OPTIONAL MATCH (a)-[r]->(b) RETURN a, r.w AS w", {**A, "w": [5, 6, 7, None]}),
    ("MATCH (a) OPTIONAL MATCH (a)-[r]->(b) RETURN a, a.city AS c", {**A, "c": A["a.city"]}),
    ("MATCH (a) WITH a OPTIONAL MATCH (a)-[r]->(b) RETURN a, b.city AS bcity", {**A, "bcity": B["b.city"]}),
    ("MATCH (a {id: 1}) OPTIONAL MATCH (a)-[r]->(b) RETURN a, b", {
        "a.id": [1, 1], "a.city": ["NY", "NY"], "b.id": [2, 3], "b.city": ["SF", "LA"]}),
    ("MATCH (a {id: 3}) OPTIONAL MATCH (a)-[r]->(b) RETURN a, b", {
        "a.id": [3], "a.city": ["LA"], "b.id": [None], "b.city": [None]}),
    ("MATCH (a) OPTIONAL MATCH (a)-[r]->(b) RETURN DISTINCT b", {
        "b.id": [2, 3, None], "b.city": ["SF", "LA", None]}),
    ("MATCH (a) OPTIONAL MATCH (a)-[r]->(b) WHERE r.w > 5 RETURN a, b", {
        "a.id": [1, 2, 3], "a.city": ["NY", "SF", "LA"], "b.id": [3, 3, None], "b.city": ["LA", "LA", None]}),
    ("MATCH (a {id: 1}) OPTIONAL MATCH (a)-[r]-(b) WHERE b.id = 9 RETURN a, b", {
        "a.id": [1], "a.city": ["NY"], "b.id": [None], "b.city": [None]}),
]


def _frame(df: pd.DataFrame, engine: str) -> Any:
    if engine in ("polars", "polars-gpu"):
        return pytest.importorskip("polars").from_pandas(df)
    return pytest.importorskip("cudf").from_pandas(df) if engine == "cudf" else df


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("query,expected", QUERIES, ids=[query for query, _ in QUERIES])
def test_every_row_with_the_nodes_themselves(query: str, expected: Dict[str, List[Any]], engine: str) -> None:
    if engine == "polars-gpu":
        pytest.importorskip("cudf_polars")
    graph = graphistry.nodes(_frame(NODES, engine), "id").edges(_frame(EDGES, engine), "s", "d")
    result = graph.gfql(query, engine=engine)._nodes
    frame = result if isinstance(result, pd.DataFrame) else result.to_pandas()
    assert list(frame.columns) == list(expected)
    rows = frame.astype(object).where(frame.notna(), None).values.tolist()
    assert sorted(rows, key=str) == sorted(map(list, zip(*expected.values())), key=str)
