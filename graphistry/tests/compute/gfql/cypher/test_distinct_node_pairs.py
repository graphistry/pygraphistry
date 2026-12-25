"""``WITH DISTINCT a, b`` yields node pairs, however many relationships join them."""
from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd
import pytest

import graphistry

ENGINES = ["pandas", "polars"]
# two parallel relationships 1->2 and one 2->3
EDGES: Dict[str, Dict[str, List[int]]] = {
    "no-property": {},
    "equal-property": {"w": [5, 5, 5]},
    "different-property": {"w": [5, 6, 7]},
    "edge-id": {"eid": [7, 8, 9]},
}


def _graph(engine: str, properties: str) -> Any:
    edges = pd.DataFrame({"src": [1, 1, 2], "dst": [2, 2, 3], **EDGES[properties]})
    nodes = pd.DataFrame({"id": [1, 2, 3]})
    if engine == "polars":
        pl = pytest.importorskip("polars")
        edges, nodes = pl.from_pandas(edges), pl.from_pandas(nodes)
    return graphistry.edges(edges, "src", "dst", edge="eid" if "eid" in EDGES[properties] else None).nodes(nodes, "id")


def _values(graph: Any, query: str, engine: str) -> List[int]:
    frame = graph.gfql(query, engine=engine)._nodes
    if not isinstance(frame, pd.DataFrame):
        frame = frame.to_pandas()
    return sorted(int(value) for value in frame["v"].tolist())


@pytest.mark.parametrize("properties", list(EDGES))
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize(
    "query,expected",
    [
        ("MATCH (a)-[r]->(b) WITH DISTINCT a, b RETURN count(*) AS v", [2]),
        ("MATCH (a)-[]->(b) WITH DISTINCT a, b RETURN count(*) AS v", [2]),
        ("MATCH (a)-[r]->(b) WITH DISTINCT a, b RETURN a.id AS v", [1, 2]),
        ("MATCH (a)-[r]->(b)-[s]->(c) WITH DISTINCT a, c RETURN count(*) AS v", [1]),
        ("MATCH (a)-[r]->(b)-[s]->(c) WITH DISTINCT a, b, c RETURN count(*) AS v", [1]),
    ],
    ids=["pair-count", "anonymous-relationship", "pair-ids", "two-hop-ends", "three-aliases"],
)
def test_with_distinct_over_node_aliases_ignores_the_relationships(
    engine: str, query: str, expected: List[int], properties: str
) -> None:
    assert _values(_graph(engine, properties), query, engine) == expected
