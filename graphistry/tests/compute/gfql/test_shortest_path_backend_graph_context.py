"""Per-call shortest-path backend must survive Cypher graph contexts (#2667)."""

from __future__ import annotations

import pandas as pd
import pytest

import graphistry
from graphistry.compute import gfql_unified
from graphistry.compute.gfql.same_path import native_shortest_path


def _graph():
    return graphistry.nodes(
        pd.DataFrame({"id": ["p1", "p2", "p3"], "label__Person": [True] * 3}),
        "id",
    ).edges(
        pd.DataFrame(
            {
                "s": ["p1", "p2"],
                "d": ["p2", "p3"],
                "type": ["KNOWS", "KNOWS"],
            }
        ),
        "s",
        "d",
    )


def _record_backend(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    seen: list[str] = []

    def skip_native(*args, **kwargs):
        seen.append(kwargs["backend"])
        return None

    monkeypatch.setattr(native_shortest_path, "try_native_shortest_path", skip_native)
    return seen


def test_graph_query_constructor_preserves_bfs_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    graph = _graph()
    seen: list[str] = []
    execute_graph_query = gfql_unified._execute_graph_query

    def record_dispatch_backend(base_graph, compiled, **kwargs):
        seen.append(base_graph._gfql_shortest_path_backend)
        return execute_graph_query(base_graph, compiled, **kwargs)

    monkeypatch.setattr(gfql_unified, "_execute_graph_query", record_dispatch_backend)

    graph.gfql(
        "GRAPH { MATCH path = shortestPath((a:Person {id:'p1'})-[:KNOWS*]-(b:Person {id:'p3'})) }",
        engine="pandas",
        shortest_path_backend="bfs",
    )

    # Graph-valued constructors do not produce scalar hop counts; pin the
    # backend on their dispatch graph, while the row-query case below pins the
    # value at try_native_shortest_path itself.
    assert seen == ["bfs"]
    assert graph._gfql_shortest_path_backend == "auto"


def test_graph_binding_and_use_preserve_bfs_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    graph = _graph()
    seen = _record_backend(monkeypatch)

    result = graph.gfql(
        """
        GRAPH g = GRAPH { MATCH (x:Person)-[r:KNOWS]->(y:Person) }
        USE g
        MATCH (a:Person {id:'p1'}), (b:Person {id:'p3'})
        OPTIONAL MATCH path = shortestPath((a)-[:KNOWS*]-(b))
        RETURN length(path) AS hops
        """,
        engine="pandas",
        shortest_path_backend="bfs",
    )

    assert result._nodes.to_dict(orient="records") == [{"hops": 2}]
    assert seen == ["bfs"]
    assert graph._gfql_shortest_path_backend == "auto"
