"""shortestPath parity pins.

Conformance note (#1903 item 6): openCypher drops the row when a PLAIN-MATCH
shortestPath finds no path; only OPTIONAL MATCH null-extends. The disconnected
cases here therefore spell the LDBC IC13 idiom with OPTIONAL MATCH (as the LDBC
reference query itself does), keeping the null-row plumbing these tests pin.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional, cast

import pandas as pd
import pytest

from graphistry.compute.exceptions import GFQLValidationError
from graphistry.compute.gfql.cypher import compile_cypher, parse_cypher
from graphistry.tests.test_compute import CGFull


class _CypherTestGraph(CGFull):
    _dgl_graph = None

    def search_graph(
        self,
        query: str,
        scale: float = 0.5,
        top_n: int = 100,
        thresh: float = 5000,
        broader: bool = False,
        inplace: bool = False,
    ):
        raise NotImplementedError

    def search(self, query: str, cols=None, thresh: float = 5000, fuzzy: bool = True, top_n: int = 10):
        raise NotImplementedError

    def embed(self, relation: str, *args, **kwargs):
        raise NotImplementedError


def _mk_graph(nodes_df: pd.DataFrame, edges_df: pd.DataFrame) -> _CypherTestGraph:
    return cast(_CypherTestGraph, _CypherTestGraph().nodes(nodes_df, "id").edges(edges_df, "s", "d"))


def _mk_empty_graph() -> _CypherTestGraph:
    return _mk_graph(pd.DataFrame({"id": []}), pd.DataFrame({"s": [], "d": []}))

@pytest.mark.parametrize(
    "query",
    [
        "MATCH path = allShortestPaths((a)-[:KNOWS*]-(b)) RETURN length(path)",
    ],
)
def test_string_cypher_failfast_rejects_shortest_path(query: str) -> None:
    """allShortestPaths remains out of scope for the local compiler."""
    graph = _mk_empty_graph()
    with pytest.raises(GFQLValidationError) as exc_info:
        graph.gfql(query)
    assert "allshortestpaths" in exc_info.value.message.lower()


@pytest.mark.parametrize(
    "query",
    [
        "MATCH path = shortestPath((a)-[:KNOWS*]-(b)) RETURN path",
        "MATCH path = shortestPath((a)-[:KNOWS*]-(b)) RETURN relationships(path) AS rels",
        "MATCH path = shortestPath((a)-[:KNOWS*]-(b)) RETURN length(path) AS n ORDER BY path",
    ],
)
def test_string_cypher_failfast_rejects_shortest_path_carrier_forms(query: str) -> None:
    graph = _mk_empty_graph()
    with pytest.raises(GFQLValidationError) as exc_info:
        graph.gfql(query)
    assert "shortestpath" in exc_info.value.message.lower()
    assert "length(path)" in exc_info.value.message.lower() or "path is null" in exc_info.value.message.lower()


def test_string_cypher_executes_shortest_path_reverse_direction_length_projection() -> None:
    graph = _mk_graph(
        pd.DataFrame(
            {
                "id": ["p1", "p2", "p3"],
                "label__Person": [True, True, True],
            }
        ),
        pd.DataFrame(
            {
                "s": ["p1", "p2"],
                "d": ["p2", "p3"],
                "type": ["KNOWS", "KNOWS"],
            }
        ),
    )

    result = graph.gfql(
        """
        MATCH
            (person1:Person {id: 'p3'}),
            (person2:Person {id: 'p1'})
        OPTIONAL MATCH path = shortestPath((person1)<-[:KNOWS*]-(person2))
        RETURN length(path) AS shortestPathLength
        """,
    )

    assert result._nodes.to_dict(orient="records") == [{"shortestPathLength": 2}]


def test_string_cypher_executes_shortest_path_endpoint_projection_with_length() -> None:
    graph = _mk_graph(
        pd.DataFrame(
            {
                "id": ["p1", "p2", "p3"],
                "label__Person": [True, True, True],
            }
        ),
        pd.DataFrame(
            {
                "s": ["p1", "p2"],
                "d": ["p2", "p3"],
                "type": ["KNOWS", "KNOWS"],
            }
        ),
    )

    result = graph.gfql(
        """
        MATCH
            (person1:Person {id: 'p1'}),
            (person2:Person {id: 'p3'})
        OPTIONAL MATCH path = shortestPath((person1)-[:KNOWS*]-(person2))
        RETURN person1.id AS person1Id, person2.id AS person2Id, length(path) AS shortestPathLength
        """,
    )

    assert result._nodes.to_dict(orient="records") == [
        {"person1Id": "p1", "person2Id": "p3", "shortestPathLength": 2}
    ]


def test_string_cypher_executes_shortest_path_disconnected_endpoint_projection_with_length() -> None:
    graph = _mk_graph(
        pd.DataFrame(
            {
                "id": ["p1", "p2", "p3"],
                "label__Person": [True, True, True],
            }
        ),
        pd.DataFrame(
            {
                "s": ["p1"],
                "d": ["p2"],
                "type": ["KNOWS"],
            }
        ),
    )

    result = graph.gfql(
        """
        MATCH
            (person1:Person {id: 'p1'}),
            (person2:Person {id: 'p3'})
        OPTIONAL MATCH path = shortestPath((person1)-[:KNOWS*]-(person2))
        RETURN person1.id AS person1Id, person2.id AS person2Id, length(path) AS shortestPathLength, path IS NULL AS noPath
        """,
    )

    assert result._nodes.to_dict(orient="records") == [
        {"person1Id": "p1", "person2Id": "p3", "shortestPathLength": None, "noPath": True}
    ]


def test_string_cypher_executes_shortest_path_with_length_stage_and_order_by() -> None:
    graph = _mk_graph(
        pd.DataFrame(
            {
                "id": ["p1", "p2", "p3"],
                "label__Person": [True, True, True],
            }
        ),
        pd.DataFrame(
            {
                "s": ["p1", "p2"],
                "d": ["p2", "p3"],
                "type": ["KNOWS", "KNOWS"],
            }
        ),
    )

    result = graph.gfql(
        """
        MATCH
            (person1:Person {id: 'p1'}),
            (person2:Person {id: 'p3'})
        OPTIONAL MATCH path = shortestPath((person1)-[:KNOWS*]-(person2))
        WITH person1.id AS person1Id, person2.id AS person2Id, length(path) AS shortestPathLength
        RETURN person1Id, person2Id, shortestPathLength
        ORDER BY shortestPathLength
        """,
    )

    assert result._nodes.to_dict(orient="records") == [
        {"person1Id": "p1", "person2Id": "p3", "shortestPathLength": 2}
    ]


def test_string_cypher_executes_shortest_path_disconnected_with_is_null_stage() -> None:
    graph = _mk_graph(
        pd.DataFrame(
            {
                "id": ["p1", "p2", "p3"],
                "label__Person": [True, True, True],
            }
        ),
        pd.DataFrame(
            {
                "s": ["p1"],
                "d": ["p2"],
                "type": ["KNOWS"],
            }
        ),
    )

    result = graph.gfql(
        """
        MATCH
            (person1:Person {id: 'p1'}),
            (person2:Person {id: 'p3'})
        OPTIONAL MATCH path = shortestPath((person1)-[:KNOWS*]-(person2))
        WITH path IS NULL AS noPath
        RETURN noPath
        """,
    )

    assert result._nodes.to_dict(orient="records") == [{"noPath": True}]


def test_string_cypher_executes_shortest_path_disconnected_with_length_stage() -> None:
    graph = _mk_graph(
        pd.DataFrame(
            {
                "id": ["p1", "p2", "p3"],
                "label__Person": [True, True, True],
            }
        ),
        pd.DataFrame(
            {
                "s": ["p1"],
                "d": ["p2"],
                "type": ["KNOWS"],
            }
        ),
    )

    result = graph.gfql(
        """
        MATCH
            (person1:Person {id: 'p1'}),
            (person2:Person {id: 'p3'})
        OPTIONAL MATCH path = shortestPath((person1)-[:KNOWS*]-(person2))
        WITH length(path) AS shortestPathLength
        RETURN shortestPathLength
        """,
    )

    assert result._nodes.to_dict(orient="records") == [{"shortestPathLength": None}]


def test_string_cypher_executes_shortest_path_disconnected_with_endpoint_projection() -> None:
    graph = _mk_graph(
        pd.DataFrame(
            {
                "id": ["p1", "p2", "p3"],
                "label__Person": [True, True, True],
            }
        ),
        pd.DataFrame(
            {
                "s": ["p1"],
                "d": ["p2"],
                "type": ["KNOWS"],
            }
        ),
    )

    result = graph.gfql(
        """
        MATCH
            (person1:Person {id: 'p1'}),
            (person2:Person {id: 'p3'})
        OPTIONAL MATCH path = shortestPath((person1)-[:KNOWS*]-(person2))
        WITH person1.id AS person1Id, person2.id AS person2Id, length(path) AS shortestPathLength, path IS NULL AS noPath
        RETURN person1Id, person2Id, shortestPathLength, noPath
        """,
    )

    assert result._nodes.to_dict(orient="records") == [
        {"person1Id": "p1", "person2Id": "p3", "shortestPathLength": None, "noPath": True}
    ]


def test_string_cypher_executes_bounded_shortest_path_disconnected_with_length_stage() -> None:
    graph = _mk_graph(
        pd.DataFrame(
            {
                "id": ["p1", "p2", "p3"],
                "label__Person": [True, True, True],
            }
        ),
        pd.DataFrame(
            {
                "s": ["p1"],
                "d": ["p2"],
                "type": ["KNOWS"],
            }
        ),
    )

    result = graph.gfql(
        """
        MATCH
            (person1:Person {id: 'p1'}),
            (person2:Person {id: 'p3'})
        OPTIONAL MATCH path = shortestPath((person1)-[:KNOWS*1..3]-(person2))
        WITH length(path) AS shortestPathLength
        RETURN shortestPathLength
        """,
    )

    assert result._nodes.to_dict(orient="records") == [{"shortestPathLength": None}]


def test_string_cypher_executes_shortest_path_disconnected_with_case_stage() -> None:
    graph = _mk_graph(
        pd.DataFrame(
            {
                "id": ["p1", "p2", "p3"],
                "label__Person": [True, True, True],
            }
        ),
        pd.DataFrame(
            {
                "s": ["p1"],
                "d": ["p2"],
                "type": ["KNOWS"],
            }
        ),
    )

    result = graph.gfql(
        """
        MATCH
            (person1:Person {id: 'p1'}),
            (person2:Person {id: 'p3'})
        OPTIONAL MATCH path = shortestPath((person1)-[:KNOWS*]-(person2))
        WITH CASE path IS NULL WHEN true THEN -1 ELSE length(path) END AS shortestPathLength
        RETURN shortestPathLength
        """,
    )

    assert result._nodes.to_dict(orient="records") == [{"shortestPathLength": -1}]


def test_string_cypher_executes_reverse_shortest_path_disconnected_with_case_stage() -> None:
    graph = _mk_graph(
        pd.DataFrame(
            {
                "id": ["p1", "p2", "p3"],
                "label__Person": [True, True, True],
            }
        ),
        pd.DataFrame(
            {
                "s": ["p1"],
                "d": ["p2"],
                "type": ["KNOWS"],
            }
        ),
    )

    result = graph.gfql(
        """
        MATCH
            (person1:Person {id: 'p3'}),
            (person2:Person {id: 'p1'})
        OPTIONAL MATCH path = shortestPath((person1)<-[:KNOWS*]-(person2))
        WITH CASE path IS NULL WHEN true THEN -1 ELSE length(path) END AS shortestPathLength
        RETURN shortestPathLength
        """,
    )

    assert result._nodes.to_dict(orient="records") == [{"shortestPathLength": -1}]


def test_string_cypher_executes_reverse_shortest_path_with_endpoint_and_case_stage() -> None:
    graph = _mk_graph(
        pd.DataFrame(
            {
                "id": ["p1", "p2", "p3"],
                "label__Person": [True, True, True],
            }
        ),
        pd.DataFrame(
            {
                "s": ["p1", "p2"],
                "d": ["p2", "p3"],
                "type": ["KNOWS", "KNOWS"],
            }
        ),
    )

    result = graph.gfql(
        """
        MATCH
            (person1:Person {id: 'p3'}),
            (person2:Person {id: 'p1'})
        OPTIONAL MATCH path = shortestPath((person1)<-[:KNOWS*]-(person2))
        WITH person2.id AS person2Id, CASE path IS NULL WHEN true THEN -1 ELSE length(path) END AS shortestPathLength
        RETURN person2Id, shortestPathLength
        """,
    )

    assert result._nodes.to_dict(orient="records") == [
        {"person2Id": "p1", "shortestPathLength": 2}
    ]


def test_string_cypher_executes_shortest_path_zero_hop_length() -> None:
    graph = _mk_graph(
        pd.DataFrame(
            {
                "id": ["p1", "p2", "p3"],
                "label__Person": [True, True, True],
            }
        ),
        pd.DataFrame(
            {
                "s": ["p1", "p2"],
                "d": ["p2", "p3"],
                "type": ["KNOWS", "KNOWS"],
            }
        ),
    )

    result = graph.gfql(
        """
        MATCH
            (person1:Person {id: 'p1'}),
            (person2:Person {id: 'p1'})
        OPTIONAL MATCH path = shortestPath((person1)-[:KNOWS*]-(person2))
        RETURN length(path) AS shortestPathLength
        """,
    )

    assert result._nodes.to_dict(orient="records") == [{"shortestPathLength": None}]


def test_string_cypher_executes_shortest_path_zero_hop_case_and_is_null() -> None:
    graph = _mk_graph(
        pd.DataFrame(
            {
                "id": ["p1", "p2", "p3"],
                "label__Person": [True, True, True],
            }
        ),
        pd.DataFrame(
            {
                "s": ["p1", "p2"],
                "d": ["p2", "p3"],
                "type": ["KNOWS", "KNOWS"],
            }
        ),
    )

    result = graph.gfql(
        """
        MATCH
            (person1:Person {id: 'p1'}),
            (person2:Person {id: 'p1'})
        OPTIONAL MATCH path = shortestPath((person1)-[:KNOWS*]-(person2))
        RETURN
            CASE path IS NULL
                WHEN true THEN -1
                ELSE length(path)
            END AS shortestPathLength,
            path IS NULL AS noPath
        """,
    )

    assert result._nodes.to_dict(orient="records") == [{"shortestPathLength": -1, "noPath": True}]


def test_string_cypher_executes_shortest_path_zero_hop_with_length_stage() -> None:
    graph = _mk_graph(
        pd.DataFrame(
            {
                "id": ["p1", "p2", "p3"],
                "label__Person": [True, True, True],
            }
        ),
        pd.DataFrame(
            {
                "s": ["p1", "p2"],
                "d": ["p2", "p3"],
                "type": ["KNOWS", "KNOWS"],
            }
        ),
    )

    result = graph.gfql(
        """
        MATCH
            (person1:Person {id: 'p1'}),
            (person2:Person {id: 'p1'})
        OPTIONAL MATCH path = shortestPath((person1)-[:KNOWS*]-(person2))
        WITH length(path) AS shortestPathLength
        RETURN shortestPathLength
        """,
    )

    assert result._nodes.to_dict(orient="records") == [{"shortestPathLength": None}]


def test_string_cypher_executes_reverse_shortest_path_zero_hop_case_stage() -> None:
    graph = _mk_graph(
        pd.DataFrame(
            {
                "id": ["p1", "p2", "p3"],
                "label__Person": [True, True, True],
            }
        ),
        pd.DataFrame(
            {
                "s": ["p1", "p2"],
                "d": ["p2", "p3"],
                "type": ["KNOWS", "KNOWS"],
            }
        ),
    )

    result = graph.gfql(
        """
        MATCH
            (person1:Person {id: 'p1'}),
            (person2:Person {id: 'p1'})
        OPTIONAL MATCH path = shortestPath((person1)<-[:KNOWS*]-(person2))
        WITH CASE path IS NULL WHEN true THEN -1 ELSE length(path) END AS shortestPathLength
        RETURN shortestPathLength
        """,
    )

    assert result._nodes.to_dict(orient="records") == [{"shortestPathLength": -1}]


def test_string_cypher_executes_shortest_path_on_cyclic_graph_with_multiple_shortest_routes() -> None:
    graph = _mk_graph(
        pd.DataFrame(
            {
                "id": ["p1", "p2", "p3", "p4"],
                "label__Person": [True, True, True, True],
            }
        ),
        pd.DataFrame(
            {
                "s": ["p1", "p1", "p2", "p3"],
                "d": ["p2", "p3", "p4", "p4"],
                "type": ["KNOWS", "KNOWS", "KNOWS", "KNOWS"],
            }
        ),
    )

    result = graph.gfql(
        """
        MATCH
            (person1:Person {id: 'p1'}),
            (person2:Person {id: 'p4'})
        OPTIONAL MATCH path = shortestPath((person1)-[:KNOWS*]-(person2))
        RETURN length(path) AS shortestPathLength
        """,
    )

    assert result._nodes.to_dict(orient="records") == [{"shortestPathLength": 2}]


def test_string_cypher_executes_shortest_path_stage_on_cyclic_graph_with_multiple_shortest_routes() -> None:
    graph = _mk_graph(
        pd.DataFrame(
            {
                "id": ["p1", "p2", "p3", "p4"],
                "label__Person": [True, True, True, True],
            }
        ),
        pd.DataFrame(
            {
                "s": ["p1", "p1", "p2", "p3"],
                "d": ["p2", "p3", "p4", "p4"],
                "type": ["KNOWS", "KNOWS", "KNOWS", "KNOWS"],
            }
        ),
    )

    result = graph.gfql(
        """
        MATCH
            (person1:Person {id: 'p1'}),
            (person2:Person {id: 'p4'})
        OPTIONAL MATCH path = shortestPath((person1)-[:KNOWS*]-(person2))
        WITH person1.id AS person1Id, person2.id AS person2Id, CASE path IS NULL WHEN true THEN -1 ELSE length(path) END AS shortestPathLength
        RETURN person1Id, person2Id, shortestPathLength
        """,
    )

    assert result._nodes.to_dict(orient="records") == [
        {"person1Id": "p1", "person2Id": "p4", "shortestPathLength": 2}
    ]


def test_string_cypher_executes_bounded_shortest_path_on_cyclic_graph_with_multiple_shortest_routes() -> None:
    graph = _mk_graph(
        pd.DataFrame(
            {
                "id": ["p1", "p2", "p3", "p4"],
                "label__Person": [True, True, True, True],
            }
        ),
        pd.DataFrame(
            {
                "s": ["p1", "p1", "p2", "p3"],
                "d": ["p2", "p3", "p4", "p4"],
                "type": ["KNOWS", "KNOWS", "KNOWS", "KNOWS"],
            }
        ),
    )

    result = graph.gfql(
        """
        MATCH
            (person1:Person {id: 'p1'}),
            (person2:Person {id: 'p4'})
        OPTIONAL MATCH path = shortestPath((person1)-[:KNOWS*1..3]-(person2))
        RETURN length(path) AS shortestPathLength
        """,
    )

    assert result._nodes.to_dict(orient="records") == [{"shortestPathLength": 2}]


def test_string_cypher_finds_no_bounded_shortest_path_through_a_self_loop() -> None:
    graph = _mk_graph(
        pd.DataFrame(
            {
                "id": ["p1"],
                "label__Person": [True],
            }
        ),
        pd.DataFrame(
            {
                "s": ["p1"],
                "d": ["p1"],
                "type": ["KNOWS"],
            }
        ),
    )

    result = graph.gfql(
        """
        MATCH
            (person1:Person {id: 'p1'}),
            (person2:Person {id: 'p1'})
        OPTIONAL MATCH path = shortestPath((person1)-[:KNOWS*1..3]-(person2))
        RETURN CASE path IS NULL WHEN true THEN -1 ELSE length(path) END AS shortestPathLength
        """,
    )

    assert result._nodes.to_dict(orient="records") == [{"shortestPathLength": -1}]


def test_string_cypher_executes_multirow_shortest_path_pairs_without_zero_hop_collapse() -> None:
    graph = _mk_graph(
        pd.DataFrame(
            {
                "id": ["p1", "p2", "p3", "p4"],
                "label__Person": [True, True, True, True],
            }
        ),
        pd.DataFrame(
            {
                "s": ["p1", "p2", "p3"],
                "d": ["p2", "p3", "p4"],
                "type": ["KNOWS", "KNOWS", "KNOWS"],
            }
        ),
    )

    result = graph.gfql(
        """
        MATCH
            (person1:Person),
            (person2:Person)
        WHERE person1.id IN ['p1', 'p2'] AND person2.id IN ['p3', 'p4']
        OPTIONAL MATCH path = shortestPath((person1)-[:KNOWS*]-(person2))
        WITH person1.id AS person1Id, person2.id AS person2Id, CASE path IS NULL WHEN true THEN -1 ELSE length(path) END AS shortestPathLength
        RETURN person1Id, person2Id, shortestPathLength
        ORDER BY person1Id, person2Id
        """,
    )

    assert result._nodes.to_dict(orient="records") == [
        {"person1Id": "p1", "person2Id": "p3", "shortestPathLength": 2},
        {"person1Id": "p1", "person2Id": "p4", "shortestPathLength": 3},
        {"person1Id": "p2", "person2Id": "p3", "shortestPathLength": 1},
        {"person1Id": "p2", "person2Id": "p4", "shortestPathLength": 2},
    ]


def test_string_cypher_executes_multirow_bounded_shortest_path_pairs_without_endpoint_hop_collapse() -> None:
    graph = _mk_graph(
        pd.DataFrame(
            {
                "id": ["p1", "p2", "p3", "p4"],
                "label__Person": [True, True, True, True],
            }
        ),
        pd.DataFrame(
            {
                "s": ["p1", "p2", "p3"],
                "d": ["p2", "p3", "p4"],
                "type": ["KNOWS", "KNOWS", "KNOWS"],
            }
        ),
    )

    result = graph.gfql(
        """
        MATCH
            (person1:Person),
            (person2:Person)
        WHERE person1.id IN ['p1', 'p2'] AND person2.id IN ['p3', 'p4']
        OPTIONAL MATCH path = shortestPath((person1)-[:KNOWS*1..2]-(person2))
        WITH person1.id AS person1Id, person2.id AS person2Id, CASE path IS NULL WHEN true THEN -1 ELSE length(path) END AS shortestPathLength
        RETURN person1Id, person2Id, shortestPathLength
        ORDER BY person1Id, person2Id
        """,
    )

    assert result._nodes.to_dict(orient="records") == [
        {"person1Id": "p1", "person2Id": "p3", "shortestPathLength": 2},
        {"person1Id": "p1", "person2Id": "p4", "shortestPathLength": -1},
        {"person1Id": "p2", "person2Id": "p3", "shortestPathLength": 1},
        {"person1Id": "p2", "person2Id": "p4", "shortestPathLength": 2},
    ]


def test_string_cypher_executes_multirow_disconnected_shortest_path_endpoint_projection() -> None:
    graph = _mk_graph(
        pd.DataFrame(
            {
                "id": ["p1", "p2", "p3", "p4", "p5"],
                "label__Person": [True, True, True, True, True],
            }
        ),
        pd.DataFrame(
            {
                "s": ["p1", "p2", "p3"],
                "d": ["p2", "p3", "p4"],
                "type": ["KNOWS", "KNOWS", "KNOWS"],
            }
        ),
    )

    result = graph.gfql(
        """
        MATCH
            (person1:Person),
            (person2:Person)
        WHERE person1.id IN ['p1', 'p2'] AND person2.id IN ['p5']
        OPTIONAL MATCH path = shortestPath((person1)-[:KNOWS*]-(person2))
        RETURN person1.id AS person1Id, person2.id AS person2Id, length(path) AS shortestPathLength, path IS NULL AS noPath
        ORDER BY person1Id, person2Id
        """,
    )

    assert result._nodes.to_dict(orient="records") == [
        {"person1Id": "p1", "person2Id": "p5", "shortestPathLength": None, "noPath": True},
        {"person1Id": "p2", "person2Id": "p5", "shortestPathLength": None, "noPath": True},
    ]


def test_string_cypher_executes_multirow_disconnected_shortest_path_case_stage() -> None:
    graph = _mk_graph(
        pd.DataFrame(
            {
                "id": ["p1", "p2", "p3", "p4", "p5"],
                "label__Person": [True, True, True, True, True],
            }
        ),
        pd.DataFrame(
            {
                "s": ["p1", "p2", "p3"],
                "d": ["p2", "p3", "p4"],
                "type": ["KNOWS", "KNOWS", "KNOWS"],
            }
        ),
    )

    result = graph.gfql(
        """
        MATCH
            (person1:Person),
            (person2:Person)
        WHERE person1.id IN ['p1', 'p2'] AND person2.id IN ['p5']
        OPTIONAL MATCH path = shortestPath((person1)-[:KNOWS*]-(person2))
        WITH person1.id AS person1Id, person2.id AS person2Id, CASE path IS NULL WHEN true THEN -1 ELSE length(path) END AS shortestPathLength
        RETURN person1Id, person2Id, shortestPathLength
        ORDER BY person1Id, person2Id
        """,
    )

    assert result._nodes.to_dict(orient="records") == [
        {"person1Id": "p1", "person2Id": "p5", "shortestPathLength": -1},
        {"person1Id": "p2", "person2Id": "p5", "shortestPathLength": -1},
    ]


def test_string_cypher_executes_multirow_bounded_disconnected_shortest_path_endpoint_projection() -> None:
    graph = _mk_graph(
        pd.DataFrame(
            {
                "id": ["p1", "p2", "p3", "p4", "p5"],
                "label__Person": [True, True, True, True, True],
            }
        ),
        pd.DataFrame(
            {
                "s": ["p1", "p2", "p3"],
                "d": ["p2", "p3", "p4"],
                "type": ["KNOWS", "KNOWS", "KNOWS"],
            }
        ),
    )

    result = graph.gfql(
        """
        MATCH
            (person1:Person),
            (person2:Person)
        WHERE person1.id IN ['p1', 'p2'] AND person2.id IN ['p5']
        OPTIONAL MATCH path = shortestPath((person1)-[:KNOWS*1..2]-(person2))
        RETURN person1.id AS person1Id, person2.id AS person2Id, length(path) AS shortestPathLength, path IS NULL AS noPath
        ORDER BY person1Id, person2Id
        """,
    )

    assert result._nodes.to_dict(orient="records") == [
        {"person1Id": "p1", "person2Id": "p5", "shortestPathLength": None, "noPath": True},
        {"person1Id": "p2", "person2Id": "p5", "shortestPathLength": None, "noPath": True},
    ]


def test_string_cypher_executes_multirow_bounded_disconnected_shortest_path_case_stage() -> None:
    graph = _mk_graph(
        pd.DataFrame(
            {
                "id": ["p1", "p2", "p3", "p4", "p5"],
                "label__Person": [True, True, True, True, True],
            }
        ),
        pd.DataFrame(
            {
                "s": ["p1", "p2", "p3"],
                "d": ["p2", "p3", "p4"],
                "type": ["KNOWS", "KNOWS", "KNOWS"],
            }
        ),
    )

    result = graph.gfql(
        """
        MATCH
            (person1:Person),
            (person2:Person)
        WHERE person1.id IN ['p1', 'p2'] AND person2.id IN ['p5']
        OPTIONAL MATCH path = shortestPath((person1)-[:KNOWS*1..2]-(person2))
        WITH person1.id AS person1Id, person2.id AS person2Id, CASE path IS NULL WHEN true THEN -1 ELSE length(path) END AS shortestPathLength
        RETURN person1Id, person2Id, shortestPathLength
        ORDER BY person1Id, person2Id
        """,
    )

    assert result._nodes.to_dict(orient="records") == [
        {"person1Id": "p1", "person2Id": "p5", "shortestPathLength": -1},
        {"person1Id": "p2", "person2Id": "p5", "shortestPathLength": -1},
    ]


def test_string_cypher_executes_multirow_disconnected_reverse_shortest_path_endpoint_projection() -> None:
    graph = _mk_graph(
        pd.DataFrame(
            {
                "id": ["p1", "p2", "p3", "p4", "p5"],
                "label__Person": [True, True, True, True, True],
            }
        ),
        pd.DataFrame(
            {
                "s": ["p1", "p2", "p3"],
                "d": ["p2", "p3", "p4"],
                "type": ["KNOWS", "KNOWS", "KNOWS"],
            }
        ),
    )

    result = graph.gfql(
        """
        MATCH
            (person1:Person),
            (person2:Person)
        WHERE person1.id IN ['p5'] AND person2.id IN ['p1', 'p2']
        OPTIONAL MATCH path = shortestPath((person1)<-[:KNOWS*]-(person2))
        RETURN person1.id AS person1Id, person2.id AS person2Id, length(path) AS shortestPathLength, path IS NULL AS noPath
        ORDER BY person1Id, person2Id
        """,
    )

    assert result._nodes.to_dict(orient="records") == [
        {"person1Id": "p5", "person2Id": "p1", "shortestPathLength": None, "noPath": True},
        {"person1Id": "p5", "person2Id": "p2", "shortestPathLength": None, "noPath": True},
    ]


def test_string_cypher_executes_multirow_disconnected_reverse_shortest_path_case_stage() -> None:
    graph = _mk_graph(
        pd.DataFrame(
            {
                "id": ["p1", "p2", "p3", "p4", "p5"],
                "label__Person": [True, True, True, True, True],
            }
        ),
        pd.DataFrame(
            {
                "s": ["p1", "p2", "p3"],
                "d": ["p2", "p3", "p4"],
                "type": ["KNOWS", "KNOWS", "KNOWS"],
            }
        ),
    )

    result = graph.gfql(
        """
        MATCH
            (person1:Person),
            (person2:Person)
        WHERE person1.id IN ['p5'] AND person2.id IN ['p1', 'p2']
        OPTIONAL MATCH path = shortestPath((person1)<-[:KNOWS*]-(person2))
        WITH person1.id AS person1Id, person2.id AS person2Id, CASE path IS NULL WHEN true THEN -1 ELSE length(path) END AS shortestPathLength
        RETURN person1Id, person2Id, shortestPathLength
        ORDER BY person1Id, person2Id
        """,
    )

    assert result._nodes.to_dict(orient="records") == [
        {"person1Id": "p5", "person2Id": "p1", "shortestPathLength": -1},
        {"person1Id": "p5", "person2Id": "p2", "shortestPathLength": -1},
    ]


def test_string_cypher_executes_multirow_shortest_path_is_null_ordering() -> None:
    graph = _mk_graph(
        pd.DataFrame(
            {
                "id": ["p1", "p2", "p3", "p4", "p5"],
                "label__Person": [True, True, True, True, True],
            }
        ),
        pd.DataFrame(
            {
                "s": ["p1", "p2", "p3"],
                "d": ["p2", "p3", "p4"],
                "type": ["KNOWS", "KNOWS", "KNOWS"],
            }
        ),
    )

    result = graph.gfql(
        """
        MATCH
            (person1:Person),
            (person2:Person)
        WHERE person1.id IN ['p1', 'p2'] AND person2.id IN ['p3', 'p5']
        OPTIONAL MATCH path = shortestPath((person1)-[:KNOWS*]-(person2))
        RETURN person1.id AS person1Id, person2.id AS person2Id, path IS NULL AS noPath
        ORDER BY noPath, person1Id, person2Id
        """,
    )

    assert result._nodes.to_dict(orient="records") == [
        {"person1Id": "p1", "person2Id": "p3", "noPath": False},
        {"person1Id": "p2", "person2Id": "p3", "noPath": False},
        {"person1Id": "p1", "person2Id": "p5", "noPath": True},
        {"person1Id": "p2", "person2Id": "p5", "noPath": True},
    ]


def test_string_cypher_executes_multirow_bounded_shortest_path_is_null_stage_ordering() -> None:
    graph = _mk_graph(
        pd.DataFrame(
            {
                "id": ["p1", "p2", "p3", "p4", "p5"],
                "label__Person": [True, True, True, True, True],
            }
        ),
        pd.DataFrame(
            {
                "s": ["p1", "p2", "p3"],
                "d": ["p2", "p3", "p4"],
                "type": ["KNOWS", "KNOWS", "KNOWS"],
            }
        ),
    )

    result = graph.gfql(
        """
        MATCH
            (person1:Person),
            (person2:Person)
        WHERE person1.id IN ['p1', 'p2'] AND person2.id IN ['p3', 'p4', 'p5']
        OPTIONAL MATCH path = shortestPath((person1)-[:KNOWS*1..2]-(person2))
        WITH person1.id AS person1Id, person2.id AS person2Id, path IS NULL AS noPath
        RETURN person1Id, person2Id, noPath
        ORDER BY noPath, person1Id, person2Id
        """,
    )

    assert result._nodes.to_dict(orient="records") == [
        {"person1Id": "p1", "person2Id": "p3", "noPath": False},
        {"person1Id": "p2", "person2Id": "p3", "noPath": False},
        {"person1Id": "p2", "person2Id": "p4", "noPath": False},
        {"person1Id": "p1", "person2Id": "p4", "noPath": True},
        {"person1Id": "p1", "person2Id": "p5", "noPath": True},
        {"person1Id": "p2", "person2Id": "p5", "noPath": True},
    ]


def test_string_cypher_executes_multirow_reverse_shortest_path_is_null_stage_ordering() -> None:
    graph = _mk_graph(
        pd.DataFrame(
            {
                "id": ["p1", "p2", "p3", "p4", "p5"],
                "label__Person": [True, True, True, True, True],
            }
        ),
        pd.DataFrame(
            {
                "s": ["p1", "p2", "p3"],
                "d": ["p2", "p3", "p4"],
                "type": ["KNOWS", "KNOWS", "KNOWS"],
            }
        ),
    )

    result = graph.gfql(
        """
        MATCH
            (person1:Person),
            (person2:Person)
        WHERE person1.id IN ['p3', 'p5'] AND person2.id IN ['p1', 'p2']
        OPTIONAL MATCH path = shortestPath((person1)<-[:KNOWS*]-(person2))
        WITH person1.id AS person1Id, person2.id AS person2Id, path IS NULL AS noPath
        RETURN person1Id, person2Id, noPath
        ORDER BY noPath, person1Id, person2Id
        """,
    )

    assert result._nodes.to_dict(orient="records") == [
        {"person1Id": "p3", "person2Id": "p1", "noPath": False},
        {"person1Id": "p3", "person2Id": "p2", "noPath": False},
        {"person1Id": "p5", "person2Id": "p1", "noPath": True},
        {"person1Id": "p5", "person2Id": "p2", "noPath": True},
    ]



@pytest.mark.parametrize(
    "query,error_substring",
    [
        (
            "MATCH path = shortestPath((a)-[:KNOWS]-(b)) RETURN length(path) AS n",
            "variable-length relationship pattern",
        ),
        (
            "MATCH path = shortestPath((a)-[:KNOWS*]-()-[:KNOWS*]-(b)) RETURN length(path) AS n",
            "single-relationship path patterns",
        ),
    ],
)
def test_string_cypher_failfast_rejects_shortest_path_invalid_specs(query: str, error_substring: str) -> None:
    graph = _mk_empty_graph()
    with pytest.raises(GFQLValidationError) as exc_info:
        graph.gfql(query)
    assert error_substring in exc_info.value.message.lower()


def test_string_cypher_failfast_rejects_shortest_path_inside_optional_match() -> None:
    with pytest.raises(GFQLValidationError) as exc_info:
        compile_cypher(
            """
            MATCH (person1:Person {id: 'p1'})
            OPTIONAL MATCH
                (person2:Person {id: 'p2'}),
                path = shortestPath((person1)-[:KNOWS*]-(person2))
            RETURN CASE path IS NULL WHEN true THEN -1 ELSE length(path) END AS shortestPathLength
            """
        )
    msg = exc_info.value.message.lower()
    assert "optional match" in msg


@dataclass(frozen=True)
class _ExecParityCase:
    name: str
    graph_factory: Callable[[], _CypherTestGraph]
    query: str
    expected_rows: list[dict[str, object]]
    params: Optional[Mapping[str, object]] = None


def _mk_person_chain_graph() -> _CypherTestGraph:
    return _mk_graph(
        pd.DataFrame({"id": ["p1", "p2", "p3"], "label__Person": [True, True, True]}),
        pd.DataFrame({"s": ["p1", "p2"], "d": ["p2", "p3"], "type": ["KNOWS", "KNOWS"]}),
    )


def _mk_person_disconnected_graph() -> _CypherTestGraph:
    return _mk_graph(
        pd.DataFrame({"id": ["p1", "p2", "p3"], "label__Person": [True, True, True]}),
        pd.DataFrame({"s": ["p1"], "d": ["p2"], "type": ["KNOWS"]}),
    )


def _mk_person_shorter_alternative_graph() -> _CypherTestGraph:
    return _mk_graph(
        pd.DataFrame({"id": ["p1", "p2", "p3", "p4"], "label__Person": [True, True, True, True]}),
        pd.DataFrame({"s": ["p1", "p1", "p4"], "d": ["p2", "p4", "p3"], "type": ["KNOWS", "KNOWS", "KNOWS"]}),
    )


def _mk_person_multirow_graph() -> _CypherTestGraph:
    return _mk_graph(
        pd.DataFrame({"id": ["p1", "p2", "p3", "p4"], "label__Person": [True, True, True, True]}),
        pd.DataFrame({"s": ["p1", "p2", "p3"], "d": ["p2", "p3", "p4"], "type": ["KNOWS", "KNOWS", "KNOWS"]}),
    )


def _mk_person_multirow_with_isolate_graph() -> _CypherTestGraph:
    return _mk_graph(
        pd.DataFrame({"id": ["p1", "p2", "p3", "p4", "p5"], "label__Person": [True, True, True, True, True]}),
        pd.DataFrame({"s": ["p1", "p2", "p3"], "d": ["p2", "p3", "p4"], "type": ["KNOWS", "KNOWS", "KNOWS"]}),
    )


def _mk_person_cycle_graph() -> _CypherTestGraph:
    return _mk_graph(
        pd.DataFrame({"id": ["p1", "p2", "p3", "p4"], "label__Person": [True, True, True, True]}),
        pd.DataFrame({"s": ["p1", "p1", "p2", "p3"], "d": ["p2", "p3", "p4", "p4"], "type": ["KNOWS"] * 4}),
    )


def _mk_person_self_loop_graph() -> _CypherTestGraph:
    return _mk_graph(
        pd.DataFrame({"id": ["p1"], "label__Person": [True]}),
        pd.DataFrame({"s": ["p1"], "d": ["p1"], "type": ["KNOWS"]}),
    )


_PARITY_EXEC_CASES: tuple[_ExecParityCase, ...] = (
    _ExecParityCase(
        name="official-shape-case-length",
        graph_factory=_mk_person_chain_graph,
        query="""
        MATCH
            (person1:Person {id: $person1Id}),
            (person2:Person {id: $person2Id})
        OPTIONAL MATCH path = shortestPath((person1)-[:KNOWS*]-(person2))
        RETURN
            CASE path IS NULL
                WHEN true THEN -1
                ELSE length(path)
            END AS shortestPathLength
        """,
        params={"person1Id": "p1", "person2Id": "p3"},
        expected_rows=[{"shortestPathLength": 2}],
    ),
    _ExecParityCase(
        name="disconnected-case-minus-one",
        graph_factory=_mk_person_disconnected_graph,
        query="""
        MATCH
            (person1:Person {id: $person1Id}),
            (person2:Person {id: $person2Id})
        OPTIONAL MATCH path = shortestPath((person1)-[:KNOWS*]-(person2))
        RETURN
            CASE path IS NULL
                WHEN true THEN -1
                ELSE length(path)
            END AS shortestPathLength
        """,
        params={"person1Id": "p1", "person2Id": "p3"},
        expected_rows=[{"shortestPathLength": -1}],
    ),
    _ExecParityCase(
        name="bounded-prefers-shorter-path",
        graph_factory=_mk_person_shorter_alternative_graph,
        query="""
        MATCH
            (person1:Person {id: 'p1'}),
            (person2:Person {id: 'p3'})
        OPTIONAL MATCH path = shortestPath((person1)-[:KNOWS*1..3]-(person2))
        RETURN length(path) AS shortestPathLength
        """,
        expected_rows=[{"shortestPathLength": 2}],
    ),
    _ExecParityCase(
        name="reverse-direction-length",
        graph_factory=_mk_person_chain_graph,
        query="""
        MATCH
            (person1:Person {id: 'p3'}),
            (person2:Person {id: 'p1'})
        OPTIONAL MATCH path = shortestPath((person1)<-[:KNOWS*]-(person2))
        RETURN length(path) AS shortestPathLength
        """,
        expected_rows=[{"shortestPathLength": 2}],
    ),
    _ExecParityCase(
        name="multirow-bounded-pairs",
        graph_factory=_mk_person_multirow_graph,
        query="""
        MATCH
            (person1:Person),
            (person2:Person)
        WHERE person1.id IN ['p1', 'p2'] AND person2.id IN ['p3', 'p4']
        OPTIONAL MATCH path = shortestPath((person1)-[:KNOWS*1..2]-(person2))
        WITH person1.id AS person1Id, person2.id AS person2Id, CASE path IS NULL WHEN true THEN -1 ELSE length(path) END AS shortestPathLength
        RETURN person1Id, person2Id, shortestPathLength
        ORDER BY person1Id, person2Id
        """,
        expected_rows=[
            {"person1Id": "p1", "person2Id": "p3", "shortestPathLength": 2},
            {"person1Id": "p1", "person2Id": "p4", "shortestPathLength": -1},
            {"person1Id": "p2", "person2Id": "p3", "shortestPathLength": 1},
            {"person1Id": "p2", "person2Id": "p4", "shortestPathLength": 2},
        ],
    ),
    _ExecParityCase(
        name="is-null-disconnected",
        graph_factory=_mk_person_disconnected_graph,
        query="""
        MATCH
            (person1:Person {id: 'p1'}),
            (person2:Person {id: 'p3'})
        OPTIONAL MATCH path = shortestPath((person1)-[:KNOWS*]-(person2))
        RETURN path IS NULL AS noPath
        """,
        expected_rows=[{"noPath": True}],
    ),
    _ExecParityCase(
        name="is-null-reachable",
        graph_factory=_mk_person_chain_graph,
        query="""
        MATCH
            (person1:Person {id: 'p1'}),
            (person2:Person {id: 'p3'})
        OPTIONAL MATCH path = shortestPath((person1)-[:KNOWS*]-(person2))
        RETURN path IS NULL AS noPath
        """,
        expected_rows=[{"noPath": False}],
    ),
    _ExecParityCase(
        name="length-projection-disconnected-none",
        graph_factory=_mk_person_disconnected_graph,
        query="""
        MATCH
            (person1:Person {id: 'p1'}),
            (person2:Person {id: 'p3'})
        OPTIONAL MATCH path = shortestPath((person1)-[:KNOWS*]-(person2))
        RETURN length(path) AS shortestPathLength
        """,
        expected_rows=[{"shortestPathLength": None}],
    ),
    _ExecParityCase(
        name="zero-hop-case-and-is-null",
        graph_factory=_mk_person_chain_graph,
        query="""
        MATCH
            (person1:Person {id: 'p1'}),
            (person2:Person {id: 'p1'})
        OPTIONAL MATCH path = shortestPath((person1)-[:KNOWS*]-(person2))
        RETURN
            CASE path IS NULL
                WHEN true THEN -1
                ELSE length(path)
            END AS shortestPathLength,
            path IS NULL AS noPath
        """,
        expected_rows=[{"shortestPathLength": -1, "noPath": True}],
    ),
    _ExecParityCase(
        name="cyclic-multi-route-shortest-length",
        graph_factory=_mk_person_cycle_graph,
        query="""
        MATCH
            (person1:Person {id: 'p1'}),
            (person2:Person {id: 'p4'})
        OPTIONAL MATCH path = shortestPath((person1)-[:KNOWS*]-(person2))
        RETURN length(path) AS shortestPathLength
        """,
        expected_rows=[{"shortestPathLength": 2}],
    ),
    _ExecParityCase(
        name="bounded-self-loop-is-no-path",
        graph_factory=_mk_person_self_loop_graph,
        query="""
        MATCH
            (person1:Person {id: 'p1'}),
            (person2:Person {id: 'p1'})
        OPTIONAL MATCH path = shortestPath((person1)-[:KNOWS*1..3]-(person2))
        RETURN CASE path IS NULL WHEN true THEN -1 ELSE length(path) END AS shortestPathLength
        """,
        expected_rows=[{"shortestPathLength": -1}],
    ),
    _ExecParityCase(
        name="multirow-unbounded-pairs",
        graph_factory=_mk_person_multirow_graph,
        query="""
        MATCH
            (person1:Person),
            (person2:Person)
        WHERE person1.id IN ['p1', 'p2'] AND person2.id IN ['p3', 'p4']
        OPTIONAL MATCH path = shortestPath((person1)-[:KNOWS*]-(person2))
        WITH person1.id AS person1Id, person2.id AS person2Id, CASE path IS NULL WHEN true THEN -1 ELSE length(path) END AS shortestPathLength
        RETURN person1Id, person2Id, shortestPathLength
        ORDER BY person1Id, person2Id
        """,
        expected_rows=[
            {"person1Id": "p1", "person2Id": "p3", "shortestPathLength": 2},
            {"person1Id": "p1", "person2Id": "p4", "shortestPathLength": 3},
            {"person1Id": "p2", "person2Id": "p3", "shortestPathLength": 1},
            {"person1Id": "p2", "person2Id": "p4", "shortestPathLength": 2},
        ],
    ),
    _ExecParityCase(
        name="multirow-disconnected-endpoint-projection",
        graph_factory=_mk_person_multirow_with_isolate_graph,
        query="""
        MATCH
            (person1:Person),
            (person2:Person)
        WHERE person1.id IN ['p1', 'p2'] AND person2.id IN ['p5']
        OPTIONAL MATCH path = shortestPath((person1)-[:KNOWS*]-(person2))
        RETURN person1.id AS person1Id, person2.id AS person2Id, length(path) AS shortestPathLength, path IS NULL AS noPath
        ORDER BY person1Id, person2Id
        """,
        expected_rows=[
            {"person1Id": "p1", "person2Id": "p5", "shortestPathLength": None, "noPath": True},
            {"person1Id": "p2", "person2Id": "p5", "shortestPathLength": None, "noPath": True},
        ],
    ),
    _ExecParityCase(
        name="multirow-reverse-disconnected-case-stage",
        graph_factory=_mk_person_multirow_with_isolate_graph,
        query="""
        MATCH
            (person1:Person),
            (person2:Person)
        WHERE person1.id IN ['p5'] AND person2.id IN ['p1', 'p2']
        OPTIONAL MATCH path = shortestPath((person1)<-[:KNOWS*]-(person2))
        WITH person1.id AS person1Id, person2.id AS person2Id, CASE path IS NULL WHEN true THEN -1 ELSE length(path) END AS shortestPathLength
        RETURN person1Id, person2Id, shortestPathLength
        ORDER BY person1Id, person2Id
        """,
        expected_rows=[
            {"person1Id": "p5", "person2Id": "p1", "shortestPathLength": -1},
            {"person1Id": "p5", "person2Id": "p2", "shortestPathLength": -1},
        ],
    ),
    _ExecParityCase(
        name="multirow-is-null-ordering",
        graph_factory=_mk_person_multirow_with_isolate_graph,
        query="""
        MATCH
            (person1:Person),
            (person2:Person)
        WHERE person1.id IN ['p1', 'p2'] AND person2.id IN ['p3', 'p5']
        OPTIONAL MATCH path = shortestPath((person1)-[:KNOWS*]-(person2))
        RETURN person1.id AS person1Id, person2.id AS person2Id, path IS NULL AS noPath
        ORDER BY noPath, person1Id, person2Id
        """,
        expected_rows=[
            {"person1Id": "p1", "person2Id": "p3", "noPath": False},
            {"person1Id": "p2", "person2Id": "p3", "noPath": False},
            {"person1Id": "p1", "person2Id": "p5", "noPath": True},
            {"person1Id": "p2", "person2Id": "p5", "noPath": True},
        ],
    ),
)


def _assert_case_via_lowering(case: _ExecParityCase) -> None:
    graph = case.graph_factory()
    result = graph.gfql(case.query, params=case.params)
    assert result._nodes.to_dict(orient="records") == case.expected_rows


def _assert_case_via_ast_normalizer(case: _ExecParityCase) -> None:
    try:
        from graphistry.compute.gfql.cypher.ast_normalizer import ASTNormalizer  # type: ignore[attr-defined]
    except Exception:
        pytest.xfail("ASTNormalizer path is not available pre-M1")

    parsed = parse_cypher(case.query)
    _ = ASTNormalizer().normalize(parsed)
    pytest.xfail("ASTNormalizer -> Binder pass 2 -> lowering execution path is pending M1")


@pytest.mark.parametrize("case", _PARITY_EXEC_CASES, ids=[c.name for c in _PARITY_EXEC_CASES])
def test_shortest_path_parity_via_lowering(case: _ExecParityCase) -> None:
    _assert_case_via_lowering(case)


@pytest.mark.parametrize("case", _PARITY_EXEC_CASES, ids=[c.name for c in _PARITY_EXEC_CASES])
@pytest.mark.xfail(reason="ASTNormalizer parity path is pending M1", strict=False)
def test_shortest_path_parity_via_ast_normalizer(case: _ExecParityCase) -> None:
    _assert_case_via_ast_normalizer(case)


# ===========================================================================
# #2764: OPTIONAL MATCH shortestPath must not resurrect bindings the
# required MATCH never produced. Graph: Node 1, 2, 3, 4; REL 1->2, 3->4.
# ===========================================================================
def _mk_2764_graph(engine: str = "pandas") -> _CypherTestGraph:
    nodes = pd.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "label__Node": [True, True, True, True],
            "label__Other": [False, True, False, False],
        }
    )
    edges = pd.DataFrame({"s": [1, 3], "d": [2, 4], "type": ["REL", "REL"]})
    if engine == "cudf":
        cudf = pytest.importorskip("cudf", reason="cudf engine lane requires a GPU box")
        return _mk_graph(cudf.from_pandas(nodes), cudf.from_pandas(edges))
    return _mk_graph(nodes, edges)


def _run_2764(query: str, engine: str = "pandas") -> list:
    out = _mk_2764_graph(engine).gfql(query, engine=engine)._nodes
    if hasattr(out, "to_pandas"):
        out = out.to_pandas()
    return out.to_dict(orient="records")


_2764_RETURN = "RETURN a.id AS src, b.id AS dst, length(p) AS dist, p IS NULL AS missing"


@pytest.mark.parametrize("engine", ["pandas", "cudf"])
@pytest.mark.parametrize(
    "src,dst",
    [(1, 99), (99, 2), (98, 99)],
    ids=["absent-dst", "absent-src", "both-absent"],
)
def test_2764_optional_shortest_path_empty_required_match(engine, src, dst) -> None:
    """The required MATCH binds nothing, so OPTIONAL MATCH has no incoming
    row to null-extend: zero rows, not a synthesized (src, dst, null, true)."""
    rows = _run_2764(
        f"MATCH (a:Node {{id: {src}}}), (b:Node {{id: {dst}}}) "
        f"OPTIONAL MATCH p = shortestPath((a)-[:REL*]->(b)) {_2764_RETURN}",
        engine,
    )
    assert rows == []


def test_2764_optional_shortest_path_label_mismatch_and_direction() -> None:
    # Node 1 exists but is not :Other, so the required MATCH is empty.
    assert _run_2764(
        "MATCH (a:Node {id: 1}), (b:Other {id: 1}) "
        f"OPTIONAL MATCH p = shortestPath((a)-[:REL*]->(b)) {_2764_RETURN}"
    ) == []
    # Undirected and reverse-arrow spellings of the absent-endpoint case.
    assert _run_2764(
        "MATCH (a:Node {id: 1}), (b:Node {id: 99}) "
        f"OPTIONAL MATCH p = shortestPath((a)-[:REL*]-(b)) {_2764_RETURN}"
    ) == []
    assert _run_2764(
        "MATCH (a:Node {id: 99}), (b:Node {id: 1}) "
        f"OPTIONAL MATCH p = shortestPath((a)<-[:REL*]-(b)) {_2764_RETURN}"
    ) == []


def test_2764_optional_shortest_path_controls_keep_incoming_bindings() -> None:
    # Disconnected existing endpoints: incoming row kept, path null.
    assert _run_2764(
        "MATCH (a:Node {id: 1}), (b:Node {id: 4}) "
        f"OPTIONAL MATCH p = shortestPath((a)-[:REL*]->(b)) {_2764_RETURN}"
    ) == [{"src": 1, "dst": 4, "dist": None, "missing": True}]
    # Reverse direction over the 1->2 edge: no path 2->1, row kept.
    assert _run_2764(
        "MATCH (a:Node {id: 2}), (b:Node {id: 1}) "
        f"OPTIONAL MATCH p = shortestPath((a)-[:REL*]->(b)) {_2764_RETURN}"
    ) == [{"src": 2, "dst": 1, "dist": None, "missing": True}]
    # Connected controls, forward and reverse-arrow spellings.
    assert _run_2764(
        "MATCH (a:Node {id: 1}), (b:Node {id: 2}) "
        f"OPTIONAL MATCH p = shortestPath((a)-[:REL*]->(b)) {_2764_RETURN}"
    ) == [{"src": 1, "dst": 2, "dist": 1, "missing": False}]
    assert _run_2764(
        "MATCH (a:Node {id: 2}), (b:Node {id: 1}) "
        f"OPTIONAL MATCH p = shortestPath((a)<-[:REL*]-(b)) {_2764_RETURN}"
    ) == [{"src": 2, "dst": 1, "dist": 1, "missing": False}]


def test_2764_optional_shortest_path_with_stage_empty_required_match() -> None:
    assert _run_2764(
        "MATCH (a:Node {id: 1}), (b:Node {id: 99}) "
        "OPTIONAL MATCH p = shortestPath((a)-[:REL*]->(b)) "
        "WITH a, b, length(p) AS dist RETURN a.id AS src, b.id AS dst, dist"
    ) == []
    assert _run_2764(
        "MATCH (a:Node {id: 1}), (b:Node {id: 4}) "
        "OPTIONAL MATCH p = shortestPath((a)-[:REL*]->(b)) "
        "WITH a, b, length(p) AS dist RETURN a.id AS src, b.id AS dst, dist"
    ) == [{"src": 1, "dst": 4, "dist": None}]


def test_2764_optional_shortest_path_required_where_empties_bindings() -> None:
    # Both endpoints exist, but the required WHERE admits no binding pair.
    assert _run_2764(
        "MATCH (a:Node {id: 1}), (b:Node {id: 4}) WHERE a.id > b.id "
        f"OPTIONAL MATCH p = shortestPath((a)-[:REL*]->(b)) {_2764_RETURN}"
    ) == []
    assert _run_2764(
        "MATCH (a:Node {id: 1}), (b:Node {id: 4}) WHERE a.id < b.id "
        f"OPTIONAL MATCH p = shortestPath((a)-[:REL*]->(b)) {_2764_RETURN}"
    ) == [{"src": 1, "dst": 4, "dist": None, "missing": True}]


def test_2764_optional_shortest_path_optional_only_aliases_null_extend() -> None:
    # b is first bound inside the OPTIONAL MATCH and does not exist:
    # the incoming a row is kept with b/path null, not b = 99.
    rows = _run_2764(
        "MATCH (a:Node {id: 1}) "
        f"OPTIONAL MATCH p = shortestPath((a)-[:REL*]->(b:Node {{id: 99}})) {_2764_RETURN}"
    )
    assert len(rows) == 1
    assert rows[0]["src"] == 1
    assert rows[0]["dst"] is None or pd.isna(rows[0]["dst"])
    assert rows[0]["dist"] is None
    assert rows[0]["missing"] is True


def test_2764_optional_shortest_path_multiple_bindings_some_with_path() -> None:
    # Four incoming bindings; only a=3 (3->4) has a path to b=4: a node has none to itself (a=4).
    # Independent expected rows: every incoming binding is preserved
    # exactly once, pathless ones null-extended.
    rows = _run_2764(
        "MATCH (a:Node), (b:Node {id: 4}) "
        "OPTIONAL MATCH p = shortestPath((a)-[:REL*]->(b)) "
        f"{_2764_RETURN} ORDER BY src"
    )
    assert rows == [
        {"src": 1, "dst": 4, "dist": None, "missing": True},
        {"src": 2, "dst": 4, "dist": None, "missing": True},
        {"src": 3, "dst": 4, "dist": 1, "missing": False},
        {"src": 4, "dst": 4, "dist": None, "missing": True},
    ]


def test_2764_optional_shortest_path_repeated_bindings_keep_multiplicity() -> None:
    # Projecting only dst/dist/missing makes the four incoming bindings
    # repeat as identical output rows; multiplicity must be preserved,
    # not deduplicated or collapsed to the synthesized single row.
    rows = _run_2764(
        "MATCH (a:Node), (b:Node {id: 4}) "
        "OPTIONAL MATCH p = shortestPath((a)-[:REL*]->(b)) "
        "RETURN b.id AS dst, length(p) AS dist, p IS NULL AS missing"
    )
    assert sorted(rows, key=lambda r: (r["dist"] is not None, r["dist"])) == [
        {"dst": 4, "dist": None, "missing": True},
        {"dst": 4, "dist": None, "missing": True},
        {"dst": 4, "dist": None, "missing": True},
        {"dst": 4, "dist": 1, "missing": False},
    ]


def test_2764_optional_shortest_path_schema_and_nulls() -> None:
    out = _mk_2764_graph().gfql(
        "MATCH (a:Node {id: 1}), (b:Node {id: 4}) "
        f"OPTIONAL MATCH p = shortestPath((a)-[:REL*]->(b)) {_2764_RETURN}",
        engine="pandas",
    )._nodes
    assert list(out.columns) == ["src", "dst", "dist", "missing"]
    assert out.to_dict(orient="records") == [
        {"src": 1, "dst": 4, "dist": None, "missing": True}
    ]
    # Empty required MATCH: zero rows, same output schema.
    empty = _mk_2764_graph().gfql(
        "MATCH (a:Node {id: 1}), (b:Node {id: 99}) "
        f"OPTIONAL MATCH p = shortestPath((a)-[:REL*]->(b)) {_2764_RETURN}",
        engine="pandas",
    )._nodes
    assert list(empty.columns) == ["src", "dst", "dist", "missing"]
    assert len(empty) == 0


def test_2764_optional_shortest_path_where_eliminates_endpoint() -> None:
    # b=4 exists, but the required WHERE eliminates that endpoint
    # binding, so there is no incoming row to null-extend.
    assert _run_2764(
        "MATCH (a:Node {id: 1}), (b:Node {id: 4}) WHERE b.id <> 4 "
        f"OPTIONAL MATCH p = shortestPath((a)-[:REL*]->(b)) {_2764_RETURN}"
    ) == []
    # WHERE on the source side eliminating every a binding.
    assert _run_2764(
        "MATCH (a:Node), (b:Node {id: 4}) WHERE a.id > 4 "
        f"OPTIONAL MATCH p = shortestPath((a)-[:REL*]->(b)) {_2764_RETURN}"
    ) == []


def test_2764_existence_plan_units() -> None:
    """Guard-plan branches the query-level cases cannot reach: no required
    MATCH needs no check; a required MATCH compiles to one existence chain."""
    from graphistry.compute.gfql.cypher import lowering
    from graphistry.compute.gfql.cypher.shortest_path_guards import (
        required_bindings_existence_query,
        required_match_aliases,
    )

    optional_only = parse_cypher(
        "OPTIONAL MATCH p = shortestPath((a)-[:REL*]->(b)) RETURN length(p) AS dist"
    )
    assert required_bindings_existence_query(optional_only) is None
    assert required_match_aliases(optional_only, lowering._match_clause_aliases) == set()
    assert lowering._empty_result_row_guard(optional_only, params=None) is None

    required = parse_cypher(
        "MATCH (a:Node {id: 1}), (b:Node {id: 99}) "
        "OPTIONAL MATCH p = shortestPath((a)-[:REL*]->(b)) RETURN a.id AS src"
    )
    plan = lowering._empty_result_row_guard(required, params=None)
    assert plan is not None and plan.chain is not None


@pytest.mark.parametrize(
    "required",
    [
        "MATCH (a:Node {{id: {src}}}), (b:Node {{id: {dst}}}) WHERE {where}",
        "MATCH (a:Node {{id: {src}}}) MATCH (b:Node {{id: {dst}}}) WHERE {where}",
    ],
    ids=["comma", "two-match"],
)
@pytest.mark.parametrize(
    "src,dst,where,expected",
    [
        (1, 2, "a.id < b.id", [{"src": 1, "dst": 2, "dist": 1, "missing": False}]),
        (1, 4, "a.id < b.id", [{"src": 1, "dst": 4, "dist": None, "missing": True}]),
        (1, 99, "a.id < b.id", []),
        # Correlated WHERE admits no pair although both endpoints exist.
        (1, 4, "a.id > b.id", []),
    ],
    ids=["connected", "disconnected", "missing", "correlated-false"],
)
def test_2764_two_match_correlated_where_table(required, src, dst, where, expected) -> None:
    assert _run_2764(
        required.format(src=src, dst=dst, where=where)
        + f" OPTIONAL MATCH p = shortestPath((a)-[:REL*]->(b)) {_2764_RETURN}"
    ) == expected


def test_2764_correlated_where_other_spellings() -> None:
    # WHERE on each required MATCH: no incoming binding survives.
    assert _run_2764(
        "MATCH (a:Node {id: 1}) WHERE a.id > 4 "
        "MATCH (b:Node {id: 4}) WHERE b.id > 1 "
        f"OPTIONAL MATCH p = shortestPath((a)-[:REL*]->(b)) {_2764_RETURN}"
    ) == []


@pytest.mark.parametrize(
    "required",
    [
        "MATCH (a:Node {{id: {src}}}), (b:Node {{id: {dst}}})",
        "MATCH (a:Node {{id: {src}}}) MATCH (b:Node {{id: {dst}}})",
    ],
    ids=["comma", "two-match"],
)
@pytest.mark.parametrize(
    "src,dst,where,required_expected,optional_expected",
    [
        # False predicate: required ownership drops the row; optional
        # ownership keeps it with null optional bindings.
        (1, 2, "a.id > b.id", [], [{"src": 1, "dst": 2, "dist": None, "missing": True}]),
        (1, 4, "a.id > b.id", [], [{"src": 1, "dst": 4, "dist": None, "missing": True}]),
        (1, 99, "a.id > b.id", [], []),
        # True predicate: connected path populates either way.
        (
            1,
            2,
            "a.id < b.id",
            [{"src": 1, "dst": 2, "dist": 1, "missing": False}],
            [{"src": 1, "dst": 2, "dist": 1, "missing": False}],
        ),
    ],
    ids=["connected-false", "disconnected-false", "missing-false", "connected-true"],
)
def test_2764_where_ownership_paired(
    required, src, dst, where, required_expected, optional_expected
) -> None:
    base = required.format(src=src, dst=dst)
    optional = "OPTIONAL MATCH p = shortestPath((a)-[:REL*]->(b))"
    assert _run_2764(f"{base} WHERE {where} {optional} {_2764_RETURN}") == required_expected
    assert _run_2764(f"{base} {optional} WHERE {where} {_2764_RETURN}") == optional_expected


def test_2764_existence_plan_compile_error_propagates(monkeypatch: pytest.MonkeyPatch) -> None:
    from graphistry.compute.gfql.cypher import lowering

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("existence query does not compile alone")

    monkeypatch.setattr(lowering, "compile_cypher_query", _boom)
    required = parse_cypher(
        "MATCH (a:Node {id: 1}) MATCH (b:Node {id: 99}) "
        "OPTIONAL MATCH p = shortestPath((a)-[:REL*]->(b)) RETURN a.id AS src"
    )
    with pytest.raises(RuntimeError, match="does not compile alone"):
        lowering._empty_result_row_guard(required, params=None)


def test_2764_empty_result_seed_and_row_steps_units() -> None:
    """Seed-row construction: required literals stay, optional-only literals
    null-extend, non-node and filterless targets contribute nothing."""
    from types import SimpleNamespace

    from graphistry.compute.ast import ASTCall, ASTEdgeForward, ASTNode
    from graphistry.compute.gfql.cypher.lowering import _SyntheticRowGraph
    from graphistry.compute.gfql.cypher.shortest_path_aliases import _ShortestPathAliasSpec
    from graphistry.compute.gfql.cypher.shortest_path_guards import (
        shortest_path_empty_result_row_for_row_steps,
        shortest_path_empty_result_seed_df,
    )

    spec = _ShortestPathAliasSpec(
        alias="p", hop_column="__hop", pattern=(), start_alias="a", end_alias="b"
    )
    alias_targets = {
        "a": ASTNode({"id": 1}, name="a"),
        "b": ASTNode({"id": 99}, name="b"),
        "c": ASTNode(name="c"),
        "r": ASTEdgeForward(),
    }
    seed = shortest_path_empty_result_seed_df(
        specs={"p": spec}, alias_targets=alias_targets, required_aliases={"a"}
    )
    assert seed.to_dict(orient="records") == [
        {"__hop": None, "b.__hop": None, "a.id": 1, "b.id": None}
    ]
    row = shortest_path_empty_result_row_for_row_steps(
        row_steps=[
            ASTCall("rows", {"binding_ops": []}),
            ASTCall("select", {"items": [("src", "a.id")]}),
        ],
        specs={"p": spec},
        alias_targets=alias_targets,
        required_aliases={"a"},
        graph_factory=_SyntheticRowGraph,
    )
    assert row == {"src": 1}
    assert (
        shortest_path_empty_result_row_for_row_steps(
            row_steps=[ASTNode(name="a")],
            specs={},
            alias_targets={},
            required_aliases=set(),
            graph_factory=_SyntheticRowGraph,
        )
        is None
    )
    assert (
        shortest_path_empty_result_row_for_row_steps(
            row_steps=[],
            specs={},
            alias_targets={},
            required_aliases=set(),
            graph_factory=lambda df: SimpleNamespace(_nodes=pd.DataFrame()),
        )
        is None
    )


def test_independent_required_nodes_avoid_cartesian_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    from graphistry.compute import gfql_unified

    original = gfql_unified._chain_dispatch
    calls = []

    def track(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(gfql_unified, "_chain_dispatch", track)
    for dst in (2, 4, 99):
        calls.clear()
        rows = _run_2764(
            f"MATCH (a:Node {{id: 1}}), (b:Node {{id: {dst}}}) "
            f"OPTIONAL MATCH p = shortestPath((a)-[:REL*]->(b)) {_2764_RETURN}"
        )
        assert len(rows) == int(dst != 99)
        assert len(calls) == 1


@pytest.mark.parametrize("dst", [2, 4, 99])
def test_required_node_guard_converts_arrow_inputs(dst: int) -> None:
    import pyarrow as pa

    g = _mk_2764_graph()
    arrow = _mk_graph(pa.Table.from_pandas(g._nodes), pa.Table.from_pandas(g._edges))
    query = (
        f"MATCH (a:Node {{id: 1}}), (b:Node {{id: {dst}}}) "
        f"OPTIONAL MATCH p = shortestPath((a)-[:REL*]->(b)) {_2764_RETURN}"
    )
    out = arrow.gfql(query, engine="pandas")._nodes
    assert out.to_dict(orient="records") == _run_2764(query)
