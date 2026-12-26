"""``MATCH`` after ``WITH``: filled-in ``OPTIONAL MATCH`` rows, and the shapes refused until they can be joined (#2904)."""
from typing import Any, List

import pandas as pd
import pytest

import graphistry
from graphistry.compute.exceptions import GFQLValidationError

ENGINES = ["pandas", "polars"]


def _graph(engine: str, edge_id: bool = False) -> Any:
    # 1->2->3->4: node 4 has no outgoing edge
    nodes = pd.DataFrame({"id": [1, 2, 3, 4], "p": [1, 1, 2, 2]})
    edges = pd.DataFrame({"s": [1, 3, 2], "d": [2, 4, 3], "eid": [0, 1, 2]})
    if engine == "polars":
        pl = pytest.importorskip("polars")
        nodes, edges = pl.from_pandas(nodes), pl.from_pandas(edges)
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d", edge="eid" if edge_id else None)


def _rows(engine: str, query: str) -> List[List[Any]]:
    table = _graph(engine).gfql(query, engine=engine)._nodes
    table = table if isinstance(table, pd.DataFrame) else table.to_pandas()
    return [[None if pd.isna(value) else int(value) for value in row] for row in table.values.tolist()]


# carried (a, xid): (2, 1), (4, 3), (3, 2)
VALUES = "MATCH (x)-[r0]->(a) WITH a, x.id AS xid OPTIONAL MATCH (a)-[r]->(b) "
ALL = VALUES + "RETURN a.id AS a, b.id AS b, xid "


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("query,expected", [
    (ALL + "ORDER BY a", [[2, 3, 1], [3, 4, 2], [4, None, 3]]),
    (ALL + "ORDER BY a DESC", [[4, None, 3], [3, 4, 2], [2, 3, 1]]),
    (ALL + "ORDER BY b DESC", [[4, None, 3], [3, 4, 2], [2, 3, 1]]),
    (ALL + "ORDER BY a LIMIT 1", [[2, 3, 1]]),
    (ALL + "ORDER BY a SKIP 2", [[4, None, 3]]),
    (ALL + "ORDER BY a SKIP 1 LIMIT 1", [[3, 4, 2]]),
    (VALUES + "RETURN a.p AS p, b.id AS b, xid ORDER BY xid", [[1, 3, 1], [2, 4, 2], [2, None, 3]]),
    ("MATCH (x)-[r0]->(a) WITH a, a.p AS k OPTIONAL MATCH (a)-[r]->(b) RETURN a.id AS a, b.id AS b, k ORDER BY a LIMIT 2",
     [[2, 3, 1], [3, 4, 2]]),
    ("MATCH (x)-[r0]->(a) WITH DISTINCT a OPTIONAL MATCH (a)-[r]->(b) RETURN a.id AS a, b.id AS b ORDER BY a, b LIMIT 1",
     [[2, 3]]),
])
def test_optional_match_fills_rows_before_the_tail(engine: str, query: str, expected: List[List[Any]]) -> None:
    assert _rows(engine, query) == expected


@pytest.mark.parametrize("engine", ENGINES)
def test_optional_filled_row_keeps_the_carried_node(engine: str) -> None:
    assert sorted(_rows(engine, ALL), key=repr) == [[2, 3, 1], [3, 4, 2], [4, None, 3]]


@pytest.mark.parametrize("tail", ["ORDER BY a.id SKIP 1", "LIMIT 0"])
def test_optional_tail_on_whole_nodes_is_declined_when_rows_are_filled_in(tail: str) -> None:
    with pytest.raises(GFQLValidationError, match="ORDER BY, SKIP or LIMIT"):
        _rows("pandas", "MATCH (a {id: 4}) WITH DISTINCT a OPTIONAL MATCH (a)-[r]->(b) RETURN a, b.id AS b " + tail)


ONE = "MATCH (a {id: 1}) WITH a "
CHAIN = "MATCH (a {id: 2}) WITH a MATCH (a)-[r0]->(b) WITH a "
REFUSED = [
    (ONE + "MATCH (a), (b {id: 3}) RETURN a.id AS a, b.id AS b", "comma-separated node patterns"),
    (ONE + "MATCH (b {id: 3}), (a) RETURN a.id AS a, b.id AS b", "comma-separated node patterns"),
    ("MATCH (a) WHERE a.p = 1 WITH a MATCH (a), (b) RETURN a.id AS a, b.id AS b", "comma-separated node patterns"),
    ("MATCH (a {p: 1}) WITH a MATCH (a), (b) RETURN a.id AS a, b.id AS b", "comma-separated node patterns"),
    (ONE + "MATCH p = shortestPath((a)-[*]->(b {id: 3})) RETURN length(p) AS n", "shortestPath"),
    (ONE + "MATCH (b {id: 3}), p = shortestPath((a)-[*]->(b)) RETURN length(p) AS n", "shortestPath"),
    (ONE + "OPTIONAL MATCH p = shortestPath((a)-[*]->(b {id: 3})) RETURN length(p) AS n", "shortestPath"),
    (CHAIN + "OPTIONAL MATCH (b)-[r]->(a) RETURN a.id AS a, b.id AS b", "does not start at the carried node"),
    (CHAIN + "OPTIONAL MATCH p = shortestPath((a)-[*]->(b {id: 4})) RETURN a.id AS a, b.id AS b, length(p) AS n", "shortestPath"),
]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("query,construct", REFUSED)
def test_shapes_that_would_ignore_carried_rows_are_refused(engine: str, query: str, construct: str) -> None:
    with pytest.raises(GFQLValidationError, match=construct):
        _rows(engine, query)


# the nearest shape of each refusal, and the workaround its message names
ANSWERED = [
    ("MATCH (a {id: 1}), (b {id: 3}) RETURN a.id AS a, b.id AS b", [[1, 3]]),
    ("MATCH (a) WITH a MATCH (a), (b {id: 3}) RETURN a.id AS a, b.id AS b", [[1, 3], [2, 3], [3, 3], [4, 3]]),
    (ONE + "MATCH (a)-[r]->(b) RETURN a.id AS a, b.id AS b", [[1, 2]]),
    ("MATCH (a {id: 1}), (b {id: 3}), p = shortestPath((a)-[*]->(b)) RETURN length(p) AS n", [[2]]),
    (CHAIN + "OPTIONAL MATCH (a)<-[r]-(b) RETURN a.id AS a, b.id AS b", [[2, 1]]),
]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("query,expected", ANSWERED)
def test_neighbouring_shapes_still_answer(engine: str, query: str, expected: List[List[Any]]) -> None:
    if engine == "polars" and ("shortestPath" in query or "}), (b" in query or ", (b {id: 3}) RETURN" in query):
        try:
            assert sorted(_rows(engine, query), key=repr) == sorted(expected, key=repr)
        except NotImplementedError:
            pytest.skip("polars declines this shape with or without the change")
        return
    assert sorted(_rows(engine, query), key=repr) == sorted(expected, key=repr)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("query,rows", [
    (ALL + "ORDER BY a", 3),
    (ALL + "ORDER BY a LIMIT 1", 1),
    (VALUES.replace("(a) WITH", "(a {id: 2}) WITH") + "RETURN a.id AS a, b.id AS b, xid ORDER BY a", 1),
])
def test_optional_tail_with_a_bound_edge_id(engine: str, query: str, rows: int) -> None:
    table = _graph(engine, edge_id=True).gfql(query, engine=engine)._nodes
    assert len(table) == rows
