"""Seeded two-hop aggregate shapes for the route harness.

These lanes are reached only from compiled Cypher, so each build() returns query text.
"""
from typing import List, Tuple

import pandas as pd

from graphistry.tests.compute.gfql.routes.registry import Frames, register

NODES = pd.DataFrame({"id": [1, 2, 3, 4, 5], "kind": ["P", "C", "C", "P", "P"], "score": [10.0, 20.0, 30.0, None, 50.0]})
# parallel pair 1->2, self-loop 3->3, node 5 has no path
EDGES = pd.DataFrame({"s": [1, 1, 1, 2, 3, 3, 4], "d": [2, 2, 3, 4, 4, 3, 1],
                      "type": ["R", "R", "S", "R", "R", "R", "R"],
                      "active": [True, True, False, True, True, True, True]})
FRAMES = Frames(NODES, EDGES, "id", "s", "d")

A = "MATCH (a {id: 1})"
F, R = "-[]->", "<-[]-"
FF, FR = "-[]->(b)-[]->(c)", "-[]->(b)<-[]-(c)"
RF, RR = "<-[]-(b)-[]->(c)", "<-[]-(b)<-[]-(c)"
FILTERED = "-[{type: 'R'}]->(b)-[{active: true}]->(c)"


def _text(query: str) -> str:
    return query


def _rows(pairs: List[Tuple[str, str]]) -> list:
    return [(label, lambda q=query: _text(q)) for label, query in pairs]


def _distinct(match: str, prop: str = "id") -> str:
    return f"{match} RETURN count(DISTINCT c.{prop}) AS n"


def _grouped(first: str, second: str, seed: int = 1, props: str = "", limit: int = 20) -> str:
    """The grouped lane admits named, type-filtered hops with a total order and a LIMIT."""
    hop1, hop2 = first.replace("[]", f"[r1{props}]"), second.replace("[]", f"[r2{props}]")
    return (
        f"MATCH (p {{id: {seed}}}){hop1}(c1){hop2}(c2) "
        "WHERE r1.type = 'R' AND r2.type = 'R' "
        f"RETURN c2.id AS target, count(*) AS paths ORDER BY paths DESC, target ASC LIMIT {limit}"
    )


DISTINCT = register("two_hop_distinct", _rows([
    ("ff", _distinct(A + FF)), ("fr", _distinct(A + FR)), ("rf", _distinct(A + RF)), ("rr", _distinct(A + RR)),
    ("edge-filters", _distinct(A + FILTERED)),
    ("node-filter", _distinct(A + "-[]->(b)-[]->(c {kind: 'P'})")),
    ("nullable-prop", _distinct(A + FF, "score")),
    ("no-path", _distinct("MATCH (a {id: 5})" + FF)),
]), FRAMES, row_tags={"rf": ("edge-reuse",)})

GROUPED = register("two_hop_grouped", _rows([
    ("ff", _grouped(F, F)), ("fr", _grouped(F, R)), ("rf", _grouped(R, F)), ("rr", _grouped(R, R)),
    ("edge-filters", _grouped(F, F, props=" {active: true}")),
    ("no-path", _grouped(F, F, seed=5)),
    ("limit", _grouped(F, F, limit=1)),
]), FRAMES)
