"""Aggregates over two relationship variables must not reuse one relationship.

``MATCH (a)-[r]->(b)<-[s]-(c)`` requires ``r`` and ``s`` to be different
relationships. On a graph whose only edge is ``1 -> 2`` the pattern has no
match, so ``count(DISTINCT b)`` is 0, ``min(b.id)``/``max(b.id)`` are null
and the grouped form returns no rows (#2943). These aggregates used to read
the traversal's matched node set, which does not enforce relationship
uniqueness, and answered as if the single edge matched both hops.

Controls, hand-computed: with two distinct edges ``1 -> 2`` and ``3 -> 2``
the pattern matches once (a=1, b=2, c=3 and a=3, b=2, c=1), so
``count(DISTINCT b)`` is 1, ``min(b.id)`` is 2 and the grouped form is one
row ``(2, 1)``. A single-relationship ``min(b.id)`` on the one-edge graph
still answers 2.
"""
import pandas as pd
import pytest

import graphistry

try:
    import polars as pl
    HAS_POLARS = True
except ImportError:
    HAS_POLARS = False

ENGINES = ["pandas", pytest.param("polars", marks=pytest.mark.skipif(not HAS_POLARS, reason="polars"))]

PATTERN = "MATCH (a)-[r]->(b)<-[s]-(c) "


def _graph(engine: str, edges: pd.DataFrame):
    nodes = pd.DataFrame({"id": [1, 2, 3]})
    if engine == "polars":
        nodes, edges = pl.from_pandas(nodes), pl.from_pandas(edges)
    return graphistry.nodes(nodes, "id").edges(edges, "src", "dst")


def _records(g, query: str, engine: str):
    out = g.gfql(query, engine=engine)._nodes
    if hasattr(out, "to_pandas"):
        out = out.to_pandas()
    return [
        {
            k: (None if pd.isna(v) else (int(v) if isinstance(v, float) and float(v).is_integer() else v))
            for k, v in row.items()
        }
        for row in out.reset_index(drop=True).to_dict("records")
    ]


ONE_EDGE = pd.DataFrame({"src": [1], "dst": [2]})
TWO_EDGES = pd.DataFrame({"src": [1, 3], "dst": [2, 2]})


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("returns,expected", [
    ("RETURN count(DISTINCT b) AS v", [{"v": 0}]),
    ("RETURN min(b.id) AS v", [{"v": None}]),
    ("RETURN max(b.id) AS v", [{"v": None}]),
    ("RETURN b.id AS id, count(DISTINCT b) AS v", []),
], ids=["count_distinct", "min", "max", "grouped_count_distinct"])
def test_two_hops_cannot_reuse_the_only_relationship(engine, returns, expected):
    assert _records(_graph(engine, ONE_EDGE), PATTERN + returns, engine) == expected


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("returns,expected", [
    ("RETURN count(DISTINCT b) AS v", [{"v": 1}]),
    ("RETURN min(b.id) AS v", [{"v": 2}]),
    ("RETURN b.id AS id, count(DISTINCT b) AS v", [{"id": 2, "v": 1}]),
], ids=["count_distinct", "min", "grouped_count_distinct"])
def test_two_distinct_relationships_still_match(engine, returns, expected):
    assert _records(_graph(engine, TWO_EDGES), PATTERN + returns, engine) == expected


@pytest.mark.parametrize("engine", ENGINES)
def test_single_relationship_aggregate_unchanged(engine):
    query = "MATCH (a)-[r]->(b) RETURN min(b.id) AS v"
    assert _records(_graph(engine, ONE_EDGE), query, engine) == [{"v": 2}]
