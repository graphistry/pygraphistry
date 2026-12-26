"""Regression tests for openCypher NULL placement in grouped GFQL ORDER BY (#3143)."""

import pandas as pd
import pytest

import graphistry


def _make_pandas_graph():
    nodes = pd.DataFrame(
        {
            "id": [1, 2, 3, 4, 5],
            "kind": list("PPICC"),
            "city": [None, None, None, "b", None],
        }
    )
    edges = pd.DataFrame(
        {
            "s": [1, 2, 1, 2],
            "d": [3, 3, 4, 5],
            "type": ["LIKES", "LIKES", "IN", "IN"],
        }
    )
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


def _make_polars_graph(pl, lazy: bool = False):
    nodes = pl.DataFrame(
        {
            "id": [1, 2, 3, 4, 5],
            "kind": list("PPICC"),
            "city": [None, None, None, "b", None],
        }
    )
    edges = pl.DataFrame(
        {
            "s": [1, 2, 1, 2],
            "d": [3, 3, 4, 5],
            "type": ["LIKES", "LIKES", "IN", "IN"],
        }
    )
    if lazy:
        nodes = nodes.lazy()
        edges = edges.lazy()
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


def _normalize_rows(df):
    if hasattr(df, "collect"):
        df = df.collect()
    if hasattr(df, "to_pandas"):
        df = df.to_pandas()
    return [
        (int(row["n"]), None if pd.isna(row["city"]) else str(row["city"]))
        for _, row in df.iterrows()
    ]


@pytest.mark.parametrize(
    "order_clause,limit_clause,expected",
    [
        ("ORDER BY n DESC, city DESC", "LIMIT 1", [(1, None)]),
        ("ORDER BY n DESC, city DESC", "", [(1, None), (1, "b")]),
        ("ORDER BY n ASC, city ASC", "LIMIT 1", [(1, "b")]),
        ("ORDER BY n ASC, city ASC", "", [(1, "b"), (1, None)]),
        ("ORDER BY city DESC", "LIMIT 1", [(1, None)]),
        ("ORDER BY city DESC", "", [(1, None), (1, "b")]),
        ("ORDER BY city ASC", "LIMIT 1", [(1, "b")]),
        ("ORDER BY n DESC, city ASC", "LIMIT 1", [(1, "b")]),
        ("ORDER BY n DESC, city ASC", "", [(1, "b"), (1, None)]),
        ("ORDER BY n ASC, city DESC", "LIMIT 1", [(1, None)]),
        ("ORDER BY n ASC, city DESC", "", [(1, None), (1, "b")]),
    ],
)
def test_grouped_order_by_nulls_pandas(order_clause, limit_clause, expected):
    g = _make_pandas_graph()
    q = (
        "MATCH (p {kind:'P'})-[:LIKES]->(i {kind:'I'}), (p)-[:IN]->(c {kind:'C'}) "
        f"RETURN count(p) AS n, c.city AS city {order_clause} {limit_clause}"
    ).strip()
    out = g.gfql(q, engine="pandas")._nodes
    assert _normalize_rows(out) == expected


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize(
    "order_clause,limit_clause,expected",
    [
        ("ORDER BY n DESC, city DESC", "LIMIT 1", [(1, None)]),
        ("ORDER BY n DESC, city DESC", "", [(1, None), (1, "b")]),
        ("ORDER BY n ASC, city ASC", "LIMIT 1", [(1, "b")]),
        ("ORDER BY city DESC", "LIMIT 1", [(1, None)]),
        ("ORDER BY n DESC, city ASC", "LIMIT 1", [(1, "b")]),
        ("ORDER BY n ASC, city DESC", "LIMIT 1", [(1, None)]),
    ],
)
def test_grouped_order_by_nulls_polars(lazy, order_clause, limit_clause, expected):
    pl = pytest.importorskip("polars")
    g = _make_polars_graph(pl, lazy=lazy)
    q = (
        "MATCH (p {kind:'P'})-[:LIKES]->(i {kind:'I'}), (p)-[:IN]->(c {kind:'C'}) "
        f"RETURN count(p) AS n, c.city AS city {order_clause} {limit_clause}"
    ).strip()
    out = g.gfql(q, engine="polars")._nodes
    assert _normalize_rows(out) == expected
