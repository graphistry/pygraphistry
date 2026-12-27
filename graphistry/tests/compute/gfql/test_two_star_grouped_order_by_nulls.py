"""Regression tests for two-star grouped COUNT ORDER BY null placement (#3143).

openCypher ranks NULL as the largest value: ASC puts NULL last, DESC puts NULL first.
Verify per-key null placement for ASC, DESC, and mixed directions with ties, with and
without LIMIT, across pandas, Polars eager, and Polars LazyFrame.
"""
from typing import Any, List, Tuple

import pandas as pd
import pytest

import graphistry


def _repro_graph_pandas():
    nodes = pd.DataFrame({
        "id": [1, 2, 3, 4, 5],
        "kind": list("PPICC"),
        "city": [None, None, None, "b", None],
    })
    edges = pd.DataFrame({
        "s": [1, 2, 1, 2],
        "d": [3, 3, 4, 5],
        "type": ["LIKES", "LIKES", "IN", "IN"],
    })
    return nodes, edges


def _mixed_keys_graph_pandas():
    # 4 persons (1..4) each liking item 10 (so count(p) == 1 per city/region group,
    # except person 5 also likes item 10 and is in (b, None) so that group has n == 2).
    # C nodes:
    #   20: city="a",  region="x"  -> n=1
    #   21: city="a",  region=None -> n=1
    #   22: city=None, region="x"  -> n=1
    #   23: city=None, region=None -> n=1
    #   24: city="b",  region=None -> n=2
    nodes = pd.DataFrame({
        "id": [1, 2, 3, 4, 5, 10, 20, 21, 22, 23, 24],
        "kind": ["P", "P", "P", "P", "P", "I", "C", "C", "C", "C", "C"],
        "city": [None, None, None, None, None, None, "a", "a", None, None, "b"],
        "region": [None, None, None, None, None, None, "x", None, "x", None, None],
    })
    edges = pd.DataFrame({
        "s": [1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 5],
        "d": [10, 10, 10, 10, 10, 20, 21, 22, 23, 24, 24],
        "type": ["LIKES"] * 5 + ["IN"] * 6,
    })
    return nodes, edges


def _run_query(nodes: pd.DataFrame, edges: pd.DataFrame, query: str, mode: str) -> List[Tuple[Any, ...]]:
    if mode == "pandas":
        g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
        out = g.gfql(query, engine="pandas")._nodes
        return [
            tuple(None if pd.isna(v) else v for v in row)
            for row in out.itertuples(index=False, name=None)
        ]

    pl = pytest.importorskip("polars")
    pl_nodes = pl.from_pandas(nodes)
    pl_edges = pl.from_pandas(edges)
    if mode == "polars_lazy":
        pl_nodes = pl_nodes.lazy()
        pl_edges = pl_edges.lazy()
    g = graphistry.nodes(pl_nodes, "id").edges(pl_edges, "s", "d")
    out = g.gfql(query, engine="polars")._nodes
    if isinstance(out, pl.LazyFrame):
        out = out.collect()
    return out.rows()


MODES = pytest.mark.parametrize("mode", ["pandas", "polars_eager", "polars_lazy"])

REPRO_CASES = [
    (
        "n_desc_city_desc_limit1",
        "MATCH (p {kind:'P'})-[:LIKES]->(i {kind:'I'}), (p)-[:IN]->(c {kind:'C'}) "
        "RETURN count(p) AS n, c.city AS city ORDER BY n DESC, city DESC LIMIT 1",
        [(1, None)],
    ),
    (
        "n_desc_city_desc_all",
        "MATCH (p {kind:'P'})-[:LIKES]->(i {kind:'I'}), (p)-[:IN]->(c {kind:'C'}) "
        "RETURN count(p) AS n, c.city AS city ORDER BY n DESC, city DESC",
        [(1, None), (1, "b")],
    ),
    (
        "city_desc_limit1",
        "MATCH (p {kind:'P'})-[:LIKES]->(i {kind:'I'}), (p)-[:IN]->(c {kind:'C'}) "
        "RETURN count(p) AS n, c.city AS city ORDER BY city DESC LIMIT 1",
        [(1, None)],
    ),
    (
        "city_desc_all",
        "MATCH (p {kind:'P'})-[:LIKES]->(i {kind:'I'}), (p)-[:IN]->(c {kind:'C'}) "
        "RETURN count(p) AS n, c.city AS city ORDER BY city DESC",
        [(1, None), (1, "b")],
    ),
    (
        "city_asc_limit1",
        "MATCH (p {kind:'P'})-[:LIKES]->(i {kind:'I'}), (p)-[:IN]->(c {kind:'C'}) "
        "RETURN count(p) AS n, c.city AS city ORDER BY city ASC LIMIT 1",
        [(1, "b")],
    ),
    (
        "city_asc_all",
        "MATCH (p {kind:'P'})-[:LIKES]->(i {kind:'I'}), (p)-[:IN]->(c {kind:'C'}) "
        "RETURN count(p) AS n, c.city AS city ORDER BY city ASC",
        [(1, "b"), (1, None)],
    ),
]


@MODES
@pytest.mark.parametrize("name,query,expected", REPRO_CASES, ids=[c[0] for c in REPRO_CASES])
def test_two_star_grouped_order_by_nulls_repro(mode: str, name: str, query: str, expected: List[Tuple[Any, ...]]) -> None:
    nodes, edges = _repro_graph_pandas()
    assert _run_query(nodes, edges, query, mode) == expected


MIXED_CASES = [
    (
        "city_asc_region_desc_all",
        "MATCH (p {kind:'P'})-[:LIKES]->(i {kind:'I'}), (p)-[:IN]->(c {kind:'C'}) "
        "RETURN count(p) AS n, c.city AS city, c.region AS region ORDER BY city ASC, region DESC",
        [
            (1, "a", None),
            (1, "a", "x"),
            (2, "b", None),
            (1, None, None),
            (1, None, "x"),
        ],
    ),
    (
        "city_asc_region_desc_limit2",
        "MATCH (p {kind:'P'})-[:LIKES]->(i {kind:'I'}), (p)-[:IN]->(c {kind:'C'}) "
        "RETURN count(p) AS n, c.city AS city, c.region AS region ORDER BY city ASC, region DESC LIMIT 2",
        [
            (1, "a", None),
            (1, "a", "x"),
        ],
    ),
    (
        "city_desc_region_asc_all",
        "MATCH (p {kind:'P'})-[:LIKES]->(i {kind:'I'}), (p)-[:IN]->(c {kind:'C'}) "
        "RETURN count(p) AS n, c.city AS city, c.region AS region ORDER BY city DESC, region ASC",
        [
            (1, None, "x"),
            (1, None, None),
            (2, "b", None),
            (1, "a", "x"),
            (1, "a", None),
        ],
    ),
    (
        "city_desc_region_asc_limit2",
        "MATCH (p {kind:'P'})-[:LIKES]->(i {kind:'I'}), (p)-[:IN]->(c {kind:'C'}) "
        "RETURN count(p) AS n, c.city AS city, c.region AS region ORDER BY city DESC, region ASC LIMIT 2",
        [
            (1, None, "x"),
            (1, None, None),
        ],
    ),
    (
        "n_desc_city_asc_region_desc",
        "MATCH (p {kind:'P'})-[:LIKES]->(i {kind:'I'}), (p)-[:IN]->(c {kind:'C'}) "
        "RETURN count(p) AS n, c.city AS city, c.region AS region ORDER BY n DESC, city ASC, region DESC",
        [
            (2, "b", None),
            (1, "a", None),
            (1, "a", "x"),
            (1, None, None),
            (1, None, "x"),
        ],
    ),
]


@MODES
@pytest.mark.parametrize("name,query,expected", MIXED_CASES, ids=[c[0] for c in MIXED_CASES])
def test_two_star_grouped_order_by_mixed_directions_with_ties(
    mode: str, name: str, query: str, expected: List[Tuple[Any, ...]]
) -> None:
    nodes, edges = _mixed_keys_graph_pandas()
    assert _run_query(nodes, edges, query, mode) == expected


@MODES
def test_two_star_grouped_order_by_edge_cases(mode: str) -> None:
    # Empty match
    nodes, edges = _repro_graph_pandas()
    q_empty = (
        "MATCH (p {kind:'MISSING'})-[:LIKES]->(i {kind:'I'}), (p)-[:IN]->(c {kind:'C'}) "
        "RETURN count(p) AS n, c.city AS city ORDER BY n DESC, city DESC LIMIT 1"
    )
    assert _run_query(nodes, edges, q_empty, mode) == []

    # No nulls at all
    nodes_no_null = pd.DataFrame({
        "id": [1, 2, 3, 4, 5],
        "kind": list("PPICC"),
        "city": ["x", "x", "x", "a", "b"],
    })
    q_desc = (
        "MATCH (p {kind:'P'})-[:LIKES]->(i {kind:'I'}), (p)-[:IN]->(c {kind:'C'}) "
        "RETURN count(p) AS n, c.city AS city ORDER BY n DESC, city DESC LIMIT 1"
    )
    assert _run_query(nodes_no_null, edges, q_desc, mode) == [(1, "b")]


@pytest.mark.parametrize("mode", ["pandas", "polars", "polars_lazy", "cudf"])
@pytest.mark.parametrize("limit", ["", " LIMIT 1"])
@pytest.mark.parametrize("count,city", [
    ("n", "__gfql_nullrank_0__"),
    ("__gfql_nullrank_0__", "__gfql_nullrank_1__"),
])
def test_rank_columns_preserve_projected_names(mode: str, limit: str, count: str, city: str) -> None:
    nodes, edges = _repro_graph_pandas()
    query = (
        "MATCH (p {kind:'P'})-[:LIKES]->(i {kind:'I'}), (p)-[:IN]->(c {kind:'C'}) "
        f"RETURN count(p) AS {count}, c.city AS {city} ORDER BY {count} DESC, {city} ASC{limit}"
    )
    if mode == "cudf":
        cudf = pytest.importorskip("cudf")
        nodes, edges = cudf.from_pandas(nodes), cudf.from_pandas(edges)
    elif mode.startswith("polars"):
        pl = pytest.importorskip("polars")
        nodes, edges = pl.from_pandas(nodes), pl.from_pandas(edges)
        if mode == "polars_lazy":
            nodes, edges = nodes.lazy(), edges.lazy()
    graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    out = graph.gfql(query, engine="polars" if mode.startswith("polars") else mode)._nodes
    if mode.startswith("polars") and isinstance(out, pl.LazyFrame):
        out = out.collect()
    assert list(out.columns) == [count, city]
    frame = out if mode == "pandas" else out.to_pandas()
    assert frame[count].tolist() == ([1] if limit else [1, 1])
    assert frame[city].fillna("missing").tolist() == (["b"] if limit else ["b", "missing"])
