"""L1-231 R1: non-multihop binding rows must not re-check node membership after the inner join."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pl = pytest.importorskip("polars")

import graphistry  # noqa: E402

Q2 = (
    'MATCH (a)-[r1]->(b)-[r2]->(c) WHERE (r1.FlightDate = r2.FlightDate) '
    'AND (r1.CRSArrTime + 100 <= r2.CRSDepTime) AND (a.airportId = "12892") '
    'AND (c.airportId = "12953") WITH r1.Month AS month, count(*) AS path_count '
    'RETURN month, path_count ORDER BY month'
)


def _semi_count(graph, text):
    from graphistry.compute.gfql import lazy
    plans = []
    orig = lazy.collect

    def spy(lf, *args, **kwargs):
        plans.append(lf.explain(optimized=True))
        return orig(lf, *args, **kwargs)

    lazy.collect = spy
    try:
        graph.gfql(text, engine="polars")
    finally:
        lazy.collect = orig
    return sum(
        1 for plan in plans for line in plan.splitlines() if line.strip().startswith("SEMI JOIN:")
    )


def _graph():
    rng = np.random.default_rng(7)
    n_nodes, n_edges = 30, 600
    src = np.where(rng.random(n_edges) < 0.5, 0, rng.integers(1, n_nodes, n_edges))
    dst = rng.integers(1, n_nodes, n_edges)
    edges = pd.DataFrame({
        "s": src.astype(int),
        "d": dst.astype(int),
        "Month": (rng.integers(1, 5, n_edges)).astype(int),
        "Year": np.full(n_edges, 2020, dtype=int),
        "CRSArrTime": rng.integers(0, 400, n_edges),
        "CRSDepTime": rng.integers(0, 400, n_edges),
        "ArrTime": rng.integers(0, 400, n_edges),
        "DepTime": rng.integers(0, 400, n_edges),
        "FlightDate": [f"2020-0{m}-01" for m in rng.integers(1, 5, n_edges)],
    })
    nodes = pd.DataFrame({
        "id": list(range(n_nodes)),
        "airportId": [str(i) for i in range(n_nodes)],
        "kind": ["X" if i % 3 == 0 else "Y" for i in range(n_nodes)],
    })
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


def _rows(graph, text, engine):
    out = graph.gfql(text, engine=engine)._nodes
    if engine == "polars":
        return sorted(tuple(r.values()) for r in out.to_dicts())
    return sorted(tuple(r.values()) for r in out.to_dict("records"))


def test_two_hop_plan_has_one_semi_join_per_hop():
    assert _semi_count(_graph(), Q2) == 2


QUERIES = [
    ('MATCH (a)-[r1]->(b)-[r2]->(c) WHERE (a.kind = "X") AND (r1.FlightDate = r2.FlightDate) '
     'WITH c.id AS cid, count(*) AS n RETURN cid, n ORDER BY cid'),
    ('MATCH (a)<-[r1]-(b)<-[r2]-(c) WHERE (a.kind = "X") AND (r1.FlightDate = r2.FlightDate) '
     'RETURN count(*) AS n'),
    ('MATCH (a)-[r1]-(b) WHERE (a.kind = "X") RETURN count(*) AS n'),
    ('MATCH (a)-[r1]->(b) WHERE (b.kind = "X") RETURN count(*) AS n'),
]


@pytest.mark.parametrize("query", QUERIES)
def test_deduped_plan_matches_pandas_answers(query):
    assert _rows(_graph(), query, "polars") == _rows(_graph(), query, "pandas")


def _variant_graph(kind):
    nodes = pd.DataFrame({
        "id": list(range(6)),
        "airportId": [str(i) for i in range(6)],
        "kind": ["X", "Y", "X", "Y", "X", "Y"],
    })
    edges = pd.DataFrame({
        "s": [0, 1, 2, 3, 0, 1],
        "d": [1, 2, 3, 4, 5, 2],
        "Month": [1, 2, 3, 4, 1, 2],
        "Year": [2020] * 6,
        "CRSArrTime": [0] * 6,
        "CRSDepTime": [100] * 6,
        "ArrTime": [0] * 6,
        "DepTime": [0] * 6,
        "FlightDate": ["2020-01-01"] * 6,
    })
    if kind == "missing_endpoint":
        nodes = nodes[nodes["id"] != 4]          # edge 3->4 has no node row
    elif kind == "null_endpoint":
        edges.loc[5, "d"] = None
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


@pytest.mark.parametrize("kind", ["missing_endpoint", "null_endpoint"])
def test_endpoint_edge_cases_match_pandas(kind):
    query = ("MATCH (a)-[r1]->(b)-[r2]->(c) WHERE (a.kind = 'X') "
             "AND (r1.FlightDate = r2.FlightDate) RETURN c.id AS cid, count(*) AS n ORDER BY cid")
    graph = _variant_graph(kind)
    assert _rows(graph, query, "polars") == _rows(graph, query, "pandas")
