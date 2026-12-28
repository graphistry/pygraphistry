"""Non-multihop binding rows check endpoint membership once, before the join."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pl = pytest.importorskip("polars")

import graphistry  # noqa: E402
from graphistry.tests.compute.gfql.routes.switch import routes_off  # noqa: E402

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


ROUTES = ["polars-seed-first", "polars-row-finish-aggregate", "polars-order-insensitive"]


def _branch_graph(variant, engine, collision=False):
    """Nodes 0-6 (7 is a dangling id). ``dangling`` points edges both ways at an id with no node row.
    ``collision`` adds a second, unlabeled row for id 6 so the ``HAS_Tag`` probe has something to narrow."""
    nodes = pd.DataFrame({
        "id": [0, 1, 2, 3, 4, 5, 6],
        "kind": ["X", "X", "Y", "X", "Y", "X", "Y"],
        "label__Tag": [False, False, False, False, False, True, True],
    })
    if collision:
        nodes = pd.concat([nodes, pd.DataFrame({"id": [6], "kind": ["Y"], "label__Tag": [False]})], ignore_index=True)
    edges = pd.DataFrame({"s": [0, 0, 1, 2, 3, 4, 1, 0, 2, 5], "d": [1, 2, 3, 3, 4, 5, 6, 6, 5, 1],
                          "type": ["T", "T", "T", "T", "T", "T", "HAS_TAG", "HAS_TAG", "HAS_TAG", "T"]})
    if variant == "dangling":
        edges = pd.concat([edges, pd.DataFrame({"s": [0, 1, 7, 7], "d": [7, 7, 1, 3],
                                                "type": ["T", "HAS_TAG", "T", "T"]})], ignore_index=True)
    if engine == "polars":
        nodes, edges = pl.from_pandas(nodes), pl.from_pandas(edges)
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


RET = " RETURN b.id AS bid, count(*) AS n ORDER BY bid"
#: branch -> (query without a destination filter, the same with one that removes endpoints)
BRANCHES = {
    "forward": ("MATCH (a)-[r1]->(b)" + RET, "MATCH (a)-[r1]->(b {kind: 'X'})" + RET),
    "two-hop": ("MATCH (a)-[r1]->(m)-[r2]->(b)" + RET, "MATCH (a)-[r1]->(m)-[r2]->(b {kind: 'X'})" + RET),
    "reverse": ("MATCH (a)<-[r1]-(b)" + RET, "MATCH (a)<-[r1]-(b {kind: 'X'})" + RET),
    "undirected": ("MATCH (a)-[r1]-(b)" + RET, "MATCH (a)-[r1]-(b {kind: 'X'})" + RET),
    # two hops: a single HAS_Tag hop is answered by a fast path before the binding-row builder
    "label-probe": ("MATCH (a)-[r1:T]->(m)-[:HAS_TAG]->(b)" + RET, "MATCH (a)-[r1:T]->(m)-[:HAS_TAG]->(b {kind: 'X'})" + RET),
    "reentry": ("MATCH (a {kind: 'X'}) WITH a MATCH (a)-[r1]->(b)" + RET,
                "MATCH (a {kind: 'X'}) WITH a MATCH (a)-[r1]->(b {kind: 'X'})" + RET),
    "seed-first": ("MATCH (a {kind: 'X'})-[r1]->(b)" + RET, "MATCH (a {kind: 'X'})-[r1]->(b {kind: 'X'})" + RET),
}


def _answer(variant, query, engine, off=False, collision=False):
    with routes_off(ROUTES if off else []):
        out = _branch_graph(variant, engine, collision).gfql(query, engine=engine)._nodes
    records = out.to_dicts() if engine == "polars" else out.to_dict("records")
    return [(int(r["bid"]), int(r["n"])) for r in records]


@pytest.fixture
def seed_first_at_any_size(monkeypatch):
    from graphistry.compute.gfql.lazy.engine.polars import row_pipeline
    monkeypatch.setattr(row_pipeline, "CPU_SEED_FIRST_MAX_SEED_SHARE", 1.0)
    for key in ("no_prefilter", "with_prefilter"):
        row_pipeline.set_cpu_seed_first_min_edge_rows(key, 1)
    yield
    for key in ("no_prefilter", "with_prefilter"):
        row_pipeline.set_cpu_seed_first_min_edge_rows(key, None)


@pytest.mark.parametrize("off", [False, True], ids=["routes-on", "routes-off"])
@pytest.mark.parametrize("variant", ["plain", "dangling"])
@pytest.mark.parametrize("filtered", [0, 1], ids=["all-destinations", "destination-filter"])
@pytest.mark.parametrize("branch", list(BRANCHES))
def test_every_single_hop_branch_drops_edges_to_excluded_endpoints(branch, filtered, variant, off, seed_first_at_any_size):
    query = BRANCHES[branch][filtered]
    got = _answer(variant, query, "polars", off)
    assert got and got == _answer(variant, query, "pandas")
    assert all(bid != 7 for bid, _ in got)
    if filtered:
        assert got != _answer(variant, BRANCHES[branch][0], "polars", off)


@pytest.mark.parametrize("off", [False, True], ids=["routes-on", "routes-off"])
@pytest.mark.parametrize("variant", ["plain", "dangling"])
def test_label_probe_with_colliding_ids_narrows_as_pandas_does(variant, off):
    query = BRANCHES["label-probe"][0]
    got = _answer(variant, query, "polars", off, collision=True)
    assert got and got == _answer(variant, query, "pandas", collision=True)


@pytest.mark.route_engaged("polars-seed-first")
def test_the_seed_first_branch_case_really_restricts(seed_first_at_any_size):
    from graphistry.compute.gfql.index.api import index_trace
    with routes_off(["cypher-fast"]), index_trace() as steps:
        _branch_graph("dangling", "polars").gfql(BRANCHES["seed-first"][0], engine="polars")
    assert any(s.get("seam") == "seed_first_edge_restriction" and s.get("served") for s in steps)

