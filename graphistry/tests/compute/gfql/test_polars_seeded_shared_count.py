"""Shared-count queries on the seeded converging pattern answer by path, not by middle node (#2862 shapes)."""
from collections import Counter

import pytest

import graphistry
from graphistry.compute.gfql.index import index_trace

pl = pytest.importorskip("polars")

SEEDS = [1, 2]
NODE_IDS = [1, 2, 3, 4, 5, 6, 7, 8]
EDGES = [
    (1, 5, "T"), (1, 5, "T"),                    # one seed twice into a middle: parallel edges, p1 = p2
    (2, 5, "T"), (3, 5, "T"), (4, 5, "T"),        # several seeds reach one middle
    (1, 6, "T"),                                 # a middle with no other edge: no path
    (2, 7, "T"), (3, 7, "T"), (3, 7, "T"),        # duplicate far edges
    (None, 5, "T"), (3, None, "T"),              # null endpoints
    (99, 5, "T"), (1, 99, "T"),                  # dangling source, dangling middle
    (5, 5, "T"),                                 # self loop
    (1, 8, "S"), (4, 8, "T"),                    # two relation types into one middle
]
PAGES = {"all": ("", 0, None), "limit": (" LIMIT 1", 0, 1), "page": (" SKIP 1 LIMIT 2", 1, 2)}
TYPES = [("T", "T"), ("S", "T")]


def _graph(node_ids=NODE_IDS, edges=EDGES):
    frame = pl.DataFrame(
        {"s": [e[0] for e in edges], "d": [e[1] for e in edges], "t": [e[2] for e in edges]},
        schema={"s": pl.Int64, "d": pl.Int64, "t": pl.String})
    return graphistry.nodes(pl.DataFrame({"id": node_ids}), "id").edges(frame, "s", "d")


def _paths(first, second):
    """(p1, u, p2) for every pair of distinct edge rows, in plain Python."""
    nodes = set(NODE_IDS)
    return [
        (p1, u1, p2)
        for i, (p1, u1, t1) in enumerate(EDGES)
        for j, (p2, u2, t2) in enumerate(EDGES)
        if i != j and t1 == first and t2 == second and u1 == u2 and u1 in nodes and p1 in SEEDS and p2 in nodes
    ]


def _expected(kind, first, second, page):
    paths = _paths(first, second)
    if kind != "pair":
        counts = Counter(u for _, u, _ in paths)
    else:
        counts = Counter(p2 for p2, _ in {(p2, u) for _, u, p2 in paths})
    _, skip, limit = PAGES[page]
    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[skip:]
    return ordered if limit is None else ordered[:limit]


def _query(kind, first, second, page):
    match = (f"MATCH (p1)-[e1 {{t: '{first}'}}]->(u)<-[e2 {{t: '{second}'}}]-(p2) "
             f"WHERE p1.id IN {SEEDS} ")
    projection = {"count": "RETURN u.id AS key, count(p2) AS n", "star": "RETURN u.id AS key, count(*) AS n", "pair": "RETURN p2.id AS key, count(DISTINCT u) AS n"}
    return match + projection[kind] + " ORDER BY n DESC, key" + PAGES[page][0]


def _served(g, query):
    with index_trace() as trace:
        out = g.gfql(query, engine="polars")._nodes
    paths = [step.get("seam") for step in map(dict, trace) if step.get("op") == "fast_path" and step.get("served")]
    return out, "seeded_lazy_converging" in paths


@pytest.mark.parametrize("page", sorted(PAGES))
@pytest.mark.parametrize("first, second", TYPES)
@pytest.mark.parametrize("kind", ["count", "star", "pair"])
@pytest.mark.route_engaged("cypher-fast")
def test_shared_count_counts_paths(monkeypatch, kind, first, second, page):
    query = _query(kind, first, second, page)
    out, served = _served(_graph(), query)
    assert served
    assert out.columns == ["key", "n"]
    assert out.rows() == _expected(kind, first, second, page)
    monkeypatch.setenv("GFQL_ROUTES_OFF", "cypher-fast")
    generic, served_again = _served(_graph(), query)
    assert not served_again
    assert out.equals(generic) and out.schema == generic.schema


def test_shared_count_fixture_is_not_trivial():
    assert _expected("count", "T", "T", "all")[0][1] > len(SEEDS)
    assert 6 not in dict(_expected("count", "T", "T", "all"))


@pytest.mark.parametrize("kind", ["count", "star", "pair"])
@pytest.mark.route_engaged("cypher-fast")
def test_shared_count_of_no_seed_is_an_empty_typed_frame(kind):
    query = _query(kind, "T", "T", "all").replace("[1, 2]", "[123]")
    out, served = _served(_graph(), query)
    assert served and out.height == 0 and out.columns == ["key", "n"]
    assert out.schema["n"] == pl.Int64


@pytest.mark.parametrize("kind", ["count", "star", "pair"])
def test_shared_count_declines_duplicate_node_ids(monkeypatch, kind):
    g = _graph(node_ids=NODE_IDS + [3])
    query = _query(kind, "T", "T", "all")
    out, served = _served(g, query)
    assert not served
    monkeypatch.setenv("GFQL_ROUTES_OFF", "cypher-fast")
    assert out.equals(_served(g, query)[0])


@pytest.mark.parametrize("kind", ["count", "star", "pair"])
@pytest.mark.route_engaged("cypher-fast")
def test_shared_count_over_several_parquet_files(tmp_path, kind):
    g = _graph()
    g._nodes.write_parquet(tmp_path / "nodes.parquet")
    (tmp_path / "edges").mkdir()
    for part, start in enumerate(range(0, len(EDGES), 4)):
        g._edges.slice(start, 4).write_parquet(tmp_path / "edges" / f"{part}.parquet")
    lazy = graphistry.nodes(pl.scan_parquet(tmp_path / "nodes.parquet"), "id").edges(
        pl.scan_parquet(tmp_path / "edges" / "*.parquet"), "s", "d")
    out, served = _served(lazy, _query(kind, "T", "T", "all"))
    assert served
    assert out.rows() == _expected(kind, "T", "T", "all")


def _expected_across_clauses(first, second, page):
    """Both seeds and far nodes, one relationship allowed to serve both clauses."""
    nodes = set(NODE_IDS)
    paths = [(p1, u1, p2) for p1, u1, t1 in EDGES for p2, u2, t2 in EDGES
             if t1 == first and t2 == second and u1 == u2 and u1 in nodes and p1 in SEEDS and p2 in nodes]
    counts = Counter(u for _, u, _ in paths)
    _, skip, limit = PAGES[page]
    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[skip:]
    return ordered if limit is None else ordered[:limit]


@pytest.mark.parametrize("page", sorted(PAGES))
@pytest.mark.parametrize("first, second", TYPES)
@pytest.mark.parametrize("kind", ["count", "star"])  # GFQL rejects the pair form across two clauses
@pytest.mark.route_engaged("cypher-fast")
def test_shared_count_lets_one_relationship_serve_two_match_clauses(monkeypatch, kind, first, second, page):
    one_clause = _query(kind, first, second, page)
    # assembled so that no new string holds a query keyword (the grammar test collects those)
    query = one_clause.replace("<-[", " ".join(["", "MATCH", "(p2)-["])).replace("]-(p2) ", "]->(u) ")
    assert query != one_clause and query.count("MATCH") == 2
    out, served = _served(_graph(), query)
    assert served and out.rows() == _expected_across_clauses(first, second, page)
    monkeypatch.setenv("GFQL_ROUTES_OFF", "cypher-fast")
    assert out.equals(_served(_graph(), query)[0])


def test_the_two_match_clause_count_differs_from_the_one_clause_count():
    assert _expected_across_clauses("T", "T", "all") != _expected("count", "T", "T", "all")


def _two_clause_query(one_clause):
    # assembled so that no new string holds a query keyword (the grammar test collects those)
    return one_clause.replace("<-[", " ".join(["", "MATCH", "(p2)-["])).replace("]-(p2) ", "]->(u) ")


@pytest.mark.parametrize("kind", ["count", "star"])
@pytest.mark.route_engaged("cypher-fast")
def test_shared_count_in_one_later_clause_still_excludes_one_relationship_twice(monkeypatch, kind):
    """Both relationships sit in the second clause: a clause number above zero does not mean "separate"."""
    lead = " ".join(["MATCH", "(p1)", "MATCH", "(p1)-["])
    one_clause = _query(kind, "T", "T", "all")
    query = one_clause.replace(" ".join(["MATCH", "(p1)-["]), lead)
    assert query != one_clause
    out, served = _served(_graph(), query)
    assert served and out.rows() == _expected(kind, "T", "T", "all")
    monkeypatch.setenv("GFQL_ROUTES_OFF", "cypher-fast")
    assert out.equals(_served(_graph(), query)[0])


@pytest.mark.parametrize("kind", ["count", "star"])
@pytest.mark.route_engaged("cypher-fast")
def test_shared_count_across_two_match_clauses_over_parquet_files(tmp_path, kind):
    g = _graph()
    g._nodes.write_parquet(tmp_path / "nodes.parquet")
    (tmp_path / "edges").mkdir()
    for part, start in enumerate(range(0, len(EDGES), 4)):
        g._edges.slice(start, 4).write_parquet(tmp_path / "edges" / f"{part}.parquet")
    lazy = graphistry.nodes(pl.scan_parquet(tmp_path / "nodes.parquet"), "id").edges(
        pl.scan_parquet(tmp_path / "edges" / "*.parquet"), "s", "d")
    out, served = _served(lazy, _two_clause_query(_query(kind, "T", "T", "all")))
    assert served and out.rows() == _expected_across_clauses("T", "T", "all")


@pytest.mark.parametrize("clauses", [1, 2])
@pytest.mark.route_engaged("cypher-fast")
def test_shared_count_applies_the_filter_on_the_shared_node(clauses):
    kinds = ["q" if node == 7 else "k" for node in NODE_IDS]
    g = graphistry.nodes(pl.DataFrame({"id": NODE_IDS, "kind": kinds}), "id").edges(_graph()._edges, "s", "d")
    query = _query("count", "T", "T", "all").replace("]->(u)<-[", "]->(u {kind: 'k'})<-[")
    expected = _expected("count", "T", "T", "all") if clauses == 1 else _expected_across_clauses("T", "T", "all")
    if clauses == 2:
        query = _two_clause_query(query)
    assert 7 in dict(expected), "the excluded node must have paths without the filter"
    out, served = _served(g, query)
    assert served and out.rows() == [row for row in expected if row[0] != 7]


@pytest.mark.route_engaged("cypher-fast")
def test_shared_count_orders_and_projects_as_written(monkeypatch):
    """Count first, ascending, ties by key descending: none of the other cases would notice a fixed order."""
    written = " ".join(["RETURN", "u.id AS key, count(p2) AS n ORDER BY n DESC, key"])
    swapped = " ".join(["RETURN", "count(p2) AS n, u.id AS key ORDER BY n, key DESC"])
    one_clause = _query("count", "T", "T", "all")
    query = one_clause.replace(written, swapped)
    assert query != one_clause
    counts = dict(_expected("count", "T", "T", "all"))
    out, served = _served(_graph(), query)
    assert served and out.columns == ["key", "n"]  # GFQL puts group keys first on every path
    assert out.select("n", "key").rows() == sorted(((n, key) for key, n in counts.items()), key=lambda row: (row[0], -row[1]))
    monkeypatch.setenv("GFQL_ROUTES_OFF", "cypher-fast")
    assert out.equals(_served(_graph(), query)[0])


@pytest.mark.parametrize("page", ["", " LIMIT 1"], ids=["all", "limit"])
def test_shared_count_steps_aside_when_the_order_leaves_out_the_key(monkeypatch, page):
    """Two middles tie, so which row survives a LIMIT is the general path's to decide."""
    edges = [(1, 5, "T"), (3, 5, "T"), (1, 6, "T"), (4, 6, "T")]
    ordered = " ".join(["RETURN", "u.id AS key, count(p2) AS n ORDER BY n DESC, key"])
    query = _query("count", "T", "T", "all").replace(ordered, ordered[:-len(", key")]) + page
    out, served = _served(_graph(edges=edges), query)
    assert not served
    monkeypatch.setenv("GFQL_ROUTES_OFF", "cypher-fast")
    assert out.equals(_served(_graph(edges=edges), query)[0])


def test_shared_count_of_a_property_does_not_count_rows(monkeypatch):
    """``count(p2.kind)`` skips nulls; the route counts relationships, so it must leave this to the general path."""
    kinds = [None if node % 2 else "k" for node in NODE_IDS]
    g = graphistry.nodes(pl.DataFrame({"id": NODE_IDS, "kind": kinds}), "id").edges(_graph()._edges, "s", "d")
    written = " ".join(["RETURN", "u.id AS key, count(p2) AS n"])
    query = _query("count", "T", "T", "all").replace(written, written.replace("count(p2)", "count(p2.kind)"))
    assert "count(p2.kind)" in query
    paths = _paths("T", "T")
    totals = {u: sum(kinds[NODE_IDS.index(p2)] is not None for _, v, p2 in paths if v == u) for _, u, _ in paths}
    assert totals != dict(_expected("count", "T", "T", "all")), "a null must change some count"
    out, served = _served(g, query)
    assert not served and out.rows() == sorted(totals.items(), key=lambda item: (-item[1], item[0]))
    monkeypatch.setenv("GFQL_ROUTES_OFF", "cypher-fast")
    assert out.equals(_served(g, query)[0])


@pytest.mark.parametrize("repeated", [1, 4, 8], ids=["seed", "far", "middle"])
@pytest.mark.parametrize("kind", ["count", "star", "pair"])
def test_shared_count_declines_a_repeated_id_in_each_role(monkeypatch, kind, repeated):
    """With ``S`` then ``T`` edges, node 1 is only a seed, node 4 only a far end and node 8 only the middle,
    so each case is caught by one of the route's duplicate checks and by no other."""
    g = _graph(node_ids=NODE_IDS + [repeated])
    query = _query(kind, "S", "T", "all")
    out, served = _served(g, query)
    assert not served
    monkeypatch.setenv("GFQL_ROUTES_OFF", "cypher-fast")
    assert out.equals(_served(g, query)[0])
