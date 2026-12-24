"""The seeded converging route must not depend on the row order of a lazy edge frame."""
import itertools
from collections import Counter
from datetime import datetime

import pytest

import graphistry
from graphistry.compute.gfql.index import index_trace

pl = pytest.importorskip("polars")

NODES = [1, 2, 3, 4, 10, 11, 12]
EDGES = [(1, 10, "R", 1), (2, 10, "R", 1), (3, 10, "R", 0), (4, 11, "R", 1), (1, 12, "R", 1), (2, 11, "S", 1)]
SEEDS = {"a": "a.id IN [1]", "b": "b.id IN [1]", "both": "a.id IN [1, 4] AND b.id IN [1, 2]"}
MATCHES = {"same": ("{t: 'R'}", "{t: 'R'}"), "other_type": ("{t: 'R'}", "{t: 'S'}"), "overlap": ("{t: 'R'}", "{w: 1}")}


def _edges(reordering):
    frame = pl.DataFrame(EDGES, schema=["s", "d", "t", "w"], orient="row")
    if not reordering:
        return frame.lazy()
    calls = itertools.count()
    return frame.lazy().map_batches(
        lambda df: df.reverse() if next(calls) % 2 else df,
        predicate_pushdown=False, projection_pushdown=False, slice_pushdown=False)


def _predicates(matches):
    return (
        {"{t: 'R'}": lambda e: e[2] == "R", "{t: 'S'}": lambda e: e[2] == "S", "{w: 1}": lambda e: e[3] == 1}[text]
        for text in MATCHES[matches])


def _expected(seeds, matches):
    first, second = _predicates(matches)
    a_ids, b_ids = {"a": ([1], NODES), "b": (NODES, [1]), "both": ([1, 4], [1, 2])}[seeds]
    return sorted({
        e[1] for i, e in enumerate(EDGES) for j, f in enumerate(EDGES)
        if i != j and e[1] == f[1] and first(e) and second(f) and e[0] in a_ids and f[0] in b_ids})


@pytest.mark.route_engaged("cypher-fast")
@pytest.mark.parametrize("reordering", [False, True], ids=["stable", "reordering"])
@pytest.mark.parametrize("matches", sorted(MATCHES))
@pytest.mark.parametrize("seeds", sorted(SEEDS))
def test_distinct_middles_do_not_depend_on_row_order(seeds, matches, reordering):
    first, second = MATCHES[matches]
    g = graphistry.nodes(pl.LazyFrame({"id": NODES}), "id").edges(_edges(reordering), "s", "d")
    query = f"MATCH (a)-[e1 {first}]->(x)<-[e2 {second}]-(b) WHERE {SEEDS[seeds]} RETURN DISTINCT x.id AS id ORDER BY id"
    with index_trace() as trace:
        out = g.gfql(query, engine="polars")._nodes
    assert any(step.get("seam") == "seeded_lazy_converging" and step.get("served") for step in map(dict, trace))
    assert out["id"].to_list() == _expected(seeds, matches)


COUNT_SEEDS = {"one": [1], "two_middles": [1, 4], "two_into_one": [1, 2]}
COUNT_RETURNS = {
    "per_middle": "RETURN x.id AS id, count(b) AS n",
    "star": "RETURN x.id AS id, count(*) AS n",
    "per_far": "RETURN b.id AS id, count(DISTINCT x) AS n",
}


def _expected_counts(kind, seeds, matches):
    first, second = _predicates(matches)
    paths = [
        (f[0], e[1]) for i, e in enumerate(EDGES) for j, f in enumerate(EDGES)
        if i != j and e[1] == f[1] and first(e) and second(f) and e[0] in COUNT_SEEDS[seeds]]
    counts = Counter(x for _, x in paths) if kind != "per_far" else Counter(b for b, _ in set(paths))
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))


@pytest.mark.parametrize("reordering", [False, True], ids=["stable", "reordering"])
@pytest.mark.parametrize("matches", sorted(MATCHES))
@pytest.mark.parametrize("seeds", sorted(COUNT_SEEDS))
@pytest.mark.parametrize("kind", sorted(COUNT_RETURNS))
@pytest.mark.route_engaged("cypher-fast")
def test_shared_counts_do_not_depend_on_row_order(kind, seeds, matches, reordering):
    first, second = MATCHES[matches]
    g = graphistry.nodes(pl.LazyFrame({"id": NODES}), "id").edges(_edges(reordering), "s", "d")
    query = (f"MATCH (a)-[e1 {first}]->(x)<-[e2 {second}]-(b) WHERE a.id IN {COUNT_SEEDS[seeds]} "
             f"{COUNT_RETURNS[kind]} ORDER BY n DESC, id")
    with index_trace() as trace:
        out = g.gfql(query, engine="polars")._nodes
    assert any(step.get("seam") == "seeded_lazy_converging" and step.get("served") for step in map(dict, trace))
    assert out.rows() == _expected_counts(kind, seeds, matches)


def test_expected_counts_are_not_trivial():
    assert _expected_counts("per_middle", "two_into_one", "same") == [(10, 4)]
    assert _expected_counts("per_far", "two_into_one", "same") == [(1, 1), (2, 1), (3, 1)]
    assert _expected_counts("per_middle", "two_middles", "other_type") == [(11, 1)]


TWO_SPELLINGS = {
    "datetime": ("ts", [datetime(2024, 1, 1)], "2024-01-01", "2024-01-01T00:00:00"),
    "label_list": ("labels", [["A", "B"]], "A", "B"),
}


@pytest.mark.route_engaged("cypher-fast")
@pytest.mark.parametrize("returns", [
    "DISTINCT x.id AS id", "x.id AS id, count(b) AS n ORDER BY id", "b.id AS id, count(DISTINCT x) AS n ORDER BY id"])
@pytest.mark.parametrize("case", sorted(TWO_SPELLINGS))
def test_one_edge_matched_by_two_different_strings_is_still_one_edge(case, returns):
    column, values, first, second = TWO_SPELLINGS[case]
    edges = pl.DataFrame({"s": [1], "d": [10], column: values})
    g = graphistry.nodes(pl.DataFrame({"id": [1, 10]}), "id").edges(edges, "s", "d")
    query = (f"MATCH (a)-[e1 {{{column}: '{first}'}}]->(x)<-[e2 {{{column}: '{second}'}}]-(b) "
             f"WHERE a.id IN [1] RETURN {returns}")
    with index_trace() as trace:
        out = g.gfql(query, engine="polars")._nodes
    assert any(step.get("seam") == "seeded_lazy_converging" and step.get("served") for step in map(dict, trace))
    assert out.height == 0  # the only edge cannot be both e1 and e2


def test_expected_answers_are_not_trivial():
    assert _expected("a", "same") == [10]
    assert _expected("both", "other_type") == [11]


@pytest.mark.route_engaged("cypher-fast")
@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
def test_nan_ids_never_connect(lazy):
    nan = float("nan")
    nodes = pl.DataFrame({"id": [0.0, 2.0, nan]})
    edges = pl.DataFrame({"s": [0.0, nan], "d": [2.0, 2.0]})
    if lazy:
        nodes, edges = nodes.lazy(), edges.lazy()
    query = "MATCH (a)-[e1]->(x)<-[e2]-(b) WHERE a.id IN [0] RETURN DISTINCT x.id AS id"
    with index_trace() as trace:
        out = graphistry.nodes(nodes, "id").edges(edges, "s", "d").gfql(query, engine="polars")._nodes
    assert any(step.get("seam") == "seeded_lazy_converging" and step.get("served") for step in map(dict, trace))
    assert out.height == 0


@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
@pytest.mark.route_engaged("cypher-fast")
def test_a_missing_property_is_one_null_whether_stored_as_nan_or_null(lazy):
    nodes = pl.DataFrame({"id": [1, 2, 3, 4, 5], "v": [1.0, 2.0, float("nan"), None, 0.5]})
    edges = pl.DataFrame({"s": [1, 2, 1, 2, 1, 2], "d": [3, 3, 4, 4, 5, 5]})
    if lazy:
        nodes, edges = nodes.lazy(), edges.lazy()
    query = "MATCH (a)-[e1]->(x)<-[e2]-(b) WHERE a.id IN [1] RETURN DISTINCT x.v AS v ORDER BY v"
    with index_trace() as trace:
        out = graphistry.nodes(nodes, "id").edges(edges, "s", "d").gfql(query, engine="polars")._nodes
    assert out.lazy().collect().rows() == [(0.5,), (None,)]
    assert any(step.get("seam") == "seeded_lazy_converging" and step.get("served") for step in map(dict, trace))
