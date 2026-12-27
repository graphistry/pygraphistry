"""A lazy one-hop query with ``ORDER BY`` and ``LIMIT`` is answered from the matching edges and their endpoints."""
import random

import pytest

import graphistry
from graphistry.compute.gfql.index import index_trace

pl = pytest.importorskip("polars")

ROUTE = "lazy_hop_rows"
NODES = list(range(8))
NAN = float("nan")
TOP = "MATCH (a)-[e {edge_type: 'T'}]->(b) RETURN a.id AS x ORDER BY x DESC LIMIT 4"
INWARD = "MATCH (a)<-[e {edge_type: 'T'}]-(b) RETURN a.id AS x, b.id AS y ORDER BY x, y SKIP 1 LIMIT 5"
SCORES = ("MATCH (a)-[e {edge_type: 'T'}]->(b {kind: 'p'}) "
          "RETURN b.score AS s, a.id AS i ORDER BY s DESC, i LIMIT 5")


def _data(trial):
    """Parallel edges, loops, dangling and null endpoints, two types; scores with NaN and null."""
    rng = random.Random(trial)
    ends = NODES + [99, None]
    edges = [(rng.choice(ends), rng.choice(ends), rng.choice("TTS")) for _ in range(rng.randint(0, 24))]
    score = [rng.choice([1.0, 2.0, NAN, None]) for _ in NODES]
    kind = [rng.choice("pq") for _ in NODES]
    return edges, score, kind


def _graph(edges, score=None, kind=None, lazy=True, ids=None):
    ids = NODES if ids is None else ids
    nodes = pl.DataFrame(
        {"id": ids, "score": score or [1.0] * len(ids), "kind": kind or ["p"] * len(ids)},
        schema={"id": pl.Int64, "score": pl.Float64, "kind": pl.String})
    frame = pl.DataFrame(
        {"src": [e[0] for e in edges], "dst": [e[1] for e in edges], "edge_type": [e[2] for e in edges]},
        schema={"src": pl.Int64, "dst": pl.Int64, "edge_type": pl.String})
    if lazy:
        nodes, frame = nodes.lazy(), frame.lazy()
    return graphistry.nodes(nodes, "id").edges(frame, "src", "dst")


def _run(g, query):
    with index_trace() as trace:
        out = g.gfql(query, engine="polars")._nodes
    served = any(step.get("seam") == ROUTE and step.get("served") for step in map(dict, trace))
    return (out.collect() if isinstance(out, pl.LazyFrame) else out), served


def _matches(edges):
    return [(s, d) for s, d, t in edges if t == "T" and s in NODES and d in NODES]


@pytest.mark.route_engaged("cypher-fast")
def test_top_rows_keep_every_matching_relationship():
    for trial in range(60):
        edges, score, kind = _data(trial)
        out, served = _run(_graph(edges, score, kind), TOP)
        assert served, trial
        assert out["x"].to_list() == sorted((a for a, _ in _matches(edges)), reverse=True)[:4], (trial, edges)
        out, served = _run(_graph(edges, score, kind), INWARD)
        assert served, trial
        assert out.rows() == sorted((d, s) for s, d in _matches(edges))[1:6], (trial, edges)


@pytest.mark.route_engaged("cypher-fast")
def test_missing_values_sort_as_on_the_general_path(monkeypatch):
    for trial in range(60):
        edges, score, kind = _data(trial)
        g = _graph(edges, score, kind)
        monkeypatch.delenv("GFQL_ROUTES_OFF", raising=False)
        on, served = _run(g, SCORES)
        monkeypatch.setenv("GFQL_ROUTES_OFF", "cypher-fast")
        off, served_off = _run(g, SCORES)
        assert served and not served_off, trial
        assert on.schema == off.schema and on.rows() == off.rows(), (trial, edges, score, kind)


@pytest.mark.route_engaged("cypher-fast")
def test_only_the_matching_edges_and_their_endpoints_are_read(monkeypatch):
    from graphistry.compute.gfql.lazy.engine.polars.chain_specializations import lazy_hop_rows as route

    read, real = [], route._collect

    def record(plan, stream=True):
        out = real(plan, stream)
        read.append((out.width, out.height))
        return out

    monkeypatch.setattr(route, "_collect", record)
    edges = [(0, 1, "T"), (0, 1, "T"), (2, 3, "S"), (4, 5, "S")]
    out, served = _run(_graph(edges), TOP)
    assert served and out["x"].to_list() == [0, 0]
    # the two T edges' endpoints, the ids of nodes 0 and 1, then the rows kept by ORDER BY and LIMIT
    assert read == [(2, 2), (1, 2), (3, 2)], read


@pytest.mark.route_engaged("cypher-fast")
@pytest.mark.parametrize("query, lazy, ids", [
    (TOP, False, None),
    (TOP, True, NODES + [1]),
    ("MATCH (a)-[e {edge_type: 'T'}]->(b) RETURN a.id AS x, b.id AS y ORDER BY x LIMIT 4", True, None),
], ids=["eager", "duplicate_node_ids", "partial_order"])
def test_other_shapes_stay_on_the_general_path(monkeypatch, query, lazy, ids):
    edges = [(0, 1, "T"), (1, 2, "T"), (1, 1, "T"), (2, 0, "S")]
    g = _graph(edges, lazy=lazy, ids=ids)
    on, served = _run(g, query)
    monkeypatch.setenv("GFQL_ROUTES_OFF", "cypher-fast")
    assert not served and sorted(on.rows()) == sorted(_run(g, query)[0].rows())


def test_a_policy_keeps_the_general_path():
    with index_trace() as trace:
        _graph([(0, 1, "T")]).gfql(TOP, engine="polars", policy={"preload": lambda context: None})
    assert not any(step.get("seam") == ROUTE and step.get("served") for step in map(dict, trace))


@pytest.mark.route_engaged("cypher-fast")
def test_distinct_rows_are_cut_after_repeats_are_dropped():
    query = "MATCH (a)-[e {edge_type: 'T'}]->(b) RETURN DISTINCT a.id AS x, b.kind AS k ORDER BY x, k SKIP 1 LIMIT 4"
    for trial in range(60):
        edges, score, kind = _data(trial)
        out, served = _run(_graph(edges, score, kind), query)
        assert served, trial
        assert out.rows() == sorted({(s, kind[d]) for s, d in _matches(edges)})[1:5], (trial, edges, kind)


@pytest.mark.route_engaged("cypher-fast")
@pytest.mark.parametrize("where", ["e.w > 0", "e.w <> 5"])
def test_a_nan_relationship_property_never_passes_a_comparison(where):
    """Integer node ids: the relationship values must still be read as the general path reads them."""
    nodes = pl.DataFrame({"id": [0, 1, 2]}).lazy()
    edges = pl.DataFrame({"src": [0, 0], "dst": [1, 2], "edge_type": ["T", "T"], "w": [NAN, 1.0]}).lazy()
    g = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    query = f"MATCH (a)-[e {{edge_type: 'T'}}]->(b) WHERE {where} RETURN b.id AS i ORDER BY i LIMIT 5"
    out, served = _run(g, query)
    assert out.rows() == [(2,)], served  # a second row is the defect
    assert served  # and the right answer must still come from this route


FAR_KIND = "MATCH (a)-[e {edge_type: 'T'}]->(b {kind: 'p'}) RETURN a.id AS x, b.id AS y ORDER BY x, y LIMIT 5"
SKIPPED = "MATCH (a)-[e {edge_type: 'T'}]->(b) RETURN a.id AS x, b.id AS y ORDER BY x, y SKIP 1 LIMIT 3"


def _outcome(g, query):
    """Whether the route served, and the rows or the class of the error it must share with the general path."""
    from graphistry.compute.exceptions import GFQLValidationError

    with index_trace() as trace:
        try:
            out = g.gfql(query, engine="polars")._nodes
            result = ("rows", (out.collect() if isinstance(out, pl.LazyFrame) else out).rows())
        except (GFQLValidationError, NotImplementedError, ValueError, pl.exceptions.PolarsError) as exc:
            result = ("error", type(exc).__name__)
    served = any(step.get("seam") == ROUTE and step.get("served") for step in map(dict, trace))
    return served, result


def _declines_like_the_general_path(g, query, monkeypatch):
    monkeypatch.delenv("GFQL_ROUTES_OFF", raising=False)
    served, on = _outcome(g, query)
    monkeypatch.setenv("GFQL_ROUTES_OFF", "cypher-fast")
    served_off, off = _outcome(g, query)
    assert not served and not served_off
    assert on == off
    return on


@pytest.mark.parametrize("query", [
    "MATCH (a)-[e {edge_type: 'T'}]->(b) WHERE a.score < b.score RETURN a.id AS x ORDER BY x LIMIT 4",
    "MATCH (score)-[e {edge_type: 'T'}]->(b) RETURN b.id AS x ORDER BY x LIMIT 4",
    "MATCH (a)-[e {edge_type: 'T'}]->(b) RETURN a ORDER BY a.id LIMIT 3",
    "MATCH (a)-[e {edge_type: 'T'}]->(b) RETURN a.nope AS x ORDER BY x LIMIT 3",
], ids=["where_across_aliases", "alias_is_a_column", "whole_alias", "absent_property"])
def test_unserved_queries_match_the_general_path(monkeypatch, query):
    edges = [(0, 1, "T"), (1, 2, "T"), (1, 1, "T"), (2, 0, "S")]
    score = [1.0, 2.0, 3.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    _declines_like_the_general_path(_graph(edges, score=score), query, monkeypatch)


def test_node_ids_of_another_dtype_than_the_endpoints_keep_the_general_path(monkeypatch):
    nodes = pl.DataFrame({"id": [0.0, 1.0, 2.0]}).lazy()
    edges = pl.DataFrame({"src": [0, 1], "dst": [1, 2], "edge_type": ["T", "T"]}).lazy()
    g = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    query = "MATCH (a)-[e {edge_type: 'T'}]->(b) RETURN b.id AS i ORDER BY i LIMIT 5"
    kind, rows = _declines_like_the_general_path(g, query, monkeypatch)
    assert kind == "rows" and len(rows) == 2


def test_temporal_constructor_text_is_left_to_the_general_path(monkeypatch):
    stamp = "date({year: 1910, month: 5, day: 6})"
    g = _graph([(0, 1, "T"), (1, 2, "T")], kind=[stamp] * len(NODES))
    query = "MATCH (a)-[e {edge_type: 'T'}]->(b) RETURN b.kind AS k ORDER BY k LIMIT 5"
    _declines_like_the_general_path(g, query, monkeypatch)


@pytest.mark.route_engaged("cypher-fast")
def test_a_property_filter_on_the_far_node():
    edges = [(0, 1, "T"), (0, 2, "T"), (3, 1, "T"), (4, 5, "T"), (6, 1, "S"), (7, 99, "T")]
    kind = ["q", "p", "q", "q", "q", "p", "q", "q"]
    out, served = _run(_graph(edges, kind=kind), FAR_KIND)
    assert served
    assert out.rows() == [(0, 1), (3, 1), (4, 5)]


@pytest.mark.route_engaged("cypher-fast")
def test_parallel_edges_count_each_before_the_skip():
    edges = [(0, 1, "T"), (0, 1, "T"), (0, 1, "T"), (2, 3, "T"), (0, 1, "S")]
    out, served = _run(_graph(edges), SKIPPED)
    assert served
    assert out.rows() == [(0, 1), (0, 1), (2, 3)]


PAIRS = "MATCH (a)-[e {edge_type: 'T'}]->(b) RETURN a.id AS x, b.id AS y ORDER BY x, y LIMIT 3"


def _typed(nodes, src, dst):
    edges = pl.DataFrame({"src": src, "dst": dst}).with_columns(pl.lit("T").alias("edge_type"))
    return graphistry.nodes(pl.DataFrame({"id": nodes}).lazy(), "id").edges(edges.lazy(), "src", "dst")


@pytest.mark.route_engaged("cypher-fast")
def test_node_ids_above_the_float_integer_range_stay_exact():
    low = 2 ** 53
    out, served = _run(_typed([low, low + 1, low + 2], [low + 1, low + 2], [low, low + 1]), PAIRS)
    assert served
    assert out.rows() == [(low + 1, low), (low + 2, low + 1)]


@pytest.mark.route_engaged("cypher-fast")
def test_nan_node_ids_match_the_general_path(monkeypatch):
    nan = float("nan")
    g = _typed([0.0, 1.0, nan], [0.0, 0.0, nan], [1.0, nan, 1.0])
    on, served = _run(g, PAIRS)
    monkeypatch.setenv("GFQL_ROUTES_OFF", "cypher-fast")
    assert served and on.height >= 1
    assert on.equals(_run(g, PAIRS)[0])


@pytest.mark.route_engaged("cypher-fast")
def test_more_matched_nodes_than_the_predicate_limit():
    from graphistry.compute.gfql.lazy.engine.polars.hop_parquet import _MAX_PREDICATE_IDS

    count = _MAX_PREDICATE_IDS + 2
    g = _typed(list(range(2 * count)), list(range(count)), list(range(count, 2 * count)))
    out, served = _run(g, PAIRS)
    assert served
    assert out.rows() == [(0, count), (1, count + 1), (2, count + 2)]


ALL_TOP = "MATCH (a)-[e]->(b) RETURN a.id AS x ORDER BY x DESC LIMIT 4"


def _dense(typed, other=0):
    """``typed`` T relationships and ``other`` S ones among the eight nodes; the limit is 32."""
    return [(i % 8, (i + 1) % 8, "T") for i in range(typed)] + [(i % 8, (i + 3) % 8, "S") for i in range(other)]


@pytest.mark.route_engaged("cypher-fast")
@pytest.mark.parametrize("query, edges", [
    (ALL_TOP, _dense(32)),
    (TOP, _dense(32)),
    (TOP, _dense(32, other=100)),
    (TOP, _dense(3, other=100)),
], ids=["unfiltered_at_limit", "typed_at_limit", "typed_at_limit_in_a_dense_graph", "typed_selective"])
def test_few_matches_per_node_are_served(query, edges):
    out, served = _run(_graph(edges), query)
    assert served and out.height == min(4, sum(1 for e in edges if query == ALL_TOP or e[2] == "T"))


@pytest.mark.parametrize("query, edges", [
    (ALL_TOP, _dense(33)),
    (ALL_TOP, _dense(3, other=30)),
    (TOP, _dense(33)),
    (TOP, _dense(33, other=100)),
], ids=["unfiltered_over_limit", "unfiltered_counts_every_type", "typed_over_limit", "typed_over_limit_in_a_dense_graph"])
def test_many_matches_per_node_keep_the_general_path(monkeypatch, query, edges):
    kind, rows = _declines_like_the_general_path(_graph(edges), query, monkeypatch)
    assert kind == "rows" and len(rows) == 4


def test_a_dense_match_is_declined_before_any_edge_or_node_is_read(monkeypatch):
    from graphistry.compute.gfql.lazy.engine.polars.chain_specializations import lazy_hop_rows as route

    read, real = [], route._collect

    def record(plan, stream=True):
        out = real(plan, stream)
        read.append((out.width, out.height))
        return out

    monkeypatch.setattr(route, "_collect", record)
    out, served = _run(_graph(_dense(33)), ALL_TOP)
    assert not served and out.height == 4
    assert read == [], read


def _record_collects(monkeypatch):
    from graphistry.compute.gfql.lazy.engine.polars.chain_specializations import lazy_hop_rows as route

    read, real = [], route._collect

    def record(plan, stream=True):
        out = real(plan, stream)
        read.append((out.width, out.height))
        return out

    monkeypatch.setattr(route, "_collect", record)
    return read


@pytest.mark.route_engaged("cypher-fast")
def test_only_the_returnable_rows_are_materialized(monkeypatch):
    read = _record_collects(monkeypatch)
    out, served = _run(_graph(_dense(32)), ALL_TOP)
    assert served and out.height == 4
    assert read[-1][1] == 4, read  # 32 matches, LIMIT 4


@pytest.mark.route_engaged("cypher-fast")
def test_distinct_is_applied_before_the_cut():
    edges = [(0, 1, "T")] * 20 + [(2, 3, "T")]
    query = "MATCH (a)-[e {edge_type: 'T'}]->(b) RETURN DISTINCT a.id AS x ORDER BY x LIMIT 2"
    out, served = _run(_graph(edges), query)
    assert served and out["x"].to_list() == [0, 2]


@pytest.mark.route_engaged("cypher-fast")
@pytest.mark.parametrize("order", ["s", "s DESC"])
def test_the_cut_keeps_null_and_nan_order(order, monkeypatch):
    query = f"MATCH (a)-[e {{edge_type: 'T'}}]->(b) RETURN b.score AS s, a.id AS i ORDER BY {order}, i SKIP 1 LIMIT 3"
    edges = [(i, (i + 1) % 8, "T") for i in range(8)]
    score = [None, 2.0, NAN, 1.0, None, 3.0, 0.0, -1.0]
    on, served = _run(_graph(edges, score=score), query)
    monkeypatch.setenv("GFQL_ROUTES_OFF", "cypher-fast")
    assert served and on.rows() == _run(_graph(edges, score=score), query)[0].rows()


@pytest.mark.route_engaged("cypher-fast")
def test_a_computed_column_keeps_the_whole_match_table(monkeypatch):
    read = _record_collects(monkeypatch)
    query = "MATCH (a)-[e {edge_type: 'T'}]->(b) RETURN a.id + 1 AS x ORDER BY x DESC LIMIT 2"
    out, served = _run(_graph(_dense(32)), query)
    assert served and out["x"].to_list() == [8, 8]
    assert len(read) == 2, read


@pytest.mark.route_engaged("cypher-fast")
def test_declining_for_temporal_text_builds_no_match_table(monkeypatch):
    read = _record_collects(monkeypatch)
    stamp = "date({year: 1910, month: 5, day: 6})"
    g = _graph([(0, 1, "T"), (1, 2, "T")], kind=[stamp] * len(NODES))
    with pytest.raises(NotImplementedError):
        _run(g, "MATCH (a)-[e {edge_type: 'T'}]->(b) RETURN b.kind AS k ORDER BY k LIMIT 5")
    assert len(read) == 2, read  # the matched pairs and the endpoint nodes only


@pytest.mark.route_engaged("cypher-fast")
@pytest.mark.parametrize("returned", [
    "a.id AS x, a.id AS y ORDER BY x, y LIMIT 3",
    "a.id AS x, a.id AS y ORDER BY x DESC, y LIMIT 3",
    "DISTINCT a.id AS x, a.id AS y ORDER BY y, x SKIP 1 LIMIT 3",
    "a.id AS x ORDER BY x LIMIT 0",
    "a.id AS x ORDER BY x SKIP 100 LIMIT 5",
    "a.id AS x ORDER BY x SKIP 3 LIMIT 5",
], ids=["same_property_twice", "same_property_mixed", "same_property_distinct", "limit_zero", "skip_past_end",
        "skip_to_the_tail"])
def test_cut_edge_cases_match_the_general_path(returned, monkeypatch):
    query = f"MATCH (a)-[e {{edge_type: 'T'}}]->(b) RETURN {returned}"
    edges = [(0, 1, "T"), (0, 1, "T"), (2, 3, "T"), (1, 1, "T"), (4, 5, "S")]
    on, served = _run(_graph(edges), query)
    monkeypatch.setenv("GFQL_ROUTES_OFF", "cypher-fast")
    off, served_off = _run(_graph(edges), query)
    assert served and not served_off
    assert on.schema == off.schema and on.rows() == off.rows()
