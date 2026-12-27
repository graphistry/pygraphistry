"""Seeded three-hop ``DISTINCT`` targets: the staged route against brute-force trails, self-loops included."""
import random

import pytest

import graphistry
from graphistry.compute.gfql.index import index_trace

pl = pytest.importorskip("polars")

NODES = list(range(7))
KIND = {n: "p" if n % 3 == 1 else "q" for n in NODES}  # 1 and 4 are "p"
EVERY = {name: set(NODES) for name in "bcd"}
TYPES = [("R", "R", "R"), ("R", "S", "R"), ("R", "R", "S")]
TRIALS = 60


def _edges(trial, types):
    """Random edges with self-loops and parallels on nodes 0-4 (7 dangles), plus two fixed structures:
    a spine 0->1->2->4 that is a trail, and 0->5 with one loop on 5, whose only walk to 5 repeats that loop."""
    rng = random.Random(trial)
    ends = [0, 1, 2, 3, 4, 7]
    edges = [(rng.choice(ends), rng.choice(ends), rng.choice("RRS")) for _ in range(rng.randrange(4, 16))]
    edges += [(n, n, "R") for n in ends[:3] if rng.random() < 0.4]
    spine = [(0, 1, types[0]), (1, 2, types[1]), (2, 4, types[2])]
    trap = [(0, 5, types[0]), (5, 5, types[1])]
    out = edges + spine + trap
    rng.shuffle(out)
    return out


def _trails(edges, seeds, types, allow=EVERY, unique=True):
    rows = [(i, s, d, t) for i, (s, d, t) in enumerate(edges) if s in NODES and d in NODES]
    x, y, z = types
    return sorted({
        d for i, a, b, t in rows if a in seeds and t == x and b in allow["b"]
        for j, b2, c, u in rows if b2 == b and u == y and c in allow["c"] and (j != i or not unique)
        for k, c2, d, v in rows if c2 == c and v == z and d in allow["d"] and (k not in (i, j) or not unique)})


def _graph(edges, lazy):
    nodes = pl.DataFrame({"id": NODES, "kind": [KIND[n] for n in NODES]})
    frame = pl.DataFrame(edges, schema={"src": pl.Int64, "dst": pl.Int64, "t": pl.String}, orient="row")
    if lazy:
        nodes, frame = nodes.lazy(), frame.lazy()
    return graphistry.nodes(nodes, "id").edges(frame, "src", "dst")


def _run(g, query):
    with index_trace() as trace:
        out = g.gfql(query, engine="polars")._nodes
    served = any(step.get("seam") == "seeded_three_hop" and step.get("served") for step in map(dict, trace))
    return (out.collect() if isinstance(out, pl.LazyFrame) else out)["id"].to_list(), served


def _query(seeds, types, b="", c="", d=""):
    x, y, z = types
    return (f"MATCH (a)-[e1 {{t: '{x}'}}]->(b{b})-[e2 {{t: '{y}'}}]->(c{c})-[e3 {{t: '{z}'}}]->(d{d}) "
            f"WHERE a.id IN {seeds} RETURN DISTINCT d.id AS id ORDER BY id")


@pytest.mark.route_engaged("cypher-fast")
@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
@pytest.mark.parametrize("types", TYPES, ids=["".join(t) for t in TYPES])
def test_three_hop_targets_are_trail_targets(types, lazy):
    corrected = 0
    for trial in range(TRIALS):
        edges = _edges(trial, types)
        seeds = [0] if trial % 2 else [0, 1]
        want = _trails(edges, seeds, types)
        got, served = _run(_graph(edges, lazy), _query(seeds, types))
        assert served and got == want, (trial, seeds, edges)
        assert 4 in want  # the spine
        corrected += want != _trails(edges, seeds, types, unique=False)
    if types == ("R", "R", "R"):
        assert corrected > TRIALS // 2  # in most graphs a walk reaches node 5 only by repeating an edge


@pytest.mark.route_engaged("cypher-fast")
@pytest.mark.parametrize("filtered", ["b", "c", "d"])
def test_three_hop_node_filters_apply_at_their_hop(filtered):
    # "p" is {1, 4}: the spine satisfies a filter on b (1) or d (4); for c, 1 is reached through a loop or not at all
    allow = dict(EVERY, **{filtered: {n for n in NODES if KIND[n] == "p"}})
    types = ("R", "R", "R")
    for trial in range(TRIALS):
        edges = _edges(trial, types)
        want = _trails(edges, [0, 1], types, allow)
        got, served = _run(_graph(edges, False), _query([0, 1], types, **{filtered: " {kind: 'p'}"}))
        assert served and got == want, (trial, edges)
        if filtered != "c":
            assert want


R3 = ("R", "R", "R")
LOOPS = {
    "one_seed_loop": ([(0, 0)], []),
    "two_parallel_seed_loops": ([(0, 0)] * 2, []),
    "three_parallel_seed_loops": ([(0, 0)] * 3, [0]),
    "one_loop_at_b": ([(0, 1), (1, 1)], []),
    "two_loops_at_b": ([(0, 1), (1, 1), (1, 1)], [1]),
    "seed_loop_and_edge": ([(0, 0), (0, 1)], []),
    "two_seed_loops_and_edge": ([(0, 0), (0, 0), (0, 1)], [1]),
    "there_and_back_once": ([(0, 1), (1, 0)], []),
    "there_and_back_twice": ([(0, 1), (0, 1), (1, 0)], [1]),
    "nothing_can_repeat": ([(0, 1), (1, 2), (2, 3), (1, 4)], [3]),
}


@pytest.mark.route_engaged("cypher-fast")
@pytest.mark.parametrize("case", sorted(LOOPS))
def test_each_way_of_repeating_a_relationship(case):
    pairs, want = LOOPS[case]
    edges = [(s, d, "R") for s, d in pairs]
    assert _trails(edges, [0], R3) == want
    got, served = _run(_graph(edges, False), _query([0], R3))
    assert served and got == want


def test_three_hop_route_off_gives_the_same_answer(monkeypatch):
    edges = _edges(3, R3)
    query = _query([0, 1], R3)
    on = _run(_graph(edges, False), query)[0]
    monkeypatch.setenv("GFQL_ROUTES_OFF", "cypher-fast")
    off, served = _run(_graph(edges, False), query)
    assert not served and on == off


@pytest.mark.route_engaged("cypher-fast")
@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
def test_only_small_eager_inputs_leave_the_streaming_engine(monkeypatch, lazy):
    from graphistry.compute.gfql.lazy.engine.polars.chain_specializations import seeded_three_hop as route

    streamed, real = [], route._collect

    def record(plan, stream=True):
        streamed.append(stream)
        return real(plan, stream)

    monkeypatch.setattr(route, "_collect", record)
    edges = _edges(3, R3)
    got, served = _run(_graph(edges, lazy), _query([0, 1], R3))
    assert served and got == _trails(edges, [0, 1], R3)
    reads = 2 if lazy else 0  # small lazy inputs are read once, streaming, then handled like eager ones
    assert streamed[:reads] == [True] * reads and set(streamed[reads:]) == {False}
    monkeypatch.setattr(route, "_SMALL_FRAME_ROWS", 0)  # a hop looks up reached ids; the engine is unchanged
    del streamed[:]
    assert _run(_graph(edges, lazy), _query([0, 1], R3))[0] == got
    assert set(streamed[reads:]) == {False}
    monkeypatch.setattr(route, "_IN_MEMORY_ROWS", 0)
    del streamed[:]
    assert _run(_graph(edges, lazy), _query([0, 1], R3))[0] == got
    assert set(streamed) == {True}


@pytest.mark.route_engaged("cypher-fast")
@pytest.mark.parametrize("tail, routed", [
    ("d.id AS id ORDER BY id LIMIT 1", True),
    ("d.id AS id ORDER BY id SKIP 1", True),
    ("d.id AS id, d.kind AS kind ORDER BY id, kind LIMIT 1", True),
    ("d.id AS id LIMIT 1", False),
    ("d.id AS id SKIP 1", False),
    ("d.id AS id, d.kind AS kind ORDER BY kind LIMIT 1", False),
])
def test_three_hop_cuts_rows_only_under_a_total_order(monkeypatch, tail, routed):
    edges = [(0, 1, "R"), (1, 2, "R"), (2, 3, "R"), (2, 4, "R"), (2, 5, "R")]
    query = _query([0], R3).split("d.id AS id")[0] + tail
    got, served = _run(_graph(edges, False), query)
    assert served == routed
    monkeypatch.setenv("GFQL_ROUTES_OFF", "cypher-fast")
    assert _run(_graph(edges, False), query)[0] == got


def test_three_hop_never_returns_temporal_constructor_text():
    nodes = pl.DataFrame({"id": [0, 1, 2, 3], "note": ["a", "a", "a", "date({year: 2020})"]})
    edges = pl.DataFrame({"src": [0, 1, 2], "dst": [1, 2, 3]})
    query = "MATCH (a)-[e1]->(b)-[e2]->(c)-[e3]->(d) WHERE a.id IN [0] RETURN DISTINCT d.note AS note"
    with pytest.raises(NotImplementedError):
        graphistry.nodes(nodes, "id").edges(edges, "src", "dst").gfql(query, engine="polars")


OTHER_SHAPES = {
    "reverse_hop": "MATCH (a)-[e1]->(b)<-[e2]-(c)-[e3]->(d) WHERE a.id IN [0] RETURN DISTINCT d.id AS id ORDER BY id",
    "no_seed": "MATCH (a)-[e1]->(b)-[e2]->(c)-[e3]->(d) RETURN DISTINCT d.id AS id ORDER BY id",
    "middle_returned": "MATCH (a)-[e1]->(b)-[e2]->(c)-[e3]->(d) WHERE a.id IN [0] RETURN DISTINCT c.id AS id ORDER BY id",
    "two_aliases_compared": (
        "MATCH (a)-[e1]->(b)-[e2]->(c)-[e3]->(d) WHERE a.id IN [0] AND b.id < d.id RETURN DISTINCT d.id AS id ORDER BY id"),
    "alias_named_like_a_column": (
        "MATCH (a)-[e1]->(b)-[e2]->(c)-[e3]->(kind) WHERE a.id IN [0] RETURN DISTINCT kind.id AS id ORDER BY id"),
    "all_rows": "MATCH (a)-[e1]->(b)-[e2]->(c)-[e3]->(d) WHERE a.id IN [0] RETURN d.id AS id ORDER BY id",
}


@pytest.mark.route_engaged("cypher-fast")
@pytest.mark.parametrize("shape", sorted(OTHER_SHAPES))
def test_other_three_hop_shapes_decline_and_keep_their_answer(monkeypatch, shape):
    edges = [(0, 1, "R"), (1, 0, "R"), (1, 2, "R"), (2, 3, "S"), (3, 0, "R"), (0, 0, "R"), (2, 1, "R")]
    got, served = _run(_graph(edges, False), OTHER_SHAPES[shape])
    assert not served
    assert got
    monkeypatch.setenv("GFQL_ROUTES_OFF", "cypher-fast")
    assert _run(_graph(edges, False), OTHER_SHAPES[shape])[0] == got


@pytest.mark.route_engaged("cypher-fast")
def test_three_hop_declines_ids_of_another_type():
    nodes = pl.DataFrame({"id": [0, 1, 2, 3]})
    edges = pl.DataFrame({"src": [0, 1, 2], "dst": [1, 2, 3]}, schema={"src": pl.Int32, "dst": pl.Int32})
    g = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    got, served = _run(g, OTHER_SHAPES["no_seed"].replace(" RETURN", " WHERE a.id IN [0] RETURN"))
    assert (got, served) == ([3], False)


@pytest.mark.route_engaged("cypher-fast")
def test_contradicting_relationship_filters_match_nothing():
    got, _ = _run(_graph([(0, 1, "R"), (1, 2, "R"), (2, 3, "R")], False), (
        "MATCH (a)-[e1 {t: 'R'}]->(b)-[e2]->(c)-[e3]->(d) WHERE a.id IN [0] AND e1.t = 'S' "
        "RETURN DISTINCT d.id AS id ORDER BY id"))
    assert got == []


@pytest.mark.route_engaged("cypher-fast")
def test_three_hop_nan_ids_never_connect(monkeypatch):
    nan = float("nan")
    nodes = pl.DataFrame({"id": [0.0, 1.0, 2.0, nan]})
    edges = pl.DataFrame({"src": [0.0, nan, 2.0], "dst": [nan, 2.0, 1.0]})
    g = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    query = _query([0], ("R", "R", "R")).replace(" {t: 'R'}", "")
    assert _run(g, query) == ([], True)
    monkeypatch.setenv("GFQL_ROUTES_OFF", "cypher-fast")
    assert _run(g, query) == ([], False)


@pytest.mark.route_engaged("cypher-fast")
def test_text_results_are_not_read_for_every_node(monkeypatch):
    from graphistry.compute.gfql.lazy.engine.polars.chain_specializations import seeded_three_hop as route

    read, real = [], route._read_up_to

    def spy(frame, columns, limit):
        read.append(list(dict.fromkeys(columns)))
        return real(frame, columns, limit)

    monkeypatch.setattr(route, "_read_up_to", spy)
    nodes = pl.LazyFrame({"id": NODES, "name": [f"n{n}" for n in NODES]})
    edges = pl.LazyFrame({"s": [0, 1, 2], "d": [1, 2, 3]})
    query = "MATCH (a)-[e1]->(b)-[e2]->(c)-[e3]->(z) WHERE a.id IN [0] RETURN DISTINCT z.name AS name ORDER BY name"
    with index_trace() as trace:
        out = graphistry.nodes(nodes, "id").edges(edges, "s", "d").gfql(query, engine="polars")._nodes
    out = out.collect() if isinstance(out, pl.LazyFrame) else out
    assert out["name"].to_list() == ["n3"]
    assert any(step.get("seam") == "seeded_three_hop" and step.get("served") for step in map(dict, trace))
    assert len(read) == 2 and "name" not in read[1], read


@pytest.mark.route_engaged("cypher-fast")
def test_list_results_are_not_read_for_every_node(monkeypatch):
    from graphistry.compute.gfql.lazy.engine.polars.chain_specializations import seeded_three_hop as route

    read, real = [], route._read_up_to

    def spy(frame, columns, limit):
        read.append(list(dict.fromkeys(columns)))
        return real(frame, columns, limit)

    monkeypatch.setattr(route, "_read_up_to", spy)
    nodes = pl.LazyFrame({"id": NODES, "tags": [[f"t{n}"] for n in NODES]})
    edges = pl.LazyFrame({"s": [0, 1, 2], "d": [1, 2, 3]})
    query = "MATCH (a)-[e1]->(b)-[e2]->(c)-[e3]->(z) WHERE a.id IN [0] RETURN DISTINCT z.tags AS tags"
    with index_trace() as trace:
        out = graphistry.nodes(nodes, "id").edges(edges, "s", "d").gfql(query, engine="polars")._nodes
    out = out.collect() if isinstance(out, pl.LazyFrame) else out
    assert out["tags"].to_list() == [["t3"]]
    assert any(step.get("seam") == "seeded_three_hop" and step.get("served") for step in map(dict, trace))
    assert len(read) == 2 and "tags" not in read[1], read


@pytest.mark.route_engaged("cypher-fast")
@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
@pytest.mark.parametrize("split, query", [
    (1, "MATCH (a)-[e1]->(b) MATCH (b)-[e2]->(c)-[e3]->(d) WHERE a.id IN [0] RETURN DISTINCT d.id AS id ORDER BY id"),
    (2, "MATCH (a)-[e1]->(b)-[e2]->(c) MATCH (c)-[e3]->(d) WHERE a.id IN [0] RETURN DISTINCT d.id AS id ORDER BY id"),
], ids=["after_one", "after_two"])
def test_a_relationship_may_serve_two_match_clauses_over_three_hops(split, query, lazy):
    """A loop at the seed: reuse across the clause boundary reaches a node one clause cannot."""
    edges = [(0, 0, "R"), (0, 1, "R"), (1, 0, "R")]
    rows = [(i, s, d) for i, (s, d, _) in enumerate(edges)]
    want = sorted({z for i, a, b in rows if a == 0
                   for j, x, c in rows if x == b and (split == 1 or j != i)
                   for k, y, z in rows if y == c and (split == 2 or k != j)})
    assert want == [0, 1]
    got, served = _run(_graph(edges, lazy), query)
    assert got == want and not served


def _two_paths(nan_node, nan_edge, lazy):
    """Two disjoint walks from 0: ``0-1-2-3`` carries the NaN, ``0-4-5-6`` is clean."""
    nan = float("nan")
    nodes = pl.DataFrame({"id": NODES, "score": [nan if n == nan_node else 1.0 for n in NODES]})
    ends = [(0, 1), (1, 2), (2, 3), (0, 4), (4, 5), (5, 6)]
    edges = pl.DataFrame({"src": [s for s, _ in ends], "dst": [d for _, d in ends],
                          "w": [nan if i == nan_edge else 1.0 for i in range(len(ends))]})
    if lazy:
        nodes, edges = nodes.lazy(), edges.lazy()
    return graphistry.nodes(nodes, "id").edges(edges, "src", "dst")


@pytest.mark.route_engaged("cypher-fast")
@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
@pytest.mark.parametrize("where,nan_node,nan_edge", [
    ("b.score > 0", 1, None), ("b.score <> 5", 1, None), ("d.score > 0", 3, None), ("e1.w > 0", None, 0),
], ids=["middle", "middle_different", "target", "relationship"])
def test_a_nan_value_never_passes_a_comparison_beside_a_map_seed(where, nan_node, nan_edge, lazy):
    """A map seed and one comparison are both filter dicts, so the staged route compares the value itself."""
    query = (f"MATCH (a {{id: 0}})-[e1]->(b)-[e2]->(c)-[e3]->(d) WHERE {where} "
             "RETURN DISTINCT d.id AS id ORDER BY id")
    got, served = _run(_two_paths(nan_node, nan_edge, lazy), query)
    assert got == [6], served  # a wrong list is the defect
    assert served  # and a right one must still come from the staged route


@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
def test_a_returned_nan_is_null_and_one_distinct_row(lazy):
    """Green today, by reading: the suffix runs through ``chain()``, which reads NaN as null before DISTINCT."""
    nan = float("nan")
    nodes = pl.DataFrame({"id": NODES, "score": [1.0, 1.0, 1.0, nan, 1.0, 1.0, None]})
    edges = pl.DataFrame({"src": [0, 1, 2, 0, 4, 5], "dst": [1, 2, 3, 4, 5, 6]})
    if lazy:
        nodes, edges = nodes.lazy(), edges.lazy()
    query = "MATCH (a)-[e1]->(b)-[e2]->(c)-[e3]->(d) WHERE a.id IN [0] RETURN DISTINCT d.score AS v"
    out = graphistry.nodes(nodes, "id").edges(edges, "src", "dst").gfql(query, engine="polars")._nodes
    if isinstance(out, pl.LazyFrame):
        out = out.collect()
    assert out.rows() == [(None,)]


ANONYMOUS = "MATCH (a)-[]->()-[]->()-[]->(d) WHERE a.id IN [0] RETURN DISTINCT d.id AS id ORDER BY id"
COUNTED = "MATCH (a)-[]->()-[]->()-[]->(d) WHERE a.id IN [0] RETURN count(DISTINCT d.id) AS id"


@pytest.mark.route_engaged("cypher-fast")
@pytest.mark.parametrize("case", sorted(LOOPS))
def test_unnamed_patterns_and_distinct_counts_follow_trails(case):
    pairs, want = LOOPS[case]
    graph = _graph([(s, d, "R") for s, d in pairs], False)
    got, served = _run(graph, ANONYMOUS)
    assert served and got == want
    got, served = _run(graph, COUNTED)
    assert got == [len(want)]
    assert served is bool(want)  # a zero count is left to the general path, which supplies the row


@pytest.mark.route_engaged("cypher-fast")
@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
def test_unnamed_patterns_and_distinct_counts_match_brute_force(lazy):
    for trial in range(TRIALS):
        edges = [(s, d, "R") for s, d, _ in _edges(trial, R3)]
        want = _trails(edges, [0], R3)
        graph = _graph(edges, lazy)
        got, served = _run(graph, ANONYMOUS)
        assert served and got == want, (trial, edges)
        got, served = _run(graph, COUNTED)
        assert served is bool(want) and got == [len(want)], (trial, edges)


@pytest.mark.route_engaged("cypher-fast")
def test_the_same_count_twice_is_one_column_of_targets(monkeypatch):
    query = ("MATCH (a)-[]->()-[]->()-[]->(d) WHERE a.id IN [0] "
             "RETURN count(DISTINCT d.id) AS id, count(DISTINCT d.id) AS again, count(DISTINCT d.kind) AS kinds")
    graph = _graph(_edges(3, R3), False)
    with index_trace() as trace:
        on = graph.gfql(query, engine="polars")._nodes
    assert any(step.get("seam") == "seeded_three_hop" and step.get("served") for step in map(dict, trace))
    monkeypatch.setenv("GFQL_ROUTES_OFF", "cypher-fast")
    assert on.rows() == graph.gfql(query, engine="polars")._nodes.rows()
    assert on["id"].item() == on["again"].item() == len(_trails(_edges(3, R3), [0], R3))
