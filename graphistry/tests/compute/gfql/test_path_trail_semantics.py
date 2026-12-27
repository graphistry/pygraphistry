"""Round-005 var-length path TRAIL semantics + lane-consistency pins (#1903).

openCypher trail semantics, hand-computed per fixture: each distinct edge
SEQUENCE is one row; a relationship binds at most once per path (edges never
repeat, nodes may); one MATCH has ONE cardinality regardless of what the
RETURN projects; a plain-MATCH shortestPath with no path emits NO row (only
OPTIONAL MATCH null-extends).

polars is parity-or-NIE: it matches the pandas oracle or declines honestly.
Fixtures: DIAMOND a->b1->c, a->b2->c, c->d; TRI directed 3-cycle; SELF
self-loop s->s plus s->t; PARA parallel a->b x2 plus b->c; LINE p1->p2->p3->p4
with disconnected q1.
"""
import random

import pandas as pd
import pytest

import graphistry
from graphistry.compute.exceptions import GFQLValidationError

try:
    import polars as pl
    HAS_POLARS = True
except ImportError:
    HAS_POLARS = False

polars_only = pytest.mark.skipif(not HAS_POLARS, reason="polars not installed")

ENGINES = ["pandas", pytest.param("polars", marks=polars_only)]

FIXTURES = {
    "DIAMOND": (
        pd.DataFrame({"id": ["a", "b1", "b2", "c", "d"]}),
        pd.DataFrame({
            "s": ["a", "a", "b1", "b2", "c"],
            "d": ["b1", "b2", "c", "c", "d"],
            "type": ["KNOWS"] * 5,
        }),
    ),
    "TRI": (
        pd.DataFrame({"id": ["a", "b", "c"]}),
        pd.DataFrame({"s": ["a", "b", "c"], "d": ["b", "c", "a"], "type": ["KNOWS"] * 3}),
    ),
    "SELF": (
        pd.DataFrame({"id": ["s", "t"]}),
        pd.DataFrame({"s": ["s", "s"], "d": ["s", "t"], "type": ["KNOWS"] * 2}),
    ),
    "PARA": (
        pd.DataFrame({"id": ["a", "b", "c"]}),
        pd.DataFrame({"s": ["a", "a", "b"], "d": ["b", "b", "c"], "type": ["KNOWS"] * 3}),
    ),
    "BACK": (
        pd.DataFrame({"id": ["a", "b"]}),
        pd.DataFrame({"s": ["a", "b"], "d": ["b", "a"], "type": ["KNOWS"] * 2}),
    ),
    "LINE": (
        pd.DataFrame({"id": ["p1", "p2", "p3", "p4", "q1"]}),
        pd.DataFrame({"s": ["p1", "p2", "p3"], "d": ["p2", "p3", "p4"], "type": ["KNOWS"] * 3}),
    ),
}


def _run(fixture: str, query: str, engine: str) -> pd.DataFrame:
    nodes, edges = FIXTURES[fixture]
    if engine == "polars":
        g = graphistry.nodes(pl.from_pandas(nodes), "id").edges(pl.from_pandas(edges), "s", "d")
    else:
        g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    out = g.gfql(query, engine=engine)._nodes
    if hasattr(out, "to_pandas"):
        out = out.to_pandas()
    return out.reset_index(drop=True)


#: A polars decline must NAME the gap; these are the capabilities it may cite.
DECLINE_PHRASES = (
    "not yet hop-gated",                                # #1748 min_hops>1 node-alias window
    "undirected min_hops>1",                            # var-length feature gate
    "require terminating variable-length segments",     # unbounded walk into a reachable cycle
    "does not yet natively support cypher row op",      # row-op surface gap
)

#: Every (fixture, query) polars is currently allowed to decline -- keyed on the
#: pair because the same shape routes differently per graph (``-[*]->`` serves on
#: the acyclic DIAMOND and declines on the cyclic TRI). Membership is asserted in
#: BOTH directions, so a shape that starts declining -- or quietly starts serving
#: -- fails instead of passing silently. Without the table every polars cell here
#: is vacuous: 14 of the 28 (fixture, query) pairs below decline today.
POLARS_DECLINED = frozenset({
    ("DIAMOND", "MATCH (x {id:'a'})-[*1..2]->(m)-[]->(y) RETURN y.id AS y"),
    ("DIAMOND", "MATCH (x {id:'a'})-[*2]-(y) RETURN y.id AS y"),
    ("DIAMOND", "MATCH (x {id:'a'})-[*2]->(y {id:'c'}) RETURN count(*) AS y"),
    ("DIAMOND", "MATCH (x {id:'a'})-[*2]->(y) RETURN x.id AS x, y.id AS y"),
    ("DIAMOND", "MATCH (x {id:'a'})-[*2]->(y) RETURN y.id AS y"),
    ("DIAMOND", "MATCH (x {id:'a'})-[*3]->(y) RETURN y.id AS y"),
    ("DIAMOND", "MATCH (x {id:'c'})<-[*2]-(y) RETURN y.id AS y"),
    ("PARA", "MATCH (x {id:'a'})-[*2]-(y) RETURN y.id AS y"),
    ("PARA", "MATCH (x {id:'a'})-[*2]->(y) RETURN y.id AS y"),
    ("SELF", "MATCH (x {id:'s'})-[*2]->(y) RETURN y.id AS y"),
    ("TRI", "MATCH (x {id:'a'})-[*2]-(y) RETURN y.id AS y"),
    ("TRI", "MATCH (x {id:'a'})-[*3]-(y) RETURN y.id AS y"),
    ("TRI", "MATCH (x {id:'a'})-[*3]->(y) RETURN y.id AS y"),
    ("TRI", "MATCH (x {id:'a'})-[*]->(y) RETURN y.id AS y"),
})


def _bag(fixture: str, query: str, engine: str, col: str = "y"):
    """Sorted value bag, or ``('DECLINED', message)`` when the engine declines."""
    try:
        df = _run(fixture, query, engine)
    except NotImplementedError as exc:
        return ("DECLINED", str(exc))
    except GFQLValidationError as exc:
        return ("DECLINED", str(exc))
    return sorted(str(v) for v in df[col])


def _is_decline(got) -> bool:
    return isinstance(got, tuple) and bool(got) and got[0] == "DECLINED"


def _assert_polars_routing(fixture, query, got) -> None:
    """A decline passes only if it was TABLED and it SAYS what is missing."""
    assert _is_decline(got) == ((fixture, query) in POLARS_DECLINED), (
        f"polars routing changed for ({fixture}, {query}): "
        f"{'declined but not tabled' if _is_decline(got) else 'tabled as declined but served'}"
    )
    if _is_decline(got):
        assert any(phrase in got[1] for phrase in DECLINE_PHRASES), \
            f"decline did not name the gap: {got[1]}"


def _assert_bag(fixture, query, engine, expected, col="y"):
    got = _bag(fixture, query, engine, col)
    if engine == "polars":
        _assert_polars_routing(fixture, query, got)
        if _is_decline(got):
            return
    assert got == sorted(str(v) for v in expected), f"{query}: got {got}"


# ===========================================================================
# 1+2. Lane consistency: single-alias endpoint projections match the row lane
# ===========================================================================


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("fixture,query,expected", [
    ("DIAMOND", "MATCH (x {id:'a'})-[*2]->(y) RETURN y.id AS y", ["c", "c"]),
    ("DIAMOND", "MATCH (x {id:'a'})-[*1..2]->(y) RETURN y.id AS y", ["b1", "b2", "c", "c"]),
    ("DIAMOND", "MATCH (x {id:'a'})-[*]->(y) RETURN y.id AS y", ["b1", "b2", "c", "c", "d", "d"]),
    ("DIAMOND", "MATCH (x {id:'c'})<-[*2]-(y) RETURN y.id AS y", ["a", "a"]),
    ("DIAMOND", "MATCH (x {id:'a'})-[*2]-(y) RETURN y.id AS y", ["c", "c"]),
    ("DIAMOND", "MATCH (x {id:'a'})-[*0..2]->(y) RETURN y.id AS y", ["a", "b1", "b2", "c", "c"]),
    ("PARA", "MATCH (x {id:'a'})-[*1]->(y) RETURN y.id AS y", ["b", "b"]),
    ("PARA", "MATCH (x {id:'a'})-[*2]->(y) RETURN y.id AS y", ["c", "c"]),
    ("TRI", "MATCH (x {id:'a'})-[*2]-(y) RETURN y.id AS y", ["b", "c"]),
], ids=["d_exact2", "d_range", "d_unbounded", "d_reverse", "d_undirected",
        "d_zero_hop", "p_parallel1", "p_parallel2", "t_undirected_bfs_prune"])
def test_single_alias_projection_keeps_path_multiplicity(fixture, query, expected, engine):
    """#1903 items 1-2: the single-alias endpoint projection now rides the
    binding-row lane -- path multiplicity preserved (D01 gave 1 row, oracle 2),
    BFS visited-pruning gone (TRI undirected [*2] gave [], oracle [b,c])."""
    _assert_bag(fixture, query, engine, expected)


@pytest.mark.parametrize("engine", ENGINES)
def test_one_match_one_cardinality(engine):
    """The headline invariant: RETURN y.id, count(*), and RETURN x.id, y.id
    agree on cardinality for the same MATCH."""
    queries = ["MATCH (x {id:'a'})-[*2]->(y) RETURN y.id AS y",
               "MATCH (x {id:'a'})-[*2]->(y {id:'c'}) RETURN count(*) AS y",
               "MATCH (x {id:'a'})-[*2]->(y) RETURN x.id AS x, y.id AS y"]
    bag, cnt, pair = [_bag("DIAMOND", q, engine) for q in queries]
    if engine == "polars":
        for query, got in zip(queries, (bag, cnt, pair)):
            _assert_polars_routing("DIAMOND", query, got)
        if any(_is_decline(got) for got in (bag, cnt, pair)):
            return
    assert bag == ["c", "c"] and cnt == ["2"] and pair == ["c", "c"]


# ===========================================================================
# 3-5. Trail semantics: edges never repeat within a path
# ===========================================================================


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("fixture,query,expected", [
    ("SELF", "MATCH (x {id:'s'})-[*2]->(y) RETURN y.id AS y", ["t"]),
    ("SELF", "MATCH (x {id:'s'})-[*1..2]->(y) RETURN y.id AS y", ["s", "t", "t"]),
    ("SELF", "MATCH (x {id:'s'})-[*1]-(y) RETURN y.id AS y", ["s", "t"]),
    ("TRI", "MATCH (x {id:'a'})-[*1..4]->(y) RETURN y.id AS y", ["a", "b", "c"]),
    ("TRI", "MATCH (x {id:'a'})-[*]->(y) RETURN y.id AS y", ["a", "b", "c"]),
    ("TRI", "MATCH (x {id:'a'})-[]->(m)-[]->(y) RETURN y.id AS y", ["c"]),
    ("PARA", "MATCH (x {id:'a'})-[]->(m)-[]-(y) RETURN y.id AS y", ["a", "a", "c", "c"]),
    ("PARA", "MATCH (x {id:'a'})-[*2]-(y) RETURN y.id AS y", ["a", "a", "c", "c"]),
    ("TRI", "MATCH (x {id:'a'})-[*3]-(y) RETURN y.id AS y", ["a", "a"]),
    ("DIAMOND", "MATCH (x {id:'a'})-[*1..2]->(m)-[]->(y) RETURN y.id AS y", ["c", "c", "d", "d"]),
], ids=["selfloop_no_reuse", "selfloop_range", "selfloop_undirected_once",
        "cycle_bounded_terminates", "cycle_unbounded_terminates",
        "fixed_2hop_cross_unique", "parallel_return_trip_legal",
        "undirected_parallel_backtrack", "undirected_cycle_closes",
        "midpattern_varlen_then_hop"])
def test_trail_relationship_uniqueness(fixture, query, expected, engine):
    """#1903 items 3-5: an edge binds at most once per path (self-loop walk
    fabrication gone; cross-element reuse gone; a return trip over a PARALLEL
    edge stays legal; nodes may repeat)."""
    _assert_bag(fixture, query, engine, expected)


@pytest.mark.parametrize("engine", ENGINES)
def test_undirected_selfloop_single_hop_binds_once(engine):
    """Addendum A-1: both orientations of one self-loop are the SAME binding --
    one row, count 1 (was 2 on both engines)."""
    nodes = pd.DataFrame({"id": [0, 1]})
    edges = pd.DataFrame({"s": [0], "d": [0], "type": ["REL"]})
    if engine == "polars":
        g = graphistry.nodes(pl.from_pandas(nodes), "id").edges(pl.from_pandas(edges), "s", "d")
    else:
        g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    try:
        rows = g.gfql("MATCH (a)-[r]-(b) RETURN a.id AS y", engine=engine)._nodes
        cnt = g.gfql("MATCH (a)-[r]-(b) RETURN count(*) AS y", engine=engine)._nodes
    except NotImplementedError:
        assert engine == "polars"
        return
    rows = rows.to_pandas() if hasattr(rows, "to_pandas") else rows
    cnt = cnt.to_pandas() if hasattr(cnt, "to_pandas") else cnt
    assert len(rows) == 1 and int(cnt["y"][0]) == 1


# ===========================================================================
# 6. shortestPath: plain MATCH unreachable -> NO row; OPTIONAL null-extends
# ===========================================================================


@pytest.mark.parametrize("engine", ENGINES)
def test_shortest_path_plain_match_unreachable_no_row(engine):
    q = ("MATCH (a {id:'p1'}), (b {id:'q1'}), p = shortestPath((a)-[*]-(b)) "
         "RETURN length(p) AS y")
    try:
        df = _run("LINE", q, engine)
    except NotImplementedError:
        assert engine == "polars"
        return
    assert len(df) == 0


@pytest.mark.parametrize("engine", ENGINES)
def test_shortest_path_bound_below_actual_no_row(engine):
    q = ("MATCH (a {id:'p1'}), (b {id:'p4'}), p = shortestPath((a)-[*..2]-(b)) "
         "RETURN length(p) AS y")
    try:
        df = _run("LINE", q, engine)
    except NotImplementedError:
        assert engine == "polars"
        return
    assert len(df) == 0


@pytest.mark.parametrize("engine", ENGINES)
def test_shortest_path_optional_unreachable_null_row(engine):
    q = ("MATCH (a {id:'p1'}), (b {id:'q1'}) "
         "OPTIONAL MATCH p = shortestPath((a)-[*]-(b)) RETURN length(p) AS y")
    try:
        df = _run("LINE", q, engine)
    except NotImplementedError:
        assert engine == "polars"
        return
    assert len(df) == 1 and pd.isna(df["y"][0])


# ===========================================================================
# 8. Grammar: [*..M] omitted lower bound (defaults to 1)
# ===========================================================================


@pytest.mark.parametrize("engine", ENGINES)
def test_open_min_bound_parses_and_serves(engine):
    _assert_bag("DIAMOND", "MATCH (x {id:'a'})-[*..3]->(y) RETURN y.id AS y",
                engine, ["b1", "b2", "c", "c", "d", "d"])


@pytest.mark.parametrize("engine", ENGINES)
def test_open_min_bound_shortest_path(engine):
    q = ("MATCH (a {id:'p1'}), (b {id:'p4'}), p = shortestPath((a)-[*..3]-(b)) "
         "RETURN length(p) AS y")
    try:
        df = _run("LINE", q, engine)
    except NotImplementedError:
        assert engine == "polars"
        return
    assert [int(v) for v in df["y"]] == [3]


# ===========================================================================
# Correct-inventory regression fences (were green pre-#1903; must stay green)
# ===========================================================================


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("fixture,query,expected", [
    ("TRI", "MATCH (x {id:'a'})-[*3]->(y) RETURN y.id AS y", ["a"]),
    ("DIAMOND", "MATCH (x {id:'a'})-[*3]->(y) RETURN y.id AS y", ["d", "d"]),
    ("DIAMOND", "MATCH (x {id:'a'})-[*1]-(y) RETURN y.id AS y", ["b1", "b2"]),
    ("LINE", "MATCH (x {id:'q1'})-[*1..3]-(y) RETURN y.id AS y", []),
], ids=["cycle_exact_closes", "diamond_exact3", "undirected_1_no_double", "component_isolation"])
def test_correct_inventory_stays_green(fixture, query, expected, engine):
    _assert_bag(fixture, query, engine, expected)


@pytest.mark.parametrize("engine", ENGINES)
def test_shortest_path_ties_and_typed_fences(engine):
    for q, fixture, expected in [
        ("MATCH (a {id:'a'}), (b {id:'c'}), p = shortestPath((a)-[*]->(b)) RETURN length(p) AS y", "DIAMOND", [2]),
        ("MATCH (a {id:'p1'}), (b {id:'p4'}), p = shortestPath((a)-[*]-(b)) RETURN length(p) AS y", "LINE", [3]),
    ]:
        try:
            df = _run(fixture, q, engine)
        except NotImplementedError:
            assert engine == "polars"
            continue
        assert [int(v) for v in df["y"]] == expected


@pytest.mark.parametrize("engine", ENGINES)
def test_grouped_agg_lane_consistent(engine):
    q = "MATCH (x {id:'a'})-[*1..3]->(y) RETURN y.id AS y, count(*) AS n"
    try:
        df = _run("DIAMOND", q, engine)
    except NotImplementedError:
        assert engine == "polars"
        return
    got = sorted((str(r["y"]), int(r["n"])) for r in df.to_dict("records"))
    assert got == [("b1", 1), ("b2", 1), ("c", 2), ("d", 2)]


# ===========================================================================
# Residual pins (strict xfail, #1903)
# ===========================================================================


@pytest.mark.parametrize("engine", ENGINES)
def test_seeded_parallel_edge_multiplicity(engine):
    """The seeded typed-hop lane keeps trail multiplicity: two parallel 0->1 edges
    are two rows, so the destination bag is [1, 1, 2] and not the node set [1, 2]."""
    nodes = pd.DataFrame({"id": [0, 1, 2], "kind": ["a", "b", "b"]})
    edges = pd.DataFrame({"s": [0, 0, 0], "d": [1, 1, 2], "type": ["KNOWS"] * 3})
    if engine == "polars":
        g = graphistry.nodes(pl.from_pandas(nodes), "id").edges(pl.from_pandas(edges), "s", "d")
    else:
        g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    df = g.gfql("MATCH (a {id:0})-[{type:'KNOWS'}]->(b) RETURN b.id AS y", engine=engine)._nodes
    df = df.to_pandas() if hasattr(df, "to_pandas") else df
    assert sorted(int(v) for v in df["y"]) == [1, 1, 2]


@pytest.mark.xfail(strict=True, reason="#1903 residual: polars unbounded fixed point on a "
                   "reachable cycle still raises the terminating-segments error (its "
                   "node-frontier probe cannot see trail exhaustion); pandas serves it")
@polars_only
def test_polars_unbounded_cycle_residual():
    _assert_bag("TRI", "MATCH (x {id:'a'})-[*]->(y) RETURN y.id AS y", "polars", ["a", "b", "c"])
    df = _run("TRI", "MATCH (x {id:'a'})-[*]->(y) RETURN y.id AS y", "polars")
    assert sorted(df["y"]) == ["a", "b", "c"]


def _enumerate_directed_trails(edges: pd.DataFrame, start, min_hops: int, max_hops: int):
    """Independent directed trail enumeration (no edge reused) returning sorted endpoint ids."""
    adj = {}
    for edge_id, (src, dst) in enumerate(zip(edges["s"].tolist(), edges["d"].tolist())):
        adj.setdefault(src, []).append((edge_id, dst))
    endpoints = []

    def _dfs(node, used_edges, depth):
        if min_hops <= depth <= max_hops:
            endpoints.append(node)
        if depth == max_hops:
            return
        for edge_id, nxt in adj.get(node, ()):
            if edge_id not in used_edges:
                _dfs(nxt, used_edges | {edge_id}, depth + 1)

    _dfs(start, frozenset(), 0)
    return sorted(endpoints)


def _run_varlen_graph(nodes: pd.DataFrame, edges: pd.DataFrame, query: str, engine: str) -> pd.DataFrame:
    if engine == "polars-lazy":
        g = graphistry.nodes(pl.from_pandas(nodes).lazy(), "id").edges(pl.from_pandas(edges).lazy(), "s", "d")
        out = g.gfql(query, engine="polars")._nodes
        if hasattr(out, "collect"):
            out = out.collect()
        return out.to_pandas().reset_index(drop=True)
    if engine == "polars":
        g = graphistry.nodes(pl.from_pandas(nodes), "id").edges(pl.from_pandas(edges), "s", "d")
        return g.gfql(query, engine="polars")._nodes.to_pandas().reset_index(drop=True)
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    return g.gfql(query, engine="pandas")._nodes.reset_index(drop=True)


@pytest.mark.parametrize("engine", [*ENGINES, pytest.param("polars-lazy", marks=polars_only)])
@pytest.mark.parametrize(
    "query, col, distinct, reverse",
    [
        ("MATCH (x {id: 0})-[*1..2]->(y) RETURN y.id AS y ORDER BY y", "y", False, False),
        ("MATCH (x {id: 0})-[*1..2]->(y) RETURN y.id AS endpoint ORDER BY endpoint", "endpoint", False, False),
        ("MATCH (x {id: 0})-[*1..2]->(y) RETURN DISTINCT y.id AS y ORDER BY y", "y", True, False),
        ("MATCH (x {id: 0})-[*1..2]->(y) RETURN DISTINCT y.id AS endpoint ORDER BY endpoint", "endpoint", True, False),
        ("MATCH (x {id: 0})-[*1..2]->(y) RETURN y.id AS `y` ORDER BY `y`", "y", False, False),
        ("MATCH (x {id: 0})-[*1..2]->(y) RETURN y.id AS y ORDER BY y + 0", "y", False, False),
        ("MATCH (x {id: 0})-[*1..2]->(y) RETURN y.id AS y ORDER BY -y", "y", False, True),
    ],
)
def test_varlen_order_by_shadowing_alias_numeric(engine, query, col, distinct, reverse):
    nodes = pd.DataFrame({"id": [0, 1, 2]})
    edges = pd.DataFrame({"s": [0, 0, 1], "d": [1, 1, 2]})
    expected = _enumerate_directed_trails(edges, 0, 1, 2)
    if distinct:
        expected = sorted(set(expected))
    if reverse:
        expected = list(reversed(expected))
    df = _run_varlen_graph(nodes, edges, query, engine)
    assert df[col].tolist() == expected


@pytest.mark.parametrize("engine", [*ENGINES, pytest.param("polars-lazy", marks=polars_only)])
@pytest.mark.parametrize(
    "fixture, start",
    [
        ("PARA", "a"),
        ("SELF", "s"),
        ("TRI", "a"),
    ],
)
@pytest.mark.parametrize("output", ["y", "endpoint"])
def test_varlen_order_by_shadowing_alias_parallel_and_cycles(engine, fixture, start, output):
    nodes, edges = FIXTURES[fixture]
    expected = _enumerate_directed_trails(edges, start, 1, 2)
    query = f"MATCH (x {{id: '{start}'}})-[*1..2]->(y) RETURN y.id AS {output} ORDER BY {output}"
    df = _run_varlen_graph(nodes, edges, query, engine)
    assert df[output].tolist() == expected


@pytest.mark.parametrize("engine", [*ENGINES, pytest.param("polars-lazy", marks=polars_only)])
@pytest.mark.parametrize("pattern", ["*1..2 {w: 1}", ":KNOWS*1..2"])
@pytest.mark.parametrize("distinct, limit, expected", [
    ("", "", [1, 1, 2, 2]),
    ("", " LIMIT 2", [1, 1]),
    ("DISTINCT ", "", [1, 2]),
])
def test_bounded_shadowing_filtered_trails(engine, pattern, distinct, limit, expected):
    nodes = pd.DataFrame({"id": [0, 1, 2]})
    edges = pd.DataFrame({
        "s": [0, 0, 1, 0], "d": [1, 1, 2, 2],
        "type": ["KNOWS", "KNOWS", "KNOWS", "OTHER"], "w": [1, 1, 1, 0],
    })
    query = f"MATCH (x {{id: 0}})-[{pattern}]->(y) RETURN {distinct}y.id AS y ORDER BY y{limit}"
    assert _run_varlen_graph(nodes, edges, query, engine)["y"].tolist() == expected


@pytest.mark.parametrize("engine", ["polars", "polars-lazy"])
@polars_only
def test_unbounded_distinct_keeps_endpoint_route(engine):
    nodes = pd.DataFrame({"id": [0, 1, 2]})
    edges = pd.DataFrame({"s": [0, 0, 1, 1, 2], "d": [1, 1, 1, 2, 0]})
    query = "MATCH (x {id: 0})-[*]->(y) RETURN DISTINCT y.id AS y ORDER BY y"
    assert _run_varlen_graph(nodes, edges, query, engine)["y"].tolist() == [0, 1, 2]


@pytest.mark.parametrize("engine", [*ENGINES, pytest.param("polars-lazy", marks=polars_only)])
@pytest.mark.parametrize("pattern", ["r*1..2 {w: 1}", "r:KNOWS*1..2"])
def test_named_range_filter_keeps_endpoint_support(engine, pattern):
    nodes = pd.DataFrame({"id": [0, 1, 2, 3]})
    edges = pd.DataFrame({
        "s": [0, 1, 0], "d": [1, 2, 3],
        "type": ["KNOWS", "KNOWS", "OTHER"], "w": [1, 1, 0],
    })
    query = f"MATCH (x {{id: 0}})-[{pattern}]->(y) RETURN y.id AS y ORDER BY y"
    assert _run_varlen_graph(nodes, edges, query, engine)["y"].tolist() == [1, 2]


# ===========================================================================
# #3119: distinct, min and max aggregates must not count paths that reuse an edge
# ===========================================================================


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("fixture,query,expected", [
    ("BACK", "MATCH (x {id:'a'})-[]->()-[]->()-[]->(y) RETURN count(DISTINCT y.id) AS y", [0]),
    ("BACK", "MATCH (x {id:'a'})-[]->()-[]->()-[]->(y) RETURN count(DISTINCT y) AS y", [0]),
    ("SELF", "MATCH (x {id:'s'})-[]->()-[]->(y) RETURN count(DISTINCT y.id) AS y", [1]),
    ("SELF", "MATCH (x {id:'s'})-[]->()-[]->(y) RETURN min(y.id) AS y", ["t"]),
    ("LINE", "MATCH (x {id:'p1'})-[]-()-[]-(y) RETURN count(DISTINCT y.id) AS y", [1]),
    ("PARA", "MATCH (x {id:'a'})-[]->()-[]->(y) RETURN count(DISTINCT y.id) AS y", [1]),
    ("BACK", "MATCH (x {id:'a'})-[]->()-[]->(y) RETURN count(DISTINCT y.id) AS y", [1]),
], ids=["two_cycle", "two_cycle_bare_node", "self_loop", "self_loop_min", "undirected_backtrack",
        "parallel_edges_control", "two_hop_cycle_control"])
def test_aggregates_keep_one_binding_per_relationship(fixture, query, engine, expected):
    _assert_bag(fixture, query, engine, expected)


@pytest.mark.parametrize("mode", ["pandas", pytest.param("polars", marks=polars_only),
                                  pytest.param("lazy", marks=polars_only)])
@pytest.mark.parametrize("aggregate", ["count(DISTINCT c.id)", "max(c.rank)"])
def test_aggregate_edge_label_overlap(mode: str, aggregate: str) -> None:
    from graphistry.compute.gfql_unified import gfql_clear_caches

    query = f"MATCH (a)-[:R]->(c)<-[:S]-(b) RETURN {aggregate} AS v"
    nodes = {"id": [5, 6, 7, 8], "rank": [0, 0, 1, 9]}
    # Two edges reach 7. The only edge to 8 cannot satisfy both steps of this path.
    edges = {"s": [5, 6, 6], "d": [7, 7, 8], "label__R": [True, False, True],
             "label__S": [False, True, True]}
    mixed = dict(edges, type=["R", "R", "S"])
    for first, second in ((mixed, edges), (edges, mixed)):
        gfql_clear_caches()
        for columns in (first, second, first):
            if mode == "pandas":
                graph = graphistry.nodes(pd.DataFrame(nodes), "id").edges(pd.DataFrame(columns), "s", "d")
            else:
                n, e = pl.DataFrame(nodes), pl.DataFrame(columns)
                graph = graphistry.nodes(n.lazy() if mode == "lazy" else n, "id").edges(
                    e.lazy() if mode == "lazy" else e, "s", "d"
                )
            out = graph.gfql(query, engine="pandas" if mode == "pandas" else "polars")._nodes
            if mode == "lazy" and isinstance(out, pl.LazyFrame):
                out = out.collect()
            expected = (0 if aggregate.startswith("count") else None) if "type" in columns else 1
            assert out["v"].to_list() == [expected]


# Repeated and mixed aggregates over multigraphs with loops and identical edge rows, against paths enumerated over
# edge positions. The cases above use fixed simple graphs and one aggregate; the three-hop route tests are Polars only.

#: name: (edges, ends after two hops from 0, ends after three)
ROW_IDENTITY = {
    "one_loop": ([(0, 0)], [], []),
    "two_identical_loops": ([(0, 0), (0, 0)], [0], []),
    "three_identical_loops": ([(0, 0)] * 3, [0], [0]),
    "identical_pair_and_back": ([(0, 1), (0, 1), (1, 0)], [0], [1]),
    "loop_then_edge": ([(0, 0), (0, 1)], [1], []),
}


def _enumerated(edges, hops):
    """Ends of paths of ``hops`` edges from 0 that use no edge position twice."""
    paths = [((), 0)]
    for _ in range(hops):
        paths = [(used + (i,), d) for used, at in paths for i, (s, d) in enumerate(edges) if s == at and i not in used]
    return sorted({d for _, d in paths})


def _summary(edges, hops, engine):
    nodes = pd.DataFrame({"id": [0, 1, 2, 3]})
    frame = pd.DataFrame({"s": [s for s, _ in edges], "d": [d for _, d in edges]})
    if engine != "pandas":
        nodes, frame = pl.from_pandas(nodes), pl.from_pandas(frame)
        if engine == "polars-lazy":
            nodes, frame = nodes.lazy(), frame.lazy()
    query = ("MATCH (x {id: 0})" + "-[]->()" * (hops - 1) + "-[]->(y) "
             "RETURN count(DISTINCT y.id) AS n, count(DISTINCT y.id) AS again, min(y.id) AS lo, max(y.id) AS hi")
    name = "pandas" if engine == "pandas" else "polars"
    out = graphistry.nodes(nodes, "id").edges(frame, "s", "d").gfql(query, engine=name)._nodes
    if hasattr(out, "collect"):
        out = out.collect()
    if hasattr(out, "to_pandas"):
        out = out.to_pandas()
    assert len(out) == 1, out
    return [None if pd.isna(out[c].iloc[0]) else int(out[c].iloc[0]) for c in ("n", "again", "lo", "hi")]


def _expected(ends):
    return [len(ends), len(ends), ends[0] if ends else None, ends[-1] if ends else None]


AGGREGATE_ENGINES = ["pandas"] + [pytest.param(name, marks=polars_only) for name in ("polars", "polars-lazy")]


@pytest.mark.parametrize("engine", AGGREGATE_ENGINES)
@pytest.mark.parametrize("hops", [2, 3])
@pytest.mark.parametrize("case", sorted(ROW_IDENTITY))
def test_identical_edge_rows_are_distinct_relationships(case, hops, engine):
    edges, two, three = ROW_IDENTITY[case]
    want = two if hops == 2 else three
    assert _enumerated(edges, hops) == want  # the oracle itself, on graphs small enough to read
    assert _summary(edges, hops, engine) == _expected(want)


@pytest.mark.parametrize("engine", AGGREGATE_ENGINES)
@pytest.mark.parametrize("hops", [2, 3])
@pytest.mark.parametrize("trial", range(8))
def test_mixed_aggregates_match_enumerated_paths(trial, hops, engine):
    rng = random.Random(trial)
    edges = [(rng.randrange(4), rng.randrange(4)) for _ in range(rng.randint(3, 9))]
    edges += [(0, 0)] * (trial % 3) + edges[: trial % 2 * 2]  # loops at the start, and repeated rows
    assert _summary(edges, hops, engine) == _expected(_enumerated(edges, hops))
