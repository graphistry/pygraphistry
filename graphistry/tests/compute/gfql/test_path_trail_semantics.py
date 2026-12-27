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
from __future__ import annotations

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


def _enumerate_directed_trails_from_tuples(
    edges: list[tuple[int, int, int]],
    start: int,
    min_hops: int,
    max_hops: int,
) -> list[int]:
    """Independent edge-by-edge trail oracle: returns sorted endpoint IDs without reusing an edge."""
    out: list[int] = []

    def _dfs(node: int, depth: int, used: set[int]) -> None:
        if depth >= min_hops:
            out.append(node)
        if depth == max_hops:
            return
        for edge_idx, src, dst in edges:
            if src == node and edge_idx not in used:
                used.add(edge_idx)
                _dfs(dst, depth + 1, used)
                used.remove(edge_idx)

    _dfs(start, 0, set())
    return sorted(out)


@pytest.mark.parametrize("engine_mode", ["pandas", "polars-eager", "polars-lazy"])
@pytest.mark.parametrize(
    "query_template",
    [
        "MATCH (x {{id:0}})-[r*1..2 {{w:1}}]->(y) RETURN y.id AS {out} ORDER BY {out}",
        "MATCH (x {{id:0}})-[r*1..2]->(y) RETURN y.id AS {out} ORDER BY {out}",
        "MATCH (x {{id:0}})-[r:LINK*1..2]->(y) RETURN y.id AS {out} ORDER BY {out}",
        "MATCH (x {{id:0}})-[*1..2 {{w:1}}]->(y) RETURN y.id AS {out} ORDER BY {out}",
    ],
)
@pytest.mark.parametrize("out_alias", ["y", "y_id"])
def test_varlen_named_range_preserves_parallel_trails(
    engine_mode: str,
    query_template: str,
    out_alias: str,
) -> None:
    """#3140: named variable-length relationships keep one row per qualifying trail
    for both shadowing (AS y ORDER BY y) and separate (AS y_id ORDER BY y_id) aliases."""
    if engine_mode.startswith("polars") and not HAS_POLARS:
        pytest.skip("polars not installed")
    nodes_pd = pd.DataFrame({"id": [0, 1, 2]})
    edges_pd = pd.DataFrame(
        {"s": [0, 0, 1], "d": [1, 1, 2], "w": [1, 1, 1], "type": ["LINK", "LINK", "LINK"]}
    )
    expected = _enumerate_directed_trails_from_tuples([(0, 0, 1), (1, 0, 1), (2, 1, 2)], start=0, min_hops=1, max_hops=2)
    assert expected == [1, 1, 2, 2]

    if engine_mode == "pandas":
        g = graphistry.nodes(nodes_pd, "id").edges(edges_pd, "s", "d")
        engine = "pandas"
    elif engine_mode == "polars-eager":
        g = graphistry.nodes(pl.from_pandas(nodes_pd), "id").edges(pl.from_pandas(edges_pd), "s", "d")
        engine = "polars"
    else:
        g = graphistry.nodes(pl.from_pandas(nodes_pd).lazy(), "id").edges(pl.from_pandas(edges_pd).lazy(), "s", "d")
        engine = "polars"

    res = g.gfql(query_template.format(out=out_alias), engine=engine)._nodes
    if hasattr(res, "collect"):
        res = res.collect()
    got = res[out_alias].to_list() if hasattr(res[out_alias], "to_list") else res[out_alias].tolist()
    assert got == expected


@pytest.mark.parametrize("engine_mode", ["pandas", "polars-eager", "polars-lazy"])
@pytest.mark.parametrize("out_alias", ["y", "y_id"])
def test_varlen_named_range_cycle_filters_and_distinct(
    engine_mode: str,
    out_alias: str,
) -> None:
    """#3140: named variable-length relationships on a cyclic parallel-edge graph
    preserve trail semantics (no edge reuse), edge filters, empty matches, and DISTINCT."""
    if engine_mode.startswith("polars") and not HAS_POLARS:
        pytest.skip("polars not installed")
    nodes_pd = pd.DataFrame({"id": [0, 1, 2]})
    edges_pd = pd.DataFrame(
        {
            "s": [0, 0, 1, 1, 0],
            "d": [1, 1, 0, 2, 2],
            "w": [1, 1, 1, 1, 2],
        }
    )
    qualifying = [(0, 0, 1), (1, 0, 1), (2, 1, 0), (3, 1, 2)]
    expected = _enumerate_directed_trails_from_tuples(qualifying, start=0, min_hops=1, max_hops=3)

    if engine_mode == "pandas":
        g = graphistry.nodes(nodes_pd, "id").edges(edges_pd, "s", "d")
        engine = "pandas"
    elif engine_mode == "polars-eager":
        g = graphistry.nodes(pl.from_pandas(nodes_pd), "id").edges(pl.from_pandas(edges_pd), "s", "d")
        engine = "polars"
    else:
        g = graphistry.nodes(pl.from_pandas(nodes_pd).lazy(), "id").edges(pl.from_pandas(edges_pd).lazy(), "s", "d")
        engine = "polars"

    def _run_col(query: str) -> list[int]:
        res = g.gfql(query, engine=engine)._nodes
        if hasattr(res, "collect"):
            res = res.collect()
        return res[out_alias].to_list() if hasattr(res[out_alias], "to_list") else res[out_alias].tolist()

    assert _run_col(
        f"MATCH (x {{id:0}})-[r*1..3 {{w:1}}]->(y) RETURN y.id AS {out_alias} ORDER BY {out_alias}"
    ) == expected
    assert _run_col(
        f"MATCH (x {{id:0}})-[r*1..3 {{w:1}}]->(y) RETURN DISTINCT y.id AS {out_alias} ORDER BY {out_alias}"
    ) == sorted(set(expected))
    assert _run_col(
        f"MATCH (x {{id:0}})-[r*1..3 {{w:99}}]->(y) RETURN y.id AS {out_alias} ORDER BY {out_alias}"
    ) == []


@pytest.mark.parametrize("engine_mode", ["pandas", "polars-eager", "polars-lazy"])
def test_varlen_scope_aware_alias_and_unbounded_distinct_controls(
    engine_mode: str,
) -> None:
    """#3141: scope-aware multihop alias stripping ignores property names and quoted
    literals, while unbounded DISTINCT and fixed-length DISTINCT/LIMIT controls remain intact."""
    if engine_mode.startswith("polars") and not HAS_POLARS:
        pytest.skip("polars not installed")
    nodes_pd = pd.DataFrame({"id": [0, 1, 2]})
    edges_pd = pd.DataFrame(
        {
            "s": [0, 0, 1, 1, 2],
            "d": [1, 1, 1, 2, 0],
            "w": [1, 2, 1, 1, 1],
        }
    )

    if engine_mode == "pandas":
        g = graphistry.nodes(nodes_pd, "id").edges(edges_pd, "s", "d")
        engine = "pandas"
    elif engine_mode == "polars-eager":
        g = graphistry.nodes(pl.from_pandas(nodes_pd), "id").edges(pl.from_pandas(edges_pd), "s", "d")
        engine = "polars"
    else:
        g = graphistry.nodes(pl.from_pandas(nodes_pd).lazy(), "id").edges(pl.from_pandas(edges_pd).lazy(), "s", "d")
        engine = "polars"

    def _run_col(query: str, col: str = "y") -> list[int]:
        res = g.gfql(query, engine=engine)._nodes
        if hasattr(res, "collect"):
            res = res.collect()
        return res[col].to_list() if hasattr(res[col], "to_list") else res[col].tolist()

    # 1. Relationship alias matching a property name (`id` vs `y.id`), quoted literal (`'r'`), or keys(y)
    assert _run_col(
        "MATCH (x {id:0})-[id*1..2]->(y) RETURN y.id AS y ORDER BY y"
    ) == [1, 1, 1, 1, 2, 2]
    assert _run_col(
        "MATCH (x {id:0})-[r*1..2]->(y) RETURN y.id AS y, 'r' AS tag ORDER BY y"
    ) == [1, 1, 1, 1, 2, 2]
    if engine_mode == "pandas":
        assert _run_col(
            "MATCH (x {id:0})-[r*1..2]->(y) RETURN y.id AS y, keys(y) AS k ORDER BY y"
        ) == [1, 1, 1, 1, 2, 2]

    # 2. Unbounded DISTINCT preserves reachable node set [0, 1, 2]
    assert _run_col(
        "MATCH (x {id:0})-[*]->(y) RETURN DISTINCT y.id AS y ORDER BY y"
    ) == [0, 1, 2]

    # 3. Filtered 3-row case (only w=1 edges: 0->1, 1->1, 1->2 => trails to 1, 1, 2)
    assert _run_col(
        "MATCH (x {id:0})-[r*1..2 {w:1}]->(y) RETURN y.id AS y ORDER BY y"
    ) == [1, 1, 2]

    # 4. Fixed-length controls with DISTINCT and LIMIT
    assert _run_col(
        "MATCH (x {id:0})-[]->(y) RETURN DISTINCT y.id AS y ORDER BY y"
    ) == [1]
    assert _run_col(
        "MATCH (x {id:0})-[]->(y) RETURN y.id AS y ORDER BY y LIMIT 1"
    ) == [1]
    assert _run_col(
        "MATCH (x {id:0})-[]->(y)-[]->(z) RETURN DISTINCT z.id AS z ORDER BY z LIMIT 1",
        col="z",
    ) == [1]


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
@pytest.mark.parametrize(
    ("start", "pattern", "expected"),
    [
        (1, "*0..", [1]),
        (0, "*0..", [0, 1]),
        (1, "*0..1", [1]),
        (0, "*0..1", [0, 1]),
        (1, "*1..", []),
        (0, "*1..", [1]),
    ],
)
def test_unbounded_zero_min_distinct_preserves_seed_on_dag(engine, start, pattern, expected):
    nodes = pd.DataFrame({"id": [0, 1]})
    edges = pd.DataFrame({"s": [0], "d": [1]})
    query = f"MATCH (a {{id: {start}}})-[{pattern}]->(d) RETURN DISTINCT d.id AS v ORDER BY v"
    assert _run_varlen_graph(nodes, edges, query, engine)["v"].tolist() == expected


@pytest.mark.parametrize("engine", [*ENGINES, pytest.param("polars-lazy", marks=polars_only)])
@pytest.mark.parametrize(("start", "expected"), [(0, [0, 1, 2]), (1, [0, 1, 2]), (2, [2])])
def test_unbounded_zero_min_distinct_handles_cycles(engine, start, expected):
    nodes = pd.DataFrame({"id": [0, 1, 2]})
    edges = pd.DataFrame({"s": [0, 0, 1, 1], "d": [1, 1, 0, 2]})
    query = f"MATCH (a {{id: {start}}})-[*0..]->(d) RETURN DISTINCT d.id AS v ORDER BY v"
    assert _run_varlen_graph(nodes, edges, query, engine)["v"].tolist() == expected


@pytest.mark.parametrize("engine", [*ENGINES, pytest.param("polars-lazy", marks=polars_only)])
def test_unbounded_zero_min_distinct_respects_destination_filter(engine):
    nodes = pd.DataFrame({"id": [0, 1], "tag": ["a", "b"]})
    edges = pd.DataFrame({"s": [0], "d": [1]})
    q_excl = "MATCH (a {id: 1})-[*0..]->(d {tag: 'a'}) RETURN DISTINCT d.id AS v ORDER BY v"
    assert _run_varlen_graph(nodes, edges, q_excl, engine)["v"].tolist() == []
    q_incl = "MATCH (a {id: 0})-[*0..]->(d {tag: 'b'}) RETURN DISTINCT d.id AS v ORDER BY v"
    assert _run_varlen_graph(nodes, edges, q_incl, engine)["v"].tolist() == [1]


@pytest.mark.parametrize("engine", [*ENGINES, pytest.param("polars-lazy", marks=polars_only)])
@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("MATCH (a {id: 1})-[*0..]->(d) RETURN DISTINCT a.id AS v ORDER BY v", [1]),
        ("MATCH (a)-[*0..]->(d) RETURN DISTINCT a.id AS v ORDER BY v", [0, 1]),
        ("MATCH (a)-[*0..]->(d {id: 0}) RETURN DISTINCT a.id AS v ORDER BY v", [0]),
    ],
)
def test_unbounded_zero_min_distinct_preserves_source_alias_on_dag(engine, query, expected):
    nodes = pd.DataFrame({"id": [0, 1]})
    edges = pd.DataFrame({"s": [0], "d": [1]})
    assert _run_varlen_graph(nodes, edges, query, engine)["v"].tolist() == expected


def test_unbounded_zero_min_distinct_prune_to_endpoints_preserves_seed():
    nodes = pd.DataFrame({"id": [1, 2]})
    edges = pd.DataFrame({"s": [1], "d": [2]})
    query = "MATCH (a {id: 1})-[*0..]->(d)-[]->(e) RETURN DISTINCT e.id AS v ORDER BY v"
    assert _run_varlen_graph(nodes, edges, query, "pandas")["v"].tolist() == [2]


@pytest.mark.parametrize("engine", ENGINES)
def test_hop_include_zero_hop_seed_respects_min_hops_parity(engine):
    nodes = pd.DataFrame({"id": [0, 1]})
    edges = pd.DataFrame({"s": [0], "d": [1]})
    seed = pd.DataFrame({"id": [1]})
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    if engine == "polars":
        with pytest.raises(NotImplementedError):
            g.hop(
                nodes=seed,
                min_hops=1,
                to_fixed_point=True,
                include_zero_hop_seed=True,
                return_as_wave_front=True,
                engine=engine,
            )
    else:
        out = g.hop(
            nodes=seed,
            min_hops=1,
            to_fixed_point=True,
            include_zero_hop_seed=True,
            return_as_wave_front=True,
            engine=engine,
        )
        assert out._nodes is not None
        assert len(out._nodes) == 0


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


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("label_seeds", [False, True])
def test_hop_include_zero_hop_seed_label_seeds_parity(engine, label_seeds):
    nodes = pd.DataFrame({"id": [0, 1, 2]})
    edges = pd.DataFrame({"s": [0, 1], "d": [1, 0]})
    seeds = pd.DataFrame({"id": [0, 2]})
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    out = g.hop(
        nodes=seeds,
        min_hops=0,
        to_fixed_point=True,
        include_zero_hop_seed=True,
        label_node_hops="h",
        label_seeds=label_seeds,
        engine=engine,
    )
    assert out._nodes is not None
    df = out._nodes.to_pandas() if hasattr(out._nodes, "to_pandas") else out._nodes
    got = {
        int(row["id"]): (None if pd.isna(row["h"]) else int(row["h"]))
        for _, row in df.sort_values("id").iterrows()
    }
    if label_seeds:
        assert got == {0: 0, 1: 1, 2: 0}
    else:
        assert got == {0: 2, 1: 1, 2: None}
