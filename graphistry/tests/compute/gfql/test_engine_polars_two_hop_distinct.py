"""Ordered DISTINCT over two seeded hops: the kernel against brute force, the route against the general path."""
import random
from typing import Any, List, Sequence, Tuple

import pytest

pl = pytest.importorskip("polars")
np = pytest.importorskip("numpy")
import graphistry  # noqa: E402
from graphistry.Engine import Engine  # noqa: E402
from graphistry.compute.ast import ASTCall, e_forward, n, serialize_binding_ops  # noqa: E402
from graphistry.compute.gfql.index import index_trace  # noqa: E402
from graphistry.compute.gfql.index.build import build_adjacency_index  # noqa: E402
from graphistry.compute.gfql.index.ordered_distinct import first_distinct, ordered_distinct_targets  # noqa: E402
from graphistry.compute.gfql.index.registry import EDGE_OUT_ADJ  # noqa: E402
from graphistry.compute.gfql.lazy.engine.polars.chain_specializations import two_hop_distinct  # noqa: E402
from graphistry.compute.predicates.is_in import is_in  # noqa: E402
from graphistry.tests.compute.gfql.routes.switch import routes_off  # noqa: E402

ROUTE = "polars-two-hop-distinct"
SEAM = "connected_distinct_collapse"
# a lone loop at 1, twin loops at 2, parallel edges, ends that are no node (0 and 99), a row of another type
EDGES = [(1, 1, "T"), (2, 2, "T"), (2, 2, "T"), (1, 3, "T"), (1, 3, "T"), (3, 4, "T"), (3, 5, "T"), (3, 99, "T"),
         (3, 0, "T"), (4, 6, "T"), (2, 7, "T"), (7, 1, "T"), (7, 8, "T"), (1, 8, "U"), (8, 9, "T"), (5, 5, "T")]
ONE = "MATCH (a {{id: {seed}}})-[:T]->(b)-[:T]->(c) RETURN DISTINCT c.id AS t ORDER BY t LIMIT {limit}"
MANY = "MATCH (a)-[:T]->(b)-[:T]->(c) WHERE a.id IN [{seed}] RETURN DISTINCT c.id AS t ORDER BY t LIMIT {limit}"


def _graph(dtype: Any = pl.Int64, edges: Sequence[Tuple[int, int, str]] = EDGES, indexed: bool = True) -> Any:
    nodes = pl.DataFrame({"id": pl.Series(range(1, 10), dtype=dtype)})
    frame = pl.DataFrame({"s": pl.Series([e[0] for e in edges], dtype=dtype),
                          "d": pl.Series([e[1] for e in edges], dtype=dtype), "type": [e[2] for e in edges]})
    g = graphistry.nodes(nodes, "id").edges(frame, "s", "d")
    if not indexed:
        return g
    return g.gfql_index_all(engine="polars").gfql_index_edges(
        "forward", engine="polars", type_column="type", type_values=["T"])


def _rows(g: Any, query: str, policy: str = "force") -> Tuple[Any, List[Tuple[Any, ...]]]:
    out = g.gfql(query, engine="polars", index_policy=policy)._nodes
    return dict(out.schema), out.rows()


def _off(g: Any, query: str, policy: str = "force") -> Tuple[Any, List[Tuple[Any, ...]]]:
    with routes_off([ROUTE]):
        return _rows(g, query, policy)


def _decisions(g: Any, query: str, policy: str = "force") -> List[Tuple[bool, str]]:
    with index_trace() as steps:
        g.gfql(query, engine="polars", index_policy=policy)
    return [(step["served"], step["reason"]) for step in steps if step.get("seam") == SEAM]


@pytest.mark.parametrize("share_edges", [True, False])
def test_the_kernel_matches_brute_force_on_random_multigraphs(share_edges: bool) -> None:
    rng = random.Random(1784)
    pool = [-3, 0, 1, 2, 5, 40, 1000]
    for trial in range(600):
        nodes = sorted(rng.sample(pool, rng.randrange(1, len(pool) + 1)))
        pairs = [(rng.choice(pool), rng.choice(pool)) for _ in range(rng.randrange(1, 20))]
        seeds = sorted(set(rng.choice(pool) for _ in range(rng.randrange(1, 3))))
        limit = rng.choice([1, 2, 1000])
        frame = pl.DataFrame({"s": [s for s, _ in pairs], "d": [d for _, d in pairs]}, schema={"s": pl.Int64, "d": pl.Int64})
        adjacency = build_adjacency_index(frame, EDGE_OUT_ADJ, "s", "d", None, Engine.POLARS, ("s", "d"))
        got = ordered_distinct_targets(
            adjacency, np.asarray(nodes, np.int64), np.asarray(seeds, np.int64), limit,
            share_edges=share_edges, admits=lambda frontier: True)
        want = sorted({
            d2 for i, (s1, d1) in enumerate(pairs) if s1 in seeds and s1 in nodes and d1 in nodes
            for j, (s2, d2) in enumerate(pairs) if s2 == d1 and d2 in nodes and (i != j or not share_edges)
        })[:limit]
        assert got is not None and got.tolist() == want, (trial, nodes, pairs, seeds, limit)


@pytest.mark.parametrize("first_width", [1, 2, 3, 7, 40, 399, 400, 10_000, None])
@pytest.mark.parametrize("limit", [1, 5, 60])
def test_the_answer_does_not_depend_on_the_first_window(first_width: Any, limit: int) -> None:
    # the small ids repeat most, as old accounts do: id v occurs 100 - v times; odd ids are no nodes
    targets = np.asarray([v for v in range(100) for _ in range(100 - v)], np.int64)
    np.random.default_rng(3).shuffle(targets)
    keys = np.arange(0, 100, 2, dtype=np.int64)
    got = first_distinct(targets, keys, limit, first_width)
    assert got.dtype == np.int64 and got.tolist() == list(range(0, 100, 2))[:limit]


def test_the_gate_refuses_before_a_hop_is_gathered() -> None:
    frame = pl.DataFrame({"s": [1, 2], "d": [2, 3]})
    adjacency = build_adjacency_index(frame, EDGE_OUT_ADJ, "s", "d", None, Engine.POLARS, ("s", "d"))
    keys, seeds = np.asarray([1, 2, 3], np.int64), np.asarray([1], np.int64)
    assert ordered_distinct_targets(adjacency, keys, seeds, 5, share_edges=True, admits=lambda f: False) is None


@pytest.mark.route_engaged(ROUTE)
@pytest.mark.parametrize("query", [ONE.format(seed=1, limit=1000), MANY.format(seed="1, 2", limit=3)], ids=["equality", "in"])
def test_the_route_serves_and_matches_the_general_path(query: str) -> None:
    g = _graph()
    assert _decisions(g, query) == [(True, "served")]
    rows = _rows(g, query)
    assert rows == _off(g, query) and rows[1]


@pytest.mark.parametrize("dtype", [pl.Int64, pl.Int32], ids=str)
@pytest.mark.parametrize("limit", [1, 2, 1000])
@pytest.mark.parametrize("seed", [1, 2, 3, 4, 6, 7, 9])
def test_rows_match_the_general_path_and_pandas(seed: int, limit: int, dtype: Any) -> None:
    g, query = _graph(dtype), ONE.format(seed=seed, limit=limit)
    pandas = graphistry.nodes(g._nodes.to_pandas(), "id").edges(g._edges.to_pandas(), "s", "d")
    want = [int(v) for v in pandas.gfql(query, engine="pandas")._nodes["t"].tolist()]
    schema, rows = _rows(g, query)
    assert (schema, rows) == _off(g, query)
    assert [row[0] for row in rows] == want


@pytest.mark.route_engaged(ROUTE)
@pytest.mark.parametrize("query", [ONE.format(seed=1, limit=1000), MANY.format(seed="1, 7", limit=1000)], ids=["equality", "in"])
def test_the_route_runs_whether_or_not_a_trace_is_active(query: str, monkeypatch: Any) -> None:
    calls: List[int] = []
    kernel = two_hop_distinct.ordered_distinct_targets

    def counted(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        return kernel(*args, **kwargs)

    monkeypatch.setattr(two_hop_distinct, "ordered_distinct_targets", counted)
    _rows(_graph(), query)
    assert len(calls) == 1


def test_two_seeds_that_share_targets_match_pandas() -> None:
    g, query = _graph(), MANY.format(seed="1, 7", limit=1000)
    pandas = graphistry.nodes(g._nodes.to_pandas(), "id").edges(g._edges.to_pandas(), "s", "d")
    want = [int(v) for v in pandas.gfql(query, engine="pandas")._nodes["t"].tolist()]
    assert [row[0] for row in _rows(g, query)[1]] == want


@pytest.mark.route_engaged(ROUTE)
@pytest.mark.parametrize("offset", [-1, 0, 1])
def test_a_limit_around_the_distinct_count(offset: int) -> None:
    g = _graph()
    distinct = len(_off(g, ONE.format(seed=1, limit=1000))[1])
    query = ONE.format(seed=1, limit=distinct + offset)
    assert _decisions(g, query) == [(True, "served")]
    assert _rows(g, query) == _off(g, query)
    assert len(_rows(g, query)[1]) == min(distinct, distinct + offset)


@pytest.mark.route_engaged(ROUTE)
def test_the_published_graph_matches_the_general_path() -> None:
    g, query = _graph(), ONE.format(seed=1, limit=1000)
    served = g.gfql(query, engine="polars", index_policy="force")
    with routes_off([ROUTE]):
        general = g.gfql(query, engine="polars", index_policy="force")
    assert dict(served._edges.schema) == dict(general._edges.schema)
    assert served._edges.height == general._edges.height


def _call_directly(g: Any, seed_filter: Any, limit: Any = 5, start_nodes: Any = None) -> List[Tuple[bool, str]]:
    middle = [n({"id": seed_filter}, name="a"), e_forward(edge_match={"type": "T"}), n(name="b"),
              e_forward(edge_match={"type": "T"}), n(name="c")]
    suffix = [ASTCall("rows", {"table": "nodes", "binding_ops": serialize_binding_ops(middle)}),
              ASTCall("select", {"items": [["t", "c.id"]]}), ASTCall("distinct", {}),
              ASTCall("order_by", {"keys": [["t", "asc"]]}), ASTCall("limit", {"value": limit})]
    with index_trace() as steps:
        two_hop_distinct.try_two_hop_distinct_polars(g, middle, suffix, start_nodes)
    return [(step["served"], step["reason"]) for step in steps if step.get("seam") == SEAM]


@pytest.mark.route_engaged(ROUTE)
@pytest.mark.parametrize("seed_filter, limit, start_nodes, reason", [
    (1, 5, pl.DataFrame({"id": [1]}), "start_nodes"),
    ("x", 5, None, "seeds"),
    (True, 5, None, "seeds"),
    (is_in(list(range(100_001))), 5, None, "seeds"),
    (1, 0, None, "limit"),
    (1, 10_000, None, "cost_frontier"),  # past the limit gate; the default policy stops at the frontier gate
], ids=["start nodes", "text seed", "boolean seed", "too many seeds", "limit zero", "limit at the cap"])
def test_direct_admission_reasons(seed_filter: Any, limit: int, start_nodes: Any, reason: str) -> None:
    assert _call_directly(_graph(), seed_filter, limit, start_nodes) == [(False, reason)]


@pytest.mark.route_engaged(ROUTE)
@pytest.mark.parametrize("dtype", [pl.String, pl.UInt32], ids=str)
def test_ids_that_are_not_signed_integers_decline(dtype: Any) -> None:
    nodes = pl.DataFrame({"id": pl.Series([1, 2, 3]).cast(dtype)})
    edges = pl.DataFrame({"s": pl.Series([1, 2]).cast(dtype), "d": pl.Series([2, 3]).cast(dtype), "type": ["T", "T"]})
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d").gfql_index_all(engine="polars").gfql_index_edges(
        "forward", engine="polars", type_column="type", type_values=["T"])
    assert _call_directly(g, 1) == [(False, "unsupported_dtype")]


def test_a_null_node_id_is_never_served() -> None:
    base = _graph(indexed=False)
    nodes = pl.concat([base._nodes, pl.DataFrame({"id": [None]}, schema={"id": pl.Int64})])
    g = base.nodes(nodes, "id").gfql_index_all(engine="polars").gfql_index_edges(
        "forward", engine="polars", type_column="type", type_values=["T"])
    query = ONE.format(seed=1, limit=1000)
    assert all(not served for served, _ in _decisions(g, query))
    assert _rows(g, query) == _off(g, query)


@pytest.mark.route_engaged(ROUTE)
@pytest.mark.parametrize("change", ["edges rebound", "nodes rebound", "lazy frames", "indexed as pandas", "other type"])
def test_an_index_that_does_not_fit_is_reported_missing(change: str) -> None:
    g, query = _graph(), ONE.format(seed=1, limit=1000)
    if change == "edges rebound":
        g = g.edges(g._edges.reverse(), "s", "d")
    elif change == "nodes rebound":
        g = g.nodes(g._nodes.reverse(), "id")
    elif change == "lazy frames":
        g = g.nodes(g._nodes.lazy(), "id").edges(g._edges.lazy(), "s", "d")
    elif change == "indexed as pandas":
        base = _graph(indexed=False)
        g = graphistry.nodes(base._nodes.to_pandas(), "id").edges(base._edges.to_pandas(), "s", "d").gfql_index_all(
            engine="pandas").gfql_index_edges("forward", engine="pandas", type_column="type", type_values=["T"])
    else:
        query = query.replace(":T]", ":U]")
    assert _decisions(g, query) == [(False, "index_missing")]
    assert _rows(g, query) == _off(g, query)


@pytest.mark.route_engaged(ROUTE)
def test_one_query_text_on_two_id_dtypes() -> None:
    query = ONE.format(seed=1, limit=1000)
    wide, narrow = _graph(pl.Int64), _graph(pl.Int32)
    first, second, again = _rows(wide, query), _rows(narrow, query), _rows(wide, query)
    assert first == again and first[1] == second[1]
    assert first[0]["t"] == pl.Int64 and second[0]["t"] == pl.Int32


@pytest.mark.route_engaged(ROUTE)
@pytest.mark.parametrize("make, query, policy, reason", [
    (lambda: _graph(indexed=False), ONE.format(seed=1, limit=5), "force", "index_missing"),
    (_graph, ONE.format(seed=1, limit=5), "off", "index_policy_off"),
    (_graph, ONE.format(seed=1, limit=10_001), "force", "limit"),
    (_graph, ONE.format(seed=42, limit=5), "force", "empty_result"),
    (_graph, ONE.format(seed=1, limit=5), "use", "cost_frontier"),
    (_graph, "MATCH (a {id: 1})-[:T]->(type)-[:T]->(c) RETURN DISTINCT c.id AS t ORDER BY t LIMIT 5", "force", "alias_column"),
], ids=["no index", "policy off", "limit", "absent seed", "cost gate", "alias"])
def test_each_decline_says_why_and_keeps_the_rows(make: Any, query: str, policy: str, reason: str) -> None:
    g = make()
    assert _decisions(g, query, policy) == [(False, reason)]
    assert _rows(g, query, policy) == _off(g, query, policy)


@pytest.mark.parametrize("query", [
    "MATCH (a {id: 1})<-[:T]-(b)-[:T]->(c) RETURN DISTINCT c.id AS t ORDER BY t LIMIT 5",
    "MATCH (a {id: 1})-[:T]->(b)-[:T]->(c)-[:T]->(d) RETURN DISTINCT d.id AS t ORDER BY t LIMIT 5",
    "MATCH (a {id: 1})-[:T]->(b)-[:U]->(c) RETURN DISTINCT c.id AS t ORDER BY t LIMIT 5",
    "MATCH (a {id: 1})-[]->(b)-[]->(c) RETURN DISTINCT c.id AS t ORDER BY t LIMIT 5",
    "MATCH (a {id: 1})-[:T]->(b)-[:T]->(c {id: 4}) RETURN DISTINCT c.id AS t ORDER BY t LIMIT 5",
    "MATCH (a {id: 1})-[:T]->(b)-[:T]->(c) RETURN c.id AS t ORDER BY t LIMIT 5",
    "MATCH (a {id: 1})-[:T]->(b)-[:T]->(c) RETURN DISTINCT c.id AS t ORDER BY t DESC LIMIT 5",
    "MATCH (a {id: 1})-[:T]->(b)-[:T]->(c) RETURN DISTINCT c.id AS t ORDER BY t",
    "MATCH (a {id: 1})-[:T]->(b)-[:T]->(c) RETURN DISTINCT b.id AS t ORDER BY t LIMIT 5",
], ids=["reverse", "three hops", "two types", "untyped", "end filter", "not distinct", "descending", "no limit", "middle"])
def test_other_shapes_are_not_the_routes_business(query: str) -> None:
    g = _graph()
    assert _decisions(g, query) == []
    assert _rows(g, query) == _off(g, query)


@pytest.mark.parametrize("seed", [1, 42], ids=["matches", "no match"])
def test_optional_match_keeps_its_null_row(seed: int) -> None:
    g, query = _graph(), "OPTIONAL " + ONE.format(seed=seed, limit=5)
    assert _rows(g, query) == _off(g, query)


@pytest.mark.parametrize("change", ["edges rebound", "lazy frames", "bound edge id repeats"])
def test_a_changed_graph_gives_the_rows_of_the_general_path(change: str) -> None:
    g, query = _graph(), ONE.format(seed=1, limit=1000)
    if change == "edges rebound":
        g = g.edges(g._edges.reverse(), "s", "d")
    elif change == "lazy frames":
        g = g.nodes(g._nodes.lazy(), "id").edges(g._edges.lazy(), "s", "d")
    else:
        g = _graph(indexed=False)
        g = g.edges(g._edges.with_columns(pl.lit(7).alias("eid")), "s", "d", edge="eid")
        g = g.gfql_index_all(engine="polars").gfql_index_edges(
            "forward", engine="polars", type_column="type", type_values=["T"])
    assert _rows(g, query) == _off(g, query)


def test_a_policy_never_reaches_the_route() -> None:
    g, query = _graph(), ONE.format(seed=1, limit=5)
    with index_trace() as steps:
        g.gfql(query, engine="polars", index_policy="force", policy={"precall": lambda context: None})
    assert [step for step in steps if step.get("seam") == SEAM] == []


def _attempt(call: Any) -> Any:
    try:
        return call()
    except NotImplementedError:
        return "declined by the engine"


_HOPS = "MATCH (a {id: 1})-[:T]->(b)-[:T]->(c) "


@pytest.mark.parametrize("query", [
    "MATCH (a {id: 1})-[:T]-(b)-[:T]->(c) RETURN DISTINCT c.id AS t ORDER BY t LIMIT 5",
    _HOPS + "RETURN DISTINCT c.id AS t LIMIT 5",
    _HOPS + "RETURN DISTINCT c.id AS t",
    _HOPS + "RETURN DISTINCT c.id AS t ORDER BY t SKIP 1 LIMIT 5",
    _HOPS + "RETURN DISTINCT c.id AS t, b.id AS u ORDER BY t, u LIMIT 5",
    _HOPS + "WHERE b.id > 2 RETURN DISTINCT c.id AS t ORDER BY t LIMIT 5",
    _HOPS + "WHERE c.id > 3 RETURN DISTINCT c.id AS t ORDER BY t LIMIT 5",
    _HOPS + "RETURN DISTINCT a.id AS t ORDER BY t LIMIT 5",
    "MATCH (a {k: 1})-[:T]->(b)-[:T]->(c) RETURN DISTINCT c.id AS t ORDER BY t LIMIT 5",
], ids=["undirected", "limit only", "distinct only", "skip", "two columns", "where middle", "where end", "seed column",
        "seed by property"])
def test_further_sibling_shapes_are_not_the_routes_business(query: str) -> None:
    g = _graph()
    g = g.nodes(g._nodes.with_columns(pl.col("id").alias("k")), "id")
    with index_trace() as steps:
        _attempt(lambda: _rows(g, query))
    assert [step for step in steps if step.get("seam") == SEAM] == []
    assert _attempt(lambda: _rows(g, query)) == _attempt(lambda: _off(g, query))


@pytest.mark.parametrize("flag", ["prune_to_endpoints", "include_zero_hop_seed"])
def test_edge_flags_the_route_does_not_honor_decline_it(flag: str) -> None:
    middle = [n({"id": 1}, name="a"), e_forward(edge_match={"type": "T"}, **{flag: True}), n(name="b"),
              e_forward(edge_match={"type": "T"}), n(name="c")]
    suffix = [ASTCall("rows", {"table": "nodes", "binding_ops": serialize_binding_ops(middle)}),
              ASTCall("select", {"items": [["t", "c.id"]]}), ASTCall("distinct", {}),
              ASTCall("order_by", {"keys": [["t", "asc"]]}), ASTCall("limit", {"value": 5})]
    with index_trace() as steps:
        assert two_hop_distinct.try_two_hop_distinct_polars(_graph(), middle, suffix, None) is None
    assert [step for step in steps if step.get("seam") == SEAM] == []


def _watch_the_fused_aggregate(monkeypatch: Any) -> List[str]:
    """Collects the names of the fused two-hop aggregate entries that answered."""
    pytest.importorskip("graphistry.compute.gfql.lazy.engine.polars.chain_specializations.seeded_two_hop_agg")
    import graphistry.compute.gfql_fast_paths as fast_paths
    answered: List[str] = []
    for name in ("_seeded_two_hop_distinct_count_polars", "_seeded_two_hop_grouped_aggregate_polars"):
        def watched(*args: Any, _real: Any = getattr(fast_paths, name), _name: str = name, **kwargs: Any) -> Any:
            out = _real(*args, **kwargs)
            if out is not None:
                answered.append(_name)
            return out

        monkeypatch.setattr(fast_paths, name, watched)
    return answered


@pytest.mark.route_engaged(ROUTE)
def test_the_fused_aggregate_does_not_take_the_routes_query(monkeypatch: Any) -> None:
    answered = _watch_the_fused_aggregate(monkeypatch)
    g, query = _graph(), ONE.format(seed=1, limit=1000)
    assert _decisions(g, query) == [(True, "served")]
    assert answered == []


@pytest.mark.route_engaged("cypher-fast")
@pytest.mark.parametrize("returns, entry", [
    ("count(DISTINCT c.id) AS n", "_seeded_two_hop_distinct_count_polars"),
    ("c.id AS target, count(*) AS paths ORDER BY paths DESC, target LIMIT 5",
     "_seeded_two_hop_grouped_aggregate_polars"),
], ids=["distinct count", "grouped count"])
def test_the_route_does_not_take_the_fused_aggregates_queries(returns: str, entry: str, monkeypatch: Any) -> None:
    answered = _watch_the_fused_aggregate(monkeypatch)
    assert _decisions(_graph(), _HOPS + "RETURN " + returns) == []
    assert set(answered) <= {entry}


def _tiny(ids: Sequence[int], arcs: Sequence[Tuple[int, int]]) -> Any:
    nodes = pl.DataFrame({"id": pl.Series(ids, dtype=pl.Int64)})
    edges = pl.DataFrame({"s": pl.Series([a for a, _ in arcs], dtype=pl.Int64),
                          "d": pl.Series([b for _, b in arcs], dtype=pl.Int64), "type": ["T"] * len(arcs)})
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d").gfql_index_all(engine="polars").gfql_index_edges(
        "forward", engine="polars", type_column="type", type_values=["T"])


@pytest.mark.route_engaged(ROUTE)
@pytest.mark.parametrize("ids, arcs, seeds, limit, want", [
    # seed 1 reaches itself only by its loop, but seed 2 reaches 1 by another edge and may then take the loop
    ([1, 2, 3], [(1, 1), (2, 1), (1, 3)], "1, 2", 10, [1, 3]),
    # 0 is no node and sorts first, so it must not fill the limit
    ([1, 2, 3], [(1, 2), (2, 0), (2, 3)], "1", 1, [3]),
    # 7 is no node, so it seeds nothing; 9 is no node, so it carries no walk on to 4
    ([2, 3, 4, 5, 6], [(2, 3), (3, 5), (2, 9), (9, 4), (7, 2), (2, 6)], "7, 2", 10, [5]),
    # ids past int32 must not be narrowed
    ([1, 2**33, 2**40, 2**40 + 1], [(1, 2**40), (2**40, 2**40 + 1), (2**40, 2**33)], "1", 10, [2**33, 2**40 + 1]),
], ids=["loop and second seed", "dangling below the limit", "dangling seed and middle", "beyond int32"])
def test_likely_wrong_answers(ids: List[int], arcs: List[Tuple[int, int]], seeds: str, limit: int,
                              want: List[int]) -> None:
    g, query = _tiny(ids, arcs), MANY.format(seed=seeds, limit=limit)
    assert _decisions(g, query) == [(True, "served")]
    assert [row[0] for row in _rows(g, query)[1]] == want


@pytest.mark.parametrize("pattern", [
    "(a:P {id: 1})-[:T]->(b)-[:T]->(c)",
    "(a {id: 1})-[:T]->(b:P)-[:T]->(c)",
    "(a {id: 1})-[:T]->(b)-[:T]->(c:P)",
], ids=["seed", "middle", "end"])
def test_a_label_on_a_pattern_node_is_not_ignored(pattern: str) -> None:
    g = _graph()
    g = g.nodes(g._nodes.with_columns((pl.col("id") % 2 == 0).alias("label__P")), "id").gfql_index_all(
        engine="polars")
    query = f"MATCH {pattern} RETURN DISTINCT c.id AS t ORDER BY t LIMIT 5"
    assert _decisions(g, query) == []
    assert _rows(g, query) == _off(g, query)


@pytest.mark.parametrize("change", ["null endpoints", "repeated node id"])
def test_dirty_tables_give_the_rows_of_the_general_path(change: str) -> None:
    base = _graph(indexed=False)
    nodes, edges = base._nodes, base._edges
    if change == "null endpoints":
        holes = pl.DataFrame({"s": [1, None, 3], "d": [None, 4, None], "type": ["T"] * 3}, schema=edges.schema)
        edges = pl.concat([edges, holes])
    else:
        nodes = pl.concat([nodes, nodes.head(1)])
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d").gfql_index_all(engine="polars").gfql_index_edges(
        "forward", engine="polars", type_column="type", type_values=["T"])
    query = ONE.format(seed=1, limit=1000)
    assert _rows(g, query) == _off(g, query)
