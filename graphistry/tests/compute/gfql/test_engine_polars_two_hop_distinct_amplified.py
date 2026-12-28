"""P0810/P0811: adversarial cases for the ordered-DISTINCT route, beside its own test module."""
import random
from typing import Any, List, Tuple

import pytest

pl = pytest.importorskip("polars")
import graphistry  # noqa: E402
from graphistry.Engine import Engine  # noqa: E402
from graphistry.compute.ast import ASTCall, e_forward, n, serialize_binding_ops  # noqa: E402
from graphistry.compute.exceptions import GFQLValidationError  # noqa: E402
from graphistry.compute.gfql.index import index_trace  # noqa: E402
from graphistry.compute.gfql.lazy.engine.polars.chain_specializations import two_hop_distinct  # noqa: E402
from graphistry.tests.compute.gfql.test_engine_polars_two_hop_distinct import (  # noqa: E402
    MANY, ONE, ROUTE, SEAM, _HOPS, _decisions, _graph, _off, _rows,
)

_TAIL = "RETURN DISTINCT c.id AS t ORDER BY t LIMIT 5"


def _outcome(call: Any) -> Any:
    try:
        return call()
    except (NotImplementedError, GFQLValidationError) as error:
        return type(error).__name__


def _index(g: Any, values: List[Any]) -> Any:
    return g.gfql_index_all(engine="polars").gfql_index_edges(
        "forward", engine="polars", type_column="type", type_values=values)


def _random_case(rng: random.Random) -> Tuple[Any, str, List[int], Any]:
    """A small typed multigraph with loops, parallel rows and ends that are no node, a query and its answer."""
    dtype = rng.choice([pl.Int32, pl.Int64])
    base = 0 if dtype == pl.Int32 else rng.choice([0, 2**31 - 6, 2**40])
    pool = [base + i for i in range(12)]
    ids = rng.sample(pool, rng.randrange(3, 11))
    arcs = [(rng.choice(pool), rng.choice(pool), rng.choice("TTTU")) for _ in range(rng.randrange(1, 30))]
    seeds = sorted(rng.sample(pool, rng.randrange(1, 4)))
    limit = rng.choice([1, 2, 3, 100])
    want = sorted({
        d2 for i, (s1, d1, t1) in enumerate(arcs) if t1 == "T" and s1 in seeds and s1 in ids and d1 in ids
        for j, (s2, d2, t2) in enumerate(arcs) if t2 == "T" and s2 == d1 and d2 in ids and i != j
    })[:limit]
    nodes = pl.DataFrame({"id": pl.Series(ids, dtype=dtype)})
    edges = pl.DataFrame({"s": pl.Series([a[0] for a in arcs], dtype=dtype),
                          "d": pl.Series([a[1] for a in arcs], dtype=dtype), "type": [a[2] for a in arcs]})
    g = _index(graphistry.nodes(nodes, "id").edges(edges, "s", "d"), ["T"])
    if len(seeds) == 1 and rng.random() < 0.5:
        return g, ONE.format(seed=seeds[0], limit=limit), want, (ids, arcs)
    return g, MANY.format(seed=", ".join(map(str, seeds)), limit=limit), want, (ids, arcs)


def test_random_multigraphs_match_brute_force_and_the_general_path() -> None:
    rng = random.Random(1812)
    for case in range(60):
        g, query, want, shape = _random_case(rng)
        rows = _rows(g, query)
        assert [row[0] for row in rows[1]] == want, (case, query, shape)
        assert rows == _off(g, query), (case, query, shape)


@pytest.mark.route_engaged(ROUTE)
def test_random_multigraphs_reach_the_route() -> None:
    rng = random.Random(1812)
    for case in range(60):
        g, query, want, shape = _random_case(rng)
        expected = [(True, "served")] if want else [(False, "empty_result")]
        assert _decisions(g, query) == expected, (case, query, shape)


def test_a_boolean_edge_value_does_not_borrow_the_integer_partition(monkeypatch: Any) -> None:
    # True == 1 and hashes alike, so a partition built for 1 answers a lookup for True
    nodes = pl.DataFrame({"id": [1, 2, 3]})
    edges = pl.DataFrame({"s": [1, 2], "d": [2, 3], "type": [1, 1]})
    g = _index(graphistry.nodes(nodes, "id").edges(edges, "s", "d"), [1])
    monkeypatch.setattr(two_hop_distinct, "get_index_policy", lambda _: "force")
    middle = [n({"id": 1}, name="a"), e_forward(edge_match={"type": True}), n(name="b"),
              e_forward(edge_match={"type": True}), n(name="c")]
    suffix = [ASTCall("rows", {"table": "nodes", "binding_ops": serialize_binding_ops(middle)}),
              ASTCall("select", {"items": [["t", "c.id"]]}), ASTCall("distinct", {}),
              ASTCall("order_by", {"keys": [["t", "asc"]]}), ASTCall("limit", {"value": 5})]
    assert two_hop_distinct.try_two_hop_distinct_polars(g, middle, suffix, None) is None


@pytest.mark.parametrize("query", [
    _HOPS + "WHERE a.id <> c.id " + _TAIL,
    _HOPS + "WHERE a.id < c.id " + _TAIL,
    _HOPS + "WHERE c.id <> 3 " + _TAIL,
    "MATCH (a)-[:T]->(b)-[:T]->(c) WHERE a.id = 1 " + _TAIL,
    "MATCH (a {id: 1})-[:T]->(b) MATCH (b)-[:T]->(c) " + _TAIL,
    "MATCH (a {id: 1})-[:T]->(b), (b)-[:T]->(c) " + _TAIL,
    _HOPS + "RETURN DISTINCT c.id AS id ORDER BY id LIMIT 5",
    _HOPS + "RETURN DISTINCT c.id AS s ORDER BY s LIMIT 5",
    _HOPS + "RETURN DISTINCT c.id AS a ORDER BY a LIMIT 5",
    _HOPS + "RETURN DISTINCT c.id AS t ORDER BY c.id LIMIT 5",
    MANY.format(seed="1, 1, 3", limit=5),
    MANY.format(seed="1, 9223372036854775807", limit=5),
], ids=["ends differ", "ends ordered", "end excluded", "seed in where", "two matches", "comma pattern",
        "output named id", "output named source", "output named alias", "ordered by the expression",
        "repeated seed", "seed at the int64 bound"])
def test_shapes_near_the_routes_give_the_general_rows(query: str) -> None:
    g = _graph()
    assert _outcome(lambda: _rows(g, query)) == _outcome(lambda: _off(g, query))


def test_a_seed_past_the_id_dtype_is_ignored() -> None:
    g, query = _graph(pl.Int32), MANY.format(seed="1, 1099511627776", limit=5)
    assert _outcome(lambda: _rows(g, query)) == _outcome(lambda: _off(g, query))


def test_rows_of_no_type_are_not_walked() -> None:
    base = _graph(indexed=False)
    untyped = pl.DataFrame({"s": [1, 3], "d": [9, 8], "type": [None, None]}, schema=base._edges.schema)
    g = _index(base.edges(pl.concat([base._edges, untyped]), "s", "d"), ["T"])
    query = ONE.format(seed=1, limit=1000)
    assert _rows(g, query) == _off(g, query)
    assert [row[0] for row in _rows(g, query)[1]] == [row[0] for row in _rows(_graph(), query)[1]]


@pytest.mark.route_engaged(ROUTE)
def test_swapped_endpoint_bindings_do_not_reuse_the_adjacency() -> None:
    g = _graph()
    g = g.edges(g._edges, "d", "s")
    query = ONE.format(seed=4, limit=1000)
    assert _decisions(g, query) == [(False, "index_missing")]
    assert _rows(g, query) == _off(g, query)


@pytest.mark.route_engaged(ROUTE)
def test_another_node_id_column_does_not_reuse_the_node_index() -> None:
    g = _graph()
    g = g.nodes(g._nodes.with_columns((pl.col("id") + 100).alias("nid")), "nid")
    query = "MATCH (a {nid: 101})-[:T]->(b)-[:T]->(c) RETURN DISTINCT c.nid AS t ORDER BY t LIMIT 5"
    assert _decisions(g, query) == [(False, "index_missing")]
    assert _rows(g, query) == _off(g, query)


def test_the_fused_grouped_aggregate_and_the_route_keep_their_own_ops() -> None:
    agg = pytest.importorskip("graphistry.compute.gfql.lazy.engine.polars.chain_specializations.seeded_two_hop_agg")
    middle = [n({"id": 1}, name="a"), e_forward(edge_match={"type": "T"}), n(name="b"),
              e_forward(edge_match={"type": "T"}), n(name="c")]
    rows = ASTCall("rows", {"binding_ops": serialize_binding_ops(middle)})
    grouped = [rows, ASTCall("with_", {"items": [["target", "c.id"]], "extend": True}),
               ASTCall("group_by", {"keys": ["target"], "aggregations": [["paths", "count"]]}),
               ASTCall("order_by", {"keys": [["paths", "desc"], ["target", "asc"]]}), ASTCall("limit", {"value": 5})]
    collapse = [rows, ASTCall("select", {"items": [["t", "c.id"]]}), ASTCall("distinct", {}),
                ASTCall("order_by", {"keys": [["t", "asc"]]}), ASTCall("limit", {"value": 5})]
    out = agg.seeded_two_hop_grouped_aggregate_polars(_graph(), grouped, requested_engine=Engine.POLARS)
    assert out is not None and out._nodes.height > 0
    assert agg.seeded_two_hop_grouped_aggregate_polars(_graph(), collapse, requested_engine=Engine.POLARS) is None
    with index_trace() as steps:
        assert two_hop_distinct.try_two_hop_distinct_polars(_graph(), middle, grouped, None) is None
    assert [step for step in steps if step.get("seam") == SEAM] == []
