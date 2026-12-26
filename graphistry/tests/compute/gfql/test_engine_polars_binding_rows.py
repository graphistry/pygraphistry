"""Differential parity: native polars ``rows(binding_ops)`` == pandas (#1709).

Fixed-length connected multi-alias binding tables — the ``rows(binding_ops=...)``
op emitted by Cypher multi-alias lowering (graph-benchmark q1/q2 1-hop top-k,
q8/q9 2-hop counts, seeded expansions). Pandas is the oracle: every supported
query must return an identical result table, polars-typed (no pandas bridge).
Out-of-subset shapes must raise NotImplementedError, never silently diverge.
See plans/gfql-1709-polars-binding-ops.
"""
import datetime
import math
from typing import Any, List, Tuple
import pandas as pd
import pytest

import graphistry
from graphistry.tests.compute.gfql.polars_test_utils import skip_unless_collect_engine_names
from graphistry.compute.ast import distinct, e_forward, limit, n, rows, select, serialize_binding_ops, skip
from graphistry.tests.compute.gfql.routes.switch import ROUTES, routes_off

pl = pytest.importorskip("polars")


NODES = pd.DataFrame({
    "id": [0, 1, 2, 3, 4],
    "age": [10, 20, 30, 40, 50],
    "kind": ["a", "b", "a", "b", "a"],
})
EDGES = pd.DataFrame({
    "s": [0, 1, 2, 0, 3, 1],
    "d": [1, 2, 3, 2, 4, 4],
    "type": ["F", "F", "F", "G", "F", "F"],
    "w": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
})
BASE = graphistry.nodes(NODES, "id").edges(EDGES, "s", "d")


def _to_pandas(df):
    if df is not None and "polars" in type(df).__module__:
        return df.to_pandas()
    return df


def _assert_parity(query, *, order_sensitive=False):
    rpd = BASE.gfql(query, engine="pandas")._nodes
    rpl = BASE.gfql(query, engine="polars")._nodes
    assert "polars" in type(rpl).__module__, f"expected polars frame for {query!r}"
    a = _to_pandas(rpd).reset_index(drop=True)
    b = _to_pandas(rpl).reset_index(drop=True)
    assert list(a.columns) == list(b.columns), f"columns differ for {query!r}: {list(a.columns)} vs {list(b.columns)}"
    if not order_sensitive and len(a):
        a = a.sort_values(list(a.columns)).reset_index(drop=True)
        b = b.sort_values(list(b.columns)).reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b, check_dtype=False)


# End-to-end Cypher over binding tables: the graph-benchmark shapes + variations.
SUPPORTED = [
    # 1-hop multi-alias property projections
    "MATCH (a)-[e]->(b) RETURN a.id, b.id, b.age",
    "MATCH (a)-[e]->(b) RETURN a.id, e.w, b.id",           # edge-alias payload
    "MATCH (a)-[e]->(b) RETURN DISTINCT a.id, b.id",
    # graph-bench q1 shape: top-k in-degree via count(<non-active alias>) (#1708)
    "MATCH (a)-[e]->(b) RETURN b.id AS id, count(a) AS c ORDER BY c DESC, id LIMIT 3",
    # grouped aggregates over the bindings table
    "MATCH (a)-[e]->(b) RETURN b.kind, count(*) AS c ORDER BY c DESC, b.kind",
    # graph-bench q8/q9 shapes: fixed-length multi-hop counts (+ WHERE)
    "MATCH (a)-[]->(b)-[]->(c) RETURN count(*) AS c",
    "MATCH (a)-[]->(b)-[]->(c) WHERE b.age > 15 AND c.age > 25 RETURN count(*) AS c",
    "MATCH (a)-[]->(b)-[]->(c)-[]->(d2) RETURN count(*) AS c",
    # directions
    "MATCH (a)<-[e]-(b) RETURN a.id, b.id",
    "MATCH (a)-[e]-(b) RETURN a.id, b.id",                  # undirected, both orients
    # filters: node inline-map, edge type
    "MATCH (a {kind: 'a'})-[e]->(b) RETURN a.id, b.id",
    "MATCH (a)-[e:F]->(b) RETURN a.id, b.id",
    "MATCH (a)-[e:F]->(b {kind: 'b'}) RETURN a.id, b.id, e.w",
    # single-alias WHERE over the bindings row table
    "MATCH (a)-[e]->(b) WHERE b.age >= 30 RETURN a.id, b.id",
    # empty result keeps schema
    "MATCH (a)-[e]->(b) WHERE a.age > 999 RETURN a.id, b.id",
    # bounded directed var-length (graph-bench q3 shape) — aggregate forms route
    # through rows(binding_ops) and expand via iterative pair joins
    "MATCH (a)-[*1..2]->(b) RETURN count(*) AS c",
    "MATCH (a)-[*1..2]->(b) WHERE a.id = 0 RETURN avg(b.age) AS m",
    "MATCH (a)-[*2..2]->(b) RETURN count(*) AS c",           # exactly-k
    "MATCH (a)-[:F*1..2]->(b) RETURN count(*) AS c",         # typed var-length
    "MATCH (a)-[*1..2]->(b)-[]->(c) RETURN count(*) AS c",   # var-length + fixed hop
    # zero-hop window: the seed binds to itself, INCLUDING seeds with no outgoing
    # edge (which the traversal prunes away — hence the base-graph rebuild).
    "MATCH (a)-[*0..2]->(b) RETURN count(*) AS c",
    "MATCH (a)-[*0..2]->(b) RETURN a.id AS ai, b.id AS bi ORDER BY ai, bi",
    # UNBOUNDED directed fixed point (#1709, LDBC IS6 `REPLY_OF*0..` ancestor walk)
    "MATCH (a)-[*]->(b) RETURN count(*) AS c",
    "MATCH (a)-[*0..]->(b) RETURN count(*) AS c",
    "MATCH (a)-[*]->(b) RETURN a.id AS ai, b.id AS bi ORDER BY ai, bi",
    "MATCH (a)<-[*]-(b) RETURN count(*) AS c",               # reverse direction
    "MATCH (a)-[:F*]->(b) RETURN count(*) AS c",             # typed unbounded
    "MATCH (a)-[*]->(b) WHERE b.age > 25 RETURN a.id AS ai, b.id AS bi ORDER BY ai, bi",
    "MATCH (a)-[*]->(b)-[]->(c) RETURN count(*) AS c",       # unbounded + fixed hop
    "MATCH (a {kind: 'a'})-[*0..]->(b) RETURN count(*) AS c",  # filtered seed alias
    # bounded UNDIRECTED var-length, min_hops == 1 (LDBC IC11/IC6 `-[*1..k]-` shape):
    # doubled-pair join + immediate-backtrack avoidance, exact pandas multiplicity.
    "MATCH (a)-[*1..2]-(b) RETURN count(*) AS c",
    "MATCH (a)-[*1..3]-(b) RETURN count(*) AS c",
    "MATCH (a)-[:F*1..2]-(b) RETURN count(*) AS c",          # typed undirected var-length
    # the residual IC11 clause: cross-alias node inequality over an undirected
    # var-length bindings table (previously NIE'd on the undirected `rows` op).
    "MATCH (a)-[*1..2]-(b) WHERE NOT a = b RETURN b.id AS id ORDER BY id",
    "MATCH (a)-[*1..2]-(b) WHERE a <> b RETURN a.id AS ai, b.id AS bi ORDER BY ai, bi",
    # node-only cartesian: disconnected multi-source MATCH (#1273). <=3 named aliases.
    "MATCH (a), (b) RETURN a.id AS ai, b.id AS bi ORDER BY ai, bi",
    "MATCH (a {kind: 'a'}), (b {kind: 'b'}) RETURN a.id AS ai, b.id AS bi",
    "MATCH (a {kind: 'a'}), (b) RETURN a.id AS ai, a.age AS aa, b.id AS bi",
    "MATCH (a {kind: 'a'}), (b {kind: 'b'}) WHERE a.age > 20 RETURN a.id AS ai, b.id AS bi",
    "MATCH (a), (b), (c {kind: 'a'}) RETURN a.id AS ai, b.id AS bi, c.id AS ci ORDER BY ai, bi, ci",
    "MATCH (a {kind: 'z'}), (b) RETURN a.id AS ai, b.id AS bi",   # empty (no kind=z) keeps schema
]

# Outside the MVP subset: must raise NotImplementedError (honest NIE, no bridge,
# no silent wrong answer).
DEFERRED = [
    # UNDIRECTED unbounded: would need both the min_hops == 1 multiplicity
    # reconstruction and backtrack-aware termination (pandas rejects it outright).
    "MATCH (a)-[*]-(b) RETURN count(*) AS c",
    # undirected var-length is native ONLY for min_hops == 1 (see SUPPORTED). Other
    # windows still DECLINE: pandas' step_pairs come from the var-length hop whose
    # backward-pruning / zero-hop handling changes edge multiplicity in a way the
    # raw-edge reconstruction only reproduces for min_hops == 1.
    "MATCH (a)-[*0..2]-(b) RETURN count(*) AS c",            # undirected, min_hops 0
    "MATCH (a)-[*2..3]-(b) RETURN count(*) AS c",            # undirected, min_hops 2
    "MATCH (a)-[*2..2]-(b) RETURN count(*) AS c",            # undirected, exactly-2
    "MATCH (a)-[e]->(b) WHERE a.age < b.age RETURN a.id",    # cross-alias same-path WHERE
    # cartesian outside the pandas-reliable subset (#1273): pandas itself errors or
    # is fragile here, so polars declines rather than diverge.
    "MATCH (a), (b), (c), (d) RETURN a.id, b.id, c.id, d.id",  # >3 named aliases
    "MATCH (a), (b), () RETURN a.id, b.id",                    # anonymous companion
]


@pytest.mark.parametrize("query", SUPPORTED)
def test_polars_binding_rows_parity(query):
    _assert_parity(query, order_sensitive="ORDER BY" in query)


@pytest.mark.parametrize("query", DEFERRED)
def test_polars_binding_rows_deferred_raises(query):
    with pytest.raises(NotImplementedError):
        BASE.gfql(query, engine="polars")


def test_polars_binding_rows_raw_table_meaningful_cols():
    """Raw rows(binding_ops): polars carries the meaningful schema (bare alias id
    cols, alias.{col} node props, edge_alias.{col} payload) with values equal to
    pandas. The pandas frame's extra join-residue columns (raw node-id, marker
    and suffix cols) are internal and intentionally not replicated."""
    bo = serialize_binding_ops([n(name="a"), e_forward(name="e"), n(name="b")])
    rpd = BASE.gfql([rows(binding_ops=bo)], engine="pandas")._nodes
    rpl = BASE.gfql([rows(binding_ops=bo)], engine="polars")._nodes
    assert "polars" in type(rpl).__module__
    expected_cols = {"a", "b", "e.w", "e.type", "a.id", "a.age", "a.kind", "b.id", "b.age", "b.kind"}
    assert expected_cols <= set(rpl.columns)
    assert set(rpl.columns) <= set(rpd.columns)  # no columns pandas lacks
    key = ["a", "b", "e.w"]
    a = rpd[list(rpl.columns)].sort_values(key).reset_index(drop=True)
    b = rpl.to_pandas().sort_values(key).reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b, check_dtype=False)


def test_polars_cartesian_binding_rows_raw_meaningful_cols():
    """Raw node-only cartesian rows(binding_ops): polars carries the same meaningful
    per-alias schema as pandas (bare ``alias`` id, ``alias.id``, ``alias.<prop>``,
    plus the leaked named-op flag ``alias.alias = True``), values equal to pandas."""
    bo = serialize_binding_ops([n(name="a"), n(name="b")])
    rpd = BASE.gfql([rows(binding_ops=bo)], engine="pandas")._nodes
    rpl = BASE.gfql([rows(binding_ops=bo)], engine="polars")._nodes
    assert "polars" in type(rpl).__module__
    expected = {"a", "a.id", "a.age", "a.kind", "a.a", "b", "b.id", "b.age", "b.kind", "b.b"}
    assert expected <= set(rpl.columns)
    assert set(rpl.columns) <= set(rpd.columns)  # no columns pandas lacks
    key = ["a", "b"]
    a = rpd[list(rpl.columns)].sort_values(key).reset_index(drop=True)
    b = rpl.to_pandas().sort_values(key).reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b, check_dtype=False)


def test_polars_cartesian_alias_name_collides_with_property():
    """A node property named the same as a MATCH alias used to be shadowed by the leaked
    named-op flag (``alias.alias = True``) on BOTH engines; the cartesian builders now
    unshadow it (#1911 defect-4), so the real property values surface identically."""
    nodes = pd.DataFrame({"id": [0, 1, 2], "kind": ["a", "b", "a"], "a": [10, 20, 30], "b": [1, 2, 3]})
    g = graphistry.nodes(nodes, "id").edges(pd.DataFrame({"s": [0], "d": [1]}), "s", "d")
    q = "MATCH (a {kind: 'a'}), (b {kind: 'b'}) RETURN a.id AS ai, a.a AS aa, b.id AS bi, b.b AS bb"
    rpd = g.gfql(q, engine="pandas")._nodes.reset_index(drop=True)
    rpl = g.gfql(q, engine="polars")._nodes.to_pandas().reset_index(drop=True)
    assert sorted(rpd["aa"]) == [10, 30] and list(rpd["bb"]) == [2, 2]  # user values, not the flag
    pd.testing.assert_frame_equal(
        rpd.sort_values(["ai", "bi"]).reset_index(drop=True),
        rpl[rpd.columns.tolist()].sort_values(["ai", "bi"]).reset_index(drop=True),
        check_dtype=False,
    )


def test_polars_cartesian_multiplicity_three_aliases():
    """Three-alias cross product has |a|*|b|*|c| rows in left-major order on polars,
    identical to pandas."""
    q = "MATCH (a {kind: 'a'}), (b {kind: 'b'}), (c {kind: 'a'}) RETURN a.id AS ai, b.id AS bi, c.id AS ci"
    rpd = BASE.gfql(q, engine="pandas")._nodes.reset_index(drop=True)
    rpl = BASE.gfql(q, engine="polars")._nodes.to_pandas().reset_index(drop=True)
    assert len(rpl) == 3 * 2 * 3  # kind a = {0,2,4}, kind b = {1,3}
    pd.testing.assert_frame_equal(rpd, rpl[rpd.columns.tolist()], check_dtype=False)  # order-exact


def test_binding_rows_projection_pushdown_skips_unused_props():
    """#1711: a query referencing no node properties (count(*)) attaches ZERO
    property columns to the binding table; one referencing only b's property
    attaches only b's — on both pandas and polars. Values stay correct."""
    import graphistry as _g
    from graphistry.compute.ast import n, e_forward, serialize_binding_ops, rows
    bo = serialize_binding_ops([n(name="a"), e_forward(), n(name="b"), e_forward(), n(name="c")])
    for engine in ("pandas", "polars"):
        # attach nothing -> no alias.<prop> columns, only bare a/b/c id columns
        raw = _g.nodes(NODES, "id").edges(EDGES, "s", "d").gfql(
            [rows(binding_ops=bo, attach_prop_aliases=[])], engine=engine
        )._nodes
        cols = list(raw.columns)
        assert not [c for c in cols if str(c).startswith(("a.", "b.", "c."))], f"{engine}: {cols}"
        assert {"a", "b", "c"} <= set(cols)
        # attach only b -> only b.* property columns
        raw_b = _g.nodes(NODES, "id").edges(EDGES, "s", "d").gfql(
            [rows(binding_ops=bo, attach_prop_aliases=["b"])], engine=engine
        )._nodes
        prop_cols = {str(c).split(".", 1)[0] for c in raw_b.columns if "." in str(c)}
        assert prop_cols == {"b"}, f"{engine}: {prop_cols}"


def test_binding_rows_pushdown_end_to_end_parity():
    """#1711: count(*)/top-k queries (pushdown active) stay pandas==polars correct."""
    for q in [
        "MATCH (a)-[]->(b)-[]->(c) RETURN count(*) AS c",
        "MATCH (a)-[e]->(b) RETURN b.id AS id, count(a) AS c ORDER BY c DESC, id LIMIT 3",
    ]:
        _assert_parity(q, order_sensitive="ORDER BY" in q)


def test_polars_binding_rows_multiplicity():
    """One row per matched path: parallel edges yield distinct binding rows."""
    nodes = pd.DataFrame({"id": [0, 1]})
    edges = pd.DataFrame({"s": [0, 0], "d": [1, 1], "w": [1.0, 2.0]})  # parallel
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    rpl = g.gfql("MATCH (a)-[e]->(b) RETURN a.id, e.w, b.id", engine="polars")._nodes
    assert rpl.height == 2
    rpd = g.gfql("MATCH (a)-[e]->(b) RETURN a.id, e.w, b.id", engine="pandas")._nodes
    pd.testing.assert_frame_equal(
        rpd.sort_values("e.w").reset_index(drop=True),
        rpl.to_pandas().sort_values("e.w").reset_index(drop=True),
        check_dtype=False,
    )


def test_polars_binding_rows_undirected_self_loop():
    """Undirected orientation concats both directions without dedup (== pandas)."""
    nodes = pd.DataFrame({"id": [0, 1]})
    edges = pd.DataFrame({"s": [0, 1], "d": [1, 1]})  # includes self-loop 1->1
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    q = "MATCH (a)-[e]-(b) RETURN a.id, b.id"
    rpd = g.gfql(q, engine="pandas")._nodes
    rpl = g.gfql(q, engine="polars")._nodes.to_pandas()
    key = ["a.id", "b.id"]
    pd.testing.assert_frame_equal(
        rpd.sort_values(key).reset_index(drop=True),
        rpl.sort_values(key).reset_index(drop=True),
        check_dtype=False,
    )



def _undirected_chain_graph():
    # chain 0-1-2-3 (directed edges, read undirected by the query)
    nodes = pd.DataFrame({"id": [0, 1, 2, 3]})
    edges = pd.DataFrame({"s": [0, 1, 2], "d": [1, 2, 3]})
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


def test_polars_undirected_varlen_min1_backtrack_and_multiplicity_pins():
    """Undirected `-[*1..k]-` binding table (min_hops == 1) — pin the openCypher
    TRAIL oracle (#1903, matches the pandas twin exactly):

    * one row per distinct edge sequence (each undirected edge binds each
      orientation ONCE — the old x2/x4 step_pairs doubling was a walk artifact),
    * same-edge immediate backtrack (0-1-0 via one edge) is excluded because a
      relationship binds at most once per path — not by a node heuristic.
    """
    g = _undirected_chain_graph()
    q = "MATCH (a)-[*1..2]-(b) WHERE NOT a = b RETURN a.id AS ai, b.id AS bi"
    rpl = g.gfql(q, engine="polars")._nodes.to_pandas()
    counts = rpl.groupby(["ai", "bi"]).size().to_dict()
    # 1-hop neighbours, once per orientation
    assert counts[(0, 1)] == 1 and counts[(1, 0)] == 1
    assert counts[(1, 2)] == 1 and counts[(2, 1)] == 1
    assert counts[(2, 3)] == 1 and counts[(3, 2)] == 1
    # 2-hop reaches (distinct edges), once each
    assert counts[(0, 2)] == 1 and counts[(2, 0)] == 1
    assert counts[(1, 3)] == 1 and counts[(3, 1)] == 1
    # same-edge backtrack pairs (a==b via one edge) are excluded
    assert (0, 0) not in counts and (1, 1) not in counts
    # and it exactly matches the pandas oracle
    _assert_parity(q)


def test_polars_undirected_varlen_min1_self_loop_multiplicity():
    """Self-loops contribute (u,u) x2 only (NOT x4 like non-loops) — mirrors pandas,
    which sources a single self-loop row from the var-length hop before orienting."""
    nodes = pd.DataFrame({"id": [0, 1, 2]})
    edges = pd.DataFrame({"s": [0, 1], "d": [1, 1]})  # edge 0->1 + self-loop 1->1
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    q = "MATCH (a)-[*1..2]-(b) RETURN a.id AS ai, b.id AS bi"
    rpd = g.gfql(q, engine="pandas")._nodes
    rpl = g.gfql(q, engine="polars")._nodes
    assert "polars" in type(rpl).__module__
    key = ["ai", "bi"]
    pd.testing.assert_frame_equal(
        rpd.sort_values(key).reset_index(drop=True),
        rpl.to_pandas().sort_values(key).reset_index(drop=True),
        check_dtype=False,
    )


def test_polars_undirected_varlen_min1_parity_string_ids_and_parallel():
    """String node ids + parallel/antiparallel edges: the `__prev__` backtrack marker
    is dtype-matched to the id column and multiplicity stays pandas-exact."""
    nodes = pd.DataFrame({"id": ["x", "y", "z"]})
    edges = pd.DataFrame({"s": ["x", "y", "y"], "d": ["y", "x", "z"]})  # antiparallel + extra
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    for q in [
        "MATCH (a)-[*1..2]-(b) RETURN a.id AS ai, b.id AS bi",
        "MATCH (a)-[*1..3]-(b) WHERE a <> b RETURN a.id AS ai, b.id AS bi",
    ]:
        rpd = g.gfql(q, engine="pandas")._nodes
        rpl = g.gfql(q, engine="polars")._nodes
        assert "polars" in type(rpl).__module__
        key = ["ai", "bi"]
        pd.testing.assert_frame_equal(
            rpd.sort_values(key).reset_index(drop=True),
            rpl.to_pandas().sort_values(key).reset_index(drop=True),
            check_dtype=False,
        )


def test_polars_binding_rows_focused_native_coverage():
    """Focused coverage for narrow native-polars helpers used by binding rows."""
    from graphistry.Engine import Engine
    from graphistry.compute.dataframe.join import (
        connected_inner_join_rows,
        joined_alias_columns,
        joined_hidden_scalar_columns,
    )
    from graphistry.compute.gfql.lazy.engine.polars.row_pipeline import (
        binding_rows_polars,
        can_order_by_native,
        can_select_native,
        select_extend_polars,
    )

    # Polars dataframe join helper paths used by connected comma joins.
    hidden = pl.DataFrame({
        "a.__gfql_hidden_score": [None, 2],
        "b.__gfql_hidden_score": [1, None],
    })
    hidden_out = joined_hidden_scalar_columns(hidden)
    assert hidden_out.select("__gfql_hidden_score").to_series().to_list() == [1, 2]

    alias_out = joined_alias_columns(pl.DataFrame({"a.id": ["a1"], "b.b": ["b1"]}))
    assert alias_out.select(["a", "b"]).to_dicts() == [{"a": "a1", "b": "b1"}]

    joined = connected_inner_join_rows(
        pl.DataFrame({"a.id": ["a1", "a2"], "a.num": [1, 2]}),
        pl.DataFrame({"a.id": ["a1", "a1", "a3"], "b.id": ["b1", "b2", "b3"]}),
        join_cols=["a.id"],
        keep_cols=["a.id", "b.id"],
        engine=Engine.POLARS,
    )
    assert joined.select(["a.id", "b.id"]).to_dicts() == [
        {"a.id": "a1", "b.id": "b1"},
        {"a.id": "a1", "b.id": "b2"},
    ]

    # select_extend_polars is the binding-aggregate extension helper, distinct from
    # public with_(extend=True) dispatch.
    g = graphistry.nodes(pl.from_pandas(NODES), "id").edges(pl.from_pandas(EDGES), "s", "d")
    extended = select_extend_polars(g, [("age2", "age + 1")])
    assert extended is not None
    assert extended._nodes.select(["id", "age2"]).to_dicts()[0] == {"id": 0, "age2": 11}
    assert select_extend_polars(g, [("bad", "unsupported(age)")]) is None

    assert can_select_native([("age2", "age + 1")], ["age"])
    assert can_order_by_native([("age", "desc")], ["age"])


def test_polars_binding_rows_decline_branches_direct():
    """Directly exercise honest-decline branches that are hard to reach via Cypher."""
    from graphistry.compute.gfql.lazy.engine.polars.row_pipeline import binding_rows_polars

    bo = serialize_binding_ops([n(name="a"), e_forward(), n(name="b")])
    no_edges = graphistry.nodes(pl.from_pandas(NODES), "id")
    assert binding_rows_polars(no_edges, bo) is None

    # WITH->MATCH re-entry seed (#1273): a UNIQUE carried-id seed now lowers natively — the
    # first alias is semi-joined to the seed ids (native twin of the pandas wavefront).
    seeded = graphistry.nodes(pl.from_pandas(NODES), "id").edges(pl.from_pandas(EDGES), "s", "d")
    setattr(seeded, "_gfql_start_nodes", pl.DataFrame({"id": [0]}))
    seeded_out = binding_rows_polars(seeded, bo)
    assert seeded_out is not None
    # seed {0} -[F]-> b: EDGES forward from 0 with type F -> b in {1}; the bindings 'a' column
    # is pinned to the seed and every row's 'a' id is 0.
    seeded_rows = seeded_out._nodes
    assert set(seeded_rows["a"].to_list()) == {0}
    # A duplicate carried id preserves one outgoing binding per seed row. This is not the
    # ambiguous duplicate-base-row case, which stays declined by the reentry planner.
    dup = graphistry.nodes(pl.from_pandas(NODES), "id").edges(pl.from_pandas(EDGES), "s", "d")
    setattr(dup, "_gfql_start_nodes", pl.DataFrame({"id": [0, 0]}))
    duplicate_rows = binding_rows_polars(dup, bo)
    assert duplicate_rows is not None
    assert duplicate_rows._nodes.select(["a", "b"]).to_dicts() == [
        {"a": 0, "b": 1},
        {"a": 0, "b": 2},
        {"a": 0, "b": 1},
        {"a": 0, "b": 2},
    ]

    g = graphistry.nodes(pl.from_pandas(NODES), "id").edges(pl.from_pandas(EDGES), "s", "d")
    # node-only cartesian (#1273) is now natively supported for <=3 named aliases;
    # it declines only outside the pandas-reliable subset:
    #  - anonymous node op (pandas raises a spurious schema error on empty results)
    assert binding_rows_polars(g, serialize_binding_ops([n(name="a"), n()])) is None
    #  - >3 named aliases (pandas' bare-id merge residue collides on the 4th frame)
    assert binding_rows_polars(
        g, serialize_binding_ops([n(name="a"), n(name="b"), n(name="c"), n(name="d")])
    ) is None
    #  - an alias named exactly like the bound node-id column ("id"): pandas' leaked
    #    flag column would overwrite the id column — no sane shared semantics, so decline
    assert binding_rows_polars(g, serialize_binding_ops([n(name="id"), n(name="b")])) is None
    # ...but 2-3 named aliases now lower natively (returns a row table, not None)
    assert binding_rows_polars(g, serialize_binding_ops([n(name="a"), n(name="b")])) is not None
    assert binding_rows_polars(g, serialize_binding_ops([n(name="a", query="id > 0"), e_forward(), n(name="b")])) is None
    assert binding_rows_polars(g, serialize_binding_ops([n(name="a"), e_forward(source_node_match={"kind": "a"}), n(name="b")])) is None
    assert binding_rows_polars(g, serialize_binding_ops([n(name="a"), e_forward(label_seeds=True), n(name="b")])) is None

    # Polars cannot implicitly unify mismatched join-key dtypes; decline on collect SchemaError.
    bad_edges = pl.DataFrame({"s": ["0"], "d": ["1"]})
    bad = graphistry.nodes(pl.from_pandas(NODES), "id").edges(bad_edges, "s", "d")
    assert binding_rows_polars(bad, bo) is None


# ---------------------------------------------------------------------------
# Unbounded DIRECTED variable-length binding rows (#1709): `-[*]->` / `-[*0..]->`.
# Motivating query: LDBC SNB interactive-short-6 walks `REPLY_OF*0..` from a
# message to its root post, then out to the forum and moderator.
# ---------------------------------------------------------------------------


def _reply_chain_graph():
    """IS6 shape: message 1 -REPLY_OF-> 2 -REPLY_OF-> post 3, contained by forum 10,
    moderated by person 30. Message 4 is its own root post (zero-hop case)."""
    nodes = pd.DataFrame({
        "id": [1, 2, 3, 4, 10, 30],
        "label__Message": [True, True, True, True, False, False],
        "label__Post": [False, False, True, True, False, False],
        "label__Forum": [False, False, False, False, True, False],
        "label__Person": [False, False, False, False, False, True],
        "title": ["m1", "m2", "p3", "p4", "f10", "mod"],
    })
    edges = pd.DataFrame({
        "s": [1, 2, 10, 10, 10],
        "d": [2, 3, 3, 4, 30],
        "type": ["REPLY_OF", "REPLY_OF", "CONTAINER_OF", "CONTAINER_OF", "HAS_MODERATOR"],
    })
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


@pytest.mark.parametrize("seed", [1, 4])
def test_polars_unbounded_varlen_is6_ancestor_walk_parity(seed):
    """The LDBC IS6 pattern end-to-end. seed=1 exercises the 2-hop ancestor walk,
    seed=4 the ZERO-hop case (the message already is the post) — the case that
    forced the bindings rebuild onto the pre-chain base graph."""
    from graphistry.compute.ast import e_reverse, n as node, rows as rows_call, select as select_call

    g = _reply_chain_graph()
    query = [
        node({"id": seed, "label__Message": True}, name="message"),
        e_forward({"type": "REPLY_OF"}, min_hops=0, to_fixed_point=True),
        node({"label__Post": True}, name="post"),
        e_reverse({"type": "CONTAINER_OF"}),
        node({"label__Forum": True}, name="forum"),
        e_forward({"type": "HAS_MODERATOR"}),
        node({"label__Person": True}, name="moderator"),
        rows_call(),
        select_call([("forumId", "forum.id"), ("moderatorId", "moderator.id")]),
    ]
    rpd = g.gfql(query, engine="pandas")._nodes
    rpl = g.gfql(query, engine="polars")._nodes
    assert "polars" in type(rpl).__module__
    assert len(rpd) == 1  # the pattern really does match (guards a vacuous pass)
    pd.testing.assert_frame_equal(
        rpd.reset_index(drop=True), rpl.to_pandas().reset_index(drop=True), check_dtype=False
    )


def test_polars_unbounded_varlen_zero_hop_seed_without_outgoing_edge():
    """`-[*0..]->` binds a seed that has NO matching outgoing edge. The chain
    traversal prunes such a node away, so a bindings rebuild from the chain OUTPUT
    would silently return nothing; pandas (and now polars) rebuild from the
    pre-chain graph and keep the zero-hop row."""
    from graphistry.compute.ast import n as node, rows as rows_call, select as select_call

    nodes = pd.DataFrame({"id": [0, 1, 2], "kind": ["B", "B", "A"]})
    edges = pd.DataFrame({"s": [0, 0], "d": [2, 1], "type": ["X", "R"]})
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    query = [
        node({"kind": "A"}, name="a"),
        e_forward({"type": "R"}, min_hops=0, to_fixed_point=True),
        node(name="b"),
        rows_call(),
        select_call([("ai", "a.id"), ("bi", "b.id")]),
    ]
    rpd = g.gfql(query, engine="pandas")._nodes
    rpl = g.gfql(query, engine="polars")._nodes.to_pandas()
    assert rpd.to_dict("records") == [{"ai": 2, "bi": 2}]
    pd.testing.assert_frame_equal(
        rpd.reset_index(drop=True), rpl.reset_index(drop=True), check_dtype=False
    )


def test_polars_unbounded_varlen_path_multiplicity_matches_pandas():
    """One row per distinct edge SEQUENCE: parallel edges multiply per hop, and a
    diamond contributes one row per path — not per reachable endpoint."""
    nodes = pd.DataFrame({"id": [0, 1, 2, 3]})
    edges = pd.DataFrame({
        "s": [0, 0, 1, 2],
        "d": [1, 2, 3, 3],   # diamond 0->{1,2}->3
        "type": ["R"] * 4,
    })
    edges = pd.concat([edges, pd.DataFrame({"s": [0], "d": [1], "type": ["R"]})])  # parallel 0->1
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    q = "MATCH (a)-[*]->(b) RETURN a.id AS ai, b.id AS bi"
    rpd = g.gfql(q, engine="pandas")._nodes
    rpl = g.gfql(q, engine="polars")._nodes.to_pandas()
    # 0->3 has three distinct edge sequences (two via the parallel 0->1, one via 2)
    assert sorted(rpl[(rpl.ai == 0) & (rpl.bi == 3)].bi.tolist()) == [3, 3, 3]
    key = ["ai", "bi"]
    pd.testing.assert_frame_equal(
        rpd.sort_values(key).reset_index(drop=True),
        rpl.sort_values(key).reset_index(drop=True),
        check_dtype=False,
    )


def test_polars_unbounded_varlen_cycle_pandas_serves_polars_declines():
    """A cycle reachable from the seed no longer means infinitely many TRAILS:
    each relationship binds once per path (#1903), so pandas now SERVES the
    unbounded walk on a 3-cycle -- 3 trails per seed (e.g. from 0: e0; e0e1;
    e0e1e2), 9 total. polars' node-frontier depth probe cannot see trail
    exhaustion yet, so it still raises the terminating-segments error -- the
    pinned #1903 residual (parity-or-error, never a different number)."""
    from graphistry.compute.exceptions import GFQLValidationError

    nodes = pd.DataFrame({"id": [0, 1, 2]})
    edges = pd.DataFrame({"s": [0, 1, 2], "d": [1, 2, 0], "type": ["R"] * 3})  # 3-cycle
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    q = "MATCH (a)-[*]->(b) RETURN count(*) AS c"
    served = g.gfql(q, engine="pandas")._nodes
    assert int(served["c"].iloc[0]) == 9  # hand-computed trail oracle
    with pytest.raises(GFQLValidationError) as exc:
        g.gfql(q, engine="polars")
    assert (
        "Cypher multi-alias row bindings currently require terminating "
        "variable-length segments"
    ) in str(exc.value)


def test_polars_unbounded_varlen_cycle_bound_is_the_reachable_set_not_the_graph():
    """The exhaustion probe bounds itself by the REACHABLE node count, not the graph's.

    Both directions of that bound are failure modes, so pin both:
      * too TIGHT and a long acyclic walk is mistaken for a cycle (false E108),
      * too LOOSE and a reachable cycle is never detected (wrong answer, or a hang).
    The chain is deliberately longer than the cyclic component so a bound derived from
    the cycle's own size would cut the acyclic walk short.
    """
    from graphistry.compute.exceptions import GFQLValidationError

    # 0 -> 1 -> ... -> 60, acyclic, walk length 60.
    chain_edges = pd.DataFrame({"s": list(range(60)), "d": list(range(1, 61))})
    chain_nodes = pd.DataFrame({"id": list(range(61))})
    g_pd = graphistry.nodes(chain_nodes, "id").edges(chain_edges, "s", "d")
    g_pl = graphistry.nodes(pl.from_pandas(chain_nodes), "id").edges(
        pl.from_pandas(chain_edges), "s", "d")
    q = "MATCH (a)-[*]->(b) RETURN count(*) AS c"
    assert _to_pandas(g_pl.gfql(q, engine="polars")._nodes)["c"].tolist() == \
        _to_pandas(g_pd.gfql(q, engine="pandas")._nodes)["c"].tolist(), \
        "a long acyclic walk must exhaust, not be reported as a cycle"

    # A 2-cycle {0,1} reachable from the seed, plus 300 nodes of UNREACHABLE chain. A
    # probe bounded by the global node count would spend ~300 eager collects here; the
    # answer (E108) must be the same either way.
    cyc = pd.DataFrame({"s": [0, 1] + list(range(100, 400)),
                        "d": [1, 0] + list(range(101, 401))})
    cyc_nodes = pd.DataFrame({"id": list(range(401))})
    g_cyc = graphistry.nodes(pl.from_pandas(cyc_nodes), "id").edges(
        pl.from_pandas(cyc), "s", "d")
    with pytest.raises(GFQLValidationError):
        g_cyc.gfql(q, engine="polars")


def test_polars_unbounded_varlen_self_loop_raises():
    """A self-loop is the smallest cycle — one hop that never exhausts."""
    from graphistry.compute.exceptions import GFQLValidationError

    nodes = pd.DataFrame({"id": [0, 1]})
    edges = pd.DataFrame({"s": [0, 1], "d": [1, 1], "type": ["R", "R"]})  # 1->1 self-loop
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    with pytest.raises(GFQLValidationError):
        g.gfql("MATCH (a)-[*]->(b) RETURN count(*) AS c", engine="polars")


def test_polars_unbounded_varlen_declines_undirected_and_aliased():
    """Honest declines around the supported subset (NIE, never a silent answer)."""
    from graphistry.compute.ast import e_undirected
    from graphistry.compute.gfql.lazy.engine.polars.row_pipeline import binding_rows_polars

    g = graphistry.nodes(pl.from_pandas(NODES), "id").edges(pl.from_pandas(EDGES), "s", "d")
    # undirected unbounded: multiplicity reconstruction + backtrack-aware termination
    assert binding_rows_polars(
        g, serialize_binding_ops([n(name="a"), e_undirected(to_fixed_point=True), n(name="b")])
    ) is None
    # aliased variable-length relationship: pandas rejects it outright
    assert binding_rows_polars(
        g, serialize_binding_ops([n(name="a"), e_forward(to_fixed_point=True, name="r"), n(name="b")])
    ) is None
    # unbounded WITHOUT to_fixed_point: pandas silently truncates at a bound this
    # lowering cannot reconstruct, so decline rather than guess the depth.
    assert binding_rows_polars(
        g, serialize_binding_ops([n(name="a"), e_forward(hops=None, min_hops=2), n(name="b")])
    ) is None


@pytest.mark.parametrize("min_hops", [0, 1, 2, 3])
def test_polars_unbounded_varlen_gate_admits_min_hops_le_1_only(min_hops):
    """Either side of the min_hops boundary on the UNBOUNDED DIRECTED arm.

    This is the Cypher-reachable shape: `-[*k..]->` lowers to
    ``{hops: None, min_hops: k, to_fixed_point: True, direction: forward}``. The sibling
    decline test above uses ``to_fixed_point=False``, which Cypher never emits — that is
    exactly why it missed this. For k >= 2 pandas' step_pairs come from the var-length
    ``edge_op.execute`` hop, which empties/prunes by min_hops against a dedup-by-node
    eccentricity; the raw-edge reconstruction here does not, so serving k >= 2 diverges
    SILENTLY (see the value test below).
    """
    from graphistry.compute.gfql.lazy.engine.polars.row_pipeline import binding_rows_polars

    g = graphistry.nodes(pl.from_pandas(NODES), "id").edges(pl.from_pandas(EDGES), "s", "d")
    out = binding_rows_polars(g, serialize_binding_ops([
        n(name="a"), e_forward(hops=None, min_hops=min_hops, to_fixed_point=True), n(name="b"),
    ]))
    if min_hops <= 1:
        assert out is not None, f"min_hops={min_hops} is a supported shape and must be served"
    else:
        assert out is None, f"min_hops={min_hops} must DECLINE, not answer"


# 7 nodes, strictly increasing edges (acyclic, so the fixed point terminates and neither
# engine errors), with repeated edges so multiplicity — not just reachability — is under
# test. Serving `-[*k..]->` for k >= 2 returns counts of 30/41/6 here against pandas'
# 0/24/0; the whole point is that both engines answer, so only a value check catches it.
_MINHOP_NODES = pd.DataFrame({"id": list(range(7))})
_MINHOP_EDGES = pd.DataFrame(
    [(0, 3), (1, 2), (4, 6), (3, 5), (5, 6), (1, 2), (3, 5), (0, 6),
     (5, 6), (3, 4), (0, 4), (0, 4), (4, 5), (0, 3), (0, 3)],
    columns=["s", "d"],
)


@pytest.mark.parametrize("query", [
    "MATCH (a)-[*]->(b) RETURN count(*) AS c",
    "MATCH (a)-[*0..]->(b) RETURN count(*) AS c",
    "MATCH (a)-[*1..]->(b) RETURN count(*) AS c",
    "MATCH (a)-[*2..]->(b) RETURN count(*) AS c",
    "MATCH (a {id: 0})-[*2..]->(b) RETURN count(*) AS c",
    "MATCH (a)-[*3..]->(b) RETURN count(*) AS c",
    "MATCH (a)-[*4..]->(b) RETURN count(*) AS c",
])
def test_cypher_unbounded_varlen_min_hops_matches_pandas_or_declines(query):
    """End-to-end through Cypher, where the divergence is actually reachable.

    ``RETURN count(*)`` lowers to a pure-CALL chain (no ASTNode/ASTEdge), so
    ``_is_native_multihop`` in ``_chain_traversal_polars`` never runs and the ``rows`` gate
    is the ONLY gate — a decline there is the only thing standing between a user and a
    wrong count. Contract: polars either matches the pandas oracle or raises; never a
    different number.
    """
    g_pd = graphistry.nodes(_MINHOP_NODES, "id").edges(_MINHOP_EDGES, "s", "d")
    g_pl = graphistry.nodes(pl.from_pandas(_MINHOP_NODES), "id").edges(
        pl.from_pandas(_MINHOP_EDGES), "s", "d")
    expected = _to_pandas(g_pd.gfql(query, engine="pandas")._nodes)["c"].tolist()
    try:
        got = _to_pandas(g_pl.gfql(query, engine="polars")._nodes)["c"].tolist()
    except NotImplementedError:
        return  # an honest decline is allowed; a different answer is not
    assert got == expected, f"polars diverged from the pandas oracle on {query!r}"


@pytest.mark.parametrize("min_hops,max_hops", [(0, 1), (0, 2), (1, 2), (1, 3), (2, 3),
                                               (3, 4), (3, 5), (4, 5)])
def test_polars_bounded_varlen_with_to_fixed_point_declines(min_hops, max_hops):
    """`to_fixed_point=True` COMBINED WITH an explicit bound must DECLINE, as on master.

    Master declined on `bool(op.to_fixed_point)` alone. #1781 restructured the gate to key
    on the RESOLVED MAX, which incidentally let bounded+fixed-point through to the bounded
    arm — and that arm is silently wrong there for min_hops >= 3, the same reconstruction
    gap as the unbounded case: `-[*3..5]->` with the flag set returns 30 rows against
    pandas' 0. Declining restores master's behaviour exactly, so it cannot regress anything.

    An earlier version of this test asserted the OPPOSITE (that the shape is served) and
    checked values by comparing flagged-vs-unflagged WITHIN each engine, with the
    parametrization stopping at min_hops=2. It was structurally incapable of catching the
    divergence: within-engine comparison never consults the pandas oracle, and min_hops<=2
    happens to agree on this fixture. Hence the range now runs past 3 and the assertion is
    about the gate, not about values.
    """
    from graphistry.compute.gfql.lazy.engine.polars.row_pipeline import binding_rows_polars

    ops = [n(name="a"),
           e_forward(min_hops=min_hops, max_hops=max_hops, to_fixed_point=True),
           n(name="b")]
    g_pl = graphistry.nodes(pl.from_pandas(NODES), "id").edges(pl.from_pandas(EDGES), "s", "d")
    assert binding_rows_polars(g_pl, serialize_binding_ops(ops)) is None, \
        "bounded var-length carrying to_fixed_point must DECLINE, not answer"


def test_bounded_varlen_with_to_fixed_point_never_answers_differently_than_pandas():
    """The value side of the gate above, on the graph where it actually diverged.

    Contract: polars either matches the pandas oracle or raises. `min_hops >= 3` is where
    the bounded reconstruction and pandas' hop-window pruning part company, so these are
    the shapes an over-permissive gate returns wrong counts for (30 vs 0, 6 vs 0, 24 vs 0).

    Compares ROW COUNTS, not frames: a bare `rows()` call with no trailing projection emits
    engine-specific scaffolding columns (pandas keeps `id`, `a__a_join__`, `a.a`, ...;
    polars emits only the alias columns) on every shape, including a plain fixed 1-hop.
    That is pre-existing and unrelated; the row count is the binding multiplicity, which is
    exactly what diverges here and is engine-neutral.
    """
    g_pd = graphistry.nodes(_MINHOP_NODES, "id").edges(_MINHOP_EDGES, "s", "d")
    g_pl = graphistry.nodes(pl.from_pandas(_MINHOP_NODES), "id").edges(
        pl.from_pandas(_MINHOP_EDGES), "s", "d")
    for min_hops, max_hops in [(3, 4), (3, 5), (4, 5), (2, 3), (1, 3), (0, 2)]:
        ops = [n(name="a"),
               e_forward(min_hops=min_hops, max_hops=max_hops, to_fixed_point=True),
               n(name="b")]
        call = [rows(binding_ops=serialize_binding_ops(ops))]
        expected = len(_to_pandas(g_pd.gfql(call, engine="pandas")._nodes))
        try:
            got = len(_to_pandas(g_pl.gfql(call, engine="polars")._nodes))
        except NotImplementedError:
            continue  # an honest decline is allowed; a different answer is not
        assert got == expected, \
            f"polars diverged from the pandas oracle on min={min_hops} max={max_hops} " \
            f"to_fixed_point=True: {got} rows vs {expected}"


def test_polars_unbounded_varlen_no_matching_edges_keeps_zero_hop_rows():
    """No edge matches the type at all: the fixed point has depth 0, so only the
    zero-hop rows survive (min_hops == 0) or the table is empty (min_hops >= 1)."""
    from graphistry.compute.gfql.lazy.engine.polars.row_pipeline import binding_rows_polars

    g = graphistry.nodes(pl.from_pandas(NODES), "id").edges(pl.from_pandas(EDGES), "s", "d")
    zero = binding_rows_polars(
        g,
        serialize_binding_ops([
            n(name="a"), e_forward({"type": "NOPE"}, min_hops=0, to_fixed_point=True), n(name="b"),
        ]),
    )
    assert zero is not None and zero._nodes.height == len(NODES)
    one = binding_rows_polars(
        g,
        serialize_binding_ops([
            n(name="a"), e_forward({"type": "NOPE"}, min_hops=1, to_fixed_point=True), n(name="b"),
        ]),
    )
    assert one is not None and one._nodes.height == 0

@pytest.mark.parametrize("streaming,expected", [(False, "in-memory"), (True, "streaming")])
def test_row_finish_collect_selects_in_memory_and_honors_streaming(monkeypatch, streaming, expected):
    skip_unless_collect_engine_names()
    import polars as pl
    from graphistry.compute.gfql import lazy

    monkeypatch.setattr(lazy, "_polars_major_minor", lambda: (2, 0))
    seen = []
    original = pl.LazyFrame.collect

    def spy(self, *args, **kwargs):
        seen.append(kwargs.get("engine", "<polars-default>"))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(pl.LazyFrame, "collect", spy)
    try:
        lazy.set_cpu_streaming(streaming)
        out = BASE.gfql("MATCH (a)-[e]->(b) RETURN a.id AS src, b.id AS dst", engine="polars")
        assert len(out._nodes) > 0
        assert expected in seen, seen
        if streaming:
            assert "in-memory" not in seen, seen
    finally:
        lazy.set_cpu_streaming(None)


@pytest.mark.parametrize("streaming,expected", [(False, "in-memory"), (True, "streaming")])
def test_chain_collect_all_selects_in_memory_and_honors_streaming(monkeypatch, streaming, expected):
    skip_unless_collect_engine_names()
    import polars as pl
    from graphistry.compute.gfql import lazy

    monkeypatch.setattr(lazy, "_polars_major_minor", lambda: (2, 0))
    seen = []
    original = pl.collect_all

    def spy(frames, *args, **kwargs):
        seen.append(kwargs.get("engine", "<polars-default>"))
        return original(frames, *args, **kwargs)

    monkeypatch.setattr(pl, "collect_all", spy)
    try:
        lazy.set_cpu_streaming(streaming)
        out = BASE.gfql("MATCH (a)-[*1..2]->(b) RETURN b.id AS id", engine="polars")
        assert len(out._nodes) > 0
        assert expected in seen, seen
        if streaming:
            assert set(seen) == {"streaming"}, seen
    finally:
        lazy.set_cpu_streaming(None)


@pytest.mark.parametrize("streaming,expected", [(False, "in-memory"), (True, "streaming")])
def test_variable_length_collect_uses_typed_policy_site(monkeypatch, streaming, expected):
    from graphistry.compute.gfql import lazy

    monkeypatch.setattr(lazy, "_polars_major_minor", lambda: (2, 0))
    seen = []
    original = lazy._cpu_collect_engine

    def spy(site=lazy.CpuCollectSite.DEFAULT, engine=None):
        resolved = original(site, engine)
        seen.append((site, resolved))
        return resolved

    monkeypatch.setattr(lazy, "_cpu_collect_engine", spy)
    try:
        lazy.set_cpu_streaming(streaming)
        from graphistry.compute.ast import n as node
        from graphistry.compute.gfql.lazy.engine.polars.row_pipeline import binding_rows_polars

        pandas_graph = _reply_chain_graph()
        graph = graphistry.nodes(pl.from_pandas(pandas_graph._nodes), pandas_graph._node).edges(
            pl.from_pandas(pandas_graph._edges), pandas_graph._source, pandas_graph._destination
        )
        bindings = binding_rows_polars(
            graph,
            serialize_binding_ops([
                node(name="message"),
                e_forward({"type": "REPLY_OF"}, min_hops=0, to_fixed_point=True),
                node(name="ancestor"),
            ]),
        )
        assert bindings is not None and len(bindings._nodes) > 0
        variable_sites = [engine for site, engine in seen if site == lazy.CpuCollectSite.VARIABLE_LENGTH]
        assert variable_sites and set(variable_sites) == {expected}, seen
    finally:
        lazy.set_cpu_streaming(None)


def test_cartesian_row_binding_keeps_polars_default_engine(monkeypatch):
    import polars as pl
    from graphistry.compute.gfql.lazy import set_cpu_streaming

    seen = []
    original = pl.LazyFrame.collect

    def spy(self, *args, **kwargs):
        seen.append(kwargs.get("engine", "<polars-default>"))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(pl.LazyFrame, "collect", spy)
    try:
        set_cpu_streaming(False)
        out = BASE.gfql("MATCH (a), (b), (c) RETURN a.id AS ai, b.id AS bi, c.id AS ci", engine="polars")
        assert len(out._nodes) == len(NODES) ** 3
        assert seen and set(seen) == {"<polars-default>"}, seen
    finally:
        set_cpu_streaming(None)


PRED_NODES = pd.DataFrame({"id": [0, 1, 2, 3], "kind": ["a", "b", "c", "d"]})
PRED_EDGES = pd.DataFrame({
    "s": [0, 1, 1, 1, 1, 2],
    "d": [1, 2, 2, 2, 2, 3],
    "k": [10, 10, 11, 10, None, 10],
    "date": [datetime.date(2020, 1, 1)] * 6,
    "x": [-1, 0, 0, 5, 0, 1],
})
PRED_BASE = graphistry.nodes(PRED_NODES, "id").edges(PRED_EDGES, "s", "d")


def _records(frame):
    if "polars" in type(frame).__module__:
        return frame.to_dicts()
    return frame.to_dict(orient="records")


@pytest.mark.parametrize("direction,arrow", [
    ("forward", ("-", "->")),
    ("reverse", ("<-", "-")),
    ("undirected", ("-", "-")),
])
@pytest.mark.parametrize("graph_kind", ["eager", "lazy"])
def test_relationship_predicate_join_pushdown_parity(direction, arrow, graph_kind):
    graph = PRED_BASE
    if graph_kind == "lazy":
        graph = graphistry.nodes(pl.from_pandas(PRED_NODES), "id").edges(
                pl.from_pandas(PRED_EDGES).lazy(), "s", "d")
    left, right = arrow
    query = (
        f"MATCH (a){left}[r1]{right}(n){left}[r2]{right}(b) "
        "WHERE (r1.k = r2.k) AND (r1.date = r2.date) AND (r1.x < r2.x) "
        "WITH b.id AS bid, count(DISTINCT r1.k) AS cnt "
        "RETURN bid, cnt ORDER BY bid, cnt"
    )
    expected = graph.gfql(query, engine="pandas")._nodes
    actual = graph.gfql(query, engine="polars")._nodes
    assert _records(actual) == _records(expected)


def test_three_hop_relationship_keys_preserve_right_payload():
    query = (
        "MATCH (a)-[r1]->(n)-[r2]->(m)-[r3]->(b) "
        "WHERE (r1.k = r2.k) AND (r2.k = r3.k) AND (r2.date = r3.date) "
        "AND (r1.x < r2.x) AND (r2.x < r3.x) "
        "WITH b.id AS bid, r2.k AS middle_key, count(DISTINCT r1.k) AS cnt "
        "RETURN bid, middle_key, cnt ORDER BY bid, middle_key, cnt"
    )
    expected = PRED_BASE.gfql(query, engine="pandas")._nodes
    actual = PRED_BASE.gfql(query, engine="polars")._nodes
    assert _records(actual) == _records(expected)
    assert [row["middle_key"] for row in _records(actual)] == [10]


def test_cross_edge_null_and_oracle_filter_parity():
    query = (
        "MATCH (a)-[r1]->(n)-[r2]->(b) "
        "WHERE ((r1.k = r2.k) OR (r1.x < r2.x)) "
        "WITH b.id AS bid, count(*) AS cnt RETURN bid, cnt ORDER BY bid, cnt"
    )
    expected = PRED_BASE.gfql(query, engine="pandas")._nodes
    actual = PRED_BASE.gfql(query, engine="polars")._nodes
    assert _records(actual) == _records(expected)


def test_cross_dtype_relationship_equality_uses_oracle_filter():
    nodes = pl.DataFrame({"id": [0, 1, 2]})
    edges = pl.DataFrame({
        "s": [0, 1], "d": [1, 2],
        "k": pl.Series([10, 10], dtype=pl.Int64),
        "kf": pl.Series([10.0, 10.0], dtype=pl.Float64),
    })
    graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    query = (
        "MATCH (a)-[r1]->(n)-[r2]->(b) WHERE (r1.k = r2.kf) "
        "WITH b.id AS bid, count(*) AS cnt RETURN bid, cnt ORDER BY bid"
    )
    expected = graph.gfql(query, engine="pandas")._nodes
    actual = graph.gfql(query, engine="polars")._nodes
    assert _records(actual) == _records(expected)


def test_reversed_and_duplicate_relationship_keys_parity():
    reversed_query = (
        "MATCH (a)-[r1]->(n)-[r2]->(b) WHERE (r2.k = r1.k) "
        "WITH b.id AS bid, count(*) AS cnt RETURN bid, cnt ORDER BY bid, cnt"
    )
    duplicate_query = (
        "MATCH (a)-[r1]->(n)-[r2]->(b) "
        "WHERE (r1.k = r2.k) AND (r1.k2 = r2.k) "
        "WITH b.id AS bid, count(DISTINCT r1.k) AS cnt RETURN bid, cnt ORDER BY bid, cnt"
    )
    nodes = pd.DataFrame({"id": [0, 1, 2], "kind": ["a", "b", "c"]})
    edges = pd.DataFrame({
        "s": [0, 1, 1, 1],
        "d": [1, 2, 2, 2],
        "k": [10, 10, 10, 11],
        "k2": [7, 7, 8, 7],
    })
    graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    for query in (reversed_query, duplicate_query):
        expected = graph.gfql(query, engine="pandas")._nodes
        actual = graph.gfql(query, engine="polars")._nodes
        assert _records(actual) == _records(expected)


def test_node_edge_predicate_is_not_join_hint():
    from graphistry.compute.ast import ASTCall
    from graphistry.compute.gfql.cypher.api import cypher_to_gfql

    for predicate in ("(a.id = r2.k)", "(a.id < r2.x)"):
        query = (
            f"MATCH (a)-[r1]->(n)-[r2]->(b) WHERE {predicate} "
            "WITH b.id AS bid, count(*) AS cnt RETURN bid, cnt"
        )
        compiled = cypher_to_gfql(query)
        rows_op = next(op for op in compiled.chain if isinstance(op, ASTCall) and op.function == "rows")
        assert "edge_join_predicates" not in rows_op.params


@pytest.mark.parametrize("query", [
    "MATCH (a)-[r1]->(n)-[r2]->(b) WHERE r1.k = r2.k RETURN r1.k AS x, r2.k AS y",
    "MATCH (a)-[r1]->(n)-[r2]->(b) WHERE r2.k = r1.k RETURN r1.k AS x, r2.k AS y",
])
def test_cross_edge_join_preserves_right_float_sign(query):
    pytest.importorskip("cudf_polars")
    nodes = pl.DataFrame({"id": [0, 1, 2]})
    edges = pl.DataFrame({
        "s": [0, 1], "d": [1, 2],
        "k": pl.Series([0.0, -0.0], dtype=pl.Float64),
    })
    graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    pushed = graph.gfql(query, engine="polars-gpu")._nodes
    rows = pushed.to_dicts()
    assert len(rows) == 1
    assert math.copysign(1.0, rows[0]["x"]) == 1.0
    assert math.copysign(1.0, rows[0]["y"]) == -1.0


def _signed_zero_graph(dtype: type) -> Any:
    nodes = pl.DataFrame({"id": [0, 1, 2]})
    edges = pl.DataFrame({
        "s": [0, 1], "d": [1, 2],
        "k": pl.Series([0.0, -0.0], dtype=dtype),
    })
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


def _float_signs(frame: Any) -> List[Tuple[float, float]]:
    return [
        (math.copysign(1.0, row["x"]), math.copysign(1.0, row["y"]))
        for row in frame.to_dicts()
    ]


def _spy_polars_joins_and_binding_state(monkeypatch: Any) -> Tuple[List[Tuple[Any, Any]], List[List[str]]]:
    """Record every polars join's key lists and each binding frame's columns at finish."""
    from graphistry.compute.gfql.lazy.engine.polars import row_pipeline

    joins: List[Tuple[Any, Any]] = []
    states: List[List[str]] = []
    original_lazy_join = pl.LazyFrame.join
    original_frame_join = pl.DataFrame.join
    original_finisher = row_pipeline._finish_binding_rows_polars

    def capture_lazy_join(self, *args, **kwargs):
        result = original_lazy_join(self, *args, **kwargs)
        joins.append((kwargs.get("left_on"), kwargs.get("right_on")))
        return result

    def capture_frame_join(self, *args, **kwargs):
        result = original_frame_join(self, *args, **kwargs)
        joins.append((kwargs.get("left_on"), kwargs.get("right_on")))
        return result

    def capture_finisher(*args, **kwargs):
        states.append(list(args[2].collect_schema().names()))
        return original_finisher(*args, **kwargs)

    monkeypatch.setattr(pl.LazyFrame, "join", capture_lazy_join)
    monkeypatch.setattr(pl.DataFrame, "join", capture_frame_join)
    monkeypatch.setattr(row_pipeline, "_finish_binding_rows_polars", capture_finisher)
    return joins, states


@pytest.mark.parametrize("dtype", [pl.Float32, pl.Float64])
@pytest.mark.parametrize("query", [
    "MATCH (a)-[r1]->(n)-[r2]->(b) WHERE r1.k = r2.k RETURN r1.k AS x, r2.k AS y",
    "MATCH (a)-[r1]->(n)-[r2]->(b) WHERE r2.k = r1.k RETURN r1.k AS x, r2.k AS y",
])
@pytest.mark.route_engaged("edge-where-pushdown")
def test_cpu_edge_join_runtime_keys_and_rhs_sign(dtype, query, monkeypatch):
    from graphistry.compute.gfql.cypher.api import cypher_to_gfql

    graph = _signed_zero_graph(dtype)
    compiled = cypher_to_gfql(query)
    rows_op = next(
        op for op in compiled.chain
        if isinstance(op, object) and getattr(op, "function", None) == "rows"
    )
    hints = rows_op.params["edge_join_predicates"]
    assert set(hints) == {"r1|r2"}
    assert [spec["kind"] for spec in hints["r1|r2"]] == ["equi"]

    joins, states = _spy_polars_joins_and_binding_state(monkeypatch)
    result = graph.gfql(query, engine="polars")._nodes
    assert result.columns == ["x", "y"]
    assert _float_signs(result) == [(1.0, -1.0)]
    composite_keys = [
        (left, right)
        for left, right in joins
        if isinstance(left, list) and isinstance(right, list)
        and any("r1.k" == str(value) for value in left + right)
    ]
    assert composite_keys == [
        (["__current__", "r1.k"], ["__from__", "r2.k"]),
    ], joins
    assert states
    assert not any("__gfql_rhs_key__" in name for state_names in states for name in state_names)


def test_cpu_edge_join_disabled_route_has_separate_rhs_parity(monkeypatch):
    from graphistry.compute.gfql.cypher.api import cypher_to_gfql
    from graphistry.tests.compute.gfql.routes.switch import routes_off

    graph = _signed_zero_graph(pl.Float64)
    query = "MATCH (a)-[r1]->(n)-[r2]->(b) WHERE r1.k = r2.k RETURN r1.k AS x, r2.k AS y"
    with routes_off(["edge-where-pushdown"]):
        disabled = cypher_to_gfql(query)
    disabled_rows = next(
        op for op in disabled.chain
        if isinstance(op, object) and getattr(op, "function", None) == "rows"
    )
    assert "edge_join_predicates" not in disabled_rows.params
    joins, states = _spy_polars_joins_and_binding_state(monkeypatch)
    disabled_result = graph.gfql(disabled, engine="polars")._nodes
    composite_keys = [
        (left, right)
        for left, right in joins
        if isinstance(left, list) and isinstance(right, list)
        and any("r1.k" == str(value) for value in left + right)
    ]
    assert composite_keys == [], joins
    assert states
    assert not any("__gfql_rhs_key__" in name for state_names in states for name in state_names)
    assert disabled_result.columns == ["x", "y"]
    assert _float_signs(disabled_result) == [(1.0, -1.0)]


_BINDING_HEAD = ["a", "r1.eid", "r1.k", "r1.j", "r1.payload", "n", "__current__"]


@pytest.mark.parametrize("stored_order", [["+0", "-0"], ["-0", "+0"]])
@pytest.mark.parametrize("where, binding_tail", [
    # Binding column order of the published f99ce485c: surviving columns keep
    # their order, then the restored right-hand keys follow in predicate order.
    ("r1.k = r2.k", ["r2.eid", "r2.j", "r2.payload", "r2.k", "b"]),
    ("r2.k = r1.k", ["r2.eid", "r2.j", "r2.payload", "r2.k", "b"]),
    ("r1.k = r2.k AND r1.j = r2.j", ["r2.eid", "r2.payload", "r2.k", "r2.j", "b"]),
    ("r2.j = r1.j AND r2.k = r1.k", ["r2.eid", "r2.payload", "r2.j", "r2.k", "b"]),
])
@pytest.mark.route_engaged("edge-where-pushdown")
def test_cpu_edge_join_binding_schema_keeps_survivor_order_then_restored_keys(
    stored_order, where, binding_tail, monkeypatch
):
    from graphistry.compute.gfql.cypher.api import cypher_to_gfql
    from graphistry.tests.compute.gfql.routes.switch import routes_off

    k1, k2 = (0.0, -0.0) if stored_order == ["+0", "-0"] else (-0.0, 0.0)
    graph = graphistry.nodes(pl.DataFrame({"id": [0, 1, 2, 3]}), "id").edges(
        pl.DataFrame({
            "s": [0, 1, 0, 1, 1],
            "d": [1, 2, 1, 2, 2],
            "eid": [10, 11, 12, 13, 14],
            "k": pl.Series([k1, k2, k2, k1, k2], dtype=pl.Float64),
            "j": pl.Series([1.0] * 5, dtype=pl.Float64),
            "payload": ["a", "b", "c", "d", "e"],
        }),
        "s", "d", edge="eid",
    )
    query = (
        f"MATCH (a)-[r1]->(n)-[r2]->(b) WHERE {where} "
        "RETURN r1.eid AS eid1, r1.k AS k1, r2.eid AS eid2, r2.k AS k2, r2.payload AS payload"
    )
    with routes_off(["edge-where-pushdown"]):
        disabled = cypher_to_gfql(query)
    with monkeypatch.context() as scoped:
        _, disabled_states = _spy_polars_joins_and_binding_state(scoped)
        disabled_result = graph.gfql(disabled, engine="polars")._nodes
    disabled_binding = ["a", "r1.eid", "r1.k", "r1.j", "r1.payload", "n", "__current__",
                        "r2.eid", "r2.k", "r2.j", "r2.payload", "b"]
    assert disabled_states == [disabled_binding]

    with monkeypatch.context() as scoped:
        _, states = _spy_polars_joins_and_binding_state(scoped)
        pushed_result = graph.gfql(query, engine="polars")._nodes
    assert states == [_BINDING_HEAD + binding_tail]
    assert not any("__gfql_rhs_key__" in name for names in states for name in names)

    def signed(frame: Any) -> List[Tuple[Any, ...]]:
        return sorted(
            (r["eid1"], r["eid2"], r["payload"], math.copysign(1.0, r["k1"]), math.copysign(1.0, r["k2"]))
            for r in frame.to_dicts()
        )

    assert pushed_result.columns == disabled_result.columns
    assert signed(pushed_result) == signed(disabled_result)
    assert len(pushed_result) >= 4


@pytest.mark.parametrize("stored_order", [
    ["+0", "-0"],
    ["-0", "+0"],
])
def test_cpu_edge_join_two_keys_preserve_prior_column_order_and_parallel_edges(stored_order):
    k1, k2 = (0.0, -0.0) if stored_order == ["+0", "-0"] else (-0.0, 0.0)
    nodes = pl.DataFrame({"id": [0, 1, 2, 3]})
    edges = pl.DataFrame({
        "s": [0, 1, 0, 1, 1, 1],
        "d": [1, 2, 1, 2, 2, 2],
        "eid": [10, 11, 12, 13, 14, 15],
        "k": pl.Series([k1, k1, k2, k1, k2, k2], dtype=pl.Float64),
        "j": pl.Series([1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=pl.Float64),
        "payload": ["first", "first", "parallel", "parallel", "parallel", "parallel"],
    })
    graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d", edge="eid")
    query = (
        "MATCH (a)-[r1]->(n)-[r2]->(b) "
        "WHERE r1.k = r2.k AND r1.j = r2.j "
        "RETURN a.id AS a, r1.eid AS eid1, r1.k AS k1, r1.j AS j1, "
        "n.id AS n, r2.eid AS eid2, r2.k AS k2, r2.j AS j2, b.id AS b, "
        "r1.payload AS payload"
    )
    result = graph.gfql(query, engine="polars")._nodes
    assert result.columns == [
        "a", "eid1", "k1", "j1", "n", "eid2", "k2", "j2", "b", "payload",
    ]
    rows = result.to_dicts()
    assert len(rows) == 8
    assert {(row["eid1"], row["eid2"], row["payload"]) for row in rows} == {
        (10, 11, "first"), (10, 13, "first"),
        (10, 14, "first"), (10, 15, "first"),
        (12, 11, "parallel"), (12, 13, "parallel"),
        (12, 14, "parallel"), (12, 15, "parallel"),
    }
    for row in rows:
        assert row["k1"] == row["k2"]
        assert row["j1"] == row["j2"] == 1.0


def test_cpu_edge_join_float_keys_respect_null_and_nan():
    nodes = pl.DataFrame({"id": [0, 1, 2]})
    edges = pl.DataFrame({
        "s": [0, 1], "d": [1, 2],
        "k": pl.Series([float("nan"), float("nan")], dtype=pl.Float64),
    })
    graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    query = "MATCH (a)-[r1]->(n)-[r2]->(b) WHERE r1.k = r2.k RETURN r1.k AS x, r2.k AS y"
    assert graph.gfql(query, engine="polars")._nodes.height == 0

    nullable_edges = pl.DataFrame({
        "s": [0, 1], "d": [1, 2],
        "k": pl.Series([None, 1.0], dtype=pl.Float64),
    })
    nullable_graph = graphistry.nodes(nodes, "id").edges(nullable_edges, "s", "d")
    assert nullable_graph.gfql(query, engine="polars")._nodes.height == 0


def test_signed_zero_oracles_distinguish_bit_patterns():
    graph = _signed_zero_graph(pl.Float64)
    query = "MATCH ()-[r]->() RETURN r.k AS k"
    for engine in ("pandas", "polars"):
        result = _to_pandas(graph.gfql(query, engine=engine)._nodes).to_dict(orient="records")
        assert len(result) == 2
        signs = [math.copysign(1.0, row["k"]) for row in result]
        assert signs == [1.0, -1.0]
    assert (0.0).hex() != (-0.0).hex()


# #2865: a pattern that carries no column must still give one binding row per match. Polars 1.x frames
# without columns have no height, so a count over them returned 1, also with no match at all.
def _uncarried_graph(engine: str, edges: str) -> Any:
    ends: Tuple[List[int], List[int]] = ([], []) if edges == "none" else ([0, 1, 2, 3], [1, 2, 3, 4])
    frame = pd.DataFrame({"s": pd.Series(ends[0], dtype="int64"), "d": pd.Series(ends[1], dtype="int64")})
    if edges == "with-columns":
        frame = frame.assign(w=[1, 1, 1, 1], type=["F", "F", "F", "F"])
    nodes = pd.DataFrame({"id": [0, 1, 2, 3, 4]})
    if engine == "polars":
        return graphistry.nodes(pl.from_pandas(nodes), "id").edges(pl.from_pandas(frame), "s", "d")
    return graphistry.nodes(nodes, "id").edges(frame, "s", "d")


def _result_rows(graph: Any, query: str, engine: str) -> List[Tuple[Any, ...]]:
    table = _to_pandas(graph.gfql(query, engine=engine)._nodes)
    return [tuple(None if pd.isna(v) else int(v) for v in row) for row in table.itertuples(index=False, name=None)]


# tail -> rows expected for n matches
ROW_COUNT_TAILS = {
    "RETURN count(*) AS c": lambda n: [(n,)],
    "RETURN count(1) AS c": lambda n: [(n,)],
    "WITH 1 AS k, count(*) AS c RETURN k, c": lambda n: [(1, n)] if n else [],
    "WITH null AS k, count(*) AS c RETURN k, c": lambda n: [(None, n)] if n else [],
    "WITH count(*) AS c RETURN c": lambda n: [(n,)],
    "RETURN 1 AS v": lambda n: [(1,)] * n,
    "RETURN DISTINCT 1 AS v": lambda n: [(1,)] if n else [],
    "RETURN 1 AS v LIMIT 2": lambda n: [(1,)] * min(n, 2),
    "RETURN 1 AS v SKIP 1": lambda n: [(1,)] * max(n - 1, 0),
}


@pytest.mark.parametrize("tail", list(ROW_COUNT_TAILS))
@pytest.mark.parametrize(
    "head,edges,matches",
    [
        ("MATCH ()-[r]->()", "endpoints", 4),
        ("MATCH ()-[r]->()", "with-columns", 4),
        ("MATCH ()-[r]->()", "none", 0),
        ("MATCH (a)-[r]->(b)", "endpoints", 4),
        ("MATCH (a)-[r]->(b)", "with-columns", 4),
        ("MATCH (n)", "endpoints", 5),
    ],
)
def test_pattern_with_no_carried_column_keeps_one_row_per_match(
    head: str, edges: str, matches: int, tail: str
) -> None:
    query = f"{head} {tail}"
    expected = ROW_COUNT_TAILS[tail](matches)

    assert _result_rows(_uncarried_graph("pandas", edges), query, "pandas") == expected
    assert _result_rows(_uncarried_graph("polars", edges), query, "polars") == expected


def test_indexed_pattern_with_no_carried_column_keeps_one_row_per_match() -> None:
    graph = _uncarried_graph("polars", "endpoints").gfql_index_all(engine="polars")

    assert _result_rows(graph, "MATCH ()-[r]->() RETURN count(*) AS c", "polars") == [(4,)]


def test_raw_binding_rows_with_nothing_carried_expose_no_helper_column() -> None:
    bindings = serialize_binding_ops([n(), e_forward(), n()])
    graph = _uncarried_graph("polars", "endpoints")

    assert graph.gfql([rows(binding_ops=bindings)], engine="polars")._nodes.columns == []
    projected = graph.gfql([rows(binding_ops=bindings), select([("v", "1")])], engine="polars")._nodes
    assert projected.columns == ["v"] and projected["v"].to_list() == [1, 1, 1, 1]


@pytest.mark.parametrize(
    "query,expected",
    [
        ("MATCH ()-[r]->() UNWIND [1] AS u RETURN u", [(1,)] * 4),
        ("MATCH ()-[r]->() WITH 1 AS k MATCH (a) RETURN k, count(a) AS c", [(1, 20)]),
    ],
    ids=["unwind", "reentry"],
)
def test_uncarried_rows_feed_the_next_stage(query: str, expected: List[Tuple[Any, ...]]) -> None:
    assert _result_rows(_uncarried_graph("pandas", "endpoints"), query, "pandas") == expected
    assert _result_rows(_uncarried_graph("polars", "endpoints"), query, "polars") == expected


# #2865 as released: two-hop and anonymous seeded counts also returned 1.
@pytest.mark.parametrize(
    "query,expected",
    [
        ("MATCH ()-[r]->()-[s]->() RETURN count(*) AS c", [(2,)]),
        ("MATCH ({id: 1})-[r]->() RETURN count(*) AS c", [(2,)]),
        ("MATCH ({id: 4})-[r]->() RETURN count(*) AS c", [(0,)]),
    ],
    ids=["two-hop", "anonymous-seeded", "anonymous-seeded-no-match"],
)
def test_two_hop_and_anonymous_seeded_counts_with_nothing_carried(query: str, expected: List[Tuple[Any, ...]]) -> None:
    edges = pd.DataFrame({"s": [1, 1, 2, 3], "d": [2, 3, 4, 4]})
    nodes = pd.DataFrame({"id": [1, 2, 3, 4]})
    pandas_graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    polars_graph = graphistry.nodes(pl.from_pandas(nodes), "id").edges(pl.from_pandas(edges), "s", "d")

    assert _result_rows(pandas_graph, query, "pandas") == expected
    assert _result_rows(polars_graph, query, "polars") == expected


@pytest.mark.parametrize(
    "query",
    [
        "MATCH (n) RETURN 1 AS __gfql_rows_height__",
        "MATCH (a)-[r]->(b) WITH a.id AS __gfql_rows_height__ RETURN __gfql_rows_height__",
    ],
    ids=["return", "with"],
)
def test_user_alias_named_like_the_helper_column_is_returned(query: str) -> None:
    graph: Any = BASE
    result = graph.gfql(query, engine="polars")._nodes

    assert result.columns == ["__gfql_rows_height__"]
    assert result.height == len(graph.gfql(query, engine="pandas")._nodes)


# The four shapes of the released defect, on endpoint-only edge tables with and without rows.
@pytest.mark.parametrize("edges,matches", [("endpoints", 4), ("none", 0)], ids=["four-edges", "no-edges"])
@pytest.mark.parametrize(
    "query,expected",
    [
        ("MATCH ()-[r]->() RETURN count(*) AS cnt", lambda n: [(n,)]),
        ("MATCH ()-[r]->() WITH null AS xv, count(*) AS cnt RETURN xv, cnt", lambda n: [(None, n)] if n else []),
        ("MATCH ()-[r]->() RETURN 1 AS one", lambda n: [(1,)] * n),
        ("MATCH ()-[r]->() WITH 1 AS k, count(*) AS cnt RETURN k, cnt", lambda n: [(1, n)] if n else []),
    ],
    ids=["count", "null-key", "literal", "literal-key"],
)
def test_released_uncarried_shapes(query: str, expected: Any, edges: str, matches: int) -> None:
    for engine in ("pandas", "polars"):
        assert _result_rows(_uncarried_graph(engine, edges), query, engine) == expected(matches), engine


@pytest.mark.parametrize(
    "query",
    [
        "MATCH (a)-[r]->(b) RETURN count(*) AS c",
        "MATCH ()-[r]->()-[s]->() RETURN count(*) AS c",
        "MATCH ({id: 1})-[r]->() RETURN count(*) AS c",
        "MATCH ()-[r]->() RETURN count(1) AS c",
        "MATCH ()-[r]->() WITH count(*) AS c RETURN c",
    ],
    ids=["named", "two-hop", "seeded", "count-one", "with-count"],
)
def test_empty_edge_table_counts_zero(query: str) -> None:
    for engine in ("pandas", "polars"):
        assert _result_rows(_uncarried_graph(engine, "none"), query, engine) == [(0,)], engine


_BINDINGS = serialize_binding_ops([n(), e_forward(), n()])
# spellings a user could write that look like the per-process helper name
_HELPER_LIKE = ["__gfql_rows_height_0__", "__gfql_rows_height__"]
_P = "MATCH ()-[r]->() "


def _fan_graph(engine: str = "polars") -> Any:
    """Node 1 has two matches, node 2 three, node 5 none."""
    ends = {"s": [1, 1, 2, 2, 2, 3] + list(range(10, 60)), "d": [2, 3, 3, 4, 5, 4] + list(range(11, 61))}
    edges, nodes = pd.DataFrame(ends), pd.DataFrame({"id": list(range(1, 62))})
    if engine == "polars":
        edges, nodes = pl.from_pandas(edges), pl.from_pandas(nodes)
    return graphistry.edges(edges, "s", "d").nodes(nodes, "id")


def _values(result: Any) -> List[Tuple[Any, ...]]:
    table = _to_pandas(result._nodes)
    return sorted(tuple(None if pd.isna(v) else int(v) for v in row) for row in table.itertuples(index=False, name=None))


def _assert_no_helper(result: Any, user_columns: Tuple[str, ...] = ()) -> None:
    for table in (result._nodes, result._edges):
        if table is not None:
            assert not [c for c in table.columns if c.startswith("__gfql_rows_height") and c not in user_columns]


# route -> (query, whether that route builds a binding table with nothing to carry)
_EXIT_ROUTES = {
    "cypher-count": (_P + "RETURN count(*) AS c", True),
    "cypher-with-stage": (_P + "WITH null AS xv, count(*) AS c RETURN xv, c", True),
    "seeded": ("MATCH ({id: 2})-[r]->() RETURN count(*) AS c", True),
    "two-hop": ("MATCH ()-[r]->()-[s]->() RETURN count(*) AS c", True),
    "union": (_P + "RETURN count(*) AS c UNION ALL " + _P + "RETURN count(*) AS c", True),
    "reentry": ("MATCH ()-[r]->()-[s]->() WITH count(*) AS c MATCH (a) RETURN c, a.id AS i", False),
    "graph-constructor": ("GRAPH g1 = GRAPH { MATCH (a)-[r]->(b) } USE g1 " + _P + "RETURN count(*) AS c", False),
}


@pytest.mark.parametrize("generic", [False, True], ids=["lazy-scan", "routes-off"])
@pytest.mark.parametrize("route", list(_EXIT_ROUTES))
def test_no_route_returns_the_helper_column(route: str, generic: bool) -> None:
    query, _ = _EXIT_ROUTES[route]
    expected = _values(_fan_graph("pandas").gfql(query, engine="pandas"))

    with routes_off(ROUTES if generic else []):
        result = _fan_graph().gfql(query, engine="polars")

    _assert_no_helper(result)
    assert _values(result) == expected


@pytest.mark.parametrize("route", list(_EXIT_ROUTES))
def test_the_counted_routes_build_the_helper_column(route: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keeps the exit tests honest: a route that stops building the column no longer proves anything about it."""
    from graphistry.compute.gfql.lazy.engine.polars import row_pipeline
    if "ROWS_HEIGHT_COL" not in vars(row_pipeline):
        pytest.skip("this tree has no row-count helper column")
    query, builds = _EXIT_ROUTES[route]
    built: List[bool] = []
    finish = row_pipeline._finish_binding_rows_polars

    def spy(*args: Any, **kwargs: Any) -> Any:
        out = finish(*args, **kwargs)
        rows_graph = out.graph
        built.append(rows_graph is not None and row_pipeline.ROWS_HEIGHT_COL in rows_graph._nodes.columns)
        return out

    monkeypatch.setattr(row_pipeline, "_finish_binding_rows_polars", spy)

    _fan_graph().gfql(query, engine="polars")

    assert any(built) is builds


@pytest.mark.route_engaged("indexed-kernel")
def test_index_served_rows_do_not_return_the_helper_column(monkeypatch: pytest.MonkeyPatch) -> None:
    from graphistry.compute.gfql.index import bindings as indexed_bindings
    served: List[bool] = []
    kernel = indexed_bindings._try_indexed_connected_bindings_state

    def spy(*args: Any, **kwargs: Any) -> Any:
        state = kernel(*args, **kwargs)
        served.append(state is not None)
        return state

    monkeypatch.setattr(indexed_bindings, "_try_indexed_connected_bindings_state", spy)
    graph = _fan_graph().gfql_index_all(engine="polars")

    result = graph.gfql("MATCH ({id: 2})-[r]->() WITH null AS xv, count(*) AS c RETURN c",
                        engine="polars", index_policy="force")

    assert served == [True]
    _assert_no_helper(result)
    assert _values(result) == [(3,)]


@pytest.mark.parametrize(
    "tail", [[], [distinct()], [limit(2)], [skip(1)]], ids=["raw", "distinct", "limit", "skip"]
)
def test_raw_rows_and_a_chained_call_do_not_return_the_helper_column(tail: List[Any]) -> None:
    result = _fan_graph().gfql([rows(binding_ops=_BINDINGS), *tail], engine="polars")
    chained = result.gfql([select([("v", "1")])], engine="polars")

    _assert_no_helper(result)
    _assert_no_helper(chained)
    assert result._nodes.columns == [] and chained._nodes.columns == ["v"]


@pytest.mark.parametrize("name", _HELPER_LIKE)
def test_a_user_node_column_spelled_like_the_helper_is_kept(name: str) -> None:
    graph = _fan_graph()
    graph = graph.nodes(graph._nodes.with_columns(pl.lit(8).alias(name)), "id")

    assert _values(graph.gfql(_P + "RETURN count(*) AS c", engine="polars")) == [(56,)]
    assert _values(graph.gfql(f"MATCH (a {{id: 5}}) RETURN a.{name} AS v", engine="polars")) == [(8,)]


@pytest.mark.parametrize("name", _HELPER_LIKE)
def test_a_user_edge_column_spelled_like_the_helper_is_returned(name: str) -> None:
    graph = _fan_graph()
    graph = graph.edges(graph._edges.with_columns(pl.lit(7).alias(name)), "s", "d")

    assert _values(graph.gfql(_P + "RETURN count(*) AS c", engine="polars")) == [(56,)]
    assert _values(graph.gfql(f"MATCH (a {{id: 5}})<-[r]-() RETURN r.{name} AS v", engine="polars")) == [(7,)]


_N, _N1 = "__gfql_rows_height_0__", "__gfql_rows_height_1__"


# Queries that write such a name themselves, on both sides of a step that replaces the table.
@pytest.mark.parametrize(
    "tail",
    [
        f"RETURN 1 AS {_N}",
        f"WITH 1 AS k RETURN k AS {_N}",
        f"WITH 1 AS k, 2 AS j RETURN k, j AS {_N}",
        f"WITH count(*) AS c RETURN c AS {_N}",
        f"RETURN count(*) AS {_N}",
        f"WITH 1 AS k RETURN k AS {_N}, k AS {_N1}",
        f"WITH 1 AS {_N} RETURN {_N} AS z",
        f"WITH DISTINCT 1 AS k RETURN k AS {_N}",
        f"WITH 1 AS k ORDER BY k LIMIT 3 RETURN k AS {_N}",
        "WITH 1 AS k RETURN count(k) AS c",
    ],
    ids=["literal", "with-literal", "second-column", "after-count", "count-as", "two-names", "read-back", "distinct",
         "ordered-limit", "count-key"],
)
def test_a_query_writing_a_helper_like_name_matches_pandas(tail: str) -> None:
    edges, nodes = pd.DataFrame({"src": [1, 2, 3, 1], "dst": [2, 3, 1, 3]}), pd.DataFrame({"id": [1, 2, 3]})
    pandas_graph = graphistry.edges(edges, "src", "dst").nodes(nodes, "id")
    polars_graph = graphistry.edges(pl.from_pandas(edges), "src", "dst").nodes(pl.from_pandas(nodes), "id")

    expected = pandas_graph.gfql(_P + tail, engine="pandas")._nodes
    actual = polars_graph.gfql(_P + tail, engine="polars")._nodes

    assert sorted(actual.columns) == sorted(expected.columns)
    assert actual.to_dicts() == expected.to_dict("records")
