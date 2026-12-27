"""Parity + guard tests for L4 single-alias predicate pushdown.

The pushdown pass peels single-alias WHERE conjuncts (and ``searchAny`` ops) off
the post-join filter into ``rows(alias_prefilters=...)``, which pre-filters each
alias frame BEFORE the binding join. This must be a pure optimization: identical
results to the un-pushed chain, on every engine and graph shape. It must also
refuse to push in the unsafe cases (shortestPath scalar bindings, OPTIONAL /
reentry-carried values, internal marker columns) where the peeled filter would be
lost or mis-evaluated.
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd
import pytest

import graphistry
import graphistry.compute.gfql.cypher.lowering as _lowering
from graphistry.compute.ast import ASTCall
from graphistry.compute.exceptions import GFQLValidationError
from graphistry.compute.gfql.cypher.api import cypher_to_gfql
from graphistry.compute.gfql.cypher.row_pushdown import (
    _flatten_and_conjuncts,
    _strip_redundant_parens,
    apply_row_prefilter_pushdown,
    carried_pre_collect_predicates,
)


def _engines() -> List[str]:
    out = ["pandas"]
    try:
        import cudf  # noqa: F401
        out.append("cudf")
    except ImportError:
        pass
    return out


ENGINES = _engines()


# --------------------------------------------------------------------------- #
# fixtures: directed / self-loop workload with nullable + textual columns
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def g():
    rng = np.random.default_rng(7)
    n = 400
    ndf = pd.DataFrame({
        "id": np.arange(n),
        "kind": rng.choice(["internal", "user", "svc", "admin"], n),
        "score": np.where(rng.random(n) < 0.15, np.nan, rng.random(n)),
        "flag": rng.random(n) < 0.3,
        "name": [f"node_{['Ember','Wire','Ash','Flux'][i % 4]}_{i}" for i in range(n)],
    })
    m = 1500
    src = rng.integers(0, n, m)
    dst = rng.integers(0, n, m)
    # inject self-loops
    src[:60] = dst[:60]
    edf = pd.DataFrame({
        "src": src,
        "dst": dst,
        "w": rng.integers(0, 8, m),
        "etype": rng.choice(["ref", "WIRE_link", "call", "owns"], m),
    })
    return graphistry.nodes(ndf, "id").edges(edf, "src", "dst")


# queries that MUST trigger a pushdown and must be result-identical pre/post
PUSHDOWN_QUERIES: List[Tuple[str, str]] = [
    ("edge_search", "MATCH (a)-[e]->(b) WHERE searchAny(e, 'WIRE') RETURN e.w AS w ORDER BY w LIMIT 5000"),
    ("node_search", "MATCH (n) WHERE searchAny(n, 'Ember') RETURN n.id AS id ORDER BY id LIMIT 5000"),
    (
        "panel",
        "MATCH (a)-[e]->(b) WHERE a.kind <> 'internal' AND NOT (a.flag = true AND a.score < 0.1) "
        "AND (a.score > 0.25 OR a.score IS NULL) AND e.w > 2 "
        "RETURN a.id AS id, a.score AS score ORDER BY id LIMIT 5000",
    ),
    (
        "undirected_edge_filter",
        "MATCH (a)-[e]-(b) WHERE e.w > 3 AND (a.score > 0.5 OR a.score IS NULL) "
        "RETURN a.id AS id ORDER BY id LIMIT 5000",
    ),
    (
        "combined",
        "MATCH (n) WHERE n.kind <> 'internal' AND (n.score > 0.25 OR n.score IS NULL) "
        "AND EXISTS { (n)--() } AND searchAny(n, 'Ash') RETURN n.id AS id ORDER BY id LIMIT 5000",
    ),
]


def _base_chain(query: str, monkeypatch: pytest.MonkeyPatch):
    """Compile WITHOUT the pushdown pass (identity-patched), to get the baseline chain."""
    monkeypatch.setattr(_lowering, "_maybe_pushdown_row_prefilters", lambda rows, **kwargs: rows)
    return cypher_to_gfql(query)


def _norm(df) -> List[tuple]:
    mod = type(df).__module__
    pdf = df.to_pandas() if ("cudf" in mod or "polars" in mod) else df
    pdf = pdf.reset_index(drop=True)
    rows = []
    for rec in pdf.itertuples(index=False):
        rows.append(tuple(
            None if (isinstance(v, float) and pd.isna(v)) or v is None
            else (round(float(v), 9) if isinstance(v, float) else v)
            for v in rec
        ))
    return sorted(rows, key=repr)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("name,query", PUSHDOWN_QUERIES, ids=[q[0] for q in PUSHDOWN_QUERIES])
def test_pushdown_parity(g, engine, name, query, monkeypatch):
    pushed = cypher_to_gfql(query)
    base = _base_chain(query, monkeypatch)
    # sanity: the pass actually changed the plan for these queries
    assert any(
        isinstance(op, ASTCall) and op.function == "rows" and (op.params.get("alias_prefilters"))
        for op in pushed.chain
    ), f"{name}: expected a pushdown but none was produced"
    r_push = g.gfql(pushed, engine=engine)
    r_base = g.gfql(base, engine=engine)
    assert _norm(r_push._nodes) == _norm(r_base._nodes), f"{name}: pushdown changed results on {engine}"


# --------------------------------------------------------------------------- #
# guard cases: the pass MUST NOT push (would lose / mis-evaluate the filter)
# --------------------------------------------------------------------------- #
def _has_prefilter(chain) -> bool:
    return any(
        isinstance(op, ASTCall) and op.function == "rows" and op.params.get("alias_prefilters")
        for op in chain.chain
    )


@pytest.mark.parametrize("query", [
    # EXISTS marker column conjunct — produced downstream, not on the pre-join frame
    "MATCH (n) WHERE EXISTS { (n)--() } RETURN n.id AS id",
    # multi-alias conjunct — depends on two aliases, cannot pre-filter one frame
    "MATCH (a)-[e]->(b) WHERE a.score > b.score OR a.score IS NULL RETURN a.id AS id",
])
def test_guard_no_unsafe_pushdown(query):
    assert not _has_prefilter(cypher_to_gfql(query))


def test_guard_negated_search_any_not_pushed(g, monkeypatch):
    q = "MATCH (n) WHERE NOT searchAny(n, 'Ember') RETURN n.id AS id ORDER BY id LIMIT 5000"
    pushed = cypher_to_gfql(q)
    base = _base_chain(q, monkeypatch)
    assert not _has_prefilter(pushed)
    for engine in ENGINES:
        r_push = g.gfql(pushed, engine=engine)
        r_base = g.gfql(base, engine=engine)
        assert _norm(r_push._nodes) == _norm(r_base._nodes), f"NOT searchAny pushdown changed results on {engine}"


def test_guard_shortest_path_not_pushed(g):
    # shortestPath scalar bindings route to a builder that ignores alias_prefilters
    q = (
        "MATCH (p1), (p2), p = shortestPath((p1)-[*]-(p2)) "
        "WHERE p1.kind <> 'internal' RETURN p1.id AS a, p2.id AS b, p IS NULL AS noPath LIMIT 100"
    )
    try:
        chain = cypher_to_gfql(q)
    except (GFQLValidationError, NotImplementedError):
        pytest.skip("shortestPath shape not single-chain in this build")
    assert not _has_prefilter(chain)


# --------------------------------------------------------------------------- #
# pass internals
# --------------------------------------------------------------------------- #
def test_strip_redundant_parens():
    assert _strip_redundant_parens("((x))") == "x"
    assert _strip_redundant_parens("(a) AND (b)") == "(a) AND (b)"  # not fully enclosing
    assert _strip_redundant_parens("(a AND b)") == "a AND b"
    assert _strip_redundant_parens("('a )b')") == "'a )b'"  # paren inside string literal


def test_flatten_and_conjuncts_nested():
    expr = "((((a.kind <> 'internal') AND (NOT ((a.flag = true) AND (a.score < 0.1)))) "
    expr += "AND ((a.score > 0.25) OR (a.score IS NULL))) AND (e.w > 2))"
    parts = _flatten_and_conjuncts(expr)
    assert parts == [
        "a.kind <> 'internal'",
        "NOT ((a.flag = true) AND (a.score < 0.1))",
        "(a.score > 0.25) OR (a.score IS NULL)",
        "e.w > 2",
    ]


def test_flatten_single_conjunct_kept_whole():
    assert _flatten_and_conjuncts("(a.score > 0.25) OR (a.score IS NULL)") == [
        "(a.score > 0.25) OR (a.score IS NULL)"
    ]


def test_pass_is_noop_on_plain_chain():
    from graphistry.compute.chain import Chain
    ch = Chain([ASTCall("rows", {"table": "nodes"}), ASTCall("limit", {"value": 10})])
    assert apply_row_prefilter_pushdown(ch) is ch


@pytest.mark.route_engaged("edge-where-pushdown")
def test_cross_edge_join_predicate_hint_and_route_off(monkeypatch):
    from graphistry.tests.compute.gfql.routes.switch import routes_off

    query = ("MATCH (a)-[r1]->(n)-[r2]->(b) "
             "WHERE r1.k = r2.k AND r1.date = r2.date AND r1.x < r2.x "
             "WITH n.id AS nid, count(DISTINCT r1.k) AS cnt "
             "RETURN nid, cnt")
    pushed = cypher_to_gfql(query)
    rows_op = next(op for op in pushed.chain if isinstance(op, ASTCall) and op.function == "rows")
    hints = rows_op.params["edge_join_predicates"]
    assert set(hints) == {"r1|r2"}
    kinds = [spec["kind"] for spec in hints["r1|r2"]]
    assert kinds == ["equi", "equi", "expr"]
    assert all(spec["left_alias"] == "r1" and spec["right_alias"] == "r2" for spec in hints["r1|r2"] if spec["kind"] == "equi")
    reversed_query = (
        "MATCH (a)-[r1]->(n)-[r2]->(b) WHERE r2.k = r1.k "
        "WITH n.id AS nid, count(DISTINCT r1.k) AS cnt RETURN nid, cnt"
    )
    reversed_pushed = cypher_to_gfql(reversed_query)
    reversed_rows = next(op for op in reversed_pushed.chain if isinstance(op, ASTCall) and op.function == "rows")
    reversed_hints = reversed_rows.params["edge_join_predicates"]["r1|r2"]
    assert len(reversed_hints) == 1 and reversed_hints[0]["kind"] == "equi"
    assert reversed_hints[0]["left_alias"] == "r2" and reversed_hints[0]["right_alias"] == "r1"
    assert [spec["text"] for spec in hints["r1|r2"]] == [
        "r1.k = r2.k", "r1.date = r2.date", "r1.x < r2.x",
    ]
    with routes_off(["edge-where-pushdown"]):
        unpushed = cypher_to_gfql(query)
    rows_op = next(op for op in unpushed.chain if isinstance(op, ASTCall) and op.function == "rows")
    assert "edge_join_predicates" not in rows_op.params


def test_cross_edge_or_and_not_are_not_join_hints():
    query = ("MATCH (a)-[r1]->(n)-[r2]->(b) "
             "WHERE (r1.k = r2.k OR r1.x < r2.x) AND NOT (r1.k = r2.k) "
             "WITH n.id AS nid, count(DISTINCT r1.k) AS cnt "
             "RETURN nid, cnt")
    pushed = cypher_to_gfql(query)
    rows_op = next(op for op in pushed.chain if isinstance(op, ASTCall) and op.function == "rows")
    assert "edge_join_predicates" not in rows_op.params


_HINT = [{"kind": "expr", "text": "(r1.t + 0) <= r2.t", "left_column": "r1.t", "right_column": "r2.t"}]


def _hinted_steps(after=None, hint=_HINT, binding=True):
    from graphistry.compute.ast import call, e_forward, n, serialize_binding_ops

    params = {}
    if binding:
        params["binding_ops"] = serialize_binding_ops(
            [n(name="a"), e_forward(name="r1"), n(name="b"), e_forward(name="r2"), n(name="c")])
    if hint is not None:
        params["pre_collect_predicates"] = hint
    return [call("rows", params)] + ([] if after is None else [call("where_rows", {"expr": after})])


@pytest.mark.parametrize("kwargs,carried", [
    ({"after": "(r1.t + 0) <= r2.t AND r1.t > 0"}, True),
    ({}, False),
    ({"after": "NOT ((r1.t + 0) <= r2.t)"}, False),
    ({"after": "(r1.t + 0) <= r2.t", "hint": None}, False),
    ({"after": "(r1.t + 0) <= r2.t", "binding": False}, False),
], ids=["carried", "no-where-rows", "negated", "no-hint", "no-binding-ops"])
def test_a_pre_collect_hint_is_used_only_when_the_following_filter_carries_it(kwargs, carried):
    assert carried_pre_collect_predicates(_hinted_steps(**kwargs), 0) == (_HINT if carried else None)


def test_a_pre_collect_hint_is_only_read_from_a_call_step():
    from graphistry.compute.ast import n

    assert carried_pre_collect_predicates([n()], 0) is None

