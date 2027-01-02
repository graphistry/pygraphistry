"""Focused tests for graph-scope WITH node-aggregate cutoff thresholds.

Shape::

    GRAPH { MATCH (s) WITH <aggregate>(s.<source>[, $q]) AS <cutoff>
            MATCH (n)-[e]-(m) WHERE n.<target> <op> <cutoff> }

Aggregates: min, max, avg, stDev, stDevP, percentileCont, percentileDisc.
Operators: =, <>, <, <=, >, >= (either operand order).
"""
from __future__ import annotations

import math
from importlib import metadata

import numpy as np
import pandas as pd
import pytest

import graphistry
from graphistry.compute.exceptions import ErrorCode, GFQLValidationError
from graphistry.compute.gfql.cypher.lowering import compile_cypher_query
from graphistry.compute.gfql.cypher.parser import parse_cypher


def _require_python_graphblas() -> None:
    try:
        metadata.version("python-graphblas")
    except metadata.PackageNotFoundError:
        pytest.skip("GraphBLAS single-query regression requires python-graphblas")


AGGREGATES = ["min", "max", "avg", "stDev", "stDevP", "percentileCont", "percentileDisc"]
OPERATORS = ["=", "<>", "<", "<=", ">", ">="]
INVERSE_OP = {"=": "=", "<>": "<>", "<": ">", "<=": ">=", ">": "<", ">=": "<="}


def _mk_graph(nodes: pd.DataFrame, edges: pd.DataFrame):
    return graphistry.nodes(nodes, "id").edges(edges, "src", "dst")


def _skewed_graph():
    # 8 path nodes + 2 isolates; isolate j contributes 120.0 to the aggregate.
    nodes = pd.DataFrame({
        "id": list("abcdefghij"),
        "price": [10.0, 10.0, 12.5, 15.0, 20.0, 20.0, 50.0, 80.0, None, 120.0],
    })
    edges = pd.DataFrame({"src": list("abcdefg"), "dst": list("bcdefgh")})
    return _mk_graph(nodes, edges)


def _selected_ids(result, alias: str = "n", id_col: str = "id") -> set[str]:
    nodes = result._nodes
    if nodes is None or len(nodes) == 0 or alias not in nodes.columns:
        return set()
    mask = nodes[alias].fillna(False).astype(bool)
    return set(nodes.loc[mask, id_col].tolist())


def _result_sets(result, id_col: str = "id"):
    nodes = result._nodes
    edges = result._edges
    node_ids = set(nodes[id_col].tolist()) if nodes is not None else set()
    edge_pairs = (
        set(zip(edges["src"].tolist(), edges["dst"].tolist())) if edges is not None else set()
    )
    return node_ids, edge_pairs


def _non_null(values):
    return sorted(
        value for value in values
        if value is not None and not (isinstance(value, float) and math.isnan(value))
    )


def _oracle_threshold(values, aggregate: str, q: float | None = None):
    """Independent pure-Python scalar oracle for the ungrouped node aggregates."""
    vals = _non_null(values)
    if aggregate == "min":
        return min(vals)
    if aggregate == "max":
        return max(vals)
    if aggregate == "avg":
        return sum(vals) / len(vals)
    if aggregate in ("stDev", "stDevP"):
        count = len(vals)
        if count < 2:
            return 0.0
        mean = sum(vals) / count
        divisor = count - 1 if aggregate == "stDev" else count
        return math.sqrt(sum((value - mean) ** 2 for value in vals) / divisor)
    assert q is not None
    count = len(vals)
    if aggregate == "percentileCont":
        if q <= 0:
            return vals[0]
        if q >= 1:
            return vals[-1]
        rank = (count - 1) * q
        low = math.floor(rank)
        high = math.ceil(rank)
        if low == high:
            return float(vals[low])
        fraction = rank - low
        return vals[low] + fraction * (vals[high] - vals[low])
    assert aggregate == "percentileDisc"
    if q <= 0:
        return vals[0]
    if q >= 1:
        return vals[-1]
    rank = max(1, math.floor(q * count))
    if rank / count < q:
        rank += 1
    rank = min(rank, count)
    return vals[rank - 1]


def _oracle_compare(value, op: str, threshold) -> bool:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return False
    if op == "=":
        return value == threshold
    if op == "<>":
        return value != threshold
    if op == "<":
        return value < threshold
    if op == "<=":
        return value <= threshold
    if op == ">":
        return value > threshold
    return value >= threshold


def _agg_query(
    aggregate: str,
    op: str,
    *,
    source: str = "price",
    target: str = "price",
    cutoff: str = "cutoff",
    q: bool = False,
) -> str:
    expr = f"{aggregate}(s.{source})" if not q else f"{aggregate}(s.{source}, $q)"
    return (
        f"GRAPH {{ MATCH (s) WITH {expr} AS {cutoff} "
        f"MATCH (n)-[e]-(m) WHERE n.{target} {op} {cutoff} }}"
    )


def _scalar_query(op: str, *, target: str = "price") -> str:
    return f"GRAPH {{ MATCH (n)-[e]-(m) WHERE n.{target} {op} $cutoff }}"


@pytest.mark.parametrize("aggregate", AGGREGATES)
@pytest.mark.parametrize("op", OPERATORS)
def test_aggregate_threshold_matches_scalar_oracle(aggregate: str, op: str) -> None:
    g = _skewed_graph()
    prices = g._nodes["price"].tolist()
    q = 0.37 if aggregate == "percentileCont" else (0.5 if aggregate == "percentileDisc" else None)
    threshold = _oracle_threshold(prices, aggregate, q)
    params = {"q": q} if q is not None else {}

    got = g.gfql(_agg_query(aggregate, op, q=q is not None), params=params)
    want = g.gfql(_scalar_query(op), params={"cutoff": threshold})

    assert _result_sets(got) == _result_sets(want)
    path_ids = set("abcdefgh")
    expected = {
        node_id for node_id in path_ids
        if _oracle_compare(
            float(g._nodes.loc[g._nodes["id"] == node_id, "price"].iloc[0]), op, threshold,
        )
    }
    assert _selected_ids(got) == expected
    # Isolates are never matched seeds but the full graph keeps the path neighborhood.
    assert _selected_ids(got).isdisjoint({"i", "j"})


@pytest.mark.parametrize("aggregate", ["min", "max", "avg", "stDevP", "percentileCont"])
@pytest.mark.parametrize("op", OPERATORS)
def test_reversed_operand_order_inverts_comparison(aggregate: str, op: str) -> None:
    g = _skewed_graph()
    prices = g._nodes["price"].tolist()
    q = 0.37 if aggregate == "percentileCont" else None
    threshold = _oracle_threshold(prices, aggregate, q)
    params = {"q": q} if q is not None else {}

    forward = g.gfql(_agg_query(aggregate, op, q=q is not None), params=params)
    expr = f"{aggregate}(s.price)" if q is None else f"{aggregate}(s.price, $q)"
    reversed_query = (
        f"GRAPH {{ MATCH (s) WITH {expr} AS cutoff "
        f"MATCH (n)-[e]-(m) WHERE cutoff {INVERSE_OP[op]} n.price }}"
    )
    reversed_result = g.gfql(reversed_query, params=params)
    scalar = g.gfql(_scalar_query(op), params={"cutoff": threshold})

    assert _result_sets(reversed_result) == _result_sets(forward)
    assert _result_sets(reversed_result) == _result_sets(scalar)


def test_arbitrary_alias_property_names_and_non_pagerank_example() -> None:
    nodes = pd.DataFrame({
        "product_id": ["p1", "p2", "p3", "p4", "p5"],
        "unit_price": [10.0, 20.0, 30.0, 100.0, 40.0],
    })
    edges = pd.DataFrame({
        "left_id": ["p1", "p2", "p3", "p4"],
        "right_id": ["p2", "p3", "p4", "p5"],
    })
    g = graphistry.nodes(nodes, "product_id").edges(edges, "left_id", "right_id")

    query = (
        "GRAPH { MATCH (item) WITH avg(item.unit_price) AS avg_price "
        "MATCH (listed)-[rel]-(peer) WHERE listed.unit_price > avg_price }"
    )
    got = g.gfql(query)
    # avg = 200/5 = 40.0; strictly above -> only p4 (100.0)
    assert _selected_ids(got, alias="listed", id_col="product_id") == {"p4"}
    assert set(got._nodes["product_id"].tolist()) == {"p3", "p4", "p5"}


def test_latency_below_percentile_with_isolates_and_nulls() -> None:
    # 6 path nodes (one null latency) plus an isolate svc6 (90.0) driving the quantile.
    nodes = pd.DataFrame({
        "id": [f"svc{i}" for i in range(7)],
        "latency_ms": [5.0, 7.0, 7.0, 12.0, 40.0, None, 90.0],
    })
    edges = pd.DataFrame({
        "src": [f"svc{i}" for i in range(5)],
        "dst": [f"svc{i}" for i in range(1, 6)],
    })
    g = _mk_graph(nodes, edges)

    threshold = _oracle_threshold(nodes["latency_ms"].tolist(), "percentileCont", 0.5)
    got = g.gfql(
        "GRAPH { MATCH (s) WITH percentileCont(s.latency_ms, $q) AS cutoff "
        "MATCH (n)-[e]-(m) WHERE n.latency_ms < cutoff }",
        params={"q": 0.5},
    )
    want = g.gfql(
        "GRAPH { MATCH (n)-[e]-(m) WHERE n.latency_ms < $cutoff }",
        params={"cutoff": threshold},
    )
    assert _result_sets(got) == _result_sets(want)
    assert threshold == 9.5
    assert _selected_ids(got) == {"svc0", "svc1", "svc2"}


def test_score_extremes_including_isolate_drive_threshold() -> None:
    g = _skewed_graph()
    # max across all nodes is the isolate j (120.0); no path node reaches it.
    got = g.gfql(_agg_query("max", ">="))
    assert _selected_ids(got) == set()
    # min is 10.0, tied at a and b.
    assert _selected_ids(g.gfql(_agg_query("min", "="))) == {"a", "b"}
    assert _selected_ids(g.gfql(_agg_query("min", "<>"))) == {
        node for node in "abcdefgh" if node not in {"a", "b"}
    }


def test_equality_and_inequality_ties_and_null_exclusion() -> None:
    nodes = pd.DataFrame({"id": ["a", "b", "c", "d"], "score": [5.0, 5.0, 3.0, None]})
    edges = pd.DataFrame({"src": ["a", "b", "c"], "dst": ["b", "c", "d"]})
    g = _mk_graph(nodes, edges)

    eq_result = g.gfql(_agg_query("max", "=", source="score", target="score"))
    assert _selected_ids(eq_result) == {"a", "b"}
    ne_result = g.gfql(_agg_query("max", "<>", source="score", target="score"))
    # Nulls are excluded from both = and <>.
    assert _selected_ids(ne_result) == {"c"}
    assert "d" not in _selected_ids(ne_result)


def test_fractional_integer_median_linear_equality_has_no_shortcut() -> None:
    nodes = pd.DataFrame({"id": ["a", "b"], "score": [1, 2]})
    edges = pd.DataFrame({"src": ["a"], "dst": ["b"]})
    g = _mk_graph(nodes, edges)

    # percentileCont([1, 2], 0.5) = 1.5: neither neighbor equals the cutoff.
    assert _selected_ids(g.gfql(_agg_query("percentileCont", "=", source="score", target="score", q=True), params={"q": 0.5})) == set()
    assert _selected_ids(g.gfql(_agg_query("percentileCont", "<>", source="score", target="score", q=True), params={"q": 0.5})) == {"a", "b"}
    assert _selected_ids(g.gfql(_agg_query("percentileCont", ">=", source="score", target="score", q=True), params={"q": 0.5})) == {"b"}
    assert _selected_ids(g.gfql(_agg_query("percentileCont", "<", source="score", target="score", q=True), params={"q": 0.5})) == {"a"}
    assert _selected_ids(g.gfql(_agg_query("percentileCont", ">", source="score", target="score", q=True), params={"q": 0.5})) == {"b"}
    assert _selected_ids(g.gfql(_agg_query("percentileCont", "<=", source="score", target="score", q=True), params={"q": 0.5})) == {"a"}

    # [1, 3] median = 2.0, an integer not present among the neighbors.
    nodes2 = pd.DataFrame({"id": ["a", "b"], "score": [1, 3]})
    g2 = _mk_graph(nodes2, edges)
    assert _selected_ids(g2.gfql(_agg_query("percentileCont", "=", source="score", target="score", q=True), params={"q": 0.5})) == set()
    assert _selected_ids(g2.gfql(_agg_query("percentileCont", "<>", source="score", target="score", q=True), params={"q": 0.5})) == {"a", "b"}


def test_fractional_integer_median_with_nulls_excludes_nulls_in_both() -> None:
    nodes = pd.DataFrame({"id": ["a", "b", "c", "d"], "score": [1, None, 2, None]})
    edges = pd.DataFrame({"src": ["a", "b", "c"], "dst": ["b", "c", "d"]})
    g = _mk_graph(nodes, edges)

    assert _selected_ids(g.gfql(_agg_query("percentileCont", "=", source="score", target="score", q=True), params={"q": 0.5})) == set()
    # Non-null values [1, 2] -> linear median 1.5; <> keeps non-nulls only.
    assert _selected_ids(g.gfql(_agg_query("percentileCont", "<>", source="score", target="score", q=True), params={"q": 0.5})) == {"a", "c"}


def test_source_alias_reuse_after_with_drops_it() -> None:
    nodes = pd.DataFrame({"id": ["a", "b", "c"], "score": [1, 2, 3]})
    edges = pd.DataFrame({"src": ["a", "b"], "dst": ["b", "c"]})
    g = _mk_graph(nodes, edges)
    # WITH drops the first `s`, so the second MATCH may bind `s` again.
    got = g.gfql(
        "GRAPH { MATCH (s) WITH avg(s.score) AS cutoff "
        "MATCH (s)-[e]-(m) WHERE s.score >= cutoff }"
    )
    assert _selected_ids(got, alias="s") == {"b", "c"}


def test_cutoff_alias_must_not_shadow_source_or_second_match_alias() -> None:
    g = _skewed_graph()
    with pytest.raises(GFQLValidationError, match="must not shadow a MATCH alias"):
        g.gfql("GRAPH { MATCH (s) WITH avg(s.price) AS s MATCH (n) WHERE n.price >= s }")
    with pytest.raises(GFQLValidationError):
        g.gfql("GRAPH { MATCH (s) WITH avg(s.price) AS n MATCH (n) WHERE n.price >= n }")


def test_different_source_and_target_properties_use_linear_scalar() -> None:
    # Sparse integer source [1, 5]: linear median 3.0 (a higher shortcut would use 5).
    nodes = pd.DataFrame({
        "id": list("abcd"),
        "lat": [1, 5, 1, 5],
        "score": [1, 2, 3, 4],
    })
    edges = pd.DataFrame({"src": list("abc"), "dst": list("bcd")})
    g = _mk_graph(nodes, edges)

    expected = {
        ">=": {"c", "d"}, "<": {"a", "b"}, ">": {"d"},
        "<=": {"a", "b", "c"}, "=": {"c"}, "<>": {"a", "b", "d"},
    }
    for op, want_ids in expected.items():
        got = g.gfql(_agg_query("percentileCont", op, source="lat", target="score", q=True), params={"q": 0.5})
        assert _selected_ids(got) == want_ids, op
        scalar = g.gfql(_scalar_query(op, target="score"), params={"cutoff": 3.0})
        assert _result_sets(got) == _result_sets(scalar), op


def test_stdev_vs_stdevp_against_target_1_2() -> None:
    # spread = [0, 2]: sample stDev = sqrt(2) ~ 1.414, population stDevP = 1.0.
    nodes = pd.DataFrame({
        "id": ["a", "b"],
        "spread": [0, 2],
        "score": [1.2, 1.5],
    })
    edges = pd.DataFrame({"src": ["a"], "dst": ["b"]})
    g = _mk_graph(nodes, edges)

    sample = g.gfql(_agg_query("stDev", ">=", source="spread", target="score"))
    pop = g.gfql(_agg_query("stDevP", ">=", source="spread", target="score"))
    assert _selected_ids(sample) == {"b"}
    assert _selected_ids(pop) == {"a", "b"}
    assert math.isclose(_oracle_threshold([0, 2], "stDev"), math.sqrt(2))
    assert _oracle_threshold([0, 2], "stDevP") == 1.0


def test_stdev_nulls_singleton_and_all_null_semantics() -> None:
    # Nulls are skipped: [0, None, 2] behaves like [0, 2].
    nodes = pd.DataFrame({"id": ["a", "b", "c"], "spread": [0, None, 2], "score": [1.2, 1.2, 1.5]})
    edges = pd.DataFrame({"src": ["a", "b"], "dst": ["b", "c"]})
    g = _mk_graph(nodes, edges)
    assert _selected_ids(g.gfql(_agg_query("stDev", ">=", source="spread", target="score"))) == {"c"}
    assert _selected_ids(g.gfql(_agg_query("stDevP", ">=", source="spread", target="score"))) == {"a", "b", "c"}

    # Singleton non-null count -> 0.0 for both stDev and stDevP.
    singleton = pd.DataFrame({"id": ["a", "b"], "spread": [5.0, None], "score": [1.2, 1.2]})
    g_single = _mk_graph(singleton, edges[:1])
    for aggregate in ("stDev", "stDevP"):
        assert _selected_ids(g_single.gfql(_agg_query(aggregate, ">=", source="spread", target="score"))) == {"a", "b"}

    # All-null -> 0.0 for both (distinct from nonfinite/overflow errors).
    empty = pd.DataFrame({"id": ["a", "b"], "spread": [float("nan"), float("nan")], "score": [1.2, 1.2]})
    g_empty = _mk_graph(empty, edges[:1])
    for aggregate in ("stDev", "stDevP"):
        assert _selected_ids(g_empty.gfql(_agg_query(aggregate, ">=", source="spread", target="score"))) == {"a", "b"}


def test_stdev_nonfinite_and_overflow_are_declined_not_zero() -> None:
    edges = pd.DataFrame({"src": ["a"], "dst": ["b"]})
    nodes = pd.DataFrame({"id": ["a", "b"], "spread": [1e308, -1e308], "score": [1.0, 2.0]})
    g = _mk_graph(nodes, edges)
    for aggregate in ("stDev", "stDevP"):
        with pytest.raises(GFQLValidationError, match="not finite") as exc_info:
            g.gfql(_agg_query(aggregate, ">=", source="spread", target="score"))
        assert exc_info.value.code == ErrorCode.E108


def test_percentile_disc_exact_rank_examples() -> None:
    # n=100, q=0.07 -> r = 7 (one-based) exactly.
    ids = [f"n{i}" for i in range(1, 101)]
    nodes = pd.DataFrame({"id": ids, "score": list(range(1, 101))})
    edges = pd.DataFrame({"src": ids[:-1], "dst": ids[1:]})
    g = _mk_graph(nodes, edges)

    threshold = _oracle_threshold(nodes["score"].tolist(), "percentileDisc", 0.07)
    assert threshold == 7
    got = g.gfql(_agg_query("percentileDisc", "=", source="score", target="score", q=True), params={"q": 0.07})
    scalar = g.gfql(_scalar_query("=", target="score"), params={"cutoff": 7})
    assert _result_sets(got) == _result_sets(scalar)
    assert _selected_ids(got) == {"n7"}

    # q=0 -> min, q=1 -> max.
    assert _oracle_threshold(nodes["score"].tolist(), "percentileDisc", 0.0) == 1
    assert _oracle_threshold(nodes["score"].tolist(), "percentileDisc", 1.0) == 100
    q0 = g.gfql(_agg_query("percentileDisc", "=", source="score", target="score", q=True), params={"q": 0.0})
    q1 = g.gfql(_agg_query("percentileDisc", "=", source="score", target="score", q=True), params={"q": 1.0})
    assert _selected_ids(q0) == {"n1"}
    assert _selected_ids(q1) == {"n100"}


def test_percentile_disc_ties_and_float_values() -> None:
    nodes = pd.DataFrame({"id": list("abcde"), "score": [1.0, 1.0, 1.0, 5.0, 9.0]})
    edges = pd.DataFrame({"src": list("abcd"), "dst": list("bcde")})
    g = _mk_graph(nodes, edges)
    # n=5: q=0.75 -> floor(3.75)=3; 3/5<0.75 -> r=4 -> 5.0. q=0.6 -> r=3 -> 1.0.
    assert _oracle_threshold(nodes["score"].tolist(), "percentileDisc", 0.75) == 5.0
    assert _oracle_threshold(nodes["score"].tolist(), "percentileDisc", 0.6) == 1.0
    assert _selected_ids(g.gfql(_agg_query("percentileDisc", "=", source="score", target="score", q=True), params={"q": 0.6})) == {"a", "b", "c"}
    assert _selected_ids(g.gfql(_agg_query("percentileDisc", ">=", source="score", target="score", q=True), params={"q": 0.75})) == {"d", "e"}


def test_percentile_cont_does_not_dispatch_stdev(monkeypatch) -> None:
    g = _skewed_graph()

    def _fail(*args, **kwargs):
        raise AssertionError("stdev must not run for percentileCont")

    monkeypatch.setattr(pd.Series, "std", _fail)
    got = g.gfql(_agg_query("percentileCont", ">=", q=True), params={"q": 0.5})
    assert _selected_ids(got) == {"e", "f", "g", "h"}
    monkeypatch.undo()


def test_single_native_reduction_per_aggregate(monkeypatch) -> None:
    g = _skewed_graph()

    def _counting(name):
        calls = []
        real = getattr(pd.Series, name)

        def wrapper(self, *args, **kwargs):
            calls.append(1)
            return real(self, *args, **kwargs)

        monkeypatch.setattr(pd.Series, name, wrapper)
        return calls

    mean_calls = _counting("mean")
    assert _selected_ids(g.gfql(_agg_query("avg", ">="))) == {"g", "h"}
    assert len(mean_calls) == 1
    monkeypatch.undo()

    std_calls = _counting("std")
    assert _selected_ids(g.gfql(_agg_query("stDev", ">="))) == {"g", "h"}
    assert len(std_calls) == 1
    monkeypatch.undo()

    quantile_calls = _counting("quantile")
    assert _selected_ids(g.gfql(_agg_query("percentileCont", ">=", q=True), params={"q": 0.5})) == {"e", "f", "g", "h"}
    assert len(quantile_calls) == 1
    monkeypatch.undo()


def test_compiled_record_is_shared_typed_threshold() -> None:
    compiled = compile_cypher_query(
        parse_cypher("GRAPH { MATCH (s) WITH avg(s.price) AS cutoff MATCH (n)-[e]-(m) WHERE cutoff >= n.price }"),
    )
    assert len(compiled.graph_residual_filters) == 1
    spec = compiled.graph_residual_filters[0].deferred_node_threshold
    assert spec is not None
    assert (spec.alias, spec.source_property, spec.target_property, spec.aggregate, spec.op, spec.quantile) == (
        "n", "price", "price", "avg", "<=", None)
    assert [type(op).__name__ for op in compiled.chain.chain] == ["ASTNode", "ASTEdgeUndirected", "ASTNode"]


def test_edgeless_graph_keeps_threshold_reduction_on_nodes() -> None:
    nodes = pd.DataFrame({"id": ["a", "b", "c"], "price": [1.0, 5.0, 10.0]})
    edges = pd.DataFrame({"src": [], "dst": []})
    g = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    got = g.gfql(_agg_query("avg", ">"))
    assert got._nodes is not None
    assert len(got._nodes) == 0


@pytest.mark.parametrize(
    "expr",
    ["sum(s.price)", "count(s.price)", "collect(s.price)", "mean(s.price)"],
)
def test_unsupported_aggregates_are_rejected(expr: str) -> None:
    g = _skewed_graph()
    with pytest.raises(GFQLValidationError, match="GRAPH WITH threshold supports only"):
        g.gfql(f"GRAPH {{ MATCH (s) WITH {expr} AS cutoff MATCH (n) WHERE n.price >= cutoff }}")


def test_distinct_and_arity_rejections() -> None:
    g = _skewed_graph()
    bad = [
        "avg(DISTINCT s.price)",
        "min(s.price, s.price)",
        "stDev(s.price, 0.5)",
        "stDevP(s.price, $q)",
        "percentileCont(s.price)",
        "percentileDisc(s.price)",
        "percentileCont(s.price, $q, $q)",
    ]
    for expr in bad:
        with pytest.raises(GFQLValidationError, match="GRAPH WITH threshold supports only"):
            g.gfql(
                f"GRAPH {{ MATCH (s) WITH {expr} AS cutoff MATCH (n) WHERE n.price >= cutoff }}",
                params={"q": 0.5},
            )


@pytest.mark.parametrize("aggregate", ["percentileCont", "percentileDisc"])
@pytest.mark.parametrize("q", [-0.1, 1.5])
def test_percentile_q_out_of_range(aggregate: str, q: float) -> None:
    g = _skewed_graph()
    with pytest.raises(GFQLValidationError, match="between 0 and 1"):
        g.gfql(
            f"GRAPH {{ MATCH (s) WITH {aggregate}(s.price, $q) AS cutoff "
            "MATCH (n) WHERE n.price >= cutoff }",
            params={"q": q},
        )


@pytest.mark.parametrize("aggregate", ["percentileCont", "percentileDisc"])
@pytest.mark.parametrize("q", ["abc", True])
def test_percentile_non_numeric_q(aggregate: str, q) -> None:
    g = _skewed_graph()
    with pytest.raises(GFQLValidationError, match="must be a number"):
        g.gfql(
            f"GRAPH {{ MATCH (s) WITH {aggregate}(s.price, $q) AS cutoff "
            "MATCH (n) WHERE n.price >= cutoff }",
            params={"q": q},
        )


@pytest.mark.parametrize("aggregate", ["percentileCont", "percentileDisc"])
def test_percentile_nonfinite_q(aggregate: str) -> None:
    g = _skewed_graph()
    # A nan parameter is rewritten to a null literal and rejected as non-numeric.
    with pytest.raises(GFQLValidationError, match="must be a number between 0 and 1"):
        g.gfql(
            f"GRAPH {{ MATCH (s) WITH {aggregate}(s.price, $q) AS cutoff "
            "MATCH (n) WHERE n.price >= cutoff }",
            params={"q": float("nan")},
        )


@pytest.mark.parametrize("aggregate", ["percentileCont", "percentileDisc"])
def test_percentile_missing_q_param(aggregate: str) -> None:
    g = _skewed_graph()
    with pytest.raises(GFQLValidationError, match="Missing Cypher parameter"):
        g.gfql(
            f"GRAPH {{ MATCH (s) WITH {aggregate}(s.price, $q) AS cutoff "
            "MATCH (n) WHERE n.price >= cutoff }",
            params={},
        )


@pytest.mark.parametrize(
    "where",
    [
        "n.price >= cutoff AND n.price <= 20",
        "n.price",
        "n.price >= m.price",
        "cutoff >= n.price AND cutoff <= 20",
        "n.price != cutoff",
    ],
)
def test_unsupported_where_shapes_are_rejected(where: str) -> None:
    g = _skewed_graph()
    with pytest.raises(GFQLValidationError, match="GRAPH WITH threshold WHERE"):
        g.gfql(
            f"GRAPH {{ MATCH (s) WITH avg(s.price) AS cutoff MATCH (n)-[e]-(m) WHERE {where} }}"
        )


def test_edge_alias_in_where_is_rejected() -> None:
    g = _skewed_graph()
    with pytest.raises(GFQLValidationError, match="node alias from the second MATCH"):
        g.gfql(
            "GRAPH { MATCH (s) WITH avg(s.price) AS cutoff "
            "MATCH (a)-[e]->(b) WHERE e.price >= cutoff }"
        )


@pytest.mark.parametrize(
    "source",
    [
        "OPTIONAL MATCH (s)",
        "MATCH (s:Product)",
        "MATCH (s {price: 1.0})",
        "MATCH p=(s)",
    ],
)
def test_source_match_modifiers_are_rejected_for_aggregate(source: str) -> None:
    g = _skewed_graph()
    with pytest.raises(GFQLValidationError):
        g.gfql(
            f"GRAPH {{ {source} WITH avg(s.price) AS cutoff MATCH (n) WHERE n.price >= cutoff }}"
        )


def test_first_match_where_is_rejected_for_aggregate() -> None:
    g = _skewed_graph()
    with pytest.raises(GFQLValidationError, match="WHERE is not allowed on the first MATCH"):
        g.gfql(
            "GRAPH { MATCH (s) WHERE s.price > 0 WITH max(s.price) AS cutoff "
            "MATCH (n) WHERE n.price <= cutoff }"
        )


def test_with_modifiers_and_multiple_items_are_rejected() -> None:
    g = _skewed_graph()
    for tail in ["WHERE cutoff > 0", "ORDER BY cutoff", "SKIP 1", "LIMIT 1"]:
        with pytest.raises(GFQLValidationError):
            g.gfql(
                f"GRAPH {{ MATCH (s) WITH avg(s.price) AS cutoff {tail} "
                "MATCH (n) WHERE n.price >= cutoff }"
            )
    with pytest.raises(GFQLValidationError):
        g.gfql(
            "GRAPH { MATCH (s) WITH avg(s.price) AS cutoff, max(s.price) AS hi "
            "MATCH (n) WHERE n.price >= cutoff }"
        )


def test_missing_source_and_target_properties_are_rejected() -> None:
    g = _skewed_graph()
    with pytest.raises(GFQLValidationError, match="missing from the target graph nodes"):
        g.gfql("GRAPH { MATCH (s) WITH avg(s.absent) AS cutoff MATCH (n) WHERE n.price >= cutoff }")
    with pytest.raises(GFQLValidationError, match="missing from the target graph nodes"):
        g.gfql("GRAPH { MATCH (s) WITH avg(s.price) AS cutoff MATCH (n) WHERE n.absent >= cutoff }")


@pytest.mark.parametrize("aggregate", ["min", "max", "avg", "stDev", "stDevP"])
def test_nonnumeric_properties_are_rejected(aggregate: str) -> None:
    nodes = pd.DataFrame({"id": ["a", "b"], "price": ["x", "y"], "label": ["p", "q"]})
    edges = pd.DataFrame({"src": ["a"], "dst": ["b"]})
    g = _mk_graph(nodes, edges)
    with pytest.raises(GFQLValidationError, match="integer or float") as exc_info:
        g.gfql(_agg_query(aggregate, ">="))
    assert exc_info.value.code == ErrorCode.E108
    with pytest.raises(GFQLValidationError, match="integer or float"):
        g.gfql(_agg_query("min", ">=", source="price", target="label"))


@pytest.mark.parametrize("q", [0.0, 0.5, 1.0])
@pytest.mark.parametrize(
    "scores",
    [
        pd.Series(["x", "y", "z"]),
        pd.Series([True, False, True]),
        pd.Series([1 + 2j, 2 + 3j, 3 + 4j]),
        pd.Series([1, 2, 3], dtype=object),
    ],
    ids=["string", "bool", "complex", "object_int"],
)
def test_unsupported_dtypes_rejected_for_percentiles(scores, q: float) -> None:
    ids = list("abc")
    nodes = pd.DataFrame({"id": ids, "score": scores})
    edges = pd.DataFrame({"src": ["a", "b"], "dst": ["b", "c"]})
    g = _mk_graph(nodes, edges)
    for aggregate in ("percentileCont", "percentileDisc"):
        with pytest.raises(GFQLValidationError, match="integer or float"):
            g.gfql(_agg_query(aggregate, ">=", source="score", target="score", q=True), params={"q": q})


@pytest.mark.parametrize("aggregate", ["min", "max", "avg", "percentileCont", "percentileDisc"])
def test_all_null_non_stdev_aggregates_are_rejected(aggregate: str) -> None:
    nodes = pd.DataFrame({"id": ["a", "b"], "score": [float("nan"), float("nan")]})
    edges = pd.DataFrame({"src": ["a"], "dst": ["b"]})
    g = _mk_graph(nodes, edges)
    params = {"q": 0.5} if aggregate.startswith("percentile") else {}
    with pytest.raises(GFQLValidationError, match="non-null"):
        g.gfql(_agg_query(aggregate, ">=", source="score", target="score", q=bool(params)), params=params)


def test_combining_with_same_property_filter_is_rejected() -> None:
    g = _skewed_graph()
    with pytest.raises(GFQLValidationError, match="cannot be combined"):
        g.gfql(
            "GRAPH { MATCH (s) WITH avg(s.price) AS cutoff "
            "MATCH (n {price: 20.0})-[e]-(m) WHERE n.price >= cutoff }"
        )


def test_integer_avg_precision_guard_declines_above_exact_float_range() -> None:
    edges = pd.DataFrame({"src": ["a"], "dst": ["b"]})
    nodes = pd.DataFrame({"id": ["a", "b"], "price": [2 ** 53 + 1, 2 ** 53 + 3]})
    g = _mk_graph(nodes, edges)
    with pytest.raises(GFQLValidationError, match="large integer property") as exc_info:
        g.gfql(_agg_query("avg", ">="))
    assert exc_info.value.code == ErrorCode.E108


def test_integer_avg_overflow_guard_declines() -> None:
    count = 2048
    ids = [f"n{i}" for i in range(count)]
    nodes = pd.DataFrame({"id": ids, "price": [2 ** 52] * count})
    edges = pd.DataFrame({"src": ids[:-1], "dst": ids[1:]})
    g = _mk_graph(nodes, edges)
    with pytest.raises(GFQLValidationError, match="overflow int64") as exc_info:
        g.gfql(_agg_query("avg", ">="))
    assert exc_info.value.code == ErrorCode.E108


def test_float_threshold_against_large_integer_target_is_declined() -> None:
    edges = pd.DataFrame({"src": ["a"], "dst": ["b"]})
    nodes = pd.DataFrame({
        "id": ["a", "b"],
        "spread": [1.0, 3.0],
        "score": [2 ** 53 + 1, 2 ** 53 + 3],
    })
    g = _mk_graph(nodes, edges)
    with pytest.raises(GFQLValidationError, match="large integer property"):
        g.gfql(_agg_query("avg", ">=", source="spread", target="score"))


def test_integer_threshold_against_float_target_loses_precision_declined() -> None:
    edges = pd.DataFrame({"src": ["a"], "dst": ["b"]})
    nodes = pd.DataFrame({
        "id": ["a", "b"],
        "spread": [2 ** 53 + 1, 2 ** 53 + 1],
        "score": [1.0, 2.0],
    })
    g = _mk_graph(nodes, edges)
    with pytest.raises(GFQLValidationError, match="without losing precision"):
        g.gfql(_agg_query("min", ">=", source="spread", target="score"))


def test_integer_percentile_equality_declines_large_precision() -> None:
    edges = pd.DataFrame({"src": ["a"], "dst": ["b"]})
    nodes = pd.DataFrame({"id": ["a", "b"], "score": [2 ** 53 + 1, 2 ** 53 + 5]})
    g = _mk_graph(nodes, edges)
    with pytest.raises(GFQLValidationError, match="large integer property") as exc_info:
        g.gfql(_agg_query("percentileCont", "=", source="score", target="score", q=True), params={"q": 0.5})
    assert exc_info.value.code == ErrorCode.E108


def test_stdev_integer_precision_guards() -> None:
    edges = pd.DataFrame({"src": ["a"], "dst": ["b"]})
    nodes = pd.DataFrame({"id": ["a", "b"], "spread": [2 ** 53 + 1, 2 ** 53 + 3], "score": [1, 2]})
    g = _mk_graph(nodes, edges)
    for aggregate in ("stDev", "stDevP"):
        with pytest.raises(GFQLValidationError, match="large integer property"):
            g.gfql(_agg_query(aggregate, ">=", source="spread", target="score"))


@pytest.mark.parametrize("aggregate", ["min", "max", "avg", "stDev", "stDevP"])
def test_polars_declines_with_structured_error(aggregate: str) -> None:
    pytest.importorskip("polars")
    g = _skewed_graph()
    with pytest.raises(GFQLValidationError, match="polars") as exc_info:
        g.gfql(_agg_query(aggregate, ">="), engine="polars")
    assert exc_info.value.code == ErrorCode.E108
    assert isinstance(exc_info.value, NotImplementedError)


def test_auto_default_matches_pinned_pandas_aggregate() -> None:
    g = _skewed_graph()
    query = _agg_query("stDevP", ">=", source="price", target="price")
    assert _result_sets(g.gfql(query)) == _result_sets(g.gfql(query, engine="pandas"))


def test_graphblas_single_full_query_matches_two_step_scalar_reference() -> None:
    _require_python_graphblas()
    nodes = pd.DataFrame({
        "id": ["a", "b", "c", "d", "e", "f"],
        "degree": [1, 2, 2, 2, 1, 1],
    })
    edges = pd.DataFrame({"src": ["a", "b", "d", "e"], "dst": ["b", "c", "e", "f"]})
    g = _mk_graph(nodes, edges)
    single = (
        "GRAPH g1 = GRAPH { MATCH (n)-[e]-(m) WHERE n.degree >= $degree_cutoff } "
        "GRAPH g2 = GRAPH { USE g1 CALL graphistry.graphblas.pagerank.write("
        "{directed: false, params: {damping: 0.85}}) } "
        "GRAPH { USE g2 MATCH (s) WITH percentileCont(s.pagerank, $q) AS cutoff "
        "MATCH (n)-[e]-(m) WHERE n.pagerank >= cutoff }"
    )
    got = g.gfql(single, params={"degree_cutoff": 2.0, "q": 0.5})
    enriched = g.gfql(
        "GRAPH g1 = GRAPH { MATCH (n)-[e]-(m) WHERE n.degree >= $degree_cutoff } "
        "GRAPH { USE g1 CALL graphistry.graphblas.pagerank.write("
        "{directed: false, params: {damping: 0.85}}) }",
        params={"degree_cutoff": 2.0},
    )
    threshold = float(enriched._nodes["pagerank"].quantile(0.5))
    want = enriched.gfql(
        "GRAPH { MATCH (n)-[e]-(m) WHERE n.pagerank >= $cutoff }",
        params={"cutoff": threshold},
    )
    assert _result_sets(got) == _result_sets(want)


def test_integer_precision_guard_detects_signed_int64_minimum() -> None:
    edges = pd.DataFrame({"src": ["a", "b"], "dst": ["b", "c"]})
    nodes = pd.DataFrame({"id": ["a", "b", "c"], "score": [-2 ** 63, 0, 1]})
    g = _mk_graph(nodes, edges)
    # abs() before max() would flip -2**63 back to a negative number and miss it.
    with pytest.raises(GFQLValidationError, match="large integer property") as exc_info:
        g.gfql(_agg_query("avg", ">=", source="score", target="score"))
    assert exc_info.value.code == ErrorCode.E108


def test_nullable_integer_precision_guard_detects_signed_minimum() -> None:
    edges = pd.DataFrame({"src": ["a", "b"], "dst": ["b", "c"]})
    nodes = pd.DataFrame({
        "id": ["a", "b", "c"],
        "score": pd.array([-2 ** 63, None, 1], dtype="Int64"),
    })
    g = _mk_graph(nodes, edges)
    with pytest.raises(GFQLValidationError, match="large integer property") as exc_info:
        g.gfql(_agg_query("avg", ">=", source="score", target="score"))
    assert exc_info.value.code == ErrorCode.E108


def test_signed_minimum_guard_on_cross_property_source_and_target() -> None:
    edges = pd.DataFrame({"src": ["a", "b"], "dst": ["b", "c"]})
    signed_min_nodes = pd.DataFrame({
        "id": ["a", "b", "c"],
        "spread": [-2 ** 63, 0, 1],
        "score": [1.0, 2.0, 3.0],
    })
    g_source = _mk_graph(signed_min_nodes, edges)
    with pytest.raises(GFQLValidationError, match="large integer property"):
        g_source.gfql(_agg_query("avg", ">=", source="spread", target="score"))

    signed_min_target = pd.DataFrame({
        "id": ["a", "b", "c"],
        "spread": [1.0, 2.0, 3.0],
        "score": [-2 ** 63, 0, 1],
    })
    g_target = _mk_graph(signed_min_target, edges)
    with pytest.raises(GFQLValidationError, match="large integer property"):
        g_target.gfql(_agg_query("avg", ">=", source="spread", target="score"))


def test_signed_minimum_integer_threshold_against_float_target_declines() -> None:
    edges = pd.DataFrame({"src": ["a", "b"], "dst": ["b", "c"]})
    nodes = pd.DataFrame({
        "id": ["a", "b", "c"],
        "spread": [-2 ** 63, 0, 1],
        "score": [1.0, 2.0, 3.0],
    })
    g = _mk_graph(nodes, edges)
    with pytest.raises(GFQLValidationError, match="without losing precision"):
        g.gfql(_agg_query("min", ">=", source="spread", target="score"))


def test_signed_minimum_same_column_exact_order_paths_remain_allowed() -> None:
    edges = pd.DataFrame({"src": ["a", "b"], "dst": ["b", "c"]})
    nodes = pd.DataFrame({"id": ["a", "b", "c"], "score": [-2 ** 63, 0, 1]})
    g = _mk_graph(nodes, edges)

    # min/max keep exact integer thresholds.
    assert _selected_ids(g.gfql(_agg_query("min", ">=", source="score", target="score"))) == {"a", "b", "c"}
    assert _selected_ids(g.gfql(_agg_query("max", ">=", source="score", target="score"))) == {"c"}

    # Same-column percentileCont ordered comparisons use exact integer order statistics.
    assert _selected_ids(g.gfql(
        _agg_query("percentileCont", ">=", source="score", target="score", q=True),
        params={"q": 0.5},
    )) == {"b", "c"}
    # q=0.37: higher (>=, <) is 0; lower (>, <=) is the signed minimum itself.
    assert _selected_ids(g.gfql(
        _agg_query("percentileCont", ">=", source="score", target="score", q=True),
        params={"q": 0.37},
    )) == {"b", "c"}
    assert _selected_ids(g.gfql(
        _agg_query("percentileCont", "<=", source="score", target="score", q=True),
        params={"q": 0.37},
    )) == {"a"}
    assert _selected_ids(g.gfql(
        _agg_query("percentileDisc", ">=", source="score", target="score", q=True),
        params={"q": 0.5},
    )) == {"b", "c"}


def _to_pandas_frame(df):
    if df is None:
        return None
    if "pandas" in type(df).__module__:
        return df
    return df.to_pandas()


def _result_sets_any(result):
    nodes = _to_pandas_frame(result._nodes)
    edges = _to_pandas_frame(result._edges)
    node_ids = set(nodes["id"].tolist()) if nodes is not None else set()
    edge_pairs = (
        set(zip(edges["src"].tolist(), edges["dst"].tolist())) if edges is not None else set()
    )
    return node_ids, edge_pairs


def _selected_ids_any(result, alias: str = "n") -> set[str]:
    nodes = _to_pandas_frame(result._nodes)
    if nodes is None or len(nodes) == 0 or alias not in nodes.columns:
        return set()
    mask = nodes[alias].fillna(False).astype(bool)
    return set(nodes.loc[mask, "id"].tolist())


def _to_polars_graph(pd_graph, *, lazy: bool = False):
    import polars as pl
    import graphistry

    nodes = pl.from_pandas(pd_graph._nodes)
    edges = pl.from_pandas(pd_graph._edges)
    if lazy:
        nodes = nodes.lazy()
        edges = edges.lazy()
    return graphistry.nodes(nodes, "id").edges(edges, "src", "dst")


POLARS_SAFE_AGGREGATES = ["min", "max", "avg", "percentileDisc", "percentileCont", "stDev", "stDevP"]


@pytest.mark.parametrize("aggregate", POLARS_SAFE_AGGREGATES)
@pytest.mark.parametrize("op", OPERATORS)
def test_polars_aggregate_threshold_matches_pandas_oracle(aggregate: str, op: str) -> None:
    pytest.importorskip("polars")
    pd_graph = _skewed_graph()
    q = 0.5 if aggregate.startswith("percentile") else None
    params = {"q": q} if q is not None else {}
    query = _agg_query(aggregate, op, q=q is not None)

    pd_result = pd_graph.gfql(query, params=params, engine="pandas")
    pl_result = _to_polars_graph(pd_graph).gfql(query, params=params, engine="polars")

    assert _result_sets_any(pl_result) == _result_sets_any(pd_result)
    assert _selected_ids_any(pl_result) == _selected_ids_any(pd_result)


@pytest.mark.parametrize("aggregate", POLARS_SAFE_AGGREGATES)
def test_polars_lazy_aggregate_threshold_matches_eager(aggregate: str) -> None:
    pytest.importorskip("polars")
    pd_graph = _skewed_graph()
    q = 0.5 if aggregate.startswith("percentile") else None
    params = {"q": q} if q is not None else {}
    query = _agg_query(aggregate, ">=", q=q is not None)

    eager = _to_polars_graph(pd_graph).gfql(query, params=params, engine="polars")
    lazy = _to_polars_graph(pd_graph, lazy=True).gfql(query, params=params, engine="polars")
    assert _result_sets_any(lazy) == _result_sets_any(eager)
    assert _selected_ids_any(lazy) == _selected_ids_any(eager)


def test_polars_empty_nodes_threshold_reports_all_null() -> None:
    pytest.importorskip("polars")
    import polars as pl
    import graphistry

    nodes = pl.DataFrame({"id": [], "price": []}, schema={"id": pl.Utf8, "price": pl.Float64})
    edges = pl.DataFrame({"src": [], "dst": []}, schema={"src": pl.Utf8, "dst": pl.Utf8})
    g = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    with pytest.raises(GFQLValidationError, match="non-null"):
        g.gfql(_agg_query("avg", ">="), engine="polars")
    # percentileDisc builds the one-row global base; an empty part left-joins to null.
    with pytest.raises(GFQLValidationError, match="non-null"):
        g.gfql(
            _agg_query("percentileDisc", ">=", q=True),
            params={"q": 0.5},
            engine="polars",
        )


def test_polars_percentile_disc_uses_shared_l3_plan_single_global_key(monkeypatch) -> None:
    pytest.importorskip("polars")
    from graphistry.compute.gfql.lazy.engine.polars import row_pipeline

    calls = []
    real = row_pipeline._percentile_plan

    def spy(operands, keys, source, alias, func, q, dtype):
        calls.append((list(keys), source, alias, func, q))
        return real(operands, keys, source, alias, func, q, dtype)

    monkeypatch.setattr(row_pipeline, "_percentile_plan", spy)
    g = _to_polars_graph(_skewed_graph())
    g.gfql(_agg_query("percentileDisc", ">=", q=True), params={"q": 0.5}, engine="polars")
    assert len(calls) == 1
    keys, source, alias, func, q = calls[0]
    assert len(keys) == 1 and keys[0].startswith("__gfql_threshold_key__")
    assert source == "price" and func == "percentiledisc" and q == 0.5
    assert alias == "__gfql_threshold_value__"


def test_polars_threshold_resolves_with_one_native_collect(monkeypatch) -> None:
    pytest.importorskip("polars")
    import polars as pl
    import graphistry
    from graphistry.compute.gfql import lazy
    import graphistry.compute.gfql_unified as unified

    calls = []
    real = lazy.collect

    def spy(lf, **kwargs):
        calls.append(1)
        return real(lf, **kwargs)

    monkeypatch.setattr(lazy, "collect", spy)
    g = _to_polars_graph(_skewed_graph())

    avg_compiled = compile_cypher_query(parse_cypher(
        "GRAPH { MATCH (s) WITH avg(s.price) AS cutoff MATCH (n)-[e]-(m) WHERE n.price >= cutoff }"
    ))
    avg_chain = unified._resolve_deferred_node_thresholds(
        g, avg_compiled.chain, avg_compiled.graph_residual_filters, engine="polars",
    )
    assert len(calls) == 1
    assert avg_chain.chain[0].filter_dict["price"].val == 37.5

    calls.clear()
    disc_compiled = compile_cypher_query(parse_cypher(
        "GRAPH { MATCH (s) WITH percentileDisc(s.price, 0.5) AS cutoff "
        "MATCH (n)-[e]-(m) WHERE n.price >= cutoff }"
    ))
    disc_chain = unified._resolve_deferred_node_thresholds(
        g, disc_compiled.chain, disc_compiled.graph_residual_filters, engine="polars",
    )
    assert len(calls) == 1
    assert disc_chain.chain[0].filter_dict["price"].val == 20.0

    calls.clear()
    int_graph = graphistry.nodes(
        pl.DataFrame({"id": ["a", "b"], "score": [1, 2]}), "id",
    ).edges(pl.DataFrame({"src": ["a"], "dst": ["b"]}), "src", "dst")
    int_compiled = compile_cypher_query(parse_cypher(
        "GRAPH { MATCH (s) WITH avg(s.score) AS cutoff MATCH (n)-[e]-(m) WHERE n.score >= cutoff }"
    ))
    unified._resolve_deferred_node_thresholds(
        int_graph, int_compiled.chain, int_compiled.graph_residual_filters, engine="polars",
    )
    assert len(calls) == 2  # one mean + one shared min/max bound plan


def test_polars_precision_guard_declines_signed_int64_minimum() -> None:
    pytest.importorskip("polars")
    import polars as pl
    import graphistry

    nodes = pl.DataFrame({"id": ["a", "b", "c"], "score": [-2 ** 63, 0, 1]})
    edges = pl.DataFrame({"src": ["a", "b"], "dst": ["b", "c"]})
    g = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    with pytest.raises(GFQLValidationError, match="large integer property"):
        g.gfql(_agg_query("avg", ">=", source="score", target="score"), engine="polars")


def test_polars_missing_and_nonnumeric_properties_rejected() -> None:
    pytest.importorskip("polars")
    import polars as pl
    import graphistry

    nodes = pl.DataFrame({"id": ["a", "b"], "price": [1.0, 2.0], "name": ["x", "y"]})
    edges = pl.DataFrame({"src": ["a"], "dst": ["b"]})
    g = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    with pytest.raises(GFQLValidationError, match="integer or float"):
        g.gfql(_agg_query("avg", ">=", source="name", target="price"), engine="polars")
    with pytest.raises(GFQLValidationError, match="integer or float"):
        g.gfql(_agg_query("min", ">=", source="price", target="name"), engine="polars")
    with pytest.raises(GFQLValidationError, match="missing from the target graph nodes"):
        g.gfql(_agg_query("avg", ">=", source="absent", target="price"), engine="polars")
    with pytest.raises(GFQLValidationError, match="missing from the target graph nodes"):
        g.gfql(_agg_query("min", ">=", source="price", target="absent"), engine="polars")


def test_polars_gpu_resolver_sets_gpu_target_before_collect(monkeypatch) -> None:
    pytest.importorskip("polars")
    from graphistry.compute.gfql import lazy
    import graphistry.compute.gfql_unified as unified

    seen = []

    def pinned_collect(lf, **kwargs):
        seen.append(lazy.active_target())
        raise NotImplementedError("pinned: no GPU collect in unit test")

    monkeypatch.setattr(lazy, "collect", pinned_collect)
    monkeypatch.setattr(unified, "_require_polars_threshold_stack", lambda engine: None)

    g = _to_polars_graph(_skewed_graph())
    compiled = compile_cypher_query(parse_cypher(
        "GRAPH { MATCH (s) WITH avg(s.price) AS cutoff MATCH (n)-[e]-(m) WHERE n.price >= cutoff }"
    ))
    with pytest.raises(NotImplementedError):
        unified._resolve_deferred_node_thresholds(
            g, compiled.chain, compiled.graph_residual_filters, engine="polars-gpu",
        )
    assert seen == [lazy.ExecutionTarget.GPU]

    seen.clear()
    with pytest.raises(NotImplementedError):
        unified._resolve_deferred_node_thresholds(
            g, compiled.chain, compiled.graph_residual_filters, engine="polars",
        )
    assert seen == [lazy.ExecutionTarget.CPU]


def test_polars_gpu_dependency_error_before_any_collect() -> None:
    pytest.importorskip("polars")
    import importlib.util

    if importlib.util.find_spec("cudf_polars") is not None:
        pytest.skip("cudf_polars installed; missing-dependency path is not reachable")
    g = _to_polars_graph(_skewed_graph())
    with pytest.raises(ImportError, match="cudf_polars"):
        g.gfql(_agg_query("avg", ">="), engine="polars-gpu")


@pytest.mark.parametrize("dtype", ["Int64", "UInt64"])
@pytest.mark.parametrize("mode", ["higher", "lower"])
@pytest.mark.parametrize("q", [0.0, 0.07, 0.5, 1.0])
def test_polars_percentile_rank_boundary(dtype, mode, q):
    pl = pytest.importorskip("polars")
    from graphistry.compute.gfql.lazy.engine.polars.row_pipeline import _percentile_plan
    from graphistry.compute.gfql.lazy import collect

    start = 2**53 + 1 if dtype == "Int64" else 2**63 + 1
    values = [start + i for i in range(100, -1, -1)]
    frame = pl.DataFrame({"v": pl.Series(values + [None], dtype=getattr(pl, dtype))})
    operand = frame.lazy().with_columns(pl.lit(0).alias("k"))
    result = collect(_percentile_plan(
        operand, ["k"], "v", "p", "percentilecont", q, frame.schema["v"], interpolation=mode,
    ))
    expected = pd.Series(values, dtype=dtype).quantile(q, interpolation=mode)
    assert result.schema["p"] == frame.schema["v"]
    assert result["p"].item() == int(expected)


@pytest.mark.parametrize("q", [0.1, 0.3, 0.5, 0.7, 0.9])
@pytest.mark.parametrize("dtype", ["Float32", "Float64"])
def test_polars_linear_rounding(dtype, q):
    pl = pytest.importorskip("polars")
    from graphistry.compute.gfql_unified import _PolarsNodeThresholdColumn

    frame = pl.DataFrame({"v": pl.Series([-0.7, 0.2, None], dtype=getattr(pl, dtype))})
    column = _PolarsNodeThresholdColumn(frame, "v", frame.schema["v"], "float")
    expected = pd.Series([-0.7, 0.2], dtype=dtype.lower()).quantile(q)
    assert column._percentile("percentilecont", q) == expected


@pytest.mark.parametrize("op,expected", [(">=", {"b"}), ("<", {"a"}), (">", {"b"}), ("<=", {"a"})])
def test_polars_percentile_cont_exact_large_integer(op, expected):
    pytest.importorskip("polars")
    nodes = pd.DataFrame({"id": ["a", "b"], "score": [2**53 + 1, 2**53 + 3]})
    graph = _to_polars_graph(_mk_graph(nodes, pd.DataFrame({"src": ["a"], "dst": ["b"]})))
    query = _agg_query("percentileCont", op, source="score", target="score", q=True)
    assert _selected_ids_any(graph.gfql(query, params={"q": 0.5}, engine="polars")) == expected


@pytest.mark.parametrize("aggregate", ["percentileCont", "percentileDisc", "stDev", "stDevP"])
def test_polars_threshold_reversed_native_operator(aggregate, monkeypatch):
    pytest.importorskip("polars")
    from graphistry.compute.gfql.lazy.engine.polars import row_pipeline

    graph = _skewed_graph()
    percentile = aggregate.startswith("percentile")
    query = _agg_query(aggregate, ">=", q=percentile).replace("n.price >= cutoff", "cutoff <= n.price")
    params = {"q": 0.37} if percentile else {}
    expected = graph.gfql(query, params=params, engine="pandas")
    helper = "_percentile_plan" if percentile else "_agg_expr"
    original = getattr(row_pipeline, helper)
    calls = []

    def spy(*args, **kwargs):
        calls.append(args[4] if percentile else args[0])
        return original(*args, **kwargs)

    monkeypatch.setattr(row_pipeline, helper, spy)
    result = _to_polars_graph(graph).gfql(query, params=params, engine="polars")
    assert calls == [aggregate.lower()]
    assert _selected_ids_any(result) == _selected_ids_any(expected)


@pytest.mark.parametrize("func", ["stdev", "stdevp"])
@pytest.mark.parametrize("values", [[], [None, float("nan")], [None, 3.0], [1.0, None, 3.0]])
def test_polars_stdev_nonnull_identity(func, values):
    pl = pytest.importorskip("polars")
    from graphistry.compute.gfql_unified import _PolarsNodeThresholdColumn

    frame = pl.DataFrame({"v": pl.Series(values, dtype=pl.Float64)})
    accessor = _PolarsNodeThresholdColumn(frame.lazy(), "v", pl.Float64, "float")
    expected = (math.sqrt(2) if func == "stdev" else 1.0) if len(values) == 3 else 0.0
    assert accessor.stdev(func) == pytest.approx(expected)


EDGES_ONLY_SRC = [0, 1, 1, 3]
EDGES_ONLY_DST = [1, 3, 3, 2]
EDGES_ONLY_CUTOFF_QUERY = (
    "GRAPH { MATCH (s) WITH max(s.id) AS cutoff MATCH (n)-[e]-(m) WHERE n.id >= cutoff }"
)


class _GpuWorkSentinel(AssertionError):
    pass


def _edges_only_polars_graph(*, lazy: bool):
    import polars as pl
    import graphistry

    edges = pl.DataFrame(
        {"src": EDGES_ONLY_SRC, "dst": EDGES_ONLY_DST},
        schema={"src": pl.Int64, "dst": pl.Int64},
    )
    frame = edges.lazy() if lazy else edges
    return graphistry.bind(node="id").edges(frame, "src", "dst"), frame


@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
def test_polars_gpu_cutoff_missing_nodes_declines_before_materialize(monkeypatch, lazy: bool) -> None:
    pytest.importorskip("polars")
    import importlib.util
    from graphistry.compute.ComputeMixin import ComputeMixin
    from graphistry.compute.gfql import lazy as gfql_lazy
    import graphistry.compute.gfql_unified as unified

    dependency_probes = []
    real_find_spec = importlib.util.find_spec

    def fake_find_spec(name, package=None):
        if name == "cudf_polars":
            dependency_probes.append(name)
            return object()
        return real_find_spec(name, package)

    monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)

    def _deny_materialize(self, *args, **kwargs):
        raise _GpuWorkSentinel("implicit materialize_nodes under polars-gpu")

    def _deny_collect(*args, **kwargs):
        raise _GpuWorkSentinel("collect under polars-gpu")

    def _deny_reduction(*args, **kwargs):
        raise _GpuWorkSentinel("threshold reduction after missing-node decision")

    def _deny_chain(*args, **kwargs):
        raise _GpuWorkSentinel("chain or fallback after missing-node decision")

    monkeypatch.setattr(ComputeMixin, "materialize_nodes", _deny_materialize)
    monkeypatch.setattr(gfql_lazy, "collect", _deny_collect)
    monkeypatch.setattr(unified, "_polars_node_aggregate_threshold", _deny_reduction)
    monkeypatch.setattr(unified, "_chain_dispatch", _deny_chain)

    g, frame = _edges_only_polars_graph(lazy=lazy)
    before_nodes, before_edges = g._nodes, g._edges

    with pytest.raises(NotImplementedError) as exc_info:
        g.gfql(EDGES_ONLY_CUTOFF_QUERY, engine="polars-gpu")

    message = str(exc_info.value)
    assert "polars-gpu graph aggregate cutoffs require explicitly bound nodes" in message
    assert "bind a node table before the query" in message
    assert dependency_probes == ["cudf_polars"]
    assert gfql_lazy.active_target() is gfql_lazy.ExecutionTarget.CPU
    assert g._nodes is before_nodes
    assert g._edges is before_edges
    assert g._edges is frame


@pytest.mark.parametrize("mode", ["polars-eager", "polars-lazy", "pandas"])
def test_edges_only_graph_cutoff_cpu_modes(mode: str) -> None:
    pytest.importorskip("polars")
    import polars as pl
    import graphistry

    if mode == "pandas":
        g = graphistry.bind(node="id").edges(
            pd.DataFrame({"src": EDGES_ONLY_SRC, "dst": EDGES_ONLY_DST}), "src", "dst",
        )
        engine = "pandas"
    else:
        pl_edges = pl.DataFrame(
            {"src": EDGES_ONLY_SRC, "dst": EDGES_ONLY_DST},
            schema={"src": pl.Int64, "dst": pl.Int64},
        )
        frame = pl_edges.lazy() if mode == "polars-lazy" else pl_edges
        g = graphistry.bind(node="id").edges(frame, "src", "dst")
        engine = "polars"

    result = g.gfql(EDGES_ONLY_CUTOFF_QUERY, engine=engine)
    nodes = _to_pandas_frame(result._nodes)
    out_edges = _to_pandas_frame(result._edges)
    assert nodes is not None and out_edges is not None
    assert sorted(nodes["id"].tolist()) == [1, 2, 3]
    assert nodes["n"].dtype == bool
    assert sorted(nodes.loc[nodes["n"], "id"].tolist()) == [3]
    pairs = sorted(zip(out_edges["src"].tolist(), out_edges["dst"].tolist()))
    assert pairs == [(1, 3), (1, 3), (3, 2)]
