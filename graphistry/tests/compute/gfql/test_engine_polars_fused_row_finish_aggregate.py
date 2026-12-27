"""Fused aggregate: the ROW_FINISH collect may carry a count-by-key suffix.

The fused route reads the shared suffix descriptor (``row_finish_suffix``), the same
parse the plan-order predicate consumes. It fuses only when the final ORDER BY covers
the group key, conforms its counts to the shared aggregate dtype contract, and records
a distinct decline reason for every way the suffix can fail to qualify.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pl = pytest.importorskip("polars")

import graphistry  # noqa: E402
from graphistry.compute.ast import ASTCall, call, e_forward, n, serialize_binding_ops
from graphistry.compute.gfql.lazy.engine.polars import row_finish_suffix as suffix_mod
from graphistry.compute.gfql.lazy.engine.polars.row_finish_suffix import (
    ColumnRef,
    CountAggregate,
    RowFinishAggregate,
    RowFinishSuffixDecline,
    parse_row_finish_suffix,
)
from graphistry.tests.compute.gfql.engagement import assert_fast_path
from graphistry.tests.compute.gfql.routes.switch import routes_off
from graphistry.tests.gpu_lanes import CUDF_LANE, POLARS_GPU_LANE

ROUTE = "polars-row-finish-aggregate"
SEAM = "row_finish_aggregate_fused"

BASE = (
    'MATCH (a)-[r1]->(b)-[r2]->(c) WHERE (r1.FlightDate = r2.FlightDate) '
    'AND (r1.CRSArrTime + 100 <= r2.CRSDepTime) AND (a.kind = "X") '
)
Q1 = BASE + 'WITH r1.Month AS month, count(*) AS n RETURN month, n ORDER BY month'
Q_DESC = BASE + 'WITH r1.Month AS month, count(*) AS n RETURN month, n ORDER BY month DESC'
Q_TWO_KEY_ASC = BASE + 'WITH r1.Month AS month, count(*) AS n RETURN month, n ORDER BY month, n'
Q_TWO_KEY_DESC = BASE + 'WITH r1.Month AS month, count(*) AS n RETURN month, n ORDER BY n DESC, month ASC'
Q_COUNTCOL = BASE + 'WITH r1.Month AS month, count(r1.ArrTime) AS n RETURN month, n ORDER BY month'
Q_REORDER = BASE + 'WITH r1.Month AS month, count(*) AS n RETURN n, month ORDER BY month'
Q_RENAME = BASE + 'WITH r1.Month AS month, count(*) AS n RETURN month AS m, n ORDER BY m'
Q_SUM = BASE + 'WITH r1.Month AS month, sum(r1.CRSArrTime) AS total RETURN month, total ORDER BY month'
Q_EXPR_WITH = BASE + 'WITH r1.Month + 1 AS month, count(*) AS n RETURN month, n ORDER BY month'
Q_COLLECT = BASE + 'WITH r1.Month AS month, collect(r1.ArrTime) AS vals RETURN month, vals ORDER BY month'
Q_ORDER_EXPR = BASE + 'WITH r1.Month AS month, count(*) AS n RETURN month, n ORDER BY month + 1'
Q_LIMIT = Q1 + " LIMIT 3"
Q_NO_ORDER = BASE + 'WITH r1.Month AS month, count(*) AS n RETURN month, n'
Q_ORDER_COUNT_ONLY = BASE + 'WITH r1.Month AS month, count(*) AS n RETURN month, n ORDER BY n DESC'
Q_ORDER_NON_KEY = BASE + 'WITH r1.Month AS month, count(*) AS n RETURN month, n ORDER BY n'

FUSED_QUERIES = [Q1, Q_DESC, Q_TWO_KEY_ASC, Q_TWO_KEY_DESC, Q_COUNTCOL, Q_REORDER, Q_RENAME]
DECLINED_QUERIES = [
    Q_SUM, Q_EXPR_WITH, Q_COLLECT, Q_ORDER_EXPR, Q_LIMIT,
    Q_NO_ORDER, Q_ORDER_COUNT_ONLY, Q_ORDER_NON_KEY,
]
PARITY_CASES = FUSED_QUERIES + DECLINED_QUERIES


def _graph():
    rng = np.random.default_rng(11)
    n_nodes, n_edges = 30, 600
    src = np.where(rng.random(n_edges) < 0.5, 0, rng.integers(1, n_nodes, n_edges))
    dst = rng.integers(1, n_nodes, n_edges)
    months = rng.integers(1, 5, n_edges).astype(object)
    months[::17] = None
    arr = rng.integers(0, 400, n_edges).astype(object)
    arr[::13] = None
    edges = pd.DataFrame({
        "s": src.astype(int),
        "d": dst.astype(int),
        "Month": months,
        "Year": np.full(n_edges, 2020, dtype=int),
        "CRSArrTime": rng.integers(0, 400, n_edges),
        "CRSDepTime": rng.integers(0, 400, n_edges),
        "ArrTime": arr,
        "DepTime": rng.integers(0, 400, n_edges),
        "FlightDate": [f"2020-0{m}-01" if m is not None else None for m in months],
    })
    nodes = pd.DataFrame({
        "id": list(range(n_nodes)),
        "airportId": [str(i) for i in range(n_nodes)],
        "kind": ["X" if i % 3 == 0 else "Y" for i in range(n_nodes)],
    })
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


def _graph_for(engine):
    if engine != "cudf":
        return _graph()
    cudf = pytest.importorskip("cudf")
    import polars as _pl

    g = _graph()  # pandas-backed: Month is an object column (int + None)
    # Typed cuDF fixtures via Arrow: cudf.from_pandas on that object column raises
    # MixedTypeError before the query runs (fixture defect, not a product one).
    nodes = cudf.DataFrame.from_arrow(_pl.from_pandas(g._nodes).to_arrow())
    edges = cudf.DataFrame.from_arrow(_pl.from_pandas(g._edges).to_arrow())
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


def _cell(v):
    """Null-aware cell key: None/NaN/NaT compare equal (NaN != NaN is not a parity diff)."""
    if v is None:
        return "<null>"
    try:
        if pd.isna(v):
            return "<null>"
    except (TypeError, ValueError):
        pass
    return str(v)


def _row_finish_collects(graph, query):
    from graphistry.compute.gfql import lazy
    seen = []
    orig = lazy.collect

    def spy(lf, *args, **kwargs):
        out = orig(lf, *args, **kwargs)
        if kwargs.get("site") is lazy.CpuCollectSite.ROW_FINISH:
            seen.append({"height": out.height, "columns": list(out.columns)})
        return out

    lazy.collect = spy
    try:
        graph.gfql(query, engine="polars")
    finally:
        lazy.collect = orig
    return seen


def _rows_for(engine, query):
    out = _graph_for(engine).gfql(query, engine=engine)._nodes
    if engine in ("polars", "polars-gpu"):
        recs = out.to_dicts()
    elif engine == "cudf":
        recs = out.to_pandas().to_dict("records")
    else:
        recs = out.to_dict("records")
    return sorted(tuple((k, _cell(v)) for k, v in sorted(r.items())) for r in recs)


def _fusion_reason(query, engine="polars"):
    from graphistry.compute.gfql.index.api import index_trace
    with index_trace() as steps:
        _graph_for(engine).gfql(query, engine=engine)
    reasons = [s.get("reason") for s in steps if s.get("seam") == SEAM]
    assert reasons, "the fused seam was never consulted"
    return reasons[-1]


@pytest.mark.route_engaged(ROUTE)
def test_q1_shape_aggregates_inside_row_finish_collect():
    seen = _row_finish_collects(_graph(), Q1)
    assert seen, "expected a ROW_FINISH collect"
    assert set(seen[0]["columns"]) == {"month", "n"}
    assert seen[0]["height"] <= 10


@pytest.mark.route_engaged(ROUTE)
def test_route_engagement_is_pinned_by_gfql_explain():
    g = _graph()
    for query in FUSED_QUERIES:
        assert_fast_path(g, query, SEAM, served=True, engine="polars")
    for query in DECLINED_QUERIES:
        assert_fast_path(g, query, SEAM, served=False, engine="polars")


@pytest.mark.parametrize("query", FUSED_QUERIES)
def test_fused_count_schema_matches_the_non_fused_path(query):
    """Counts land on the shared contract dtype (Int64), not Polars' UInt32 kernel dtype."""
    import polars as pl
    from graphistry.tests.compute.gfql.routes.switch import routes_off

    with routes_off([ROUTE]):
        plain = _graph().gfql(query, engine="polars")._nodes
    fused = _graph().gfql(query, engine="polars")._nodes
    assert fused.schema == plain.schema, query
    counts = [name for name in fused.schema if name in ("n", "total")]
    assert counts, query
    for name in counts:
        assert fused.schema[name] == pl.Int64, (query, name, fused.schema)


ORDER_CASES = [
    pytest.param(Q1, True, marks=pytest.mark.route_engaged(ROUTE)),
    pytest.param(Q_DESC, True, marks=pytest.mark.route_engaged(ROUTE)),
    pytest.param(Q_TWO_KEY_ASC, True, marks=pytest.mark.route_engaged(ROUTE)),
    pytest.param(Q_TWO_KEY_DESC, True, marks=pytest.mark.route_engaged(ROUTE)),
    pytest.param(Q_RENAME, True, marks=pytest.mark.route_engaged(ROUTE)),
    pytest.param(Q_NO_ORDER, False),
    pytest.param(Q_ORDER_COUNT_ONLY, False),
    pytest.param(Q_ORDER_NON_KEY, False),
]


@pytest.mark.parametrize("query,served", ORDER_CASES)
def test_order_is_deterministic_over_30_runs(query, served):
    """The fused sort is the suffix's own ORDER BY, and it covers the group key.

    A suffix whose ORDER BY does not cover the key (or is absent) must decline, because the
    fused group_by has no maintain_order and tied groups would otherwise be free to move.
    """
    from graphistry.compute.gfql_unified import gfql_clear_caches

    assert_fast_path(_graph(), query, SEAM, served=served, engine="polars")
    digests = set()
    for _ in range(30):
        gfql_clear_caches()
        out = _graph().gfql(query, engine="polars")._nodes
        digests.add(tuple(out.rows()))
    assert len(digests) == 1, (query, len(digests))


DECLINE_REASONS = [
    (Q_NO_ORDER, "no final ORDER BY"),
    (Q_ORDER_COUNT_ONLY, "ORDER BY does not cover the group key"),
    (Q_ORDER_NON_KEY, "ORDER BY does not cover the group key"),
    (Q_SUM, "is not count"),
    (Q_COLLECT, "is not count"),
    (Q_EXPR_WITH, "with_ aliases a non-column expression"),
    (Q_ORDER_EXPR, "projection item is not a plain column"),
    (Q_LIMIT, "ops after the final ORDER BY"),
]


@pytest.mark.parametrize("query,reason", DECLINE_REASONS)
def test_each_decline_reports_its_own_reason(query, reason):
    assert reason in _fusion_reason(query), (query, _fusion_reason(query))


@pytest.mark.parametrize("query", PARITY_CASES)
def test_fused_or_declined_answers_match_pandas(query):
    assert _rows_for("polars", query) == _rows_for("pandas", query)


ENGINES = [
    "pandas", "polars",
    pytest.param("cudf", marks=pytest.mark.skipif(not CUDF_LANE, reason="requires TEST_CUDF=1")),
    pytest.param("polars-gpu", marks=pytest.mark.skipif(not POLARS_GPU_LANE, reason="requires TEST_POLARS_GPU=1")),
]


@pytest.mark.parametrize("engine", ENGINES)
def test_engine_parity_on_the_changed_shapes(engine):
    for query in PARITY_CASES:
        assert _rows_for(engine, query) == _rows_for("pandas", query), (engine, query)


@pytest.mark.skipif(not CUDF_LANE, reason="requires TEST_CUDF=1")
def test_cudf_null_group_key_kind_matches_pandas():
    """Record cuDF's null representation for the null month key against pandas.

    Both sides must report the same null cells, and the same null kind (NaN vs None): a
    kind difference is a parity finding, not a comparison detail.
    """
    cudf = pytest.importorskip("cudf")
    del cudf
    cu = _graph_for("cudf").gfql(Q1, engine="cudf")._nodes.to_pandas()
    pa = _graph().gfql(Q1, engine="pandas")._nodes
    assert cu["month"].isna().tolist() == pa["month"].isna().tolist()
    cu_kinds = {type(v).__name__ for v in cu["month"].tolist() if pd.isna(v)}
    pa_kinds = {type(v).__name__ for v in pa["month"].tolist() if pd.isna(v)}
    assert cu_kinds == pa_kinds, (cu_kinds, pa_kinds)


@pytest.mark.skipif(not POLARS_GPU_LANE, reason="requires TEST_POLARS_GPU=1 and cudf-polars")
def test_gpu_target_serves_the_fused_route_and_matches_pandas():
    g = _graph_for("polars-gpu")
    assert_fast_path(g, Q1, SEAM, served=True, engine="polars-gpu")
    assert _rows_for("polars-gpu", Q1) == _rows_for("pandas", Q1)


@pytest.mark.skipif(not POLARS_GPU_LANE, reason="requires TEST_POLARS_GPU=1")
def test_gpu_declined_fused_collect_retries_per_operator(monkeypatch):
    engine = "polars-gpu"
    from graphistry.compute.gfql import lazy
    from graphistry.compute.gfql.index.api import index_trace

    original = lazy.collect
    attempts = []

    def decline_first(plan, *args, **kwargs):
        if kwargs.get("site") is lazy.CpuCollectSite.ROW_FINISH:
            attempts.append(plan)
            if len(attempts) == 1:
                raise NotImplementedError("declined fused count")
        return original(plan, *args, **kwargs)

    monkeypatch.setattr(lazy, "collect", decline_first)

    with index_trace() as steps:
        actual = _rows_for(engine, Q1)
    assert len(attempts) >= 2
    assert actual == _rows_for("pandas", Q1)
    assert any(step.get("seam") == SEAM and step.get("served") is False for step in steps)


@pytest.mark.parametrize("gpu_target", [
    pytest.param(True, marks=pytest.mark.route_engaged(ROUTE)),
    # The CPU exception reaches the outer planner, which retries without the skip.
    pytest.param(False, marks=pytest.mark.route_engaged("bindings-skip-traversal")),
])
def test_only_gpu_refusal_records_a_fused_plan_decline(monkeypatch, gpu_target):
    """Exercise the refusal decision on CPU, including the outer planner's retry."""
    from graphistry.compute.gfql import lazy
    from graphistry.compute.gfql.index.api import index_trace

    collect = lazy.collect
    target = lazy.active_target
    refused = []

    def decline_once(plan, *args, **kwargs):
        if kwargs.get("site") is lazy.CpuCollectSite.ROW_FINISH and not refused:
            refused.append(True)
            if gpu_target:
                # Only the refusal handler sees a GPU target. Real collects stay on CPU.
                def gpu_once():
                    monkeypatch.setattr(lazy, "active_target", target)
                    return lazy.ExecutionTarget.GPU

                monkeypatch.setattr(lazy, "active_target", gpu_once)
            raise NotImplementedError("declined fused count")
        return collect(plan, *args, **kwargs)

    monkeypatch.setattr(lazy, "collect", decline_once)
    with index_trace() as steps:
        actual = _rows_for("polars", Q1)
    assert refused and actual == _rows_for("pandas", Q1)
    declined = any(step.get("seam") == SEAM and step.get("served") is False
                   and step.get("reason") == "the engine declined the fused plan" for step in steps)
    assert declined is gpu_target
    if not gpu_target:
        refused.clear()
        with routes_off(["bindings-skip-traversal"]), pytest.raises(NotImplementedError, match="declined fused count"):
            _rows_for("polars", Q1)


def _fused_calls(agg=("n", "count"), projection=(("month", "month"), ("n", "n")),
                 order=(("month", "asc"),), with_items=(("month", "r1.Month"),),
                 second_agg=False, drop_order=False, key_prefixes=None):
    calls = [
        ASTCall("rows", {"binding_ops": [{}]}),
        ASTCall("where_rows", {"expr": "r1.FlightDate = r2.FlightDate"}),
        ASTCall("with_", {"items": [list(i) for i in with_items], "extend": True}),
        ASTCall("group_by", {"keys": ["month"], "aggregations": [list(agg)],
                             **({"key_prefixes": key_prefixes} if key_prefixes else {})}),
    ]
    if second_agg:
        calls.append(ASTCall("group_by", {"keys": ["month"], "aggregations": [["total", "sum", "n"]]}))
    calls.append(ASTCall("select", {"items": [list(i) for i in projection]}))
    if not drop_order:
        calls.append(ASTCall("order_by", {"keys": [list(k) for k in order]}))
    return calls


def _parsed(calls):
    return parse_row_finish_suffix(calls, 0)


@pytest.mark.route_engaged(ROUTE)
def test_suffix_descriptor_accepts_the_covering_count_shape():
    parsed = _parsed(_fused_calls())
    assert isinstance(parsed, RowFinishAggregate)
    assert parsed.key == ColumnRef(alias=None, column="month")
    assert parsed.key_output == "month"
    assert parsed.aggregates == (CountAggregate(output="n", kind="count", input_column=None),)
    assert parsed.order == (("month", True),)
    assert parsed.end_index == len(_fused_calls())
    counted = _parsed(_fused_calls(agg=("n", "count", "r1.ArrTime")))
    assert isinstance(counted, RowFinishAggregate)
    assert counted.aggregates[0].input_column == ColumnRef(alias="r1", column="ArrTime")
    renamed = _parsed(_fused_calls(projection=(("m", "month"), ("n", "n")), order=(("m", "asc"),)))
    assert isinstance(renamed, RowFinishAggregate) and renamed.key_output == "m"
    descending = _parsed(_fused_calls(order=(("month", "desc"),)))
    assert isinstance(descending, RowFinishAggregate) and descending.order == (("month", False),)


@pytest.mark.parametrize("kwargs,reason", [
    ({"agg": ("n", "count_distinct", "r1.ArrTime")}, "is not count"),
    ({"agg": ("n", "collect", "r1.ArrTime")}, "is not count"),
    ({"agg": ("total", "sum", "r1.ArrTime")}, "is not count"),
    ({"second_agg": True}, "ops after the group_by are not a plain projection or final ORDER BY"),
    ({"with_items": (("month", "r1.Month + 1"),)}, "with_ aliases a non-column expression"),
    ({"with_items": (("month", "r1.Month"), ("month", "r1.ArrTime"))}, "with_ reuses an output alias"),
    ({"projection": (("month", "month"), ("n", "n"), ("n", "n"))}, "projection reuses an output alias"),
    ({"order": (("month + 1", "asc"),)}, "order_by key is not a plain column"),
    ({"order": (("month", "down"),)}, "order_by item is not a plain column with a direction"),
    ({"order": (("n", "asc"),)}, "ORDER BY does not cover the group key"),
    ({"drop_order": True}, "no final ORDER BY"),
    ({"key_prefixes": ["r1."]}, "group_by carries 'key_prefixes'"),
])
def test_suffix_descriptor_declines_with_its_own_reason(kwargs, reason):
    parsed = _parsed(_fused_calls(**kwargs))
    assert isinstance(parsed, RowFinishSuffixDecline)
    assert reason in parsed.reason, parsed.reason


@pytest.mark.route_engaged(ROUTE, "polars-order-insensitive")
def test_suffix_descriptor_and_plan_order_predicate_agree():
    """Both routes read one parse, so a suffix cannot be order-insensitive yet unfusable."""
    from graphistry.compute.gfql.lazy.engine.polars import chain as pchain

    for kwargs in ({}, {"agg": ("n", "count", "r1.ArrTime")},
                   {"projection": (("m", "month"), ("n", "n")), "order": (("m", "asc"),)},
                   {"order": (("n", "asc"),)}, {"drop_order": True}):
        calls = _fused_calls(**kwargs)
        parsed = parse_row_finish_suffix(calls, 0)
        assert pchain._rows_order_unobserved(calls, 0) is isinstance(parsed, RowFinishAggregate)
        assert (pchain._fused_row_finish_aggregate(calls, 0) is not None) is isinstance(parsed, RowFinishAggregate)
    assert suffix_mod.RowFinishAggregate is RowFinishAggregate


WHOLE_VARIABLE_KEYS = [
    BASE + "WITH r1, count(*) AS n RETURN n ORDER BY n",
    BASE + "WITH b, count(*) AS n RETURN n ORDER BY n",
    BASE + "WITH a, count(*) AS n RETURN a.kind AS kind, n ORDER BY kind, n",
]


@pytest.mark.route_engaged(ROUTE)
@pytest.mark.parametrize("query", WHOLE_VARIABLE_KEYS)
def test_whole_variable_group_key_declines(query):
    assert_fast_path(_graph(), query, SEAM, served=False, engine="polars")
    assert _rows_for("polars", query) == _rows_for("pandas", query)


@pytest.mark.route_engaged(ROUTE)
def test_group_by_over_prefixed_columns_declines_and_keeps_every_group():
    """``key_prefixes`` adds group columns, so two edges with one key are still two groups."""
    ops = [n(), e_forward(name="r1"), n()]
    query = [
        call("rows", {"binding_ops": serialize_binding_ops(ops)}),
        call("with_", {"items": [("year", "r1.Year")], "extend": True}),
        call("group_by", {"keys": ["year"], "aggregations": [("n", "count")], "key_prefixes": ["r1."]}),
        call("select", {"items": [("year", "year"), ("n", "n")]}),
        call("order_by", {"keys": [("year", "asc"), ("n", "asc")]}),
    ]
    assert_fast_path(_graph(), query, SEAM, served=False, engine="polars")
    expected = _rows_for("pandas", query)
    assert len(expected) > 100  # one group per distinct edge, not one per year
    assert _rows_for("polars", query) == expected


@pytest.mark.route_engaged(ROUTE)
def test_where_rows_filter_dict_beside_expr_is_not_dropped():
    """The suffix parse reads ``expr`` only, so a ``filter_dict`` beside it must keep the fused route out."""
    edges = _graph()._edges
    kept = edges[edges.CRSArrTime < 300].DepTime
    value = int(kept.mode()[0])
    ops = [n(), e_forward(name="r1"), n()]
    query = [
        call("rows", {"binding_ops": serialize_binding_ops(ops)}),
        call("where_rows", {"expr": "r1.CRSArrTime < 300", "filter_dict": {"r1.DepTime": value}}),
        call("with_", {"items": [("year", "r1.Year")], "extend": True}),
        call("group_by", {"keys": ["year"], "aggregations": [("n", "count")]}),
        call("order_by", {"keys": [("year", "asc")]}),
    ]
    assert_fast_path(_graph(), query, SEAM, served=False, engine="polars")
    expected = _rows_for("pandas", query)
    both_filters = int((kept == value).sum())
    assert 0 < both_filters < len(kept) and [dict(row)["n"] for row in expected] == [str(both_filters)]
    assert _rows_for("polars", query) == expected


def _outcome(query, engine="polars", off=False):
    """Ordered rows with column names and dtypes, or the exception type; ``off`` takes the per-op path."""
    try:
        with routes_off([ROUTE] if off else []):
            out = _graph_for(engine).gfql(query, engine=engine)._nodes
    except Exception as error:  # noqa: BLE001 - the type is what the two paths must share
        return type(error).__name__
    records = out.to_dicts() if engine == "polars" else out.to_dict("records")
    rows = [tuple((k, _cell(v)) for k, v in record.items()) for record in records]
    return (dict(out.schema) if engine == "polars" else None, rows)


@pytest.mark.parametrize("query", FUSED_QUERIES)
def test_fused_answers_keep_the_order_of_the_per_op_path_and_pandas(query):
    fused = _outcome(query)
    assert fused == _outcome(query, off=True)
    assert [[v for _, v in row] for row in fused[1]] == [
        [v.replace(".0", "") if k == "month" or k == "m" else v for k, v in row] for row in _outcome(query, "pandas")[1]]


RESIDUAL = BASE.rstrip() + " AND %s WITH r1.Month AS month, count(*) AS n RETURN month, n ORDER BY month DESC"
RESIDUAL_SHAPES = [
    "r1.CRSArrTime < r2.CRSDepTime", "a <> c", "a = c", "NOT (a = c)", "id(a) < id(c)", "a IS NOT NULL",
    "r1.ArrTime IS NULL", "r1.nosuch IS NULL", "a.nosuch = 1", "a.kind = c.kind", "labels(a) = labels(c)",
    "size(labels(a)) >= 0", "b = c", "r1 = r2", "type(r1) IS NULL", "coalesce(a.kind, c.kind) = 'X'",
    "r1.Month = 'x'", "a.airportId + 1 > 0", "r1.CRSArrTime / 0 > 1", "r1.Month IN [1, 2]",
]


@pytest.mark.parametrize("shape", RESIDUAL_SHAPES)
def test_residual_where_answers_or_raises_as_the_per_op_path_does(shape):
    query = RESIDUAL % shape
    assert _outcome(query) == _outcome(query, off=True)


@pytest.mark.route_engaged(ROUTE)
def test_fused_where_rows_is_lowered_with_the_per_op_context(monkeypatch):
    from graphistry.compute.gfql.lazy.engine.polars import row_pipeline

    seen = []
    lower = row_pipeline.lower_expr_str

    def recording(expr, columns):
        if "<>" in expr:  # the where_rows expression; later ops lower their own items
            seen.append((row_pipeline._NODE_ID.get(), row_pipeline._NODE_ALIASES.get(), tuple(columns)))
        return lower(expr, columns)

    monkeypatch.setattr(row_pipeline, "lower_expr_str", recording)
    query = RESIDUAL % "a <> c"
    contexts = []
    for off in (False, True):
        del seen[:]
        with routes_off([ROUTE] if off else []):
            _graph().gfql(query, engine="polars")
        contexts.append(seen[-1])
    assert contexts[0] == contexts[1]
    assert contexts[0][0] == "id" and contexts[0][1] == {"a", "b", "c"}


@pytest.mark.route_engaged(ROUTE)
def test_schema_error_from_the_fused_plan_keeps_the_per_op_answer(monkeypatch):
    from graphistry.compute.gfql.lazy.engine.polars import row_pipeline

    def mismatched(joined_state, fused, rows_graph):
        probe = pl.LazyFrame({"other": ["x"]})
        key = next(k for k, v in joined_state.collect_schema().items() if v == pl.Int64)
        return row_pipeline.FusedRowFinishFrame(
            joined_state.join(probe, left_on=key, right_on="other"), "a plan that fails at collect")

    expected = _outcome(Q1, off=True)
    monkeypatch.setattr(row_pipeline, "_fused_row_finish_frame", mismatched)
    assert _outcome(Q1) == expected


@pytest.mark.parametrize("query", [
    RESIDUAL % "r1.Year = 1999",
    RESIDUAL % "r1.Month IS NULL",
    BASE + "WITH a.kind AS key, count(*) AS n RETURN key, n ORDER BY key",
    BASE + "WITH c.kind AS a, count(c.kind) AS n RETURN a, n ORDER BY a",
], ids=["no-rows", "all-null-key", "string-key", "alias-reuses-a-binding-name"])
def test_edge_case_answers_and_dtypes_match_the_per_op_path(query):
    assert _outcome(query) == _outcome(query, off=True)



@pytest.mark.route_engaged(ROUTE, "indexed-kernel", "polars-bindings-select")
def test_indexed_bindings_route_fuses_to_the_per_op_answer(monkeypatch):
    from graphistry.compute.gfql.index import bindings
    from graphistry.compute.gfql.index.api import index_trace
    from graphistry.tests.compute.gfql.index.test_indexed_bindings import _graph as indexed_graph

    served = []
    build = bindings._try_indexed_connected_bindings_state

    def recording(*args, **kwargs):
        state = build(*args, **kwargs)
        served.append(state is not None)
        return state

    monkeypatch.setattr(bindings, "_try_indexed_connected_bindings_state", recording)
    query = ("MATCH (a {public:100})-[:A]->(b)-[:B]->(c) "
             "WITH c.public AS key, count(*) AS n RETURN key, n ORDER BY key")
    graph = indexed_graph("polars")
    with index_trace() as steps:
        fused = graph.gfql(query, engine="polars", index_policy="force")._nodes
    assert served and all(served)
    assert any(step.get("seam") == SEAM and step.get("served") for step in steps)
    with routes_off([ROUTE]):
        per_op = graph.gfql(query, engine="polars", index_policy="force")._nodes
    assert fused.height > 0 and fused.schema == per_op.schema and fused.rows() == per_op.rows()


@pytest.mark.route_engaged(ROUTE)
def test_schema_error_the_per_op_path_also_hits_still_surfaces(monkeypatch):
    """The fallback must hand a real error to the per-op path, not turn it into an answer."""
    from graphistry.compute.gfql import lazy
    from graphistry.compute.gfql.lazy import CpuCollectSite

    collect = lazy.collect
    failed = []

    def failing(frame, *args, **kwargs):
        if kwargs.get("site") is CpuCollectSite.ROW_FINISH:
            failed.append(1)
            raise pl.exceptions.SchemaError("the row table cannot be built")
        return collect(frame, *args, **kwargs)

    monkeypatch.setattr(lazy, "collect", failing)
    per_op = _outcome(Q1, off=True)
    per_op_attempts = len(failed)
    del failed[:]
    fused = _outcome(Q1)
    assert len(failed) > per_op_attempts >= 1  # the fused plan is tried, then everything the per-op path tries
    assert isinstance(fused, str) and fused == per_op


@pytest.mark.route_engaged(ROUTE)
def test_a_schema_only_table_never_classes_a_value_column_from_its_rows(monkeypatch):
    """An empty frame has as many nulls as rows: every value column must stay a decline, not read as null."""
    from graphistry.compute.gfql.lazy.engine.polars import row_pipeline

    seen = []
    lower = row_pipeline.lower_expr_str

    def recording(expr, columns):
        if "<>" in expr:
            seen.append(dict(row_pipeline._VALUE_COLUMNS.get()))
        return lower(expr, columns)

    monkeypatch.setattr(row_pipeline, "lower_expr_str", recording)
    _graph().gfql(RESIDUAL % "a <> c", engine="polars")
    assert seen[0] and set(seen[0].values()) == {"decline"}


@pytest.mark.parametrize("shape", ["v.nosuch IS NULL", "v IS NOT NULL", "v.nosuch IS NULL AND a <> c"])
def test_reentry_carried_value_column_in_the_residual_where_matches_the_per_op_path(shape):
    query = ("MATCH (a {airportId: '3'}) WITH a, a.airportId AS v MATCH (a)-[r1]->(b)-[r2]->(c) "
             "WHERE %s WITH r1.Month AS month, count(*) AS n RETURN month, n ORDER BY month" % shape)
    assert _outcome(query) == _outcome(query, off=True)



# Endpoints-only edge table, anonymous ends: the binding table may have nothing to carry but the walk position.
_ENDPOINTS_BY_END = "MATCH ()-[]->(b) WITH b.id AS k, count(*) AS n RETURN k, n ORDER BY k"
_ENDPOINTS_TWO_HOP = "MATCH (a)-[]->()-[]->() WITH a.id AS k, count(*) AS n RETURN k, n ORDER BY k"
_ENDPOINTS_CONSTANT_KEY = "MATCH ()-[r]->() WITH 1 AS k, count(*) AS n RETURN k, n ORDER BY k"


def _endpoints_only(engine, edges):
    frame = pd.DataFrame({"s": pd.Series([0, 1, 2, 3][:edges], dtype="int64"), "d": pd.Series([1, 2, 3, 4][:edges], dtype="int64")})
    nodes = pd.DataFrame({"id": [0, 1, 2, 3, 4]})
    if engine == "polars":
        import polars as pl
        nodes, frame = pl.from_pandas(nodes), pl.from_pandas(frame)
    return graphistry.nodes(nodes, "id").edges(frame, "s", "d")


@pytest.mark.parametrize("edges,query,expected", [
    (4, _ENDPOINTS_BY_END, [(1, 1), (2, 1), (3, 1), (4, 1)]),
    (4, _ENDPOINTS_TWO_HOP, [(0, 1), (1, 1), (2, 1)]),
    (4, _ENDPOINTS_CONSTANT_KEY, [(1, 4)]),
    (0, _ENDPOINTS_BY_END, []),
    (0, _ENDPOINTS_CONSTANT_KEY, []),
])
def test_endpoints_only_edges_count_every_match(edges, query, expected):
    for engine in ("pandas", "polars"):
        table = _endpoints_only(engine, edges).gfql(query, engine=engine)._nodes
        records = table.to_dicts() if engine == "polars" else table.to_dict("records")
        assert [(int(r["k"]), int(r["n"])) for r in records] == expected, engine


@pytest.mark.route_engaged(ROUTE)
def test_endpoints_only_count_fuses_only_with_a_key_column():
    """The fused plan groups by a binding column, so its table is never empty of columns."""
    graph = _endpoints_only("polars", 4)
    for query in (_ENDPOINTS_BY_END, _ENDPOINTS_TWO_HOP):
        assert_fast_path(graph, query, SEAM, served=True, engine="polars")
    assert_fast_path(graph, _ENDPOINTS_CONSTANT_KEY, SEAM, served=False, engine="polars")


def _with_extra_calls(extra, ordered=True):
    from graphistry.compute.ast import group_by, order_by, rows, with_
    calls = [
        rows(binding_ops=serialize_binding_ops([n(), e_forward(name="r"), n()])),
        with_([("k", "r.s"), extra], extend=True),
        group_by(["k"], [("n", "count")]),
    ]
    return calls + [order_by([("k", "asc")])] if ordered else calls


def _single_edge():
    return graphistry.edges(pl.DataFrame({"s": [1], "d": [2]}), "s", "d")


@pytest.mark.parametrize("ordered", [True, False])
def test_with_alias_of_a_missing_property_raises_under_strict(ordered):
    from graphistry.compute.exceptions import GFQLSchemaError
    with pytest.raises(GFQLSchemaError):
        _single_edge().gfql(_with_extra_calls(("unused", "r.missing"), ordered), engine="polars", strict=True)


@pytest.mark.parametrize("ordered", [True, False])
def test_with_alias_of_a_missing_property_warns_by_default(ordered):
    with pytest.warns(UserWarning, match=r"r\.missing"):
        out = _single_edge().gfql(_with_extra_calls(("unused", "r.missing"), ordered), engine="polars")
    assert out._nodes.rows() == [(1, 1)]


@pytest.mark.parametrize("ordered", [True, False])
def test_with_reusing_an_output_alias_raises(ordered):
    from graphistry.compute.exceptions import GFQLTypeError
    with pytest.raises(GFQLTypeError):
        _single_edge().gfql(_with_extra_calls(("k", "r.d"), ordered), engine="polars", strict=True)


@pytest.mark.route_engaged(ROUTE)
def test_ordered_with_alias_route_selection():
    graph = _single_edge()
    valid = _with_extra_calls(("other", "r.d"))
    missing = _with_extra_calls(("unused", "r.missing"))
    assert_fast_path(graph, valid, SEAM, served=True, engine="polars")
    with pytest.warns(UserWarning, match=r"r\.missing"):
        assert_fast_path(graph, missing, SEAM, served=False, engine="polars")


@pytest.mark.parametrize("ordered", [True, False])
def test_valid_distinct_with_aliases_preserve_rows(ordered):
    query = _with_extra_calls(("other", "r.d"), ordered)
    assert _single_edge().gfql(query, engine="polars", strict=True)._nodes.rows() == [(1, 1)]


@pytest.mark.route_engaged(ROUTE)
@pytest.mark.parametrize("failure", [MemoryError("allocation failed"), RuntimeError("device failure")])
@pytest.mark.parametrize("kind", ["translated", "explicit", "implicit", "suppressed"])
def test_fused_gpu_collect_does_not_retry_a_wrapped_failure(monkeypatch, failure, kind):
    from graphistry.compute.gfql import lazy

    original = lazy.collect
    attempts = []

    def fail_once(plan, *args, **kwargs):
        if kwargs.get("site") is lazy.CpuCollectSite.ROW_FINISH:
            attempts.append(plan)
            if len(attempts) == 1:
                monkeypatch.setattr(lazy, "active_target", lambda: lazy.ExecutionTarget.GPU)
                if kind == "translated":
                    raise lazy._gpu_raise(failure) from failure
                try:
                    raise failure
                except Exception as exc:
                    if kind == "explicit":
                        raise NotImplementedError("wrapped") from exc
                    if kind == "suppressed":
                        raise NotImplementedError("wrapped") from None
                    raise NotImplementedError("wrapped")  # noqa: B904
        return original(plan, *args, **kwargs)

    monkeypatch.setattr(lazy, "collect", fail_once)
    with pytest.raises(NotImplementedError) as err:
        _rows_for("polars", Q1)
    assert (err.value.__cause__ or err.value.__context__) is failure
    assert len(attempts) == 1


@pytest.mark.skipif(not POLARS_GPU_LANE, reason="requires TEST_POLARS_GPU=1 and cudf-polars")
@pytest.mark.route_engaged(ROUTE)
@pytest.mark.parametrize("query", [Q_DESC, Q_TWO_KEY_DESC, Q_REORDER, Q_COUNTCOL])
def test_gpu_fused_result_preserves_order_and_schema(query):
    graph = _graph_for("polars-gpu")
    from graphistry.compute.gfql.index.api import index_trace

    with index_trace() as steps:
        actual = graph.gfql(query, engine="polars-gpu")._nodes
    assert any(step.get("seam") == SEAM and step.get("served") for step in steps)
    with routes_off([ROUTE]):
        expected = graph.gfql(query, engine="polars-gpu")._nodes
    assert actual.columns == expected.columns
    assert actual.schema == expected.schema
    assert actual.rows() == expected.rows()


@pytest.mark.route_engaged(ROUTE)
@pytest.mark.parametrize("strict", [True, False])
def test_fusion_does_not_expose_current_binding(strict):
    from graphistry.compute.ast import group_by, order_by, rows, with_
    from graphistry.compute.gfql.index import index_trace

    graph = _single_edge()
    calls = [
        rows(binding_ops=serialize_binding_ops([n(), e_forward(name="r"), n()])),
        with_([("k", "__current__"), ("other", "r.d")], extend=True),
        group_by(["k"], [("n", "count")]),
        order_by([("k", "asc")]),
    ]
    with index_trace() as trace, pytest.raises(NotImplementedError):
        graph.gfql(calls, engine="polars", strict=strict)
    assert [step["served"] for step in trace if step.get("seam") == SEAM] == [False]
