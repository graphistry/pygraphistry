"""Order maintenance for two-hop binding rows with order-insensitive count aggregation."""
from __future__ import annotations

import datetime as dt

import pytest

pl = pytest.importorskip("polars")
import graphistry  # noqa: E402
from graphistry.compute.ast import ASTCall  # noqa: E402
from graphistry.compute.gfql.lazy.engine.polars import chain as pchain  # noqa: E402
from graphistry.compute.gfql.lazy.engine.polars import row_pipeline  # noqa: E402
from graphistry.compute.gfql.lazy.engine.polars.row_finish_suffix import (  # noqa: E402
    RowFinishAggregate, RowFinishSuffixDecline, parse_row_finish_suffix, plain_column,
)
from graphistry.compute.gfql.index.api import index_trace  # noqa: E402
from graphistry.compute.gfql_unified import gfql_clear_caches  # noqa: E402
from graphistry.tests.compute.gfql.engagement import assert_fast_path  # noqa: E402
from graphistry.tests.gpu_lanes import CUDF_LANE, POLARS_GPU_LANE  # noqa: E402
from graphistry.tests.compute.gfql.routes.switch import routes_off  # noqa: E402


ROUTE = "polars-order-insensitive"
SEAM = "binding_order_insensitive"

Q1 = (
    "MATCH (a)-[r1]->(b)-[r2]->(c) "
    "WHERE (r1.FlightDate = r2.FlightDate) AND (r1.CRSArrTime + 100 <= r2.CRSDepTime) "
    "AND (a.airportId = \"12892\") AND (c.airportId = \"12953\") AND (r1.Year = 2020) "
    "WITH r1.Month AS month, count(*) AS path_count RETURN month, path_count ORDER BY month"
)
Q2 = (
    "MATCH (a)-[r1]->(b)-[r2]->(c) "
    "WHERE (r1.FlightDate = r2.FlightDate) AND (r1.CRSArrTime + 100 <= r2.CRSDepTime) "
    "AND (r1.ArrTime >= r2.DepTime) "
    "AND (a.airportId = \"12892\") AND (c.airportId = \"12953\") AND (r1.Year = 2020) "
    "WITH r1.Month AS month, count(*) AS path_count RETURN month, path_count ORDER BY month"
)
Q1_NO_ORDER = Q1.replace(" ORDER BY month", "")
Q1_SUM = Q1.replace("count(*) AS path_count", "sum(r1.Year) AS path_count")
Q1_EXPR_WITH = Q1.replace("WITH r1.Month AS month,", "WITH r1.Month + 1 AS month,")
Q1_COLLECT = Q1.replace("count(*) AS path_count", "collect(r1.Tail_Number) AS path_count")
Q1_RENAME = Q1.replace("RETURN month, path_count ORDER BY month", "RETURN month AS m, path_count ORDER BY m")
Q1_ORDER_EXPR = Q1.replace("ORDER BY month", "ORDER BY month + 1")
Q1_LIMIT = Q1 + " LIMIT 1"
Q1_DISTINCT_PREFIX = (
    "MATCH (a)-[r1]->(b)-[r2]->(c) WHERE (a.airportId = \"12892\") "
    "WITH DISTINCT r1.Month AS month WITH month, count(*) AS path_count "
    "RETURN month, path_count ORDER BY month"
)


def _date(month: int, day: int = 15) -> dt.datetime:
    return dt.datetime(2020, month, day)


def _edges():
    rows = [
        ("12892", "M1", _date(1), 2020, 1, "T1", 600, 610, 800, 1050),
        ("M1", "12953", _date(1), 2020, 1, "T2", 1000, 1010, 1200, 1210),
        ("12892", "M1", _date(1), 2020, 1, "T3", 600, 610, 900, 900),
        ("M1", "12953", _date(1), 2020, 1, "T4", 1000, 950, 1200, 1210),
        ("12892", "M1", _date(2), 2020, 2, "T5", 600, 610, 850, 1000),
        ("M1", "12953", _date(2), 2020, 2, "T6", 1000, 1000, 1200, 1210),
        ("12892", "M1", _date(3), 2020, 3, "T7", 600, 610, 700, 800),
        ("M1", "12953", _date(3, 16), 2020, 3, "T8", 1000, 1010, 1200, 1210),
        ("12892", "M1", _date(1), 2021, 1, "T9", 600, 610, 700, 710),
        ("M1", "12953", _date(1), 2021, 1, "T10", 1000, 1010, 1200, 1210),
    ]
    return pl.DataFrame(rows, schema={
        "OriginAirportID": pl.String, "DestAirportID": pl.String,
        "FlightDate": pl.Datetime("us"), "Year": pl.Int64, "Month": pl.Int64,
        "Tail_Number": pl.String, "CRSDepTime": pl.Int64, "DepTime": pl.Int64,
        "CRSArrTime": pl.Int64, "ArrTime": pl.Int64,
    }, orient="row")


def _graph():
    nodes = pl.DataFrame({"id": ["12892", "M1", "12953"], "airportId": ["12892", "M1", "12953"]})
    return graphistry.nodes(nodes, "id").edges(_edges(), "OriginAirportID", "DestAirportID")


def _oracle(actual: bool):
    edges = _edges().to_dicts()
    counts = {}
    for r1 in edges:
        if r1["OriginAirportID"] != "12892" or r1["Year"] != 2020:
            continue
        for r2 in edges:
            if r1["DestAirportID"] != r2["OriginAirportID"] or r2["DestAirportID"] != "12953":
                continue
            if r1["FlightDate"] != r2["FlightDate"]:
                continue
            if r1["CRSArrTime"] + 100 > r2["CRSDepTime"]:
                continue
            if actual and r1["ArrTime"] < r2["DepTime"]:
                continue
            counts[r1["Month"]] = counts.get(r1["Month"], 0) + 1
    return [[month, counts[month]] for month in sorted(counts)]


def _rows(query, engine="polars"):
    gfql_clear_caches()
    g = _graph() if engine == "polars" else graphistry.nodes(
        _graph()._nodes.to_pandas(), "id"
    ).edges(_graph()._edges.to_pandas(), "OriginAirportID", "DestAirportID")
    out = g.gfql(query, engine=engine)._nodes
    if engine == "polars":
        return [[int(r["month"]), int(r["path_count"])] for r in out.to_dicts()]
    return [[int(r["month"]), int(r["path_count"])] for r in out.to_dict(orient="records")]


def _plans(query):
    gfql_clear_caches()
    plans = []
    original = pl.LazyFrame.collect

    def spy(self, *args, **kwargs):
        try:
            text = self.explain(optimized=True)
            if "r1.CRSArrTime" in text and "r2.CRSDepTime" in text:
                plans.append(text)
        except Exception:
            pass
        return original(self, *args, **kwargs)

    pl.LazyFrame.collect = spy
    try:
        _graph().gfql(query, engine="polars")
    finally:
        pl.LazyFrame.collect = original
    return plans


@pytest.mark.route_engaged(ROUTE)
def test_route_engagement_is_pinned_by_gfql_explain():
    """The order-insensitive binding-rows route serves Q1 and declines order-observed shapes."""
    assert_fast_path(_graph(), Q1, SEAM, served=True, engine="polars")
    assert_fast_path(_graph(), Q1_NO_ORDER, SEAM, served=False, engine="polars")
    assert_fast_path(_graph(), Q1_SUM, SEAM, served=False, engine="polars")
    assert_fast_path(_graph(), Q1_EXPR_WITH, SEAM, served=False, engine="polars")
    assert_fast_path(_graph(), Q1_COLLECT, SEAM, served=False, engine="polars")
    assert_fast_path(_graph(), Q1_RENAME, SEAM, served=True, engine="polars")
    assert_fast_path(_graph(), Q1_ORDER_EXPR, SEAM, served=False, engine="polars")
    assert_fast_path(_graph(), Q1_LIMIT, SEAM, served=True, engine="polars")
    assert_fast_path(_graph(), Q1_DISTINCT_PREFIX, SEAM, served=False, engine="polars")


@pytest.mark.route_engaged(ROUTE)
def test_two_hop_count_drops_order_maintenance_sorts():
    q1_plan = "\n".join(_plans(Q1))
    q2_plan = "\n".join(_plans(Q2))
    # The fused count-by-key suffix owns the final ORDER BY, so a plan may carry that one
    # sort; the order-maintenance columns the route removes must stay gone.
    for plan in (q1_plan, q2_plan):
        assert "__gfql_path_order" not in plan
        assert "__gfql_binding_order" not in plan


def _graph_for(engine):
    if engine in ("polars", "polars-gpu"):
        return _graph()
    nodes_pd = _graph()._nodes.to_pandas()
    edges_pd = _graph()._edges.to_pandas()
    if engine == "cudf":
        cudf = pytest.importorskip("cudf")
        return graphistry.nodes(cudf.from_pandas(nodes_pd), "id").edges(
            cudf.from_pandas(edges_pd), "OriginAirportID", "DestAirportID")
    return graphistry.nodes(nodes_pd, "id").edges(edges_pd, "OriginAirportID", "DestAirportID")


def _rows_for(engine, query):
    out = _graph_for(engine).gfql(query, engine=engine)._nodes
    if engine in ("polars", "polars-gpu"):
        recs = out.to_dicts()
    elif engine == "cudf":
        recs = out.to_pandas().to_dict("records")
    else:
        recs = out.to_dict("records")
    return sorted(tuple((k, str(v)) for k, v in sorted(r.items())) for r in recs)


ENGINES = [
    "pandas", "polars",
    pytest.param("cudf", marks=pytest.mark.skipif(not CUDF_LANE, reason="requires TEST_CUDF=1")),
    pytest.param("polars-gpu", marks=pytest.mark.skipif(not POLARS_GPU_LANE, reason="requires TEST_POLARS_GPU=1")),
]


@pytest.mark.parametrize("engine", ENGINES)
def test_engine_parity_on_the_changed_shapes(engine):
    for query in (Q1, Q2, Q1_NO_ORDER, Q1_SUM, Q1_RENAME, Q1_LIMIT):
        assert _rows_for(engine, query) == _rows_for("pandas", query), (engine, query)


@pytest.mark.skipif(not POLARS_GPU_LANE, reason="requires TEST_POLARS_GPU=1 and cudf-polars")
def test_gpu_target_declines_the_route_and_matches_pandas():
    """The order-insensitive route is CPU-only: the GPU target forces preserve_order and declines."""
    g = _graph_for("polars-gpu")
    assert_fast_path(g, Q1, SEAM, served=False, engine="polars-gpu")
    assert _rows_for("polars-gpu", Q1) == _rows_for("pandas", Q1)


def test_two_hop_count_answers_match_independent_oracle_and_pandas():
    assert _rows(Q1) == _rows(Q1, "pandas") == _oracle(actual=False)
    assert _rows(Q2) == _rows(Q2, "pandas") == _oracle(actual=True)


def test_order_sensitive_and_non_count_shapes_keep_sorts():
    assert "SORT BY" in "\n".join(_plans(Q1_NO_ORDER))
    assert "SORT BY" in "\n".join(_plans(Q1_SUM))


@pytest.mark.route_engaged(ROUTE, "polars-row-finish-aggregate")
def test_group_by_maintain_order_is_released_only_with_covering_order_by():
    calls = []
    original = row_pipeline.group_by_polars

    def spy(*args, **kwargs):
        calls.append(kwargs.get("maintain_order", args[4] if len(args) > 4 else True))
        return original(*args, **kwargs)

    row_pipeline.group_by_polars = spy
    try:
        gfql_clear_caches()
        with routes_off(["polars-row-finish-aggregate"]):
            _graph().gfql(Q1, engine="polars")
        assert calls == [False]
        calls.clear()
        gfql_clear_caches()
        with routes_off(["polars-row-finish-aggregate"]):
            _graph().gfql(Q1_NO_ORDER, engine="polars")
        assert calls == [True]
        calls.clear()
        gfql_clear_caches()
        _graph().gfql(Q1, engine="polars")
        assert calls == []  # the fused late-aggregate route answers without group_by_polars
    finally:
        row_pipeline.group_by_polars = original


def _generic_rows(query, engine="polars"):
    gfql_clear_caches()
    if engine == "polars":
        out = _graph().gfql(query, engine="polars")._nodes
        recs = out.to_dicts()
    else:
        g = graphistry.nodes(_graph()._nodes.to_pandas(), "id").edges(
            _graph()._edges.to_pandas(), "OriginAirportID", "DestAirportID")
        recs = g.gfql(query, engine="pandas")._nodes.to_dict("records")
    return sorted(
        tuple((k, str(v)) for k, v in sorted(rec.items())) for rec in recs
    )


def test_order_sensitive_negatives_match_pandas():
    for query in (Q1_NO_ORDER, Q1_SUM, Q1_EXPR_WITH, Q1_COLLECT, Q1_RENAME,
                  Q1_ORDER_EXPR, Q1_LIMIT, Q1_DISTINCT_PREFIX):
        assert _generic_rows(query) == _generic_rows(query, "pandas"), query


def _calls(agg=("path_count", "count"), select_items=(("month", "month"), ("path_count", "path_count")),
           order_keys=(("month", "asc"),), with_items=(("month", "r1.Month"),), expand=False):
    calls = [
        ASTCall("rows", {"binding_ops": [{}]}),
        ASTCall("where_rows", {"expr": "r1.FlightDate = r2.FlightDate"}),
        ASTCall("with_", {"items": list(with_items), "extend": True}),
        ASTCall("group_by", {"keys": ["month"], "aggregations": [list(agg)]}),
        ASTCall("select", {"items": [list(i) for i in select_items]}),
        ASTCall("order_by", {"keys": [list(k) for k in order_keys]}),
    ]
    if expand:
        calls.insert(4, ASTCall("group_by", {"keys": ["month"], "aggregations": [["total", "sum", "path_count"]]}))
    return calls


@pytest.mark.route_engaged(ROUTE)
def test_rows_order_unobserved_units_accept_the_count_shape():
    assert pchain._rows_order_unobserved(_calls(), 0) is True
    assert pchain._rows_order_unobserved(_calls(agg=("path_count", "count", "__cypher_agg__")), 0) is True
    assert pchain._rows_order_unobserved(_calls(agg=("path_count", "count_distinct", "__cypher_agg__")), 0) is True


@pytest.mark.parametrize("kwargs", [
    {"agg": ("path_count", "collect_distinct", "__cypher_agg__")},
    {"agg": ("path_count", "collect", "r1.Tail_Number")},
    {"agg": ("path_count", "sum", "r1.Year")},
    {"expand": True},                                # a second aggregation stage
    {"select_items": (("m", "month"), ("path_count", "path_count"))},   # renamed key
    {"order_keys": (("month + 1", "asc"),)},         # ORDER BY on an expression of the key
    {"order_keys": (("path_count", "asc"),)},        # ORDER BY does not cover the group key
    {"with_items": (("month", "r1.Month + 1"),)},    # order-dependent / non-plain with_ expr
    {"with_items": ()},                              # empty with_
])
@pytest.mark.route_engaged(ROUTE)
def test_rows_order_unobserved_units_decline(kwargs):
    assert pchain._rows_order_unobserved(_calls(**kwargs), 0) is False


@pytest.mark.route_engaged(ROUTE)
def test_rows_order_unobserved_units_decline_trailing_and_missing_order():
    calls = _calls()
    calls.append(ASTCall("limit", {"n": 1}))
    assert pchain._rows_order_unobserved(calls, 0) is False
    assert pchain._rows_order_unobserved(_calls()[:-1], 0) is False


def _suffix(*ops):
    return [ASTCall("rows", {"binding_ops": [{}]}), *(ASTCall(name, params) for name, params in ops)]


_GROUP = ("group_by", {"keys": ["month"], "aggregations": [["c", "count"]]})
_ORDER = ("order_by", {"keys": [["month", "asc"]]})


def _with(*items, extend=True):
    return ("with_", {"items": list(items), "extend": extend})


def _group(keys=("month",), aggs=(("c", "count"),)):
    return ("group_by", {"keys": list(keys), "aggregations": [list(a) if isinstance(a, tuple) else a for a in aggs]})


def _select(*items):
    return ("select", {"items": list(items)})


def _order(*keys):
    return ("order_by", {"keys": list(keys)})


_KEYLESS = _with(["g", 1], ["v", "r1.Year"], extend=False)
_KEYLESS_GROUP = _group(keys=("g",), aggs=(("c", "count_distinct", "v"),))


@pytest.mark.parametrize("ops, reason", [
    ((), "no ops after the binding rows"),
    ((("where_rows", {"expr": " "}),), "where_rows without an expression"),
    ((_with(["month", "r1.Month"], extend=False),), "with_ is not an extending alias list"),
    ((_with(["month"]),), "with_ item is not an alias pair"),
    ((_with(["month", "r1.Month + 1"]),), "with_ aliases a non-column expression"),
    ((_ORDER,), "suffix does not reach a count-by-key group_by"),
    ((_group(keys=("month", "year")),), "group_by does not have exactly one key"),
    ((_group(keys=("month + 1",)),), "group_by key is not a plain column"),
    ((_group(aggs=()),), "group_by has no aggregations"),
    ((_group(aggs=(("c",),)),), "group_by aggregation item is malformed"),
    ((_group(aggs=((1, "count"),)),), "group_by aggregation item is malformed"),
    ((_group(aggs=(("c", "sum", "r1.Year"),)),), "group_by aggregation 'c' is not count"),
    ((_group(aggs=(("c", "count", "r1.Year + 1"),)),), "count argument 'r1.Year + 1' is not a plain column"),
    ((_GROUP, _select()), "projection has no items"),
    ((_GROUP, _select(["month"])), "projection item is not an alias pair"),
    ((_GROUP, _select(["month", "month + 1"])), "projection item is not a plain column"),
    ((_GROUP, _select(["month", "month"], ["month", "c"])), "projection reuses an output alias"),
    ((_GROUP, _select(["x", "other"])), "projection references a column the group_by does not produce"),
    ((_GROUP, _select(["c", "c"])), "projection does not keep the group key"),
    ((_GROUP,), "no final ORDER BY after the group_by"),
    ((_GROUP, ("limit", {"value": 1})), "ops after the group_by are not a plain projection or final ORDER BY"),
    ((_GROUP, _order()), "order_by has no keys"),
    ((_GROUP, _order(["month"])), "order_by item is malformed"),
    ((_GROUP, _order(["month", "up"])), "order_by item is not a plain column with a direction"),
    ((_GROUP, _order(["month + 1", "asc"])), "order_by key is not a plain column"),
    ((_GROUP, _order(["other", "asc"])), "order_by names a column the projection does not output"),
    ((_GROUP, _order(["c", "asc"])), "ORDER BY does not cover the group key"),
    ((_GROUP, _ORDER, ("skip", {"value": 1})), "ops after the final ORDER BY"),
    ((_GROUP, _ORDER, ("limit", {"value": 1}), ("limit", {"value": 1})), "ops after the final ORDER BY"),
    ((_GROUP, _ORDER, ("limit", {"value": -1})), "limit is not a non-negative integer"),
    ((_GROUP, _ORDER, ("limit", {"value": True})), "limit is not a non-negative integer"),
    ((_GROUP, _ORDER, ("limit", {"value": "1"})), "limit is not a non-negative integer"),
    ((_group(aggs=(("c", "count_distinct"),)),), "count_distinct has no argument"),
    ((_group(aggs=(("c", "collect_distinct", "r1.Year"),)),), "group_by aggregation 'c' is not count"),
    ((_with(["g", 1], ["v", "r1.Year"], extend=False), _group(keys=("v",))), "with_ is not an extending alias list"),
    ((_KEYLESS, _group(keys=("g",))), "keyless group_by has no count(DISTINCT ...)"),
    ((_KEYLESS, _group(keys=("g",), aggs=(("c", "count_distinct", "r1.Year"),))),
     "count argument is not carried by with_"),
    ((_KEYLESS, _KEYLESS_GROUP, _order(["c", "asc"])), "ops after the keyless group_by are not plain projections"),
    ((_KEYLESS, _KEYLESS_GROUP, _with(["c", "c"])), "ops after the keyless group_by are not plain projections"),
    ((_KEYLESS, _KEYLESS_GROUP, _select(["z", "c + 1"])), "projection item is not a plain column"),
    ((_KEYLESS, _KEYLESS_GROUP, _select(["g", "g"])), "projection references a column the group_by does not produce"),
])
def test_row_finish_suffix_declines_with_its_reason(ops, reason):
    assert parse_row_finish_suffix(_suffix(*ops), 0) == RowFinishSuffixDecline(reason)


@pytest.mark.parametrize("value", [None, "", "a +", "`month`", "1", "f(a)"])
def test_row_finish_plain_column_rejects_non_columns(value):
    assert plain_column(value) is None


def test_row_finish_suffix_accepts_a_reorder_after_the_final_order_by():
    reorder = _select(["c", "c"], ["month", "month"])
    parsed = parse_row_finish_suffix(_suffix(_GROUP, _ORDER, reorder), 0)
    assert isinstance(parsed, RowFinishAggregate)
    assert parsed == parse_row_finish_suffix(_suffix(_GROUP, reorder, _ORDER), 0)


def test_row_finish_suffix_accepts_a_limit_before_or_without_a_reorder():
    reorder, limit = _select(["c", "c"], ["month", "month"]), ("limit", {"value": 2})
    parsed = parse_row_finish_suffix(_suffix(_GROUP, _ORDER, limit, reorder), 0)
    assert isinstance(parsed, RowFinishAggregate) and (parsed.limit, parsed.end_index) == (2, 5)
    assert parsed == parse_row_finish_suffix(_suffix(_GROUP, reorder, _ORDER, limit), 0)


def test_row_finish_suffix_composes_the_renames_after_a_keyless_group():
    parsed = parse_row_finish_suffix(
        _suffix(_KEYLESS, _KEYLESS_GROUP, _with(["d", "c"], extend=False), _select(["e", "d"])), 0)
    assert isinstance(parsed, RowFinishAggregate)
    assert (parsed.key, parsed.key_output, parsed.order, parsed.end_index) == (None, None, (), 5)
    assert [(alias, ref.text) for alias, ref in parsed.projection or ()] == [("e", "c")]


@pytest.mark.parametrize("ops", [
    (_GROUP, _ORDER, _select(["c", "month"], ["month", "c"])),
    (_GROUP, _ORDER, _select(["month", "month"])),
    (_GROUP, _ORDER, _select(["c", "c"], ["month", "month"]), ("limit", {"value": 1})),
])
def test_row_finish_suffix_declines_other_ops_after_the_final_order_by(ops):
    assert parse_row_finish_suffix(_suffix(*ops), 0) == RowFinishSuffixDecline("ops after the final ORDER BY")


def test_row_finish_suffix_without_projection_keeps_the_key_name():
    parsed = parse_row_finish_suffix(_suffix(_GROUP, _ORDER), 0)
    assert isinstance(parsed, RowFinishAggregate)
    assert (parsed.key_output, parsed.projection, parsed.order, parsed.end_index) == (
        "month", None, (("month", True),), 3,
    )


_TAIL = " WITH r1.Month AS month, count(*) AS path_count RETURN month, path_count ORDER BY month"
KEPT_SHAPES = {
    "start-nodes": ('MATCH (a) WHERE a.airportId = "12892" WITH a MATCH (a)-[r1]->(b)-[r2]->(c)' + _TAIL,
                    "start nodes seed the first alias"),
    "variable-length": ("MATCH (a)-[r1]->(b)-[*1..2]->(c)" + _TAIL, "variable-length edge"),
    "node-cartesian": ("MATCH (a), (b) WITH a.airportId AS k, count(*) AS n RETURN k, n ORDER BY k",
                       "node cartesian product"),
}


@pytest.mark.route_engaged(ROUTE)
@pytest.mark.parametrize("shape", sorted(KEPT_SHAPES))
def test_explain_reports_the_executed_order_decision(shape):
    """A covering count suffix over a plan that must keep order is reported as not served, with why."""
    query, reason = KEPT_SHAPES[shape]
    gfql_clear_caches()
    with index_trace() as steps:
        _graph().gfql(query, engine="polars")
    records = [(s["served"], s["reason"]) for s in steps if s.get("op") == "fast_path" and s.get("seam") == SEAM]
    assert records == [(False, reason)]
    assert _generic_rows(query) == _generic_rows(query, "pandas")


@pytest.mark.route_engaged(ROUTE, "polars-row-finish-aggregate")
def test_group_by_release_follows_the_suffix_descriptor():
    """A projection between group_by and ORDER BY releases order for counts only."""
    calls = []
    original = row_pipeline.group_by_polars

    def spy(*args, **kwargs):
        calls.append(kwargs.get("maintain_order", args[4] if len(args) > 4 else True))
        return original(*args, **kwargs)

    row_pipeline.group_by_polars = spy
    try:
        for query, expected in ((Q1, [False]), (Q1_SUM, [True]), (Q1_ORDER_EXPR, [True])):
            calls.clear()
            gfql_clear_caches()
            with routes_off(["polars-row-finish-aggregate"]):  # the fused route would skip group_by
                _graph().gfql(query, engine="polars")
            assert calls == expected, query
    finally:
        row_pipeline.group_by_polars = original


def test_count_over_prefixed_columns_keeps_binding_order():
    """``key_prefixes`` adds group columns that the final ORDER BY does not cover."""
    from graphistry.compute.ast import ASTCall
    from graphistry.compute.gfql.lazy.engine.polars.row_finish_suffix import (
        RowFinishSuffixDecline, parse_row_finish_suffix)

    calls = [
        ASTCall("rows", {"binding_ops": [{}]}),
        ASTCall("group_by", {"keys": ["month"], "aggregations": [["n", "count"]], "key_prefixes": ["r1."]}),
        ASTCall("order_by", {"keys": [["month", "asc"]]}),
    ]
    parsed = parse_row_finish_suffix(calls, 0)
    assert isinstance(parsed, RowFinishSuffixDecline)
    assert "key_prefixes" in parsed.reason



@pytest.mark.parametrize("function,params,extra", [
    ("where_rows", {"expr": "r1.a = r2.a"}, {"filter_dict": {"r1.a": 1}}),
    ("with_", {"items": [["m", "r1.month"]], "extend": True}, {"unread": 1}),
    ("group_by", {"keys": ["month"], "aggregations": [["n", "count"]]}, {"key_prefixes": ["r1."]}),
    ("select", {"items": [["month", "month"]]}, {"unread": 1}),
    ("order_by", {"keys": [["month", "asc"]]}, {"unread": 1}),
])
def test_suffix_declines_an_op_carrying_a_param_the_parse_does_not_read(function, params, extra):
    """A new or unhandled param must refuse the suffix rather than be dropped."""
    from graphistry.compute.ast import ASTCall
    from graphistry.compute.gfql.lazy.engine.polars.row_finish_suffix import (
        RowFinishSuffixDecline, parse_row_finish_suffix)

    calls = [ASTCall("rows", {"binding_ops": [{}]}), ASTCall(function, {**params, **extra})]
    parsed = parse_row_finish_suffix(calls, 0)
    assert isinstance(parsed, RowFinishSuffixDecline)
    assert f"{function} carries {next(iter(extra))!r}" in parsed.reason
