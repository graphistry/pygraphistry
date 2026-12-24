"""Round-007 ungrouped-aggregate identity-row pins (#1909).

openCypher: an aggregate with NO grouping keys always yields exactly one row, so
"filter, then count what survived" returns a zero -- never an empty frame. The
identities are count -> 0, sum -> 0, collect -> [], min/max/avg -> null. Terminal
SKIP/LIMIT then pages that one row like any other row.

Every expected value is HAND-COMPUTED on the fixture below; engine agreement is
not evidence. Fixture (6 nodes / 6 edges):

  id    n1     n2    n3      n4     n5     n6
  name  Alice  Bob   Carol   Dave   Eve    Frank
  age   30     30    40      null   40     30
  city  NY     NY    SF      SF     null   null
  score 10     20    null    20     30     null

  edges  n1->n2  n1->n3  n2->n3  n3->n4  n4->n5  n1->n4   (w 1,2,3,null,5,1)

Derived facts used by the oracles: 6 nodes, 6 edges; city groups NY={n1,n2},
SF={n3,n4}, null={n5,n6} -- three groups of exactly 2; no node is named 'Zed',
so every 'Zed' predicate empties the stream.
"""
import math

import pandas as pd
import pytest

import graphistry
from graphistry.compute.exceptions import ErrorCode, GFQLValidationError

try:
    import polars as pl
    HAS_POLARS = True
except ImportError:
    HAS_POLARS = False

polars_only = pytest.mark.skipif(not HAS_POLARS, reason="polars not installed")

ENGINES = ["pandas", pytest.param("polars", marks=polars_only)]

NODES = pd.DataFrame({
    "id": ["n1", "n2", "n3", "n4", "n5", "n6"],
    "name": ["Alice", "Bob", "Carol", "Dave", "Eve", "Frank"],
    "age": [30.0, 30.0, 40.0, None, 40.0, 30.0],
    "city": ["NY", "NY", "SF", "SF", None, None],
    "score": [10.0, 20.0, None, 20.0, 30.0, None],
})
EDGES = pd.DataFrame({
    "s": ["n1", "n1", "n2", "n3", "n4", "n1"],
    "d": ["n2", "n3", "n3", "n4", "n5", "n4"],
    "eid": ["e1", "e2", "e3", "e4", "e5", "e6"],
    "w": [1.0, 2.0, 3.0, None, 5.0, 1.0],
})


def _graph(engine: str):
    if engine == "polars":
        return (graphistry.nodes(pl.from_pandas(NODES), "id")
                .edges(pl.from_pandas(EDGES), "s", "d").bind(edge="eid"))
    return graphistry.nodes(NODES, "id").edges(EDGES, "s", "d").bind(edge="eid")


def _run(query: str, engine: str) -> pd.DataFrame:
    out = _graph(engine).gfql(query, engine=engine)._nodes
    if hasattr(out, "to_pandas"):
        out = out.to_pandas()
    return out.reset_index(drop=True)


def _scalar(value):
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, (list, tuple)) or type(value).__name__ == "ndarray":
        return [_scalar(item) for item in value]
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if hasattr(value, "item"):
        try:
            return _scalar(value.item())
        except (ValueError, AttributeError):
            pass
    return value


def _records(df: pd.DataFrame):
    return [{key: _scalar(value) for key, value in record.items()}
            for record in df.to_dict("records")]


# ===========================================================================
# 1. Multi-stage MATCH -> WITH -> RETURN: a later stage that empties the
#    stream must NOT swallow the identity row (#1909 item 1)
# ===========================================================================


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("query,expected", [
    # post-WITH WHERE empties the carried column stream
    ("MATCH (m) WITH m.name AS n WHERE n = 'Zed' RETURN count(*) AS c", [{"c": 0}]),
    # HAVING-style filter on an aggregate: every city group has c=2, so c>99 empties
    ("MATCH (m) WITH m.city AS city, count(*) AS c WHERE c > 99 RETURN count(*) AS n",
     [{"n": 0}]),
    # LIMIT 0 mid-pipeline
    ("MATCH (m) WITH m.name AS n ORDER BY n ASC LIMIT 0 RETURN count(*) AS c", [{"c": 0}]),
    # SKIP past the end mid-pipeline (6 nodes)
    ("MATCH (m) WITH m.name AS n ORDER BY n ASC SKIP 99 RETURN count(*) AS c", [{"c": 0}]),
    # MATCH-level WHERE empties, WITH carries nothing through
    ("MATCH (m) WHERE m.name = 'Zed' WITH m.city AS city RETURN count(*) AS c", [{"c": 0}]),
    # collect identity is the EMPTY LIST, not null
    ("MATCH (m) WITH m.name AS n WHERE n = 'Zed' RETURN collect(n) AS col", [{"col": []}]),
    # count(DISTINCT ...) has the same identity as count()
    ("MATCH (m) WITH m.name AS n WHERE n = 'Zed' RETURN count(DISTINCT n) AS c", [{"c": 0}]),
    # edge-rooted match
    ("MATCH (a)-[r]->(b) WITH a.name AS n WHERE n = 'Zed' RETURN count(*) AS c", [{"c": 0}]),
    # aggregate stage feeding an aggregate stage
    ("MATCH (m) WITH count(*) AS c WHERE c > 99 RETURN count(*) AS n", [{"n": 0}]),
], ids=["post_with_where", "having", "limit_0", "skip_past_end", "match_where_then_carry",
        "collect", "count_distinct", "edge_rooted", "agg_then_agg"])
def test_multi_stage_ungrouped_aggregate_keeps_identity_row(query, expected, engine):
    """#1909 item 1: the multi-stage lowering used to drop the identity row for
    every one of these emptying mechanisms and return 0 rows."""
    assert _records(_run(query, engine)) == expected


@pytest.mark.parametrize("engine", ENGINES)
def test_multi_stage_multi_aggregate_identity_row(engine):
    """All identities in one RETURN: count -> 0, collect -> [], min/max/avg -> null."""
    query = ("MATCH (m) WITH m.city AS city, count(*) AS c WHERE c > 99 "
             "RETURN count(*) AS n, collect(city) AS col, min(c) AS mn, max(c) AS mx, avg(c) AS av")
    assert _records(_run(query, engine)) == [
        {"n": 0, "col": [], "mn": None, "mx": None, "av": None}
    ]


@pytest.mark.parametrize("engine", ENGINES)
def test_multi_stage_post_aggregate_expression_over_identity_row(engine):
    """The identity row flows through the post-aggregate projection: count -> 0,
    so `c + 1` is 1 -- NOT an empty frame."""
    query = ("MATCH (m) WITH m.name AS n WHERE n = 'Zed' "
             "WITH count(*) AS c RETURN c + 1 AS c1")
    assert _records(_run(query, engine)) == [{"c1": 1}]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("query,expected", [
    # 3 city groups (NY, SF, null), each of size 2 -> all survive c>1 -> n=3
    ("MATCH (m) WITH m.city AS city, count(*) AS c WHERE c > 1 RETURN count(*) AS n",
     [{"n": 3}]),
    # GROUPED aggregate over an emptied stream stays 0 rows: the identity row is
    # for UNGROUPED aggregates only (openCypher yields one row per group, and
    # there are no groups).
    ("MATCH (m) WITH m.name AS n WHERE n = 'Zed' RETURN n, count(*) AS c", []),
    # non-aggregate RETURN over an emptied stream stays 0 rows
    ("MATCH (m) WITH m.name AS n WHERE n = 'Zed' RETURN n", []),
], ids=["nonempty_having", "grouped_stays_empty", "non_aggregate_stays_empty"])
def test_multi_stage_identity_row_negative_controls(query, expected, engine):
    assert _records(_run(query, engine)) == expected


# ===========================================================================
# 2. Terminal SKIP/LIMIT pages the identity row (#1909 item 2)
# ===========================================================================
# openCypher: the identity row is a real row, so SKIP/LIMIT apply to it.
# LIMIT 0 -> 0 rows; LIMIT n>=1 -> the row; SKIP 0 -> the row; SKIP >=1 -> 0 rows.


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("query,expected", [
    ("UNWIND [] AS x RETURN count(*) AS c LIMIT 1", [{"c": 0}]),
    ("UNWIND [] AS x RETURN count(*) AS c LIMIT 0", []),
    ("UNWIND [] AS x RETURN count(*) AS c SKIP 0", [{"c": 0}]),
    ("UNWIND [] AS x RETURN count(*) AS c SKIP 1", []),
    ("UNWIND [] AS x RETURN count(*) AS c SKIP 0 LIMIT 5", [{"c": 0}]),
    ("UNWIND [] AS x RETURN count(*) AS c, sum(x) AS s LIMIT 2", [{"c": 0, "s": 0}]),
], ids=["limit_1", "limit_0", "skip_0", "skip_1", "skip_0_limit_5", "multi_agg_limit_2"])
def test_row_only_identity_row_paging(query, expected, engine):
    """#1909 item 2: the row-only path bailed out of synthesizing the identity row
    entirely whenever the final stage had SKIP or LIMIT, so `LIMIT 1` returned 0
    rows. The rule is synthesize-then-page, not decline."""
    assert _records(_run(query, engine)) == expected


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("query,expected", [
    ("MATCH (m) WHERE m.name = 'Zed' RETURN count(*) AS c LIMIT 1", [{"c": 0}]),
    ("MATCH (m) WHERE m.name = 'Zed' RETURN count(*) AS c LIMIT 0", []),
    ("MATCH (m) WHERE m.name = 'Zed' RETURN count(*) AS c SKIP 0", [{"c": 0}]),
    ("MATCH (m) WHERE m.name = 'Zed' RETURN count(*) AS c SKIP 1", []),
    ("MATCH (m) WITH m.name AS n WHERE n = 'Zed' RETURN count(*) AS c LIMIT 1", [{"c": 0}]),
    ("MATCH (m) WITH m.name AS n WHERE n = 'Zed' RETURN count(*) AS c LIMIT 0", []),
    ("MATCH (m) WITH m.name AS n WHERE n = 'Zed' RETURN count(*) AS c SKIP 1", []),
], ids=["single_limit_1", "single_limit_0", "single_skip_0", "single_skip_1",
        "multi_limit_1", "multi_limit_0", "multi_skip_1"])
def test_match_rooted_identity_row_paging(query, expected, engine):
    """MATCH-rooted equivalents of the paging rule. `LIMIT 0` / `SKIP 1` used to
    still emit the identity row on the single-stage path."""
    assert _records(_run(query, engine)) == expected


@pytest.mark.parametrize("engine", ENGINES)
def test_sum_identity_over_empty_match_is_zero(engine):
    """openCypher 9 s3.2: sum() over no rows is 0, not null (min/max/avg stay null)."""
    query = ("MATCH (m) WHERE m.name = 'Zed' "
             "RETURN count(*) AS c, sum(m.age) AS s, collect(m.name) AS col, avg(m.age) AS a")
    assert _records(_run(query, engine)) == [{"c": 0, "s": 0, "col": [], "a": None}]


@pytest.mark.parametrize("engine", ENGINES)
def test_nonempty_aggregate_unaffected_by_identity_synthesis(engine):
    """Control: the identity row only ever applies to an EMPTY result. 6 nodes,
    ages 30,30,40,null,40,30 -> count(*) 6, sum 170, avg 170/5 = 34 (nulls skipped)."""
    query = "MATCH (m) RETURN count(*) AS c, sum(m.age) AS s, avg(m.age) AS a"
    assert _records(_run(query, engine)) == [{"c": 6, "s": 170, "a": 34}]


# ===========================================================================
# 3. Cross-engine diagnostics parity (#1909 item 4)
# ===========================================================================


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("query", [
    "MATCH (m) RETURN m.city AS city ORDER BY count(*) DESC",
    "MATCH (m) RETURN m.city AS city, count(*) AS c ORDER BY sum(m.age) DESC",
    "MATCH (m) WITH m.city AS city ORDER BY count(*) DESC RETURN city",
], ids=["no_agg_in_return", "different_agg", "with_stage"])
def test_aggregate_in_order_by_is_a_validation_error_on_both_engines(query, engine):
    """openCypher/Neo4j reject an aggregate introduced by ORDER BY (the sort runs
    AFTER aggregation). #1909 item 4: this used to surface as pandas GFQLTypeError
    [invalid-node-reference] at EXECUTION time and polars NotImplementedError --
    two different exception types and the wrong code for the same rejection."""
    with pytest.raises(GFQLValidationError) as excinfo:
        _run(query, engine)
    assert excinfo.value.code == ErrorCode.E108
    assert "ORDER BY cannot introduce an aggregate" in str(excinfo.value)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("query", [
    "MATCH (m) RETURN stDev(m.age) AS s",
    "MATCH (m) RETURN stDevP(m.age) AS s",
    "MATCH (m) RETURN percentileCont(m.age, 0.5) AS s",
    "MATCH (m) RETURN percentileDisc(m.age, 0.5) AS s",
    "MATCH (m) WITH m.city AS city, stDev(m.age) AS s RETURN city, s",
], ids=["stdev", "stdevp", "percentile_cont", "percentile_disc", "with_stage"])
def test_unsupported_aggregate_functions_are_validation_errors_on_both_engines(query, engine):
    """Same shape: an openCypher aggregate the local compiler does not lower is a
    compile-time GFQLValidationError [unsupported-cypher-query], not an execution
    -time engine-specific exception (#1909 item 4)."""
    with pytest.raises(GFQLValidationError) as excinfo:
        _run(query, engine)
    assert excinfo.value.code == ErrorCode.E108
    assert "aggregate function is not supported" in str(excinfo.value)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("query,expected", [
    # ORDER BY may NAME an aggregate the RETURN already projects -- resolved to the
    # projected output, not rejected. ages 30x3, 40x2, null x1.
    ("MATCH (m) RETURN m.age AS age, count(*) AS cnt ORDER BY count(*) DESC",
     [{"age": 30, "cnt": 3}, {"age": 40, "cnt": 2}, {"age": None, "cnt": 1}]),
    # ... including inside a larger expression
    ("MATCH (m) RETURN m.age AS age, count(*) AS cnt ORDER BY age + count(*)",
     [{"age": 30, "cnt": 3}, {"age": 40, "cnt": 2}, {"age": None, "cnt": 1}]),
], ids=["named_aggregate", "aggregate_inside_expression"])
def test_order_by_naming_a_projected_aggregate_still_serves(query, expected, engine):
    """Positive control for the rejection above: only a NEWLY INTRODUCED aggregate
    is an error. (null sorts last under openCypher ASC null placement.)"""
    assert _records(_run(query, engine)) == expected


# ===========================================================================
# 4. DELIBERATE documented extension: sum()/avg() over booleans (#1909 item 3)
# ===========================================================================


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("query,expected", [
    # ages 30,30,40,null,40,30 -> (age > 35) is F,F,T,null,T,F
    ("MATCH (m) RETURN sum(m.age > 35) AS out", 2),
    ("MATCH (m) RETURN avg(m.age > 35) AS out", 0.4),
], ids=["sum", "avg"])
def test_sum_and_avg_over_booleans_coerce_on_purpose(query, expected, engine):
    """DELIBERATE EXTENSION, not a bug: openCypher/Neo4j REJECT sum()/avg() over
    booleans ("Cannot handle booleans"). pygraphistry keeps the numeric coercion
    on purpose -- `sum(x > k)` is a core dataframe idiom and the answer is
    coherent (False=0, True=1, nulls skipped, so avg is 2/5). Owner call recorded
    in #1909 item 3: conforming would break a useful idiom for no correctness
    gain. Change this only with an explicit decision, never as a "conformance" fix.
    """
    assert _scalar(_run(query, engine)["out"][0]) == expected


@pytest.mark.parametrize("engine", ENGINES)
def test_min_max_over_booleans_is_plain_opencypher(engine):
    """Contrast: min/max over booleans IS openCypher (booleans are orderable),
    and count() counts the 5 non-null comparison results."""
    query = "MATCH (m) RETURN min(m.age > 35) AS mn, max(m.age > 35) AS mx, count(m.age > 35) AS c"
    assert _records(_run(query, engine)) == [{"mn": False, "mx": True, "c": 5}]


# ===========================================================================
# 5. A truthy post-aggregate WHERE sees the identity row at RUNTIME (#1939)
# ===========================================================================
# Whether the identity row survives a post-aggregate WHERE depends on the real
# aggregate value, which the compiler cannot see -- so the lowering injects a
# `fill_empty_row` step at the aggregate itself and the WHERE runs over
# whichever row exists at runtime (real or identity), on every engine.


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("query,expected", [
    # empty stream -> identity {c: 0}; `c = 0` KEEPS it
    ("MATCH (m) WHERE m.name = 'Zed' WITH count(*) AS c WHERE c = 0 RETURN c", [{"c": 0}]),
    ("UNWIND [] AS x WITH count(*) AS c WHERE c = 0 RETURN c", [{"c": 0}]),
    # empty stream, `c > 0` DROPS the identity row
    ("UNWIND [] AS x WITH count(*) AS c WHERE c > 0 RETURN c", []),
    # post-aggregate expression after the surviving identity row
    ("UNWIND [] AS x WITH count(*) AS c WHERE c = 0 RETURN c + 1 AS v", [{"v": 1}]),
    # terminal paging still pages the surviving row
    ("UNWIND [] AS x WITH count(*) AS c WHERE c = 0 RETURN c SKIP 1", []),
    ("UNWIND [] AS x WITH count(*) AS c WHERE c = 0 RETURN c LIMIT 0", []),
    # the other identities survive their own truthy WHEREs
    ("MATCH (m) WHERE m.name = 'Zed' WITH sum(m.age) AS s WHERE s = 0 RETURN s", [{"s": 0}]),
    ("MATCH (m) WHERE m.name = 'Zed' WITH min(m.age) AS mn WHERE mn IS NULL RETURN mn",
     [{"mn": None}]),
    ("MATCH (m) WHERE m.name = 'Zed' WITH collect(m.name) AS l WHERE size(l) = 0 RETURN l",
     [{"l": []}]),
    ("UNWIND [] AS x WITH count(DISTINCT x) AS c WHERE c = 0 RETURN c", [{"c": 0}]),
    # chained: each ungrouped aggregate gets its own runtime fill.
    # c=0 survives `c = 0`; count(c) over that one row is 1; `n = 1` keeps it.
    ("UNWIND [] AS x WITH count(*) AS c WHERE c = 0 WITH count(c) AS n WHERE n = 1 RETURN n",
     [{"n": 1}]),
    # c=0 fails `c = 5`; count over the emptied stream refills n=0; `n = 1` drops it.
    ("UNWIND [] AS x WITH count(*) AS c WHERE c = 5 WITH count(c) AS n WHERE n = 1 RETURN n",
     []),
], ids=["match_where_keeps", "unwind_where_keeps", "unwind_where_drops", "post_expr",
        "skip_pages_out", "limit_pages_out", "sum_identity", "min_is_null", "collect_size",
        "count_distinct", "chained_double_fill_keeps", "chained_double_fill_drops"])
def test_post_aggregate_where_sees_the_identity_row(query, expected, engine):
    assert _records(_run(query, engine)) == expected


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("query,expected", [
    # SOUNDNESS: with 6 nodes the count is 6, `c = 0` removes the REAL row and the
    # identity fill must NOT resurrect it -- a terminal "fill when empty" would.
    ("MATCH (m) WITH count(*) AS c WHERE c = 0 RETURN c", []),
    # the real aggregate value flows through the same WHERE unharmed
    ("MATCH (m) WITH count(*) AS c WHERE c = 6 RETURN c", [{"c": 6}]),
], ids=["real_row_filtered_stays_filtered", "real_row_kept"])
def test_post_aggregate_where_over_a_nonempty_stream_uses_the_real_value(query, expected, engine):
    assert _records(_run(query, engine)) == expected


# ===========================================================================
# 6. polars declines pandas serves (#1909 item 5) -- pinned, not invisible
# ===========================================================================
# Whole-entity grouping and ordering nested collections remain pinned below.
# Missing-property counts now use native null projection and return zero.


@pytest.mark.parametrize("query,expected", [
    # whole-entity grouping: each of the 6 nodes is its own group
    ("MATCH (m) RETURN m, count(*) AS c", 6),
    # aggregate over a MISSING property: openCypher counts non-null values -> 0
    ("MATCH (m) RETURN count(m.nosuch) AS c", 1),
    # ORDER BY after a collect-of-collect
    ("MATCH (m) WITH m.city AS city, collect(m.name) AS names "
     "RETURN collect(names) AS nested ORDER BY nested", 1),
], ids=["whole_entity_grouping", "missing_property_aggregate", "order_by_collect_of_collect"])
def test_pandas_serves_the_polars_decline_families(query, expected):
    assert len(_run(query, "pandas")) == expected


@polars_only
@pytest.mark.parametrize("query", [
    "MATCH (m) RETURN m, count(*) AS c",
    "MATCH (m) WITH m.city AS city, collect(m.name) AS names "
    "RETURN collect(names) AS nested ORDER BY nested",
], ids=["whole_entity_grouping", "order_by_collect_of_collect"])
@pytest.mark.xfail(strict=True, raises=NotImplementedError,
                   reason="#1909 item 5: polars row pipeline has no native cypher expression "
                          "engine for with_/order_by; pandas serves these correctly")
def test_polars_declines_these_aggregate_shapes(query):
    _run(query, "polars")


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("predicate", ["", " WHERE m.name = 'Zed'"])
def test_missing_property_aggregate_value_is_zero(engine, predicate):
    """count() ignores nulls and retains one identity row on an empty stream."""
    query = f"MATCH (m){predicate} RETURN count(m.nosuch) AS c"
    assert _records(_run(query, engine)) == [{"c": 0}]


# ===========================================================================
# 7. Round-005 amplification (mutation-audit round for #1909/#1910)
# ===========================================================================

try:
    import cudf  # noqa: F401
    HAS_CUDF = True
except ImportError:
    HAS_CUDF = False

ALL_ENGINES = ENGINES + [pytest.param("cudf", marks=pytest.mark.skipif(not HAS_CUDF, reason="cudf not installed"))]


def _run_any(query: str, engine: str) -> pd.DataFrame:
    if engine == "cudf":
        import cudf as _cudf
        g = (graphistry.nodes(_cudf.from_pandas(NODES), "id")
             .edges(_cudf.from_pandas(EDGES), "s", "d").bind(edge="eid"))
        out = g.gfql(query, engine="cudf")._nodes
        if hasattr(out, "to_pandas"):
            out = out.to_pandas()
        return out.reset_index(drop=True)
    return _run(query, engine)


@pytest.mark.parametrize("engine", ALL_ENGINES)
@pytest.mark.parametrize("query,expected", [
    # WITH count(*) yields ONE row {c: 0} over the empty stream, so the outer
    # aggregate sees one row, never an empty input.
    ("UNWIND [] AS x WITH count(*) AS c RETURN count(c) AS out", [{"out": 1}]),
    ("UNWIND [] AS x WITH count(*) AS c RETURN min(c) AS out", [{"out": 0}]),
    ("UNWIND [] AS x WITH count(*) AS c RETURN sum(c) AS out", [{"out": 0}]),
    ("UNWIND [] AS x WITH count(*) AS c RETURN collect(c) AS out", [{"out": [0]}]),
    ("MATCH (m) WHERE m.name = 'Zed' WITH count(*) AS c RETURN count(c) AS out", [{"out": 1}]),
], ids=["count_of_count", "min_of_count", "sum_of_count", "collect_of_count", "match_rooted"])
def test_chained_ungrouped_aggregates_see_the_intermediate_identity_row(query, expected, engine):
    """Pivoting the synthesis at the LAST aggregate fabricated 0/null/[] here;
    the earliest all-replayable seed chains the true values."""
    assert _records(_run_any(query, engine)) == expected


@pytest.mark.parametrize("engine", ENGINES)
def test_chained_aggregate_behind_a_filter_keeps_the_final_identity(engine):
    """Both a dropped row and an empty upstream leave the final aggregate an
    empty input, so the last-seed identity n=0 is correct on either branch --
    the chain rule must NOT fire across a post-aggregate WHERE."""
    query = "MATCH (m) WHERE m.name = 'Zed' WITH count(*) AS c WHERE c > 99 RETURN count(*) AS n"
    assert _records(_run(query, engine)) == [{"n": 0}]


@pytest.mark.parametrize("engine", ALL_ENGINES)
@pytest.mark.parametrize("query,expected", [
    ("UNWIND [] AS x RETURN count(*) + 1 AS c", [{"c": 1}]),
    ("UNWIND [] AS x RETURN abs(sum(x)) AS c", [{"c": 0}]),
    ("UNWIND [] AS x RETURN avg(x) * 2 AS c", [{"c": None}]),
    ("UNWIND [] AS x RETURN count(*) AS c, count(*) + 1 AS d", [{"c": 0, "d": 1}]),
], ids=["count_plus_1", "abs_sum", "avg_times_2", "mixed_pure_and_compound"])
def test_compound_aggregate_items_evaluate_over_the_identity_row(query, expected, engine):
    """The replay lane must evaluate post-aggregate expressions over the
    identity row under the user's alias -- never emit a bare identity under an
    internal postagg column (the #1901-lane fabrication this stack fixed)."""
    df = _run_any(query, engine)
    assert not any(str(col).startswith("__cypher") for col in df.columns)
    assert _records(df) == expected


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("params,expected", [
    ({"s": 0}, [{"c": 0}]),
    ({"s": 1}, []),
], ids=["skip_param_0", "skip_param_1"])
def test_identity_row_paging_by_parameter(params, expected, engine):
    out = _graph(engine).gfql("UNWIND [] AS x RETURN count(*) AS c SKIP $s",
                              engine=engine, params=params)._nodes
    if hasattr(out, "to_pandas"):
        out = out.to_pandas()
    assert _records(out.reset_index(drop=True)) == expected


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("params,expected", [
    ({"l": 0}, []),
    ({"l": 2}, [{"c": 0}]),
], ids=["limit_param_0", "limit_param_2"])
def test_identity_row_limit_by_parameter(params, expected, engine):
    out = _graph(engine).gfql("UNWIND [] AS x RETURN count(*) AS c LIMIT $l",
                              engine=engine, params=params)._nodes
    if hasattr(out, "to_pandas"):
        out = out.to_pandas()
    assert _records(out.reset_index(drop=True)) == expected


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("query,field", [
    ("UNWIND [] AS x RETURN count(*) AS c SKIP -1", "skip"),
    ("UNWIND [] AS x RETURN count(*) AS c LIMIT -1", "limit"),
], ids=["negative_skip", "negative_limit"])
def test_negative_paging_values_stay_validation_errors(query, field, engine):
    """Guard the paging lane's edges: Cypher SKIP/LIMIT must be non-negative,
    and the identity-row synthesis must not swallow that rejection."""
    with pytest.raises(GFQLValidationError) as excinfo:
        _run(query, engine)
    assert field in str(excinfo.value)


@pytest.mark.parametrize("engine", ENGINES)
def test_mid_pipeline_paging_before_the_final_aggregate(engine):
    """SKIP inside an earlier WITH pages the (empty) stream, not the identity
    row: the final ungrouped count still emits its row."""
    assert _records(_run("UNWIND [] AS x WITH x AS y SKIP 5 RETURN count(*) AS c", engine)) == [{"c": 0}]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("query", [
    "UNWIND [] AS x RETURN DISTINCT count(*) AS c",
    "UNWIND [] AS x RETURN count(*) AS c ORDER BY c",
], ids=["distinct", "order_by_output"])
def test_distinct_and_order_by_keep_the_identity_row(query, engine):
    assert _records(_run(query, engine)) == [{"c": 0}]


def test_unwind_empty_parameter_list_identity_row():
    """$param-driven empty UNWIND: pandas serves c=0; polars declines UNWIND
    with its typed NIE (parity-or-error)."""
    out = _graph("pandas").gfql("UNWIND $xs AS x RETURN count(x) AS c",
                                engine="pandas", params={"xs": []})._nodes
    assert _records(out.reset_index(drop=True)) == [{"c": 0}]
    if HAS_POLARS:
        with pytest.raises(NotImplementedError):
            _graph("polars").gfql("UNWIND $xs AS x RETURN count(x) AS c",
                                  engine="polars", params={"xs": []})


@pytest.mark.parametrize("engine", ENGINES)
def test_constant_grouping_key_over_empty_stream_stays_empty(engine):
    """`RETURN 1 AS k, count(*)` groups by the constant item: no input rows,
    no groups, no identity row (ungrouped-only rule holds for expression keys)."""
    assert _records(_run("UNWIND [] AS x RETURN 1 AS k, count(*) AS c", engine)) == []


# ===========================================================================
# Comma patterns: MATCH (a)-[r]->(b), (b)-[s]->(c) joins its patterns at
# runtime, and an aggregate over an empty join still yields its one row.
#
#   nodes  1 (v 10)  2 (v 20)  3 (v 30)  4 (v 40)
#   edges  1-R->2  1-S->3  1-S->4  2-T->4
#
# "chain": 2 has no outgoing S. "star": 1 has R but no T, 2 has T but no R.
# "where": R and S meet at 1, but a.v = 20 exceeds neither c.v = 30 nor 40.
# Each query also runs as one path, which must give the same hand-computed rows.
# ===========================================================================

JOIN_NODES = pd.DataFrame({"id": [1, 2, 3, 4], "v": [10, 20, 30, 40]})
JOIN_EDGES = pd.DataFrame({"s": [1, 1, 1, 2], "d": [2, 3, 4, 4], "type": ["R", "S", "S", "T"]})

EMPTY_JOINS = {
    "chain": {"comma": "(a)-[:R]->(b), (b)-[:S]->(c)", "path": "(a)-[:R]->(b)-[:S]->(c)"},
    "star": {"comma": "(b)-[:R]->(a), (b)-[:T]->(c)", "path": "(a)<-[:R]-(b)-[:T]->(c)"},
    "where": {"comma": "(b)-[:R]->(a), (b)-[:S]->(c) WHERE a.v > c.v",
              "path": "(a)<-[:R]-(b)-[:S]->(c) WHERE a.v > c.v"},
}
# Two matches, both with a = 2 and b = 1: c = 3 (v 30) and c = 4 (v 40).
FULL_JOIN = {"comma": "(b)-[:R]->(a), (b)-[:S]->(c)", "path": "(a)<-[:R]-(b)-[:S]->(c)"}

JOIN_ENGINES = ["pandas", "polars", "cudf", "polars-gpu"]


def _join_records(query: str, engine: str):
    if engine != "pandas":
        pytest.importorskip("polars" if engine == "polars" else "cudf")
    if engine == "polars-gpu":
        pytest.importorskip("cudf_polars")
    if engine == "cudf":
        import cudf
        frame = cudf.from_pandas
    else:
        frame = pl.from_pandas if engine.startswith("polars") else pd.DataFrame
    g = graphistry.nodes(frame(JOIN_NODES), "id").edges(frame(JOIN_EDGES), "s", "d")
    out = g.gfql(query, engine=engine)._nodes
    return _records(out.to_pandas() if hasattr(out, "to_pandas") else out)


@pytest.mark.parametrize("engine", JOIN_ENGINES)
@pytest.mark.parametrize("form", ["comma", "path"])
@pytest.mark.parametrize("join", list(EMPTY_JOINS))
@pytest.mark.parametrize("tail,expected", [
    ("RETURN count(*) AS x", [{"x": 0}]),
    ("RETURN count(b) AS x", [{"x": 0}]),
    ("RETURN count(DISTINCT c.v) AS x", [{"x": 0}]),
    ("RETURN sum(c.v) AS x", [{"x": 0}]),
    ("RETURN min(c.v) AS x", [{"x": None}]),
    ("RETURN max(c.v) AS x", [{"x": None}]),
    ("RETURN avg(c.v) AS x", [{"x": None}]),
    ("RETURN collect(c.v) AS x", [{"x": []}]),
    ("RETURN count(*) AS n, sum(c.v) AS s, min(c.v) AS lo, max(c.v) AS hi, collect(c.v) AS l",
     [{"n": 0, "s": 0, "lo": None, "hi": None, "l": []}]),
    ("RETURN count(*) + 1 AS x", [{"x": 1}]),
    ("WITH count(*) AS n RETURN n AS x", [{"x": 0}]),
    ("WITH count(*) AS n RETURN n + 1 AS x", [{"x": 1}]),
    ("WITH c.v AS v RETURN count(v) AS x", [{"x": 0}]),
    # The first count yields one row, so the second counts one row.
    ("WITH count(*) AS n RETURN count(n) AS x", [{"x": 1}]),
    ("RETURN count(*) AS x LIMIT 1", [{"x": 0}]),
    ("RETURN count(*) AS x LIMIT 0", []),
    ("RETURN count(*) AS x SKIP 0", [{"x": 0}]),
    ("RETURN count(*) AS x SKIP 1", []),
    ("WITH count(*) AS n WHERE n = 0 RETURN n AS x", [{"x": 0}]),
    ("WITH count(*) AS n WHERE n > 0 RETURN n AS x", []),
    ("WITH max(c.v) AS m WHERE m IS NULL RETURN m AS x", [{"x": None}]),
    ("RETURN c.v AS k, count(*) AS n", []),
    ("RETURN 1 AS k, count(*) AS n", []),
    ("WITH c.v AS k, sum(c.v) AS s RETURN k, s", []),
], ids=["count", "count_alias", "count_distinct", "sum", "min", "max", "avg", "collect", "all_at_once",
        "count_plus_1", "with", "with_plus_1", "with_carry", "with_count_of_count", "limit_1", "limit_0",
        "skip_0", "skip_1", "where_keeps", "where_drops", "where_null", "grouped", "grouped_constant",
        "grouped_with"])
def test_aggregate_over_empty_comma_join(tail, expected, join, form, engine):
    if join == "where" and form == "path" and engine.startswith("polars"):
        pytest.skip("polars declines a WHERE across two entities of one path by design")
    assert _join_records(f"MATCH {EMPTY_JOINS[join][form]} {tail}", engine) == expected


@pytest.mark.parametrize("engine", JOIN_ENGINES)
@pytest.mark.parametrize("form", ["comma", "path"])
@pytest.mark.parametrize("tail,expected", [
    ("RETURN count(*) AS n, sum(c.v) AS s, min(c.v) AS lo, max(c.v) AS hi",
     [{"n": 2, "s": 70, "lo": 30, "hi": 40}]),
    ("WITH c.v AS v ORDER BY v RETURN collect(v) AS x", [{"x": [30, 40]}]),
    ("RETURN count(*) + 1 AS x", [{"x": 3}]),
    ("RETURN count(*) AS x SKIP 1", []),
    # The real count is 2, so a WHERE that would keep a 0 must not bring one back.
    ("WITH count(*) AS n WHERE n = 0 RETURN n AS x", []),
    ("WITH count(*) AS n WHERE n > 0 RETURN n AS x", [{"x": 2}]),
    ("RETURN c.v AS k, count(*) AS n ORDER BY k", [{"k": 30, "n": 1}, {"k": 40, "n": 1}]),
], ids=["all_at_once", "collect", "count_plus_1", "skip_1", "where_drops", "where_keeps", "grouped"])
def test_aggregate_over_matching_comma_join(tail, expected, form, engine):
    assert _join_records(f"MATCH {FULL_JOIN[form]} {tail}", engine) == expected


@pytest.mark.parametrize("engine", JOIN_ENGINES)
def test_empty_comma_join_after_unwind(engine):
    """Two unwound rows and no match leave no rows to count: one 0, not one per unwound row."""
    query = f"UNWIND [1, 2] AS q MATCH {EMPTY_JOINS['chain']['comma']} RETURN count(*) AS x"
    assert _join_records(query, engine) == [{"x": 0}]


@pytest.mark.parametrize("engine", JOIN_ENGINES)
def test_union_all_of_empty_and_matching_comma_join(engine):
    """Each branch counts on its own: 0 for the empty join, then 2 for the matching one."""
    query = (f"MATCH {EMPTY_JOINS['chain']['comma']} RETURN count(*) AS x "
             f"UNION ALL MATCH {FULL_JOIN['comma']} RETURN count(*) AS x")
    assert _join_records(query, engine) == [{"x": 0}, {"x": 2}]


# An unmatched OPTIONAL MATCH yields one null row, so `count(*)` over it should be 1.
# The "count" case pins the current output, no row, which is NOT the right answer: it
# only guards against a wrong 0. "where" is right as it is, because n = 1 fails n = 0.
@pytest.mark.parametrize("engine", JOIN_ENGINES)
@pytest.mark.parametrize("tail", [
    "RETURN count(*) AS x",
    "WITH count(*) AS n WHERE n = 0 RETURN n AS x",
], ids=["count", "where"])
def test_empty_optional_comma_join_never_counts_zero(tail, engine):
    assert _join_records(f"OPTIONAL MATCH {EMPTY_JOINS['chain']['comma']} {tail}", engine) == []


# A comma pattern after a multi-row scalar WITH runs once per carried row and unions
# the results, so `count(*)` gives one row per matching carried row instead of one in
# all. These pins hold that output as it is: a carried row without a match must not
# add a 0 beside the others. q is 10, 20, 30, 40 and c.v is 30, 40.
PER_ROW = "MATCH (z) WITH z.v AS q "


@pytest.mark.parametrize("engine", JOIN_ENGINES)
@pytest.mark.parametrize("match,tail,expected", [
    (f"{FULL_JOIN['comma']} WHERE c.v > q", "RETURN count(*) AS x", [2, 2, 1]),
    (f"{FULL_JOIN['comma']} WHERE c.v > q", "RETURN sum(c.v) AS x", [70, 70, 40]),
    (f"{FULL_JOIN['comma']} WHERE c.v > q", "RETURN max(c.v) AS x", [40, 40, 40]),
    (f"{FULL_JOIN['comma']} WHERE c.v > q", "WITH count(*) AS n WHERE n = 0 RETURN n AS x", []),
    (EMPTY_JOINS["chain"]["comma"], "RETURN count(*) AS x", []),
    (EMPTY_JOINS["chain"]["comma"], "RETURN sum(c.v) AS x", []),
    (EMPTY_JOINS["chain"]["comma"], "RETURN max(c.v) AS x", []),
    (EMPTY_JOINS["chain"]["comma"], "WITH count(*) AS n WHERE n = 0 RETURN n AS x", []),
], ids=["mixed_count", "mixed_sum", "mixed_max", "mixed_where", "empty_count", "empty_sum", "empty_max",
        "empty_where"])
def test_comma_join_per_carried_row_gets_no_extra_row(match, tail, expected, engine):
    records = _join_records(f"{PER_ROW}MATCH {match} {tail}", engine)
    assert [record["x"] for record in records] == expected


@pytest.mark.parametrize("engine", JOIN_ENGINES)
@pytest.mark.parametrize("tail,expected", [
    ("RETURN count(*) AS x", 0),
    ("RETURN sum(c.v) AS x", 0),
    ("RETURN max(c.v) AS x", None),
    ("WITH count(*) AS n WHERE n = 0 RETURN n AS x", 0),
], ids=["count", "sum", "max", "where"])
def test_empty_comma_join_after_one_carried_row(tail, expected, engine):
    """With exactly one carried row the single run covers the whole stream, so its one row is due."""
    query = f"MATCH (z {{id: 1}}) WITH z.v AS q MATCH {EMPTY_JOINS['chain']['comma']} {tail}"
    assert _join_records(query, engine) == [{"x": expected}]
