"""Small CPU filters preserve expression filtering, including errors and fallback."""
import datetime
import warnings

import pytest

pl = pytest.importorskip("polars")
from polars.testing import assert_frame_equal
import graphistry
from graphistry.Engine import Engine
from graphistry.compute.ast import n
from graphistry.compute.ast_temporal import DateTimeValue, DateValue, TimeValue
from graphistry.compute.chain_fast_paths import _verify_scalar_filters_on_hit
from graphistry.compute.exceptions import GFQLSchemaError
from graphistry.compute.gfql.lazy import ExecutionTarget, target_mode
from graphistry.compute.gfql.lazy.engine.polars.predicates import (
    _filter_singleton_equalities, _filter_small_equalities, filter_by_dict_polars, filter_expr_by_dict_polars,
)
from graphistry.compute.predicates.is_in import is_in, is_not_in
from graphistry.compute.predicates.numeric import gt
from graphistry.compute.predicates.str import contains
from graphistry.tests.compute.gfql.test_endpoint_closure_matrix import _require_engine


def oracle(frame, filters):
    expr = filter_expr_by_dict_polars(frame, filters)
    return frame if expr is None else frame.filter(expr)


@pytest.mark.parametrize("dtype,bits,signed", [
    (pl.Int8, 8, True), (pl.Int16, 16, True), (pl.Int32, 32, True), (pl.Int64, 64, True),
    (pl.UInt8, 8, False), (pl.UInt16, 16, False), (pl.UInt32, 32, False), (pl.UInt64, 64, False),
])
@pytest.mark.parametrize("height", [1, 2, 32, 33, 1024, 1025])
def test_integer_boundaries(dtype, bits, signed, height):
    low, high = (-(2 ** (bits - 1)), 2 ** (bits - 1) - 1) if signed else (0, 2**bits - 1)
    for actual in (None, low, high, 0, 1):
        frame = pl.DataFrame({"x": pl.Series([actual] * height, dtype=dtype), "keep": ["payload"] * height})
        original = frame.clone()
        for expected in (low - 1, low, high, high + 1, -1, 0, 1, 2**53 + 1, 2**63 - 1):
            filters = {"x": expected}
            assert_frame_equal(filter_by_dict_polars(frame, filters), oracle(frame, filters))
            verified = _verify_scalar_filters_on_hit(frame, filters, Engine.POLARS)
            if verified is not None:
                assert_frame_equal(verified, oracle(frame, filters))
        assert_frame_equal(frame, original)


@pytest.mark.parametrize("height", [1, 33, 1024, 1025, 100000])
@pytest.mark.parametrize("kind", ["category", "enum", "float32", "float64", "ms", "us", "ns"])
@pytest.mark.parametrize("pattern", ["all", "none", "partial", "nulls"])
def test_typed_native_equality_preserves_expression_values_order_and_isolation(height, kind, pattern):
    if kind in ("category", "enum"):
        dtype = pl.Categorical if kind == "category" else pl.Enum(["雪", "other"])
        hit, miss, expected = "雪", "other", "雪"
    elif kind.startswith("float"):
        dtype = pl.Float32 if kind == "float32" else pl.Float64
        hit, miss, expected = 0.1, float("nan"), 0.1
    else:
        dtype = pl.Datetime(kind)
        hit = {"ms": 1000, "us": 1000000, "ns": 1000000000}[kind]
        miss = hit + 1
        expected = "1970-01-01T00:00:01"
    values = [
        hit if pattern == "all" or pattern != "none" and index % 2 == 0
        else None if pattern == "nulls" else miss
        for index in range(height)
    ]
    column = pl.Series("v", values, dtype=pl.Int64).cast(dtype) if kind in ("ms", "us", "ns") else (
        pl.Series("v", values, dtype=dtype)
    )
    frame = pl.DataFrame([column, pl.Series("order", range(height))])
    original = frame.clone()
    result = filter_by_dict_polars(frame, {"v": expected})
    assert_frame_equal(result, oracle(frame, {"v": expected}))
    result.replace_column(1, pl.Series("order", [999] * result.height, dtype=pl.Int64))
    assert_frame_equal(frame, original)


def test_typed_native_equality_preserves_later_schema_error_after_no_match():
    from graphistry.compute.exceptions import GFQLSchemaError

    frame = pl.DataFrame({"v": [0.1] * 33, "s": ["text"] * 33})
    filters = {"v": 2.0, "s": 123}
    with pytest.raises(GFQLSchemaError) as expected:
        oracle(frame, filters)
    with pytest.raises(GFQLSchemaError) as actual:
        filter_by_dict_polars(frame, filters)
    assert actual.value.code == expected.value.code
    assert actual.value.context == expected.value.context


def test_gpu_target_declines_native_typed_series_comparison(monkeypatch):
    from graphistry.compute.gfql import lazy

    frame = pl.DataFrame({"v": [0.1] * 33})
    def forbidden(*args, **kwargs):
        raise AssertionError("GPU target must retain canonical expression execution")
    monkeypatch.setattr(pl.Series, "__eq__", forbidden)
    monkeypatch.setattr(lazy, "collect_active", lambda lazy_frame, **kwargs: lazy_frame.collect(engine="cpu"))
    with target_mode(ExecutionTarget.GPU):
        assert_frame_equal(filter_by_dict_polars(frame, {"v": 0.1}), oracle(frame, {"v": 0.1}))


@pytest.mark.parametrize("dtype,value,expected", [
    (pl.Boolean, True, True), (pl.Boolean, False, True), (pl.Boolean, None, False),
    (pl.String, "", ""), (pl.String, "雪", "雪"), (pl.String, None, "x"),
    (pl.String, "date('2020-01-01')", "date('2020-01-01')"),
])
def test_supported_scalar_parity(dtype, value, expected):
    frame = pl.DataFrame({"x": pl.Series([value], dtype=dtype)})
    result = _filter_singleton_equalities(frame, {"x": expected})
    assert result is not None
    assert_frame_equal(result, oracle(frame, {"x": expected}))


@pytest.mark.parametrize("value", [1.0, float("nan"), None, [1], True, "1"])
def test_unsupported_values_and_errors(value):
    frame = pl.DataFrame({"first": [False], "x": [1]})
    filters = {"first": True, "x": value}
    assert _filter_singleton_equalities(frame, filters) is None
    try:
        expected = oracle(frame, filters)
    except Exception as error:
        with pytest.raises(type(error)) as caught:
            filter_by_dict_polars(frame, filters)
        assert str(caught.value) == str(error)
    else:
        assert_frame_equal(filter_by_dict_polars(frame, filters), expected)


@pytest.mark.parametrize("frame,filters", [
    (pl.DataFrame({"x": []}, schema={"x": pl.Int64}), {"x": 1}),
    (pl.DataFrame({"x": [1, 1]}), {"x": 1}),
    (pl.DataFrame({"x": [1]}).lazy(), {"x": 1}),
    (pl.DataFrame({"x": [1]}), {}),
    (pl.DataFrame({"x": [None]}), {"x": 1}),
    (pl.DataFrame({"type": ["Person"]}), {"label__Person": True}),
    (pl.DataFrame({"labels": [["Person"]]}), {"labels": "Person"}),
    (pl.DataFrame({"label__Person": [True]}), {"type": "Person"}),
    (pl.DataFrame({"x": [1.0]}), {"x": 1}),
])
def test_fallback_parity(frame, filters):
    assert _filter_singleton_equalities(frame, filters) is None
    actual, expected = filter_by_dict_polars(frame, filters), oracle(frame, filters)
    if isinstance(actual, pl.LazyFrame):
        actual, expected = actual.collect(), expected.collect()
    assert_frame_equal(actual, expected)


def test_missing_column_error_after_mismatch():
    frame = pl.DataFrame({"x": [1]})
    filters = {"x": 2, "missing": 1}
    assert _filter_singleton_equalities(frame, filters) is None
    with pytest.raises(Exception) as expected:
        oracle(frame, filters)
    with pytest.raises(type(expected.value)) as actual:
        filter_by_dict_polars(frame, filters)
    assert str(actual.value) == str(expected.value)


def test_gpu_target_declines_scalar_read(monkeypatch):
    from graphistry.compute.gfql import lazy

    frame = pl.DataFrame({"x": [1]})
    def forbidden(*args, **kwargs):
        raise AssertionError("GPU target must not extract a Python scalar")
    monkeypatch.setattr(pl.Series, "item", forbidden)
    monkeypatch.setattr(lazy, "collect_active", lambda lazy_frame, **kwargs: lazy_frame.collect(engine="cpu"))
    with target_mode(ExecutionTarget.GPU):
        assert _filter_singleton_equalities(frame, {"x": 1}) is None
        assert _verify_scalar_filters_on_hit(frame, {"x": 1}, Engine.POLARS) is None
        assert_frame_equal(filter_by_dict_polars(frame, {"x": 1}), frame)


@pytest.mark.parametrize("height", [2, 3, 31, 32, 33])
@pytest.mark.parametrize("dtype,hit,miss", [(pl.Int64, 2**53 + 1, 2**53),
                                           (pl.String, "雪", ""), (pl.Boolean, True, False)])
@pytest.mark.parametrize("pattern", ["all", "none", "prefix", "suffix", "alternating", "nulls"])
def test_small_filter_expression_parity(height, dtype, hit, miss, pattern):
    flags = {"all": [True] * height, "none": [False] * height,
             "prefix": [i < height // 2 for i in range(height)],
             "suffix": [i >= height // 2 for i in range(height)],
             "alternating": [i % 2 == 0 for i in range(height)],
             "nulls": [i % 3 == 0 for i in range(height)]}[pattern]
    values = [hit if flag else None if pattern == "nulls" else miss for flag in flags]
    frame = pl.DataFrame({"x": pl.Series(values, dtype=dtype), "order": range(height)})
    original = frame.clone()
    filters = {"x": hit}
    direct = _filter_small_equalities(frame, filters)
    if height <= 32:
        assert direct is not None
        assert_frame_equal(direct, oracle(frame, filters))
    else:
        assert direct is None
    assert_frame_equal(filter_by_dict_polars(frame, filters), oracle(frame, filters))
    assert_frame_equal(frame, original)


@pytest.mark.parametrize("height", [2, 32])
@pytest.mark.parametrize("filters", [{"x": 99, "missing": 1}, {"x": 99, "s": 1},
                                    {"x": 99, "s": ["a"]}, {"x": 99, "x2": 1.0}])
def test_small_filter_preserves_later_fallback_or_error(height, filters):
    frame = pl.DataFrame({"x": [1] * height, "s": ["a"] * height, "x2": [1] * height})
    assert _filter_small_equalities(frame, filters) is None
    try:
        expected = oracle(frame, filters)
    except Exception as error:
        with pytest.raises(type(error)) as caught:
            filter_by_dict_polars(frame, filters)
        assert str(caught.value) == str(error)
    else:
        assert_frame_equal(filter_by_dict_polars(frame, filters), expected)


def test_small_gpu_filter_does_not_extract_values(monkeypatch):
    from graphistry.compute.gfql import lazy

    frame = pl.DataFrame({"x": [1, 2, None]})
    def forbidden(*args, **kwargs):
        raise AssertionError("GPU target must not extract Python values")
    monkeypatch.setattr(pl.Series, "to_list", forbidden)
    monkeypatch.setattr(lazy, "collect_active", lambda lazy_frame, **kwargs: lazy_frame.collect(engine="cpu"))
    with target_mode(ExecutionTarget.GPU):
        assert _filter_small_equalities(frame, {"x": 1}) is None
        assert _verify_scalar_filters_on_hit(frame, {"x": 1}, Engine.POLARS) is None
        assert_frame_equal(filter_by_dict_polars(frame, {"x": 1}), frame.slice(0, 1))


@pytest.mark.parametrize("reverse", [False, True])
def test_small_filter_intersects_multiple_supported_predicates(reverse):
    frame = pl.DataFrame({"x": [1, 1, 2, 1, 1, None],
                          "flag": [True, False, True, True, None, True],
                          "order": range(6)})
    entries = [("x", 1), ("flag", True)]
    filters = dict(reversed(entries) if reverse else entries)
    actual = _filter_small_equalities(frame, filters)
    assert actual is not None
    assert actual.get_column("order").to_list() == [0, 3]
    assert_frame_equal(actual, oracle(frame, filters))


@pytest.mark.parametrize("height", [33, 1024])
@pytest.mark.parametrize("dtype,hit,miss", [
    (pl.Int64, 1, 2), (pl.Float64, 0.25, 0.5), (pl.Categorical, "雪", "other"),
])
def test_native_partial_nullable_scalar_filter_preserves_values_without_planning(height, dtype, hit, miss, monkeypatch):
    values = [hit if i % 3 == 0 else None if i % 3 == 1 else miss for i in range(height)]
    frame = pl.DataFrame({"v": pl.Series(values, dtype=dtype), "order": range(height)})
    expected = oracle(frame, {"v": hit})
    original = frame.clone()

    def forbidden(*args, **kwargs):
        raise AssertionError("Native scalar filtering must not plan or export source columns")

    with monkeypatch.context() as patch:
        patch.setattr(pl.LazyFrame, "collect", forbidden)
        if hasattr(pl.LazyFrame, "_collect_eager"):
            patch.setattr(pl.LazyFrame, "_collect_eager", forbidden)
        patch.setattr(pl.Series, "to_numpy", forbidden)
        result = filter_by_dict_polars(frame, {"v": hit})
    assert_frame_equal(result, expected)
    result.replace_column(1, pl.Series("order", [999] * result.height, dtype=pl.Int64))
    assert_frame_equal(frame, original)


@pytest.mark.parametrize("dtype,text", [
    (pl.Datetime("ms"), "2026-01-01T00:00:00.123"),
    (pl.Datetime("us"), "2026-01-01T00:00:00.123456"),
    (pl.Datetime("ns"), "2026-01-01T00:00:00.123456"),
    (pl.Date, "2026-01-01"), (pl.Time, "12:00:00"),
    (pl.Duration("us"), "1 day"),
])
@pytest.mark.parametrize("gpu_target", [False, True])
def test_empty_temporal_text_preserves_schema(dtype, text, gpu_target, monkeypatch):
    from graphistry.compute.gfql import lazy

    frame = pl.DataFrame(schema={"time": dtype, "payload": pl.String})
    original = frame.clone()
    if gpu_target:
        monkeypatch.setattr(lazy, "collect_active", lambda lazy_frame, **kwargs: lazy_frame.collect(engine="cpu"))
    with target_mode(ExecutionTarget.GPU if gpu_target else ExecutionTarget.CPU):
        assert_frame_equal(filter_by_dict_polars(frame, {"time": text}), original)
    assert_frame_equal(frame, original)


@pytest.mark.parametrize("dtype", [pl.Datetime("us"), pl.Date, pl.Time, pl.Duration("us")])
@pytest.mark.parametrize("gpu_target", [False, True])
def test_empty_temporal_malformed_text_preserves_behavior(dtype, gpu_target, monkeypatch):
    from graphistry.compute.gfql import lazy

    frame = pl.DataFrame(schema={"time": dtype})
    original = frame.clone()
    if gpu_target:
        monkeypatch.setattr(lazy, "collect_active", lambda lazy_frame, **kwargs: lazy_frame.collect(engine="cpu"))
    with target_mode(ExecutionTarget.GPU if gpu_target else ExecutionTarget.CPU):
        if isinstance(dtype, pl.Duration):
            assert_frame_equal(filter_by_dict_polars(frame, {"time": "invalid-temporal"}), original)
        else:
            with pytest.raises(pl.exceptions.InvalidOperationError):
                filter_by_dict_polars(frame, {"time": "invalid-temporal"})
    assert_frame_equal(frame, original)


DAYS = [datetime.date(2024, 1, 1), datetime.date(2024, 1, 2), None]
TIMES = [datetime.time(9), datetime.time(14, 30), None]
SPANS = [datetime.timedelta(days=1), datetime.timedelta(hours=1), None]


@pytest.mark.parametrize("as_filter", [list, is_in])
@pytest.mark.parametrize("cells,options,expected", [
    (DAYS, ["2024-01-01"], [0]),
    (DAYS, [DateValue("2024-01-01"), None], [0]),
    (DAYS, [datetime.date(2024, 1, 2), datetime.date(2024, 1, 1)], [0, 1]),
    (DAYS, [datetime.datetime(2024, 1, 1), datetime.datetime(2024, 1, 2, 12)], [0]),
    (DAYS, [DateTimeValue("2024-01-01T12:00:00")], []),
    (TIMES, ["14:30:00"], [1]),
    (TIMES, ["09:00:00.000000000"], [0]),
    ([datetime.time(9, microsecond=123456), datetime.time(9), None], ["09:00:00.123456000"], [0]),
    (DAYS, [DateTimeValue("2024-01-01T00:00:00Z")], []),
    (TIMES, [TimeValue("14:30:00"), datetime.time(9)], [0, 1]),
    (SPANS, ["1 day"], [0]),
])
def test_membership_on_date_time_and_duration_columns(as_filter, cells, options, expected):
    frame = pl.DataFrame({"order": range(3), "v": cells})
    assert oracle(frame, {"v": as_filter(options)}).get_column("order").to_list() == expected


@pytest.mark.parametrize("cells,options", [
    (DAYS, ["not-a-date"]), (DAYS, [TimeValue("14:30:00")]), (DAYS, [20240101]),
    (TIMES, ["not-a-time"]), (TIMES, [DateValue("2024-01-01")]), (SPANS, ["not-a-duration"]),
    (TIMES, ["09:00:00.000000001"]), (TIMES, ["09:00:00+01:00"]),
    (TIMES, [datetime.time(9, tzinfo=datetime.timezone.utc)]),
])
def test_membership_with_an_incomparable_temporal_option_is_a_schema_error(cells, options):
    with pytest.raises(GFQLSchemaError, match='column "v"'):
        oracle(pl.DataFrame({"v": cells}), {"v": options})


@pytest.mark.parametrize("cells", [[1, 2], [0.5, 2.0], ["a", "b"], [None, None]])
def test_temporal_option_matches_no_number_string_or_null(cells):
    frame = pl.DataFrame({"v": cells})
    assert oracle(frame, {"v": [DateValue("2024-01-01")]}).is_empty()
    assert_frame_equal(oracle(frame, {"v": [DateValue("2024-01-01"), cells[1]]}), oracle(frame, {"v": [cells[1]]}))


@pytest.mark.parametrize("engine", ["polars", "polars-gpu"])
@pytest.mark.parametrize("column,options,expected", [
    ("d", ["2024-01-01"], [0]), ("d", DAYS[:2], [0, 1]), ("d", [datetime.datetime(2024, 1, 2, 12)], []),
    ("t", ["14:30:00"], [1]), ("s", ["1 day"], [0]),
])
def test_temporal_membership_on_every_polars_engine(engine, column, options, expected):
    _require_engine(engine)
    cells = {"d": DAYS, "t": TIMES, "s": SPANS}[column]
    g = graphistry.nodes(pl.DataFrame({"id": [0, 1, 2], column: cells}), "id")
    try:
        result = g.gfql([n({column: is_in(options)})], engine=engine)
    except NotImplementedError as exc:
        unsupported_time = (
            "Time of day dtype not implemented" in str(exc)
            or "Time nested inside another dtype is not supported" in str(exc)
        )
        if engine != "polars-gpu" or column != "t" or not unsupported_time:
            raise
        assert "polars-gpu" in str(exc)
        return
    assert result._nodes["id"].to_list() == expected


@pytest.mark.parametrize("options", [["2024-01-01"], DAYS[:2], [datetime.datetime(2024, 1, 2, 12)]])
def test_date_membership_agrees_with_the_pandas_engine(options):
    g = graphistry.nodes(pl.DataFrame({"id": [0, 1, 2], "d": DAYS}), "id")
    polars, pandas = (g.gfql([n({"d": is_in(options)})], engine=e)._nodes["id"] for e in ("polars", "pandas"))
    assert polars.to_list() == pandas.tolist()


@pytest.mark.parametrize("frame,filters", [
    (pl.LazyFrame({"x": [1, 5]}), {"x": 5}),
    (pl.LazyFrame({"x": [1, 5]}), {"x": gt(1)}),
    (pl.LazyFrame({"x": [1, 5], "s": ["a", "b"]}), {"s": contains("b"), "x": [1, 5]}),
    (pl.LazyFrame({"id": [1, 2], "type": ["Person", "City"]}), {"label__Person": True}),
    (pl.LazyFrame({"label__Person": [True, False]}), {"type": "Person"}),
])
def test_lazy_frame_filter_reads_schema_without_performance_warning(frame, filters):
    """#2364: column and dtype lookups on a LazyFrame go through ``collect_schema()``."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", pl.exceptions.PerformanceWarning)
        actual = filter_by_dict_polars(frame, filters)
    assert_frame_equal(actual.collect(), oracle(frame.collect(), filters))


def test_lazy_frame_missing_column_error_lists_columns_without_performance_warning():
    frame = pl.LazyFrame({"x": [1]})
    with warnings.catch_warnings():
        warnings.simplefilter("error", pl.exceptions.PerformanceWarning)
        with pytest.raises(GFQLSchemaError) as raised:
            filter_by_dict_polars(frame, {"missing": 1})
    assert raised.value.context["suggestion"] == "Available columns: x"


def test_cypher_edge_property_filter_does_not_warn_on_lazy_candidates():
    """#2364: the Polars rows pipeline filters edges as a LazyFrame."""
    nodes = pl.DataFrame({"id": [1, 2, 3], "v": [1, 2, 3]})
    edges = pl.DataFrame({"s": [1, 2], "d": [2, 3], "w": [5, 6]})
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    with warnings.catch_warnings():
        warnings.simplefilter("error", pl.exceptions.PerformanceWarning)
        result = g.gfql("MATCH (n)-[e {w: 5}]->(m) WHERE m.v > 1 RETURN m.id AS id", engine="polars")
    assert result._nodes["id"].to_list() == [2]


@pytest.mark.parametrize("day", [datetime.datetime, datetime.date])
def test_cypher_temporal_relationship_filter_does_not_warn_on_lazy_candidates(day):
    """#2364: a temporal relationship property filter reaches resolve_filter_column on a LazyFrame."""
    nodes = pl.DataFrame({"id": [1, 2, 3, 4]})
    edges = pl.DataFrame({"s": [1, 2, 3], "d": [2, 3, 4], "t": [day(2020, 3, 11), day(2020, 3, 12), day(2020, 3, 13)]})
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    with warnings.catch_warnings():
        warnings.simplefilter("error", pl.exceptions.PerformanceWarning)
        result = g.gfql('MATCH (a)-[r {t: date("2020-03-12")}]->(b) WHERE b.id > 1 RETURN b.id AS id, r.t AS t', engine="polars")
    assert result._nodes.to_dicts() == [{"id": 3, "t": day(2020, 3, 12)}]


@pytest.mark.parametrize("column, options, expected", [
    ("kind", ["bot"], ["b", "d"]),
    ("kind", ["bot", None], []),
    ("kind", [None], []),
    ("kind", ["bot", 2, None], []),
    ("kind", [], ["a", "b", "c", "d"]),
    ("score", [1, 4.5], ["b"]),
    ("day", ["2024-01-02"], ["a", "d"]),
    ("day", [datetime.date(2024, 1, 2)], ["a", "d"]),
    ("day", ["2024-01-02", None], []),
    ("day", [None], []),
    ("day", [], ["a", "b", "c", "d"]),
    ("missing", ["x"], []),
    ("missing", ["x", None], []),
    ("missing", [], ["a", "b", "c", "d"]),
])
@pytest.mark.parametrize("engine", ["pandas", "polars", "polars-lazy"])
def test_is_not_in_matches_pandas(engine, column, options, expected):
    nodes = pl.DataFrame({
        "id": ["a", "b", "c", "d"],
        "kind": ["bot", "human", None, "admin"],
        "score": [1.0, 2.0, None, 4.5],
        "day": [datetime.datetime(2024, 1, 1), datetime.datetime(2024, 1, 2), None, datetime.datetime(2024, 1, 4)],
    })
    edges = pl.DataFrame({"s": ["a"], "d": ["b"]})
    if engine == "pandas":
        nodes, edges = nodes.to_pandas(), edges.to_pandas()
    elif engine == "polars-lazy":
        nodes, edges = nodes.lazy(), edges.lazy()
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    out = g.gfql([n({column: is_not_in(options)})], engine=engine.split("-")[0])._nodes
    out = out.collect() if isinstance(out, pl.LazyFrame) else out
    assert sorted(out["id"].to_list()) == expected


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("options", [["bot"], ["bot", None], [None], []])
def test_is_not_in_matches_the_cypher_filter(engine, options):
    nodes = pl.DataFrame({"id": ["a", "b", "c"], "kind": ["bot", "human", None]})
    edges = pl.DataFrame({"s": ["a"], "d": ["b"]})
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    g_pandas = graphistry.nodes(nodes.to_pandas(), "id").edges(edges.to_pandas(), "s", "d")
    # Cypher runs on pandas: Polars declines NOT IN with an empty list or a null in it.
    literal = ", ".join("null" if opt is None else f"'{opt}'" for opt in options)
    cypher = g_pandas.gfql(f"MATCH (n) WHERE NOT (n.kind IN [{literal}]) RETURN n.id AS id", engine="pandas")._nodes
    chain = (g_pandas if engine == "pandas" else g).gfql([n({"kind": is_not_in(options)})], engine=engine)._nodes
    assert sorted(chain["id"].to_list()) == sorted(cypher["id"].to_list())


def test_is_not_in_declines_what_is_in_declines():
    with pytest.raises(NotImplementedError, match="IsNotIn"):
        filter_by_dict_polars(pl.DataFrame({"x": ["a"]}), {"x": is_not_in(["a", 1])})
    with pytest.raises(GFQLSchemaError):
        filter_by_dict_polars(pl.DataFrame({"x": pl.Series([object()], dtype=pl.Object)}), {"x": is_not_in(["a"])})
