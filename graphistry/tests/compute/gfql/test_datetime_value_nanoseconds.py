"""#3249: a datetime bound keeps its nanoseconds.

``DateTimeValue`` parsed ISO text through ``datetime``, which stops at microseconds, so
``eq`` could select the row one tick before the bound and a strict ``gt`` could include
the bound itself, on pandas and Polars alike.

ORACLES ARE INTEGER TICKS written as literals, and the GFQL expectations are node ids
read off the fixture by hand. Engine agreement is never the expected value.
"""
import pandas as pd
import pytest

import graphistry
from graphistry.compute.ast import n
from graphistry.compute.ast_temporal import DateTimeValue, temporal_value_from_json
from graphistry.compute.exceptions import GFQLTypeError
from graphistry.compute.predicates.comparison import eq, ge, gt, lt

from .polars_test_utils import node_id_set


@pytest.mark.parametrize("iso,ticks", [
    ("2020-01-01T00:00:00.123456001", 1577836800123456001),
    ("1969-12-31T23:59:59.999999999", -1),
    ("1969-12-31T23:59:59.999999", -1000),
    ("2020-01-01T00:00:00.123456", 1577836800123456000),
    ("2020-01-01T00:00:00.1234567", 1577836800123456700),
    ("2020-01-01T00:00:00,123456001", 1577836800123456001),
    ("2020-01-01T01:00:00.123456001+01:00", 1577836800123456001),
    ("20200101T000000.123456001Z", 1577836800123456001),
    ("2020-01-01T00:00:00.123456001000", 1577836800123456001),
    ("1677-09-21T00:12:43.145224193", -9223372036854775807),
    ("1677-09-21T00:12:43.145224999", -9223372036854775001),
    ("1677-09-21T01:12:43.145224193+01:00", -9223372036854775807),
    ("1677-09-20T23:12:43.145224193-01:00", -9223372036854775807),
    ("16770921T001243.145224193Z", -9223372036854775807),
    ("2262-04-11T23:47:16.854775807", 9223372036854775807),
])
def test_iso_value_keeps_nanosecond_ticks(iso, ticks):
    assert DateTimeValue(iso).as_pandas_value().value == ticks


@pytest.mark.parametrize("ts", [
    pd.Timestamp(1577836800123456001),
    pd.Timestamp(-1),
    pd.Timestamp(1577836800123456001, tz="UTC").tz_convert("Asia/Kolkata"),
    pd.Timestamp.min,
    pd.Timestamp(-9223372036854775001),
    pd.Timestamp.max,
])
def test_pandas_timestamp_and_wire_round_trip_keep_ticks(ts):
    value = DateTimeValue.from_pandas_timestamp(ts)
    assert value.as_pandas_value().value == ts.value
    assert temporal_value_from_json(value.to_json()).as_pandas_value().value == ts.value


def test_microsecond_value_outside_nanosecond_range_still_parses():
    assert DateTimeValue("3000-01-01T00:00:00.000001").as_pandas_value().year == 3000


@pytest.mark.parametrize("iso", [
    "2020-01-01T00:00:00.1234567891",
    "3000-01-01T00:00:00.000000001",
    "1677-09-21T00:12:43.145224192",
    "1677-09-21T01:12:43.145224192+01:00",
    "2262-04-11T23:47:16.854775808",
])
def test_unrepresentable_nanoseconds_are_declined(iso):
    with pytest.raises(GFQLTypeError):
        DateTimeValue(iso)


ALL_ENGINES = ["pandas", "polars", "cudf", "polars-gpu"]


def _frame(pdf: pd.DataFrame, engine: str):
    if engine == "polars":
        return pytest.importorskip("polars").from_pandas(pdf)
    if engine == "cudf":
        return pytest.importorskip("cudf", reason="cudf engine lane requires a GPU box").from_pandas(pdf)
    if engine == "polars-gpu":
        pytest.importorskip("cudf_polars", reason="polars-gpu lane requires cudf_polars on a GPU box")
        return pytest.importorskip("polars").from_pandas(pdf)
    return pdf


def _graph(bound: pd.Timestamp, engine: str, indexed: bool):
    # ids 1..4 hold bound-2, bound-1, bound and bound+1 ticks; id 5 is null
    ticks = [bound.value - 2, bound.value - 1, bound.value, bound.value + 1]
    nodes = pd.DataFrame({"id": [1, 2, 3, 4, 5], "ts": list(pd.to_datetime(ticks, unit="ns")) + [pd.NaT]})
    edges = pd.DataFrame({"s": [1, 2, 3, 4], "d": [2, 3, 4, 5]})
    g = graphistry.nodes(_frame(nodes, engine), "id").edges(_frame(edges, engine), "s", "d")
    return g.create_index("node_prop", column="ts", engine=engine) if indexed else g


BOUNDS = {
    "after epoch": pd.Timestamp("2020-01-01T00:00:00.123456001"),
    "before epoch": pd.Timestamp("1969-12-31T23:59:59.999999999"),
    "lower limit": pd.Timestamp(-9223372036854775805),
    "upper limit": pd.Timestamp(9223372036854775806),
}


@pytest.mark.parametrize("indexed", [False, True], ids=["scan", "resident index"])
@pytest.mark.parametrize("bound", sorted(BOUNDS))
@pytest.mark.parametrize("engine", ALL_ENGINES)
def test_gfql_comparisons_use_the_exact_bound(engine, bound, indexed):
    g = _graph(BOUNDS[bound], engine, indexed)
    t = BOUNDS[bound]
    for label, predicate, expected in [
        ("eq", eq(t), {3}),
        ("gt", gt(t), {4}),
        ("ge", ge(t), {3, 4}),
        ("lt", lt(t), {1, 2}),
    ]:
        got = node_id_set(g.gfql([n({"ts": predicate})], engine=engine))
        assert got == expected, f"{engine} {bound} {label}"


@pytest.mark.parametrize("engine", ALL_ENGINES)
def test_gfql_microsecond_control(engine):
    # bound-1 tick of the after-epoch case is microsecond-aligned; the before-epoch floor matches no row
    after = _graph(BOUNDS["after epoch"], engine, False)
    before = _graph(BOUNDS["before epoch"], engine, False)
    assert node_id_set(after.gfql([n({"ts": eq(BOUNDS["after epoch"].floor("us"))})], engine=engine)) == {2}
    assert node_id_set(before.gfql([n({"ts": eq(BOUNDS["before epoch"].floor("us"))})], engine=engine)) == set()
