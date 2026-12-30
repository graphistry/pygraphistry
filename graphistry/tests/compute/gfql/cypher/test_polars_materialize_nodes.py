"""Polars edges-only ``materialize_nodes()`` and the endpoint supertype it casts to (#3393)."""

import datetime
from decimal import Decimal

import pytest

pl = pytest.importorskip("polars")

import graphistry
from graphistry.compute.gfql.lazy.engine.polars.dtypes import endpoint_supertype


def _nodes(edges):
    return graphistry.edges(edges, "s", "d").materialize_nodes(engine="polars")._nodes


# Numeric endpoints take Polars' own supertype. Polars 2 widens UInt64 with Int64 to Int128; the
# 1.x floor lanes give Float64, which cannot hold every id of either column.
WIDE_INTS = (
    pl.concat(
        [pl.DataFrame({"_": pl.Series([], dtype=pl.UInt64)}), pl.DataFrame({"_": pl.Series([], dtype=pl.Int64)})],
        how="vertical_relaxed",
    ).dtypes[0]
    == pl.Int128
)


def _strict_cast_refuses_unit_overflow():
    """Whether this Polars raises on a strict Datetime('ms') -> ('ns') cast that overflows; the
    1.29 floor lane does not."""
    try:
        pl.Series([datetime.datetime(2500, 1, 1)], dtype=pl.Datetime("ms")).cast(pl.Datetime("ns"), strict=True)
    except pl.exceptions.InvalidOperationError:
        return True
    return False


COMPATIBLE = [
    (pl.Int32, pl.Int64, pl.Int64),
    (pl.UInt64, pl.Int64, pl.Int128 if WIDE_INTS else pl.Float64),
    (pl.Int8, pl.UInt8, pl.Int16),
    (pl.Float32, pl.Float64, pl.Float64),
    (pl.Int64, pl.Float64, pl.Float64),
    (pl.Null, pl.Int64, pl.Int64),
    (pl.Null, pl.Null, pl.Null),
    (pl.Categorical(), pl.String, pl.String),
    (pl.Categorical(), pl.Enum(["a"]), pl.String),
    (pl.Datetime("ms"), pl.Datetime("ns"), pl.Datetime("ns")),
    (pl.Datetime("ms", "UTC"), pl.Datetime("us", "UTC"), pl.Datetime("us", "UTC")),
    (pl.Duration("ms"), pl.Duration("us"), pl.Duration("us")),
    (pl.Decimal(10, 1), pl.Decimal(10, 5), pl.Decimal(14, 5)),
]
INCOMPATIBLE = [
    (pl.Datetime("us", "UTC"), pl.Datetime("us", "America/New_York")),
    (pl.Datetime("us"), pl.Datetime("us", "UTC")),
    (pl.Date, pl.Datetime("us")),
    (pl.Binary, pl.String),
    (pl.List(pl.Int64), pl.Int64),
    (pl.Decimal(10, 2), pl.Int64),
    (pl.Decimal(38, 1), pl.Decimal(38, 5)),
    (pl.Boolean, pl.Int64),
    (pl.Duration("ms"), pl.Date),
]


@pytest.mark.parametrize(("left", "right", "expected"), COMPATIBLE, ids=lambda v: str(v))
def test_endpoint_supertype_is_the_same_for_swapped_endpoints(left, right, expected):
    assert endpoint_supertype(left, right) == expected
    assert endpoint_supertype(right, left) == expected


@pytest.mark.parametrize(("left", "right"), INCOMPATIBLE, ids=lambda v: str(v))
def test_endpoint_supertype_refuses_incompatible_families_both_ways(left, right):
    assert endpoint_supertype(left, right) is None
    assert endpoint_supertype(right, left) is None


@pytest.mark.parametrize(
    ("src", "dst", "dtype", "ids"),
    [
        pytest.param(
            pl.Series([2**63], dtype=pl.UInt64),
            pl.Series([-1], dtype=pl.Int64),
            pl.Int128,
            [2**63, -1],
            marks=pytest.mark.skipif(not WIDE_INTS, reason="this Polars widens UInt64 with Int64 to Float64"),
        ),
        (pl.Series([-1], dtype=pl.Int8), pl.Series([255], dtype=pl.UInt8), pl.Int16, [-1, 255]),
        (pl.Series([1.5], dtype=pl.Float32), pl.Series([2.25], dtype=pl.Float64), pl.Float64, [1.5, 2.25]),
        (
            pl.Series([2**53 + 1], dtype=pl.Int64),
            pl.Series([2**53 + 3], dtype=pl.Int64),
            pl.Int64,
            [2**53 + 1, 2**53 + 3],
        ),
    ],
    ids=["uint64_int64", "int8_uint8", "float32_float64", "int64_above_2_53"],
)
def test_wide_and_signed_numeric_endpoints_keep_every_value(src, dst, dtype, ids):
    for left, right, expected in ((src, dst, ids), (dst, src, ids[::-1])):
        out = _nodes(pl.DataFrame({"s": left, "d": right}))
        assert out["id"].dtype == dtype
        assert out["id"].to_list() == expected


def test_nulls_inside_mixed_endpoints_and_all_null_endpoints():
    mixed = _nodes(
        pl.DataFrame({"s": pl.Series([1, None], dtype=pl.Int32), "d": pl.Series([None, 2], dtype=pl.Int64)})
    )
    assert mixed["id"].dtype == pl.Int64
    assert mixed["id"].to_list() == [1, None, 2]
    all_null = _nodes(
        pl.DataFrame({"s": pl.Series([None, None], dtype=pl.Null), "d": pl.Series([None, None], dtype=pl.Null)})
    )
    assert all_null["id"].dtype == pl.Null
    assert all_null["id"].to_list() == [None]


def test_lazy_frame_edges_match_the_eager_result():
    data = {"s": pl.Series([1, 2, None], dtype=pl.Int32), "d": pl.Series([2, 3, 4], dtype=pl.Int64)}
    eager = _nodes(pl.DataFrame(data))
    lazy = _nodes(pl.LazyFrame(data))
    lazy = lazy.collect() if isinstance(lazy, pl.LazyFrame) else lazy
    assert lazy.schema == eager.schema
    assert lazy.to_dicts() == eager.to_dicts()


@pytest.mark.skipif(
    not _strict_cast_refuses_unit_overflow(), reason="this Polars does not detect the overflow on a strict cast"
)
def test_a_value_the_finer_time_unit_cannot_hold_is_refused_strictly():
    edges = pl.DataFrame(
        {
            "s": pl.Series([datetime.datetime(2500, 1, 1)], dtype=pl.Datetime("ms")),
            "d": pl.Series([datetime.datetime(2000, 1, 1)], dtype=pl.Datetime("ns")),
        }
    )
    with pytest.raises(pl.exceptions.InvalidOperationError):
        _nodes(edges)


@pytest.mark.parametrize(
    ("src", "dst"),
    [
        (
            pl.Series([datetime.datetime(2020, 1, 1)], dtype=pl.Datetime("us", "UTC")),
            pl.Series([datetime.datetime(2020, 1, 1)], dtype=pl.Datetime("us", "America/New_York")),
        ),
        (pl.Series([datetime.date(2020, 1, 1)], dtype=pl.Date), pl.Series([datetime.datetime(2020, 1, 1)], dtype=pl.Datetime("us"))),
        (pl.Series([b"a"], dtype=pl.Binary), pl.Series(["a"], dtype=pl.String)),
        (pl.Series([[1]], dtype=pl.List(pl.Int64)), pl.Series([1], dtype=pl.Int64)),
        (pl.Series([Decimal("1.5")], dtype=pl.Decimal(10, 1)), pl.Series([1], dtype=pl.Int64)),
    ],
    ids=["utc_new_york", "date_naive_datetime", "binary_string", "list_int64", "decimal_int64"],
)
def test_incompatible_endpoints_are_refused_in_either_order(src, dst):
    for left, right in ((src, dst), (dst, src)):
        with pytest.raises(pl.exceptions.SchemaError):
            _nodes(pl.DataFrame({"s": left, "d": right}))
