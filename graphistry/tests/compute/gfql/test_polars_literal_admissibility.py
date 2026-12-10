"""Out-of-range integer and absent Enum comparisons avoid invalid Polars literals."""

import pytest

pl = pytest.importorskip("polars")

from graphistry.compute.gfql.lazy.engine.polars.predicates import (
    filter_by_dict_polars,
    filter_expr_by_dict_polars,
    predicate_to_expr,
)
from graphistry.compute.predicates.numeric import ge, gt, le, lt, ne


@pytest.mark.parametrize(
    "value,predicate,expected",
    [
        (128, lt(128), [-128, -1, 0, 127]),
        (128, le(128), [-128, -1, 0, 127]),
        (128, gt(128), []),
        (128, ge(128), []),
        (128, ne(128), [-128, -1, 0, 127]),
        (-129, lt(-129), []),
        (-129, le(-129), []),
        (-129, gt(-129), [-128, -1, 0, 127]),
        (-129, ge(-129), [-128, -1, 0, 127]),
        (-129, ne(-129), [-128, -1, 0, 127]),
    ],
)
def test_out_of_range_integer_comparison_operators_keep_filter_semantics(value, predicate, expected):
    frame = pl.DataFrame({"value": pl.Series([-128, -1, 0, 127, None], dtype=pl.Int8)})
    expression = predicate_to_expr("value", predicate, pl.Int8)
    assert expression is not None
    assert frame.filter(expression)["value"].to_list() == expected


@pytest.mark.parametrize("dtype,values,out_of_range", [
    (pl.Int64, [-(2**63), 0, 2**63 - 1, None], 2**63),
    (pl.UInt64, [0, 2**63, 2**64 - 1, None], 2**64),
])
def test_out_of_range_scalar_equality_returns_empty_for_eager_filter(dtype, values, out_of_range):
    frame = pl.DataFrame({"value": pl.Series(values, dtype=dtype)})
    assert filter_by_dict_polars(frame, {"value": out_of_range}).height == 0


def test_out_of_range_scalar_equality_builds_no_cast_lazy_expression():
    frame = pl.DataFrame({"value": pl.Series([0, 2**63, 2**64 - 1, None], dtype=pl.UInt64)})
    expression = filter_expr_by_dict_polars(frame.lazy(), {"value": 2**64})
    assert expression is not None
    assert frame.lazy().filter(expression).collect().height == 0


def test_absent_enum_equality_returns_empty_for_eager_filter():
    frame = pl.DataFrame({"value": pl.Series(["a", "b", None]).cast(pl.Enum(["a", "b"]))})
    assert filter_by_dict_polars(frame, {"value": "missing"}).height == 0
