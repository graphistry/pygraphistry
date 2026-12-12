"""#2650: ``join_apply(how="left")`` must not round a matched integer payload.

pandas holds the rows a left join leaves unmatched as NaN, which turns an
``int64`` payload column into ``float64``. float64 is exact only up to 2**53,
so a matched id or property past that came back as its neighbour.

THE CONTRACT

  * a matched integer is returned exactly, whatever the other rows do;
  * an unmatched row keeps a missing payload;
  * every result that was already exact keeps the dtype it had: ``float64``
    with NaN while the column fits float64, ``int64`` when no row is unmatched.

Oracles are literals computed by hand from the three-row table below.
The engines are the two that implement ``join_apply``: pandas and cuDF.
"""
import pandas as pd
import pytest

import graphistry
from graphistry.compute.ast import join_apply, n, rows

ENGINES = ["pandas", "cudf"]
BIG = 2**53 + 1  # the first integer float64 cannot hold


def _run(engine: str, pay: pd.Series, keep=(1, 0, 1), how: str = "left") -> pd.DataFrame:
    """Rows a, b, c joined to the rows with ``keep == 1``; b is the miss."""
    nodes = pd.DataFrame({
        "id": ["a", "b", "c"],
        "n.id": ["a", "b", "c"],
        "keep": list(keep),
        "pay": pay,
    })
    edges = pd.DataFrame({"s": ["a"], "d": ["b"]})
    if engine == "cudf":
        cudf = pytest.importorskip("cudf", reason="cudf engine lane requires a GPU box (--gpus all)")
        nodes, edges = cudf.from_pandas(nodes), cudf.from_pandas(edges)
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    out = g.gfql(
        [
            rows(),
            join_apply(binding_ops=[n({"keep": 1}, name="n").to_json()], join_aliases=["n"], how=how),
        ],
        engine=engine,
    )._nodes
    out = out.to_pandas() if hasattr(out, "to_pandas") else out
    return out.set_index("id")


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize(
    "dtype,values",
    [
        ("int64", [BIG, 11, 13]),
        ("int64", [-BIG, 11, 13]),
        ("int64", [7, 11, BIG]),
        ("uint64", [BIG, 11, 13]),
        ("uint64", [2**64 - 1, 11, 13]),
        ("Int64", [BIG, 11, 13]),
    ],
)
def test_left_join_returns_a_matched_integer_past_2_53_exactly(engine, dtype, values) -> None:
    out = _run(engine, pd.Series(values, dtype=dtype))

    assert list(out.index) == ["a", "b", "c"]
    assert int(out.at["a", "n.pay"]) == values[0]
    assert pd.isna(out.at["b", "n.pay"])
    assert int(out.at["c", "n.pay"]) == values[2]
    assert pd.api.types.is_integer_dtype(out["n.pay"].dtype)


@pytest.mark.parametrize("dtype,nullable", [("int64", "Int64"), ("uint64", "UInt64"), ("Int64", "Int64")])
def test_pandas_left_join_past_2_53_gives_the_nullable_dtype_of_the_input(dtype, nullable) -> None:
    out = _run("pandas", pd.Series([BIG, 11, 13], dtype=dtype))

    assert str(out["n.pay"].dtype) == nullable
    assert out.at["b", "n.pay"] is pd.NA


@pytest.mark.parametrize("values", [[7, 11, 13], [2**53, 11, -(2**53)]], ids=["small", "at-the-float64-limit"])
def test_pandas_left_join_that_fits_float64_keeps_float64(values) -> None:
    # Unchanged behaviour: these integers survive float64, so existing callers keep NaN.
    out = _run("pandas", pd.Series(values, dtype="int64"))

    assert str(out["n.pay"].dtype) == "float64"
    assert int(out.at["a", "n.pay"]) == values[0]
    assert pd.isna(out.at["b", "n.pay"])
    assert int(out.at["c", "n.pay"]) == values[2]


def test_pandas_left_join_converts_only_the_column_that_needs_it() -> None:
    out = _run("pandas", pd.Series([BIG, 11, 13], dtype="int64"))

    assert str(out["n.pay"].dtype) == "Int64"
    # "keep" is joined in beside it and holds 1 or a miss.
    assert str(out["n.keep"].dtype) == "float64"
    assert out["n.keep"].tolist()[0] == 1.0 and pd.isna(out.at["b", "n.keep"])


@pytest.mark.parametrize("engine", ENGINES)
def test_left_join_without_a_miss_keeps_int64(engine) -> None:
    out = _run(engine, pd.Series([BIG, 11, 13], dtype="int64"), keep=(1, 1, 1))

    assert str(out["n.pay"].dtype) == "int64"
    assert out["n.pay"].tolist() == [BIG, 11, 13]


@pytest.mark.parametrize("engine", ENGINES)
def test_inner_join_keeps_int64(engine) -> None:
    out = _run(engine, pd.Series([BIG, 11, 13], dtype="int64"), how="inner")

    assert list(out.index) == ["a", "c"]
    assert str(out["n.pay"].dtype) == "int64"
    assert out["n.pay"].tolist() == [BIG, 13]
