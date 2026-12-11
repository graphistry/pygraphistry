"""Temporal string predicates must preserve precision across Polars time units."""

from __future__ import annotations

import os
from importlib.util import find_spec

import pandas as pd
import pytest

pytest.importorskip("polars")
import polars as pl

import graphistry
from graphistry.compute.exceptions import ErrorCode, GFQLSchemaError
from graphistry.plotter import Plotter


CUDF_LANE = pytest.mark.skipif(
    find_spec("cudf") is None or os.environ.get("TEST_CUDF") != "1",
    reason="requires TEST_CUDF=1",
)
POLARS_GPU_LANE = pytest.mark.skipif(
    os.environ.get("TEST_POLARS_GPU") != "1",
    reason="requires TEST_POLARS_GPU=1",
)

ENGINES = (
    "pandas",
    "polars",
    pytest.param("cudf", marks=CUDF_LANE),
    pytest.param("polars-gpu", marks=POLARS_GPU_LANE),
)
OPS = ("=", "<>", "<", ">", "<=", ">=")


def _graph(engine: str, dtype_unit: str) -> graphistry.Plotter:
    if dtype_unit == "ms":
        values = [
            "2024-01-03T12:34:56.122",
            "2024-01-03T12:34:56.123",
            "2024-01-03T12:34:56.124",
            None,
        ]
    else:
        values = [
            "2024-01-03T12:34:56.123455999",
            "2024-01-03T12:34:56.123456000",
            "2024-01-03T12:34:56.123456001",
            None,
        ]
    nodes = pd.DataFrame({"id": ["before", "at", "after", "null"], "ts": pd.Series(values, dtype=f"datetime64[{dtype_unit}]")})
    if engine in ("polars", "polars-gpu"):
        nodes = pl.from_pandas(nodes)
    elif engine == "cudf":
        import cudf

        nodes = cudf.from_pandas(nodes)
    return graphistry.nodes(nodes, "id")


def _ids(graph: Plotter, query: str, engine: str) -> list[str]:
    frame = graph.gfql(query, engine=engine)._nodes
    if engine in ("polars", "polars-gpu") and isinstance(frame, pl.LazyFrame):
        frame = frame.collect()
    if engine in ("polars", "polars-gpu", "cudf"):
        frame = frame.to_pandas()
    return sorted(frame["id"].tolist())


def _query(op: str, literal_left: bool, literal: str) -> str:
    column, text = "n.ts", f"'{literal}'"
    lhs, rhs = (text, column) if literal_left else (column, text)
    return f"MATCH (n) WHERE {lhs} {op} {rhs} RETURN n.id AS id"


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize(
    "dtype_unit,literal",
    [
        ("ms", "2024-01-03T12:34:56.123"),
        ("ns", "2024-01-03T12:34:56.123456"),
    ],
)
@pytest.mark.parametrize("op", OPS)
@pytest.mark.parametrize("literal_left", [False, True])
def test_temporal_literal_predicate_matches_pandas_at_unit_boundaries(
    engine: str,
    dtype_unit: str,
    literal: str,
    op: str,
    literal_left: bool,
) -> None:
    """Pin all six operators, both operand orders, and one-unit neighbors."""
    query = _query(op, literal_left, literal)
    expected = _ids(_graph("pandas", dtype_unit), query, "pandas")
    if engine == "pandas":
        assert _ids(_graph(engine, dtype_unit), query, engine) == expected
        return
    try:
        actual = _ids(_graph(engine, dtype_unit), query, engine)
    except NotImplementedError:
        return  # explicit backend decline is safe; a wrong answered result is not
    except GFQLSchemaError as exc:
        assert exc.code == ErrorCode.E302, exc
        return
    assert actual == expected, f"{engine} {dtype_unit} {op=} {literal_left=} {literal=}: {actual} != {expected}"


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("op", OPS)
@pytest.mark.parametrize("literal_left", [False, True])
def test_ms_column_declines_submillisecond_literal_or_matches(
    engine: str,
    op: str,
    literal_left: bool,
) -> None:
    """A millisecond column cannot silently round a microsecond literal to its unit."""
    literal = "2024-01-03T12:34:56.123456"
    query = _query(op, literal_left, literal)
    expected = _ids(_graph("pandas", "ms"), query, "pandas")
    if engine == "pandas":
        assert _ids(_graph(engine, "ms"), query, engine) == expected
        return
    try:
        actual = _ids(_graph(engine, "ms"), query, engine)
    except NotImplementedError:
        return
    except GFQLSchemaError as exc:
        assert exc.code == ErrorCode.E302, exc
        return
    assert actual == expected, f"{engine} {op=} {literal_left=}: {actual} != {expected}"
