"""Temporal string predicates must preserve precision across Polars time units."""

from __future__ import annotations

import pandas as pd
import pytest

pytest.importorskip("polars")
import polars as pl

import graphistry
from graphistry.compute.exceptions import ErrorCode, GFQLSchemaError, GFQLTypeError
from graphistry.plotter import Plotter
from graphistry.tests.gpu_lanes import POLARS_GPU_LANE, requires_cudf

ENGINES = (
    "pandas",
    "polars",
    pytest.param("cudf", marks=requires_cudf),
    pytest.param(
        "polars-gpu",
        marks=pytest.mark.skipif(not POLARS_GPU_LANE, reason="polars-gpu lane off"),
    ),
)
OPS = ("=", "<>", "<", ">", "<=", ">=")
# Cypher literal-left row operations currently decline at the row-op boundary in Polars.
# Keep every operator explicit so a future expansion is not hidden by a broad catch.
POLARS_LITERAL_LEFT_DECLINES = {(unit, op): NotImplementedError for unit in ("ms", "ns") for op in OPS}
POLARS_GPU_LITERAL_LEFT_DECLINE = (
    "polars engine does not yet natively support cypher row op 'where_rows'; "
    "use engine='pandas' or engine='cudf' for this query "
    "(no silent fallback; parity-or-error by design)"
)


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
    if engine == "polars":
        if literal_left:
            error_type = POLARS_LITERAL_LEFT_DECLINES[(dtype_unit, op)]
            with pytest.raises(
                error_type,
                match="polars engine does not yet natively support cypher row op 'where_rows'",
            ) as exc_info:
                _ids(_graph(engine, dtype_unit), query, engine)
            assert type(exc_info.value) is error_type
            return
        assert _ids(_graph(engine, dtype_unit), query, engine) == expected, (
            f"polars {dtype_unit} {op=} {literal_left=} {literal=}: expected answered result {expected}"
        )
        return
    if engine == "polars-gpu" and literal_left:
        with pytest.raises(NotImplementedError) as exc_info:
            _ids(_graph(engine, dtype_unit), query, engine)
        assert type(exc_info.value) is NotImplementedError
        assert str(exc_info.value) == POLARS_GPU_LITERAL_LEFT_DECLINE
        return
    actual = _ids(_graph(engine, dtype_unit), query, engine)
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
    if engine == "polars":
        if literal_left:
            error_type = POLARS_LITERAL_LEFT_DECLINES[("ms", op)]
            with pytest.raises(
                error_type,
                match="polars engine does not yet natively support cypher row op 'where_rows'",
            ) as exc_info:
                _ids(_graph(engine, "ms"), query, engine)
            assert type(exc_info.value) is error_type
            return
        with pytest.raises(GFQLSchemaError) as exc_info:
            _ids(_graph(engine, "ms"), query, engine)
        assert exc_info.value.code == ErrorCode.E302
        return
    if engine == "polars-gpu":
        if literal_left:
            with pytest.raises(NotImplementedError) as exc_info:
                _ids(_graph(engine, "ms"), query, engine)
            assert type(exc_info.value) is NotImplementedError
            assert str(exc_info.value) == POLARS_GPU_LITERAL_LEFT_DECLINE
            return
        with pytest.raises(GFQLSchemaError) as exc_info:
            _ids(_graph(engine, "ms"), query, engine)
        assert exc_info.value.code == ErrorCode.E302
        return
    actual = _ids(_graph(engine, "ms"), query, engine)
    assert actual == expected, f"{engine} {op=} {literal_left=}: {actual} != {expected}"


def _ns_graph() -> graphistry.Plotter:
    nodes = pl.DataFrame(
        {
            "id": ["before", "at", "after"],
            "ts": pl.Series(
                "ts",
                [
                    "2024-01-03T12:34:56.123455999",
                    "2024-01-03T12:34:56.123456000",
                    "2024-01-03T12:34:56.123456001",
                ],
            ).str.to_datetime(time_unit="ns"),
        }
    )
    return graphistry.nodes(nodes, "id")


def test_native_filter_by_dict_temporal_scalar_preserves_nanoseconds() -> None:
    """The eager native scalar path must not cast ns values down to microseconds."""
    got = _ids(
        _ns_graph(),
        "MATCH (n) WHERE n.ts = '2024-01-03T12:34:56.123456' RETURN n.id AS id",
        "polars",
    )
    assert got == ["at"]


def test_temporal_ns_equality_paths_keep_exact_row() -> None:
    """Pin relationship prefilter and chain comparison beside the eager scalar path."""
    literal = "2024-01-03T12:34:56.123456"
    nodes = pl.DataFrame(
        {
            "id": ["before", "at", "after"],
            "ts": pl.Series(
                "ts",
                [
                    "2024-01-03T12:34:56.123455999",
                    "2024-01-03T12:34:56.123456000",
                    "2024-01-03T12:34:56.123456001",
                ],
            ).str.to_datetime(time_unit="ns"),
        }
    )
    edges = pl.DataFrame(
        {
            "src": ["before", "at", "after"],
            "dst": ["before", "at", "after"],
            "ts": nodes.get_column("ts"),
        }
    )
    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    rel = graph.gfql(
        f"MATCH (a)-[r {{ts: '{literal}'}}]->(b) RETURN a.id AS src, b.id AS dst",
        engine="polars",
    )._nodes
    if isinstance(rel, pl.LazyFrame):
        rel = rel.collect()
    assert rel.to_dicts() == [{"src": "at", "dst": "at"}]

    from graphistry.compute.predicates.comparison import gt
    from graphistry.compute.ast import n

    chain = graph.gfql([n({"ts": gt(literal)})], engine="polars")._nodes
    assert chain.get_column("id").to_list() == ["after"]


@pytest.mark.parametrize(
    "unit,values,exact_literal,overprecise_literal",
    [
        ("ms", [0, 1, 2], "1ms", "1ms 1us"),
        ("us", [0, 1, 2], "1us", "1us 1ns"),
        ("ns", [999, 1000, 1001], "1us", "1us 1ns"),
    ],
)
def test_duration_literal_precision_is_exact_or_declined(
    unit: str, values: list[int], exact_literal: str, overprecise_literal: str
) -> None:
    frame = pl.DataFrame(
        {
            "id": ["before", "at", "after"],
            "dur": pl.Series("dur", values, dtype=pl.Duration(unit)),
        }
    )
    graph = graphistry.nodes(frame, "id")
    exact_query = f"MATCH (n) WHERE n.dur = '{exact_literal}' RETURN n.id AS id"
    exact = graph.gfql(exact_query, engine="polars")._nodes
    assert exact.get_column("id").to_list() == ["at"]
    assert _ids(graph, exact_query, "polars") == _ids(graphistry.nodes(frame.to_pandas(), "id"), exact_query, "pandas")
    for operator_text in ("=", "<"):
        with pytest.raises(GFQLSchemaError) as exc_info:
            graph.gfql(
                f"MATCH (n) WHERE n.dur {operator_text} '{overprecise_literal}' RETURN n.id AS id",
                engine="polars",
            )
        assert exc_info.value.code == ErrorCode.E302


@pytest.mark.parametrize("operator_text", ["=", "<"])
def test_duration_ns_submicrosecond_literal_never_answers_with_truncated_value(
    operator_text: str,
) -> None:
    frame = pl.DataFrame(
        {
            "id": ["at-us", "plus-ns"],
            "dur": pl.Series("dur", [1000, 1001], dtype=pl.Duration("ns")),
        }
    )
    graph = graphistry.nodes(frame, "id")
    query = f"MATCH (n) WHERE n.dur {operator_text} '1us 1ns' RETURN n.id AS id"
    with pytest.raises(GFQLSchemaError) as exc_info:
        graph.gfql(query, engine="polars")
    assert exc_info.value.code == ErrorCode.E302
    with pytest.raises(GFQLTypeError) as exc_info:
        graph.gfql("MATCH (n) WHERE '0ms 1us' > n.dur RETURN n.id AS id", engine="polars")
    assert exc_info.value.code == ErrorCode.E303


def test_date_and_time_temporal_string_results_remain_pinned() -> None:
    frame = pl.DataFrame(
        {
            "id": ["before", "at", "after"],
            "day": pl.Series("day", ["2024-01-02", "2024-01-03", "2024-01-04"]).str.to_date(),
            "clock": pl.Series("clock", ["11:59:59", "12:00:00", "12:00:01"]).str.to_time(),
        }
    )
    graph = graphistry.nodes(frame, "id")
    date_result = graph.gfql("MATCH (n) WHERE n.day = '2024-01-03' RETURN n.id AS id", engine="polars")._nodes
    time_result = graph.gfql("MATCH (n) WHERE n.clock = '12:00:00' RETURN n.id AS id", engine="polars")._nodes
    assert date_result.get_column("id").to_list() == ["at"]
    assert time_result.get_column("id").to_list() == ["at"]


def test_native_filter_by_dict_declines_submillisecond_datetime_ms_literal_like_pandas() -> None:
    from graphistry.compute.filter_by_dict import _filter_native_property_scalar

    values = ["2024-01-03T12:34:56.123", "2024-01-03T12:34:56.124"]
    pandas_frame = pd.DataFrame({"id": ["at-ms", "after-ms"], "ts": pd.Series(values, dtype="datetime64[ms]")})
    polars_frame = pl.from_pandas(pandas_frame)
    literal = "2024-01-03T12:34:56.123456"
    expected = pandas_frame.loc[pandas_frame["ts"] == literal, "id"].tolist()
    actual = _filter_native_property_scalar(polars_frame, "ts", literal).get_column("id").to_list()
    assert actual == expected
