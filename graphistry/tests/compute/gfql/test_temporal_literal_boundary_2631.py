"""Precision boundary cases for Polars Cypher temporal comparisons."""

from __future__ import annotations

import importlib.util

import pandas as pd
import pytest

import graphistry


ENGINES = ("pandas", "cudf", "polars", "polars-gpu")


def _graph(engine: str, unit: str, values: list[str]):
    nodes = pd.DataFrame(
        {
            "id": [1, 2, 3],
            "ts": pd.to_datetime(values).astype(f"datetime64[{unit}]"),
        }
    )
    edges = pd.DataFrame({"s": [1], "d": [2]})
    if engine == "cudf":
        cudf = pytest.importorskip("cudf", reason="cudf temporal coverage requires a GPU image")
        nodes, edges = cudf.from_pandas(nodes), cudf.from_pandas(edges)
    elif engine in ("polars", "polars-gpu"):
        pl = pytest.importorskip("polars")
        if engine == "polars-gpu":
            pytest.importorskip("cudf", reason="polars-gpu temporal coverage requires a GPU image")
            if importlib.util.find_spec("cudf_polars") is None:
                pytest.skip("polars-gpu temporal coverage requires cudf_polars")
        nodes, edges = pl.from_pandas(nodes), pl.from_pandas(edges)
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


def _ids(graph, engine: str, literal: str, op: str = "=", literal_left: bool = False) -> list[int]:
    literal_expr = f"localdatetime('{literal}')"
    predicate = f"{literal_expr} {op} n.ts" if literal_left else f"n.ts {op} {literal_expr}"
    result = graph.gfql(
        f"MATCH (n) WHERE {predicate} RETURN n.id AS id ORDER BY id",
        engine=engine,
    )._nodes
    if engine in ("cudf", "polars", "polars-gpu"):
        result = result.to_pandas()
    return result["id"].tolist()


def _assert_matches_pandas(
    engine: str, unit: str, values: list[str], literal: str, op: str = "=", literal_left: bool = False
) -> None:
    expected = _ids(_graph("pandas", unit, values), "pandas", literal, op, literal_left)
    actual = _ids(_graph(engine, unit, values), engine, literal, op, literal_left)
    assert actual == expected


NS_VALUES = [
    "2020-01-01T00:00:00.123455999",
    "2020-01-01T00:00:00.123456000",
    "2020-01-01T00:00:00.123456001",
]
NS_LITERAL = "2020-01-01T00:00:00.123456"
MS_VALUES = [
    "2020-01-01T00:00:00.122",
    "2020-01-01T00:00:00.123",
    "2020-01-01T00:00:00.124",
]
MS_LITERAL = "2020-01-01T00:00:00.123"


@pytest.mark.parametrize("engine", ENGINES)
def test_ns_exact_and_adjacent_unit_equality_matches_pandas(engine: str) -> None:
    _assert_matches_pandas(engine, "ns", NS_VALUES, NS_LITERAL)


@pytest.mark.parametrize("engine", ENGINES)
def test_ns_literal_left_equality_matches_pandas(engine: str) -> None:
    _assert_matches_pandas(engine, "ns", NS_VALUES, NS_LITERAL, literal_left=True)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("op,expected_ids", [(">", [3]), ("<=", [1, 2])])
def test_ns_ordering_at_literal_boundary_matches_pandas(engine: str, op: str, expected_ids: list[int]) -> None:
    expected = _ids(_graph("pandas", "ns", NS_VALUES), "pandas", NS_LITERAL, op)
    assert expected == expected_ids
    actual = _ids(_graph(engine, "ns", NS_VALUES), engine, NS_LITERAL, op)
    assert actual == expected


@pytest.mark.parametrize("engine", ENGINES)
def test_ms_exact_and_adjacent_unit_equality_matches_pandas(engine: str) -> None:
    _assert_matches_pandas(engine, "ms", MS_VALUES, MS_LITERAL)


@pytest.mark.parametrize("engine", ENGINES)
def test_us_exact_match_is_a_no_change_control(engine: str) -> None:
    values = [
        "2020-01-01T00:00:00.123455",
        "2020-01-01T00:00:00.123456",
        "2020-01-01T00:00:00.123457",
    ]
    _assert_matches_pandas(engine, "us", values, "2020-01-01T00:00:00.123456")


@pytest.mark.parametrize("engine", ENGINES)
def test_ms_submillisecond_literal_has_named_polars_decline(engine: str) -> None:
    literal = "2020-01-01T00:00:00.123001"
    expected = _ids(_graph("pandas", "ms", MS_VALUES), "pandas", literal)
    assert expected == []
    graph = _graph(engine, "ms", MS_VALUES)
    if engine in ("polars", "polars-gpu"):
        with pytest.raises(NotImplementedError, match="engine='pandas'"):
            _ids(graph, engine, literal)
    else:
        assert _ids(graph, engine, literal) == expected
