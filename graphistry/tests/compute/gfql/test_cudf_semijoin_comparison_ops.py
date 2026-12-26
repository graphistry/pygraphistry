"""Comparison rows agree across engines and semijoin settings."""

from typing import List, Tuple, Union

import pandas as pd
import pytest

import graphistry
from graphistry.Engine import Engine, series_to_pylist
from graphistry.compute.ast import e_forward, n
from graphistry.compute.gfql.df_executor import execute_same_path_chain
from graphistry.compute.gfql.same_path import multihop, where_filter
from graphistry.compute.gfql.same_path_types import col, compare
from graphistry.tests.gpu_lanes import CUDF_LANE, POLARS_GPU_LANE, skip_unless_cudf

Value = Union[int, float, str, None]
OPS = ["=", "<>", "<", "<=", ">", ">="]
SHAPES = [
    ("singleton", [1], [2]),
    ("multi-value", [1, 4], [2, 3]),
    ("null-properties", [1, None], [2, None]),
    ("all-null", [None], [None]),
    ("empty-left", [], [2]),
    ("empty-right", [1], []),
    ("duplicate-values", [1, 1], [1, 1]),
]
ENGINES = [
    "pandas",
    pytest.param("cudf", marks=pytest.mark.skipif(not CUDF_LANE, reason="requires TEST_CUDF=1")),
]
POLARS_ENGINES = [
    "polars",
    pytest.param("polars-gpu", marks=pytest.mark.skipif(not POLARS_GPU_LANE, reason="requires TEST_POLARS_GPU=1")),
]
DTYPES = ["integer", "float", "string"]


def _typed_values(values: List[Value], dtype: str) -> pd.Series:
    if dtype == "integer":
        return pd.Series(values, dtype="Int64")
    if dtype == "float":
        return pd.Series(values, dtype="float64")
    return pd.Series(values, dtype="string")


def _engine_frame(frame: pd.DataFrame, engine: str):
    if engine == "cudf":
        skip_unless_cudf()
        import cudf

        return cudf.from_pandas(frame)
    if engine in {"polars", "polars-gpu"}:
        pl = pytest.importorskip("polars")
        return pl.from_pandas(frame)
    return frame


def _graph(engine: str, left_values: List[Value], right_values: List[Value], dtype: str):
    left_edges = pd.DataFrame(
        {
            "src": [f"a{idx}" for idx in range(len(left_values))],
            "dst": ["m"] * len(left_values),
            "eid": [f"l{idx}" for idx in range(len(left_values))],
            "value": _typed_values(left_values, dtype),
        }
    )
    right_edges = pd.DataFrame(
        {
            "src": ["m"] * len(right_values),
            "dst": [f"z{idx}" for idx in range(len(right_values))],
            "eid": [f"r{idx}" for idx in range(len(right_values))],
            "value": _typed_values(right_values, dtype),
        }
    )
    edges = pd.concat([left_edges, right_edges], ignore_index=True)
    node_ids = ["m"] + left_edges["src"].tolist() + right_edges["dst"].tolist()
    nodes = pd.DataFrame({"id": list(dict.fromkeys(node_ids))})
    graph = graphistry.nodes(_engine_frame(nodes, engine), "id")
    return graph.edges(_engine_frame(edges, engine), "src", "dst")


def _matches(left: Value, right: Value, op: str, dtype: str) -> bool:
    if left is None or right is None:
        return False
    if dtype == "string":
        left = str(left)
        right = str(right)
    if op == "=":
        return left == right
    if op == "<>":
        return left != right
    if op == "<":
        return left < right
    if op == "<=":
        return left <= right
    if op == ">":
        return left > right
    return left >= right


def _expected(left_values: List[Value], right_values: List[Value], op: str, dtype: str) -> List[Tuple[str, Value]]:
    # one row per matching (r1, r2) path, not one per r1 edge (#2697)
    return sorted(
        [
            (f"l{left_idx}", str(left) if dtype == "string" and left is not None else left)
            for left_idx, left in enumerate(left_values)
            for right in right_values
            if _matches(left, right, op, dtype)
        ]
    )


def _rows(graph, engine: str, query: str) -> List[Tuple[str, Value]]:
    result = graph.gfql(query, engine=engine)
    outputs = [column for column in ("left_eid", "left_value") if column in result._nodes.columns]
    columns = [series_to_pylist(result._nodes[column]) for column in outputs]
    return sorted(
        tuple(None if pd.isna(values[index]) else values[index] for values in columns)
        for index in range(len(result._nodes))
    )


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("op", OPS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape,left_values,right_values", SHAPES)
@pytest.mark.parametrize("semijoin", ["0", "1"])
def test_comparison_rows_match_explicit_pairs(
    engine, op, dtype, shape, left_values, right_values, semijoin, monkeypatch
):
    monkeypatch.setenv("GRAPHISTRY_EDGE_WHERE_SEMIJOIN", semijoin)
    monkeypatch.setenv("GRAPHISTRY_EDGE_WHERE_SEMIJOIN_AUTO", "0")
    graph = _graph(engine, left_values, right_values, dtype)
    query = (
        f"MATCH ()-[r1]->(m)-[r2]->() WHERE r1.value {op} r2.value "
        "RETURN r1.eid AS left_eid, r1.value AS left_value ORDER BY left_eid"
    )
    expected = _expected(left_values, right_values, op, dtype)
    actual = _rows(graph, engine, query)

    assert len(actual) == len(expected), (shape, dtype, op, semijoin, engine)
    assert actual == expected, (shape, dtype, op, semijoin, engine)


@pytest.mark.parametrize(
    "engine",
    [
        "pandas",
        pytest.param("cudf", marks=pytest.mark.skipif(not CUDF_LANE, reason="requires TEST_CUDF=1")),
    ],
)
@pytest.mark.parametrize("op", OPS)
def test_comparison_rows_with_semijoin_environment(engine, op, monkeypatch):
    monkeypatch.setenv("GRAPHISTRY_EDGE_WHERE_SEMIJOIN", "1")
    monkeypatch.setenv("GRAPHISTRY_EDGE_WHERE_SEMIJOIN_AUTO", "0")
    graph = _graph(engine, [1, 4], [2, 3], "integer")
    query = (
        f"MATCH ()-[r1]->(m)-[r2]->() WHERE r1.value {op} r2.value "
        "RETURN r1.eid AS left_eid, r1.value AS left_value ORDER BY left_eid"
    )

    expected = _expected([1, 4], [2, 3], op, "integer")
    actual = _rows(graph, engine, query)
    assert len(actual) == len(expected)
    assert actual == expected


@pytest.mark.parametrize("engine", POLARS_ENGINES)
@pytest.mark.parametrize("op", OPS)
@pytest.mark.parametrize("semijoin", ["0", "1"])
def test_polars_cross_entity_where_preserves_path_multiplicity(engine, op, semijoin, monkeypatch):
    monkeypatch.setenv("GRAPHISTRY_EDGE_WHERE_SEMIJOIN", semijoin)
    graph = _graph(engine, [1, None], [2, None], "integer")
    query = (
        f"MATCH ()-[r1]->(m)-[r2]->() WHERE r1.value {op} r2.value "
        "RETURN r1.eid AS left_eid"
    )

    assert _rows(graph, engine, query) == _rows(graph, "pandas", query)


def _two_hop_chain():
    return [n(name="a"), e_forward(name="r1"), n(name="m"), e_forward(name="r2"), n(name="b")]


def _edge_pairs(result):
    return sorted(
        zip(
            series_to_pylist(result._edges["src"]),
            series_to_pylist(result._edges["dst"]),
        )
    )


@pytest.mark.route_engaged("edge-where-semijoin")
def test_same_path_edge_where_semijoin_is_served(monkeypatch):
    graph = _graph("pandas", [1, 4], [2, 3], "integer")
    monkeypatch.setenv("GRAPHISTRY_EDGE_WHERE_SEMIJOIN", "1")
    monkeypatch.setenv("GRAPHISTRY_EDGE_WHERE_SEMIJOIN_AUTO", "0")
    calls = []
    results = []
    original = where_filter.semijoin_eval_pairs

    def record_calls(*args, **kwargs):
        calls.append(True)
        result = original(*args, **kwargs)
        results.append(result)
        return result

    monkeypatch.setattr(where_filter, "semijoin_eval_pairs", record_calls)
    monkeypatch.setattr(multihop, "semijoin_eval_pairs", record_calls)
    result = execute_same_path_chain(graph, _two_hop_chain(), [
        compare(col("r1", "value"), "<", col("r2", "value")),
    ], Engine.PANDAS)
    assert calls
    assert any(
        left_eval is not None or right_eval is not None or mid_values is not None
        for left_eval, right_eval, mid_values in results
    )
    assert _edge_pairs(result)


@pytest.mark.parametrize("engine", ENGINES)
def test_same_path_edge_where_enabled_disabled_parity(engine, monkeypatch):
    graph = _graph(engine, [1, 4], [2, 3], "integer")
    chain = _two_hop_chain()
    where = [compare(col("r1", "value"), "<", col("r2", "value"))]
    concrete_engines = {
        "pandas": Engine.PANDAS,
        "cudf": Engine.CUDF,
    }
    concrete_engine = concrete_engines[engine]
    monkeypatch.setenv("GRAPHISTRY_EDGE_WHERE_SEMIJOIN", "0")
    monkeypatch.setenv("GRAPHISTRY_EDGE_WHERE_SEMIJOIN_AUTO", "0")
    disabled = execute_same_path_chain(graph, chain, where, concrete_engine)
    expected = [("a0", "m"), ("m", "z0"), ("m", "z1")]
    assert _edge_pairs(disabled) == expected
    monkeypatch.setenv("GRAPHISTRY_EDGE_WHERE_SEMIJOIN", "1")
    enabled = execute_same_path_chain(graph, chain, where, concrete_engine)
    assert _edge_pairs(enabled) == expected
