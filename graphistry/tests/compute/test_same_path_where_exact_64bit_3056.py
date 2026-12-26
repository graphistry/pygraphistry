"""Exact 64-bit integer comparisons in pandas same-path WHERE (#3056)."""
import operator
from typing import Any, Callable, Dict, List, Optional, Tuple

import pandas as pd
import pytest

import graphistry
from graphistry.Engine import Engine, df_to_engine
from graphistry.compute import e_forward, n
from graphistry.compute.engine_coercion import ensure_pandas
from graphistry.compute.filter_by_dict import _pandas_eq_scalar
from graphistry.compute.gfql.same_path_types import col, compare
from graphistry.compute.predicates.comparison import EQ, GE, GT, LE, LT, NE, exact_integer_scalar_comparison
from graphistry.tests.gpu_lanes import CUDF_LANE

BIG = 2**53
ID_OFFSET = BIG + 100
OPS: Dict[str, Callable[[int, int], bool]] = {
    "==": operator.eq,
    "!=": operator.ne,
    ">": operator.gt,
    ">=": operator.ge,
    "<": operator.lt,
    "<=": operator.le,
}
CYPHER_OPS = {"==": "=", "!=": "<>", ">": ">", ">=": ">=", "<": "<", "<=": "<="}
NATIVE_OPS = {"==": "==", "!=": "!=", ">": ">", ">=": ">=", "<": "<", "<=": "<="}

SIGNED_VALUES = [BIG, BIG + 1, -BIG - 1, 2**63 - 1, BIG + 1, -BIG - 1]
UNSIGNED_VALUES = [BIG, BIG + 1, 2**63 - 1, 2**63 + 1, BIG + 1, 2**63 - 1]
NULLABLE_SIGNED_VALUES = [BIG, BIG + 1, None, -BIG - 1, 2**63 - 1, BIG + 1, -BIG - 1]
NULLABLE_UNSIGNED_VALUES = [BIG, BIG + 1, None, 2**63 - 1, 2**63 + 1, BIG + 1, 2**63 - 1]

PANDAS_CASES = [
    ("int64", SIGNED_VALUES),
    ("uint64", UNSIGNED_VALUES),
    ("Int64", NULLABLE_SIGNED_VALUES),
    ("UInt64", NULLABLE_UNSIGNED_VALUES),
]
POLARS_CASES = [
    ("signed", SIGNED_VALUES),
    ("unsigned", UNSIGNED_VALUES),
    ("signed", NULLABLE_SIGNED_VALUES),
    ("unsigned", NULLABLE_UNSIGNED_VALUES),
]
SCALARS = [BIG + 1, -BIG - 1, 2**63 - 1, 2**63 + 1]


def _safe_cmp(op: str, left: Any, right: Any) -> bool:
    if left is None or right is None or pd.isna(left) or pd.isna(right):
        return False
    return OPS[op](int(left), int(right))


def _ids(count: int) -> List[int]:
    return [ID_OFFSET + i for i in range(count)]


def _edges_for(values: List[Optional[int]]) -> List[Tuple[int, int]]:
    ids = _ids(len(values))
    pairs = {(ids[i], ids[i + 1]) for i in range(len(values) - 1)}
    pairs.update((node_id, node_id) for node_id in ids)
    for i, left in enumerate(values):
        if left is None or pd.isna(left):
            continue
        for j in range(i + 1, len(values)):
            right = values[j]
            if right is not None and not pd.isna(right) and int(left) == int(right):
                pairs.add((ids[i], ids[j]))
    return sorted(pairs)


def _expected(values: List[Optional[int]], edges: List[Tuple[int, int]], op: str) -> List[Tuple[int, int]]:
    index_by_id = {node_id: index for index, node_id in enumerate(_ids(len(values)))}
    return sorted(
        (s, d)
        for s, d in edges
        if _safe_cmp(op, values[index_by_id[s]], values[index_by_id[d]])
    )


def _pandas_graph(values: List[Optional[int]], dtype: str):
    ids = _ids(len(values))
    nodes = pd.DataFrame({"id": ids, "score": pd.Series(values, dtype=dtype)})
    edges = _edges_for(values)
    return graphistry.nodes(nodes, "id").edges(pd.DataFrame(edges, columns=["s", "d"]), "s", "d")


def _polars_graph(values: List[Optional[int]], kind: str, *, lazy: bool = False):
    pl = pytest.importorskip("polars")
    pl_dtype = pl.Int64 if kind == "signed" else pl.UInt64
    ids = _ids(len(values))
    nodes = pl.DataFrame({"id": pl.Series(ids, dtype=pl.Int64), "score": pl.Series(values, dtype=pl_dtype)})
    edge_pairs = _edges_for(values)
    edges = pl.DataFrame(
        {
            "s": pl.Series([s for s, _ in edge_pairs], dtype=pl.Int64),
            "d": pl.Series([d for _, d in edge_pairs], dtype=pl.Int64),
        }
    )
    if lazy:
        nodes, edges = nodes.lazy(), edges.lazy()
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


def _cypher_pairs(g, op: str, engine: str) -> List[Tuple[int, int]]:
    query = (
        f"MATCH (a)-[e]->(b) WHERE a.score {CYPHER_OPS[op]} b.score "
        "RETURN a.id AS a, b.id AS b"
    )
    out = g.gfql(query, engine=engine)._nodes
    return sorted((int(a), int(b)) for a, b in zip(out["a"], out["b"]))


def _native_pairs(g, op: str, engine: str) -> List[Tuple[int, int]]:
    where = [compare(col("a", "score"), NATIVE_OPS[op], col("b", "score"))]
    out = g.gfql([n(name="a"), e_forward(), n(name="b")], where=where, engine=engine)._edges
    return sorted((int(s), int(d)) for s, d in zip(out["s"], out["d"]))


def _cypher_scalar_ids(g, scalar: int, op: str, engine: str) -> List[int]:
    query = f"MATCH (a)-[e]->(b) WHERE a.score {CYPHER_OPS[op]} {scalar} RETURN a.id AS a"
    out = g.gfql(query, engine=engine)._nodes
    return sorted(int(a) for a in out["a"])


def _scalar_expected(
    values: List[Optional[int]],
    edges: List[Tuple[int, int]],
    scalar: int,
    op: str,
) -> List[int]:
    index_by_id = {node_id: index for index, node_id in enumerate(_ids(len(values)))}
    return sorted(
        s
        for s, _ in edges
        if _safe_cmp(op, values[index_by_id[s]], scalar)
    )


@pytest.mark.parametrize("dtype,values", PANDAS_CASES)
@pytest.mark.parametrize("op", list(OPS))
@pytest.mark.parametrize("pairs", [_cypher_pairs, _native_pairs], ids=["cypher", "native"])
@pytest.mark.parametrize("engine", ["pandas", "auto"])
def test_pandas_same_path_where_exact_boundaries(dtype, values, op, pairs, engine) -> None:
    g = _pandas_graph(values, dtype)
    edges = [(int(s), int(d)) for s, d in zip(g._edges["s"], g._edges["d"])]
    assert pairs(g, op, engine) == _expected(values, edges, op)


@pytest.mark.parametrize("kind,values", POLARS_CASES)
@pytest.mark.parametrize("op", list(OPS))
@pytest.mark.parametrize("pairs", [_cypher_pairs, _native_pairs], ids=["cypher", "native"])
@pytest.mark.parametrize("engine", ["pandas", "auto"])
def test_polars_input_same_path_where_exact_boundaries(kind, values, op, pairs, engine) -> None:
    g = _polars_graph(values, kind)
    edges = [(int(s), int(d)) for s, d in zip(g._edges["s"], g._edges["d"])]
    assert pairs(g, op, engine) == _expected(values, edges, op)


@pytest.mark.parametrize("kind,values", [
    ("signed", NULLABLE_SIGNED_VALUES),
    ("unsigned", NULLABLE_UNSIGNED_VALUES),
])
@pytest.mark.parametrize("engine", ["pandas", "auto"])
def test_lazy_polars_input_same_path_where_exact(kind, values, engine) -> None:
    g = _polars_graph(values, kind, lazy=True)
    edges = [(int(s), int(d)) for s, d in _edges_for(values)]
    assert _cypher_pairs(g, "<", engine) == _expected(values, edges, "<")
    assert _native_pairs(g, "<", engine) == _expected(values, edges, "<")


SCALAR_FRAMES = [
    pytest.param("int64", SIGNED_VALUES, id="int64"),
    pytest.param("Int64", NULLABLE_SIGNED_VALUES, id="Int64"),
    pytest.param("uint64", UNSIGNED_VALUES, id="uint64"),
    pytest.param("UInt64", NULLABLE_UNSIGNED_VALUES, id="UInt64"),
]


@pytest.mark.parametrize("dtype,values", SCALAR_FRAMES)
@pytest.mark.parametrize("scalar", SCALARS)
@pytest.mark.parametrize("op", ["==", "<", ">"])
@pytest.mark.parametrize("engine", ["pandas", "auto"])
def test_pandas_cypher_scalar_where_exact_boundaries(dtype, values, scalar, op, engine) -> None:
    if dtype in ("uint64", "UInt64") and scalar < 0:
        pytest.skip("negative scalar against unsigned column")
    g = _pandas_graph(values, dtype)
    expected = _scalar_expected(values, _edges_for(values), scalar, op)
    assert _cypher_scalar_ids(g, scalar, op, engine) == expected


@pytest.mark.parametrize("kind,values", [
    ("signed", NULLABLE_SIGNED_VALUES),
    ("unsigned", NULLABLE_UNSIGNED_VALUES),
])
@pytest.mark.parametrize("scalar", SCALARS)
@pytest.mark.parametrize("op", ["==", "<", ">"])
@pytest.mark.parametrize("engine", ["pandas", "auto"])
def test_polars_cypher_scalar_where_exact_boundaries(kind, values, scalar, op, engine) -> None:
    if kind == "unsigned" and scalar < 0:
        pytest.skip("negative scalar against unsigned column")
    g = _polars_graph(values, kind)
    expected = _scalar_expected(values, _edges_for(values), scalar, op)
    assert _cypher_scalar_ids(g, scalar, op, engine) == expected


@pytest.mark.skipif(not CUDF_LANE, reason="cuDF lane runs with TEST_CUDF=1")
@pytest.mark.parametrize("dtype,values", [
    ("int64", SIGNED_VALUES),
    ("uint64", UNSIGNED_VALUES),
])
@pytest.mark.parametrize("op", list(OPS))
@pytest.mark.parametrize("pairs", [_cypher_pairs, _native_pairs], ids=["cypher", "native"])
def test_cudf_same_path_where_exact_boundaries(dtype, values, op, pairs) -> None:
    cudf = pytest.importorskip("cudf")
    pandas_graph = _pandas_graph(values, dtype)
    nodes = cudf.from_pandas(pandas_graph._nodes)
    edges = cudf.from_pandas(pandas_graph._edges)
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    expected_edges = [(int(s), int(d)) for s, d in zip(pandas_graph._edges["s"], pandas_graph._edges["d"])]
    assert pairs(g, op, "cudf") == _expected(values, expected_edges, op)


@pytest.mark.parametrize("values,expected_dtype", [
    ([BIG + 1, None, -BIG - 1], pd.Int64Dtype()),
    ([2**63 + 1, None, 2**63 - 1], pd.UInt64Dtype()),
])
def test_df_to_engine_and_ensure_pandas_preserve_polars_wide_nullable_ints(values, expected_dtype) -> None:
    pl = pytest.importorskip("polars")
    pl_dtype = pl.Int64 if expected_dtype == pd.Int64Dtype() else pl.UInt64
    frame = pl.DataFrame(
        {
            "self": pl.Series("self", values, dtype=pl_dtype),
            "class": pl.Series("class", [1, None, 2], dtype=pl.Int32),
        }
    )
    for out in (df_to_engine(frame, Engine.PANDAS), ensure_pandas(frame)):
        assert out.columns.tolist() == ["self", "class"]
        assert out["self"].dtype == expected_dtype
        assert [None if pd.isna(value) else int(value) for value in out["self"]] == values


@pytest.mark.parametrize("dtype,values,scalar", [
    ("int64", [BIG, BIG + 1, 2**63 - 1], 2**63 + 1),
    ("int64", [-(2**63), -BIG - 1, BIG], -(2**63) - 1),
    ("Int64", [BIG, None, 2**63 - 1], 2**63 + 1),
    ("Int64", [-(2**63), None, BIG], -(2**63) - 1),
    ("uint64", [0, BIG + 1, 2**63 + 1], -1),
    ("uint64", [0, BIG + 1, 2**64 - 1], 2**64),
    ("UInt64", [0, None, 2**63 + 1], -1),
    ("UInt64", [0, None, 2**64 - 1], 2**64),
])
@pytest.mark.parametrize("op,pred_cls,dunder", [
    ("==", EQ, "__eq__"),
    ("!=", NE, "__ne__"),
    ("<", LT, "__lt__"),
    ("<=", LE, "__le__"),
    (">", GT, "__gt__"),
    (">=", GE, "__ge__"),
])
def test_out_of_range_integer_scalar_short_circuits_pandas_compare(
    monkeypatch, dtype, values, scalar, op, pred_cls, dunder
) -> None:
    # Fail if pandas scalar comparison is invoked (pandas 1.x / NumPy 1.x promote to float64).
    def _forbid_compare(self, other):
        raise AssertionError(f"unexpected pd.Series.{dunder} call with {other!r}")

    series = pd.Series(values, dtype=dtype, index=[10 + i for i in range(len(values))], name="score")
    monkeypatch.setattr(pd.Series, dunder, _forbid_compare)

    result = pred_cls(scalar)(series)
    assert result.index.tolist() == series.index.tolist()
    assert result.name == "score"
    expected_3vl = [
        None if value is None else OPS[op](value, scalar)
        for value in values
    ]
    if op == "!=":
        assert result.tolist() == [False if v is None else v for v in expected_3vl]
    else:
        assert [None if pd.isna(v) else bool(v) for v in result] == expected_3vl

    if op == "==":
        eq_result = _pandas_eq_scalar(series, scalar)
        assert eq_result.index.tolist() == series.index.tolist()
        assert eq_result.name == "score"
        assert [None if pd.isna(v) else bool(v) for v in eq_result] == expected_3vl


def test_exact_integer_scalar_comparison_mixed_signedness_and_bool_guard() -> None:
    import numpy as np

    signed = pd.Series([BIG, BIG + 1, 2**63 - 1], dtype="int64")
    assert exact_integer_scalar_comparison(signed, operator.eq, np.uint64(BIG + 1)).tolist() == [False, True, False]
    assert exact_integer_scalar_comparison(signed, operator.lt, np.uint64(2**63 + 1)).tolist() == [True, True, True]
    assert exact_integer_scalar_comparison(signed, operator.eq, True) is None
    assert exact_integer_scalar_comparison(signed, operator.eq, 2**63 - 1) is None

    unsigned = pd.Series([0, BIG + 1, 2**63 + 1], dtype="uint64")
    assert exact_integer_scalar_comparison(unsigned, operator.eq, np.int64(BIG + 1)).tolist() == [False, True, False]
    assert exact_integer_scalar_comparison(unsigned, operator.gt, np.int64(-1)).tolist() == [True, True, True]
    assert exact_integer_scalar_comparison(unsigned, operator.eq, np.bool_(True)) is None
