"""hop() stub rows for endpoints without node rows must not widen node columns.

Before the fix, appending a stub row turned a non-nullable int64/uint64 node column into
float64 (and bool into object), so 2**53 + 1 became 2**53 before a same-path WHERE compared it.
"""
import operator
from typing import Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
import pytest

import graphistry
from graphistry.Engine import Engine
from graphistry.compute import e_forward, n
from graphistry.compute.gfql.same_path_types import col, compare
from graphistry.compute.hop import _null_stub_placeholders, _typed_stub_rows

BIG = 2**53
OPS: Dict[str, Callable[[int, int], bool]] = {
    "<": operator.lt, "<=": operator.le, ">": operator.gt,
    ">=": operator.ge, "=": operator.eq, "<>": operator.ne,
}
NATIVE_OPS = {"<": "<", "<=": "<=", ">": ">", ">=": ">=", "=": "==", "<>": "!="}


def _chain_graph(scores: List[int], dtype: str):
    """Path 0 -> 1 -> ... with one score per node."""
    ids = list(range(len(scores)))
    nodes = pd.DataFrame({"id": ids, "score": pd.Series(scores, dtype=dtype)})
    edges = pd.DataFrame({"s": ids[:-1], "d": ids[1:]})
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


def _wavefront_hop(g):
    return g.hop(nodes=g._nodes, direction="forward", hops=1, return_as_wave_front=True)


# Direct hop regressions

@pytest.mark.parametrize("dtype,values", [
    ("int64", [-(2**63), BIG + 3, 2**63 - 1]),
    ("uint64", [2**63, 2**64 - 2, 2**64 - 1]),
    ("int32", [-(2**31), 7, 2**31 - 1]),
    ("uint8", [0, 7, 255]),
])
def test_wavefront_hop_keeps_integer_values_dtype_and_width(dtype: str, values: List[int]) -> None:
    g = _chain_graph(values, dtype)
    out = _wavefront_hop(g)._nodes.sort_values("id")
    assert str(out["score"].dtype) == dtype
    assert [int(v) for v in out["score"]] == values[1:]


def test_wavefront_hop_keeps_bool_semantics() -> None:
    g = _chain_graph([1, 2, 3], "int64")
    g = g.nodes(g._nodes.assign(flag=[True, False, True]))
    out = _wavefront_hop(g)._nodes.sort_values("id")
    assert out["flag"].dtype == np.dtype("bool")
    assert out["flag"].tolist() == [False, True]


@pytest.mark.parametrize("dtype", ["Int64", "UInt64", "float64", "boolean", "object"])
def test_wavefront_hop_leaves_other_dtypes_alone(dtype: str) -> None:
    values = {"Int64": [1, None, 3], "UInt64": [1, None, 3], "float64": [1.5, None, 3.5],
              "boolean": [True, None, False], "object": ["x", None, "z"]}[dtype]
    g = _chain_graph([1, 2, 3], "int64")
    g = g.nodes(g._nodes.assign(other=pd.Series(values, dtype=dtype)))
    out = _wavefront_hop(g)._nodes
    assert str(out["other"].dtype) == dtype


def test_wavefront_hop_does_not_mutate_caller_frames() -> None:
    g = _chain_graph([BIG, BIG + 1, BIG + 2], "int64")
    nodes_before, edges_before = g._nodes.copy(), g._edges.copy()
    _wavefront_hop(g)
    pd.testing.assert_frame_equal(g._nodes, nodes_before)
    pd.testing.assert_frame_equal(g._edges, edges_before)


def test_stub_rows_concat_without_widening() -> None:
    nodes = pd.DataFrame({
        "id": [1, 2], "score": pd.Series([BIG + 1, BIG + 3], dtype="int64"),
        "small": pd.Series([3, 4], dtype="uint8"), "flag": [True, False], "w": [0.5, 1.5],
    })
    stubs = pd.DataFrame({"id": [9]})
    filled, placeholders = _typed_stub_rows(nodes, stubs)
    out = pd.concat([nodes, filled], ignore_index=True)
    assert placeholders == {"score": "int64", "small": "uint8", "flag": "bool"}
    assert {c: str(t) for c, t in out.dtypes.items()} == {
        "id": "int64", "score": "int64", "small": "uint8", "flag": "bool", "w": "float64"}
    assert out["score"].tolist()[:2] == [BIG + 1, BIG + 3]
    assert list(stubs.columns) == ["id"]


def test_surviving_stub_rows_get_typed_missing_values() -> None:
    # A stub row that stays in the output reads <NA>, never the placeholder or a float NaN.
    nodes = pd.DataFrame({"id": [1, 2], "score": pd.Series([BIG + 1, BIG + 3], dtype="int64"), "flag": [True, False]})
    stubs = pd.DataFrame({"id": [9]})
    filled, placeholders = _typed_stub_rows(nodes, stubs)
    out = _null_stub_placeholders(pd.concat([nodes, filled], ignore_index=True), "id", stubs, placeholders, Engine.PANDAS)
    assert str(out["score"].dtype) == "Int64" and str(out["flag"].dtype) == "boolean"
    assert out["score"].tolist()[:2] == [BIG + 1, BIG + 3]
    assert out["score"].isna().tolist() == [False, False, True] and out["flag"].isna().tolist() == [False, False, True]


def test_no_surviving_stub_rows_returns_frame_untouched() -> None:
    nodes = pd.DataFrame({"id": [1, 2], "score": pd.Series([BIG + 1, BIG + 3], dtype="int64")})
    assert _null_stub_placeholders(nodes, "id", pd.DataFrame({"id": [9]}), {"score": "int64"}, Engine.PANDAS) is nodes


# Public same-path WHERE queries

def _cypher_pairs(g, op: str) -> List[Tuple[int, int]]:
    q = f"MATCH (a)-[e]->(b) WHERE a.score {op} b.score RETURN a.id AS a, b.id AS b"
    out = g.gfql(q, engine="pandas")._nodes
    return sorted((int(a), int(b)) for a, b in zip(out["a"], out["b"]))


def _native_pairs(g, op: str) -> List[Tuple[int, int]]:
    where = [compare(col("a", "score"), NATIVE_OPS[op], col("b", "score"))]
    out = g.gfql([n(name="a"), e_forward(), n(name="b")], where=where, engine="pandas")._edges
    return sorted((int(s), int(d)) for s, d in zip(out["s"], out["d"]))


def _expected(scores: List[int], edges: List[Tuple[int, int]], op: str) -> List[Tuple[int, int]]:
    return sorted((s, d) for s, d in edges if OPS[op](scores[s], scores[d]))


# Neighbours collide in float64; the extremes sit on each dtype's range limits.
BOUNDARY_CASES = [
    ("int64", [BIG, BIG + 1, BIG, BIG - 1]),
    ("int64", [2**63 - 2, 2**63 - 1, 2**63 - 2, -(2**63)]),
    ("uint64", [2**64 - 2, 2**64 - 1, 2**64 - 2, 2**63]),
    ("int64", [1, 2, 2, 0]),
]


@pytest.mark.parametrize("dtype,scores", BOUNDARY_CASES)
@pytest.mark.parametrize("op", list(OPS))
@pytest.mark.parametrize("pairs", [_cypher_pairs, _native_pairs], ids=["cypher", "native"])
def test_same_path_where_is_exact(pairs, op: str, dtype: str, scores: List[int]) -> None:
    g = _chain_graph(scores, dtype)
    edges = list(zip(g._edges["s"], g._edges["d"]))
    assert pairs(g, op) == _expected(scores, edges, op)


@pytest.mark.parametrize("pairs", [_cypher_pairs, _native_pairs], ids=["cypher", "native"])
def test_duplicate_edges_keep_multiplicity(pairs) -> None:
    scores = [BIG, BIG + 1, BIG + 1]
    nodes = pd.DataFrame({"id": [0, 1, 2], "score": pd.Series(scores, dtype="int64")})
    edges = pd.DataFrame({"s": [0, 0, 1], "d": [1, 1, 2]})
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    assert pairs(g, "<") == [(0, 1), (0, 1)]


@pytest.mark.parametrize("pairs", [_cypher_pairs, _native_pairs], ids=["cypher", "native"])
def test_missing_scores_never_match(pairs) -> None:
    nodes = pd.DataFrame({"id": [0, 1, 2, 3], "score": pd.Series([BIG, BIG + 1, None, BIG + 2], dtype="Int64")})
    edges = pd.DataFrame({"s": [0, 1, 2], "d": [1, 2, 3]})
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    assert pairs(g, "<") == [(0, 1)]


@pytest.mark.parametrize("pairs", [_cypher_pairs, _native_pairs], ids=["cypher", "native"])
def test_mixed_int_and_float_scores(pairs) -> None:
    nodes = pd.DataFrame({"id": [0, 1, 2], "score": pd.Series([1, 2, 3], dtype="int64")})
    nodes = nodes.assign(score=nodes["score"].where(nodes["id"] != 1, 1.5))
    edges = pd.DataFrame({"s": [0, 1], "d": [1, 2]})
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    assert pairs(g, "<") == [(0, 1), (1, 2)]


def test_labeled_hop_retains_seed_as_null_stub_with_nullable_ids() -> None:
    nodes = pd.DataFrame({
        "id": pd.Series([0, 1, 2], dtype="Int64"),
        "score": pd.Series([0, BIG + 1, BIG + 3], dtype="int64"),
        "flag": [True, False, True],
    })
    edges = pd.DataFrame({"s": [0, 1], "d": [1, 2]}, dtype="Int64")
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    result = g.hop(
        nodes=nodes[["id"]].iloc[:1], min_hops=2, max_hops=2, direction="forward",
        label_node_hops="distance", engine="pandas",
    )._nodes.set_index("id").sort_index()
    assert result.index.tolist() == [0, 1, 2]
    assert result.loc[0, ["score", "flag", "distance"]].isna().all()
    assert result["score"].iloc[1:].tolist() == [BIG + 1, BIG + 3]
    assert result["flag"].iloc[1:].tolist() == [False, True]
    assert result["distance"].iloc[1:].tolist() == [1, 2]
