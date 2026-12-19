"""#2758: same-path WHERE on Polars-bound frames with an explicit pandas engine.

The Polars engine declines same-path WHERE and recommends pandas; ``engine="pandas"`` must
then convert the Polars frames like the AUTO route does instead of reaching
``DataFrame.assign`` on a Polars frame. Ids are nullable integers above 2**53, where a lossy
conversion (through float64) would merge neighbouring ids and silently return wrong rows.
"""
from typing import List, Optional, Set, Tuple

import pandas as pd
import pytest

import graphistry
from graphistry.compute import e_forward, n
from graphistry.compute.gfql.same_path_types import col, compare

pl = pytest.importorskip("polars")

BIG = 2**53
CYPHER = "MATCH (a)-[r]->(b) WHERE a.score < b.score RETURN a.id AS a, b.id AS b"

# (dtype, ids) with neighbours above 2**53 that collide if they pass through float64.
ID_CASES = [
    ("Int64", [BIG + 1, BIG + 2, BIG + 3, BIG + 4]),
    ("UInt64", [2**63 + 1, 2**63 + 2, 2**63 + 3, 2**63 + 4]),
]


Edge = Tuple[Optional[int], Optional[int]]


def _frames(ids: List[int]) -> Tuple[List[Optional[int]], List[int], List[Edge]]:
    # Scores make exactly the edges ids[0]->ids[1] and ids[1]->ids[2] pass `a.score < b.score`;
    # ids[2]->ids[3] fails it, and the edge into the null-id node can never match.
    node_ids: List[Optional[int]] = [*ids, None]
    scores = [1, 2, 3, 0, 9]
    src: List[Optional[int]] = [ids[0], ids[1], ids[2], ids[3]]
    dst: List[Optional[int]] = [ids[1], ids[2], ids[3], None]
    return node_ids, scores, list(zip(src, dst))


def _expected(ids: List[int]) -> Set[Tuple[int, int]]:
    return {(ids[0], ids[1]), (ids[1], ids[2])}


def _polars_graph(dtype: str, ids: List[int]):
    node_ids, scores, edges = _frames(ids)
    pl_dtype = getattr(pl, dtype)
    nodes = pl.DataFrame({"id": pl.Series(node_ids, dtype=pl_dtype), "score": scores})
    edge_frame = pl.DataFrame({
        "src": pl.Series([s for s, _ in edges], dtype=pl_dtype),
        "dst": pl.Series([d for _, d in edges], dtype=pl_dtype),
    })
    return graphistry.nodes(nodes, "id").edges(edge_frame, "src", "dst")


def _pandas_graph(dtype: str, ids: List[int]):
    node_ids, scores, edges = _frames(ids)
    nodes = pd.DataFrame({"id": pd.Series(node_ids, dtype=dtype), "score": scores})
    edge_frame = pd.DataFrame({
        "src": pd.Series([s for s, _ in edges], dtype=dtype),
        "dst": pd.Series([d for _, d in edges], dtype=dtype),
    })
    return graphistry.nodes(nodes, "id").edges(edge_frame, "src", "dst")


def _cypher_pairs(g, **kwargs) -> Set[Tuple[int, int]]:
    out = g.gfql(CYPHER, **kwargs)._nodes
    if not isinstance(out, pd.DataFrame):
        out = out.to_pandas()
    return {(int(a), int(b)) for a, b in zip(out["a"].tolist(), out["b"].tolist())}


def _native_pairs(g, **kwargs) -> Set[Tuple[int, int]]:
    ops = [n(name="a"), e_forward(name="r"), n(name="b")]
    where = [compare(col("a", "score"), "<", col("b", "score"))]
    edges = g.gfql(ops, where=where, **kwargs)._edges
    if not isinstance(edges, pd.DataFrame):
        edges = edges.to_pandas()
    return {(int(s), int(d)) for s, d in zip(edges["src"].tolist(), edges["dst"].tolist())}


@pytest.mark.parametrize("dtype,ids", ID_CASES, ids=[c[0] for c in ID_CASES])
@pytest.mark.parametrize("pairs", [_cypher_pairs, _native_pairs], ids=["cypher", "native"])
def test_explicit_pandas_on_polars_frames_returns_exact_pairs(pairs, dtype: str, ids: List[int]) -> None:
    g = _polars_graph(dtype, ids)
    assert pairs(g, engine="pandas") == _expected(ids)


@pytest.mark.parametrize("dtype,ids", ID_CASES, ids=[c[0] for c in ID_CASES])
@pytest.mark.parametrize("pairs", [_cypher_pairs, _native_pairs], ids=["cypher", "native"])
def test_explicit_pandas_matches_auto_and_native_pandas(pairs, dtype: str, ids: List[int]) -> None:
    explicit = pairs(_polars_graph(dtype, ids), engine="pandas")
    assert explicit == pairs(_polars_graph(dtype, ids))  # AUTO route
    assert explicit == pairs(_pandas_graph(dtype, ids), engine="pandas")  # native pandas input


def test_explicit_pandas_does_not_mutate_polars_inputs() -> None:
    g = _polars_graph(*ID_CASES[0])
    nodes_before, edges_before = g._nodes.clone(), g._edges.clone()
    _cypher_pairs(g, engine="pandas")
    assert g._nodes.equals(nodes_before) and g._edges.equals(edges_before)
    assert isinstance(g._nodes, pl.DataFrame) and isinstance(g._edges, pl.DataFrame)


@pytest.mark.parametrize("pairs", [_cypher_pairs, _native_pairs], ids=["cypher", "native"])
def test_explicit_polars_still_declines_same_path_where(pairs) -> None:
    g = _polars_graph(*ID_CASES[0])
    with pytest.raises(NotImplementedError, match="same-path"):
        pairs(g, engine="polars")
