"""#2758: same-path WHERE on Polars-bound frames with an explicit pandas engine.

The Polars engine declines same-path WHERE and recommends pandas; ``engine="pandas"`` must
then convert the Polars frames like the AUTO route does instead of reaching
``DataFrame.assign`` on a Polars frame. Ids are nullable 64-bit integers at the signed and
unsigned boundaries, with neighbours that collide if they pass through float64, and two
parallel edges, so a lossy or row-merging conversion returns visibly wrong rows.
"""
from typing import List, NamedTuple, Optional, Tuple

import pandas as pd
import pytest

import graphistry
from graphistry.compute import e_forward, n
from graphistry.compute.gfql.same_path_types import col, compare

pl = pytest.importorskip("polars")

BIG = 2**53
CYPHER = "MATCH (a)-[r]->(b) WHERE a.score < b.score RETURN a.id AS a, b.id AS b"


class IdCase(NamedTuple):
    dtype: str
    node_ids: List[int]  # A, B, C, D
    edge_ids: List[int]  # one per edge in _frames


# B and C are float64 neighbours; the extremes sit on each dtype's range limits.
ID_CASES = [
    IdCase("Int64", [-(2**63), BIG + 1, BIG + 2, 2**63 - 1], [2**63 - 5 + i for i in range(5)]),
    IdCase("UInt64", [2**63, 2**64 - 3, 2**64 - 2, 2**64 - 1], [2**64 - 5 + i for i in range(5)]),
]
CASE_IDS = [c.dtype for c in ID_CASES]

Edge = Tuple[int, Optional[int], Optional[int]]  # (edge id, src, dst)


def _frames(case: IdCase) -> Tuple[List[Optional[int]], List[int], List[Edge]]:
    # Scores make the two parallel A->B edges and B->C pass `a.score < b.score`; C->D fails
    # it, and the edge into the null-id node can never match.
    a, b, c, d = case.node_ids
    node_ids: List[Optional[int]] = [a, b, c, d, None]
    scores = [1, 2, 3, 0, 9]
    ends: List[Tuple[Optional[int], Optional[int]]] = [(a, b), (a, b), (b, c), (c, d), (d, None)]
    return node_ids, scores, [(eid, s, t) for eid, (s, t) in zip(case.edge_ids, ends)]


def _expected_pairs(case: IdCase) -> List[Tuple[int, int]]:
    a, b, c, _ = case.node_ids
    return sorted([(a, b), (a, b), (b, c)])


def _expected_edges(case: IdCase) -> List[Edge]:
    _, _, edges = _frames(case)
    return edges[:3]


def _polars_graph(case: IdCase):
    node_ids, scores, edges = _frames(case)
    pl_dtype = getattr(pl, case.dtype)
    nodes = pl.DataFrame({"id": pl.Series(node_ids, dtype=pl_dtype), "score": scores})
    edge_frame = pl.DataFrame({
        "eid": pl.Series([e for e, _, _ in edges], dtype=pl_dtype),
        "src": pl.Series([s for _, s, _ in edges], dtype=pl_dtype),
        "dst": pl.Series([t for _, _, t in edges], dtype=pl_dtype),
    })
    return graphistry.nodes(nodes, "id").edges(edge_frame, "src", "dst")


def _pandas_graph(case: IdCase):
    node_ids, scores, edges = _frames(case)
    nodes = pd.DataFrame({"id": pd.Series(node_ids, dtype=case.dtype), "score": scores})
    edge_frame = pd.DataFrame({
        "eid": pd.Series([e for e, _, _ in edges], dtype=case.dtype),
        "src": pd.Series([s for _, s, _ in edges], dtype=case.dtype),
        "dst": pd.Series([t for _, _, t in edges], dtype=case.dtype),
    })
    return graphistry.nodes(nodes, "id").edges(edge_frame, "src", "dst")


def _exact_ints(series: pd.Series, dtype: str) -> List[int]:
    """Check the column can only hold exact integers of the case's signedness, then read it."""
    assert series.dtype.kind != "f", f"{series.name} went through float: {series.dtype}"
    if series.dtype == object:
        # Polars nullable 64-bit ids beyond 2**53 convert to Python ints (see _polars_to_pandas_exact).
        assert all(type(v) is int for v in series), f"{series.name}: {series.map(type).unique()}"
    else:
        allowed = ("uint64", "UInt64") if dtype == "UInt64" else ("int64", "Int64")
        assert str(series.dtype) in allowed, f"{series.name}: {series.dtype}"
    return [int(v) for v in series.tolist()]


def _to_pandas(df) -> pd.DataFrame:
    return df if isinstance(df, pd.DataFrame) else df.to_pandas()


def _cypher_rows(g, dtype: str, **kwargs) -> List[Tuple[int, int]]:
    out = _to_pandas(g.gfql(CYPHER, **kwargs)._nodes)
    return sorted(zip(_exact_ints(out["a"], dtype), _exact_ints(out["b"], dtype)))


def _native_rows(g, dtype: str, **kwargs) -> List[Edge]:
    ops = [n(name="a"), e_forward(name="r"), n(name="b")]
    where = [compare(col("a", "score"), "<", col("b", "score"))]
    edges = _to_pandas(g.gfql(ops, where=where, **kwargs)._edges)
    cols = [_exact_ints(edges[c], dtype) for c in ("eid", "src", "dst")]
    return sorted(zip(*cols))


@pytest.mark.parametrize("case", ID_CASES, ids=CASE_IDS)
def test_cypher_keeps_parallel_edge_rows_and_exact_ids(case: IdCase) -> None:
    rows = _cypher_rows(_polars_graph(case), case.dtype, engine="pandas")
    assert rows == _expected_pairs(case)  # (A, B) twice: one row per parallel edge


@pytest.mark.parametrize("case", ID_CASES, ids=CASE_IDS)
def test_native_returns_both_physical_parallel_edges(case: IdCase) -> None:
    rows = _native_rows(_polars_graph(case), case.dtype, engine="pandas")
    assert rows == _expected_edges(case)
    a, b, _, _ = case.node_ids
    assert [eid for eid, s, t in rows if (s, t) == (a, b)] == case.edge_ids[:2]


@pytest.mark.parametrize("case", ID_CASES, ids=CASE_IDS)
@pytest.mark.parametrize("rows", [_cypher_rows, _native_rows], ids=["cypher", "native"])
def test_explicit_pandas_matches_auto_and_native_pandas(rows, case: IdCase) -> None:
    explicit = rows(_polars_graph(case), case.dtype, engine="pandas")
    assert explicit == rows(_polars_graph(case), case.dtype)  # AUTO route
    assert explicit == rows(_pandas_graph(case), case.dtype, engine="pandas")  # pandas input


def test_explicit_pandas_does_not_mutate_polars_inputs() -> None:
    g = _polars_graph(ID_CASES[0])
    nodes_before, edges_before = g._nodes.clone(), g._edges.clone()
    _cypher_rows(g, ID_CASES[0].dtype, engine="pandas")
    assert g._nodes.equals(nodes_before) and g._edges.equals(edges_before)
    assert isinstance(g._nodes, pl.DataFrame) and isinstance(g._edges, pl.DataFrame)


@pytest.mark.parametrize("rows", [_cypher_rows, _native_rows], ids=["cypher", "native"])
def test_explicit_polars_still_declines_same_path_where(rows) -> None:
    g = _polars_graph(ID_CASES[0])
    with pytest.raises(NotImplementedError, match="same-path"):
        rows(g, ID_CASES[0].dtype, engine="polars")
