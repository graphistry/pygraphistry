from typing import List

import pandas as pd
import pytest

import graphistry as gr

BIG = 2**53 + 1  # first integer float64 cannot represent exactly
BIG_DST = 2**53 + 3  # 9007199254740995; rounds to 9007199254740996 in float64
OPTIONAL_QUERY = "MATCH (a) OPTIONAL MATCH (a)-[]->(b) RETURN a.id AS a, b.id AS b"


def _run_optional(
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    *,
    query: str = OPTIONAL_QUERY,
    indexed: bool = False,
) -> pd.DataFrame:
    g = gr.nodes(nodes, "id").edges(edges, "s", "d")
    if indexed:
        g = g.gfql_index_all(engine="pandas")
    return g.gfql(query, engine="pandas")._nodes


@pytest.mark.parametrize("indexed", [False, True], ids=["unindexed", "indexed"])
def test_issue_3335_optional_match_preserves_int64_node_id(indexed: bool) -> None:
    nodes = pd.DataFrame({"id": pd.Series([BIG, BIG_DST], dtype="int64")})
    edges = pd.DataFrame({"s": pd.Series([BIG], dtype="int64"), "d": pd.Series([BIG_DST], dtype="int64")})

    rows = _run_optional(nodes, edges, indexed=indexed)

    assert len(rows) == 2
    assert str(rows["a"].dtype) == "int64"
    assert str(rows["b"].dtype) == "Int64"
    assert pd.isna(rows.loc[rows["a"] == BIG_DST, "b"].iloc[0])
    assert int(rows.loc[rows["a"] == BIG, "b"].iloc[0]) == BIG_DST


@pytest.mark.parametrize(
    "dtype,expected_dtype,src_id,dst_id",
    [
        ("int64", "Int64", BIG, BIG_DST),
        ("int64", "Int64", 2**53, BIG),
        ("int64", "Int64", 2**53, 2**53 + 2),
        ("int64", "Int64", -BIG, -(2**53 + 3)),
        ("uint64", "UInt64", 2**53 + 1, 2**64 - 1),
        ("uint64", "UInt64", 2**64 - 3, 2**64 - 1),
        ("Int64", "Int64", BIG, BIG_DST),
    ],
    ids=[
        "int64-odd-above-boundary",
        "int64-boundary-src-odd-dst",
        "int64-exact-even-past-boundary",
        "int64-negative-past-boundary",
        "uint64-max",
        "uint64-high-pair",
        "nullable-Int64",
    ],
)
def test_optional_match_preserves_64bit_boundary_ids(
    dtype: str, expected_dtype: str, src_id: int, dst_id: int
) -> None:
    nodes = pd.DataFrame({"id": pd.Series([src_id, dst_id], dtype=dtype)})
    edges = pd.DataFrame({"s": pd.Series([src_id], dtype=dtype), "d": pd.Series([dst_id], dtype=dtype)})

    rows = _run_optional(nodes, edges)

    assert len(rows) == 2
    assert str(rows["b"].dtype) == expected_dtype
    matched = rows.loc[rows["a"] == src_id, "b"].iloc[0]
    unmatched = rows.loc[rows["a"] == dst_id, "b"].iloc[0]
    assert int(matched) == dst_id
    assert unmatched is pd.NA


def test_optional_match_multiple_destinations_with_unmatched_node() -> None:
    d1, d2, isolated = 2**53 + 3, 2**53 + 5, 2**53 + 7
    nodes = pd.DataFrame({"id": pd.Series([BIG, d1, d2, isolated], dtype="int64")})
    edges = pd.DataFrame({
        "s": pd.Series([BIG, BIG], dtype="int64"),
        "d": pd.Series([d1, d2], dtype="int64"),
    })

    rows = _run_optional(nodes, edges)

    assert str(rows["b"].dtype) == "Int64"
    matched = sorted(int(v) for v in rows.loc[rows["a"] == BIG, "b"].tolist())
    assert matched == [d1, d2]
    for node_id in (d1, d2, isolated):
        assert rows.loc[rows["a"] == node_id, "b"].iloc[0] is pd.NA


@pytest.mark.parametrize(
    "ids",
    [[1, 2, 3], [2**53 - 1, 2**53, -(2**53)]],
    ids=["small-ids", "at-float64-exact-limit"],
)
def test_optional_match_ids_fitting_float64_keep_float64(ids: List[int]) -> None:
    nodes = pd.DataFrame({"id": pd.Series(ids, dtype="int64")})
    edges = pd.DataFrame({"s": pd.Series([ids[0]], dtype="int64"), "d": pd.Series([ids[1]], dtype="int64")})

    rows = _run_optional(nodes, edges)

    assert str(rows["b"].dtype) == "float64"
    assert int(rows.loc[rows["a"] == ids[0], "b"].iloc[0]) == ids[1]
    assert pd.isna(rows.loc[rows["a"] == ids[1], "b"].iloc[0])


def test_optional_match_all_matched_keeps_int64() -> None:
    nodes = pd.DataFrame({"id": pd.Series([BIG, BIG_DST], dtype="int64")})
    edges = pd.DataFrame({
        "s": pd.Series([BIG, BIG_DST], dtype="int64"),
        "d": pd.Series([BIG_DST, BIG], dtype="int64"),
    })

    rows = _run_optional(nodes, edges)

    assert str(rows["b"].dtype) == "int64"
    assert int(rows.loc[rows["a"] == BIG, "b"].iloc[0]) == BIG_DST
    assert int(rows.loc[rows["a"] == BIG_DST, "b"].iloc[0]) == BIG


def test_optional_match_empty_pruned_arm_does_not_fail() -> None:
    nodes = pd.DataFrame({"id": pd.Series([BIG, BIG_DST], dtype="int64"), "keep": [1, 0]})
    edges = pd.DataFrame({"s": pd.Series([BIG_DST], dtype="int64"), "d": pd.Series([BIG], dtype="int64")})

    rows = _run_optional(
        nodes,
        edges,
        query="MATCH (a) WHERE a.keep = 1 OPTIONAL MATCH (a)-[]->(b) RETURN a.id AS a, b.id AS b",
    )

    assert len(rows) == 1
    assert int(rows["a"].iloc[0]) == BIG
    assert pd.isna(rows["b"].iloc[0])


def test_optional_match_with_required_filter_and_rejected_paths() -> None:
    keep_src, drop_src, ok_dst, bad_dst, iso = 2**53 + 1, 2**53 + 2, 2**53 + 3, 2**53 + 5, 2**53 + 7
    nodes = pd.DataFrame({
        "id": pd.Series([keep_src, drop_src, ok_dst, bad_dst, iso], dtype="int64"),
        "ok_src": [True, False, True, False, True],
        "ok_dst": [False, False, True, False, False],
    })
    edges = pd.DataFrame({
        "s": pd.Series([keep_src, keep_src, drop_src], dtype="int64"),
        "d": pd.Series([ok_dst, bad_dst, ok_dst], dtype="int64"),
    })

    rows = _run_optional(
        nodes,
        edges,
        query=(
            "MATCH (a) WHERE a.ok_src = true "
            "OPTIONAL MATCH (a)-[]->(b) WHERE b.ok_dst = true "
            "RETURN a.id AS a, b.id AS b ORDER BY a"
        ),
    )

    assert str(rows["b"].dtype) == "Int64"
    assert [int(v) for v in rows["a"].tolist()] == [keep_src, ok_dst, iso]
    assert int(rows.loc[rows["a"] == keep_src, "b"].iloc[0]) == ok_dst
    assert rows.loc[rows["a"] == ok_dst, "b"].iloc[0] is pd.NA
    assert rows.loc[rows["a"] == iso, "b"].iloc[0] is pd.NA


@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
def test_polars_optional_match_parity_int64_boundary_ids(lazy: bool) -> None:
    pl = pytest.importorskip("polars")
    nodes = pl.DataFrame({"id": pl.Series([BIG, BIG_DST], dtype=pl.Int64)})
    edges = pl.DataFrame({"s": pl.Series([BIG], dtype=pl.Int64), "d": pl.Series([BIG_DST], dtype=pl.Int64)})
    if lazy:
        nodes, edges = nodes.lazy(), edges.lazy()

    rows = gr.nodes(nodes, "id").edges(edges, "s", "d").gfql(OPTIONAL_QUERY, engine="polars")._nodes

    assert rows.schema["a"] == pl.Int64
    assert rows.schema["b"] == pl.Int64
    by_a = {r["a"]: r["b"] for r in rows.to_dicts()}
    assert by_a == {BIG: BIG_DST, BIG_DST: None}
