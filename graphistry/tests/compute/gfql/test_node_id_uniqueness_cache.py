"""Regression tests for per-query scope and ColStatsFact / NodeIdIndex node-id uniqueness."""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Tuple
from unittest.mock import patch

import pandas as pd
import pytest

import graphistry
from graphistry.Engine import Engine
from graphistry.compute.gfql.index import node_uniqueness
from graphistry.compute.gfql.index.api import get_registry, set_registry
from graphistry.compute.gfql.index.node_uniqueness import (
    _QUERY_SCOPE,
    node_id_uniqueness_scope,
    node_ids_have_duplicates,
    node_ids_unique_and_non_null,
)
from graphistry.compute.gfql.index.registry import ColStatsFact
from graphistry.compute.gfql_unified import gfql_clear_caches


def _make_has_label_graph(engine: str, *, duplicate: bool = False) -> Any:
    if duplicate:
        nodes_pd = pd.DataFrame({
            "id": [1, 2, 3, 3],
            "label__Tag": [False, True, False, True],
            "label__Forum": [False, False, True, False],
            "title": ["p1", "t2", "f3", "t3"],
        })
        edges_pd = pd.DataFrame({
            "s": [1, 1],
            "d": [2, 3],
            "type": ["HAS_TAG", "HAS_TAG"],
        })
    else:
        nodes_pd = pd.DataFrame({
            "id": [1, 2, 3, 4],
            "label__Tag": [False, True, False, True],
            "label__Forum": [False, False, True, False],
            "title": ["p1", "t2", "f3", "t4"],
        })
        edges_pd = pd.DataFrame({
            "s": [1, 1, 2],
            "d": [2, 3, 4],
            "type": ["HAS_TAG", "HAS_TAG", "HAS_TAG"],
        })
    if engine == "polars":
        pl = pytest.importorskip("polars")
        return graphistry.nodes(pl.from_pandas(nodes_pd), "id").edges(pl.from_pandas(edges_pd), "s", "d")
    return graphistry.nodes(nodes_pd, "id").edges(edges_pd, "s", "d")


def _rows(out: Any, engine: str) -> List[Dict[str, Any]]:
    return out._nodes.to_dicts() if engine == "polars" else out._nodes.to_dict("records")


def _mutate_id_in_place(df: Any, engine: str, row_idx: int, new_val: int) -> None:
    if engine == "pandas":
        df.loc[row_idx, "id"] = new_val
        return
    import polars as pl

    vals = df["id"].to_list()
    vals[row_idx] = new_val
    df.replace_column(df.columns.index("id"), pl.Series("id", vals))


def _clone_frame(df: Any, engine: str) -> Any:
    return df.clone() if engine == "polars" else df.copy(deep=True)


def _count_series_scans(engine: str, fn: Callable[[], Any]) -> Tuple[Any, int]:
    import traceback

    calls = 0
    if engine == "pandas":
        orig = pd.Series.duplicated

        def spy(self: pd.Series, *args: Any, **kwargs: Any) -> pd.Series:
            nonlocal calls
            caller = traceback.extract_stack(limit=3)[-2].filename
            if "pandas" not in caller.replace("\\", "/").split("/")[-3:]:
                calls += 1
            return orig(self, *args, **kwargs)

        with patch.object(pd.Series, "duplicated", spy):
            out = fn()
        return out, calls

    pl = pytest.importorskip("polars")
    orig_pl = pl.Series.is_duplicated
    orig_expr = pl.Expr.is_duplicated

    def spy_pl(self: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return orig_pl(self, *args, **kwargs)

    def spy_expr(self: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return orig_expr(self, *args, **kwargs)

    with patch.object(pl.Series, "is_duplicated", spy_pl), patch.object(pl.Expr, "is_duplicated", spy_expr):
        out = fn()
    return out, calls


def _count_uniqueness_scans(fn: Callable[[], Any]) -> Tuple[Any, int]:
    orig = node_uniqueness._scan_node_id_flags
    calls = 0

    def spy(*args: Any, **kwargs: Any) -> Tuple[bool, bool]:
        nonlocal calls
        calls += 1
        return orig(*args, **kwargs)

    with patch.object(node_uniqueness, "_scan_node_id_flags", spy):
        out = fn()
    return out, calls


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_per_query_scope_reuses_within_query_and_resets_across_queries(engine: str) -> None:
    gfql_clear_caches()
    query = "MATCH (a {id: 1})-[:HAS_TAG]->(b) RETURN b.title AS title, count(a) AS c ORDER BY title"
    g_plain = _make_has_label_graph(engine, duplicate=False)
    eng = Engine.POLARS if engine == "polars" else Engine.PANDAS

    # Within a single query scope, repeated probes scan at most once.
    with node_id_uniqueness_scope():
        def _two_probes() -> Tuple[bool, bool]:
            a = node_ids_have_duplicates(g_plain._nodes, "id", engine=eng, base_graph=g_plain)
            b = node_ids_unique_and_non_null(g_plain._nodes, "id", engine=eng, base_graph=g_plain)
            return (a, b)

        (dup, uniq_non_null), scope_calls = _count_uniqueness_scans(_two_probes)
        assert not dup
        assert uniq_non_null
        assert scope_calls == 1
    assert _QUERY_SCOPE.get() is None

    # Across separate gfql() queries on unindexed graphs, no cross-query memo is retained.
    res1, calls1 = _count_uniqueness_scans(lambda: g_plain.gfql(query, engine=engine))
    assert calls1 == 1
    assert _QUERY_SCOPE.get() is None

    res2, calls2 = _count_uniqueness_scans(lambda: g_plain.gfql(query, engine=engine))
    assert calls2 == 1
    assert _rows(res1, engine) == _rows(res2, engine)
    assert _QUERY_SCOPE.get() is None

    # Exception inside gfql() also resets the per-query ContextVar token cleanly.
    with pytest.raises(Exception):
        g_plain.gfql("MATCH (a) RETURN missing_fn(a)", engine=engine)
    assert _QUERY_SCOPE.get() is None


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize(
    "ids,expected_dup,expected_uniq_non_null",
    [
        ([1, 2, 3, 4], False, True),        # null_count == 0, unique
        ([1, 2, 3, 3], True, False),        # null_count == 0, duplicate
        ([1, None, 2, 3], False, False),    # null_count == 1, unique non-nulls
        ([1, None, 2, 1], True, False),     # null_count == 1, duplicate non-nulls
        ([1, None, None, 2], True, False),  # null_count >= 2, unique non-nulls
        ([1, None, None, 1], True, False),  # null_count >= 2, duplicate non-nulls
    ],
)
def test_indexed_col_stats_zero_scans_across_null_and_dup_counts(
    engine: str,
    ids: List[Any],
    expected_dup: bool,
    expected_uniq_non_null: bool,
) -> None:
    gfql_clear_caches()
    eng = Engine.POLARS if engine == "polars" else Engine.PANDAS
    if engine == "polars":
        pl = pytest.importorskip("polars")
        nodes: Any = pl.DataFrame({"id": pl.Series("id", ids, dtype=pl.Int64)})
    else:
        nodes = pd.DataFrame({"id": pd.array(ids, dtype="Int64")})

    g_stats = graphistry.nodes(nodes, "id").gfql_index_col_stats(engine=engine)
    (dup, uniq_non_null), calls = _count_series_scans(
        engine,
        lambda: (
            node_ids_have_duplicates(nodes, "id", engine=eng, base_graph=g_stats),
            node_ids_unique_and_non_null(nodes, "id", engine=eng, base_graph=g_stats),
        ),
    )
    assert calls == 0
    assert dup is expected_dup
    assert uniq_non_null is expected_uniq_non_null


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_indexed_queries_skip_duplicate_scan_on_fast_paths(engine: str) -> None:
    gfql_clear_caches()
    query = "MATCH (a {id: 1})-[:HAS_TAG]->(b) RETURN b.title AS title, count(a) AS c ORDER BY title"
    g_plain = _make_has_label_graph(engine, duplicate=False)

    g_stats = g_plain.gfql_index_col_stats(engine=engine)
    res_stats, calls_stats = _count_series_scans(engine, lambda: g_stats.gfql(query, engine=engine))
    assert calls_stats == 0
    assert _rows(res_stats, engine) == [{"title": "f3", "c": 1}, {"title": "t2", "c": 1}]

    g_all = g_plain.gfql_index_all(engine=engine)
    res_all, calls_all = _count_series_scans(engine, lambda: g_all.gfql(query, engine=engine))
    assert calls_all == 0
    assert _rows(res_all, engine) == [{"title": "f3", "c": 1}, {"title": "t2", "c": 1}]


@pytest.mark.route_engaged("binding-limit", "cypher-fast")
def test_limit_bindings_skips_duplicate_scan_with_col_stats_and_per_query_scope() -> None:
    gfql_clear_caches()
    g_plain = _make_has_label_graph("pandas", duplicate=False)
    query = "MATCH (a)-[e]->(b) RETURN a.id AS a, b.id AS b LIMIT 1"

    res1, calls1 = _count_series_scans("pandas", lambda: g_plain.gfql(query, engine="pandas"))
    assert calls1 == 1
    assert len(res1._nodes) == 1

    g_stats = g_plain.gfql_index_col_stats(engine="pandas")
    res2, calls2 = _count_series_scans("pandas", lambda: g_stats.gfql(query, engine="pandas"))
    assert calls2 == 0
    assert len(res2._nodes) == 1


def test_row_pipeline_has_label_skips_duplicate_scan_when_indexed() -> None:
    gfql_clear_caches()
    g_plain = _make_has_label_graph("pandas", duplicate=False)
    query = "MATCH (a {id: 1})-[:HAS_TAG]->(b) RETURN b.title AS title ORDER BY title"

    res1, calls1 = _count_series_scans("pandas", lambda: g_plain.gfql(query, engine="pandas"))
    assert calls1 == 1
    assert res1._nodes["title"].tolist() == ["f3", "t2"]

    g_stats = g_plain.gfql_index_col_stats(engine="pandas")
    res2, calls2 = _count_series_scans("pandas", lambda: g_stats.gfql(query, engine="pandas"))
    assert calls2 == 0
    assert res2._nodes["title"].tolist() == ["f3", "t2"]


def test_polars_two_hop_and_seeded_hop_skip_duplicate_scan() -> None:
    pytest.importorskip("polars")
    gfql_clear_caches()
    g_plain = _make_has_label_graph("polars", duplicate=False)
    q_two_hop = (
        "MATCH (a {id: 1})-[:HAS_TAG]->(b)-[:HAS_TAG]->(c) "
        "RETURN count(DISTINCT c.title) AS n"
    )
    q_seeded_hop = "MATCH (a {id: 1})-[:HAS_TAG]->(b) RETURN b.title AS title"

    g_stats = g_plain.gfql_index_col_stats(engine="polars")
    r_two, calls_two = _count_series_scans("polars", lambda: g_stats.gfql(q_two_hop, engine="polars"))
    assert calls_two == 0
    assert r_two._nodes["n"].to_list() == [1]

    r_seed, calls_seed = _count_series_scans("polars", lambda: g_stats.gfql(q_seeded_hop, engine="polars"))
    assert calls_seed == 0
    assert sorted(r_seed._nodes["title"].to_list()) == ["f3", "t2"]


def test_polars_lazy_row_pipeline_skips_is_duplicated_plan_when_unique() -> None:
    pl = pytest.importorskip("polars")
    gfql_clear_caches()
    g_stats = _make_has_label_graph("polars", duplicate=False).gfql_index_col_stats(engine="polars")
    orig_expr_dup = pl.Expr.is_duplicated
    expr_calls = 0

    def spy_expr_dup(self: Any) -> Any:
        nonlocal expr_calls
        expr_calls += 1
        return orig_expr_dup(self)

    with patch.object(pl.Expr, "is_duplicated", spy_expr_dup):
        out = g_stats.gfql("MATCH (a {id: 1})-[:HAS_TAG]->(b) RETURN b.title AS title ORDER BY title", engine="polars")
    assert expr_calls == 0
    assert out._nodes["title"].to_list() == ["f3", "t2"]


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("direction", ["unique_to_dup", "dup_to_unique"])
@pytest.mark.parametrize("index_mode", ["col_stats", "all"])
def test_in_place_mutation_and_documented_recovery_paths(
    engine: str,
    direction: str,
    index_mode: str,
) -> None:
    query = "MATCH (a {id: 1})-[:HAS_TAG]->(b) RETURN b.title AS title, count(a) AS c ORDER BY title"
    start_dup = direction == "dup_to_unique"
    new_val = 4 if start_dup else 3
    expected_after = (
        [{"title": "f3", "c": 1}, {"title": "t2", "c": 1}]
        if start_dup
        else [{"title": "t2", "c": 1}, {"title": "t4", "c": 1}]
    )

    # 1. Unindexed graph: immediately sees in-place same-shape edits without gfql_clear_caches().
    g_unindexed = _make_has_label_graph(engine, duplicate=start_dup)
    _ = g_unindexed.gfql(query, engine=engine)
    _mutate_id_in_place(g_unindexed._nodes, engine, 3, new_val)
    assert _rows(g_unindexed.gfql(query, engine=engine), engine) == expected_after

    # 2. Indexed graph (col_stats or all): all three documented recovery paths work without gfql_clear_caches().
    g_base = _make_has_label_graph(engine, duplicate=start_dup)
    gi = g_base.gfql_index_all(engine=engine) if index_mode == "all" else g_base.gfql_index_col_stats(engine=engine)
    _ = gi.gfql(query, engine=engine)  # warm
    _mutate_id_in_place(gi._nodes, engine, 3, new_val)

    fresh = _clone_frame(gi._nodes, engine)
    assert _rows(gi.nodes(fresh, "id").gfql(query, engine=engine), engine) == expected_after
    assert _rows(gi.drop_index().gfql(query, engine=engine), engine) == expected_after
    brand_new = graphistry.nodes(gi._nodes, "id").edges(gi._edges, "s", "d")
    assert _rows(brand_new.gfql(query, engine=engine), engine) == expected_after


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_insufficient_fact_and_64bit_boundary(engine: str) -> None:
    gfql_clear_caches()
    eng = Engine.POLARS if engine == "polars" else Engine.PANDAS
    if engine == "polars":
        pl = pytest.importorskip("polars")
        nodes_null = pl.DataFrame({"id": [1, None, 2]})
        nodes_64 = pl.DataFrame({"id": [2**53 + 1, 2**53 + 2]})
    else:
        nodes_null = pd.DataFrame({"id": pd.Series([1, None, 2], dtype="float64")})
        nodes_64 = pd.DataFrame({"id": pd.Series([2**53 + 1, 2**53 + 2], dtype="int64")})

    g_null = graphistry.nodes(nodes_null, "id")
    # Insufficient fact (n_unique=None) must fall back to scan.
    stale_fact = ColStatsFact(
        role="nodes", column="id", min_val=None, max_val=None,
        null_count=0, is_integer=True, engine=eng, n_unique=None,
        source_ref=nodes_null,
    )
    g_null = set_registry(g_null, get_registry(g_null).with_col_stats(stale_fact))
    assert not node_ids_have_duplicates(nodes_null, "id", engine=eng, base_graph=g_null)
    assert not node_ids_unique_and_non_null(nodes_null, "id", engine=eng, base_graph=g_null)

    assert not node_ids_have_duplicates(nodes_64, "id", engine=eng)
    assert node_ids_unique_and_non_null(nodes_64, "id", engine=eng)


def test_lazy_frame_fallback() -> None:
    pl = pytest.importorskip("polars")
    g_plain = _make_has_label_graph("polars", duplicate=False)
    q = "MATCH (a {id: 1})-[:HAS_TAG]->(b) RETURN b.title AS title, count(a) AS c ORDER BY title"

    g_lazy = graphistry.nodes(g_plain._nodes.lazy(), "id").edges(g_plain._edges.lazy(), "s", "d")
    out_lazy = g_lazy.gfql(q, engine="polars")
    res_df = out_lazy._nodes.collect() if isinstance(out_lazy._nodes, pl.LazyFrame) else out_lazy._nodes
    assert res_df.to_dicts() == [{"title": "f3", "c": 1}, {"title": "t2", "c": 1}]
