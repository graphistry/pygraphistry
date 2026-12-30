"""Polars CPU functional-dependency total-order admission and aggregate-before-join plan
for ``_single_hop_grouped_aggregate_fused_polars`` (Refs #3003, #3004, #3005).

Covers:
* Functional-dependency total-order admission when ``ORDER BY`` names the unique node-ID
  group key of an endpoint (such as GraphBench Q1: ``RETURN p.id AS id, p.name AS name,
  count(*) AS numFollowers ORDER BY numFollowers DESC, id ASC LIMIT 3``).
* Aggregate-before-join (and top-k pushdown before payload join) on Polars CPU for
  endpoint-ID keyed single-hop grouped aggregates (GraphBench Q1, Pokec-TOPK, out-degree,
  and cross-endpoint aggregates such as ``avg(f.age)``).
* Strict decline surface: duplicate non-null node IDs, non-ID group keys missing from
  ``ORDER BY``, aggregates over the grouping endpoint's own nullable property, cross-endpoint
  group keys, GPU execution target, and tiny low-cardinality single-key pure ``count(*)``
  queries reserved for ``_low_cardinality_pure_count_plan``.
* Precision and parity boundaries: int64 > 2**53, uint64, string IDs, nulls, float NaNs,
  empty frames, ``LIMIT 0``, LazyFrame inputs, and ``routes_off(["cypher-fast"])``.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pytest

import graphistry
import graphistry.compute.gfql_fast_paths as gfql_fast_paths_module
from graphistry.Plottable import Plottable
from graphistry.tests.compute.gfql.routes.switch import routes_off


def _require_polars() -> Any:
    return pytest.importorskip("polars")


def _records(result: Plottable) -> Tuple[List[str], List[Dict[str, Any]]]:
    df = result._nodes
    if not isinstance(df, pd.DataFrame):
        if hasattr(df, "collect"):
            df = df.collect()
        df = df.to_pandas() if hasattr(df, "to_pandas") else pd.DataFrame(df)
    rows = [
        {k: (None if v is None or (isinstance(v, float) and v != v) else v) for k, v in row.items()}
        for row in df.to_dict(orient="records")
    ]
    return [str(c) for c in df.columns], rows


def _probe_fused(monkeypatch: pytest.MonkeyPatch) -> List[bool]:
    calls: List[bool] = []
    original = gfql_fast_paths_module._single_hop_grouped_aggregate_fused_polars

    def probe(*args: Any, **kwargs: Any) -> Any:
        result = original(*args, **kwargs)
        calls.append(result is not None)
        return result

    monkeypatch.setattr(gfql_fast_paths_module, "_single_hop_grouped_aggregate_fused_polars", probe)
    return calls


def _force_eager(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        gfql_fast_paths_module, "_single_hop_grouped_aggregate_fused_polars", lambda *a, **k: None
    )


def _gb_q1_frames() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """GraphBench Q1 shaped social graph with ties, null names, filtered labels, and dangling edges."""
    nodes = pd.DataFrame({
        "id": pd.Series([1, 2, 3, 4, 5, 10], dtype="int64"),
        "label__Person": [True, True, True, True, True, False],
        "label__City": [False, False, False, False, False, True],
        "name": ["Alice", "Bob", "Carol", None, "Eve", None],
        "age": [20.0, 30.0, 40.0, 50.0, np.nan, np.nan],
        "city": [None, None, None, None, None, "Boston"],
    })
    edges = pd.DataFrame({
        "src": pd.Series([1, 2, 3, 1, 2, 4, 5, 1, 99, 1, 1], dtype="int64"),
        "dst": pd.Series([2, 3, 2, 4, 4, 3, 2, 10, 2, 98, 2], dtype="int64"),
        "type": [
            "FOLLOWS", "FOLLOWS", "FOLLOWS", "FOLLOWS", "FOLLOWS",
            "FOLLOWS", "FOLLOWS", "LIVES_IN", "FOLLOWS", "FOLLOWS", "OTHER",
        ],
    })
    return nodes, edges


def _make_graph(engine: str, nodes: pd.DataFrame, edges: pd.DataFrame, *, lazy: bool = False) -> Plottable:
    if engine == "pandas":
        return graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    pl = _require_polars()
    pl_nodes = pl.from_pandas(nodes)
    pl_edges = pl.from_pandas(edges)
    if lazy:
        pl_nodes = pl_nodes.lazy()
        pl_edges = pl_edges.lazy()
    return graphistry.nodes(pl_nodes, "id").edges(pl_edges, "src", "dst")


Q_GB_Q1 = (
    "MATCH (f:Person)-[:FOLLOWS]->(p:Person) "
    "RETURN p.id AS id, p.name AS name, count(*) AS numFollowers "
    "ORDER BY numFollowers DESC, id ASC LIMIT 3"
)
Q_GB_Q1_NO_LIMIT = (
    "MATCH (f:Person)-[:FOLLOWS]->(p:Person) "
    "RETURN p.id AS id, p.name AS name, count(*) AS numFollowers "
    "ORDER BY numFollowers DESC, id ASC"
)
Q_GB_Q1_OUT_DEGREE = (
    "MATCH (f:Person)-[:FOLLOWS]->(p:Person) "
    "RETURN f.id AS id, f.name AS name, count(*) AS numFollowing "
    "ORDER BY numFollowing DESC, id ASC LIMIT 3"
)
Q_GB_Q1_AVG_FOLLOWER_AGE = (
    "MATCH (f:Person)-[:FOLLOWS]->(p:Person) "
    "WHERE f.age >= 25 "
    "RETURN p.id AS id, p.name AS name, avg(f.age) AS avgAge, count(*) AS cnt "
    "ORDER BY cnt DESC, id ASC LIMIT 3"
)
Q_POKEC_TOPK = (
    "MATCH (a)-[]->(b) "
    "RETURN b.id AS id, count(*) AS followers "
    "ORDER BY followers DESC, id ASC LIMIT 20"
)


@pytest.mark.route_engaged("cypher-fast")
@pytest.mark.parametrize(
    "label,query",
    [
        ("gb_q1_limit", Q_GB_Q1),
        ("gb_q1_no_limit", Q_GB_Q1_NO_LIMIT),
        ("gb_q1_out_degree", Q_GB_Q1_OUT_DEGREE),
        ("gb_q1_avg_age_where", Q_GB_Q1_AVG_FOLLOWER_AGE),
    ],
)
def test_functional_dependency_admits_id_keyed_grouped_aggregates_to_fused_polars(
    label: str, query: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Red-before-green: ORDER BY naming the unique node-ID group key is already a total order."""
    nodes, edges = _gb_q1_frames()
    pandas_out = _records(_make_graph("pandas", nodes, edges).gfql(query, engine="pandas"))

    with monkeypatch.context() as ctx:
        _force_eager(ctx)
        eager_out = _records(_make_graph("polars", nodes, edges).gfql(query, engine="polars"))

    with routes_off(["cypher-fast"]):
        general_out = _records(_make_graph("polars", nodes, edges).gfql(query, engine="polars"))

    calls = _probe_fused(monkeypatch)
    polars_out = _records(_make_graph("polars", nodes, edges).gfql(query, engine="polars"))

    assert calls == [True], f"{label}: fused Polars lane must serve id-keyed total order"
    assert polars_out == pandas_out == eager_out == general_out


@pytest.mark.route_engaged("cypher-fast")
def test_combined_filter_and_rejected_paths_exact_expected_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Combine label filter, edge type filter, WHERE f.age >= 25, dangling/rejected paths, and LIMIT."""
    nodes, edges = _gb_q1_frames()
    # Surviving FOLLOWS edges with Person f (age >= 25) and Person p:
    # (2, 3) age=30, (3, 2) age=40, (2, 4) age=30, (4, 3) age=50.
    # Excluded: (1, 2) age=20; (1, 4) age=20; (5, 2) age=NaN; (1, 10) LIVES_IN; (99, 2) dangling src;
    # (1, 98) dangling dst; (1, 2) OTHER.
    expected = (
        ["id", "name", "avgAge", "cnt"],
        [
            {"id": 3, "name": "Carol", "avgAge": 40.0, "cnt": 2},
            {"id": 2, "name": "Bob", "avgAge": 40.0, "cnt": 1},
            {"id": 4, "name": None, "avgAge": 30.0, "cnt": 1},
        ],
    )
    calls = _probe_fused(monkeypatch)
    polars_out = _records(_make_graph("polars", nodes, edges).gfql(Q_GB_Q1_AVG_FOLLOWER_AGE, engine="polars"))
    pandas_out = _records(_make_graph("pandas", nodes, edges).gfql(Q_GB_Q1_AVG_FOLLOWER_AGE, engine="pandas"))
    assert calls == [True]
    assert polars_out == expected
    assert pandas_out == expected


def test_late_join_plan_places_aggregate_and_topk_before_payload_join_cpu_only() -> None:
    """Plan-shape pin: CPU places AGGREGATE + top-k slice before payload join; GPU declines."""
    pl = _require_polars()
    from graphistry.compute.gfql.lazy import ExecutionTarget, target_mode

    n_nodes = 100
    nodes = pl.DataFrame({
        "id": np.arange(n_nodes, dtype=np.int64),
        "name": [f"user_{i}" for i in range(n_nodes)],
    })
    edges = pl.DataFrame({
        "src": np.arange(n_nodes, dtype=np.int64) % 50,
        "dst": np.arange(n_nodes, dtype=np.int64),
    })
    kwargs: Dict[str, Any] = dict(
        start_nodes=nodes.select(["id"]),
        end_nodes=nodes,
        edges=edges,
        node_col="id",
        src_col="src",
        dst_col="dst",
        start_alias="f",
        end_alias="p",
        needed_by_alias={"f": [], "p": [("id", "id"), ("name", "name")]},
        edge_keys={},
        group_keys=["id", "name"],
        agg_specs=[("numFollowers", "count", None)],
        agg_exprs=[pl.len().cast(pl.Int64).alias("numFollowers")],
        order_keys=[("numFollowers", True), ("id", False)],
        limit_value=3,
    )
    with target_mode(ExecutionTarget.CPU):
        cpu_plan = gfql_fast_paths_module._aggregate_before_endpoint_join_plan(**kwargs)
    with target_mode(ExecutionTarget.GPU):
        gpu_plan = gfql_fast_paths_module._aggregate_before_endpoint_join_plan(**kwargs)
        gpu_fd = gfql_fast_paths_module._single_hop_grouped_aggregate_fused_polars(
            nodes.select(["id"]),
            nodes,
            edges,
            node_col="id",
            src_col="src",
            dst_col="dst",
            start_alias="f",
            end_alias="p",
            needed_by_alias={"f": [], "p": [("id", "id"), ("name", "name")]},
            group_keys=["id", "name"],
            agg_specs=[("numFollowers", "count", None)],
            order_keys=[("numFollowers", True), ("id", False)],
            limit_value=3,
        )

    assert gpu_plan is None
    assert gpu_fd is None
    assert cpu_plan is not None
    unopt = cpu_plan.explain(optimized=False)
    opt = cpu_plan.explain(optimized=True)
    # Unoptimized plan keeps explicit SLICE below INNER JOIN and above AGGREGATE across Polars 1.x/2.x.
    assert unopt.index("INNER JOIN") < unopt.index("SLICE") < unopt.index("AGGREGATE")
    assert opt.index("INNER JOIN") < opt.index("AGGREGATE")

    # Ordering on payload column `name` still uses aggregate-before-join (without pushing LIMIT past join).
    kwargs_name_order = dict(kwargs, order_keys=[("numFollowers", True), ("id", False), ("name", False)])
    with target_mode(ExecutionTarget.CPU):
        name_order_plan = gfql_fast_paths_module._aggregate_before_endpoint_join_plan(**kwargs_name_order)
    assert name_order_plan is not None
    name_opt = name_order_plan.explain(optimized=True)
    assert name_opt.index("INNER JOIN") < name_opt.index("AGGREGATE")


def test_unique_id_helper_and_defensive_declines() -> None:
    """Cover nested/NaN IDs, cross-endpoint grouping, and colliding group/agg outputs."""
    pl = _require_polars()
    from graphistry.compute.gfql.lazy import ExecutionTarget, target_mode

    assert gfql_fast_paths_module._has_unique_non_null_ids(
        pl.DataFrame({"id": [[1], [2]]}), "id"
    ) is False
    assert gfql_fast_paths_module._has_unique_non_null_ids(
        pl.DataFrame({"id": [1.0, float("nan")]}), "id"
    ) is False
    assert gfql_fast_paths_module._has_unique_non_null_ids(
        pl.DataFrame({"id": [1, 2, None, None]}), "id"
    ) is True
    assert gfql_fast_paths_module._has_unique_non_null_ids(
        pl.DataFrame({"id": [1, 1, None]}), "id"
    ) is False

    nodes = pl.DataFrame({"id": [1, 2], "name": ["a", "b"]})
    edges = pl.DataFrame({"src": [1, 2], "dst": [2, 1]})
    base = dict(
        start_nodes=nodes,
        end_nodes=nodes,
        edges=edges,
        node_col="id",
        src_col="src",
        dst_col="dst",
        start_alias="f",
        end_alias="p",
        edge_keys={},
        agg_exprs=[pl.len().cast(pl.Int64).alias("cnt")],
        limit_value=None,
    )
    with target_mode(ExecutionTarget.CPU):
        # Group key collides with aggregate output name -> decline.
        assert gfql_fast_paths_module._aggregate_before_endpoint_join_plan(
            needed_by_alias={"f": [], "p": [("cnt", "id")]},
            group_keys=["cnt"],
            agg_specs=[("cnt", "count", None)],
            order_keys=[("cnt", False)],
            **base,
        ) is None
        # Cross-endpoint group keys -> decline.
        assert gfql_fast_paths_module._aggregate_before_endpoint_join_plan(
            needed_by_alias={"f": [("fid", "id")], "p": [("pid", "id")]},
            group_keys=["fid", "pid"],
            agg_specs=[("cnt", "count", None)],
            order_keys=[("fid", False), ("pid", False)],
            **base,
        ) is None
        # Tiny single-key pure count(*) defers to _low_cardinality_pure_count_plan.
        assert gfql_fast_paths_module._aggregate_before_endpoint_join_plan(
            needed_by_alias={"f": [], "p": [("id", "id")]},
            group_keys=["id"],
            agg_specs=[("cnt", "count", None)],
            order_keys=[("cnt", True), ("id", False)],
            **base,
        ) is None


@pytest.mark.route_engaged("cypher-fast")
def test_duplicate_end_node_ids_decline_fd_and_preserve_eager_twin_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Duplicate non-null node IDs break functional dependency and late-join multiplicity."""
    nodes, edges = _gb_q1_frames()
    dup_row = pd.DataFrame({
        "id": pd.Series([2], dtype="int64"),
        "label__Person": [True],
        "label__City": [False],
        "name": ["Bob_duplicate"],
        "age": [35.0],
        "city": [None],
    })
    dup_nodes = pd.concat([nodes, dup_row], ignore_index=True)

    with monkeypatch.context() as ctx:
        _force_eager(ctx)
        eager_out = _records(_make_graph("polars", dup_nodes, edges).gfql(Q_GB_Q1, engine="polars"))

    calls = _probe_fused(monkeypatch)
    live_out = _records(_make_graph("polars", dup_nodes, edges).gfql(Q_GB_Q1, engine="polars"))
    assert calls == [False], "duplicate end-node IDs must decline FD total-order gate"
    assert live_out == eager_out

    # Even with total ORDER BY (naming id and name), late join declines and fused matches eager twin.
    q_total = (
        "MATCH (f:Person)-[:FOLLOWS]->(p:Person) "
        "RETURN p.id AS id, p.name AS name, count(*) AS numFollowers "
        "ORDER BY numFollowers DESC, id ASC, name ASC"
    )
    with monkeypatch.context() as ctx:
        _force_eager(ctx)
        eager_tot = _records(_make_graph("polars", dup_nodes, edges).gfql(q_total, engine="polars"))
    live_tot = _records(_make_graph("polars", dup_nodes, edges).gfql(q_total, engine="polars"))
    assert live_tot == eager_tot


@pytest.mark.route_engaged("cypher-fast")
def test_duplicate_start_node_ids_match_eager_twin(monkeypatch: pytest.MonkeyPatch) -> None:
    """Duplicate start-node IDs do not multiply semi-join counts and do multiply start-prop aggs."""
    nodes, edges = _gb_q1_frames()
    # Duplicate id=1 (only appears as start of FOLLOWS, never dst of FOLLOWS).
    dup_start = pd.concat([nodes, nodes.iloc[[0]]], ignore_index=True)
    # Keep end_nodes unique on Person dst by filtering start vs end via age/kind:
    # Here id=1 IS a Person, so end_nodes also contains duplicate id=1 -> cleanly declines to eager twin.
    # For a distinct start/end split where start has duplicates and end is unique:
    nodes_split = pd.DataFrame({
        "id": pd.Series([1, 1, 2, 10, 11], dtype="int64"),
        "label__Person": [True, True, True, False, False],
        "label__City": [False, False, False, True, True],
        "age": [20.0, 20.0, 40.0, np.nan, np.nan],
        "city": [None, None, None, "LA", "NY"],
    })
    edges_split = pd.DataFrame({
        "src": pd.Series([1, 2, 1], dtype="int64"),
        "dst": pd.Series([10, 10, 11], dtype="int64"),
        "type": ["LIVES_IN", "LIVES_IN", "LIVES_IN"],
    })
    for q in (
        "MATCH (p:Person)-[:LIVES_IN]->(c:City) RETURN c.id AS id, c.city AS city, count(*) AS n ORDER BY n DESC, id ASC",
        "MATCH (p:Person)-[:LIVES_IN]->(c:City) RETURN c.id AS id, c.city AS city, sum(p.age) AS s ORDER BY s DESC, id ASC",
    ):
        with monkeypatch.context() as ctx:
            _force_eager(ctx)
            eager = _records(_make_graph("polars", nodes_split, edges_split).gfql(q, engine="polars"))
        calls = _probe_fused(monkeypatch)
        live = _records(_make_graph("polars", nodes_split, edges_split).gfql(q, engine="polars"))
        assert calls == [True]
        assert live == eager
    _ = dup_start


@pytest.mark.route_engaged("cypher-fast")
def test_non_id_partial_order_still_declines(monkeypatch: pytest.MonkeyPatch) -> None:
    """Omitting a non-ID key when node_col is NOT in ORDER BY must still decline."""
    nodes, edges = _gb_q1_frames()
    q = (
        "MATCH (f:Person)-[:FOLLOWS]->(p:Person) "
        "RETURN p.name AS name, p.age AS age, count(*) AS n "
        "ORDER BY n DESC, name ASC"
    )
    calls = _probe_fused(monkeypatch)
    _make_graph("polars", nodes, edges).gfql(q, engine="polars")
    assert calls == [False]


def test_aggregate_over_grouping_endpoint_nullable_property_preserves_parity() -> None:
    """``count(p.name)`` over a nullable property of the grouping endpoint must count 0 for nulls."""
    nodes, edges = _gb_q1_frames()
    q = (
        "MATCH (f:Person)-[:FOLLOWS]->(p:Person) "
        "RETURN p.id AS id, count(p.name) AS named_cnt "
        "ORDER BY named_cnt DESC, id ASC"
    )
    polars_out = _records(_make_graph("polars", nodes, edges).gfql(q, engine="polars"))
    pandas_out = _records(_make_graph("pandas", nodes, edges).gfql(q, engine="pandas"))
    assert polars_out == pandas_out
    by_id = {row["id"]: row["named_cnt"] for row in polars_out[1]}
    assert by_id[4] == 0  # id=4 has name=None and 2 incoming FOLLOWS edges


def test_agg_output_alias_colliding_with_edge_endpoint_column() -> None:
    """An aggregate aliased to the edge destination column name (``dst``) must not collide."""
    nodes, edges = _gb_q1_frames()
    q = (
        "MATCH (f:Person)-[:FOLLOWS]->(p:Person) "
        "RETURN p.id AS id, p.name AS name, count(*) AS dst "
        "ORDER BY dst DESC, id ASC LIMIT 3"
    )
    assert _records(_make_graph("polars", nodes, edges).gfql(q, engine="polars")) == _records(
        _make_graph("pandas", nodes, edges).gfql(q, engine="pandas")
    )


@pytest.mark.parametrize("id_kind", ["int64_above_2_53", "uint64_above_2_53", "string", "nullable_int64"])
def test_precision_and_dtype_boundaries(id_kind: str) -> None:
    """Check 64-bit integer precision (> 2**53), uint64, string IDs, and null IDs."""
    pl = _require_polars()
    if id_kind == "int64_above_2_53":
        ids = [2**53 + 1, 2**53 + 2, 2**53 + 3]
        pl_nodes = pl.DataFrame({"id": pl.Series(ids, dtype=pl.Int64), "name": ["a", "b", "c"]})
        pl_edges = pl.DataFrame({
            "src": pl.Series([ids[0], ids[1], ids[0]], dtype=pl.Int64),
            "dst": pl.Series([ids[1], ids[2], ids[2]], dtype=pl.Int64),
        })
    elif id_kind == "uint64_above_2_53":
        ids_u = [2**63 + 1, 2**63 + 2, 2**63 + 3]
        pl_nodes = pl.DataFrame({"id": pl.Series(ids_u, dtype=pl.UInt64), "name": ["a", "b", "c"]})
        pl_edges = pl.DataFrame({
            "src": pl.Series([ids_u[0], ids_u[1], ids_u[0]], dtype=pl.UInt64),
            "dst": pl.Series([ids_u[1], ids_u[2], ids_u[2]], dtype=pl.UInt64),
        })
    elif id_kind == "string":
        pl_nodes = pl.DataFrame({"id": ["u1", "u2", "u3"], "name": ["a", "b", "c"]})
        pl_edges = pl.DataFrame({"src": ["u1", "u2", "u1"], "dst": ["u2", "u3", "u3"]})
    else:
        pl_nodes = pl.DataFrame({
            "id": pl.Series([1, 2, 3, None, None], dtype=pl.Int64),
            "name": ["a", "b", "c", "n1", "n2"],
        })
        pl_edges = pl.DataFrame({
            "src": pl.Series([1, 2, 1, None, 1], dtype=pl.Int64),
            "dst": pl.Series([2, 3, 3, 2, None], dtype=pl.Int64),
        })

    q_name = "MATCH (a)-[]->(b) RETURN b.id AS id, b.name AS name, count(*) AS cnt ORDER BY cnt DESC, id ASC LIMIT 2"
    g_pl = graphistry.nodes(pl_nodes, "id").edges(pl_edges, "src", "dst")
    got = g_pl.gfql(q_name, engine="polars")._nodes
    with routes_off(["cypher-fast"]):
        general = g_pl.gfql(q_name, engine="polars")._nodes
    assert got.equals(general)
    assert got.height == 2

    if id_kind in ("int64_above_2_53", "string"):
        g_pd = graphistry.nodes(pl_nodes.to_pandas(), "id").edges(pl_edges.to_pandas(), "src", "dst")
        assert _records(g_pl.gfql(q_name, engine="polars")) == _records(g_pd.gfql(q_name, engine="pandas"))


@pytest.mark.parametrize("case", ["empty_edges", "empty_nodes", "limit_zero", "lazy_frames"])
def test_empty_limit_zero_and_lazy_inputs(case: str) -> None:
    """Empty frames, LIMIT 0, and LazyFrame inputs match pandas and eager Polars."""
    nodes, edges = _gb_q1_frames()
    query = Q_GB_Q1
    lazy = False
    if case == "empty_edges":
        edges = edges.iloc[:0].copy()
    elif case == "empty_nodes":
        nodes = nodes.iloc[:0].copy()
    elif case == "limit_zero":
        query = Q_GB_Q1_NO_LIMIT + " LIMIT 0"
    elif case == "lazy_frames":
        lazy = True

    polars_out = _records(_make_graph("polars", nodes, edges, lazy=lazy).gfql(query, engine="polars"))
    pandas_out = _records(_make_graph("pandas", nodes, edges).gfql(query, engine="pandas"))
    assert polars_out == pandas_out


@pytest.mark.route_engaged("cypher-fast")
def test_pokec_topk_above_lowcard_threshold_matches_pandas_and_routes_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pokec-TOPK above _LOWCARD_COUNT_MAX_GROUPS takes the late-join path and matches all oracles."""
    n_nodes = gfql_fast_paths_module._LOWCARD_COUNT_MAX_GROUPS + 20
    rng = np.random.default_rng(7)
    nodes = pd.DataFrame({
        "id": np.arange(n_nodes, dtype="int64"),
        "name": [f"u_{i}" for i in range(n_nodes)],
    })
    edges = pd.DataFrame({
        "src": rng.integers(0, n_nodes, size=400, dtype="int64"),
        "dst": rng.integers(0, n_nodes, size=400, dtype="int64"),
    })
    pandas_out = _records(_make_graph("pandas", nodes, edges).gfql(Q_POKEC_TOPK, engine="pandas"))
    with routes_off(["cypher-fast"]):
        general_out = _records(_make_graph("polars", nodes, edges).gfql(Q_POKEC_TOPK, engine="polars"))
    calls = _probe_fused(monkeypatch)
    polars_out = _records(_make_graph("polars", nodes, edges).gfql(Q_POKEC_TOPK, engine="polars"))
    assert calls == [True]
    assert polars_out == pandas_out == general_out
