from __future__ import annotations

import asyncio
import importlib.util
import threading
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from pathlib import Path
from typing import List

import pandas as pd
import pytest

import graphistry
from graphistry.compute.ast import call, e_forward, let, n
from graphistry.compute.gfql import lazy
from graphistry.compute.gfql.lazy._plan_trace import (
    _extract_lazyframe_plan,
    _polars_plan_trace,
    _engine_name,
    _RECORDER,
    _scan_info,
)


def _sample_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    edges = pd.DataFrame({"s": [0, 1, 2, 3, 0], "d": [1, 2, 3, 4, 2], "w": [1, 2, 3, 4, 5]})
    nodes = pd.DataFrame({"id": [0, 1, 2, 3, 4], "type": ["a", "b", "a", "b", "a"]})
    return edges, nodes


def _require_polars_gpu() -> None:
    pytest.importorskip("cudf", reason="polars-gpu lane requires a GPU box (--gpus all)")
    if importlib.util.find_spec("cudf_polars") is None:
        pytest.skip("polars-gpu lane requires cudf_polars (RAPIDS 26.02+ image)")


def test_default_gfql_explain_unchanged_pandas() -> None:
    edges_pd, nodes_pd = _sample_frames()
    g = graphistry.edges(edges_pd, "s", "d").nodes(nodes_pd, "id")
    report = g.gfql_explain([n({"type": "a"}), e_forward(), n()], engine="pandas")
    assert report["error"] is None
    assert "lazy_summary" not in report
    assert "engine_plans" not in report
    assert "total_ms" not in report
    assert "collect_ms" not in report


def test_default_gfql_explain_unchanged_polars() -> None:
    pl = pytest.importorskip("polars")
    edges_pd, nodes_pd = _sample_frames()
    g = graphistry.edges(pl.from_pandas(edges_pd), "s", "d").nodes(
        pl.from_pandas(nodes_pd), "id"
    )
    orig_collect = pl.LazyFrame.collect
    orig_collect_all = pl.collect_all

    report = g.gfql_explain([n({"type": "a"}), e_forward(), n()], engine="polars")
    assert report["error"] is None
    assert "lazy_summary" not in report
    assert "engine_plans" not in report
    assert "total_ms" not in report
    assert "collect_ms" not in report
    assert pl.LazyFrame.collect is orig_collect
    assert pl.collect_all is orig_collect_all


def test_disabled_recorder_does_not_request_plans() -> None:
    from unittest.mock import patch

    pl = pytest.importorskip("polars")
    lf = pl.LazyFrame({"x": [1]})
    with patch("graphistry.compute.gfql.lazy._plan_trace._extract_lazyframe_plan") as explain:
        assert lazy.collect(lf).shape == (1, 1)
        assert lazy.collect_cpu(lf).shape == (1, 1)
        assert lazy.collect_all([lf])[0].shape == (1, 1)
    explain.assert_not_called()


def test_polars_lazyframe_include_engine_plans() -> None:
    pl = pytest.importorskip("polars")
    edges_pd, nodes_pd = _sample_frames()
    g = graphistry.edges(pl.from_pandas(edges_pd).lazy(), "s", "d").nodes(
        pl.from_pandas(nodes_pd).lazy(), "id"
    )
    orig_collect = pl.LazyFrame.collect
    orig_collect_all = pl.collect_all

    report = g.gfql_explain(
        [n({"type": "a"}), e_forward(), n()],
        engine="polars",
        include_engine_plans=True,
    )
    assert report["error"] is None
    assert pl.LazyFrame.collect is orig_collect
    assert pl.collect_all is orig_collect_all

    plans = report["engine_plans"]
    assert len(plans) >= 1
    for entry in plans:
        assert entry["op"] in ("collect", "collect_all")
        assert entry["elapsed_ms"] >= 0.0
        assert isinstance(entry["engine"], str) and len(entry["engine"]) > 0
        assert isinstance(entry["plan"], str) and len(entry["plan"]) > 0
        assert entry["output_shape"] is not None

    assert report["total_ms"] >= 0.0
    assert report["collect_ms"] == pytest.approx(sum(e["elapsed_ms"] for e in plans))
    assert report["total_ms"] >= report["collect_ms"]


def test_polars_eager_captures_collect_and_collect_all() -> None:
    pl = pytest.importorskip("polars")
    pytest.importorskip("lark")
    edges_pd, nodes_pd = _sample_frames()
    g = graphistry.edges(pl.from_pandas(edges_pd), "s", "d").nodes(
        pl.from_pandas(nodes_pd), "id"
    )

    report_agg = g.gfql_explain(
        "MATCH (a)-[r]->(b) RETURN a.type, count(b) AS cnt",
        engine="polars",
        include_engine_plans=True,
    )
    assert report_agg["error"] is None
    assert not report_agg["lazy_summary"]["nodes_lazy"]
    assert not report_agg["lazy_summary"]["edges_lazy"]
    agg_plans = report_agg["engine_plans"]
    assert any(e["op"] == "collect" for e in agg_plans)
    for entry in agg_plans:
        assert entry["elapsed_ms"] >= 0.0
        assert isinstance(entry["plan"], str) and len(entry["plan"]) > 0
        assert isinstance(entry["output_shape"], tuple)
        assert len(entry["output_shape"]) == 2
    assert report_agg["total_ms"] >= report_agg["collect_ms"] >= 0.0

    report_2hop = g.gfql_explain(
        "MATCH (a)-[r1]->(b)-[r2]->(c) RETURN a.id, c.id",
        engine="polars",
        include_engine_plans=True,
    )
    assert report_2hop["error"] is None
    hop_plans = report_2hop["engine_plans"]
    assert report_2hop["lazy_summary"]["collect_count"] == len(hop_plans)
    assert report_2hop["lazy_summary"]["engines"] == list(dict.fromkeys(e["engine"] for e in hop_plans))
    collect_all_entries = [e for e in hop_plans if e["op"] == "collect_all"]
    assert len(collect_all_entries) >= 1
    for entry in collect_all_entries:
        assert entry["scans"] == []
        assert entry["elapsed_ms"] >= 0.0
        assert isinstance(entry["plan"], str) and len(entry["plan"]) > 0
        assert isinstance(entry["output_shape"], list)
        assert all(isinstance(s, tuple) and len(s) == 2 for s in entry["output_shape"])
    assert report_2hop["total_ms"] >= report_2hop["collect_ms"] >= 0.0


def test_parquet_pushdown_and_unused_edges(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pl = pytest.importorskip("polars")
    monkeypatch.setattr(lazy, "_cpu_streaming_override", True)
    path = tmp_path / "edges.parquet"
    pl.DataFrame({"s": [1, 2, 3], "d": [2, 3, 1], "cost": [1, 2, 3], "unused": [0, 0, 1]}).write_parquet(path)
    edges = pl.scan_parquet(path).filter(pl.col("cost") > 1).select("s", "d")
    g = graphistry.edges(edges, "s", "d").nodes(pl.DataFrame({"id": [1, 2, 3]}), "id")

    report = g.gfql_explain([n(), e_forward(), n()], engine="polars", include_engine_plans=True)
    assert report["error"] is None
    summary = report["lazy_summary"]
    assert summary["edges_lazy"] and not summary["nodes_lazy"]
    assert summary["engines"] == ["streaming"]
    plans = report["engine_plans"]
    assert summary["collect_count"] == len(plans)

    # The general traversal can collect intermediate results after the file scan.
    scan_entries = [entry for entry in plans if entry["scans"]]
    assert len(scan_entries) == 1
    entry = scan_entries[0]
    assert entry["site"] == "chain"
    assert entry["output_shape"] == (2, 2)
    assert entry["scans"] == [{
        "source": "parquet", "projected_columns": 3, "total_columns": 4, "has_selection": True,
    }]

    # The node-only query must not touch the edge file, even with tracing enabled.
    path.unlink()
    nodes = g.gfql_explain([n()], engine="polars", include_engine_plans=True)
    assert nodes["error"] is None
    assert nodes["lazy_summary"]["edges_lazy"]
    assert nodes["lazy_summary"]["collect_count"] == 0
    assert nodes["engine_plans"] == []


def test_scan_annotations_stay_with_their_scan() -> None:
    plan = """FILTER col("x") > 0
FROM
  Parquet SCAN [one.parquet]
  PROJECT */3 COLUMNS
---
  Csv SCAN [two.csv]
  PROJECT 1/2 COLUMNS
  SELECTION: col("x") > 0
---
  Parquet SCAN [three.parquet]
  UNKNOWN
  SELECTION: col("y") > 0"""
    assert _scan_info(plan) == [
        {"source": "parquet", "projected_columns": 3, "total_columns": 3, "has_selection": False},
        {"source": "csv", "projected_columns": 1, "total_columns": 2, "has_selection": True},
        {"source": "parquet", "projected_columns": None, "total_columns": None, "has_selection": False},
    ]


def test_off_engine_call_summary(monkeypatch: pytest.MonkeyPatch) -> None:
    from graphistry.compute.gfql.call import executor

    pl = pytest.importorskip("polars")
    # Each report needs the switch even when the process already warned about it.
    monkeypatch.setattr(executor, "_OFFENGINE_BRIDGE_WARNED", {"prune_self_edges"})
    monkeypatch.setattr(lazy, "_call_mode_override", "auto")
    edges, nodes = _sample_frames()
    g = graphistry.edges(pl.from_pandas(edges), "s", "d").nodes(pl.from_pandas(nodes).lazy(), "id")
    query = [call("prune_self_edges")]
    report = g.gfql_explain(query, engine="polars", include_engine_plans=True)
    assert report["error"] is None
    summary = report["lazy_summary"]
    assert summary["nodes_lazy"] and not summary["edges_lazy"]
    assert summary["off_engine_calls"] == [{
        "function": "prune_self_edges", "engine": "pandas", "after_collects": 1,
    }]

    monkeypatch.setattr(lazy, "_call_mode_override", "strict")
    rejected = g.gfql_explain(query, engine="polars", include_engine_plans=True)
    assert rejected["error"] is not None
    assert rejected["lazy_summary"]["off_engine_calls"] == []


@pytest.mark.parametrize("with_nodes", [True, False])
def test_lazy_let_call_traces_pandas_conversion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, with_nodes: bool,
) -> None:
    from graphistry.compute.gfql.call import executor

    pl = pytest.importorskip("polars")
    monkeypatch.setattr(executor, "_OFFENGINE_BRIDGE_WARNED", {"prune_self_edges"})
    monkeypatch.setattr(lazy, "_call_mode_override", "auto")
    path = tmp_path / "edges.parquet"
    pl.DataFrame({"s": [1, 2, 3], "d": [2, 3, 3], "w": [3, 4, 5]}).write_parquet(path)
    g = graphistry.edges(pl.scan_parquet(path), "s", "d")
    if with_nodes:
        g = g.nodes(pl.DataFrame({"id": [1, 2, 3]}), "id")

    query = let({"a": call("prune_self_edges")})
    report = g.gfql_explain(query, engine="polars", include_engine_plans=True)
    assert report["error"] is None
    plans = report["engine_plans"]
    assert [p["site"] for p in plans] == (["to-pandas"] if with_nodes else ["columns", "to-pandas"])
    assert [p["output_shape"] for p in plans] == ([(3, 3)] if with_nodes else [(3, 2), (3, 3)])
    assert report["lazy_summary"]["engines"] == ["auto"]
    assert all(p["scans"][0]["source"] == "parquet" for p in plans)
    assert report["lazy_summary"]["off_engine_calls"][0]["after_collects"] == len(plans)


def test_recorder_reset_on_query_exception() -> None:
    pl = pytest.importorskip("polars")
    edges_pd, nodes_pd = _sample_frames()
    g = graphistry.edges(pl.from_pandas(edges_pd), "s", "d").nodes(
        pl.from_pandas(nodes_pd), "id"
    )
    orig_collect = pl.LazyFrame.collect
    orig_collect_all = pl.collect_all

    report = g.gfql_explain(
        "NOT VALID CYPHER !!!",
        engine="polars",
        include_engine_plans=True,
    )
    assert report["error"] is not None
    assert pl.LazyFrame.collect is orig_collect
    assert pl.collect_all is orig_collect_all
    assert report["total_ms"] >= 0.0
    assert report["collect_ms"] >= 0.0

    assert _RECORDER.get() is None
    with pytest.raises(RuntimeError, match="boom"):
        with _polars_plan_trace():
            raise RuntimeError("boom")
    assert _RECORDER.get() is None


def test_nested_trace_only_records_internal_calls() -> None:
    pl = pytest.importorskip("polars")
    original = pl.LazyFrame.collect, pl.collect_all
    a = pl.LazyFrame({"outer": [1, 2]})
    b = pl.LazyFrame({"inner": [3]})
    with _polars_plan_trace() as outer:
        assert (pl.LazyFrame.collect, pl.collect_all) == original
        a.collect()
        pl.collect_all([b])
        assert outer == []
        lazy.collect_all([a, a])
        with _polars_plan_trace() as inner:
            assert (pl.LazyFrame.collect, pl.collect_all) == original
            lazy.collect(b)
        lazy.collect_cpu(a)
    assert [p["op"] for p in outer] == ["collect_all", "collect"]
    assert outer[0]["output_shape"] == [(2, 1), (2, 1)]
    assert outer[1]["output_shape"] == (2, 1)
    assert len(inner) == 1 and inner[0]["output_shape"] == (1, 1)
    assert _RECORDER.get() is None


def test_expired_context_cannot_append_to_returned_report() -> None:
    pl = pytest.importorskip("polars")
    with _polars_plan_trace() as plans:
        saved = copy_context()
    result = saved.run(lazy.collect, pl.LazyFrame({"later": [1]}))
    assert result.shape == (1, 1)
    assert plans == []


def test_concurrent_traces_are_isolated() -> None:
    pl = pytest.importorskip("polars")
    barrier = threading.Barrier(2, timeout=10)
    original = pl.LazyFrame.collect, pl.collect_all

    def worker(name: str) -> List[str]:
        with _polars_plan_trace() as plans:
            barrier.wait()
            assert (pl.LazyFrame.collect, pl.collect_all) == original
            lazy.collect(pl.LazyFrame({name: [1]}))
            barrier.wait()
        return [entry["plan"] for entry in plans]

    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = pool.map(worker, ["tenant_a", "tenant_b"])
    assert len(first) == len(second) == 1
    assert "tenant_a" in first[0] and "tenant_b" not in first[0]
    assert "tenant_b" in second[0] and "tenant_a" not in second[0]


def test_child_tasks_and_copied_thread_context_do_not_write_parent_trace() -> None:
    pl = pytest.importorskip("polars")

    async def child() -> None:
        lazy.collect(pl.LazyFrame({"unrelated": [2]}))
        with _polars_plan_trace() as own:
            lazy.collect(pl.LazyFrame({"child": [3]}))
        assert len(own) == 1

    async def run() -> None:
        with _polars_plan_trace() as parent:
            await asyncio.create_task(child())
            await asyncio.to_thread(lazy.collect, pl.LazyFrame({"worker": [4]}))
            lazy.collect(pl.LazyFrame({"parent": [1]}))
        assert len(parent) == 1 and "parent" in parent[0]["plan"]

    asyncio.run(run())


def test_failed_collect_records_attempt_and_restores_outer() -> None:
    pl = pytest.importorskip("polars")
    with _polars_plan_trace() as outer:
        with pytest.raises(pl.exceptions.ColumnNotFoundError):
            with _polars_plan_trace() as inner:
                lazy.collect(pl.LazyFrame({"x": [1]}).select("missing"))
        lazy.collect(pl.LazyFrame({"x": [2]}))
    assert len(inner) == 1 and inner[0]["output_shape"] is None
    assert len(outer) == 1 and outer[0]["output_shape"] == (1, 1)


def test_explain_plan_version_fallback_and_engine_label() -> None:
    class _LegacyGpuLazyFrame:
        def explain(self, *, optimized: bool = True) -> str:
            return f"legacy_plan(optimized={optimized})"

    class _NoKwargsLazyFrame:
        def explain(self) -> str:
            return "bare_plan"

    pl = pytest.importorskip("polars")

    assert (
        _extract_lazyframe_plan(_LegacyGpuLazyFrame(), "gpu", prefer_gpu=True)
        == "legacy_plan(optimized=True)"
    )
    assert (
        _extract_lazyframe_plan(_NoKwargsLazyFrame(), "in-memory", prefer_gpu=False)
        == "bare_plan"
    )
    assert _engine_name(None) == "in-memory"
    assert _engine_name("streaming") == "streaming"
    assert _engine_name(pl.GPUEngine()) == "gpu"


def test_pandas_engine_include_engine_plans_clean() -> None:
    edges_pd, nodes_pd = _sample_frames()
    g = graphistry.edges(edges_pd, "s", "d").nodes(nodes_pd, "id")
    report = g.gfql_explain(
        [n({"type": "a"}), e_forward(), n()],
        engine="pandas",
        include_engine_plans=True,
    )
    assert report["error"] is None
    assert report["engine"] == "pandas"
    assert "lazy_summary" not in report
    assert report["engine_plans"] == []
    assert report["total_ms"] >= 0.0
    assert report["collect_ms"] == 0.0


def test_polars_gpu_include_engine_plans_optional() -> None:
    pl = pytest.importorskip("polars")
    _require_polars_gpu()
    edges_pd, nodes_pd = _sample_frames()
    g = graphistry.edges(pl.from_pandas(edges_pd).lazy(), "s", "d").nodes(
        pl.from_pandas(nodes_pd).lazy(), "id"
    )
    report = g.gfql_explain(
        [n({"type": "a"}), e_forward(), n()],
        engine="polars-gpu",
        include_engine_plans=True,
    )
    assert report["error"] is None
    assert report["engine"] == "polars-gpu"
    assert len(report["engine_plans"]) >= 1
    for entry in report["engine_plans"]:
        assert entry["elapsed_ms"] >= 0.0
        assert isinstance(entry["plan"], str) and len(entry["plan"]) > 0
    assert report["total_ms"] >= report["collect_ms"] >= 0.0
