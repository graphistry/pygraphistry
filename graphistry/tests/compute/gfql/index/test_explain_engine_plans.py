from __future__ import annotations

import importlib.util
import threading
from typing import List

import pandas as pd
import pytest

import graphistry
from graphistry.compute.ast import e_forward, n
from graphistry.compute.gfql.index.explain import (
    _extract_lazyframe_plan,
    _polars_plan_trace,
    _resolve_collect_engine,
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
    assert "engine_plans" not in report
    assert "total_ms" not in report
    assert "collect_ms" not in report
    assert pl.LazyFrame.collect is orig_collect
    assert pl.collect_all is orig_collect_all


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
    collect_all_entries = [e for e in hop_plans if e["op"] == "collect_all"]
    assert len(collect_all_entries) >= 1
    for entry in collect_all_entries:
        assert entry["elapsed_ms"] >= 0.0
        assert isinstance(entry["plan"], str) and len(entry["plan"]) > 0
        assert isinstance(entry["output_shape"], list)
        assert all(isinstance(s, tuple) and len(s) == 2 for s in entry["output_shape"])
    assert report_2hop["total_ms"] >= report_2hop["collect_ms"] >= 0.0


def test_hooks_restored_on_query_exception() -> None:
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

    with pytest.raises(RuntimeError, match="boom"):
        with _polars_plan_trace():
            raise RuntimeError("boom")
    assert pl.LazyFrame.collect is orig_collect
    assert pl.collect_all is orig_collect_all


def test_collect_all_generator_and_nested_thread_isolation() -> None:
    pl = pytest.importorskip("polars")
    orig_collect = pl.LazyFrame.collect
    orig_collect_all = pl.collect_all

    lf1 = pl.LazyFrame({"x": [1, 2, 3]}).filter(pl.col("x") > 1)
    lf2 = pl.LazyFrame({"y": [10, 20]})

    with _polars_plan_trace() as outer_plans:
        results = pl.collect_all(frame for frame in (lf1, lf2))
        assert len(results) == 2
        assert results[0].shape == (2, 1)
        assert results[1].shape == (2, 1)

        with _polars_plan_trace() as inner_plans:
            other_shapes: List[tuple[int, int]] = []

            def _worker() -> None:
                df = pl.LazyFrame({"z": [1, 2, 3, 4]}).collect()
                other_shapes.append((df.height, df.width))

            t = threading.Thread(target=_worker)
            t.start()
            t.join()
            assert other_shapes == [(4, 1)]
            _ = lf1.collect()

        assert len(inner_plans) == 1
        assert inner_plans[0]["op"] == "collect"
        assert inner_plans[0]["output_shape"] == (2, 1)

    assert len(outer_plans) == 1
    assert outer_plans[0]["op"] == "collect_all"
    assert outer_plans[0]["output_shape"] == [(2, 1), (2, 1)]
    assert len(outer_plans[0]["plan"]) > 0
    assert pl.LazyFrame.collect is orig_collect
    assert pl.collect_all is orig_collect_all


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
    assert _resolve_collect_engine({}) == "in-memory"
    assert _resolve_collect_engine({"streaming": True}) == "streaming"
    assert _resolve_collect_engine({"engine": "streaming"}) == "streaming"
    assert _resolve_collect_engine({"engine": pl.GPUEngine()}) == "gpu"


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


def test_restore_keeps_originals_for_in_flight_thread() -> None:
    pl = pytest.importorskip("polars")
    orig_collect = pl.LazyFrame.collect
    orig_collect_all = pl.collect_all

    captured = threading.Event()
    restored = threading.Event()
    worker_errors: List[BaseException] = []
    worker_shapes: List[tuple[int, int]] = []

    def _worker() -> None:
        try:
            traced_collect = pl.LazyFrame.collect
            traced_collect_all = pl.collect_all
            captured.set()
            assert restored.wait(timeout=5.0)

            lf1 = pl.LazyFrame({"x": [1, 2, 3]})
            lf2 = pl.LazyFrame({"y": [4, 5]})
            df = traced_collect(lf1)
            dfs = traced_collect_all([lf1, lf2])
            worker_shapes.append(df.shape)
            worker_shapes.extend(item.shape for item in dfs)
        except BaseException as exc:
            worker_errors.append(exc)

    t = threading.Thread(target=_worker)
    with _polars_plan_trace():
        t.start()
        assert captured.wait(timeout=5.0)
    restored.set()
    t.join(timeout=5.0)

    assert not t.is_alive()
    assert worker_errors == []
    assert worker_shapes == [(3, 1), (3, 1), (2, 1)]
    assert pl.LazyFrame.collect is orig_collect
    assert pl.collect_all is orig_collect_all
