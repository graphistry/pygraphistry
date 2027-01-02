"""Spy tests for the single-call filter -> PageRank -> filter pipeline script."""
from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from typing import Any

import pandas as pd


def _load_module() -> Any:
    repo_root = Path(__file__).resolve().parents[4]
    module_path = (
        repo_root / "benchmarks" / "gfql" / "filter_pagerank"
        / "filter_pagerank_pipeline_cpu_gpu.py"
    )
    spec = importlib.util.spec_from_file_location(
        "filter_pagerank_pipeline_cpu_gpu", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed loading module at {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_MOD = _load_module()


class _Result:
    _nodes = pd.DataFrame({"id": ["a"]})
    _edges = pd.DataFrame({"src": [], "dst": []})


class _SpyGraph:
    def __init__(self, events=None):
        self.calls = []
        self.events = events if events is not None else []

    def gfql(self, query, params=None, engine=None):
        self.calls.append((query, params, engine))
        self.events.append("gfql")
        return _Result()


def test_full_pipeline_query_shapes() -> None:
    pandas_query = _MOD.full_pipeline_query("pandas")
    cudf_query = _MOD.full_pipeline_query("cudf")

    assert "CALL graphistry.graphblas.pagerank.write(" in pandas_query
    assert "directed: false" in pandas_query and "damping: 0.85" in pandas_query
    assert "CALL graphistry.cugraph.pagerank.write(" in cudf_query
    assert "alpha: 0.85" in cudf_query and "max_iter: 100" in cudf_query
    assert "tol: 1.0e-6" in cudf_query
    for query in (pandas_query, cudf_query):
        assert query.count("percentileCont(s.pagerank, $pagerank_quantile)") == 1
        assert "nodeQuantile" not in query
        assert query.count("GRAPH g1 = GRAPH {") == 1
        assert query.count("GRAPH g2 = GRAPH {") == 1
        assert ("USE g2 MATCH (s) WITH percentileCont(s.pagerank, $pagerank_quantile) AS cutoff "
                "MATCH (n)-[e]-(m) WHERE n.pagerank >= cutoff") in query
        assert "$degree_cutoff" in query and "$pagerank_quantile" in query


def test_run_pipeline_once_single_gfql_call_and_time_bounds(monkeypatch) -> None:
    spy = _SpyGraph()
    ticks = iter([100.0, 100.25])
    monkeypatch.setattr(_MOD.time, "perf_counter", lambda: next(ticks))

    out = _MOD.run_pipeline_once(spy, "pandas", 2.0, 0.99)

    assert len(spy.calls) == 1
    query, params, engine = spy.calls[0]
    assert query == _MOD.full_pipeline_query("pandas")
    assert params == {"degree_cutoff": 2.0, "pagerank_quantile": 0.99}
    assert engine == "pandas"
    assert out["pipeline_total_s"] == 0.25
    assert out["final_nodes"] == 1 and out["final_edges"] == 0


def test_run_pipeline_once_cudf_syncs_before_and_after(monkeypatch) -> None:
    events = []
    spy = _SpyGraph(events)

    fake_cupy = types.ModuleType("cupy")
    fake_cuda = types.ModuleType("cuda")
    fake_runtime = types.ModuleType("runtime")
    fake_runtime.deviceSynchronize = lambda: events.append("sync")
    fake_cuda.runtime = fake_runtime
    fake_cupy.cuda = fake_cuda
    monkeypatch.setitem(sys.modules, "cupy", fake_cupy)

    ticks = iter([10.0, 10.5])
    def _perf():
        events.append("perf")
        return next(ticks)
    monkeypatch.setattr(_MOD.time, "perf_counter", _perf)

    out = _MOD.run_pipeline_once(spy, "cudf", 2.0, 0.5)

    assert events == ["sync", "perf", "gfql", "sync", "perf"]
    assert out["pipeline_total_s"] == 0.5
    assert len(spy.calls) == 1


def test_benchmark_profile_and_no_stage_fields(monkeypatch) -> None:
    monkeypatch.setattr(
        _MOD, "prepare_graph",
        lambda *a, **k: (_SpyGraph(), {
            "load_prepare_s": 0.1, "degree_cutoff": 1.0,
            "full_nodes": 2, "full_edges": 1}))
    monkeypatch.setattr(
        _MOD, "run_pipeline_once",
        lambda *a, **k: {"pipeline_total_s": 0.5, "final_nodes": 2, "final_edges": 1})

    res = _MOD.benchmark("twitter", "pandas", 0.99, 0.99, Path("/tmp"), runs=1, warmup=0)

    assert res["profile"] == "single-gfql-percentile-cont"
    for stale in ("search_enrich_median_s", "gfql_filter2_median_s", "cold_total_first_s"):
        assert stale not in res
    assert res["pipeline_total_median_s"] == 0.5
