#!/usr/bin/env python3
"""Benchmark a compound local Cypher GRAPH { } pipeline on CPU and GPU backends.

Designed for DGX-style runs where the graph is loaded once, then the main pipeline is
benchmarked warm on the resident in-memory graph.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
import urllib.request
from pathlib import Path
from typing import Dict, List

import graphistry

def download(url: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return
    print(f"[download] {url} -> {path}", flush=True)
    urllib.request.urlretrieve(url, path)


def dataset_spec(dataset: str) -> Dict[str, str | int]:
    if dataset == "twitter":
        return {
            "url": "https://snap.stanford.edu/data/twitter_combined.txt.gz",
            "filename": "twitter_combined.txt.gz",
            "sep": " ",
            "compression": "gzip",
            "skiprows": 0,
        }
    if dataset == "gplus":
        return {
            "url": "https://snap.stanford.edu/data/gplus_combined.txt.gz",
            "filename": "gplus_combined.txt.gz",
            "sep": " ",
            "compression": "gzip",
            "skiprows": 0,
        }
    if dataset == "orkut":
        return {
            "url": "https://snap.stanford.edu/data/bigdata/communities/com-orkut.ungraph.txt.gz",
            "filename": "com-orkut.ungraph.txt.gz",
            "sep": "\t",
            "compression": "gzip",
            "skiprows": 5,
        }
    raise ValueError(f"Unknown dataset: {dataset}")


def load_edges(engine: str, dataset: str, data_dir: Path):
    spec = dataset_spec(dataset)
    path = data_dir / str(spec["filename"])
    download(str(spec["url"]), path)
    kwargs = {
        "sep": str(spec["sep"]),
        "names": ["src", "dst"],
        "compression": str(spec["compression"]),
        "skiprows": int(spec["skiprows"]),
    }
    if engine == "cudf":
        import cudf  # type: ignore

        return cudf.read_csv(path, **kwargs)
    import pandas as pd

    return pd.read_csv(path, **kwargs)


def build_nodes(edges, degree_quantile: float):
    src_degree = edges["src"].value_counts().rename("src_degree").reset_index()
    src_degree.columns = ["id", "src_degree"]
    dst_degree = edges["dst"].value_counts().rename("dst_degree").reset_index()
    dst_degree.columns = ["id", "dst_degree"]
    degree_df = src_degree.merge(dst_degree, on="id", how="outer").fillna(0)
    degree_df["degree"] = degree_df["src_degree"].astype("int64") + degree_df["dst_degree"].astype("int64")
    nodes = degree_df[["id", "degree"]].copy()
    cutoff = nodes["degree"].quantile(degree_quantile)
    if hasattr(cutoff, "to_pandas"):
        cutoff = cutoff.to_pandas()
    return nodes, float(cutoff)


def count_rows(df) -> int:
    return int(len(df))


def prepare_graph(dataset: str, engine: str, degree_quantile: float, data_dir: Path):
    t0 = time.perf_counter()
    edges = load_edges(engine, dataset, data_dir)
    nodes, degree_cutoff = build_nodes(edges, degree_quantile)
    g = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    t1 = time.perf_counter()
    prep = {
        "load_prepare_s": round(t1 - t0, 4),
        "degree_cutoff": degree_cutoff,
        "full_nodes": count_rows(g._nodes),
        "full_edges": count_rows(g._edges),
    }
    return g, prep


def backend_name(engine: str) -> str:
    return "graphblas" if engine == "pandas" else "cugraph"


def pagerank_write_config(engine: str) -> str:
    """Undirected PageRank options for the measured single-pipeline runs."""
    if engine == "cudf":
        return "{directed: false, params: {alpha: 0.85, max_iter: 100, tol: 1.0e-6}}"
    return "{directed: false, params: {damping: 0.85}}"


def full_pipeline_query(engine: str) -> str:
    """Full 3-stage pipeline as one expression with a percentileCont cutoff over scored nodes."""
    backend = backend_name(engine)
    return (
        "GRAPH g1 = GRAPH { "
        "MATCH (n)-[e]-(m) "
        "WHERE n.degree >= $degree_cutoff "
        "} "
        "GRAPH g2 = GRAPH { "
        "USE g1 "
        f"CALL graphistry.{backend}.pagerank.write({pagerank_write_config(engine)}) "
        "} "
        "GRAPH { "
        "USE g2 MATCH (s) "
        "WITH percentileCont(s.pagerank, $pagerank_quantile) AS cutoff "
        "MATCH (n)-[e]-(m) WHERE n.pagerank >= cutoff "
        "}"
    )


PROFILE = "single-gfql-percentile-cont"


def run_pipeline_once(g, engine: str, degree_cutoff: float, pagerank_quantile: float):
    """Time one g.gfql() call for the full pipeline (query and params built first)."""
    query = full_pipeline_query(engine)
    params = {
        "degree_cutoff": degree_cutoff,
        "pagerank_quantile": pagerank_quantile,
    }
    synchronize = None
    if engine == "cudf":
        import cupy  # lazy: only needed for the GPU timed path
        synchronize = cupy.cuda.runtime.deviceSynchronize
    if synchronize is not None:
        synchronize()
    t1 = time.perf_counter()
    out = g.gfql(query, params=params, engine=engine)
    if synchronize is not None:
        synchronize()
    t2 = time.perf_counter()
    return {
        "pipeline_total_s": t2 - t1,
        "final_nodes": count_rows(out._nodes),
        "final_edges": count_rows(out._edges),
    }


def median(xs: List[float]) -> float:
    return float(statistics.median(xs)) if xs else 0.0


def benchmark(dataset: str, engine: str, degree_quantile: float, pagerank_quantile: float, data_dir: Path, runs: int, warmup: int):
    g, prep = prepare_graph(dataset, engine, degree_quantile, data_dir)

    for _ in range(warmup):
        run_pipeline_once(g, engine, prep["degree_cutoff"], pagerank_quantile)

    rows = [run_pipeline_once(g, engine, prep["degree_cutoff"], pagerank_quantile) for _ in range(runs)]
    first = rows[0]

    return {
        "profile": PROFILE,
        "dataset": dataset,
        "engine": engine,
        "backend": backend_name(engine),
        "degree_quantile": degree_quantile,
        "pagerank_quantile": pagerank_quantile,
        **prep,
        "warm_runs": runs,
        "warmup_runs": warmup,
        "pipeline_total_first_s": round(first["pipeline_total_s"], 4),
        "pipeline_total_median_s": round(median([r["pipeline_total_s"] for r in rows]), 4),
        "pipeline_total_runs_s": [round(r["pipeline_total_s"], 4) for r in rows],
        "final_nodes": first["final_nodes"],
        "final_edges": first["final_edges"],
    }


def summarize(cpu: Dict, gpu: Dict) -> Dict[str, float]:
    return {
        "warm_speedup_x": round(cpu["pipeline_total_median_s"] / gpu["pipeline_total_median_s"], 2),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["twitter", "gplus", "orkut"], default="twitter")
    ap.add_argument("--engine", choices=["pandas", "cudf", "both"], default="both")
    ap.add_argument("--degree-quantile", type=float, default=0.99)
    ap.add_argument("--pagerank-quantile", type=float, default=0.99)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--data-dir", type=Path, default=Path("plans/gfql-gpu-pagerank-benchmark/data"))
    ap.add_argument("--output-json", type=Path, default=None)
    args = ap.parse_args()

    engines = [args.engine] if args.engine != "both" else ["pandas", "cudf"]
    results = []
    by_engine = {}
    for engine in engines:
        print(
            f"[run] dataset={args.dataset} engine={engine} degree_q={args.degree_quantile} pagerank_q={args.pagerank_quantile} warmup={args.warmup} runs={args.runs}",
            flush=True,
        )
        result = benchmark(args.dataset, engine, args.degree_quantile, args.pagerank_quantile, args.data_dir, args.runs, args.warmup)
        print(json.dumps(result, indent=2, sort_keys=True), flush=True)
        results.append(result)
        by_engine[engine] = result

    payload = {"profile": PROFILE, "results": results}
    if "pandas" in by_engine and "cudf" in by_engine:
        payload["speedup_summary"] = summarize(by_engine["pandas"], by_engine["cudf"])
        print(json.dumps({"speedup_summary": payload["speedup_summary"]}, indent=2, sort_keys=True), flush=True)

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
