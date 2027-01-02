# GFQL Benchmarks

For contributor changes, benchmark hot-path work with before-and-after measurements on the changed case and two unaffected paths. If you add a performance test that is disabled or skipped in ordinary CI, include it in the pull request so maintainers can selectively port it to this performance suite.

Manual-only scripts for local performance checks. A subset runs in CI on GFQL changes.

Summary results go into `benchmarks/gfql/RESULTS.md` (raw outputs stay in `plans/`).

The [CPU Parquet hop benchmark](parquet_hop.md) compares public GFQL with and without opt-in, native Polars, and the resident index on matched local files.

## Hop microbench

Run a small set of hop() scenarios across synthetic graphs.

```bash
uv run python benchmarks/gfql/hop_microbench.py --runs 5 --output /tmp/hop-microbench.md
```

## Frontier sweep

Sweep seed sizes on a fixed linear graph.

```bash
uv run python benchmarks/gfql/hop_frontier_sweep.py --runs 5 --nodes 100000 --edges 200000 --output /tmp/hop-frontier.md
```

Notes:
- Use `--engine cudf` for GPU runs when cuDF is available.
- Scripts print a table to stdout; `--output` writes Markdown results.

## Chain vs Yannakakis

Compare regular `chain()` against the Yannakakis same-path executor on synthetic graphs.

```bash
uv run python benchmarks/gfql/chain_vs_samepath.py --runs 7 --warmup 1 --output /tmp/chain-vs-samepath.md
```

By default, WHERE uses auto mode (value-mode + domain semijoin auto for non-adj clauses, edge semijoin auto for edge clauses).
To compare against baseline behavior, set `--non-adj-mode baseline`.
Use `--max-scenario-seconds 20` to fail fast on synthetic timeouts (best-effort).

To focus on dense multi-clause scenarios:

```bash
uv run python benchmarks/gfql/chain_vs_samepath.py \
  --graph-filter medium_dense,large_dense \
  --scenario-filter nonadj_multi \
  --runs 5 --warmup 1
```

Use `--seed` to make synthetic graph generation repeatable across runs.

To toggle non-adjacent WHERE experiments on synthetic scenarios:

```bash
uv run python benchmarks/gfql/chain_vs_samepath.py \
  --non-adj-mode value_prefilter \
  --non-adj-value-card-max 500 \
  --non-adj-order selectivity \
  --non-adj-bounds \
  --runs 7 --warmup 1
```

## Real-data GFQL

Run GFQL chain scenarios on demo datasets plus WHERE scenarios (df_executor), with separate sections and a per-section score.

```bash
uv run python benchmarks/gfql/realdata_benchmarks.py --runs 7 --warmup 1 --output /tmp/realdata-gfql.md
```

To force baseline WHERE behavior for comparisons:

```bash
uv run python benchmarks/gfql/realdata_benchmarks.py \
  --non-adj-mode baseline \
  --runs 7 --warmup 1 --output /tmp/realdata-baseline.md
```

To test categorical domains for redteam:

```bash
uv run python benchmarks/gfql/realdata_benchmarks.py --datasets redteam50k --redteam-domain-categorical --runs 9 --warmup 2
```

To experiment with non-adjacent WHERE modes:

```bash
uv run python benchmarks/gfql/realdata_benchmarks.py \
  --datasets redteam50k \
  --non-adj-mode value_prefilter \
  --non-adj-value-card-max 500 \
  --non-adj-order selectivity \
  --non-adj-bounds \
  --runs 7 --warmup 1
```

Auto mode (value for low NDV, domain semijoin for the rest):

```bash
GRAPHISTRY_NON_ADJ_WHERE_DOMAIN_SEMIJOIN_AUTO=1 \
uv run python benchmarks/gfql/realdata_benchmarks.py \
  --datasets redteam50k,transactions \
  --non-adj-mode auto \
  --non-adj-value-ops "==,!=" \
  --non-adj-value-card-max 10 \
  --runs 3 --warmup 1 --opt-max-call-ms 0
```

To experiment with aggregated inequality pruning for 2-hop non-adj clauses:

```bash
GRAPHISTRY_NON_ADJ_WHERE_INEQ_AGG=1 \
uv run python benchmarks/gfql/realdata_benchmarks.py --datasets redteam50k --runs 3 --warmup 1
```

Auto mode defaults to `==,!=` with a value-cardinality cap of 300 when no explicit value ops/card max are provided.

To add NDV probe columns (high/low cardinality) and extra WHERE scenarios:

```bash
uv run python benchmarks/gfql/realdata_benchmarks.py \
  --datasets redteam50k,transactions \
  --ndv-probes --ndv-probe-buckets 3 --ndv-log \
  --runs 3 --warmup 1
```

To enable OpenTelemetry spans for df_executor:

```bash
GRAPHISTRY_OTEL=1 \
GRAPHISTRY_OTEL_DETAIL=1 \
uv run --with opentelemetry-api --with opentelemetry-sdk \
  python benchmarks/gfql/realdata_benchmarks.py --datasets redteam50k --runs 3 --warmup 1
```

To export spans to OTLP (optional):

```bash
GRAPHISTRY_OTEL=1 \
GRAPHISTRY_OTEL_EXPORTER=otlp \
OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318 \
uv run --with opentelemetry-api --with opentelemetry-sdk --with opentelemetry-exporter-otlp \
  python benchmarks/gfql/realdata_benchmarks.py --datasets redteam50k --runs 3 --warmup 1
```

To limit datasets:

```bash
uv run python benchmarks/gfql/realdata_benchmarks.py --datasets redteam50k,transactions --runs 7 --warmup 1
```

To focus on a subset of scenarios:

```bash
uv run python benchmarks/gfql/realdata_benchmarks.py \
  --datasets transactions,redteam50k \
  --skip-chain --where-filter ndv_ \
  --ndv-probes --ndv-probe-buckets 3 --ndv-log \
  --runs 3 --warmup 1 --max-scenario-seconds 5 --opt-max-call-ms 0
```

Available datasets: `redteam50k`, `transactions`, `facebook_combined`, `honeypot`, `twitter_demo`, `lesmiserables`, `twitter_congress`, `all`.

## Optional Kuzu comparisons

If the `kuzu` Python package is installed, you can run optional Kuzu comparisons (currently redteam-only):

```bash
uv run python benchmarks/gfql/realdata_benchmarks.py \
  --datasets redteam50k \
  --kuzu --kuzu-db-root /tmp/kuzu_bench \
  --runs 3 --warmup 1
```

Use `--kuzu-rebuild` to recreate the Kuzu database from CSVs when needed.

## Graph-benchmark q1-q9 and cross-DB competitor runners

The q1–q9 (prrao87/graph-benchmark) replay, the Pokec runners, and the
cross-database competitor harnesses (Kuzu / Memgraph / Neo4j) have moved to the
private **pyg-bench** repo under `benchmarks/graphbench/`, which is the home for
perf-benchmark orchestration. Public pygraphistry keeps library optimizations
and their correctness tests; the campaign benchmark runners live in pyg-bench.

## WHERE opt matrix (comparative)

Run a focused matrix of WHERE scenarios across opt profiles (value mode, domain semijoin, auto, edge semijoin, etc).
Outputs are grouped by profile + scenario group, with defaults targeting dense multi-clause and real-data stress cases.

```bash
uv run python benchmarks/gfql/where_opt_matrix.py --runs 3 --warmup 1
```

To target only dense multi-clause synthetic cases:

```bash
uv run python benchmarks/gfql/where_opt_matrix.py \
  --groups synthetic_multi_clause \
  --profiles baseline,auto,vector \
  --runs 5 --warmup 1
```

## GFQL filter + PageRank CPU vs GPU

The benchmark runs one GFQL call on a graph already in memory. The first
filter keeps edges touching high-degree nodes. Undirected PageRank scores
the resulting graph. The final block uses `WITH percentileCont` to
compute the cutoff from one score per node before matching edges. It keeps
edges touching nodes at or above the cutoff, including ties.

The CPU uses pandas and GraphBLAS with damping 0.85. The GPU uses cuDF
and cuGraph with alpha 0.85, up to 100 iterations and tolerance 1e-6. The
`single-gfql-percentile-cont` profile reports the total time for the call.
The examples print results to the terminal.

For CPU runs, install the GraphBLAS extra from the repository root with
`python -m pip install -e '.[graphblas]'`. GPU runs require cuDF, cuGraph
and CuPy. For `--engine both`, use one environment with all these packages.

```bash
python benchmarks/gfql/filter_pagerank/filter_pagerank_pipeline_cpu_gpu.py \
  --dataset twitter \
  --engine both \
  --degree-quantile 0.99 \
  --pagerank-quantile 0.99 \
  --warmup 1 --runs 3
```

DGX-sized GPlus example:

```bash
# GPU
python benchmarks/gfql/filter_pagerank/filter_pagerank_pipeline_cpu_gpu.py \
  --dataset gplus \
  --engine cudf \
  --degree-quantile 0.995 \
  --pagerank-quantile 0.9995 \
  --warmup 1 --runs 2

# CPU
python benchmarks/gfql/filter_pagerank/filter_pagerank_pipeline_cpu_gpu.py \
  --dataset gplus \
  --engine pandas \
  --degree-quantile 0.995 \
  --pagerank-quantile 0.9995 \
  --warmup 1 --runs 1
```

The [notebook walkthrough](../../demos/gfql/benchmark_filter_pagerank_cpu_gpu.ipynb)
plots saved benchmark results for Twitter and GPlus.

[Historical PageRank measurements](RESULTS.md#historical-pagerank-measurements) cover earlier runs with different final graphs.

## Cached load/prep CPU vs GPU

Benchmark cached SNAP ingest/prep separately from the warm GFQL -> PageRank -> GFQL pipeline.
This measures only local cached file -> in-memory graph preparation:
- edge-list read (`pandas.read_csv` / `cudf.read_csv`)
- node materialization (degree table + seed flag)
- Graphistry bind (`nodes(...).edges(...)`)

```bash
uv run python benchmarks/gfql/filter_pagerank/load_prepare_cpu_gpu.py \
  --dataset gplus \
  --engine both \
  --degree-quantile 0.995 \
  --warmup 2 --runs 5
```

Selected DGX cached-load results:
- Twitter (`degree_q=0.99`):
  - CPU prepare: `0.2756s`
  - GPU prepare: `0.1013s`
  - total speedup: `2.72x`
  - stage medians: read `0.2156s` vs `0.0862s`, node prep `0.0620s` vs `0.0148s`, bind ~`0.0001s` on both
- GPlus (`degree_q=0.995`):
  - CPU prepare: `8.7160s`
  - GPU prepare: `3.9323s`
  - total speedup: `2.22x`
  - stage medians: read `6.9096s` vs `3.0395s`, node prep `1.8097s` vs `0.8613s`, bind ~`0.0001s` on both
- Raw outputs: `plans/gfql-gpu-pagerank-benchmark/results/twitter_load_prepare_infer.json`, `plans/gfql-gpu-pagerank-benchmark/results/gplus_load_prepare_infer.json`

Optimization note:
- An explicit integer-dtype probe was not adopted. It was slightly slower on Twitter and overflowed on GPlus in pandas, so the benchmark keeps parser inference for now.

## Neo4j exploratory comparison

Tracked manual benchmark script for the Neo4j + GDS analog:

```bash
uv run --no-project --with neo4j \
  python benchmarks/gfql/filter_pagerank/filter_pagerank_pipeline_neo4j.py \
  --dataset twitter \
  --degree-quantile 0.99 \
  --pagerank-quantile 0.99 \
  --warmup 1 --runs 3
```

Notes:
- Manual/DGX-only benchmark: requires local Docker access plus the `neo4j` Python driver.
- Defaults to Neo4j Community `2026.02.2` with GDS, `16G` heap, `16G` pagecache, and `32G` transaction memory.
- Reuses raw DB/import scratch space under `plans/gfql-gpu-pagerank-benchmark/neo4j/`.

See the [historical PageRank measurements](RESULTS.md#historical-pagerank-measurements) for the Neo4j comparison.

## GFQL physical-index harnesses (`index_*.py`)

Catalog for the seeded-traversal adjacency-index work (PR #1658; see
`docs/source/gfql/index_adjacency.rst` for the user guide + published numbers):

- `index_smoke.py` / `index_ddl_smoke.py` — correctness smokes: differential
  parity (index path == scan path) and DDL/wire/`index_policy`/`gfql_explain`
  round-trips. Container-runnable MIRRORS of the canonical pytest suite
  (`graphistry/tests/compute/gfql/index/test_index.py`).
- `index_perf.py` — microbenchmark: seeded 1-hop/2-hop index-vs-scan across
  engines and frontier sizes; the cost-gate calibration numbers come from here.
- `index_takeover_bench.py` + `index_vs_kuzu_prepared.py` — **canonical
  competitor pair** behind the published "9–36x vs Kuzu" seeded-traversal
  claims: guarded timings (path-taken assertions + result==scan oracle),
  prepared-statement fairness on the Kuzu side.
- `index_vs_dbs.py` — broader 3-way sweep (GFQL / Kuzu / Neo4j) over the same
  seeded shapes; superset of the pair above, heavier setup (dockerized Neo4j).
- `index_bulk_olap_bench.py` — bulk group-by/degree OLAP shapes across the 4
  engines (answers "does the index help bulk scans?" — it does not; scans win).
- `index_largegraph_bench.py` — scale probe on large real graphs
  (flat-in-N behavior of the seeded path up to ~80M edges).

Methodology for all: warm medians, one engine per process for large runs,
NO-CHEATING guards (a timing is void unless the intended path was taken AND
the result matches the scan oracle). Run on an idle box; GPU rows need
`--gpus all` and RAPIDS.

## Contributor before-and-after recipe

A GFQL change that can affect performance or memory needs a before and after in its pull request: on the case you changed, and on two paths you did not change, so a gain in one place is not a regression in another. You need only this folder; the full benchmark suite lives outside the repository and maintainers run it for you.

1. Pick the script that exercises the code you changed (each takes `--runs` and `--output`; `--help` lists the rest):

   | You changed | Script |
   |---|---|
   | hop or traversal | `hop_microbench.py`, `hop_frontier_sweep.py` |
   | the Cypher row pipeline (`RETURN`, `WITH`, expressions) | `cypher_row_pipeline.py` |
   | chain or same-path `WHERE` | `chain_vs_samepath.py` |
   | the pandas or Polars engine | `pandas_vs_polars.py` |

2. Run it on `develop` and on your branch, on the same machine, with the same flags, and keep the written tables:

   ```bash
   git switch develop && python benchmarks/gfql/cypher_row_pipeline.py --runs 5 --output /tmp/before.md
   git switch my-branch && python benchmarks/gfql/cypher_row_pipeline.py --runs 5 --output /tmp/after.md
   ```

3. Do the same for two scripts or scenarios you did not touch: the regular path (the common case before your change existed) and an inactive path (a case where your new code is not supposed to run). A real change moves the first and leaves the other two within run-to-run noise.
4. Paste into the pull request's Benchmark section: the command, the machine (CPU or GPU model), and one table per path with `before`, `after` and the ratio. Run each side at least three times and state the spread; a difference smaller than the spread is not a result.
5. If the change helps one engine and you cannot run the others (no GPU), say so; maintainers cover them.
