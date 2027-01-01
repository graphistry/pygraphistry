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

Benchmark the single-call GFQL filter -> local Cypher `CALL ... .write()` PageRank -> filter pipeline on large SNAP social graphs, comparing `pandas+graphblas` against `cudf+cugraph`.
The graph is loaded once, then the whole pipeline runs as one `g.gfql(...)` call on the resident graph: a degree filter (`GRAPH g1`), undirected PageRank (`GRAPH g2`; `damping 0.85` on CPU, `alpha 0.85`, `max_iter 100`, `tol 1e-6` on GPU), and `GRAPH { USE g2 MATCH (n)-[e]-(m) WHERE n.pagerank >= nodeQuantile(n.pagerank, $pagerank_quantile) }` with a dynamic percentile cutoff.
New outputs carry `profile: single-gfql-node-quantile`; the numbers below are from the earlier staged profile that timed separate search/enrich and filter calls.

```bash
uv run python benchmarks/gfql/filter_pagerank/filter_pagerank_pipeline_cpu_gpu.py \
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
  --warmup 1 --runs 2 \
  --output-json plans/gfql-gpu-pagerank-benchmark/results/gplus_gpu_q995_pr9995.json

# CPU
python benchmarks/gfql/filter_pagerank/filter_pagerank_pipeline_cpu_gpu.py \
  --dataset gplus \
  --engine pandas \
  --degree-quantile 0.995 \
  --pagerank-quantile 0.9995 \
  --warmup 1 --runs 1 \
  --output-json plans/gfql-gpu-pagerank-benchmark/results/gplus_cpu_q995_pr9995.json
```

Selected DGX result (`gplus`, `degree_q=0.995`, `pagerank_q=0.9995`):
- Warm CPU pipeline: `83.61s`
- Warm GPU pipeline: `3.41s`
- Warm speedup: `17.53x`
- This rerun now measures the smoother local Cypher `GRAPH { MATCH ... }` search stages around local Cypher `CALL graphistry.{igraph,cugraph}.pagerank.write()`.
- Stage medians:
  - Search 1 via local Cypher `GRAPH { }`: `57.3711s` CPU vs `2.5435s` GPU (`21.18x`)
  - PageRank via local Cypher write: `22.1346s` CPU vs `0.4668s` GPU (`46.28x`)
  - Search 2 via local Cypher `GRAPH { }`: `10.48s` CPU vs `0.5696s` GPU (`20.28x`)
- Graph sizes:
  - Full graph: `107,614` nodes / `30,494,866` edges on both engines
  - After search 1 via local Cypher `GRAPH { }`: `73,010` nodes / `11,755,106` edges on both engines
  - Final graph after PageRank cutoff + search 2 via local Cypher `GRAPH { }`:
    - CPU (`igraph`): `41,147` nodes / `1,341,817` edges
    - GPU (`cugraph`): `42,002` nodes / `1,278,572` edges
- Note: the final graph differs modestly because `igraph` and `cugraph` produce slightly different PageRank score distributions, so the top-quantile cutoff lands on a different boundary.
- Raw notes: `plans/gfql-gpu-pagerank-benchmark/results/gplus_q995_pr9995_summary.md`
- Notebook walkthrough: `demos/gfql/benchmark_filter_pagerank_cpu_gpu.ipynb`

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

## DGX configuration

Current measured environment for the selected GPlus run:

- Host: `dgx-spark`
- GPU: `NVIDIA GB10`
- Driver: `580.126.09`
- Container: `graphistry/test-gpu:latest`
- Python: `3.12.12`
- pandas: `2.3.3`
- cudf: `25.12.00`
- cugraph: `25.12.02`
- igraph: `1.0.0`

The benchmark reports both full pipeline timings and split stage timings so we can separate:
- GFQL/dataframe acceleration (`pandas` vs `cudf`)
- graph algorithm acceleration (`igraph` vs `cugraph`)


### Neo4j exploratory comparison

Tracked manual benchmark script for the Neo4j + GDS analog:

```bash
uv run --no-project --with neo4j \
  python benchmarks/gfql/filter_pagerank/filter_pagerank_pipeline_neo4j.py \
  --dataset twitter \
  --degree-quantile 0.99 \
  --pagerank-quantile 0.99 \
  --warmup 1 --runs 3 \
  --output-json plans/gfql-gpu-pagerank-benchmark/results/twitter_neo4j_tracked_q99_pr99.json
```

Notes:
- Manual/DGX-only benchmark: requires local Docker access plus the `neo4j` Python driver.
- Defaults to Neo4j Community `2026.02.2` with GDS, `16G` heap, `16G` pagecache, and `32G` transaction memory.
- Reuses raw DB/import scratch space under `plans/gfql-gpu-pagerank-benchmark/neo4j/`.

Exact Twitter 3-way comparison (`degree_q=0.99`, `pagerank_q=0.99`):
- Graphistry CPU (`pandas + igraph`): `2.36s` warm pipeline
  - stage medians: search1 `0.84s`, pagerank `1.18s`, search2 `0.33s`
- Graphistry GPU (`cudf + cugraph`): `0.25s` warm pipeline
  - stage medians: search1 `0.14s`, pagerank `0.02s`, search2 `0.09s`
- Neo4j (`Neo4j + GDS`): `13.51s` warm pipeline
  - stage medians: filter1 `5.74s`, pagerank `3.20s`, filter2 `3.51s`
- Relative to the exact same Twitter shape, Graphistry CPU is `5.72x` faster than Neo4j and Graphistry GPU is `54.48x` faster.
- Stage 1 shape matches across all three engines: `44,273` nodes / `873,810` edges.
- Final graph drift remains modest because the PageRank backends/cutoff boundaries differ:
  - Graphistry CPU: `42,217` nodes / `618,212` edges
  - Graphistry GPU: `42,372` nodes / `586,116` edges
  - Neo4j: `43,068` nodes / `667,484` edges

Larger GPlus analog (`degree_q=0.995`, `pagerank_q=0.9995`):
- imported and runnable in Neo4j after switching import IDs to `string`
- naive single-transaction seed expansion OOMed at `dbms.memory.transaction.total.max`
- batched seed/core expansion fixed the OOM
- even with batching, the full pipeline exceeded `3m07s` before the main transaction reached `Closing`

So the honest current comparison is:
- Neo4j is workable for the smaller Twitter analog, but already materially slower than both Graphistry CPU and GPU on the exact same shape.
- On the selected GPlus benchmark shape, Neo4j is already dramatically slower than Graphistry CPU (`83.61s`) and Graphistry GPU (`3.41s`) before teardown/cleanup is even done.
- Raw notes: `plans/gfql-gpu-pagerank-benchmark/results/neo4j_summary.md`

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
