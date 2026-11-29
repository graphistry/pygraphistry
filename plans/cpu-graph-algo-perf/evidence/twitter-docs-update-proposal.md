# Twitter PageRank companion page proposal

1. Create `benchmark_filter_pagerank_fast_cpu.rst` as an unlisted companion page; mark it `:orphan:` and verify the Sphinx build emits no warnings.
2. Keep `benchmark_filter_pagerank.rst` live with every published value unchanged; add only a concise link to the companion page.
3. Keep all existing JSON cells and SVGs, including Twitter Neo4j + GDS `11.72 s`, Twitter CPU `2.62 s`, and every GPlus row; add a separate dated Twitter SVG.
4. Add new run cells only through pyg-bench: `pagerank.twitter.gfql_polars_graphblas`, `pagerank.twitter.gfql_polars_scipy`, `pagerank.twitter.gfql_cudf_cugraph`, `pagerank.twitter.gfql_polars_igraph`, `pagerank.twitter.gfql_pandas_graphblas`, `pagerank.twitter.gfql_pandas_scipy`, `pagerank.twitter.gfql_cudf_cugraph_jaccard`, `pagerank.twitter.csr_graphblas`, `pagerank.twitter.csr_scipy`, `pagerank.twitter.csr_icebug_networkit`, and `pagerank.twitter.csr_arrow_handoff`.
5. Record the new run as `filter-pagerank-twitter-arc1-c909c38b` with source, host, dataset, repetitions, runtime, and profile metadata.
6. Show the final-v2 Twitter pipeline medians: Polars + GraphBLAS `0.297 s`, Polars + SciPy `0.304 s`, cuDF + cuGraph `0.302 s`, Polars + igraph `0.550 s`, and pandas `0.675–0.682 s`.
7. State that the fixed GPU result selects the same nodes as CPU, with Jaccard `1.000`; retain the earlier `2.62 s` CPU result as a dated baseline. Render the new pipeline SVG through `gfql_bench_charts.py` from those cells.
8. Include explicit `CALL graphistry.pagerank.write({backend: 'graphblas' | 'scipy' | 'cugraph'})` examples and keep `engine` separate from solver `backend`.
9. Compare the community CSR layer: GraphBLAS `42.8 ms`, SciPy `57.7 ms`, and icebug `46.9 ms` plus `0.15 ms` Arrow handoff; explain the GB10's shared 273 GB/s memory bus briefly.
10. Keep the main navigation unchanged until the later Betweenness case study is complete; do not publish unsupported numbers or replace any existing value.

## Proposed reader-facing copy

The companion article will show the same three-stage Twitter query with explicit PageRank backends. The latest measured runs select the same nodes on CPU and GPU. A separate table will show the CSR handoff and solver timings. NVIDIA specifies coherent unified memory and 273 GB/s memory bandwidth for DGX Spark. The existing case study will retain its published measurements and link to this companion article.

The new timings and CSR figures must enter the docs through the benchmark publisher. The cited local receipts are preparation evidence; they are not published cells.
