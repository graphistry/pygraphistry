Betweenness centrality benchmark
================================

Betweenness centrality highlights nodes that connect otherwise distant parts of
a network. Use it to explore bridges, bottlenecks, and routes for investigation.
This benchmark compares the full workflow: graph preparation, score computation,
and attaching scores to the node table.

Benchmark results
-----------------

The benchmark arms and measurements are pending. They will use the same graph,
edge direction, normalization, and sampled source nodes where applicable. Each
result will include runtime, peak memory, score agreement with the reference
backend, and rank overlap. GPlus measurements are pending planner approval and
separate CPU and GPU runs.

Choosing an algorithm and backend
---------------------------------

Exact betweenness can take a long time on large graphs. Sampled betweenness
estimates scores from selected source nodes. Increasing the sample size can
improve the estimate while increasing runtime. Compare backends with the same
graph, direction, normalization, and source nodes so the timing and score
quality remain comparable.

Graphistry computes betweenness on CPU or GPU and attaches each score to the
graph's node table. The backend determines where computation runs; the dataframe
engine controls graph preparation and result attachment.

This page is the current GFQL benchmark starting point. The earlier
:doc:`PageRank comparison <benchmark_filter_pagerank>` remains available as a
linked case study with its published measurements.

Provenance
----------

Measurements are pending. This section will record each benchmark run and its
runtime environment after the CPU and GPU arms are complete.
