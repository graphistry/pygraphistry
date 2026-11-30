:orphan:

CPU and GPU PageRank backends
=============================

This page compares six GFQL pipelines for filtering the SNAP Twitter graph,
running PageRank, and filtering the scores. The existing
:doc:`case study <benchmark_filter_pagerank>` retains its published Twitter
measurements and GPlus comparison.

Measured pipeline times
-----------------------

Each cell is the median of three timed runs after one warmup. The six backends
used the same query, graph, and filters. Their procedure calls and solver
settings appear in the table. Every result selected the same published set.

.. list-table:: Twitter filter, PageRank, filter pipeline
   :header-rows: 1
   :widths: 35 45 20

   * - Backend and dataframe engine
     - PageRank call
     - Median whole-query time
   * - SciPy with pandas
     - ``backend='scipy'``, ``directed=false``, damping 0.85, ``max_iter=100``, ``tol=1e-6``
     - :bench:`pagerank.twitter.gfql_pandas_scipy`
   * - GraphBLAS with pandas
     - ``backend='graphblas'``, ``directed=false``, damping 0.85, ``max_iter=100``, ``tol=1e-6``
     - :bench:`pagerank.twitter.gfql_pandas_graphblas`
   * - GraphBLAS with Polars int64
     - ``backend='graphblas'``, ``directed=false``, damping 0.85, ``max_iter=100``, ``tol=1e-6``
     - :bench:`pagerank.twitter.gfql_polars_graphblas`
   * - SciPy with Polars int64
     - ``backend='scipy'``, ``directed=false``, damping 0.85, ``max_iter=100``, ``tol=1e-6``
     - :bench:`pagerank.twitter.gfql_polars_scipy`
   * - igraph with Polars int64
     - ``graphistry.igraph.pagerank.write``, ``directed=false``, damping 0.85, other solver defaults
     - :bench:`pagerank.twitter.gfql_polars_igraph`
   * - cuGraph with cuDF
     - ``backend='cugraph'``, ``directed=false``, damping 0.85, ``max_iter=100``, ``tol=1e-6``
     - :bench:`pagerank.twitter.gfql_cudf_cugraph`

These measurements describe this workload. Three samples and overlapping
ranges do not support close rankings. The pandas SciPy and GraphBLAS order also
changed between source revisions. NetworKit ran slower than pandas + igraph
and Polars + igraph in the matching input engines.

The solver backend and dataframe engine are separate choices. The engine
controls the dataframe implementation. The ``backend`` argument selects the
PageRank implementation:

.. code-block:: python

   cpu_polars = g.gfql(query, engine="polars")
   gpu = g.gfql(query, engine="cudf")

The following calls show the procedure options used by the SciPy, GraphBLAS,
and cuGraph rows:

.. code-block:: cypher

   CALL graphistry.pagerank.write({backend: 'graphblas', directed: false, damping: 0.85, max_iter: 100, tol: 1e-6})
   CALL graphistry.pagerank.write({backend: 'scipy', directed: false, damping: 0.85, max_iter: 100, tol: 1e-6})
   CALL graphistry.pagerank.write({backend: 'cugraph', directed: false, damping: 0.85, max_iter: 100, tol: 1e-6})

The igraph rows use ``graphistry.igraph.pagerank.write`` with ``directed=false``
and damping 0.85. Other solver options use the igraph procedure defaults.

Measurement contract
--------------------

All rows use int64 node IDs and undirected PageRank. The filters keep nodes
above the 99th-percentile degree and PageRank score. Each backend counts
repeated edges the same way and selected the same nodes. cuGraph sends each
undirected edge in both directions when it builds the PageRank graph.
The Polars arms used Polars 1.35.2. Graphistry's optional Polars dependency is
currently declared as ``polars>=1.29``; these measurements do not cover Polars
2.x.

The timings include the full GFQL pipeline, not just the solver. Test your own
graph before choosing a backend.

.. _pagerank-fast-cpu-provenance:

Provenance
----------

Every timing is printed from the benchmark data table. The provenance block
names the measurement and runtime.

.. bench-provenance:: twitter-pagerank-v5-beb96b9-20261130
   :fields: measured_at,host,reps,runtime,dataset,pygraphistry_commit,pyg_bench_commit,artifact,row_validation
