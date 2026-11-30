:orphan:

Fast CPU and GPU backends for Twitter PageRank
==============================================

This companion page compares the same three-stage Twitter query across CPU
and GPU backends. The existing :doc:`case study <benchmark_filter_pagerank>`
retains its published measurements and GPlus comparison.

Pipeline timings
----------------

The latest measured run selects the same nodes on CPU and GPU. The table
compares Polars backends with cuDF + cuGraph. The original case study keeps
the earlier published CPU baseline and Neo4j + GDS result.

.. list-table:: Twitter filter, PageRank, filter pipeline
   :header-rows: 1
   :widths: 14 14 14 13 13 13 13 14

   * - Neo4j + GDS
     - Earlier CPU (pandas + igraph)
     - pandas + GraphBLAS
     - pandas + SciPy
     - Polars + igraph
     - Polars + GraphBLAS
     - Polars + SciPy
     - cuDF + cuGraph
   * - :bench:`pagerank.twitter.neo4j_gds`
     - :bench:`pagerank.twitter.gfql_cpu`
     - :bench:`pagerank.twitter.gfql_pandas_graphblas`
     - :bench:`pagerank.twitter.gfql_pandas_scipy`
     - :bench:`pagerank.twitter.gfql_polars_igraph`
     - :bench:`pagerank.twitter.gfql_polars_graphblas`
     - :bench:`pagerank.twitter.gfql_polars_scipy`
     - :bench:`pagerank.twitter.gfql_cudf_cugraph`

The earlier CPU column uses pandas + igraph. The new CPU columns compare
pandas and Polars with GraphBLAS, SciPy, and igraph backends.

The fixed cuGraph result selects the same nodes as CPU GraphBLAS, with
Jaccard :bench-diag:`pagerank.twitter.gfql_cudf_cugraph_jaccard`.

Use the solver ``backend`` to choose the algorithm implementation. Keep it
separate from ``engine``, which chooses the dataframe implementation:

.. code-block:: python

   cpu = g.gfql(query, engine="polars")
   gpu = g.gfql(query, engine="cudf")

The query selects a backend in the algorithm call:

.. code-block:: cypher

   CALL graphistry.pagerank.write({backend: 'graphblas'})
   CALL graphistry.pagerank.write({backend: 'scipy'})
   CALL graphistry.pagerank.write({backend: 'cugraph'})

CSR handoff and hardware
------------------------

The reused-CSR PageRank solve times are
:bench:`pagerank.twitter.csr_graphblas`,
:bench:`pagerank.twitter.csr_scipy`, and
:bench:`pagerank.twitter.csr_icebug_networkit`. The GFQL Arrow-to-CSR handoff
takes :bench:`pagerank.twitter.csr_arrow_handoff`.

DGX Spark uses coherent unified memory with a specified bandwidth of
273 GB/s. CPU sparse kernels can keep small PageRank workloads close to GPU
times when graph construction and data transfer take a meaningful share of
the pipeline.

.. _pagerank-fast-cpu-provenance:

Measurement details
-------------------

The timings use the Twitter graph and the same filter, PageRank, filter
pipeline. See the original case study for its workload and profile limits.
NVIDIA lists the DGX Spark unified-memory specifications on its
`product page <https://www.nvidia.com/en-us/products/workstations/dgx-spark/>`_.
