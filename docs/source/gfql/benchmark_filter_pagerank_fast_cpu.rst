:orphan:

CPU and GPU PageRank backends
=============================

This companion page describes CPU and GPU PageRank backends. The existing
:doc:`case study <benchmark_filter_pagerank>` retains its published Twitter
measurements and GPlus comparison.

Pipeline timings
----------------

The table shows the published Neo4j + GDS and pandas + igraph baselines.
The original case study includes the GPlus results.

.. list-table:: Twitter filter, PageRank, filter pipeline
   :header-rows: 1
   :widths: 50 50

   * - Neo4j + GDS
     - Earlier CPU (pandas + igraph)
   * - :bench:`pagerank.twitter.neo4j_gds`
     - :bench:`pagerank.twitter.gfql_cpu`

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

.. _pagerank-fast-cpu-provenance:

Measurement details
-------------------

The examples use the same filter, PageRank, filter pipeline as the original
case study. See that page for the benchmark workload and profile limits.
NVIDIA lists the DGX Spark unified-memory specifications on its
`product page <https://www.nvidia.com/en-us/products/workstations/dgx-spark/>`_.
