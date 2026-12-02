GFQL: The Dataframe-Native Graph Query Language
===============================================

GFQL is a graph query language that runs directly on Python dataframes. It
needs no graph database. The same query runs on pandas, Polars, cuDF (GPU), or
Polars-GPU, and on a remote Graphistry server. Install it with
``pip install graphistry``. With ``engine='polars'``, GFQL runs vectorized dataframe operations in Rust on CPU.
Use ``engine='polars-gpu'`` for GPU acceleration.

GFQL accepts two syntaxes. The Python chain syntax composes ``n()`` and ``e()``
steps. The Cypher syntax, ``g.gfql("MATCH (a)-[e]->(b) ...")``, covers a
bounded subset of Cypher, the graph query language popularized by Neo4j. Both
compile to vectorized dataframe operations, so one machine handles graphs of
100M+ edges in interactive time. See the comparisons with
:doc:`Neo4j + GDS <benchmark_filter_pagerank>` and
:doc:`Apache Spark GraphFrames <benchmark_graphframes>`.

Where to start
--------------

- **New to GFQL**: :doc:`about` (10 minutes), :doc:`overview`, then the
  :doc:`betweenness benchmark <benchmark_betweenness>`.
- **Coming from Cypher**: :doc:`cypher` and :doc:`quick`, then
  :doc:`spec/cypher_mapping`.
- **Need speed**: :doc:`engines` picks the engine. ``engine='polars'`` is the
  one-keyword CPU speedup; :doc:`performance` covers GPU and remote GPU.
- **Start from known nodes**: :doc:`indexing` makes
  lookups from known nodes cost O(degree) instead of O(E).
- **Contributing**: :doc:`/CONTRIBUTING` covers public contributions,
  licensing, and our testing and research collaboration approach.

.. toctree::
   :maxdepth: 1
   :caption: Start Here

   about
   overview
   Betweenness Centrality Benchmark <benchmark_betweenness>
   Speedup Case Study <benchmark_filter_pagerank>

.. toctree::
   :maxdepth: 1
   :caption: Guides

   Performance and Benchmarks <perf/index>
   Language Reference <reference/index>

.. toctree::
   :maxdepth: 2
   :caption: Developer Resources

   spec/index
   validation/index
