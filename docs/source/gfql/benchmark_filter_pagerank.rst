Speedup Case Study: Cypher + PageRank, GFQL vs Neo4j + GDS
===========================================================

.. image:: _static/gfql-mascot.png
   :alt: GFQL mascot
   :width: 160px
   :align: right

Find influential accounts by filtering a graph, running PageRank, and filtering
again. On GPlus, GFQL ran this pipeline in :bench:`pagerank.gplus.gfql_cpu`
with GraphBLAS on CPU and :bench:`pagerank.gplus.gfql_gpu` with cuGraph on GPU.
Both selected the same 56,725 accounts.

.. list-table::
   :header-rows: 1
   :widths: 26 18 18 18 20

   * -
     - Neo4j + GDS (earlier runs)
     - GFQL CPU (GraphBLAS)
     - GFQL GPU (cuGraph)
     - GFQL CPU time / GPU time
   * - **Twitter** (81,306 nodes / 2.4M edges)
     - :bench:`pagerank.twitter.neo4j_gds`
     - :bench:`pagerank.twitter.gfql_cpu`
     - :bench:`pagerank.twitter.gfql_gpu`
     - :bench:`pagerank.twitter.gfql_gpu_vs_gfql_cpu`
   * - **GPlus** (107,614 nodes / 30M edges)
     - :bench:`pagerank.gplus.neo4j_gds`
     - :bench:`pagerank.gplus.gfql_cpu`
     - :bench:`pagerank.gplus.gfql_gpu`
     - :bench:`pagerank.gplus.gfql_gpu_vs_gfql_cpu`

.. image:: _static/filter_pagerank/twitter_pipeline.svg
   :alt: Twitter warm pipeline time: Neo4j + GDS 11.72 s, GFQL Cypher CPU 2.00 s, GFQL Cypher GPU 0.29 s

.. image:: _static/filter_pagerank/gplus_pipeline.svg
   :alt: GPlus warm pipeline time: Neo4j + GDS 354.47 s, GFQL Cypher CPU 34.47 s, GFQL Cypher GPU 2.72 s

Twitter CPU pipeline by release
-------------------------------

On December 31, 2026, we measured the same query pipeline on the SNAP Twitter
graph with two PyGraphistry releases. The graph contained 81,306 nodes and
2,420,766 edges. Each column reports the median elapsed time for that release
in the indicated run order.

.. list-table:: Warm CPU pipeline time on DGX Spark
   :header-rows: 1

   * - Run order
     - PyGraphistry 0.63.3
     - PyGraphistry 0.63.4
   * - 0.63.3 first, then 0.63.4
     - :bench-diag:`pagerank.twitter.gfql_cpu_0633_ab`
     - :bench-diag:`pagerank.twitter.gfql_cpu_0634_ab`
   * - 0.63.4 first, then 0.63.3
     - :bench-diag:`pagerank.twitter.gfql_cpu_0633_ba`
     - :bench-diag:`pagerank.twitter.gfql_cpu_0634_ba`

Each run used a fresh process with access to 20 logical CPUs, pandas 3.0.6
with object IDs and GraphBLAS 2026.11.0. We excluded two initial correctness
probes. Each table entry summarizes five timed trials after two warmups.
Timing began with the degree filter and included undirected PageRank,
calculation of the 99th percentile score and the final neighborhood filter.
Graph preparation took place before timing.

The final saved results matched exactly across both releases and run orders.
All 44,273 PageRank scores agreed. The 443 nodes at or above the cutoff
and their neighbors yielded the same 43,065 final node IDs.

.. image:: _static/filter_pagerank/twitter_cpu_0635.svg
   :alt: Median seconds by version and run order, as listed above.

Host checks were up to 20.153 seconds apart and could miss activity between samples.

The pipeline
------------

Start with a graph ``g`` with node columns ``id`` and ``degree`` and edge
columns ``src`` and ``dst``. For the CPU run, convert string identifiers to
pandas object columns before timing. The first
query selects high-degree accounts and their neighbors, then scores the
subgraph. The second query keeps high-scoring accounts and their neighbors.

Install ``python-graphblas`` for this CPU example.

.. Tested in docs/test_cpu_backend_examples.py with the GraphBLAS dependencies.

.. doc-test: skip

.. code-block:: python

   # Twitter on CPU with pandas and GraphBLAS
   nodes = g._nodes.astype({"id": object})
   edges = g._edges.astype({"src": object, "dst": object})
   g = g.nodes(nodes, "id").edges(edges, "src", "dst")

   degree_cutoff = float(g._nodes["degree"].quantile(0.99))
   scored = g.gfql("""
       GRAPH g1 = GRAPH {
         MATCH (n)-[e]-(m) WHERE n.degree >= $degree_cutoff
       }
       GRAPH {
         USE g1
         CALL graphistry.graphblas.pagerank.write({
           directed: false, params: {damping: 0.85}
         })
       }
   """, params={"degree_cutoff": degree_cutoff}, engine="pandas")

   score_cutoff = float(scored._nodes["pagerank"].quantile(0.99))
   result = scored.gfql("""
       GRAPH { MATCH (n)-[e]-(m) WHERE n.pagerank >= $score_cutoff }
   """, params={"score_cutoff": score_cutoff}, engine="pandas")

For the GPU, skip the pandas conversion, use a cuDF graph, set ``engine="cudf"`` on both calls, and
replace the PageRank call with the following cuGraph equivalent.

.. code-block:: text

   CALL graphistry.cugraph.pagerank.write({
     directed: false, params: {alpha: 0.85, max_iter: 100, tol: 1.0e-6}
   })

On GPlus, use 0.995 for the degree quantile and 0.9995 for the PageRank
quantile. Both filters include ties at the cutoff.

.. _neo4j-analog:

Neo4j + GDS analog
------------------

The Neo4j version writes marker properties at each stage and projects a
separate in-memory graph for GDS:

.. code-block:: text

   // 1. Mark seed nodes by degree
   MATCH (n:Node)
   SET n.seed = n.degree >= $cutoff;

   // 2. Expand one hop from seeds
   UNWIND $seed_ids AS sid
   MATCH (s:Node) WHERE id(s) = sid
   MATCH (s)-[r:LINK]-(target:Node)
   SET target.in_subgraph = true, r.in_subgraph = true;

   // 3. Project subgraph and run PageRank
   CALL gds.graph.project.cypher(
     'subgraph',
     'MATCH (n:Node) WHERE n.in_subgraph RETURN id(n) AS id',
     'MATCH (a)-[r:LINK]->(b) WHERE r.in_subgraph
      RETURN id(a) AS source, id(b) AS target
      UNION ALL
      MATCH (a)-[r:LINK]->(b) WHERE r.in_subgraph
      RETURN id(b) AS source, id(a) AS target'
   );
   CALL gds.pageRank.write('subgraph', {writeProperty: 'pagerank'});

   // 4. Keep high-PageRank core + one hop
   MATCH (n:Node) WHERE n.pagerank >= $cutoff
   SET n.core = true;
   UNWIND $core_ids AS cid
   MATCH (c:Node) WHERE id(c) = cid
   MATCH (c)-[r:LINK]-(target:Node)
   SET target.final = true, r.final = true;

.. _pagerank-method:

How we measured
---------------

- **Workload**: one pipeline (filter, PageRank, filter) on two SNAP graphs.
- **GFQL** at `595501604 <https://github.com/graphistry/pygraphistry/commit/59550160415946555a1354a5ad75d0c9bd9291a7>`_
  on NVIDIA GB10. We report the median of five runs after
  two warmups. We calculate speedups from the unrounded medians.
  Timing starts with the first filter and includes PageRank,
  the score cutoff and the final filter. We prepared the graph in memory
  before timing, using object strings for CPU identifiers.
- **Results** on both devices included the same 43,065 accounts on Twitter
  and 56,725 on GPlus.
- **Neo4j + GDS** times come from earlier runs that included server round
  trips, marker writes and graph projection. The Twitter measurement was
  taken on July 28, 2026 and reused in the September 4 comparison.

- **Scope**: for the four-engine CPU/GPU comparison and engine choice, see
  :doc:`engines`. For queries from known nodes, see :ref:`gfql-adjacency-index`. For the
  Spark GraphFrames comparison, see :doc:`benchmark_graphframes`.

.. _pagerank-provenance:

.. raw:: html

   <details><summary>Benchmark details</summary>

.. bench-provenance:: filter-pagerank-0631-20261229 filter-pagerank-059-20260904 filter-pagerank-gplus-locked-20260830 cpu-0633-20261231 cpu-0634-20261231
   :fields: measured_at,host
   :disclosures:

.. raw:: html

   </details>
