Filter, PageRank and filter with GFQL and Neo4j + GDS
=====================================================

.. image:: _static/gfql-mascot.png
   :alt: GFQL mascot
   :width: 160px
   :align: right

How long does it take to find influential accounts and their neighbors?
The pipeline filters by degree, computes PageRank and filters by score.
GFQL starts with the graph in memory. Neo4j + GDS includes server round trips,
marker writes and a new graph projection. The times describe different setups
and do not establish a speedup across systems or machines.

.. list-table:: Pipeline time by dataset and execution mode (2026)
   :header-rows: 1
   :widths: 17 23 30 30

   * - Dataset
     - Neo4j + GDS
     - GFQL CPU · GraphBLAS
     - GFQL GPU · cuGraph
   * - **Twitter**
     - :bench:`pagerank.twitter.neo4j_gds` (Jul 28)
     - :bench-diag:`pagerank.twitter.gfql_cpu_0634_ab`–:bench-diag:`pagerank.twitter.gfql_cpu_0634_ba` on DGX Spark (Dec 31)
     - :bench-diag:`pagerank.twitter.gfql_gpu_0634_ab`–:bench-diag:`pagerank.twitter.gfql_gpu_0634_ba` on NVIDIA L4 (Dec 31)
   * - **GPlus**
     - :bench:`pagerank.gplus.neo4j_gds` (Aug 30)
     - :bench:`pagerank.gplus.gfql_cpu` on DGX Spark (Dec 29)
     - :bench:`pagerank.gplus.gfql_gpu` on GB10 (Dec 29)

**Twitter** has 81,306 nodes and 2,420,766 edges. Each GFQL range spans two
process medians for PyGraphistry 0.63.4. Each process ran five timed trials
after two warmups. The CPU used pandas on 20 logical CPUs and the GPU used
cuDF on a g2-standard-8 instance. These are descriptive observations from
separate sessions. Host checks were up to 20.153 seconds apart on Spark and
22.932 seconds apart on L4, so they could miss activity between samples.

.. image:: _static/filter_pagerank/twitter_pipeline.svg
   :alt: Twitter pipeline times by system and hardware, listed in the table above.

**GPlus** has 107,614 nodes and 30,494,866 edges. Both GFQL modes selected
the same 56,725 accounts on one DGX Spark. The paired CPU time was
:bench:`pagerank.gplus.gfql_gpu_vs_gfql_cpu` the GPU time.

.. image:: _static/filter_pagerank/gplus_pipeline.svg
   :alt: GPlus pipeline times by system and hardware, listed in the table above.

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
- **December 29 paired GFQL measurements** at `595501604 <https://github.com/graphistry/pygraphistry/commit/59550160415946555a1354a5ad75d0c9bd9291a7>`_
  on NVIDIA GB10. We report the median of five runs after
  two warmups. On Twitter the paired CPU and GPU medians were
  :bench:`pagerank.twitter.gfql_cpu` and :bench:`pagerank.twitter.gfql_gpu`
  respectively (CPU time / GPU time of :bench:`pagerank.twitter.gfql_gpu_vs_gfql_cpu`).
  Only paired measurements enter the ratios, using unrounded medians.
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

.. bench-provenance:: filter-pagerank-0631-20261229 filter-pagerank-059-20260904 filter-pagerank-gplus-locked-20260830 cpu-0634-20261231 gpu-0634-20261231
   :fields: measured_at,host
   :disclosures:

.. raw:: html

   </details>
