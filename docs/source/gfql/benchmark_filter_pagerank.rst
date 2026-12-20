Speedup Case Study: Cypher + PageRank, GFQL vs Neo4j + GDS
===========================================================

.. image:: _static/gfql-mascot.png
   :alt: GFQL mascot
   :width: 160px
   :align: right

Real graph work is usually a pipeline, not one query: select a subgraph, run an
algorithm over it, then select from the result. This case study times that shape,
filter then PageRank then filter, against Neo4j + Graph Data Science.

GFQL turns minutes into seconds, and seconds into subseconds. On GPlus (30M edges)
the pipeline drops from :bench:`pagerank.gplus.neo4j_gds` on Neo4j + GDS to
:bench:`pagerank.gplus.gfql_cpu` on CPU. On Twitter (2.4M edges) it drops from
:bench:`pagerank.twitter.neo4j_gds` to :bench:`pagerank.twitter.gfql_cpu` on CPU, and
to :bench:`pagerank.twitter.gfql_gpu` on GPU. All three Twitter runs passed
the selected-node agreement test. On GPlus, the GPU result fell below the threshold
against GFQL CPU. See :ref:`pagerank-method` for the timing boundaries.

.. list-table::
   :header-rows: 1
   :widths: 26 18 18 18 20

   * -
     - Neo4j + GDS
     - GFQL Cypher (CPU)
     - GFQL Cypher (GPU)
     - GFQL GPU vs CPU
   * - **Twitter** (81,306 nodes / 2.4M edges)
     - :bench:`pagerank.twitter.neo4j_gds`
     - :bench:`pagerank.twitter.gfql_cpu`
     - :bench:`pagerank.twitter.gfql_gpu`
     - :bench:`pagerank.twitter.gfql_gpu_vs_gfql_cpu`
   * - **GPlus** (107,614 nodes / 30M edges)
     - :bench:`pagerank.gplus.neo4j_gds`
     - :bench:`pagerank.gplus.gfql_cpu`
     - :bench-diag:`pagerank.gplus.gfql_gpu`
     - not published (selection differs)

.. image:: _static/filter_pagerank/twitter_pipeline.svg
   :alt: Twitter warm pipeline time: Neo4j + GDS 11.72 s, GFQL Cypher CPU 2.62 s, GFQL Cypher GPU 0.23 s

.. image:: _static/filter_pagerank/gplus_pipeline.svg
   :alt: GPlus warm pipeline time: Neo4j + GDS 354.47 s, GFQL Cypher CPU 34.11 s, GFQL Cypher GPU 2.47 s (diagnostic)

The pipeline
------------

A three-phase graph pipeline: filter, run PageRank, filter again. The query is
standard Cypher extended with GFQL's graph pipeline syntax. Each ``GRAPH { }``
block takes a graph in and passes a graph on. The example illustrates the
GPU pipeline with a supplied cutoff. The benchmark computes the cutoff
from the PageRank scores before running the final filter.

.. code-block:: python

   # pip install graphistry
   result = g.gfql("""
       GRAPH g1 = GRAPH {
         MATCH (n)-[e]-(m)
         WHERE n.degree >= $degree_cutoff
       }
       GRAPH g2 = GRAPH {
         USE g1
         CALL graphistry.cugraph.pagerank.write()
       }
       GRAPH {
         USE g2
         MATCH (n)-[e]-(m)
         WHERE n.pagerank >= $pagerank_cutoff
       }
   """,
       params={
           "degree_cutoff": degree_cutoff,
           "pagerank_cutoff": pagerank_cutoff,
       },
       engine="cudf",
   )

- ``GRAPH g1``: keep high-degree nodes and their neighbors.
- ``GRAPH g2``: add PageRank scores to ``g1`` (igraph on CPU, cugraph on GPU).
- Final ``GRAPH``: keep high-PageRank nodes and their neighbors.

The benchmark keeps the pipeline shape and changes the PageRank call
with the engine.

- **CPU** uses ``engine="pandas"`` and ``graphistry.igraph.pagerank.write``.
- **GPU** uses ``engine="cudf"`` and ``graphistry.cugraph.pagerank.write``.

Intermediate graphs stay in Arrow, pandas, or cuDF memory in the same Python
process. PageRank scores near the cutoff can change which nodes survive
the final filter. We compare the selected node IDs across runs.

.. _neo4j-analog:

Neo4j + GDS analog
------------------

The Neo4j version writes marker properties at each stage and projects a
separate in-memory graph for GDS:

.. code-block:: cypher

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

Method and limits
-----------------

- **Workload**: one pipeline (filter, PageRank, filter) on two SNAP graphs.
  Selected-node agreement is measured (Jaccard, threshold 0.95): on Twitter the GFQL
  CPU arm matches Neo4j at 0.9999; on GPlus the GFQL CPU arm selects exactly
  the reference run's set; the GPlus GPU arm is at 0.91 against CPU and is
  therefore diagnostic-only (see the caveats below).
- **Timing**: GFQL uses two warm-ups followed by five timed runs and reports
  the median. The timer covers the first filter, PageRank, cutoff calculation
  and final filter. Initial graph loading and preparation are measured
  separately. Extracting the final node IDs for verification happens outside
  the timer. These times do not predict the latency of exporting a result
  to a client.
  The GFQL arms were measured at the release commit named in the Measurement block; the Twitter Neo4j arm
  is the 2026-07-28 measurement, and the GPlus Neo4j time comes from a later
  locked run of twelve position-balanced slots on one machine. The Measurement
  block below records every run.
- **Profiles differ**: GFQL reuses frames already resident in Python. Neo4j
  includes server round trips, writes marker properties in both filter stages,
  and rebuilds the GDS in-memory projection on every timed iteration. The
  Neo4j column is therefore a direct pipeline time, not an engine-primitive
  time. The page states which system finished first but publishes no
  GFQL-vs-Neo4j ratio.
- **Comparable ratio**: the GPU-vs-CPU column compares the same GFQL query and
  the same profile, so that ratio is published.
- **Scope**: for the four-engine CPU/GPU comparison and engine choice, see
  :doc:`engines`. For queries from known nodes, see :ref:`gfql-adjacency-index`. For the
  Spark GraphFrames comparison, see :doc:`benchmark_graphframes`.

.. _pagerank-provenance:

Provenance
----------

Every figure on this page is printed from ``docs/source/_data/gfql_benchmarks.json``,
which pyg-bench publishes.

.. bench-provenance:: filter-pagerank-059-20260904 filter-pagerank-gplus-locked-20260830
   :fields: measured_at,host
   :disclosures:
