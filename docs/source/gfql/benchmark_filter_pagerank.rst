Filter, PageRank and filter with GFQL and Neo4j + GDS
=====================================================

.. image:: _static/gfql-mascot.png
   :alt: GFQL mascot
   :width: 160px
   :align: right

Find influential accounts and their neighbors in three steps. Keep the
edges touching high-degree accounts, run PageRank on that subgraph, then
keep the edges touching top-ranked accounts.

.. list-table:: Pipeline time
   :header-rows: 1
   :widths: 14 24 30 32

   * - Dataset
     - Neo4j + GDS · CPU
     - GFQL CPU · GraphBLAS
     - GFQL GPU · cuGraph
   * - **Twitter**
     - :pagerank-time:`pagerank.twitter.neo4j_gds`
     - :pagerank-time:`pagerank.twitter.gfql_cpu_0634_ab` on DGX Spark
     - :pagerank-time:`pagerank.twitter.gfql_gpu_0634_ab` on NVIDIA L4
   * - **GPlus**
     - :pagerank-time:`pagerank.gplus.neo4j_gds`
     - :pagerank-time:`pagerank.gplus.gfql_cpu` on DGX Spark
     - :pagerank-time:`pagerank.gplus.gfql_gpu` on DGX Spark

GFQL starts in memory. Neo4j + GDS also includes server round trips,
marker writes and graph projection. The systems and hardware differ.

.. image:: _static/filter_pagerank/twitter_pipeline.svg
   :alt: Twitter pipeline times by system and hardware, listed above.

.. image:: _static/filter_pagerank/gplus_pipeline.svg
   :alt: GPlus pipeline times by system and hardware, listed above.

The pipeline
------------

Each ``GRAPH`` block passes its result to the next. Supply both cutoffs
to run the whole pipeline in one GFQL call. Ties at either cutoff stay in.

.. doc-test: skip

.. code-block:: python

   def influential_neighbors(g, degree_cutoff, score_cutoff):
       return g.gfql("""
           GRAPH g1 = GRAPH {
             MATCH (n)-[e]-(m) WHERE n.degree >= $degree_cutoff
           }
           GRAPH g2 = GRAPH {
             USE g1
             CALL graphistry.graphblas.pagerank.write({
               directed: false, params: {damping: 0.85}
             })
           }
           GRAPH {
             USE g2
             MATCH (n)-[e]-(m) WHERE n.pagerank >= $score_cutoff
           }
       """, params={"degree_cutoff": degree_cutoff, "score_cutoff": score_cutoff},
           engine="pandas")

On GPU, use ``engine="cudf"`` and swap the GraphBLAS call for cuGraph.

.. code-block:: text

   CALL graphistry.cugraph.pagerank.write({
     directed: false, params: {alpha: 0.85, max_iter: 100, tol: 1.0e-6}
   })

.. _pagerank-method:
.. _pagerank-provenance:

.. _how-we-measured:

.. container:: benchmark-details

   .. raw:: html

      <details><summary>Benchmark details</summary>

   The :doc:`notebook <../demos/gfql/benchmark_filter_pagerank_cpu_gpu>`
   computes the score cutoff after PageRank, so the timed pipeline uses two
   GFQL calls. Twitter uses the 99th percentile for both cutoffs. GPlus uses
   the 99.5th percentile for degree and the 99.95th for PageRank.

   .. bench-provenance:: filter-pagerank-0631-20261229 filter-pagerank-059-20260904 filter-pagerank-gplus-locked-20260830 cpu-0634-20261231 gpu-0634-20261231
      :pagerank-summary:

   .. raw:: html

      </details>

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
