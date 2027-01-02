GFQL: Graph query language and algorithms for dataframes
========================================================

Run Cypher or Python queries directly on your dataframes without a graph database.
Install both GFQL and PyGraphistry with ``pip install gfql``.
If you already use PyGraphistry, call ``g.gfql(...)`` on your existing graph.

**From 20 rows to 1.8 billion edges.** GFQL optimizes queries and graph
algorithms for CPUs and GPUs. In :doc:`single-machine benchmarks <benchmark_graphframes>`,
a one-hop query on CPU took under a second on 117 million edges and a few
seconds on 1.8 billion. On the 117-million-edge graph, GPU PageRank also
finished in seconds.

**Find friends of friends.** The only two-hop path from Ada is **Ada → Ben → Dee**.

.. code-block:: python

   import graphistry
   import pandas as pd

   df = pd.DataFrame({
       "src": ["Ada", "Ada", "Ben"],
       "dst": ["Ben", "Cam", "Dee"],
   })
   g = graphistry.edges(df, "src", "dst")
   result = g.gfql("""
       MATCH (a {id: 'Ada'})-[]->(b)-[]->(c)
       RETURN c.id AS friend
   """)
   print(result._nodes["friend"].tolist())

The query prints ``['Dee']``. Return ``b.id`` instead of ``c.id`` to see who connects Ada to Dee.

GFQL accepts two syntaxes. The Python chain syntax composes ``n()`` and ``e()``
steps. For :doc:`Cypher <cypher>`, pass the query directly to ``g.gfql()``.
Both compile to vectorized dataframe operations. Compare GFQL with
:doc:`Apache Spark GraphFrames <benchmark_graphframes>` or
:doc:`Neo4j + GDS <benchmark_filter_pagerank>`.

Where to start
--------------

- :doc:`quickstart` builds a graph from two dataframes, runs a query, and
  shows how to draw a small graph locally or explore and share larger
  results on Graphistry Hub.
- :doc:`about` shows how to use ``import gfql`` or ``import graphistry`` to
  follow paths and filter a graph. Then read the :doc:`overview` or the
  :doc:`speedup case study <benchmark_filter_pagerank>`.
- **Coming from Cypher**: :doc:`cypher` and :doc:`quick`, then
  :doc:`spec/cypher_mapping`.
- **Choose an engine**: :doc:`engines` compares pandas, Polars, cuDF and Polars-GPU.
  Use ``engine='polars'`` for Rust execution on CPU. See :doc:`performance`
  for local GPUs and remote Graphistry servers.
- **Start from known nodes**: :doc:`indexing` makes
  lookups from known nodes cost O(degree) instead of O(E).
- **Contributing**: :doc:`/CONTRIBUTING` covers public contributions,
  licensing, and our testing and research collaboration approach.

If GFQL helps your work, star both `graphistry/gfql <https://github.com/graphistry/gfql>`_
and `graphistry/pygraphistry <https://github.com/graphistry/pygraphistry>`_, where much of
the GFQL core engine and active development live today.

.. toctree::
   :maxdepth: 1
   :caption: Start Here

   quickstart
   about
   overview
   Speedup Case Study: vs Neo4j <benchmark_filter_pagerank>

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
