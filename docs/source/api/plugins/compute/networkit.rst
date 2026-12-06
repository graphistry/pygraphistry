.. _networkit:

NetworKit graph algorithms
==========================

Compare CPU algorithm options in :doc:`cpu_backends`.

Use upstream NetworKit for CPU PageRank, betweenness, Louvain communities, and
per-node triangle counts. ``to_networkit()`` maps bound node IDs to dense row
IDs and aggregates parallel edges for conversion. Weighted betweenness keeps
parallel edges as separate paths to match igraph; upstream multi-edge support is
inconsistent, so this parity is test-pinned on NetworKit 11.3.

Install the optional dependency with pip:

.. code-block:: console

   pip install 'graphistry[networkit]'

For Python 3.13 on Linux ARM64, install the `conda-forge build
<https://anaconda.org/conda-forge/networkit>`_:

.. code-block:: console

   conda install -c conda-forge networkit

Algorithms and parameters
-------------------------

``compute_networkit`` adds algorithm results to the bound node table.

``directed`` defaults to ``True`` for PageRank and betweenness. Louvain and
triangle counts default to ``False`` because NetworKit requires undirected
input for these algorithms. Triangle counts also reject edge weights.

.. list-table:: Algorithm options
   :header-rows: 1
   :widths: 18 22 60

   * - Algorithm
     - Parameters
     - Description
   * - ``pagerank``
     - ``damping=0.85``, ``tol=1e-9``, ``max_iter=None``
     - PageRank damping, convergence tolerance, and optional iteration limit.
   * - ``betweenness``
     - ``k=None``, ``normalized=False``
     - Exact betweenness when ``k`` is omitted. Set ``k`` or ``nSamples`` for sampled betweenness.
   * - ``louvain``
     - ``directed=False``
     - Detect communities with NetworKit PLM on an undirected graph.
   * - ``triangles``
     - ``directed=False``
     - Count triangles incident to each node in a simple undirected graph.
   * - All algorithms
     - ``out_col=None``
     - Use the algorithm name as the output node column unless a name is supplied.
   * - PageRank, betweenness, Louvain
     - ``weights=None``
     - Optional edge-weight column or sequence. PageRank and Louvain treat weights as strength; betweenness treats them as distance.

You can nest the same options under ``params`` in GFQL and local Cypher calls.
Betweenness accepts either ``k`` or ``nSamples`` for source sampling. Specify
one at a time.

The graph argument can use pandas, Polars, or cuDF frames. Results keep the
input frame family. Polars calls use the native Polars graph path. Triangle
counts ignore self-loops and parallel edges.

Output and graph semantics
--------------------------

Results use the algorithm name as the node column unless ``out_col`` is set.
PageRank and betweenness columns use float64 values. Louvain community labels
and triangle counts use int64 values. PageRank rejects an output name that
matches the node ID or an edge endpoint column.

PageRank and betweenness follow edge direction by default. Louvain and
triangles require ``directed=False``. PageRank and Louvain weights represent
edge strength, so parallel weights are summed. Betweenness weights represent
distance; parallel weighted edges remain separate paths. Triangle counts
reject weights and ignore self-loops and parallel edges. Invalid PageRank
weights raise ``ValueError``.

Python
------

Convert a graph, compute PageRank, or use sampled betweenness on larger graphs:

.. code-block:: python

   import graphistry
   import pandas as pd

   edges = pd.DataFrame({"src": ["a", "b", "c"], "dst": ["b", "c", "a"]})
   g = graphistry.edges(edges, "src", "dst").materialize_nodes()

   graph = g.to_networkit(directed=False)
   ranked = g.compute_networkit("pagerank", directed=False, damping=0.85)
   sampled = g.compute_networkit("betweenness", directed=False, params={"k": 64})
   triangles = g.compute_networkit("triangles", directed=False)

For Polars input, results keep Polars frames:

.. code-block:: python

   import polars as pl

   g_pl = graphistry.edges(
       pl.DataFrame({"src": ["a", "b", "c"], "dst": ["b", "c", "a"]}),
       "src",
       "dst",
   ).materialize_nodes(engine="polars")
   ranked_pl = g_pl.compute_networkit("pagerank", directed=False)

When to choose another backend
------------------------------

Choose another backend when triangle counts must use weights or follow edge
direction. NetworKit rejects weighted triangles and requires
``directed=False``. See ``test_networkit_triangles_reject_directed_or_weighted_inputs``.

Local Cypher
------------

Bare calls return node rows. Use ``.write()`` to store results on the graph
for later GFQL operations.

.. code-block:: cypher

   CALL graphistry.networkit.pagerank({params: {damping: 0.85, max_iter: 100}})
   YIELD nodeId, pagerank RETURN nodeId, pagerank

Each query calls one procedure. To run betweenness, use a separate query:

.. code-block:: cypher

   CALL graphistry.networkit.betweenness({params: {nSamples: 64, normalized: true}})
   YIELD nodeId, betweenness RETURN nodeId, betweenness

To store triangle counts on the graph, run another query:

.. code-block:: cypher

   CALL graphistry.networkit.triangles.write({directed: false})

Python can run these procedures through ``g.gfql("CALL ...")``.

API reference
-------------

.. automodule:: graphistry.plugins.networkit
   :members:
   :undoc-members:
   :show-inheritance:

.. autodata:: graphistry.plugins.networkit.compute_algs

Provenance
----------

``graphistry/tests/plugins/test_networkit.py`` checks PageRank and betweenness
parity, Louvain and triangle contracts, output types, and Polars/cuDF frames.
The weighted parallel-edge behavior is pinned against upstream NetworKit in
``test_networkit_weighted_numpy_addedges_matches_upstream_11``.
