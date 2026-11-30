.. _networkit:

NetworKit graph algorithms
--------------------------

Use upstream NetworKit for PageRank, betweenness, Louvain communities, and per-node triangle counts.
``to_networkit()`` builds a graph with dense node IDs from the bound tables.

Install the optional MIT dependency with ``pip install 'graphistry[networkit]'``.
For Python 3.13 on Linux ARM64, install the upstream conda-forge build with
``conda install -c conda-forge networkit``.

.. code-block:: python

   graph = g.to_networkit(directed=False)
   ranked = g.compute_networkit("pagerank", directed=False)
   communities = g.compute_networkit("louvain", directed=False)
   triangles = g.compute_networkit("triangles", directed=False)

Pass PageRank options with ``params``. Use ``k`` or ``nSamples`` to select
sampled betweenness instead of the exact ``Betweenness`` algorithm, which takes
O(VE) time. ``normalized`` controls betweenness score normalization.

.. code-block:: cypher

   CALL graphistry.networkit.pagerank({params: {damping: 0.85, tol: 1e-8, max_iter: 100}})
   YIELD nodeId, pagerank RETURN nodeId, pagerank

   CALL graphistry.networkit.betweenness({params: {k: 64, normalized: true}})
   YIELD nodeId, betweenness RETURN nodeId, betweenness

Triangle counts require an undirected graph and ignore parallel edges.

.. automodule:: graphistry.plugins.networkit
   :members:
   :undoc-members:
   :show-inheritance:
