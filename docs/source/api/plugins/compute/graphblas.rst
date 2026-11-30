.. _graphblas:

GraphBLAS sparse graphs
-----------------------

Use GraphBLAS sparse matrices to compute PageRank or per-node triangle counts on CPU graph data.
``to_graphblas()`` builds an adjacency matrix from the graph's bound node and edge tables.

Install the optional Apache-2.0 dependency with ``pip install 'graphistry[graphblas]'``.

.. code-block:: python

   matrix = g.to_graphblas(directed=False)
   ranked = g.compute_graphblas("pagerank", directed=False)
   counted = g.compute_graphblas("triangles", directed=False)

Triangle counts require ``directed=False`` and ignore parallel edges.

.. automodule:: graphistry.plugins.graphblas
   :members:
   :undoc-members:
   :show-inheritance:
