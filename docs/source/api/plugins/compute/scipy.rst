.. _scipy:

SciPy sparse graphs
-------------------

Use SciPy CSR matrices to run PageRank on CPU graph data.
``to_scipy()`` builds the sparse adjacency matrix from the graph's bound node and edge tables.
``compute_scipy()`` adds PageRank scores to the node table.

Install the optional dependency with ``pip install 'graphistry[scipy]'`` before calling either method.

.. code-block:: python

   g_sparse = g.to_scipy(directed=True)
   g_ranked = g.compute_scipy(out_col="pagerank")

Polars node and edge tables stay in Polars when ``compute_scipy()`` attaches its result.

.. automodule:: graphistry.plugins.scipy
   :members:
   :undoc-members:
   :show-inheritance:
