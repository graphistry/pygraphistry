.. _graphblas:

GraphBLAS graph algorithms
==========================

Compare CPU algorithm options in :doc:`cpu_backends`.

Use GraphBLAS for sparse matrix algorithms on CPU graphs. The plugin builds an
adjacency matrix from bound node and edge tables, then adds results to nodes.

Install the optional dependency:

.. code-block:: console

   pip install 'graphistry[graphblas]'

Algorithms and parameters
-------------------------

``compute_graphblas`` supports PageRank and per-node triangle counts.
PageRank defaults to ``directed=True`` and also accepts ``False``. Triangle
counts default to ``directed=False`` and reject an explicit ``True``.

.. list-table:: GraphBLAS parameters
   :header-rows: 1
   :widths: 18 22 60

   * - Parameter
     - Type and default
     - Description
   * - ``alg``
     - string
     - ``pagerank`` or ``triangles``.
   * - ``out_col``
     - string or ``None``; default ``None``
     - Name for the output node column.
   * - ``directed``
     - boolean or ``None``; signature default ``None``
     - ``None`` selects the algorithm default: ``True`` for PageRank and ``False`` for triangles. Triangle counts reject explicit ``True``.
   * - ``damping``
     - float, ``0.85``
     - PageRank probability of following an edge, from 0 through 1.
   * - ``max_iter``
     - integer, ``100``
     - Maximum PageRank iterations.
   * - ``tol``
     - float, ``1e-6``
     - Positive PageRank convergence tolerance.
   * - ``weights``
     - column name or sequence; default ``None``
     - Optional non-negative PageRank edge weights. Triangle counts do not use weights.
   * - ``params``
     - mapping, ``None``
     - Backend-specific PageRank options: ``damping``, ``max_iter``, ``tol``, and ``weights``. Values override matching keyword arguments.

Triangle counts treat the graph as simple and undirected. Parallel edges and
self-loops do not increase the count. Results keep pandas, Polars, or cuDF
node and edge frames. Polars calls use the native Polars graph path.

Output and graph semantics
--------------------------

PageRank adds a float64 node column named ``pagerank`` by default. Triangle
counts add an int64 column named ``triangles``. Set ``out_col`` to choose
another name. PageRank rejects an output name that matches the node ID or an
edge endpoint column.

PageRank follows edge direction by default. Set ``directed=False`` to treat
edges as undirected. Weights are strengths, and parallel weights are summed
before PageRank runs. Self-loops remain in the PageRank adjacency matrix.
Triangle counts reject weights and ``directed=True``. Invalid PageRank
weights raise ``ValueError``.

When to choose another backend
------------------------------

Choose another backend when triangle counts must use edge weights or follow
edge direction. GraphBLAS rejects both inputs for triangle counts. The error
cases are covered in ``test_graphblas.py``.

Python
------

Create a GraphBLAS matrix or attach algorithm results:

.. code-block:: python

   import graphistry
   import pandas as pd

   edges = pd.DataFrame({"src": ["a", "b", "c"], "dst": ["b", "c", "a"]})
   g = graphistry.edges(edges, "src", "dst").materialize_nodes()

   adjacency = g.to_graphblas(directed=False)
   ranked = g.compute_graphblas("pagerank", directed=False)
   triangles = g.compute_graphblas("triangles", directed=False)

For Polars input, results keep Polars frames:

.. code-block:: python

   import polars as pl

   g_pl = graphistry.edges(
       pl.DataFrame({"src": ["a", "b", "c"], "dst": ["b", "c", "a"]}),
       "src",
       "dst",
   ).materialize_nodes(engine="polars")
   triangles_pl = g_pl.compute_graphblas("triangles", directed=False)

Local Cypher
------------

Use a bare call to return PageRank rows. Use ``.write()`` to store triangle
counts on the graph for later GFQL operations.

.. code-block:: cypher

   CALL graphistry.graphblas.pagerank({directed: false, params: {damping: 0.9}})
   YIELD nodeId, pagerank RETURN nodeId, pagerank

To store triangle counts on the graph, run a separate query:

.. code-block:: cypher

   CALL graphistry.graphblas.triangles.write({directed: false})

Python can run these procedures through ``g.gfql("CALL ...")``.

API reference
-------------

.. automodule:: graphistry.plugins.graphblas
   :members:
   :undoc-members:
   :show-inheritance:

.. autodata:: graphistry.plugins.graphblas.compute_algs

Provenance
----------

``graphistry/tests/plugins/test_graphblas.py`` checks PageRank parity and
direction, triangle counts and errors, output dtypes, Polars frames, and cuDF
frames.
