.. _scipy:

SciPy sparse graphs and PageRank
================================

Compare CPU algorithm options in :doc:`cpu_backends`.

Use SciPy to build sparse adjacency matrices or compute PageRank on CPU. The
plugin maps node IDs to dense row IDs and preserves the bound node table.

Install the optional dependency:

.. code-block:: console

   pip install 'graphistry[scipy]'

Supported algorithm
-------------------

``compute_scipy`` supports PageRank. Pass algorithm options with ``params`` or
as keyword arguments.
PageRank defaults to ``directed=True``; ``directed=False`` is also supported.

.. list-table:: PageRank parameters
   :header-rows: 1
   :widths: 18 18 64

   * - Parameter
     - Type and default
     - Description
   * - ``damping``
     - float, ``0.85``
     - Probability of following an edge at each step. Values range from 0 to 1.
   * - ``max_iter``
     - integer, ``100``
     - Maximum number of iterations.
   * - ``tol``
     - float, ``1e-6``
     - Stop when the L1 score change falls below this positive value.
   * - ``weights``
     - column name or sequence
     - Optional non-negative edge weights, one value per edge.
   * - ``out_col``
     - string or ``None``; default ``None``
     - Node output column. ``None`` uses ``pagerank``.

Output and graph semantics
--------------------------

PageRank adds a float64 node column named ``pagerank`` by default. Set
``out_col`` to choose another name. The plugin rejects an output name that
matches the node ID or either edge endpoint column.

SciPy follows edge direction by default. Set ``directed=False`` to treat each
edge as undirected. Weights are strengths: parallel edges are summed before
PageRank runs. Self-loops remain in the adjacency matrix. Invalid, negative,
or non-finite weights raise ``ValueError``.

Pandas, Polars, and cuDF input frames are supported. The result uses the input
frame family. The plugin also works through GFQL and local Cypher, as shown
below.

When to choose another backend
------------------------------

Choose another backend for betweenness, community detection, or triangle
counts. SciPy provides PageRank and sparse adjacency matrices. Use
:doc:`networkit` for additional CPU algorithms.

The graph argument can use pandas, Polars, or cuDF frames. Results keep the
input frame family. Polars calls use the native Polars graph path.

Python
------

Build a CSR adjacency matrix or attach PageRank scores:

.. code-block:: python

   import graphistry
   import pandas as pd

   edges = pd.DataFrame({"src": ["a", "b", "a"], "dst": ["b", "c", "c"]})
   g = graphistry.edges(edges, "src", "dst").materialize_nodes()

   adjacency = g.to_scipy(directed=False)
   ranked = g.compute_scipy("pagerank", directed=False, damping=0.9)

For Polars input, Graphistry keeps Polars node and edge frames:

.. code-block:: python

   import polars as pl

   polars_graph = graphistry.edges(
       pl.DataFrame({"src": ["a", "b", "a"], "dst": ["b", "c", "c"]}),
       "src",
       "dst",
   ).materialize_nodes(engine="polars")
   polars_ranked = polars_graph.compute_scipy("pagerank", directed=False)

Local Cypher
------------

Use a bare call to return PageRank rows. Use ``.write()`` to store the scores on
the graph for later GFQL operations.

.. code-block:: cypher

   CALL graphistry.scipy.pagerank({params: {damping: 0.9}})
   YIELD nodeId, pagerank
   RETURN nodeId, pagerank

To store the scores on the graph, run a separate query:

.. code-block:: cypher

   CALL graphistry.scipy.pagerank.write({out_col: 'score'})

Python can run the same procedure through ``g.gfql("CALL ...")``.

API reference
-------------

.. automodule:: graphistry.plugins.scipy
   :members:
   :undoc-members:
   :show-inheritance:

.. autodata:: graphistry.plugins.scipy.compute_algs

Provenance
----------

``graphistry/tests/plugins/test_scipy.py`` checks PageRank parity, direction,
weights, output dtypes, Polars frames, and cuDF frames.
