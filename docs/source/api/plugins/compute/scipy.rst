.. _scipy:

SciPy sparse graph algorithms
=============================

The SciPy plugin maps graph node IDs to temporary row numbers, builds sparse
adjacency matrices, and runs CPU algorithms from ``scipy.sparse.csgraph`` plus
sparse iterative centrality methods. It returns node columns for node scores
and labels, and graph or row results for topology, paths, flow, matching, and
matrix procedures. The API is limited to algorithms that map to graph inputs
and outputs; it does not expose unrelated general-purpose SciPy routines.

Install the optional dependency:

.. code-block:: console

   pip install 'graphistry[scipy]'

Supported algorithms
--------------------

``compute_scipy`` supports PageRank and several sparse graph algorithms. Pass
PageRank options with ``params`` or as keyword arguments. Component calls accept
``directed=True`` or ``directed=False`` and use edge presence.

``personalized_pagerank`` accepts a ``params.personalization`` vector in node
table row order. Values must be finite, non-negative, and have a positive sum.

``connected_components`` labels weak components. A weak component connects
nodes when a path exists in either direction. Use
``strongly_connected_components`` to require paths in both directions between
every pair of nodes.

``breadth_first_order`` and ``depth_first_order`` start from a node ID supplied
as ``params.start``. Their ``order`` column gives each reached node's position.
Unreached nodes receive ``-1``.

``breadth_first_tree`` and ``depth_first_tree`` accept the same start node and
return a graph containing the original edges selected for the traversal tree.

``reverse_cuthill_mckee`` returns a node ordering that reduces sparse matrix
bandwidth. Its ``order`` values form a permutation of the node rows.

``degree_centrality`` reports each node's total degree divided by the largest
possible degree in a simple graph of the same size. Directed graphs count both
incoming and outgoing edges.

``in_degree_centrality`` and ``out_degree_centrality`` report the respective
directed degree divided by ``N - 1``. With ``directed=False`` both use the
undirected degree.

``eigenvector_centrality`` and ``katz_centrality`` use sparse power iteration
on the incoming adjacency. They accept ``params.max_iter`` and ``params.tol``;
Katz additionally accepts ``params.alpha``, ``params.beta``, and
``params.normalized``. Edge weights must be finite and non-negative.

Shortest-path procedures require ``params.source`` with a node ID and add a
``distance`` column. ``dijkstra`` requires non-negative weights. Bellman-Ford,
Johnson, Floyd-Warshall, and the automatic ``shortest_path`` method support
negative edges when the graph has no negative cycle.

``minimum_spanning_tree`` returns a graph containing a minimum spanning forest.
It treats the input as undirected and keeps the selected original edge rows.

``yen`` requires SciPy 1.14.0 or newer. It accepts node IDs in ``params.source``
and ``params.sink`` and a positive
integer ``params.K``. It returns the first K loopless paths found as edge rows,
tagged with ``path_index``, ``step``, and the path ``distance``. Path ties may
vary across SciPy versions.

``reconstruct_path`` accepts a one-dimensional ``params.predecessors`` integer
vector in node table row order and returns the corresponding tree using
original input edge rows.

``construct_dist_matrix`` accepts an ``N x N`` integer predecessor matrix in
node table row order and returns a complete ordered-pair edge table with a
``distance`` value, including ``null_value`` for disconnected pairs.

``maximum_flow`` requires directed edges, distinct ``params.source`` and
``params.sink`` node IDs, and finite non-negative integer capacities (unit
capacities by default). It returns nonzero flow edges with ``flow`` and the
overall ``flow_value``. Choose ``params.method='dinic'`` or
``params.method='edmonds_karp'``.

``laplacian`` returns the dense matrix as ordered-pair edge rows with a
``laplacian`` value. Use ``params.normed`` for symmetric normalization and
``params.use_out_degree`` for directed out-degree construction.

``maximum_bipartite_matching`` takes ``params.left_nodes`` as the left side of
the partition. All graph edges must cross between that side and the remaining
nodes; the result contains matched pairs oriented left-to-right.

``min_weight_full_bipartite_matching`` uses the same partition option and
finite edge weights, returning a minimum-weight full matching of the smaller
partition.

``structural_rank`` returns a one-row graph result with the maximum matching
size implied by the adjacency matrix's sparsity pattern.

.. list-table:: Graph procedure results
   :header-rows: 1
   :widths: 30 35 35

   * - Algorithm
     - Result column
     - Parameters
   * - ``pagerank``
     - ``pagerank``
     - ``directed``, ``damping``, ``max_iter``, ``tol``, ``weights``
   * - ``connected_components``
     - ``labels``
     - ``directed``
   * - ``personalized_pagerank``
     - ``personalized_pagerank``
     - ``damping``, ``max_iter``, ``tol``, ``weights``, ``params.personalization``
   * - ``strongly_connected_components``
     - ``labels``
     - ``directed``
   * - ``breadth_first_order``
     - ``order``
     - ``directed``, ``params.start``
   * - ``depth_first_order``
     - ``order``
     - ``directed``, ``params.start``
   * - ``breadth_first_tree``
     - Graph with selected edges
     - ``directed``, ``params.start``
   * - ``depth_first_tree``
     - Graph with selected edges
     - ``directed``, ``params.start``
   * - ``reverse_cuthill_mckee``
     - ``order``
     - ``params.symmetric_mode``
   * - ``degree_centrality``
     - ``degree_centrality``
     - ``directed``
   * - ``in_degree_centrality``
     - ``in_degree_centrality``
     - ``directed``
   * - ``out_degree_centrality``
     - ``out_degree_centrality``
     - ``directed``
   * - ``eigenvector_centrality``
     - ``eigenvector_centrality``
     - ``directed``, ``weights``, ``params.max_iter``, ``params.tol``
   * - ``katz_centrality``
     - ``katz_centrality``
     - ``directed``, ``weights``, ``params.alpha``, ``params.beta``, ``params.normalized``
   * - ``shortest_path``
     - ``distance``
     - ``directed``, ``params.source``, ``params.method``
   * - ``dijkstra``
     - ``distance``
     - ``directed``, ``params.source``, ``params.limit``
   * - ``bellman_ford``
     - ``distance``
     - ``directed``, ``params.source``
   * - ``johnson``
     - ``distance``
     - ``directed``, ``params.source``
   * - ``floyd_warshall``
     - ``distance``
     - ``directed``, ``params.source``
   * - ``minimum_spanning_tree``
     - Graph with selected edges
     - ``params.weights``
   * - ``yen``
     - Graph with ranked path edges
     - ``params.source``, ``params.sink``, ``params.K``, ``params.unweighted``
   * - ``reconstruct_path``
     - Graph with predecessor-tree edges
     - ``params.predecessors``
   * - ``construct_dist_matrix``
     - All ordered node pairs with ``distance``
     - ``params.predecessors``, ``params.null_value``
   * - ``maximum_flow``
     - Graph with nonzero flow edges
     - ``directed=True``, ``params.source``, ``params.sink``, ``params.method``, ``weights``
   * - ``laplacian``
     - All ordered node pairs with ``laplacian``
     - ``directed``, ``weights``, ``params.normed``, ``params.use_out_degree``
   * - ``maximum_bipartite_matching``
     - Graph with matched pairs
     - ``params.left_nodes``
   * - ``min_weight_full_bipartite_matching``
     - Graph with minimum-weight full matching
     - ``params.left_nodes``, ``weights``
   * - ``structural_rank``
     - One-row ``structural_rank`` scalar
     - ``directed``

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
``out_col`` to choose another name. Component calls add int64 labels. The plugin
rejects output names that match the node ID or an edge endpoint. Parallel-edge
weights are summed before PageRank runs. Self-loops remain in the adjacency
matrix.

Pandas, Polars, and cuDF input frames are supported. The result uses the input
frame family. The plugin also works through GFQL and local Cypher, as shown
below.

Python
------

Build a CSR adjacency matrix, attach PageRank scores, or label components:

.. code-block:: python

   import graphistry
   import pandas as pd

   edges = pd.DataFrame({"src": ["a", "b", "a"], "dst": ["b", "c", "c"]})
   g = graphistry.edges(edges, "src", "dst").materialize_nodes()

   adjacency = g.to_scipy(directed=False)
   ranked = g.compute_scipy("pagerank", directed=False, damping=0.9)
   components = g.compute_scipy("connected_components", directed=False)
   traversal = g.compute_scipy("breadth_first_order", params={"start": "a"})
   reordered = g.compute_scipy("reverse_cuthill_mckee")
   degree_scores = g.compute_scipy("degree_centrality")
   personalized = g.compute_scipy(
       "personalized_pagerank",
       params={"personalization": [1.0, 0.0, 0.0]},
   )
   distances = g.compute_scipy("dijkstra", params={"source": "a"})
   tree = g.compute_scipy("minimum_spanning_tree")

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

To attach weak component labels, call:

.. code-block:: cypher

   CALL graphistry.scipy.connected_components.write({directed: false})

Python can run the same procedure through ``g.gfql("CALL ...")``.

API reference
-------------

.. automodule:: graphistry.plugins.scipy
   :members:
   :undoc-members:
   :show-inheritance:

.. autodata:: graphistry.plugins.scipy.compute_algs
