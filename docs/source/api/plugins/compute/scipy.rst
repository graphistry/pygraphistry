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

The tables below list the parameters, graph semantics, and output schema for
all 28 supported algorithms.

Algorithm and parameter reference
---------------------------------

The call signature is::

   compute_scipy(
       alg: str = "pagerank",
       out_col: Optional[str] = None,
       directed: bool = True,
       damping: float = 0.85,
       max_iter: int = 100,
       tol: float = 1e-6,
       weights: WeightInput = None,
       params: Optional[Mapping[str, object]] = None,
   )

``WeightInput`` is ``str | Sequence[float] | np.ndarray | pandas.Series | ArrowConvertibleSeries | None``.
A string names an edge column. Other values provide one weight per edge.
``params`` carries algorithm-specific values. PageRank also accepts its first
three iteration options as top-level arguments. A matching key in
``params`` overrides the corresponding top-level value.

``directed`` defaults to ``True``. ``weights`` defaults to ``None``. ``out_col``
defaults to ``None`` and selects a node-result column. Supply a non-empty string
to rename it. Graph and edge results reject ``out_col``.

Node results
~~~~~~~~~~~~

All node-result columns use the input node table and preserve its frame family.

.. list-table:: Node algorithms
   :header-rows: 1
   :widths: 18 43 21 18

   * - Algorithm
     - Required and optional parameters
     - Directed and weights
     - Result column and dtype
   * - ``pagerank``
     - ``damping: float = 0.85`` in [0, 1]; ``max_iter: int = 100`` and > 0; ``tol: float = 1e-6`` and finite > 0; ``out_col: str | None = None``.
     - ``directed: bool = True``. Optional ``weights: WeightInput = None`` are finite, non-negative edge strengths; ``params.weights`` overrides the top-level value.
     - ``pagerank: float64``.
   * - ``personalized_pagerank``
     - Same PageRank options. Required ``params.personalization: Sequence[float]`` has one finite, non-negative value per node and a positive sum.
     - Same PageRank weight rules. ``directed`` selects directed or undirected edges.
     - ``personalized_pagerank: float64``.
   * - ``shortest_path``
     - Required ``params.source: Hashable`` node ID. Optional ``params.method: str = "auto"``; values: ``"auto"``, ``"FW"``, ``"D"``, ``"BF"``, ``"J"``; ``params.weights: WeightInput = None`` overrides top-level weights.
     - ``directed: bool = True``. Optional finite weights are distances; parallel edges use the lightest distance. ``"D"`` requires non-negative distances; other methods allow negatives without a negative cycle.
     - ``distance: float64`` for the source row.
   * - ``dijkstra``
     - Required ``params.source: Hashable`` node ID. Optional ``params.limit: float = inf``; must be non-negative and not NaN; ``params.weights: WeightInput = None`` overrides top-level weights.
     - ``directed: bool = True``. Optional weights are finite, non-negative distances; parallel edges use the lightest distance.
     - ``distance: float64`` for the source row.
   * - ``bellman_ford``
     - Required ``params.source: Hashable`` node ID. Optional ``params.weights: WeightInput = None`` overrides top-level weights.
     - ``directed: bool = True``. Optional finite distances may be negative if no negative cycle exists; parallel edges use the lightest distance.
     - ``distance: float64``.
   * - ``johnson``
     - Required ``params.source: Hashable`` node ID. Optional ``params.weights: WeightInput = None`` overrides top-level weights.
     - ``directed: bool = True``. Optional finite distances may be negative if no negative cycle exists; parallel edges use the lightest distance.
     - ``distance: float64``.
   * - ``floyd_warshall``
     - Required ``params.source: Hashable`` node ID. Optional ``params.weights: WeightInput = None`` overrides top-level weights.
     - ``directed: bool = True``. Optional finite distances may be negative if no negative cycle exists; parallel edges use the lightest distance.
     - ``distance: float64`` for the source row.
   * - ``connected_components``
     - No algorithm parameters. Optional ``out_col: str | None = None``.
     - ``directed: bool = True`` uses weak connectivity. ``False`` treats edges as undirected. Weights are not accepted.
     - ``labels: int64``.
   * - ``strongly_connected_components``
     - No algorithm parameters. Optional ``out_col: str | None = None``.
     - ``directed: bool = True`` uses directed strong connectivity. ``False`` treats edges as undirected. Weights are not accepted.
     - ``labels: int64``.
   * - ``breadth_first_order``
     - Required ``params.start: Hashable`` node ID. Optional ``out_col: str | None = None``.
     - ``directed: bool = True``. Weights are not accepted. Unreached nodes receive -1.
     - ``order: int64``; reached nodes receive zero-based positions.
   * - ``depth_first_order``
     - Required ``params.start: Hashable`` node ID. Optional ``out_col: str | None = None``.
     - ``directed: bool = True``. Weights are not accepted. Unreached nodes receive -1.
     - ``order: int64``; reached nodes receive zero-based positions.
   * - ``reverse_cuthill_mckee``
     - Optional ``params.symmetric_mode: bool = False`` and ``out_col: str | None = None``.
     - ``directed: bool = True`` controls adjacency construction. Weights are not accepted.
     - ``order: int64``; values form a zero-based permutation.
   * - ``degree_centrality``
     - No algorithm parameters. Optional ``out_col: str | None = None``.
     - ``directed: bool = True`` counts incoming and outgoing edges; ``False`` uses undirected degree. Weights are not accepted.
     - ``degree_centrality: float64``.
   * - ``in_degree_centrality``
     - No algorithm parameters. Optional ``out_col: str | None = None``.
     - ``directed: bool = True`` counts incoming edges; ``False`` uses undirected degree. Weights are not accepted.
     - ``in_degree_centrality: float64``.
   * - ``out_degree_centrality``
     - No algorithm parameters. Optional ``out_col: str | None = None``.
     - ``directed: bool = True`` counts outgoing edges; ``False`` uses undirected degree. Weights are not accepted.
     - ``out_degree_centrality: float64``.
   * - ``eigenvector_centrality``
     - Optional ``params.max_iter: int = 100`` and > 0; ``params.tol: float = 1e-6`` and finite > 0; ``out_col: str | None = None``.
     - ``directed: bool = True``. Optional weights are finite and non-negative.
     - ``eigenvector_centrality: float64``.
   * - ``katz_centrality``
     - Optional ``params.max_iter: int = 100`` and > 0; ``params.tol: float = 1e-6`` and finite > 0; ``params.alpha: float = 0.1`` and finite >= 0; ``params.beta: float = 1.0`` finite; ``params.normalized: bool = True``; ``out_col: str | None = None``.
     - ``directed: bool = True``. Optional weights are finite and non-negative.
     - ``katz_centrality: float64``.
   * - ``structural_rank``
     - No algorithm parameters. ``out_col`` is not accepted.
     - ``directed: bool = True``. Edge presence defines the matrix; weights are not accepted.
     - One-row node result: ``structural_rank: int64``.

Edge results
~~~~~~~~~~~~

These algorithms return edge rows. Their endpoint columns use the graph's
bound source and destination names.

.. list-table:: Edge algorithms
   :header-rows: 1
   :widths: 18 44 20 18

   * - Algorithm
     - Required and optional parameters
     - Directed and weights
     - Result columns and dtypes
   * - ``yen``
     - Required ``params.source: Hashable``, ``params.sink: Hashable``, and ``params.K: int >= 1``. Optional ``params.unweighted: bool = False``. ``out_col`` is not accepted.
     - ``directed: bool = True``. Optional finite edge distances; ``unweighted=True`` ignores them.
     - ``path_index: int64``, ``step: int64``, ``distance: float64``.
   * - ``construct_dist_matrix``
     - Required ``params.predecessors: Sequence[Sequence[int]]`` with shape ``(N, N)`` and values ``-9999`` or indices ``[0, N)``. Optional ``params.null_value: int | float = inf``. ``out_col`` is not accepted.
     - ``directed: bool = True`` controls path reconstruction. Optional ``weights`` are finite edge distances; parallel edges use the lightest distance.
     - One row per ordered node pair: ``distance: float64``.
   * - ``maximum_flow``
     - Required distinct ``params.source: Hashable`` and ``params.sink: Hashable`` node IDs. Optional ``params.method: str = "dinic"``; values: ``"dinic"`` or ``"edmonds_karp"``. ``out_col`` is not accepted.
     - Requires ``directed=True``. Optional weights are finite, non-negative integer capacities; default capacity is one.
     - ``flow: int64`` and repeated ``flow_value: int64`` on nonzero flow edges.
   * - ``laplacian``
     - Optional ``params.normed: bool = False`` and ``params.use_out_degree: bool = False``. ``out_col`` is not accepted.
     - ``directed: bool = True``. Optional weights provide adjacency values.
     - All ordered pairs with ``laplacian: float64``.
   * - ``min_weight_full_bipartite_matching``
     - Required ``params.left_nodes: Sequence[Hashable]`` with unique graph node IDs. ``out_col`` is not accepted.
     - Every edge must cross from ``left_nodes`` to the remaining nodes. Weights are required and finite. Edge direction is ignored.
     - Matched endpoint rows with ``weight: float64``.

Graph results
~~~~~~~~~~~~~

Graph results contain selected edge rows. They keep the original edge columns
and dtypes unless listed otherwise.

.. list-table:: Graph algorithms
   :header-rows: 1
   :widths: 20 45 18 17

   * - Algorithm
     - Required and optional parameters
     - Directed and weights
     - Result schema
   * - ``breadth_first_tree``
     - Required ``params.start: Hashable`` node ID. ``out_col`` is not accepted.
     - ``directed: bool = True``. Weights are not accepted.
     - Graph with traversal-tree edge rows; original edge columns and dtypes.
   * - ``depth_first_tree``
     - Required ``params.start: Hashable`` node ID. ``out_col`` is not accepted.
     - ``directed: bool = True``. Weights are not accepted.
     - Graph with traversal-tree edge rows; original edge columns and dtypes.
   * - ``minimum_spanning_tree``
     - Optional ``params.weights: WeightInput = None`` overrides top-level ``weights``. ``out_col`` is not accepted.
     - ``directed: bool = True`` is validated; the algorithm treats the graph as undirected. Weights are optional finite edge distances; absent weights equal one.
     - Graph with selected original edge rows and columns.
   * - ``reconstruct_path``
     - Required ``params.predecessors: Sequence[int]`` with length N and values ``-9999`` or indices ``[0, N)``. ``out_col`` is not accepted.
     - ``directed: bool = True``. Optional weights construct the adjacency; predecessors use node-table row order.
     - Graph with predecessor-tree edge rows and original edge columns.
   * - ``maximum_bipartite_matching``
     - Required ``params.left_nodes: Sequence[Hashable]`` with unique graph node IDs. ``out_col`` is not accepted.
     - Every edge must cross from ``left_nodes`` to remaining nodes. Weights are not accepted. Edge direction is ignored.
     - Graph with matched endpoint rows and no extra algorithm columns.

``yen`` requires SciPy 1.14.0 or newer. Path ties can vary across SciPy
versions. Node, edge, and graph results use the input frame family.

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

All 28 algorithms above support ``CALL graphistry.scipy.<alg>(...)`` for row
results and ``CALL graphistry.scipy.<alg>.write(...)`` for graph results. Node
procedures yield ``nodeId`` and their output column (or ``out_col``); edge
procedures yield ``source``, ``destination``, and their edge columns. Graph
output transforms such as ``minimum_spanning_tree`` use ``.write()``.

Pass algorithm options inside ``params`` or as flat procedure arguments.
Top-level options such as ``directed``, ``weights``, and ``out_col`` work with
either form.

.. code-block:: cypher

   CALL graphistry.scipy.pagerank({params: {damping: 0.9}})
   YIELD nodeId, pagerank
   RETURN nodeId, pagerank

Flat options also work for algorithms with required inputs:

.. code-block:: cypher

   CALL graphistry.scipy.dijkstra({source: 'a', limit: 5.0})
   YIELD nodeId, distance
   RETURN nodeId, distance

To attach results to the graph, use ``.write()``:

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
