.. _graphblas:

GraphBLAS graph algorithms
==========================

GraphBLAS expresses graph work as sparse matrix operations on CPU. Graphistry
maps bound node IDs to dense temporary indices, builds a sparse adjacency
matrix, and maps results back to the original node IDs and dataframe family.
The base ``python-graphblas`` package provides PageRank and triangle counts.
The optional ``graphblas-algorithms`` package adds centrality, clustering,
reciprocity, and graph predicates. Its options follow NetworkX function
conventions.
Version 2023.10.0 of ``graphblas-algorithms`` installs SciPy. See :doc:`scipy`
for the broader ``csgraph`` catalog. Runtime varies with graph size, density,
algorithm, and SuiteSparse build.

Install the optional dependency:

.. code-block:: console

   pip install 'graphistry[graphblas]'

Algorithms and parameters
-------------------------

The public signature is::

   compute_graphblas(
       alg: str,
       out_col: str | None = None,
       directed: bool | None = None,
       damping: float = 0.85,
       max_iter: int = 100,
       tol: float = 1e-6,
       weights: WeightInput | None = None,
       params: Mapping[str, object] | None = None,
   )

``WeightInput`` is ``str | Sequence[float] | np.ndarray | pandas.Series |
ArrowConvertibleSeries | None``. A string selects a bound edge column; a sequence or
series supplies one value per edge. ``params.weights`` is supported for
PageRank and other algorithms that expose a weight option, but cannot be set
alongside top-level ``weights``. Node IDs in ``params`` are original bound node
IDs, not temporary matrix indices. The adapter accepts the per-algorithm keys
listed below and rejects unknown keys.

``directed`` defaults to ``True`` for directed algorithms and ``False`` for
the algorithms marked undirected below. An explicit value overrides a default
unless that algorithm requires one mode. PageRank's ``damping``, ``max_iter``,
``tol`` and ``weights`` can be passed at top level or in ``params``; values in
``params`` take precedence. Other per-algorithm options go in ``params``.
``out_col`` defaults to the algorithm name (or the named default shown below)
for single-column results. Multi-column results and graph transforms reject it.

Undirected defaults apply to ``triangles``, ``total_triangles``,
``node_connected_component``, ``connected_components``, ``common_neighbors``,
``jaccard``, ``core_number``, ``clustering``, ``square_clustering``,
``average_clustering``, ``transitivity``, all eight cut and expansion metrics,
``adjacency_matrix``, ``laplacian_matrix``, ``normalized_laplacian_matrix``,
``modularity_matrix``, ``bethe_hessian_matrix``, ``is_connected``,
``is_dominating_set``, and ``k_truss``. Other algorithms default to directed.
Triangles, total triangles, square clustering, node connected components,
connected components, common neighbors, Jaccard, core numbers, and k-truss
require ``directed=False``. ``modularity_matrix`` and
``bethe_hessian_matrix`` require ``directed=False``;
``directed_modularity_matrix`` and ``tournament_matrix`` require
``directed=True``.

Node results
~~~~~~~~~~~~

Node results retain the input node table and frame family. Unless noted, the
column defaults to the algorithm name and can be renamed with ``out_col``.

.. list-table:: Per-node result algorithms
   :header-rows: 1
   :widths: 30 42 28

   * - Algorithm
     - Required and optional parameters
     - Output column and dtype
   * - ``pagerank``
     - Optional ``damping: float = 0.85`` in [0, 1], ``max_iter: int = 100`` > 0, ``tol: float = 1e-6`` finite and > 0, and ``weights: WeightInput = None``. ``params`` may override top-level values.
     - ``pagerank: float64``
   * - ``personalized_pagerank``
     - Required ``params.personalization: Mapping[Hashable, float]``; non-empty, finite, non-negative values with positive sum. Same PageRank options.
     - ``personalized_pagerank: float64``
   * - ``triangles``
     - No algorithm parameters or weights; requires ``directed=False``.
     - ``triangles: int64``
   * - ``degree_centrality``, ``in_degree_centrality``, ``out_degree_centrality``
     - No algorithm parameters. Optional weights are ignored by these degree routines.
     - Corresponding algorithm-named column: ``float64``
   * - ``eigenvector_centrality``
     - Optional ``params.max_iter: int = 100`` > 0, ``params.tol: float = 1e-6`` finite and > 0, and ``params.nstart: Sequence[float] | None = None`` in node-table order.
     - ``eigenvector_centrality: float64``
   * - ``katz_centrality``
     - Optional ``params.alpha: float = 0.1``, ``params.beta: float | Sequence[float] = 1.0``, ``params.max_iter: int = 1000`` > 0, ``params.tol: float = 1e-6`` finite and > 0, ``params.nstart: Sequence[float] | None = None`` in node-table order, and ``params.normalized: bool = True``. A supplied vector has one value per node.
     - ``katz_centrality: float64``
   * - ``betweenness_centrality``
     - Optional ``params.normalized: bool = True`` and ``params.endpoints: bool = False``; ``True`` endpoints is unsupported. Optional finite, strictly positive weights.
     - ``betweenness_centrality: float64``
   * - ``clustering``, ``square_clustering``
     - Optional ``params.weighted: bool = False``; weights supply values used only when weighted is true. ``square_clustering`` is unweighted and requires ``directed=False``.
     - Corresponding algorithm-named column: ``float64``
   * - ``reciprocity``
     - No algorithm parameters; edge weights are not used.
     - ``reciprocity: float64``
   * - ``single_source_bellman_ford_path_length``
     - Required ``params.source: Hashable``. Optional ``params.cutoff: int | float | None = None``; a supplied cutoff must be finite.
     - ``single_source_bellman_ford_path_length: float64``
   * - ``ancestors``, ``descendants``
     - Required ``params.source: Hashable``.
     - Corresponding algorithm-named column: ``bool``
   * - ``descendants_at_distance``
     - Required ``params.source: Hashable`` and ``params.distance: int >= 0``. Weights are not accepted.
     - ``descendants_at_distance: bool``
   * - ``node_connected_component``
     - Required ``params.n: Hashable``; requires ``directed=False`` and rejects weights.
     - ``node_connected_component: bool``
   * - ``isolates``
     - No algorithm parameters.
     - ``isolates: bool``
   * - ``lowest_common_ancestor``
     - Required ``params.node1: Hashable`` and ``params.node2: Hashable`` in a DAG. Optional ``params.default: Hashable | None = None``. Requires ``directed=True``; rejects weights.
     - ``lowest_common_ancestor: bool``
   * - ``node_boundary``
     - Required ``params.nbunch1: Collection[Hashable]``. Optional ``params.nbunch2: Collection[Hashable] | None = None`` and ``params.mask: Collection[Hashable] | None = None``. Weights are not accepted.
     - ``node_boundary: bool``
   * - ``common_neighbors``
     - Required ``params.u: Hashable`` and ``params.v: Hashable``; requires ``directed=False`` and rejects weights.
     - ``common_neighbors: bool``
   * - ``connected_components``
     - No algorithm parameters; requires ``directed=False`` and rejects weights.
     - ``connected_components: int64``
   * - ``bfs_layers``
     - Required ``params.sources: Hashable | Collection[Hashable]``; weights are not accepted.
     - ``bfs_layers: int64``; unreachable nodes use -1
   * - ``single_source_shortest_path_length``
     - Required ``params.source: Hashable``. Optional ``params.cutoff: int | None = None`` with cutoff >= 0. Weights are not accepted.
     - ``single_source_shortest_path_length: int64``; unreachable/beyond-cutoff nodes use -1
   * - ``single_target_shortest_path_length``
     - Required ``params.target: Hashable``. Optional ``params.cutoff: int | None = None`` with cutoff >= 0. Weights are not accepted.
     - ``single_target_shortest_path_length: int64``; unreachable/beyond-cutoff nodes use -1
   * - ``bellman_ford_path``
     - Required ``params.source: Hashable`` and ``params.target: Hashable``. Finite weights may be negative if no reachable negative cycle exists.
     - ``bellman_ford_path: int64``; path nodes receive zero-based positions, other nodes -1
   * - ``core_number``
     - No algorithm parameters; requires ``directed=False`` and rejects weights.
     - ``core_number: int64``
   * - ``hits``
     - No algorithm parameters or weights; rejects ``out_col`` because it returns two columns.
     - ``hubs: float64``, ``authorities: float64``

Edge results
~~~~~~~~~~~~

Pair-result algorithms return synthetic edge rows in the graph's current node
order. Dense pair outputs are limited to 1,000,000 rows. A single-column edge
result can be renamed with ``out_col``.

.. list-table:: Pair and boundary result algorithms
   :header-rows: 1
   :widths: 31 43 26

   * - Algorithm
     - Required and optional parameters; directed/weight rules
     - Output edge columns and dtypes
   * - ``all_pairs_shortest_path_length``
     - Optional ``params.cutoff: int | None = None`` >= 0. Requires ``directed=True``; unweighted only.
     - ``all_pairs_shortest_path_length: int64``; unreachable/beyond-cutoff pairs use -1
   * - ``jaccard``
     - Required ``params.ebunch: Sequence[tuple[Hashable, Hashable]]`` of distinct existing node IDs; up to 1,000,000 pairs. Requires ``directed=False``; unweighted.
     - ``jaccard: float64``
   * - ``floyd_warshall``
     - No algorithm parameters. Optional finite, non-negative weights. Dense output limit applies.
     - ``floyd_warshall: float64``; unreachable pairs use +inf
   * - ``all_pairs_bellman_ford_path_length``
     - No algorithm parameters. Optional finite weights may be negative if there is no negative cycle. Dense output limit applies.
     - ``all_pairs_bellman_ford_path_length: float64``; unreachable pairs use +inf
   * - ``google_matrix``
     - Optional ``params.alpha: float = 0.85`` in [0, 1], ``params.personalization: Mapping[Hashable, float] | None = None``, and ``params.dangling: Mapping[Hashable, float] | None = None``. Weight and map values must be finite and non-negative; each supplied map must have positive sum.
     - ``google_matrix: float64``
   * - ``tournament_matrix``
     - No algorithm parameters or weights; requires ``directed=True`` and a directed tournament.
     - ``tournament_matrix: float64``
   * - ``adjacency_matrix``
     - No algorithm parameters. Optional ``weights: WeightInput = None`` selects weighted output; default is undirected.
     - ``adjacency_matrix: float64``
   * - ``laplacian_matrix``, ``normalized_laplacian_matrix``
     - No algorithm parameters. Optional finite ``weights: WeightInput = None``; default is undirected.
     - Corresponding algorithm-named column: ``float64``
   * - ``modularity_matrix``
     - No algorithm parameters. Optional finite ``weights: WeightInput = None``; requires ``directed=False``.
     - ``modularity_matrix: float64``
   * - ``directed_modularity_matrix``
     - No algorithm parameters. Optional finite ``weights: WeightInput = None``; requires ``directed=True``.
     - ``directed_modularity_matrix: float64``
   * - ``bethe_hessian_matrix``
     - Optional ``params.r: float | None = None``. Requires ``directed=False``; weights are not accepted.
     - ``bethe_hessian_matrix: float64``
   * - ``floyd_warshall_predecessor_and_distance``
     - No algorithm parameters. Optional finite, non-negative weights. Rejects ``out_col`` because it returns two columns.
     - ``predecessor_index: int64``, ``distance: float64``
   * - ``edge_boundary``
     - Required ``params.nbunch1: Collection[Hashable]``. Optional ``params.nbunch2: Collection[Hashable] | None = None`` and ``params.is_weighted: bool = False``. ``is_weighted=True`` and edge weights are not accepted.
     - Selected original edge rows and columns; original dtypes

Graph metric results
~~~~~~~~~~~~~~~~~~~~

Each graph metric is a one-row result. It contains a synthetic node ID named
``__graph_metric__`` with dtype ``string`` and the value column shown below.
Use ``out_col`` to rename a single value column.

.. list-table:: Scalar graph metrics
   :header-rows: 1
   :widths: 35 43 22

   * - Algorithm
     - Required and optional parameters; directed/weight rules
     - Value column and dtype
   * - ``average_clustering``
     - Optional ``params.count_zeros: bool = True`` and ``params.weighted: bool = False``; weights supply values used only when weighted is true.
     - ``average_clustering: float64``
   * - ``transitivity``, ``s_metric``
     - No algorithm parameters; edge weights are not used.
     - Corresponding algorithm-named column: ``float64``
   * - ``efficiency``
     - Required ``params.u: Hashable`` and ``params.v: Hashable``.
     - ``efficiency: float64``
   * - ``overall_reciprocity``
     - No algorithm parameters.
     - ``overall_reciprocity: float64``
   * - ``mutual_weight``
     - Required ``params.u: Hashable`` and ``params.v: Hashable`` select the node pair. Optional weights select edge values.
     - ``mutual_weight: float64``
   * - ``bellman_ford_path_length``
     - Required ``params.source: Hashable`` and ``params.target: Hashable``. Finite weights may be negative if no path-reachable negative cycle exists.
     - ``bellman_ford_path_length: float64``
   * - ``cut_size``, ``normalized_cut_size``, ``conductance``, ``edge_expansion``, ``mixing_expansion``
     - Required ``params.S: Collection[Hashable]``; optional ``params.T: Collection[Hashable] | None = None`` defaults to the complement. ``cut_size`` also accepts ``params.is_weighted: bool | None = None`` when it matches the top-level ``weights`` argument. Only ``cut_size`` accepts weights.
     - Corresponding algorithm-named column: ``float64``
   * - ``volume``
     - Required ``params.S: Collection[Hashable]``. Optional ``params.weighted: bool | None = None`` must match whether top-level ``weights`` is supplied.
     - ``volume: float64``
   * - ``node_expansion``, ``boundary_expansion``
     - Required ``params.S: Collection[Hashable]``; unweighted.
     - Corresponding algorithm-named column: ``float64``
   * - ``total_triangles``
     - No algorithm parameters or weights; requires ``directed=False``.
     - ``total_triangles: int64``
   * - ``number_of_isolates``
     - No algorithm parameters.
     - ``number_of_isolates: int64``
   * - ``inter_community_edges``, ``intra_community_edges``
     - Required ``params.partition: Sequence[Collection[Hashable]]`` of disjoint communities covering every graph node exactly once.
     - Corresponding algorithm-named column: ``int64``
   * - ``is_simple_path``
     - Required ``params.nodes: Sequence[Hashable]``; unknown IDs produce ``False``.
     - ``is_simple_path: bool``
   * - ``has_path``
     - Required ``params.source: Hashable`` and ``params.target: Hashable``.
     - ``has_path: bool``
   * - ``is_isolate``
     - Required ``params.n: Hashable``.
     - ``is_isolate: bool``
   * - ``is_dominating_set``
     - Required ``params.nbunch: Collection[Hashable]``; requires ``directed=False``.
     - ``is_dominating_set: bool``
   * - ``is_connected``
     - No algorithm parameters; defaults to undirected.
     - ``is_connected: bool``
   * - ``is_weakly_connected``
     - No algorithm parameters; defaults to directed.
     - ``is_weakly_connected: bool``
   * - ``is_regular``
     - No algorithm parameters.
     - ``is_regular: bool``
   * - ``is_k_regular``
     - Required ``params.k: int >= 0``.
     - ``is_k_regular: bool``
   * - ``is_tournament``
     - No algorithm parameters; directed graph predicate.
     - ``is_tournament: bool``
   * - ``is_triad``
     - No algorithm parameters.
     - ``is_triad: bool``
   * - ``negative_edge_cycle``
     - No algorithm parameters. Optional finite edge weights may be negative.
     - ``negative_edge_cycle: bool``

Graph results
~~~~~~~~~~~~~

These algorithms return graph-shaped results and reject ``out_col``. Unless
noted, they preserve selected original node and edge rows and their columns.

.. list-table:: Graph transforms
   :header-rows: 1
   :widths: 25 45 30

   * - Algorithm
     - Required and optional parameters; directed/weight rules
     - Result
   * - ``ego_graph``
     - Required ``params.n: Hashable``. Optional ``params.radius: int | float = 1``, ``params.center: bool = True``, ``params.undirected: bool = False``. Pass edge weights through ``weights`` for weighted radius; do not also pass ``params.distance``.
     - Induced subgraph around the selected node
   * - ``k_truss``
     - Required ``params.k: int >= 2``. Requires ``directed=False``; weights are not accepted.
     - Edges in the requested truss
   * - ``complement``
     - No algorithm parameters or weights. Uses the selected directed mode; output is limited to 1,000,000 edges.
     - Graph of absent edges
   * - ``reverse``
     - No algorithm parameters or weights.
     - Graph with reversed directed edges

The adapter exposes 76 algorithms. Its optional high-level routines require
``graphblas-algorithms==2023.10.0`` (installed by the GraphBLAS extra on Python
3.9+); PageRank, triangles, and matrix conversion use ``python-graphblas``.
The binary graph operators ``compose``, ``difference``, ``disjoint_union``,
``full_join``, ``intersection``, ``symmetric_difference``, and ``union`` are
not exposed because they require a second graph input. Likewise,
``fast_could_be_isomorphic`` and ``faster_could_be_isomorphic`` compare two
graphs and are not exposed by this single-graph adapter.

Triangle counts treat the graph as simple and undirected. Parallel edges and
self-loops do not increase the count. Results keep pandas, Polars, or cuDF
node and edge frames. Polars calls use the native Polars graph path.

Output and graph semantics
--------------------------

PageRank adds a float64 node column named ``pagerank`` by default. Personalized
PageRank uses ``params.personalization`` as a non-empty dictionary of original
node IDs and preference weights. It adds ``personalized_pagerank`` by default.
Triangle counts add an int64 column named ``triangles``. Set ``out_col`` to choose
another name. PageRank rejects an output name that matches the node ID or an
edge endpoint column.

PageRank follows edge direction by default. Set ``directed=False`` to treat
edges as undirected. Weights are strengths, and parallel weights are summed
before PageRank runs. Self-loops remain in the PageRank adjacency matrix.
Triangle counts, ``total_triangles``, and square clustering reject weights and
``directed=True``. Invalid PageRank weights raise ``ValueError``.

Shortest-path algorithms, weighted betweenness, weighted ``ego_graph``, and
``negative_edge_cycle`` read weights as distances. When edges are parallel, only
the lightest one counts, as in the SciPy shortest-path algorithms.

The table records per-algorithm output shape and the semantics specific to this
adapter. Parameter types, defaults, and additional validation are in the
algorithm tables above.

.. list-table:: Algorithm outputs and graph semantics
   :header-rows: 1
   :widths: 20 25 26 29

   * - Algorithm
     - Result and dtype
     - Required parameters
     - Constraints
   * - ``hits``
     - Two float64 node columns: ``hubs`` and ``authorities``
     - None
     - Rejects ``out_col`` and edge weights.
   * - ``k_truss``
     - Graph containing the edges in the requested truss
     - ``params.k``
     - ``k >= 2``; ``directed=False`` by default and required; rejects weights and ``out_col``.
   * - ``is_connected``, ``is_weakly_connected``, ``is_regular``, ``is_k_regular``
     - One boolean graph-metric row
     - ``params.k`` for ``is_k_regular``; none for the others
     - ``is_connected`` defaults to undirected; ``is_weakly_connected`` defaults to directed.
   * - ``degree_centrality``, ``in_degree_centrality``, ``out_degree_centrality``, ``eigenvector_centrality``, ``katz_centrality``, ``betweenness_centrality``, ``clustering``
     - Corresponding float64 node column
     - As listed in the Per-node result algorithms table above
     - Centrality and clustering scores are node columns.
   * - ``average_clustering``
     - One float64 graph-metric row
     - Optional ``params.count_zeros`` and ``params.weighted``
     - Weights are used only when ``weighted=True``.
   * - ``transitivity``, ``s_metric``
     - One float64 graph-metric row per algorithm
     - None
     - Edge weights are not used.
   * - ``efficiency``
     - One float64 graph-metric row
     - ``params.u``, ``params.v``
     - Node parameters are original node IDs.
   * - ``has_path``
     - One boolean graph-metric row
     - ``params.source``, ``params.target``
     - Node parameters are original node IDs.
   * - ``overall_reciprocity``
     - One float64 graph-metric row: fraction of directed edges with a reverse edge
     - None
     - —
   * - ``mutual_weight``
     - One float64 graph-metric row: sum of both edge values
     - ``params.u``, ``params.v``
     - ``weights`` selects edge values.
   * - ``reciprocity``
     - One float64 score per node
     - None
     - Defined for a directed graph.
   * - ``is_simple_path``
     - One boolean graph-metric row
     - ``params.nodes``
     - Checks a sequence of original node IDs; unknown IDs return ``False``.
   * - ``descendants_at_distance``
     - Boolean node column marking nodes at the requested distance from the source
     - ``params.source``, non-negative ``params.distance``
     - Rejects weighted calls.
   * - ``square_clustering``
     - One float64 score per node
     - None
     - Unweighted and undirected; rejects weights and ``directed=True``.
   * - ``total_triangles``
     - One int64 graph-metric row with the undirected triangle count
     - None
     - Rejects weights and ``directed=True``.
   * - ``node_connected_component``
     - Boolean node column marking membership in the selected component
     - ``params.n``
     - ``n`` is an original node ID and must exist; unweighted and undirected.
   * - ``common_neighbors``
     - Boolean node column marking nodes adjacent to both selected nodes
     - ``params.u``, ``params.v``
     - IDs must exist; unweighted and undirected.
   * - ``jaccard``
     - One edge row per candidate pair with a float64 score
     - ``params.ebunch``
     - Unweighted and undirected; at most 1,000,000 candidate pairs.
   * - ``core_number``
     - Int64 node column
     - None
     - Unweighted and undirected.
   * - ``connected_components``
     - Int64 node column with contiguous deterministic labels
     - None
     - Undirected. Labels follow first unassigned dense-node order; only equality within a component is meaningful.
   * - ``bfs_layers``
     - Directed BFS layer in an int64 node column; unreachable nodes use ``-1``
     - ``params.sources``: one node ID or a collection of node IDs
     - Directed and unweighted.
   * - ``single_source_shortest_path_length``
     - Int64 node distance column; unreachable or beyond-cutoff nodes use ``-1``
     - ``params.source``; optional non-negative integer ``params.cutoff``
     - Directed and unweighted; rejects edge weights.
   * - ``single_target_shortest_path_length``
     - Int64 node distance column; unreachable or beyond-cutoff nodes use ``-1``
     - ``params.target``; optional non-negative integer ``params.cutoff``
     - Directed and unweighted; rejects edge weights.
   * - ``all_pairs_shortest_path_length``
     - Edge table with one directed row per ordered node pair and an int64 distance; unreachable or beyond-cutoff pairs use ``-1``
     - Optional non-negative integer ``params.cutoff``
     - Unweighted; at most 1,000,000 output pairs.
   * - ``all_pairs_bellman_ford_path_length``
     - Directed pair-edge table with float64 distance; unreachable pairs use positive infinity
     - None
     - Finite directed weights, including negative weights when no negative cycle exists; pass via ``weights`` (not ``params.weight``); at most 1,000,000 pairs.
   * - ``floyd_warshall``
     - Edge table with all-pairs float64 distance; unreachable pairs use positive infinity
     - None
     - Unweighted or non-negative weights; at most 1,000,000 output pairs.
   * - ``floyd_warshall_predecessor_and_distance``
     - Pair-edge table with int64 ``predecessor_index`` and float64 ``distance``
     - None
     - Predecessor is the zero-based position of the previous node in the bound node table; ``-1`` means none. Unweighted or non-negative weights; rejects ``out_col``; at most 1,000,000 pairs.
   * - ``google_matrix``
     - Directed pair-edge table with a float64 transition value for every ordered node pair
     - Optional ``params.alpha``; optional ``params.personalization`` and ``params.dangling`` maps
     - ``alpha`` finite in ``[0, 1]``; maps use original node IDs and finite non-negative weights with positive totals. Edge weights come through ``weights`` and must be finite and non-negative. At most 1,000,000 pairs.
   * - ``tournament_matrix``
     - Float64 directed pair matrix: ``1`` for an edge, ``-1`` for its reverse, ``0`` on the diagonal
     - None
     - Input must be a directed tournament with exactly one edge per distinct pair; no weights; at most 1,000,000 pairs.
   * - ``node_boundary``
     - Boolean node column marking neighbors outside the selected collection
     - ``params.nbunch1``; optional ``params.mask``
     - Uses original node IDs; rejects edge weights.
   * - ``edge_boundary``
     - Graph containing the selected boundary edges
     - ``params.nbunch1``; optional ``params.nbunch2``
     - Uses original node IDs; preserves original edge rows and attributes; rejects edge weights.
   * - ``single_source_bellman_ford_path_length``
     - Float64 node distances; unreachable nodes use positive infinity
     - ``params.source``; optional finite numeric ``params.cutoff``
     - Directed weighted graph; finite numeric weights may be negative if no reachable negative cycle exists.
   * - ``bellman_ford_path``
     - Int64 node column with each path node's zero-based position; other nodes use ``-1``
     - ``params.source``, ``params.target``
     - Directed edge weights; raises the upstream no-path or negative-cycle error when applicable.
   * - ``bellman_ford_path_length``
     - One float64 graph-metric row with the weighted source-to-target distance
     - ``params.source``, ``params.target``
     - Directed edge weights; raises the upstream no-path or negative-cycle error when applicable.
   * - ``negative_edge_cycle``
     - One boolean graph-metric row
     - None
     - Indicates whether the weighted graph contains a negative-weight cycle.
   * - ``complement``
     - Graph of absent edges
     - None
     - Rejects weights and ``out_col``; follows the selected directed mode; limited to 1,000,000 edges.
   * - ``reverse``
     - Graph with reversed directed edges
     - None
     - Rejects weights and ``out_col``; preserves the bound node table.
   * - ``number_of_isolates``
     - One int64 graph-metric row
     - None
     - Counts nodes with no incident edges.
   * - ``inter_community_edges``, ``intra_community_edges``
     - One int64 graph-metric row per algorithm
     - ``params.partition``
     - Disjoint original-ID collections must cover every node exactly once; incomplete, overlapping, or unknown-node partitions are rejected.
   * - ``cut_size``, ``normalized_cut_size``, ``conductance``, ``edge_expansion``, ``mixing_expansion``
     - One float64 graph-metric row per algorithm
     - ``params.S``; optional ``params.T``
     - ``S`` and ``T`` use original node IDs; only ``cut_size`` accepts ``weights``; others reject weights.
   * - ``volume``
     - One float64 graph-metric row
     - ``params.S``
     - Original node IDs; ``weights`` selects weighted mode.
   * - ``node_expansion``, ``boundary_expansion``
     - One float64 graph-metric row per algorithm
     - ``params.S``
     - Unweighted; rejects weights.
   * - ``isolates``
     - Boolean node column marking nodes with no incident edges
     - None
     - —
   * - ``is_isolate``
     - One boolean graph-metric row
     - ``params.n``
     - ``n`` is an original node ID.
   * - ``is_dominating_set``
     - One boolean graph-metric row: whether every node is in the set or adjacent to a member
     - ``params.nbunch``
     - Uses an unweighted undirected graph.
   * - ``ancestors``, ``descendants``
     - Boolean node columns marking nodes reachable upstream or downstream
     - ``params.source``
     - Omit the source node from results.
   * - ``lowest_common_ancestor``
     - Boolean node column marking the selected common ancestor
     - ``params.node1``, ``params.node2``; optional ``params.default``
     - Requires a directed acyclic graph; if none exists, all values are false unless ``default`` is supplied. Rejects weights and explicit ``directed=False``.

Scope exclusions
----------------

``score_sequence`` is not exposed: it returns a sorted degree sequence without
node identifiers, so attaching its entries as node values would invent a
node-to-score mapping and lose the upstream result contract. Graph generators,
GraphBLAS matrix/vector primitives, and NetworkX dispatch registration are
implementation helpers rather than graph procedures.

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

All 76 algorithms above are available as ``CALL graphistry.graphblas.<alg>(...)``
procedures. Row-producing calls return rows; use ``CALL
graphistry.graphblas.<alg>.write(...)`` to attach results to the graph. Pass
algorithm options inside ``params`` or as flat arguments. Top-level options
such as ``directed``, ``weights``, and ``out_col`` work with either form.

Node procedures yield ``nodeId`` and the output columns listed in the table, or
the column names supplied through ``out_col``. Edge procedures yield
``source``, ``destination``, and their table's edge columns; ``edge_boundary``
preserves the selected original edge rows. Graph metrics return one row with
``nodeId`` equal to ``__graph_metric__`` and the metric column listed in the
table. Graph-result procedures, including graph-only transformations such as
``k_truss``, ``complement``, ``reverse``, and ``ego_graph``, use ``.write()``.

.. code-block:: cypher

   CALL graphistry.graphblas.pagerank({directed: false, params: {damping: 0.9}})
   YIELD nodeId, pagerank RETURN nodeId, pagerank

To store triangle counts on the graph, run a separate query:

.. code-block:: cypher

   CALL graphistry.graphblas.triangles.write({directed: false})

.. code-block:: cypher

   CALL graphistry.graphblas.degree_centrality() YIELD nodeId, degree_centrality
   RETURN nodeId, degree_centrality

.. code-block:: cypher

   CALL graphistry.graphblas.reciprocity.write()

.. code-block:: cypher

   CALL graphistry.graphblas.overall_reciprocity()
   YIELD nodeId, overall_reciprocity
   RETURN nodeId, overall_reciprocity

.. code-block:: cypher

   CALL graphistry.graphblas.k_truss.write({directed: false, params: {k: 3}})

Python can run these procedures through ``g.gfql("CALL ...")``.

API reference
-------------

.. automodule:: graphistry.plugins.graphblas
   :members:
   :undoc-members:
   :show-inheritance:

.. autodata:: graphistry.plugins.graphblas.compute_algs
