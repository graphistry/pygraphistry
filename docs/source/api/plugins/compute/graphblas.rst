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
Version 2023.10.0 requires Python 3.9 or newer and installs SciPy. The base
PageRank and triangle routines remain available on Python 3.8. See :doc:`scipy`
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
     - Required ``params.nbunch1: Collection[Hashable]``. Optional ``params.mask: Collection[Hashable] | None = None``. Weights are not accepted.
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
     - Required ``params.nbunch1: Collection[Hashable]``. Optional ``params.nbunch2: Collection[Hashable] | None = None``. Weights are not accepted.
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
     - Required ``params.u: Hashable`` and ``params.v: Hashable``. Optional weights select edge values.
     - ``mutual_weight: float64``
   * - ``bellman_ford_path_length``
     - Required ``params.source: Hashable`` and ``params.target: Hashable``. Finite weights may be negative if no path-reachable negative cycle exists.
     - ``bellman_ford_path_length: float64``
   * - ``cut_size``, ``normalized_cut_size``, ``conductance``, ``edge_expansion``, ``mixing_expansion``
     - Required ``params.S: Collection[Hashable]``; optional ``params.T: Collection[Hashable] | None = None`` defaults to the complement. Only ``cut_size`` accepts weights.
     - Corresponding algorithm-named column: ``float64``
   * - ``volume``
     - Required ``params.S: Collection[Hashable]``. Optional weights select weighted mode.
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
Triangle
counts add an int64 column named ``triangles``. Set ``out_col`` to choose
another name. PageRank rejects an output name that matches the node ID or an
edge endpoint column.
``hits`` adds float64 node columns named ``hubs`` and ``authorities``; it does
not accept ``out_col`` or edge weights.

PageRank follows edge direction by default. Set ``directed=False`` to treat
edges as undirected. Weights are strengths, and parallel weights are summed
before PageRank runs. Self-loops remain in the PageRank adjacency matrix.
Triangle counts, ``total_triangles``, and square clustering reject weights and
``directed=True``. Invalid PageRank
weights raise ``ValueError``.

``k_truss`` requires ``params.k`` and ``directed=False``; it returns a graph
containing the edges in the requested truss. It requires ``k >= 2``, rejects
weights and ``out_col``, and defaults to ``directed=False``. Connectivity and regularity
predicates return one graph-metric row. Centrality and clustering scores are
node columns; ``average_clustering``, ``transitivity``, ``s_metric``,
``efficiency``, ``has_path``, ``overall_reciprocity``, and ``mutual_weight``
are graph metrics. ``has_path`` requires
``params.source`` and ``params.target`` node IDs. ``efficiency`` requires
``params.u`` and ``params.v`` node IDs. ``mutual_weight`` also requires
``params.u`` and ``params.v`` node IDs. ``reciprocity`` adds a float64 score
for each node in a directed graph. ``is_simple_path`` checks whether
``params.nodes`` is a simple path of original node IDs.
``descendants_at_distance`` adds a boolean node column for the nodes at the
requested non-negative distance from ``params.source``. It rejects weighted
calls. ``square_clustering`` returns one float64 score per node and is
unweighted and undirected. ``total_triangles`` returns the graph's undirected
triangle count as an int64 graph-metric row.
``node_connected_component`` takes an original node ID in ``params.n`` and
adds a boolean column marking membership in that node's connected component.
It is unweighted and undirected; the selected node must exist in the graph.
``common_neighbors`` takes existing original node IDs in ``params.u`` and
``params.v`` and marks every node adjacent to both with a boolean value. It
requires an unweighted undirected graph.
``jaccard`` scores the supplied candidate pairs from ``params.ebunch``. It
returns one edge row per pair, rejects weights and directed graphs, and limits
the candidate list to one million pairs.
``core_number`` adds each node's core number as an int64 column. It requires an
unweighted undirected graph.
``connected_components`` adds an int64 node column with contiguous deterministic
labels for undirected connected components. Labels follow the first unassigned
dense node order; only equality of labels within a component is meaningful.
``bfs_layers`` takes ``params.sources`` as one node ID or a collection of node
IDs and adds the directed unweighted BFS layer for each reachable node; nodes
not reached from any source use ``-1``.
``single_source_shortest_path_length`` takes ``params.source`` and an optional
non-negative integer ``params.cutoff``. It adds an int64 distance column for
the directed, unweighted graph; nodes beyond the cutoff and unreachable nodes
use ``-1``. It rejects edge weights.
``single_target_shortest_path_length`` takes ``params.target`` and the same
optional cutoff. It adds int64 distances along directed paths ending at the
target, using ``-1`` for unreachable or beyond-cutoff nodes, and rejects edge
weights.
``all_pairs_shortest_path_length`` returns an edge table with one directed pair
for every ordered node pair and an int64 distance column; unreachable and
beyond-cutoff pairs use ``-1``. It accepts an optional non-negative integer
``params.cutoff``, rejects weights, and is limited to 1,000,000 output pairs.
``all_pairs_bellman_ford_path_length`` returns directed pair edges with a
float64 distance column and positive infinity for unreachable pairs. It
supports finite weighted directed edges, including negative weights when no
negative cycle exists, and is limited to 1,000,000 output pairs. Supply weights
through the ``weights`` argument; ``params.weight`` is not supported.
``floyd_warshall`` returns an edge table with an all-pairs float64 distance
column, using positive infinity for unreachable pairs. It supports unweighted
graphs or non-negative edge weights and is limited to 1,000,000 output pairs.
``floyd_warshall_predecessor_and_distance`` returns pair edges with int64
``predecessor_index`` and float64 ``distance`` columns. A predecessor index is
the zero-based position of the preceding node in the bound node table; ``-1``
means no predecessor. It accepts unweighted or non-negative weighted graphs,
rejects ``out_col``, and has the same pair limit.
``google_matrix`` returns directed pair edges with a float64 transition value
for every ordered node pair. It accepts an optional finite ``params.alpha`` in
``[0, 1]`` and optional ``params.personalization`` or ``params.dangling`` maps
from original node IDs to finite, non-negative weights with positive totals.
Pass edge weights through ``weights``; negative or non-finite edge weights are
rejected. The dense result is limited to 1,000,000 node pairs.
``tournament_matrix`` returns a float64 directed pair matrix with values ``1``
for an edge, ``-1`` for its reverse, and ``0`` on the diagonal. The input must
be a directed tournament (exactly one edge for each distinct node pair); edge
weights are not accepted. Its output is limited to 1,000,000 node pairs.
``node_boundary`` takes ``params.nbunch1`` and returns a boolean node column
marking the nodes adjacent to that collection, excluding the collection itself.
``edge_boundary`` takes ``params.nbunch1`` and an optional ``params.nbunch2``
and returns the selected boundary edges as a graph, preserving their original
edge rows and attributes. Both accept original node IDs and reject edge weights.
``single_source_bellman_ford_path_length`` takes ``params.source`` and adds
float64 weighted distances in a directed graph, using positive infinity for
unreachable nodes. It accepts finite numeric edge weights, including negative
weights when there is no reachable negative cycle; an optional finite numeric
``params.cutoff`` limits distance exploration.
``bellman_ford_path`` takes ``params.source`` and ``params.target`` and adds an
int64 node column containing each path node's zero-based position, with ``-1``
for nodes outside the path. ``bellman_ford_path_length`` returns the weighted
source-to-target distance as a float64 graph metric. Both use directed edge
weights and raise the upstream no-path or negative-cycle error when applicable.
``negative_edge_cycle`` returns a boolean graph metric indicating whether the
weighted graph contains a negative-weight cycle.
``complement`` and ``reverse`` return graph transforms without ``out_col``;
both reject weights in this adapter. ``complement`` adds absent edges and
``reverse`` reverses directed edges while preserving the bound node table.
``number_of_isolates`` returns the count of nodes with no incident edges as an
int64 graph-metric row.
``inter_community_edges`` and ``intra_community_edges`` take
``params.partition`` as a collection of disjoint node collections covering
every node exactly once. The collections contain original Graphistry node IDs;
each procedure returns the corresponding edge count as an int64 graph-metric
row. An incomplete, overlapping, or unknown-node partition is rejected.
``cut_size``, ``normalized_cut_size``, ``conductance``, ``edge_expansion``, and
``mixing_expansion`` take an original-ID collection in ``params.S`` and an
optional second collection in ``params.T``. ``volume``, ``node_expansion``,
and ``boundary_expansion`` take ``params.S``. The output is a float64
graph-metric row. ``weights`` controls weighted mode for ``cut_size`` and
``volume``; the other cut metrics are unweighted and reject weights.
``isolates`` adds a boolean node column marking nodes with no incident edges.
``is_isolate`` takes an original node ID in ``params.n`` and returns a boolean
graph-metric row indicating whether that node has no incident edges.
``is_dominating_set`` takes a node collection in ``params.nbunch`` and returns
whether every graph node belongs to the set or is adjacent to a member. It uses
an unweighted undirected graph.
``ancestors`` and ``descendants`` take ``params.source`` and add boolean node
columns for nodes reachable upstream and downstream, respectively; they omit
the source node from the results.
``lowest_common_ancestor`` takes ``params.node1`` and ``params.node2`` in a
directed acyclic graph and adds a boolean node column marking the selected
ancestor. If no common ancestor exists, all values are false unless an original
node ID is supplied as ``params.default``. It rejects weights and explicit
``directed=False``.
``overall_reciprocity`` returns the fraction of directed edges with a reverse
edge. ``mutual_weight`` sums both edge values. Set ``weights`` to use a bound
edge-weight column.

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

   CALL graphistry.graphblas.reciprocity.write()

   CALL graphistry.graphblas.overall_reciprocity()
   YIELD nodeId, overall_reciprocity
   RETURN nodeId, overall_reciprocity

   CALL graphistry.graphblas.k_truss.write({directed: false, params: {k: 3}})

Python can run these procedures through ``g.gfql("CALL ...")``.

API reference
-------------

.. automodule:: graphistry.plugins.graphblas
   :members:
   :undoc-members:
   :show-inheritance:

.. autodata:: graphistry.plugins.graphblas.compute_algs
