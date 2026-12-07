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

``compute_graphblas`` supports PageRank, personalized PageRank, and triangle
counts. The optional package adds centrality, clustering, reciprocity, and graph
predicates. It also provides ``has_path``, pairwise ``efficiency``, the
degree-based ``s_metric``, node ``reciprocity``, graph
``overall_reciprocity``, pairwise ``mutual_weight``, and ``k_truss``.
The community-edge metrics ``inter_community_edges`` and
``intra_community_edges`` accept an explicit node partition and return integer
graph metrics.
The cut metrics ``cut_size``, ``volume``, ``normalized_cut_size``,
``conductance``, ``edge_expansion``, ``mixing_expansion``, ``node_expansion``,
and ``boundary_expansion`` accept original node IDs in ``params.S``; partition
metrics also accept optional ``params.T``. They return float64 graph metrics.
``weights`` selects weighted mode for ``cut_size`` and ``volume``; the other
cut metrics are unweighted.
Sparse matrix outputs ``adjacency_matrix``, ``laplacian_matrix``,
``normalized_laplacian_matrix``, ``modularity_matrix``,
``directed_modularity_matrix``, and ``bethe_hessian_matrix`` return bounded
float64 pair rows, with the graph's current node order and a one-million-pair
limit. Matrix outputs default to undirected mode except
``directed_modularity_matrix``. ``bethe_hessian_matrix`` accepts ``params.r``
and requires an unweighted undirected graph.
``ego_graph`` returns the radius-limited induced subgraph around the original
node ID in ``params.n`` and preserves selected node/edge rows and attributes.
``common_neighbors`` takes original node IDs in ``params.u`` and ``params.v``
and adds a boolean node column for their shared neighbors; it is unweighted and
undirected.
``jaccard`` takes up to one million explicit candidate pairs in
``params.ebunch`` and returns their unweighted Jaccard scores as edge rows.
Candidate pairs use distinct original node IDs in an undirected graph.
PageRank defaults to ``directed=True``; triangle counts, the cut metrics, and
``k_truss`` use an undirected graph. Triangle counts reject weights and
explicit ``directed=True``.
The high-level routines require ``graphblas-algorithms`` (installed by the
GraphBLAS extra on Python 3.9+).

The binary graph operators ``compose``, ``difference``, ``disjoint_union``,
``full_join``, ``intersection``, ``symmetric_difference``, and ``union`` are
not exposed by this single-graph adapter: each requires a second graph input,
which the ``compute_graphblas`` and Cypher ``CALL`` contracts do not carry.
Likewise, ``fast_could_be_isomorphic`` and ``faster_could_be_isomorphic``
compare two graphs and are not exposed for the same input-contract reason.

.. list-table:: GraphBLAS parameters
   :header-rows: 1
   :widths: 18 22 60

   * - Parameter
     - Type and default
     - Description
   * - ``alg``
     - string
     - ``pagerank``, ``personalized_pagerank``, ``triangles``, ``degree_centrality``, ``in_degree_centrality``, ``out_degree_centrality``, ``betweenness_centrality``, ``eigenvector_centrality``, ``katz_centrality``, ``hits``, ``clustering``, ``complement``, ``reverse``,
       ``reciprocity``, ``average_clustering``, ``square_clustering``, ``transitivity``, ``s_metric``, ``efficiency``, ``has_path``, ``is_simple_path``, ``negative_edge_cycle``, ``bellman_ford_path``, ``bellman_ford_path_length``, ``is_connected``,
       ``is_isolate``, ``is_dominating_set``, ``is_weakly_connected``, ``is_regular``, ``is_k_regular``, ``is_tournament``, ``is_triad``, ``lowest_common_ancestor``, ``overall_reciprocity``, ``mutual_weight``,
       ``ancestors``, ``descendants``, ``descendants_at_distance``, ``node_connected_component``, ``isolates``, ``connected_components``, ``bfs_layers``, ``single_source_shortest_path_length``, ``single_target_shortest_path_length``, ``core_number``, ``all_pairs_shortest_path_length``, ``all_pairs_bellman_ford_path_length``, ``floyd_warshall``, ``floyd_warshall_predecessor_and_distance``, ``google_matrix``, ``tournament_matrix``, ``adjacency_matrix``, ``laplacian_matrix``, ``normalized_laplacian_matrix``, ``modularity_matrix``, ``directed_modularity_matrix``, ``bethe_hessian_matrix``, ``ego_graph``, ``common_neighbors``, ``jaccard``, ``node_boundary``, ``edge_boundary``, ``single_source_bellman_ford_path_length``, ``number_of_isolates``, ``total_triangles``, ``inter_community_edges``, ``intra_community_edges``, ``cut_size``, ``volume``, ``normalized_cut_size``, ``conductance``, ``edge_expansion``, ``mixing_expansion``, ``node_expansion``, ``boundary_expansion``, or ``k_truss``.
   * - ``out_col``
     - string or ``None``; default ``None``
     - Name for a node or graph-metric output column; graph transforms do not add a column.
   * - ``directed``
     - boolean or ``None``; signature default ``None``
     - ``None`` selects directed mode for PageRank, centralities, and directed predicates. It selects undirected mode for triangles, ``total_triangles``, clustering, ``square_clustering``, the cut metrics, undirected matrix outputs, ``is_connected``, ``node_connected_component``, ``connected_components``, ``core_number``, and k-truss. Triangle counts, ``total_triangles``, ``square_clustering``, ``node_connected_component``, ``connected_components``, ``core_number``, and k-truss reject explicit ``True``.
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
     - PageRank options are ``damping``, ``max_iter``, ``tol``, and ``weights``. Personalized PageRank requires a non-empty ``personalization`` mapping from original node IDs to finite, non-negative preferences with a positive total. Other routines accept their upstream options here, such as ``k`` for ``k_truss``.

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

Use a bare call to return PageRank or node-score rows. Use ``.write()`` to store
graph-shaped results such as triangle counts or a k-truss subgraph for later
GFQL operations.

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

   CALL graphistry.graphblas.overall_reciprocity() YIELD nodeId, overall_reciprocity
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
