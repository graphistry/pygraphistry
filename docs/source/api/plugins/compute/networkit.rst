.. _networkit:

NetworKit graph algorithms
==========================

NetworKit provides CPU PageRank, betweenness, Louvain, Parallel Leiden, and
label-propagation communities, per-node triangle counts, connected components, degree centrality,
core numbers, and closeness scores. Weighted
betweenness treats parallel edges as separate paths; PageRank and Louvain
combine parallel weights. ``to_networkit()`` maps bound node IDs to dense row
IDs for conversion.

Install the optional dependency with pip:

.. code-block:: console

   pip install 'graphistry[networkit]'

For Python 3.13 on Linux ARM64, install the `conda-forge build
<https://anaconda.org/conda-forge/networkit>`_:

.. code-block:: console

   conda install -c conda-forge networkit

Algorithms and parameters
-------------------------

``compute_networkit`` adds algorithm results to the bound node table.

``directed`` defaults to ``True`` for PageRank, betweenness, degree centrality,
closeness scores, harmonic closeness, and BFS. Louvain, connected components,
core numbers, community algorithms, and triangle counts default to ``False`` because they require
undirected input. Components, degree centrality, core numbers, and closeness
algorithms, eigenvector centrality, Katz centrality, and approximate betweenness
algorithms reject edge weights.
BFS ignores edge weights and requires a source.

.. list-table:: Algorithm options
   :header-rows: 1
   :widths: 18 22 60

   * - Algorithm
     - Parameters
     - Description
   * - ``pagerank``
     - ``damping=0.85``, ``tol=1e-9``, ``max_iter=None``
     - PageRank damping, convergence tolerance, and optional iteration limit.
   * - ``betweenness``
     - ``k=None``, ``normalized=False``
     - Exact betweenness when ``k`` is omitted. Set ``k`` or ``nSamples`` for sampled betweenness.
   * - ``louvain``
     - ``directed=False``
     - Detect communities with NetworKit PLM on an undirected graph.
   * - ``parallel_leiden``
     - ``randomize=False``, ``iterations=3``, ``gamma=1.0``, ``directed=False``
     - Detect communities with Parallel Leiden. Set ``randomize=True`` to randomize node order; community labels are arbitrary integers.
   * - ``label_propagation``
     - ``maxIterations=None``, ``updateThreshold=None``, ``directed=False``
     - Run NetworKit's parallel label propagation. Labels are arbitrary integers; optional limits bound iteration and update behavior.
   * - ``triangles``
     - ``directed=False``
     - Count triangles incident to each node in a simple undirected graph.
   * - ``connected_components``
     - ``directed=False``
     - Assign each node its undirected connected-component label. Isolates receive their own label.
   * - ``weakly_connected_components``
     - ``directed=True``
     - Group nodes that are connected after ignoring edge direction.
   * - ``strongly_connected_components``
     - ``directed=True``
     - Group nodes when each node can reach every other node in the component.
   * - ``degree_centrality``
     - ``normalized=False``, ``outDeg=True``
     - Return node out-degree centrality for directed graphs or degree centrality for undirected graphs. Set ``outDeg=False`` to use in-degree centrality.
   * - ``core_number``
     - ``directed=False``
     - Return each node's unnormalized k-core number on a simple undirected graph.
   * - ``normalized_core_number``
     - ``directed=False``
     - Return each node's k-core number divided by the graph's maximum degree.
   * - ``forest_centrality``
     - ``directed=False``, ``eps=0.1``, ``kappa=0.3``
     - Return approximate forest-closeness scores for the original nodes. The adapter adds and removes the synthetic root required by NetworKit.
   * - ``cut_clustering``
     - ``directed=False``, ``params={"alpha": value}``
     - Return node community labels from NetworKit's cut-clustering algorithm.
   * - ``scipy_pagerank``
     - ``damp=0.95``, ``normalized=False``
     - Return PageRank scores from NetworKit's SciPy-backed spectral implementation.
   * - ``scipy_eigenvector_centrality``
     - ``directed=False``, ``normalized=False``
     - Return eigenvector scores from NetworKit's SciPy-backed spectral implementation.
   * - ``spanning_edge_centrality``
     - ``directed=False``, ``params={"tol": value}``
     - Return approximate spanning-tree centrality scores on edges; duplicate input edges share a score and self-loops receive zero.
   * - ``articulation_points``
     - ``directed=False``
     - Return an int64 node indicator for articulation points, derived from biconnected components.
   * - ``louvain_map_equation``
     - ``directed=False``, ``hierarchical=False``, ``maxIterations=32``, ``parallelizationStrategy='relaxmap'``
     - Return community labels from NetworKit's Louvain Map Equation implementation; optional weights are interpreted as strengths.
   * - ``spectral_coloring``
     - ``directed=False``
     - Return int64 node color IDs from NetworKit's spectral coloring; self-loops are rejected.
   * - ``approx_spanning_edge_centrality``
     - ``directed=False``, ``params={"eps": value}``
     - Return approximate spanning-tree edge scores using NetworKit's sampling-based estimator.
   * - ``gedwalk``
     - ``directed=False``, ``k=1``, ``epsilon=0.1``, ``alpha=-1.0``, ``bs='geometric'``, ``gs='lazy'``, ``spectralDelta=0.5``
     - Return a node indicator for NetworKit's approximate maximum GED-Walk group on a connected, unweighted graph. ``bs`` accepts ``no``, ``spectral``, ``geometric``, or ``adaptive_geometric``; ``gs`` accepts ``lazy`` or ``stochastic``.
   * - ``approximate_pagerank``
     - ``params={"seed": public_node_id_or_ids, "alpha": 0.98, "epsilon": 0.0001}``
     - Return sparse approximate PageRank scores for one or more public seed node IDs; nodes absent from the upstream sparse result receive score zero. Input is treated as unweighted.
   * - ``clique_detect``
     - ``directed=False``, ``params={"seed": public_node_id}``
     - Return node membership for the largest clique in the seed neighborhood. NetworKit supports weighted graphs; the adapter requires one seed.
   * - ``gce``
     - ``directed=False``, ``params={"seed": public_node_id, "Q": "M"}``
     - Return node membership for a seed-centered GCE community; this algorithm requires unweighted input and ``Q`` equal to ``M`` or ``L``.
   * - ``lfm_local``
     - ``directed=False``, ``params={"seed": public_node_id, "alpha": 1.0}``
     - Return node membership for one local LFM community on unweighted input.
   * - ``local_t``
     - ``directed=False``, ``params={"seed": public_node_id}``
     - Return node membership for one community expanded by NetworKit's T measure.
   * - ``local_tightness_expansion``
     - ``directed=False``, ``params={"seed": public_node_id, "alpha": 1.0}``
     - Return node membership for one LTE community. NetworKit supports weighted graphs; the adapter requires one seed.
   * - ``page_rank_nibble``
     - ``directed=False``, ``params={"seed": public_node_id, "alpha": 0.15, "epsilon": 0.0001}``
     - Return node membership for one unweighted PageRank-Nibble community.
   * - ``tce``
     - ``directed=False``, ``params={"seed": public_node_id, "refine": true, "useJaccard": false}``
     - Return node membership for one unweighted triangle-based community expansion.
   * - ``two_phase_l``
     - ``directed=False``, ``params={"seed": public_node_id}``
     - Return node membership for one unweighted two-phase L community.
   * - ``stable_partition_nodes``
     - ``directed=False``, ``params={"partition": labels_in_dense_node_order}``
     - Return an int64 node indicator for nodes with strictly more neighbors in their supplied partition than in other partitions; isolated nodes are stable.
   * - ``closeness``
     - ``normalized=False``, ``variant='generalized'``
     - Return exact standard or generalized node closeness. Standard closeness requires a connected graph; generalized closeness supports disconnected graphs.
   * - ``harmonic_closeness``
     - ``normalized=False``
     - Return harmonic node closeness, which remains defined for disconnected graphs.
   * - ``approx_closeness``
     - ``nSamples=64``, ``epsilon=0.1``, ``normalized=False``
     - Approximate node closeness on a connected unweighted graph using NetworKit sampling. ``epsilon`` must be in [0, 1); results can vary with the NetworKit random seed.
   * - ``approx_electrical_closeness``
     - ``epsilon=0.1``, ``kappa=0.3``, ``directed=False``
     - Approximate the diagonal of the Laplacian pseudoinverse for a simple, undirected, unweighted graph. Each score has additive error bounded by ``epsilon``; ``kappa`` balances solver tolerance and spanning-tree sampling.
   * - ``approx_betweenness``
     - ``epsilon=0.01``, ``delta=0.1``, ``universalConstant=1.0``, ``directed=False``
     - Approximate normalized node betweenness on a simple, undirected, unweighted graph with additive error ``epsilon`` and confidence ``1 - delta``.
   * - ``kadabra_betweenness``
     - ``err=0.01``, ``delta=0.1``, ``deterministic=False``, ``directed=True``
     - Approximate node betweenness scores from KADABRA. Set ``deterministic=True`` for repeatability after NetworKit's thread aware random seed is set. This node-score adapter accepts only ``k=0``; top-k pair results need a separate result family.
   * - ``estimate_betweenness``
     - ``nSamples`` (required), ``normalized=False``, ``parallel=False``
     - Return sampled node betweenness from NetworKit's estimator; it has no theoretical approximation guarantee.
   * - ``local_partition_coverage``
     - ``params={"partition": labels}``
     - Count same-community neighbors for each node. ``labels`` must contain one non-negative integer per dense node ID, in the deterministic node order used by the adapter.
   * - ``permanence_centrality``
     - ``params={"partition": labels}``, ``directed=False``
     - Return each node's permanence score for the supplied community assignment. ``labels`` must contain one non-negative integer per dense node ID.
   * - ``approx_group_betweenness``
     - ``groupSize=1``, ``epsilon=0.1``, ``directed=False``
     - Return a node membership column for NetworKit's approximate maximum group-betweenness set.
   * - ``group_degree``
     - ``k=1``, ``countGroupNodes=True``, ``directed=False``
     - Return node membership for the maximum group-degree set. ``countGroupNodes`` controls whether members count in the score.
   * - ``group_harmonic_closeness``
     - ``k=1``
     - Return node membership for NetworKit's group-harmonic-closeness selection.
   * - ``group_closeness``
     - ``k=1``, ``H=0``
     - Return node membership for NetworKit's group-closeness selection. Set ``H`` to a positive bound to truncate BFS work.
   * - ``group_closeness_grow_shrink``
     - ``group`` (required), ``extended=False``, ``insertions=0``
     - Refine an initial node group on an unweighted, undirected graph. ``group`` contains original public Graphistry node IDs.
   * - ``group_closeness_local_swaps``
     - ``group`` (required), ``maxSwaps=0``
     - Refine an initial node group by local swaps on an unweighted, undirected graph. ``group`` contains original public Graphistry node IDs.
   * - ``group_closeness_local_search``
     - ``group`` (required), ``runGrowShrink=False``, ``maxIterations`` (required)
     - Refine a group on a connected unweighted, undirected graph. ``maxIterations`` bounds swaps; ``group`` contains original public Graphistry node IDs.
   * - ``top_closeness``
     - ``k=1``, ``first_heu=True``, ``sec_heu=True``
     - Return node membership for the exact top-k closeness set on an unweighted graph.
   * - ``top_harmonic_closeness``
     - ``k=1``, ``useNBbound=False``
     - Return node membership for the exact top-k harmonic-closeness set on an unweighted graph.
   * - ``eigenvector_centrality``
     - ``tol=1e-9``
     - Return leading-eigenvector scores normalized to unit length.
   * - ``katz_centrality``
     - ``params={"alpha": 0, "beta": 0.1, "tol": 1e-8}``
     - Return L2-normalized NetworKit Katz scores. In 11.3 each neighbor contributes ``alpha * (1 + neighbor_score)``; ``alpha=0`` selects ``1 / (max_degree + 1)``.
   * - ``bfs``
     - ``params={"source": node_id}``
     - Return unweighted shortest-path distances from one node. Unreachable nodes receive infinity.
   * - ``reverse_bfs``
     - ``params={"source": node_id}``
     - Return unweighted distances to the source in a directed graph by traversing incoming edges. Unreachable nodes receive infinity.
   * - ``reachable_nodes``
     - none
     - Return the exact count of nodes reachable from each node, including the source node itself.
   * - ``reachable_nodes_lower_bound`` / ``reachable_nodes_upper_bound``
     - none
     - Return NetworKit's per-node reachable-count lower or upper bound. Directed graphs use its approximation; undirected graphs have exact component counts.
   * - ``independent_set``
     - ``directed=False``
     - Return a maximal independent-set membership column (1 for selected nodes, 0 otherwise).
   * - ``k_path_centrality``
     - ``params={"alpha": 0.2, "k": 0}``
     - Return NetworKit K-path centrality scores; ``alpha`` must be in [-0.5, 0.5] and ``k`` must be non-negative.
   * - ``spectral_partitioner``
     - ``count=2``, ``balances=True``, ``directed=False``
     - Assign each node to one of the requested spectral partitions. Partition labels are arbitrary integers.
   * - All algorithms
     - ``out_col=None``
     - Use the algorithm name as the output node column unless a name is supplied.
   * - PageRank, betweenness, Louvain
     - ``weights=None``
     - Optional edge-weight column or sequence. PageRank and Louvain treat weights as strength; betweenness treats them as distance.

You can nest the same options under ``params`` in GFQL and local Cypher calls.
Betweenness accepts either ``k`` or ``nSamples`` for source sampling. Specify
one at a time.

Parallel Leiden defaults to ``randomize=False`` for repeatable node ordering;
community IDs are arbitrary and should be compared by group membership.
Label propagation uses NetworKit's parallel label propagation and its node
labels are also arbitrary community IDs.

The graph argument can use pandas, Polars, or cuDF frames. Results keep the
input frame family. Polars calls use the native Polars graph path. Triangle
counts ignore self-loops and parallel edges.

Output and graph semantics
--------------------------

Results use the algorithm name as the node column unless ``out_col`` is set.
PageRank, betweenness, degree centrality, closeness, harmonic closeness,
approximate closeness, approximate betweenness, eigenvector centrality, and BFS distance columns use float64 values. Louvain
labels, component labels, core numbers, and
triangle counts use int64 values.
Reachable-node counts also use int64 values and include each node itself.
Reachability bounds are int64 per-node columns.
Independent-set membership is an int64 node column.
K-path centrality scores are float64.
Spectral partition labels are int64 and should be compared modulo label permutation.
Algorithms reject an output name that matches the node ID or an edge endpoint
column.

PageRank and betweenness follow edge direction by default. Louvain and
triangles and connected components require ``directed=False``. Degree
centrality follows edge direction by default and uses out-degree unless
``outDeg=False``. PageRank and Louvain weights represent
edge strength, so parallel weights are summed. Betweenness weights represent
distance; parallel weighted edges remain separate paths. Triangle counts
reject weights and ignore self-loops and parallel edges. Invalid PageRank
weights raise ``ValueError``.

Degree centrality uses distinct neighbors: duplicate edge rows count once, and
self-loops are ignored. Connected components likewise ignores duplicate edges
and self-loops. Core numbers use a simple projection that removes self-loops
and duplicate edges. Closeness defaults to NetworKit's generalized definition;
choose ``params={"variant": "standard"}`` for connected graphs when matching
standard closeness semantics.

Python
------

Convert a graph, compute PageRank, or use sampled betweenness on larger graphs:

.. code-block:: python

   import graphistry
   import pandas as pd

   edges = pd.DataFrame({"src": ["a", "b", "c"], "dst": ["b", "c", "a"]})
   g = graphistry.edges(edges, "src", "dst").materialize_nodes()

   graph = g.to_networkit(directed=False)
   ranked = g.compute_networkit("pagerank", directed=False, damping=0.85)
   sampled = g.compute_networkit("betweenness", directed=False, params={"k": 64})
   triangles = g.compute_networkit("triangles", directed=False)
   components = g.compute_networkit("connected_components")
   degree = g.compute_networkit("degree_centrality", directed=False, params={"normalized": True})
   approx = g.compute_networkit(
       "approx_closeness", directed=False, params={"nSamples": 64, "epsilon": 0.1}
   )
   electrical = g.compute_networkit(
       "approx_electrical_closeness", directed=False, params={"epsilon": 0.01}
   )
   approx_between = g.compute_networkit(
       "approx_betweenness", directed=False, params={"epsilon": 0.2, "delta": 0.1}
   )
   kadabra = g.compute_networkit(
       "kadabra_betweenness", params={"err": 0.05, "delta": 0.1, "deterministic": True}
   )
   estimated_betweenness = g.compute_networkit(
       "estimate_betweenness", params={"nSamples": 64, "normalized": True}
   )
   partition_coverage = g.compute_networkit(
       "local_partition_coverage", params={"partition": [0, 0, 1]}
   )
   permanence = g.compute_networkit(
       "permanence_centrality", directed=False, params={"partition": [0, 0, 1]}
   )
   group = g.compute_networkit(
       "approx_group_betweenness", directed=False, params={"groupSize": 2}
   )
   degree_group = g.compute_networkit(
       "group_degree", directed=False, params={"k": 3, "countGroupNodes": True}
   )
   harmonic_group = g.compute_networkit(
       "group_harmonic_closeness", params={"k": 3}
   )
   group_close = g.compute_networkit(
       "group_closeness", params={"k": 3, "H": 0}
   )
   group_refined = g.compute_networkit(
       "group_closeness_grow_shrink", directed=False,
       params={"group": ["a", "b"], "extended": True, "insertions": 2}
   )
   group_swapped = g.compute_networkit(
       "group_closeness_local_swaps", directed=False,
       params={"group": ["a", "b"], "maxSwaps": 2}
   )
   group_searched = g.compute_networkit(
       "group_closeness_local_search", directed=False,
       params={"group": ["a", "b"], "runGrowShrink": False, "maxIterations": 3}
   )
   top_close = g.compute_networkit(
       "top_closeness", params={"k": 3, "first_heu": True, "sec_heu": True}
   )
   top_harmonic = g.compute_networkit(
       "top_harmonic_closeness", params={"k": 3, "useNBbound": False}
   )
   distances_to = g.compute_networkit("reverse_bfs", params={"source": "node-1"})
   reach_counts = g.compute_networkit("reachable_nodes")
   reach_lower = g.compute_networkit("reachable_nodes_lower_bound")
   reach_upper = g.compute_networkit("reachable_nodes_upper_bound")
   independent = g.compute_networkit("independent_set", directed=False)
   k_path = g.compute_networkit(
       "k_path_centrality", directed=False, params={"alpha": 0.2, "k": 4}
   )
   spectral = g.compute_networkit(
       "spectral_partitioner", directed=False, params={"count": 2}
   )

For Polars input, results keep Polars frames:

.. code-block:: python

   import polars as pl

   g_pl = graphistry.edges(
       pl.DataFrame({"src": ["a", "b", "c"], "dst": ["b", "c", "a"]}),
       "src",
       "dst",
   ).materialize_nodes(engine="polars")
   ranked_pl = g_pl.compute_networkit("pagerank", directed=False)

Local Cypher
------------

Bare calls return node rows. Use ``.write()`` to store results on the graph
for later GFQL operations.

.. code-block:: cypher

   CALL graphistry.networkit.pagerank({params: {damping: 0.85, max_iter: 100}})
   YIELD nodeId, pagerank RETURN nodeId, pagerank

Each query calls one procedure. To run betweenness, use a separate query:

.. code-block:: cypher

   CALL graphistry.networkit.betweenness({params: {nSamples: 64, normalized: true}})
   YIELD nodeId, betweenness RETURN nodeId, betweenness

To store triangle counts on the graph, run another query:

.. code-block:: cypher

   CALL graphistry.networkit.triangles.write({directed: false})
   CALL graphistry.networkit.parallel_leiden({params: {randomize: false}})
   YIELD nodeId, parallel_leiden RETURN nodeId, parallel_leiden
   CALL graphistry.networkit.label_propagation({params: {maxIterations: 20}})
   YIELD nodeId, label_propagation RETURN nodeId, label_propagation

Python can run these procedures through ``g.gfql("CALL ...")``.

API reference
-------------

.. automodule:: graphistry.plugins.networkit
   :members:
   :undoc-members:
   :show-inheritance:

.. autodata:: graphistry.plugins.networkit.compute_algs
