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

Its public signature is::

   compute_networkit(
       alg: str,
       out_col: str | None = None,
       directed: bool | None = None,
       weights: WeightInput | None = None,
       damping: float = 0.85,
       tol: float = 1e-9,
       max_iter: int | None = None,
       k: int | None = None,
       normalized: bool = False,
       params: Mapping[str, object] | None = None,
   )

``WeightInput`` is ``str | Sequence[float] | np.ndarray | pandas.Series |
ArrowConvertibleSeries``. A string selects a bound edge column; a sequence or
series supplies one value per edge. Algorithm-specific options can be supplied
in ``params``. GFQL and local Cypher use the same options. ``out_col`` renames
the output column.

.. list-table:: Shared inputs and option types
   :header-rows: 1
   :widths: 23 37 40

   * - Input
     - Type and default
     - Contract
   * - ``alg``
     - Required ``str``
     - One of the registered algorithm names in the tables below.
   * - ``out_col``
     - ``str | None = None``
     - Output column name; defaults to the algorithm name.
   * - ``directed``
     - ``bool | None = None``
     - ``None`` uses the per-algorithm default listed in the existing options table; algorithms that require undirected input reject ``True``.
   * - ``weights``
     - ``WeightInput | None = None``
     - Accepted only where listed. Values must be finite and non-negative. Strength weights are summed for parallel edges; distance weights stay separate for betweenness and Dijkstra.
   * - ``damping``
     - ``float = 0.85``
     - PageRank damping in ``[0, 1]``.
   * - ``tol``
     - ``float = 1e-9``
     - PageRank and eigenvector convergence tolerance; must be positive and finite where validated.
   * - ``max_iter``
     - ``int | None = None``
     - Optional PageRank iteration limit; a supplied value must be a positive integer.
   * - ``k``
     - ``int | None = None``
     - Algorithm-specific sample count or group size; see the algorithm options below.
   * - ``normalized``
     - ``bool = False``
     - Algorithm-specific normalization; this top-level value applies to betweenness and closeness routines that expose it.
   * - ``params``
     - ``Mapping[str, object] | None = None``
     - Unknown keys are rejected. Node-valued options use original Graphistry IDs unless explicitly documented as dense-order labels.

``directed=None`` uses the default listed for each algorithm in the options
table. PageRank and betweenness follow edge orientation by default. Algorithms
that require an undirected graph reject ``directed=True``. BFS is unweighted
and requires a source node ID.

.. list-table:: Algorithm options
   :header-rows: 1
   :widths: 18 22 60

   * - Algorithm
     - Parameters
     - Description
   * - ``pagerank``
     - ``weights=None``, ``damping=0.85``, ``tol=1e-9``, ``max_iter=None``
     - PageRank edge strengths, damping is a finite value in [0, 1], ``tol`` is a positive finite number, and ``max_iter`` is a positive integer or None.
   * - ``betweenness``
     - ``weights=None``, ``k=None``, ``nSamples=None``, ``normalized=False``
     - Exact betweenness when the sample count is omitted. Weights are distances. Set ``k`` or its ``nSamples`` alias for sampled betweenness; a supplied count must be a positive integer.
   * - ``louvain``
     - ``weights=None``, ``directed=False``
     - Detect communities with NetworKit PLM on an undirected graph; optional edge weights are strengths.
   * - ``parallel_leiden``
     - ``randomize=False``, ``iterations=3``, ``gamma=1.0``, ``weights=None``, ``directed=False``
     - Detect communities with Parallel Leiden. Set ``randomize=True`` to randomize node order; community labels are arbitrary integers. ``iterations`` must be a positive integer and ``gamma`` a finite value greater than or equal to 0.
   * - ``label_propagation``
     - ``maxIterations=None``, ``updateThreshold=None``, ``directed=False``
     - Run NetworKit's parallel label propagation. Labels are arbitrary integers; ``maxIterations`` must be a positive integer or None, and ``updateThreshold`` must be a non-negative integer or None.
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
     - Return approximate forest-closeness scores for the original nodes; ``eps`` and ``kappa`` must each be a positive finite number. The adapter adds and removes the synthetic root required by NetworKit.
   * - ``cut_clustering``
     - ``directed=False``, ``params={"alpha": 0.5}``
     - Return node community labels from NetworKit's cut-clustering algorithm; ``alpha`` must be a positive finite number.
   * - ``spanning_edge_centrality``
     - ``directed=False``, ``params={"tol": 0.1}``
     - Return approximate spanning-tree centrality scores on edges; ``tol`` must be a positive finite number, duplicate input edges share a score, and self-loops receive zero.
   * - ``articulation_points``
     - ``directed=False``
     - Return an int64 node indicator for articulation points, derived from biconnected components.
   * - ``louvain_map_equation``
     - ``directed=False``, ``weights=None``, ``hierarchical=False``, ``maxIterations=32``, ``parallelizationStrategy='relaxmap'``
     - Return community labels from NetworKit's Louvain Map Equation implementation; optional weights are interpreted as strengths. ``maxIterations`` must be a positive integer and ``parallelizationStrategy`` must be one of 'relaxmap', 'synchronous', or 'none'.
   * - ``spectral_coloring``
     - ``directed=False``
     - Return int64 node color IDs from NetworKit's spectral coloring; self-loops are rejected.
   * - ``approx_spanning_edge_centrality``
     - ``directed=False``, ``params={"eps": 0.1}``
     - Return approximate spanning-tree edge scores using NetworKit's sampling-based estimator; ``eps`` must be a positive finite number.
   * - ``gedwalk``
     - ``directed=False``, ``k=1``, ``epsilon=0.1``, ``alpha=-1.0``, ``bs='geometric'``, ``gs='lazy'``, ``spectralDelta=0.5``
     - Return a node indicator for NetworKit's approximate maximum GED-Walk group on a connected, unweighted graph. ``k`` must be a positive integer, ``epsilon`` a positive finite number, ``alpha`` finite, and ``spectralDelta`` a finite value in (0, 1). ``bs`` must be one of 'no', 'spectral', 'geometric', or 'adaptive_geometric'; ``gs`` must be one of 'lazy' or 'stochastic'.
   * - ``approximate_pagerank``
     - ``params={"seed": public_node_id_or_ids, "alpha": 0.98, "epsilon": 0.0001}``
     - ``seed`` (required). Seed must be a public node ID or non-empty sequence of public node IDs. Return sparse approximate PageRank scores for one or more public seed node IDs; nodes absent from the upstream sparse result receive score zero. Input is treated as unweighted. ``alpha`` must be a finite value in [0, 1), and ``epsilon`` must be a positive finite number.
   * - ``clique_detect``
     - ``directed=False``, ``params={"seed": public_node_id}``
     - ``seed`` (required). Seed must be a public node ID or non-empty sequence of public node IDs. Return node membership for the largest clique in the seed neighborhood. NetworKit supports weighted graphs; the adapter requires one seed.
   * - ``gce``
     - ``directed=False``, ``params={"seed": public_node_id, "Q": "M"}``
     - ``seed`` (required). Seed must be a public node ID or non-empty sequence of public node IDs. Return node membership for a seed-centered GCE community; this algorithm requires unweighted input and ``Q`` must be exactly 'M' or 'L'.
   * - ``lfm_local``
     - ``directed=False``, ``params={"seed": public_node_id, "alpha": 1.0}``
     - ``seed`` (required). Seed must be a public node ID or non-empty sequence of public node IDs. Return node membership for one local LFM community on unweighted input; ``alpha`` must be a positive finite number.
   * - ``local_t``
     - ``directed=False``, ``params={"seed": public_node_id}``
     - ``seed`` (required). Seed must be a public node ID or non-empty sequence of public node IDs. Return node membership for one community expanded by NetworKit's T measure.
   * - ``local_tightness_expansion``
     - ``directed=False``, ``params={"seed": public_node_id, "alpha": 1.0}``
     - ``seed`` (required). Seed must be a public node ID or non-empty sequence of public node IDs. Return node membership for one LTE community. NetworKit supports weighted graphs; ``alpha`` must be a positive finite number.
   * - ``page_rank_nibble``
     - ``directed=False``, ``params={"seed": public_node_id, "alpha": 0.15, "epsilon": 0.0001}``
     - ``seed`` (required). Seed must be a public node ID or non-empty sequence of public node IDs. Return node membership for one unweighted PageRank-Nibble community; ``alpha`` must be a finite value in (0, 1), and ``epsilon`` must be a positive finite number.
   * - ``tce``
     - ``directed=False``, ``params={"seed": public_node_id, "refine": True, "useJaccard": False}``
     - ``seed`` (required). Seed must be a public node ID or non-empty sequence of public node IDs. Return node membership for one unweighted triangle-based community expansion.
   * - ``two_phase_l``
     - ``directed=False``, ``params={"seed": public_node_id}``
     - ``seed`` (required). Seed must be a public node ID or non-empty sequence of public node IDs. Return node membership for one unweighted two-phase L community.
   * - ``stable_partition_nodes``
     - ``directed=False``, ``params={"partition": labels_in_dense_node_order}``
     - ``partition`` (required). Return an int64 node indicator for nodes with strictly more neighbors in their supplied partition than in other partitions; isolated nodes are stable. Partition must contain non-negative integer labels with one label per dense graph node.
   * - ``closeness``
     - ``normalized=False``, ``variant='generalized'``
     - Return exact standard or generalized node closeness. Standard closeness requires a connected graph; generalized closeness supports disconnected graphs. Edge weights are not supported.
   * - ``harmonic_closeness``
     - ``normalized=False``, ``directed=False``
     - Return harmonic node closeness, which remains defined for disconnected graphs. Edge weights are not supported.
   * - ``approx_closeness``
     - ``nSamples=64``, ``epsilon=0.1``, ``normalized=False``, ``directed=False``
     - Approximate node closeness on a connected unweighted graph using NetworKit sampling. ``nSamples`` must be a positive integer and is capped at the node count; ``epsilon`` must be a finite value in [0, 1). Results can vary with the NetworKit random seed.
   * - ``approx_electrical_closeness``
     - ``epsilon=0.1``, ``kappa=0.3``, ``directed=False``
     - Approximate the diagonal of the Laplacian pseudoinverse for a simple, undirected, unweighted graph. Each score has additive error bounded by ``epsilon``; ``kappa`` balances solver tolerance and spanning-tree sampling. ``epsilon`` and ``kappa`` must each be a positive finite number.
   * - ``approx_betweenness``
     - ``epsilon=0.01``, ``delta=0.1``, ``universalConstant=1.0``, ``directed=False``
     - Approximate normalized node betweenness on a simple, undirected, unweighted graph with additive error ``epsilon`` and confidence ``1 - delta``. ``epsilon`` and ``delta`` must each be finite values in (0, 1); ``universalConstant`` must be a positive finite number.
   * - ``kadabra_betweenness``
     - ``err=0.01``, ``delta=0.1``, ``deterministic=False``, ``params={"k": 0, "unionSample": 0, "startFactor": 100}``, ``directed=False``
     - Approximate node betweenness scores from KADABRA. Set ``deterministic=True`` for repeatability after NetworKit's thread aware random seed is set. ``err`` and ``delta`` must each be finite values in (0, 1); ``k`` must be exactly 0; ``unionSample`` a non-negative integer; ``startFactor`` a positive integer. This node-score adapter accepts only ``k=0``; top-k pair results need a separate result family.
   * - ``estimate_betweenness``
     - ``normalized=False``, ``parallel=False``
     - Return sampled node betweenness from NetworKit's estimator. ``nSamples`` is required when ``params`` is supplied and defaults to 100 when ``params`` is omitted; it must be a positive integer. This estimator has no theoretical approximation guarantee.
   * - ``local_partition_coverage``
     - ``params={"partition": labels}``
     - ``partition`` (required). Count same-community neighbors for each node. Partition must contain non-negative integer labels with one label per dense graph node, in the deterministic node order used by the adapter.
   * - ``permanence_centrality``
     - ``params={"partition": labels}``, ``directed=False``
     - ``partition`` (required). Return each node's permanence score for the supplied community assignment. Partition must contain non-negative integer labels with one label per dense graph node.
   * - ``approx_group_betweenness``
     - ``groupSize=1``, ``epsilon=0.1``, ``directed=False``
     - Return a node membership column for NetworKit's approximate maximum group-betweenness set. ``groupSize`` must be in [1, n - 1]; ``epsilon`` must be a positive finite number.
   * - ``group_degree``
     - ``k=1``, ``countGroupNodes=True``, ``directed=False``
     - Return node membership for the maximum group-degree set. ``k`` must be in [1, n]; ``countGroupNodes`` controls whether members count in the score.
   * - ``group_harmonic_closeness``
     - ``k=1``, ``directed=False``
     - Return node membership for NetworKit's group-harmonic-closeness selection. ``k`` must be in [1, n - 1].
   * - ``group_closeness``
     - ``k=1``, ``H=0``, ``directed=False``
     - Return node membership for NetworKit's group-closeness selection. ``k`` must be in [1, n]; ``H`` must be a non-negative integer. Set a positive ``H`` to truncate BFS work.
   * - ``group_closeness_local_swaps``
     - ``group`` (required), ``maxSwaps=0``, ``directed=False``
     - Refine an initial node group by local swaps on an unweighted, undirected graph. ``group`` is a non-empty sequence of original public Graphistry node IDs; ``maxSwaps`` must be a non-negative integer.
   * - ``top_closeness``
     - ``k=1``, ``first_heu=True``, ``sec_heu=True``
     - Return node membership for the exact top-k closeness set on an unweighted graph. ``k`` must be in [1, n].
   * - ``top_harmonic_closeness``
     - ``k=1``, ``useNBbound=False``
     - Return node membership for the exact top-k harmonic-closeness set on an unweighted graph. ``k`` must be in [1, n].
   * - ``eigenvector_centrality``
     - ``tol=1e-9``
     - Return leading-eigenvector scores normalized to unit length; ``tol`` must be a positive finite number.
   * - ``katz_centrality``
     - ``params={"alpha": 0, "beta": 0.1, "tol": 1e-8}``
     - Return L2-normalized NetworKit Katz scores. In 11.3 each neighbor contributes ``alpha * (1 + neighbor_score)``; ``alpha=0`` selects ``1 / (max_degree + 1)``. ``alpha`` must be a finite value greater than or equal to 0, ``beta`` a finite number, and ``tol`` a positive finite number.
   * - ``bfs``
     - ``params={"source": node_id}``
     - ``source`` (required). Return unweighted shortest-path distances from one node. Unreachable nodes receive infinity.
   * - ``reverse_bfs``
     - ``params={"source": node_id}``
     - ``source`` (required). Return unweighted distances to the source in a directed graph by traversing incoming edges. Unreachable nodes receive infinity.
   * - ``reachable_nodes``
     - none
     - Return the exact count of nodes reachable from each node, including the source node itself.
   * - ``reachable_nodes_lower_bound``
     - none
     - Return NetworKit's per-node reachable-count lower bound. Directed graphs use its approximation; undirected graphs have exact component counts.
   * - ``reachable_nodes_upper_bound``
     - none
     - Return NetworKit's per-node reachable-count upper bound. Directed graphs use its approximation; undirected graphs have exact component counts.
   * - ``independent_set``
     - ``directed=False``
     - Return a maximal independent-set membership column (1 for selected nodes, 0 otherwise).
   * - ``k_path_centrality``
     - ``params={"alpha": 0.2, "k": 0}``
     - Return NetworKit K-path centrality scores; ``alpha`` must be a finite value in [-0.5, 0.5] and ``k`` must be a non-negative integer.
   * - ``spectral_partitioner``
     - ``count=2``, ``balances=True``, ``directed=False``
     - Assign each node to one of the requested spectral partitions. ``count`` must be a positive integer with count + 1 less than node count. Partition labels are arbitrary integers.
   * - ``dijkstra``
     - Required ``params.source: Hashable``; ``weights=None`` by default
     - ``source`` (required). Return float64 weighted shortest-path distances from the original node ID. Unreachable nodes receive infinity; weights are distances.
   * - ``topological_sort``
     - No algorithm-specific parameters
     - Return each node's zero-based position in a directed topological order as int64.
   * - ``parallel_connected_components``
     - No algorithm-specific parameters; ``directed=False`` by default
     - Return int64 component labels for connected components in an undirected graph.
   * - ``local_clustering_coefficient``
     - No algorithm-specific parameters; ``directed=False`` by default
     - Return float64 per-node clustering scores on a simple undirected graph.
   * - ``local_square_clustering_coefficient``
     - No algorithm-specific parameters; ``directed=False`` by default
     - Return float64 per-node square-clustering scores on a simple undirected graph.
   * - ``sfigality``
     - No algorithm-specific parameters; ``directed=False`` by default
     - Return each node's float64 sfigality score.
   * - ``laplacian_centrality``
     - ``params={"normalized": False}``; ``directed=False`` by default
     - Return a float64 per-node Laplacian centrality score.
   * - All algorithms
     - ``out_col=None``
     - Use the algorithm name as the output column on the returned row family unless a name is supplied.
   * - PageRank, betweenness, Louvain
     - ``weights=None``
     - Optional edge-weight column or sequence. PageRank and Louvain treat weights as strength; betweenness treats them as distance.

You can nest the same options under ``params`` in GFQL and local Cypher calls.
Betweenness accepts either ``k`` or ``nSamples`` for source sampling. Specify
one at a time.

Parameter names in the options table use these Python types:

.. list-table:: Algorithm option types and constraints
   :header-rows: 1
   :widths: 25 34 41

   * - Option
     - Type
     - Constraint or interpretation
   * - ``weights``
     - ``WeightInput | None``
     - One value per edge or a bound edge-column name. PageRank, Louvain, Louvain Map Equation, Parallel Leiden, clique detection, and local tightness expansion use strength semantics. Betweenness and Dijkstra use distance semantics.
   * - ``source``, ``seed``
     - ``Hashable`` or ``Sequence[Hashable]``
     - Original node IDs. ``seed`` accepts one ID or a sequence for approximate PageRank; the local community routines require one seed.
   * - ``group``
     - ``Sequence[Hashable]``
     - A non-empty collection of original node IDs.
   * - ``partition``
     - ``Sequence[int]``
     - One non-negative integer label per node in the adapter's deterministic dense-node order.
   * - ``normalized``, ``directed``, ``randomize``, ``parallel``, ``hierarchical``, ``balances``, ``outDeg``, ``countGroupNodes``, ``deterministic``, ``first_heu``, ``sec_heu``, ``useNBbound``, ``refine``, ``useJaccard``
     - ``bool``
     - Boolean switches; defaults and supported algorithms are shown in the options table.
   * - ``max_iter``, ``nSamples``, ``k``, ``iterations``, ``maxIterations``, ``maxSwaps``, ``groupSize``, ``count``, ``startFactor``, ``unionSample``
     - ``int`` (or ``None`` where shown)
     - Integer iteration, sample, group, or partition counts; algorithm-specific minimums and defaults are shown in the options table.
   * - ``damping``, ``tol``, ``gamma``, ``alpha``, ``beta``, ``epsilon``, ``delta``, ``eps``, ``kappa``, ``universalConstant``, ``spectralDelta``, ``err``, ``updateThreshold``
     - ``float``
     - Numeric algorithm options. Published ranges and defaults are listed in the options table and enforced by the upstream algorithm or adapter.
   * - ``variant``, ``bs``, ``gs``, ``Q``, ``parallelizationStrategy``
     - ``str``
     - Enumerated values are stated in the algorithm options table.

Result families and output types
--------------------------------

All node algorithms keep the bound node table and write the result to the
algorithm-named column unless ``out_col`` is supplied. Edge algorithms keep
the original edge rows and attributes and write an edge-score column.

.. list-table:: Result schema by family
   :header-rows: 1
   :widths: 18 58 24

   * - Result kind
     - Algorithms
     - Default output column and dtype
   * - Node score
     - ``pagerank``, ``betweenness``, ``estimate_betweenness``, ``degree_centrality``, ``normalized_core_number``, ``forest_centrality``, ``closeness``, ``harmonic_closeness``, ``bfs``, ``eigenvector_centrality``, ``katz_centrality``, ``local_clustering_coefficient``, ``dijkstra``, ``sfigality``, ``laplacian_centrality``, ``local_square_clustering_coefficient``, ``approx_closeness``, ``approx_electrical_closeness``, ``approx_betweenness``, ``kadabra_betweenness``, ``local_partition_coverage``, ``permanence_centrality``, ``reverse_bfs``, ``k_path_centrality``
     - Algorithm name: ``float64``
   * - Node label or indicator
     - ``louvain``, ``triangles``, ``connected_components``, ``core_number``, ``cut_clustering``, ``articulation_points``, ``louvain_map_equation``, ``spectral_coloring``, ``gedwalk``, ``approximate_pagerank`` with sparse float64 scores, ``clique_detect``, ``gce``, ``lfm_local``, ``local_t``, ``local_tightness_expansion``, ``page_rank_nibble``, ``tce``, ``two_phase_l``, ``stable_partition_nodes``, ``weakly_connected_components``, ``strongly_connected_components``, ``parallel_leiden``, ``label_propagation``, ``parallel_connected_components``, ``topological_sort``, ``approx_group_betweenness``, ``group_degree``, ``group_harmonic_closeness``, ``group_closeness``, ``group_closeness_local_swaps``, ``top_closeness``, ``top_harmonic_closeness``, ``reachable_nodes``, ``reachable_nodes_lower_bound``, ``reachable_nodes_upper_bound``, ``independent_set``, ``spectral_partitioner``
     - Algorithm name: ``int64``; ``approximate_pagerank``: ``float64``
   * - Edge score
     - ``spanning_edge_centrality``, ``approx_spanning_edge_centrality``
     - Algorithm name: ``float64``

The ``directed`` default is ``False`` for the algorithms named in the
``directed=False`` rows of the algorithm options table and ``True`` otherwise.
Component labels, community IDs, colors, and membership indicators are integer
columns; community/color labels are arbitrary and should be compared by
membership rather than numeric equality. ``bfs``, ``reverse_bfs``, and
``dijkstra`` return ``float64`` distances, using infinity for unreachable
nodes. ``topological_sort`` returns each node's integer position in the order.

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
distance; parallel weighted edges remain separate paths. Without weights,
Dijkstra, closeness, and harmonic closeness count each step as 1 however often
an edge is repeated. Triangle counts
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
   sampled = g.compute_networkit(
       "betweenness", directed=False, params={"k": 2}  # Raise k for larger graphs.
   )
   triangles = g.compute_networkit("triangles", directed=False)
   components = g.compute_networkit("connected_components")
   degree = g.compute_networkit("degree_centrality", directed=False, params={"normalized": True})
   approx = g.compute_networkit(
       "approx_closeness", directed=False,
       params={"nSamples": 2, "epsilon": 0.1}  # Raise nSamples on larger graphs.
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
       "estimate_betweenness",
       params={"nSamples": 2, "normalized": True}  # Raise nSamples on larger graphs.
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
       "group_degree", directed=False, params={"k": 2, "countGroupNodes": True}  # Raise k for larger graphs.
   )
   harmonic_group = g.compute_networkit(
       "group_harmonic_closeness", params={"k": 2}  # Raise k for larger graphs.
   )
   group_close = g.compute_networkit(
       "group_closeness", params={"k": 2, "H": 0}  # Raise k for larger graphs.
   )
   group_swapped = g.compute_networkit(
       "group_closeness_local_swaps", directed=False,
       params={"group": ["a", "b"], "maxSwaps": 2}
   )
   top_close = g.compute_networkit(
       "top_closeness", params={"k": 2, "first_heu": True, "sec_heu": True}  # Raise k for larger graphs.
   )
   top_harmonic = g.compute_networkit(
       "top_harmonic_closeness", params={"k": 2, "useNBbound": False}  # Raise k for larger graphs.
   )
   distances_to = g.compute_networkit("reverse_bfs", params={"source": "a"})
   reach_counts = g.compute_networkit("reachable_nodes")
   reach_lower = g.compute_networkit("reachable_nodes_lower_bound")
   reach_upper = g.compute_networkit("reachable_nodes_upper_bound")
   independent = g.compute_networkit("independent_set", directed=False)
   k_path = g.compute_networkit(
       "k_path_centrality", directed=False,
       params={"alpha": 0.2, "k": 2}  # Raise k for longer paths.
   )
   spectral_edges = pd.DataFrame({
       "src": ["a", "b", "c", "d", "e", "f", "c"],
       "dst": ["b", "c", "a", "e", "f", "d", "d"],
   })
   spectral_graph = graphistry.edges(
       spectral_edges, "src", "dst"
   ).materialize_nodes()
   spectral = spectral_graph.compute_networkit(
       "spectral_partitioner", directed=False,
       params={"count": 2}  # Needs more nodes than count + 1.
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

All 63 algorithms above are available as ``CALL graphistry.networkit.<alg>(...)``
procedures. The 61 node algorithms return node rows with ``nodeId`` and the
algorithm-named output column (or the name supplied through ``out_col``). The
two edge algorithms, ``spanning_edge_centrality`` and
``approx_spanning_edge_centrality``, return edge rows with ``source``,
``destination``, and the edge-score column listed in the table. Use
``CALL graphistry.networkit.<alg>.write(...)`` to attach results to the graph.

Pass algorithm options inside ``params`` or as flat procedure arguments.
Top-level options such as ``directed``, ``weights``, ``out_col``, and ``params``
work with either form.

.. code-block:: cypher

   CALL graphistry.networkit.pagerank({params: {damping: 0.85, max_iter: 100}})
   YIELD nodeId, pagerank RETURN nodeId, pagerank

Each query calls one procedure. The three-node example uses two betweenness
samples; increase the sample count for larger graphs. To run betweenness, use a separate query:

.. code-block:: cypher

   CALL graphistry.networkit.betweenness({params: {nSamples: 2, normalized: true}})
   YIELD nodeId, betweenness RETURN nodeId, betweenness

Flat options also work. Edge procedures yield their edge columns:

.. code-block:: cypher

   CALL graphistry.networkit.spanning_edge_centrality({directed: false})
   YIELD source, destination, spanning_edge_centrality
   RETURN source, destination, spanning_edge_centrality

To store triangle counts on the graph, run another query:

.. code-block:: cypher

   CALL graphistry.networkit.triangles.write({directed: false})

.. code-block:: cypher

   CALL graphistry.networkit.parallel_leiden({params: {randomize: false}})
   YIELD nodeId, parallel_leiden RETURN nodeId, parallel_leiden

.. code-block:: cypher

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
