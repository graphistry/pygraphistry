.. _cpu-backends:

Choosing a CPU graph backend
============================

Choose a CPU backend by its algorithms and edge rules. Install its optional
package before calling it. The :doc:`dispatch` page selects a PageRank backend
for you.

Capabilities
------------

The CPU plugins accept pandas, Polars, and cuDF frames. Results keep the input
frame family. Polars calls use the native Polars graph path. The plugin pages
link to tests for these frame contracts.

.. list-table:: CPU graph backend capabilities
   :header-rows: 1
   :widths: 14 25 34 16 24

   * - Backend
     - Algorithms
     - Direction and weights
     - Frames
     - Install
   * - :doc:`igraph`
     - PageRank, betweenness, community detection, centrality, and other algorithms listed on the :doc:`igraph` page.
     - Defaults depend on the algorithm. PageRank and betweenness follow edge direction. Weight and duplicate-edge rules follow the selected igraph algorithm.
     - pandas, Polars, cuDF
     - ``pip install 'graphistry[igraph]'``
   * - :doc:`scipy`
     - PageRank
     - Directed by default. Weights are strengths; parallel weights are summed. Self-loops remain.
     - pandas, Polars, cuDF
     - ``pip install 'graphistry[scipy]'``
   * - :doc:`graphblas`
     - PageRank, per-node triangle counts
     - PageRank is directed by default and sums parallel edge weights as strengths. Triangles use an undirected simple graph; loops and parallel edges do not add triangles.
     - pandas, Polars, cuDF
     - ``pip install 'graphistry[graphblas]'``
   * - :doc:`networkit`
     - PageRank, betweenness, Louvain communities, per-node triangle counts
     - PageRank and betweenness are directed by default. Louvain and triangles use undirected graphs. PageRank and Louvain weights are strengths; betweenness weights are distances.
     - pandas, Polars, cuDF
     - ``pip install 'graphistry[networkit]'``. On Python 3.13 for Linux ARM64, use conda-forge.

The plugins are optional. Install only the backend your application uses. The
NetworKit integration uses upstream NetworKit.

Result columns use the algorithm name by default. PageRank and betweenness
return float64 values. Triangle counts and Louvain community labels return
int64 values. Pass ``out_col`` to choose another node column name. The
:doc:`igraph`, :doc:`scipy`, :doc:`graphblas`, and :doc:`networkit` pages list
algorithm-specific options and errors.

Semantics
---------

The same algorithm name can use different graph rules. The tests below compare
supported results with igraph and cover the documented differences.

.. list-table:: CPU backend semantics
   :header-rows: 1
   :widths: 18 38 44

   * - Algorithm
     - Matching results
     - Contract to check
   * - PageRank
     - SciPy, GraphBLAS, and NetworKit match igraph on the pinned simple, reciprocal, and duplicate-edge fixtures. See ``test_scipy_undirected_pagerank_matches_igraph_with_duplicate_and_reciprocal_edges``, ``test_graphblas_undirected_pagerank_matches_igraph_with_duplicate_and_reciprocal_edges``, and ``test_networkit_undirected_pagerank_matches_igraph_with_duplicate_and_reciprocal_edges``.
     - Edge direction defaults to directed for these implementations. Edge weights represent strength. SciPy and GraphBLAS sum duplicate weights before PageRank; self-loops remain.
   * - Betweenness
     - NetworKit matches igraph on simple-graph cases in ``test_networkit_betweenness_matches_igraph_on_simple_graphs`` and ``test_networkit_undirected_raw_betweenness_matches_igraph``. Parallel-edge cases are pinned by ``test_networkit_unweighted_betweenness_matches_igraph_with_parallel_edges``, ``test_networkit_unweighted_betweenness_matches_igraph_on_seeded_multigraphs``, ``test_networkit_weighted_betweenness_matches_igraph_with_parallel_edges``, and ``test_networkit_weighted_betweenness_matches_igraph_when_all_edges_are_duplicates`` in ``graphistry/tests/plugins/networkit/test_networkit_algorithms.py``.
     - NetworKit treats weights as distances. Its undirected, unnormalized raw scores are scaled to match igraph. Tests pin unweighted parallel-edge multiplicity and weighted parallel paths.
   * - Triangle counts
     - GraphBLAS and NetworKit return per-node counts for simple undirected graphs.
     - Both ignore self-loops and parallel edges. Both reject directed inputs and weights. See ``test_graphblas_rejects_directed_triangle_counts``, ``test_graphblas_rejects_weighted_triangle_counts``, and ``test_networkit_triangles_reject_directed_or_weighted_inputs``.
   * - Output types
     - ``graphistry/tests/compute/gfql/test_algorithm_output_column_contracts.py`` and each plugin's algorithm schema tests pin output names and types.
     - PageRank and betweenness values are float64. Triangle counts and community labels are int64.

The backend-specific test suites contain the fixtures for direction, duplicate
edges, weights, and output types: ``graphistry/tests/plugins/test_igraph.py``,
``test_scipy.py``, ``test_graphblas.py``, and ``test_networkit.py``.

PageRank in GFQL and Cypher
---------------------------

Use ``compute_pagerank`` from Python, GFQL, or local Cypher to select a PageRank
backend. The ``backend`` option chooses the graph algorithm library. The
``engine`` option chooses dataframe execution. The same backend order and
options apply in each form. See :doc:`dispatch` for examples.

Use a backend-specific method for algorithms outside PageRank. See each plugin
page for its available methods and input rules.

Selection rules
---------------

- Need PageRank only and already depend on SciPy? Choose :doc:`scipy`.
- Need triangle counts? Choose :doc:`graphblas` or :doc:`networkit`. Both count triangles on simple undirected graphs.
- Need betweenness or Louvain? Choose :doc:`networkit` or :doc:`igraph`. NetworKit also supports sampled betweenness with ``k`` or ``nSamples``.
- Need a broad set of CPU algorithms? Choose :doc:`igraph`; its supported algorithm list is on the :doc:`igraph` page.
- Already use Polars? Choose by algorithm and edge semantics. The supported plugins keep Polars input and output frames.
- Need PageRank without choosing a direct method? Use ``compute_pagerank`` from :doc:`dispatch`. It selects cuGraph for GPU engines. For CPU frames it tries GraphBLAS, SciPy, NetworKit, then igraph. It checks package availability before the call; a computation error from the selected backend is returned to the caller.
- Need to avoid adding a dependency? Use a backend already installed in your application. If SciPy is already installed and PageRank is all you need, :doc:`scipy` is a direct option.

Performance comparisons
-----------------------

The benchmark pins report graph conversion, algorithm time, and the full call
separately. Each row includes an igraph comparison that fits the algorithm:
score error and top-k overlap for PageRank, ranking agreement for sampled
betweenness, partition overlap for communities, and exact counts for triangles.
The pin output records the fixture, host, library versions, and repetitions.
