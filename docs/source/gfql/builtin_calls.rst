.. _gfql-builtin-calls:

GFQL Built-in Call Reference
============================

The Call operation in GFQL provides access to a curated set of graph algorithms, transformations, and visualization methods. All methods are validated through a safelist to ensure security and stability.

.. contents:: Table of Contents
   :local:
   :depth: 2

Overview
--------

Call operations are invoked using the ``call()`` function within GFQL chains or Let bindings, or using typed builders for better IDE support:

.. code-block:: python

    from graphistry import call, let, ref, n, e_forward, gt

    # Pure call() chains work - filter then enrich
    result = g.gfql([
        call('filter_nodes_by_dict', {'filter_dict': {'type': 'person'}}),
        call('get_degrees', {'col': 'degree'})
    ])

    # For filter->enrich->filter patterns, use let()
    result = g.gfql(let({
        'persons': n({'type': 'person'}),
        'with_degrees': ref('persons', [call('get_degrees', {'col': 'degree'})]),
        'high_degree': ref('with_degrees', [n({'degree': gt(10)})]),
        'connected': ref('with_degrees', [n({'degree': gt(10)}), e_forward(), n()])
    }))

All Call operations:

- Validate parameters against type and value constraints
- Return a modified graph (immutable - original is unchanged)
- Can add columns to nodes or edges (schema effects)
- Are restricted to methods in the safelist for security

Call operations stay in graph state: the result remains a traversable graph with meaningful `_edges`, so you can keep matching or compose additional graph stages with `let()` / `ref()`. If you want row/tabular output, switch into row-pipeline operators such as `rows()`, `with_()`, `select()`, `return_()`, `group_by()`, or use a row-returning local Cypher `CALL ... YIELD ... RETURN ...` query.

Layout-aware consumers can detect layout helper calls without maintaining their
own string lists:

.. code-block:: python

    from graphistry.compute import call
    from graphistry.compute.gfql import (
        LAYOUT_FUNCTION_NAMES,
        RADIAL_LAYOUT_FUNCTION_NAMES,
        RADIAL_LAYOUT_KINDS,
        is_layout_chain,
        is_layout_kind,
    )

    chain = [call('time_ring_layout', {'time_col': 'ts'})]
    kind = is_layout_kind(chain)

    assert is_layout_chain(chain)
    assert kind == 'time_ring'
    assert kind in RADIAL_LAYOUT_KINDS
    assert 'time_ring_layout' in RADIAL_LAYOUT_FUNCTION_NAMES
    assert 'group_in_a_box_layout' in LAYOUT_FUNCTION_NAMES
    assert 'tree_layout' in LAYOUT_FUNCTION_NAMES

The helpers accept materialized GFQL ``Chain`` objects, list/tuple chains, Chain
wire dictionaries, and direct ``Call`` objects/dicts. Opaque strings are not
parsed, so pass native GFQL structures rather than substring-matching query
text. For legitimate pre-parse string diagnostics, use
``LAYOUT_FUNCTION_NAMES`` or ``RADIAL_LAYOUT_FUNCTION_NAMES`` as the canonical
safelisted function-name registries instead of maintaining local copies.
These registries reflect GFQL ``call()`` safelist names. Legacy ``radial_*``
names are not safelisted pygraphistry function names; normalize them before
calling these helpers.

Graph Transformation Methods
----------------------------

hypergraph
~~~~~~~~~~

Transform event data into entity relationships by connecting entities that appear together in events. This is useful for converting event-based data (logs, transactions, activities) into entity-entity graphs.

**Parameters:**

.. list-table::
   :header-rows: 1
   :widths: 20 15 15 50

   * - Parameter
     - Type
     - Required
     - Description
   * - entity_types
     - list[string]
     - No
     - Column names to use as entity types. If None, uses all columns
   * - opts
     - dict
     - No
     - Configuration options for hypergraph transformation (see below)
   * - drop_na
     - boolean
     - No
     - Whether to drop rows with NA values in entity columns (default: True)
   * - drop_edge_attrs
     - boolean
     - No
     - Whether to drop non-entity attributes from edges (default: True)
   * - verbose
     - boolean
     - No
     - Whether to print verbose output during transformation (default: False)
   * - direct
     - boolean
     - No
     - If True, creates direct entity-to-entity edges. If False, keeps hypernodes to show event connections (default: True)
   * - engine
     - string
     - No
     - Processing engine - 'pandas', 'cudf' (GPU), 'dask' (streaming), or 'auto' (default: 'auto')
   * - npartitions
     - integer
     - No
     - Number of partitions for Dask processing
   * - chunksize
     - integer
     - No
     - Chunk size for streaming processing
   * - from_edges
     - boolean
     - No
     - If True, use edges dataframe as input instead of nodes dataframe (default: False)
   * - return_as
     - string
     - No
     - What to return from hypergraph result: 'graph' (default), 'all', 'entities', 'events', 'edges', 'nodes'

**The opts Parameter:**

The ``opts`` dictionary configures advanced hypergraph behavior by controlling how entities are identified and connected. All keys are optional and the dictionary structure is validated to ensure type safety:

.. list-table::
   :header-rows: 1
   :widths: 25 20 55

   * - Key
     - Type
     - Description
   * - TITLE
     - string
     - Node title field name (default: 'nodeTitle')
   * - DELIM
     - string
     - Delimiter for composite IDs (default: '::')
   * - NODEID
     - string
     - Node ID field name (default: 'nodeID')
   * - ATTRIBID
     - string
     - Attribute ID field name (default: 'attribID')
   * - EVENTID
     - string
     - Event ID field name (default: 'EventID'). When omitted and the source contains that column, it is used as the event key with a warning; rename the source column to retain it as an attribute and generate row IDs instead.
   * - EVENTTYPE
     - string
     - Event type field name (default: 'event')
   * - SOURCE
     - string
     - Source node field name for edges (default: 'src')
   * - DESTINATION
     - string
     - Destination node field name for edges (default: 'dst')
   * - CATEGORY
     - string
     - Category field name (default: 'category')
   * - NODETYPE
     - string
     - Node type field name (default: 'type')
   * - EDGETYPE
     - string
     - Edge type field name (default: 'edgeType')
   * - NULLVAL
     - string
     - Value representing null (default: 'null')
   * - SKIP
     - list[string]
     - Column names to exclude from entity extraction. Each item must be a string
   * - CATEGORIES
     - dict[str, list[str]]
     - Maps category names to lists of values for grouping. Keys must be strings, values must be lists of strings
   * - EDGES
     - dict[str, list[str]]
     - Defines which entity types can connect to each other. Keys represent source entity types (strings), values are lists of target entity types (strings) that the source can connect to

**Examples:**

.. code-block:: python

    # Transform user-product interactions into entity graph
    events_df = pd.DataFrame({
        'user': ['alice', 'bob', 'alice'],
        'product': ['laptop', 'phone', 'tablet'],
        'timestamp': [1, 2, 3]
    })
    g = graphistry.nodes(events_df)

    # Simple transformation using typed builder (recommended)
    hg = g.gfql(hypergraph(entity_types=['user', 'product']))

    # Or using call() directly
    hg = g.gfql(call('hypergraph', {'entity_types': ['user', 'product']}))

    # Keep hypernodes to show event connections
    hg = g.gfql(hypergraph(
        entity_types=['user', 'product'],
        direct=False  # Keep hypernodes
    ))

    # Use GPU acceleration
    hg = g.gfql(hypergraph(
        entity_types=['user', 'product'],
        engine='cudf'
    ))

    # Advanced opts configuration with CATEGORIES and EDGES
    hg = g.gfql(hypergraph(
        entity_types=['user', 'product', 'category'],
        opts={
            'TITLE': 'Entity Graph',
            'SKIP': ['timestamp', 'metadata'],  # Exclude these columns
            'CATEGORIES': {
                'user_type': ['premium', 'regular', 'trial'],
                'product_type': ['electronics', 'clothing', 'books']
            },
            'EDGES': {
                'user': ['product', 'category'],  # Users connect to products and categories
                'product': ['user', 'category'],  # Products connect back to users and categories
                'category': ['product']           # Categories only connect to products
            }
        }
    ))

    # In a DAG with other operations
    from graphistry import let, ref, n

    result = g.gfql(let({
        'hg': hypergraph(entity_types=['user', 'product']),
        'filtered': ref('hg', [n({'type': 'user'})])
    }))

    # Use edges dataframe as input
    edges_df = pd.DataFrame({
        'src_user': ['alice', 'bob', 'alice'],
        'dst_item': ['laptop', 'phone', 'tablet']
    })
    g = graphistry.edges(edges_df, 'src_user', 'dst_item')

    hg = g.gfql(hypergraph(
        from_edges=True,
        entity_types=['src_user', 'dst_item']
    ))

    # Extract only entities dataframe (not full graph)
    entities_df = g.gfql(hypergraph(
        entity_types=['user', 'product'],
        return_as='entities'  # Returns DataFrame instead of Plottable
    ))

    # Extract edges only
    edges_df = g.gfql(hypergraph(
        entity_types=['user', 'product'],
        return_as='edges'
    ))

    # Combine both parameters
    entity_nodes = g.gfql(hypergraph(
        from_edges=True,
        entity_types=['src_user', 'dst_item'],
        return_as='entities'
    ))

**Use Cases:**

- **Social Network Analysis**: Transform interaction events (messages, calls) into social graphs
- **Fraud Detection**: Connect accounts, merchants, and devices from transaction events
- **Security Analysis**: Link users, IPs, and resources from access logs
- **Supply Chain**: Connect suppliers, products, and customers from order events

**Schema Effects:**

Creates a new graph structure where:

- Nodes represent unique entities from the specified columns
- Edges connect entities that appeared in the same event
- Edge attributes can include event metadata (if drop_edge_attrs=False)

**Return Value:**

By default (``return_as='graph'``), returns a Plottable graph object for method chaining. The ``return_as`` parameter controls what is returned:

- ``'graph'``: Plottable graph (default) - enables chaining like ``.plot()``
- ``'all'``: Dict with all 5 components (graph, entities, events, edges, nodes) - backward compatible with module-level ``graphistry.hypergraph()``
- ``'entities'``: DataFrame of entity nodes only
- ``'events'``: DataFrame of event/hypernode nodes only
- ``'edges'``: DataFrame of edges only
- ``'nodes'``: DataFrame of all nodes (entities + events)

.. note::
   Hypergraph transformations cannot be mixed with other operations in chains. Use as a single operation or within Let/DAG constructs for complex compositions.

.. note::
   For large datasets, consider using engine='cudf' for GPU acceleration or engine='dask' for streaming processing.

Graph Analysis Methods
----------------------

compute_cugraph
~~~~~~~~~~~~~~~

Run GPU-accelerated graph algorithms using `cuGraph <https://github.com/rapidsai/cugraph>`_, part of the `NVIDIA RAPIDS <https://rapids.ai/>`_ ecosystem.

**Parameters:**

.. list-table::
   :header-rows: 1
   :widths: 20 15 15 50

   * - Parameter
     - Type
     - Required
     - Description
   * - alg
     - string
     - Yes
     - Algorithm name (see supported algorithms below)
   * - out_col
     - string
     - No
     - Output column name (defaults to algorithm name)
   * - params
     - dict
     - No
     - Algorithm-specific parameters
   * - kind
     - string
     - No
     - Graph type hints
   * - directed
     - boolean
     - No
     - Whether to treat graph as directed
   * - G
     - None
     - No
     - Reserved (must be None if provided)

**Supported Algorithms:**

The exact procedure names mirror ``graphistry.plugins.cugraph.compute_algs``.
Current categories include:

- **Node-enriching:** ``betweenness_centrality``, ``bfs``, ``bfs_edges``, ``connected_components``, ``core_number``, ``ecg``, ``hits``, ``katz_centrality``, ``leiden``, ``louvain``, ``pagerank``, ``shortest_path``, ``shortest_path_length``, ``spectralBalancedCutClustering``, ``spectralModularityMaximizationClustering``, ``sssp``, ``strongly_connected_components``
- **Edge-enriching:** ``batched_ego_graphs``, ``edge_betweenness_centrality``, ``jaccard``, ``jaccard_w``, ``overlap``, ``overlap_coefficient``, ``overlap_w``, ``sorensen``, ``sorensen_coefficient``, ``sorensen_w``
- **Topology-returning:** ``ego_graph``, ``k_core``, ``minimum_spanning_tree``

**Examples:**

.. code-block:: python

    # PageRank with custom parameters
    g.gfql([
        call('compute_cugraph', {
            'alg': 'pagerank',
            'out_col': 'pr_score',
            'params': {'alpha': 0.85, 'max_iter': 100}
        })
    ])
    
    # Community detection
    g.gfql([
        call('compute_cugraph', {
            'alg': 'louvain',
            'out_col': 'community'
        })
    ])

    # Weakly connected components (WCC) labels
    g.gfql([
        call('compute_cugraph', {
            'alg': 'connected_components',
            'out_col': 'wcc_id',
            'directed': False
        })
    ])

    # Strongly connected components (SCC) labels
    g.gfql([
        call('compute_cugraph', {
            'alg': 'strongly_connected_components',
            'out_col': 'scc_id',
            'directed': True
        })
    ])
    
    # Betweenness centrality
    g.gfql([
        call('compute_cugraph', {
            'alg': 'betweenness_centrality',
            'out_col': 'betweenness',
            'directed': True
        })
    ])

**Schema Effects:** Depends on the algorithm family. Node algorithms add node columns, edge algorithms add edge columns, and topology-returning algorithms return a new graph topology.

**Local Cypher Modes:**

- **Procedure naming:** ``CALL graphistry.cugraph.<alg>()`` and ``CALL graphistry.cugraph.<alg>.write()`` mirror ``compute_cugraph(alg=...)`` for the supported algorithm names above.
- **Row mode for node algorithms:** ``g.gfql("CALL graphistry.cugraph.louvain()")`` returns row state with ``nodeId`` plus the default algorithm output columns in ``_nodes`` and an empty placeholder ``_edges`` frame (for example, ``assert result._edges.empty``).
- **Row mode for edge algorithms:** ``g.gfql("CALL graphistry.cugraph.edge_betweenness_centrality()")`` returns row state with ``source``, ``destination``, and the edge result columns in ``_nodes`` while leaving ``_edges`` empty.
- **Graph mode / topology mode:** ``g.gfql("CALL graphistry.cugraph.edge_betweenness_centrality.write()")`` enriches the graph in place and keeps traversable edges (for example, ``assert not result._edges.empty``). Topology-returning algorithms such as ``k_core`` and ``minimum_spanning_tree`` require ``.write()``.
- **Options map:** Local Cypher procedures accept one optional map argument. ``out_col``, ``directed``, ``kind``, and ``params`` mirror ``compute_cugraph()`` directly, and any extra keys are forwarded into the nested algorithm ``params`` dictionary. For example, ``CALL graphistry.cugraph.louvain({resolution: 1.0})`` maps to ``compute_cugraph('louvain', params={'resolution': 1.0})``.

**Parameter Discovery:** For detailed algorithm parameters, see the `cuGraph documentation <https://docs.rapids.ai/api/cugraph/stable/>`_. Parameters are passed via the ``params`` dictionary.

.. note::
   For workloads taking 5 seconds to 5 hours on CPU, consider using :ref:`gfql-remote` to offload computation to a GPU-enabled server.

compute_graphblas
~~~~~~~~~~~~~~~~~

Run sparse CPU graph algorithms with ``python-graphblas``. The base adapter
supports PageRank, personalized PageRank, and triangle counts. The optional
``graphblas-algorithms`` package adds centrality, clustering, reciprocity,
connectivity, regularity, path checks, and k-truss. It uses function names and
options found in NetworkX. Node results retain the input dataframe family.
``common_neighbors`` adds a boolean column that marks nodes shared by two
original node IDs in an undirected graph.
``jaccard`` scores explicit original-node-ID pairs in an unweighted undirected
graph and returns one edge row per pair.
``core_number`` adds each node's int64 core number in an unweighted undirected
graph.

.. list-table:: GraphBLAS parameters
   :header-rows: 1
   :widths: 20 22 58

   * - Parameter
     - Type and default
     - Description
   * - ``alg``
     - string
     - ``pagerank``, ``personalized_pagerank``, ``triangles``, ``degree_centrality``, ``in_degree_centrality``, ``out_degree_centrality``, ``betweenness_centrality``, ``hits``, ``complement``, ``reverse``,
       ``eigenvector_centrality``, ``katz_centrality``, ``clustering``, ``square_clustering``, ``reciprocity``, ``average_clustering``, ``transitivity``, ``s_metric``, ``efficiency``,
       ``has_path``, ``is_simple_path``, ``negative_edge_cycle``, ``bellman_ford_path``, ``bellman_ford_path_length``, ``lowest_common_ancestor``, ``is_connected``, ``is_isolate``, ``is_dominating_set``, ``is_weakly_connected``, ``is_regular``, ``is_k_regular``, ``is_tournament``, ``is_triad``,
       ``overall_reciprocity``, ``mutual_weight``, ``ancestors``, ``descendants``, ``descendants_at_distance``, ``node_connected_component``, ``isolates``, ``connected_components``, ``bfs_layers``, ``single_source_shortest_path_length``, ``single_target_shortest_path_length``, ``core_number``, ``all_pairs_shortest_path_length``, ``all_pairs_bellman_ford_path_length``, ``floyd_warshall``, ``floyd_warshall_predecessor_and_distance``, ``single_source_bellman_ford_path_length``, ``number_of_isolates``, ``total_triangles``, ``inter_community_edges``, ``intra_community_edges``, ``adjacency_matrix``, ``laplacian_matrix``, ``normalized_laplacian_matrix``, ``modularity_matrix``, ``directed_modularity_matrix``, ``bethe_hessian_matrix``, ``ego_graph``, ``common_neighbors``, ``jaccard``, ``cut_size``, ``volume``, ``normalized_cut_size``, ``conductance``, ``edge_expansion``, ``mixing_expansion``, ``node_expansion``, ``boundary_expansion``, or ``k_truss``.
   * - ``out_col``
     - string, algorithm name
     - Name for a node or graph-metric output column; graph transforms do not add a column.
   * - ``directed``
     - boolean or ``None``, default ``None``
     - ``None`` chooses directed PageRank, centrality and directed-predicate graphs; it chooses undirected triangle, clustering, ``is_connected``, ``node_connected_component``, ``connected_components``, ``core_number`` and k-truss graphs. Triangle counts, ``node_connected_component``, ``connected_components``, ``core_number`` and k-truss reject explicit ``True``.
   * - ``damping``
     - float, ``0.85``
     - PageRank damping factor from 0 through 1.
   * - ``max_iter``
     - integer, ``100``
     - Maximum PageRank iterations.
   * - ``tol``
     - float, ``1e-6``
     - Positive PageRank convergence tolerance.
   * - ``weights``
     - column name or sequence
     - Optional edge weights for weighted algorithms. Triangle counts reject weights.
   * - ``params``
     - mapping, ``None``
     - Personalized PageRank requires a non-empty ``personalization`` map from original node IDs to finite non-negative preferences.
       ``has_path`` takes ``source`` and ``target`` IDs. ``is_simple_path`` takes a ``nodes`` list.
       ``mutual_weight`` takes ``u`` and ``v`` IDs. ``descendants_at_distance`` takes ``source`` and ``distance``.
       ``common_neighbors`` takes ``u`` and ``v`` IDs and marks their shared neighbors in an unweighted undirected graph.
       ``jaccard`` takes up to 1,000,000 distinct-node candidate pairs in ``ebunch`` and returns one edge row per unweighted, undirected pair.
       ``core_number`` adds int64 core numbers for an unweighted undirected graph.
       GraphBLAS cut metrics take original node IDs in ``params.S``; partition metrics also accept ``params.T``. ``weights`` selects weighted mode for ``cut_size`` and ``volume``.
       ``ancestors`` and ``descendants`` take ``source`` and exclude it from their boolean node columns.
       ``node_connected_component`` takes node ID ``n`` and returns a boolean node column.
       ``connected_components`` adds an int64 node label; only equality within a component is meaningful.
       ``bfs_layers`` takes a node ID or collection in ``params.sources`` and adds directed unweighted layer numbers, with ``-1`` for nodes outside the traversal.
       ``hits`` returns separate float64 ``hubs`` and ``authorities`` node columns and does not accept ``out_col`` or edge weights.
       ``single_source_shortest_path_length`` takes ``source`` and an optional non-negative ``cutoff``; it adds int64 directed, unweighted distances and uses ``-1`` for unreachable or beyond-cutoff nodes. It rejects weights.
       ``single_target_shortest_path_length`` takes ``target`` and an optional non-negative ``cutoff``; it adds int64 directed distances to the target and uses ``-1`` for unreachable or beyond-cutoff nodes. It rejects weights.
       ``all_pairs_shortest_path_length`` returns one edge row per ordered node pair with an int64 distance, using ``-1`` for unreachable or beyond-cutoff pairs. It accepts optional non-negative ``cutoff``, rejects weights, and is limited to 1,000,000 pairs.
       ``all_pairs_bellman_ford_path_length`` returns one directed edge row per ordered node pair with float64 distances and positive infinity for unreachable pairs. It supports finite weights, including negative weights without negative cycles, and is limited to 1,000,000 pairs.
       ``floyd_warshall`` returns directed pair edges with float64 distances and positive infinity for unreachable pairs. It supports unweighted graphs or non-negative edge weights and is limited to 1,000,000 pairs.
       ``floyd_warshall_predecessor_and_distance`` returns pair edges with int64 ``predecessor_index`` (zero-based position in the bound node table, or ``-1``) and float64 ``distance``. It rejects ``out_col`` and is limited to 1,000,000 pairs.
       ``single_source_bellman_ford_path_length`` takes ``source`` and optional finite numeric ``cutoff``; it adds float64 weighted directed distances and uses positive infinity for unreachable nodes. Negative weights are supported when they do not create a reachable negative cycle.
       ``bellman_ford_path`` takes ``source`` and ``target`` and adds int64 zero-based path positions, using ``-1`` for nodes outside the path. ``bellman_ford_path_length`` returns a float64 weighted distance. ``negative_edge_cycle`` returns a boolean graph metric. These calls use directed edge weights.
       ``lowest_common_ancestor`` takes ``node1`` and ``node2`` in a directed acyclic graph and adds a boolean node column marking the ancestor; optional original-node-ID ``default`` is selected when none exists. It rejects weights.
       ``complement`` and ``reverse`` return graph transforms, preserve bound nodes, reject weights, and do not accept ``out_col``.
       ``number_of_isolates`` returns an int64 graph-metric count.
       ``is_isolate`` takes node ID ``n`` and returns a boolean graph-metric value.
       ``is_dominating_set`` takes a node collection ``nbunch`` and requires an undirected graph.
       ``isolates`` adds a boolean node column marking nodes with no incident edges.
       ``square_clustering`` returns one score per node and requires ``directed=False`` without weights.
       ``total_triangles`` returns an undirected graph-metric count and rejects weights.

Triangle counts use a simple undirected graph. They ignore self-loops and
parallel edges.

.. doc-test: skip

.. code-block:: python

   g.gfql([call("compute_graphblas", {"alg": "pagerank", "directed": False})])
   g.gfql([call("compute_graphblas", {"alg": "personalized_pagerank", "params": {"personalization": {"a": 1.0}}})])
   g.gfql([call("compute_graphblas", {"alg": "triangles", "directed": False})])
   g.gfql([call("compute_graphblas", {"alg": "common_neighbors", "params": {"u": "left", "v": "right"}})])
   g.gfql([call("compute_graphblas", {"alg": "jaccard", "params": {"ebunch": [["a", "b"], ["a", "c"]]}})])
   g.gfql([call("compute_graphblas", {"alg": "is_simple_path", "params": {"nodes": ["a", "b"]}})])

Local Cypher supports row-returning calls and graph-preserving ``.write()`` calls:

.. code-block:: cypher

   CALL graphistry.graphblas.pagerank({directed: false, params: {damping: 0.9}})
   YIELD nodeId, pagerank RETURN nodeId, pagerank

.. code-block:: cypher

   CALL graphistry.graphblas.personalized_pagerank({params: {personalization: {a: 1.0}}})
   YIELD nodeId, personalized_pagerank RETURN nodeId, personalized_pagerank

.. code-block:: cypher

   CALL graphistry.graphblas.is_simple_path({params: {nodes: ['a', 'b']}})
   YIELD nodeId, is_simple_path RETURN nodeId, is_simple_path

.. code-block:: cypher

   CALL graphistry.graphblas.mutual_weight({weights: 'weight', params: {u: 'a', v: 'b'}})
   YIELD nodeId, mutual_weight RETURN nodeId, mutual_weight

.. code-block:: cypher

   CALL graphistry.graphblas.triangles.write({directed: false})

compute_igraph
~~~~~~~~~~~~~~

Run CPU-based graph algorithms using `igraph <https://igraph.org/>`_, the comprehensive network analysis library.

**Parameters:**

.. list-table::
   :header-rows: 1
   :widths: 20 15 15 50

   * - Parameter
     - Type
     - Required
     - Description
   * - alg
     - string
     - Yes
     - Algorithm name (see supported algorithms below)
   * - out_col
     - string
     - No
     - Output column name (defaults to algorithm name)
   * - params
     - dict
     - No
     - Algorithm-specific parameters
   * - directed
     - boolean
     - No
     - Whether to treat graph as directed
   * - use_vids
     - boolean
     - No
     - Whether to use vertex IDs

**Supported Algorithms:**

The exact procedure names mirror ``graphistry.plugins.igraph.compute_algs``.
Current supported names include:

- ``articulation_points``, ``authority_score``, ``betweenness``, ``bibcoupling``, ``closeness``, ``clusters``, ``cocitation``
- ``community_edge_betweenness``, ``community_fastgreedy``, ``community_infomap``, ``community_label_propagation``, ``community_leading_eigenvector``, ``community_leiden``, ``community_multilevel``, ``community_optimal_modularity``, ``community_spinglass``, ``community_walktrap``
- ``constraint``, ``coreness``, ``eccentricity``, ``eigenvector_centrality``, ``harmonic_centrality``, ``hub_score``, ``k_core``, ``pagerank``, ``personalized_pagerank``
- Topology-returning procedures: ``gomory_hu_tree`` and ``spanning_tree``

**Examples:**

.. doc-test: xfail

.. code-block:: python

    # PageRank using igraph
    g.gfql([
        call('compute_igraph', {
            'alg': 'pagerank',
            'out_col': 'pagerank',
            'params': {'damping': 0.85}
        })
    ])
    
    # Community detection
    g.gfql([
        call('compute_igraph', {
            'alg': 'community_multilevel',
            'out_col': 'community'
        })
    ])

    # Weakly connected components (WCC) labels
    g.compute_igraph('clusters', out_col='wcc_id', params={'mode': 'weak'})

    # Strongly connected components (SCC) labels
    g.compute_igraph('clusters', out_col='scc_id', params={'mode': 'strong'})

**Schema Effects:** Most algorithms add one node column. Topology-returning algorithms such as ``gomory_hu_tree`` and ``spanning_tree`` return a new graph topology instead.

**Local Cypher Modes:**

- **Procedure naming:** ``CALL graphistry.igraph.<alg>()`` and ``CALL graphistry.igraph.<alg>.write()`` mirror ``compute_igraph(alg=...)`` for the supported algorithm names above.
- **Row mode:** ``g.gfql("CALL graphistry.igraph.pagerank()")`` returns row state with ``nodeId`` plus the default algorithm output column in ``_nodes`` and an empty placeholder ``_edges`` frame (for example, ``assert result._edges.empty``).
- **Graph mode / topology mode:** ``g.gfql("CALL graphistry.igraph.pagerank.write()")`` keeps the result in graph state with traversable edges (for example, ``assert not result._edges.empty``). Topology-returning algorithms such as ``spanning_tree`` and ``gomory_hu_tree`` require ``.write()``.
- **Options map:** Local Cypher procedures accept one optional map argument. ``out_col``, ``directed``, ``use_vids``, and ``params`` mirror ``compute_igraph()`` directly, and any extra keys are forwarded into the nested algorithm ``params`` dictionary. For example, ``CALL graphistry.igraph.pagerank({damping: 0.9, directed: false})`` maps to ``compute_igraph('pagerank', directed=False, params={'damping': 0.9})``.
- **NetworkX local subset:** The local Cypher compiler also supports a CPU ``graphistry.nx.*`` subset for parity with common cuGraph-style row outputs:

  - Node-enriching calls: ``CALL graphistry.nx.pagerank()`` / ``.write()``, ``CALL graphistry.nx.betweenness_centrality()`` / ``.write()``, ``CALL graphistry.nx.degree_centrality()`` / ``.write()``, ``CALL graphistry.nx.closeness_centrality()`` / ``.write()``, ``CALL graphistry.nx.eigenvector_centrality()`` / ``.write()``, ``CALL graphistry.nx.katz_centrality()`` / ``.write()``, ``CALL graphistry.nx.connected_components()`` / ``.write()``, ``CALL graphistry.nx.strongly_connected_components()`` / ``.write()``, ``CALL graphistry.nx.core_number()`` / ``.write()``, and ``CALL graphistry.nx.hits()`` / ``.write()``
  - Edge-enriching calls: ``CALL graphistry.nx.edge_betweenness_centrality()`` / ``.write()``
  - Topology-returning calls: ``CALL graphistry.nx.k_core.write()``

  They follow the same row-vs-``.write()`` contract as the other backends: node calls use ``nodeId`` + value column rows, edge calls use ``source`` / ``destination`` + value column rows, and topology-returning calls require ``.write()``. Multi-output ``hits`` returns ``nodeId``, ``hubs``, and ``authorities`` and does not accept ``out_col``.

  The same curated NetworkX algorithm subset is available from regular Python
  as ``g.compute_networkx(...)`` for users who do not need the local Cypher
  ``CALL`` path.

**Parameter Discovery:** For detailed algorithm parameters, see the `Python igraph documentation <https://igraph.org/python/>`_. Parameters are passed via the ``params`` dictionary.

.. note::
   Component IDs (for example, ``wcc_id`` / ``scc_id``) are partition labels and
   may differ numerically across backends or runs. Use them for grouping and
   filtering by component membership, not as stable semantic IDs.

.. note::
   For graphs with millions of edges, consider using ``compute_cugraph`` with a GPU, or :ref:`gfql-remote` if no local GPU is available.

compute_scipy
~~~~~~~~~~~~~

Compute PageRank with SciPy's sparse CPU implementation. The call adds one
score column to the bound node table and keeps the input dataframe family.

.. list-table:: SciPy PageRank parameters
   :header-rows: 1
   :widths: 20 22 58

   * - Parameter
     - Type and default
     - Description
   * - ``out_col``
     - string, ``pagerank``
     - Name for the output node column.
   * - ``directed``
     - boolean, ``True``
     - Treat edges as directed. An undirected call uses a symmetric adjacency matrix.
   * - ``damping``
     - float, ``0.85``
     - Probability of following an edge, from 0 through 1.
   * - ``max_iter``
     - integer, ``100``
     - Maximum PageRank iterations.
   * - ``tol``
     - float, ``1e-6``
     - Positive L1 convergence tolerance.
   * - ``weights``
     - column name or sequence
     - Optional non-negative edge weights.

.. doc-test: skip

.. code-block:: python

   g.gfql([call("compute_scipy", {"alg": "pagerank", "directed": False})])

The same options work through local Cypher. Bare procedures return node rows;
``.write()`` keeps the enriched graph for later matching.

.. code-block:: cypher

   CALL graphistry.scipy.pagerank({params: {damping: 0.9}})
   YIELD nodeId, pagerank RETURN nodeId, pagerank

.. code-block:: cypher

   CALL graphistry.scipy.pagerank.write({out_col: 'score'})

compute_networkit
~~~~~~~~~~~~~~~~~

Run CPU PageRank, betweenness, Louvain, Parallel Leiden, label-propagation, or
parallel connected-components detection; compute per-node triangles or local
clustering coefficients, Sfigality, Laplacian centrality, and local square clustering
coefficients, or single-source Dijkstra distances with upstream
NetworKit. For directed acyclic graphs, ``topological_sort`` adds each node's
rank in a valid topological order. Node results keep the input dataframe family,
including Polars frames.

.. list-table:: NetworKit parameters
   :header-rows: 1
   :widths: 20 28 52

   * - Parameter
     - Type and default
     - Description
   * - ``alg``
     - string
     - ``pagerank``, ``betweenness``, ``dijkstra``, ``topological_sort``, ``sfigality``, ``laplacian_centrality``, ``local_square_clustering_coefficient``, ``louvain``, ``parallel_leiden``, ``label_propagation``, ``parallel_connected_components``, ``local_clustering_coefficient``, or ``triangles``.
   * - ``out_col``
     - string, algorithm name
     - Name for the output node column.
   * - ``directed``
     - boolean or ``None``, default ``None``
     - ``None`` selects ``True`` for PageRank and betweenness, and ``False`` for Louvain and triangle counts. Triangle counts, parallel connected components, and local clustering require ``False``; ``topological_sort`` requires ``True``.
   * - ``damping``
     - float, ``0.85``
     - PageRank damping factor from 0 through 1.
   * - ``tol``
     - float, ``1e-9``
     - Positive PageRank convergence tolerance.
   * - ``max_iter``
     - positive integer or ``None``
     - Optional PageRank iteration limit.
   * - ``k`` / ``nSamples``
     - positive integer, optional
     - Use sampled betweenness instead of the exact algorithm.
   * - ``normalized``
     - boolean, ``False``
     - Normalize betweenness scores.
   * - ``weights``
     - column name or sequence
     - Optional non-negative edge weights for supported algorithms.
   * - ``params.source``
     - node identifier
     - Required source node for ``bfs`` and ``dijkstra``; Dijkstra uses optional ``weights`` as non-negative distances.

Triangle counts use a simple undirected graph and ignore self-loops and
parallel edges. Parallel connected components returns one label per component;
local clustering returns the fraction of possible neighbor-neighbor edges.
Conversion aggregates parallel edge weights for other algorithms.

.. doc-test: skip

.. code-block:: python

   g.gfql([call("compute_networkit", {"alg": "pagerank", "directed": False})])
   g.gfql([call("compute_networkit", {"alg": "betweenness", "params": {"k": 64}})])

Local Cypher supports the same parameter map:

.. code-block:: cypher

   CALL graphistry.networkit.pagerank({params: {damping: 0.85, max_iter: 100}})
   YIELD nodeId, pagerank RETURN nodeId, pagerank

.. code-block:: cypher

   CALL graphistry.networkit.betweenness({params: {nSamples: 64, normalized: true}})
   YIELD nodeId, betweenness RETURN nodeId, betweenness

.. code-block:: cypher

   CALL graphistry.networkit.triangles.write({directed: false})

.. code-block:: cypher

   CALL graphistry.networkit.parallel_leiden({params: {randomize: false, iterations: 3, gamma: 1.0}})
   YIELD nodeId, parallel_leiden RETURN nodeId, parallel_leiden

.. code-block:: cypher

   CALL graphistry.networkit.label_propagation({params: {maxIterations: 20}})
   YIELD nodeId, label_propagation RETURN nodeId, label_propagation

.. code-block:: cypher

   CALL graphistry.networkit.parallel_connected_components()
   YIELD nodeId, parallel_connected_components RETURN nodeId, parallel_connected_components

.. code-block:: cypher

   CALL graphistry.networkit.local_clustering_coefficient({directed: false})
   YIELD nodeId, local_clustering_coefficient RETURN nodeId, local_clustering_coefficient

.. code-block:: cypher

   CALL graphistry.networkit.dijkstra({params: {source: 'node-1'}, weights: 'distance'})
   YIELD nodeId, dijkstra RETURN nodeId, dijkstra

.. code-block:: cypher

   CALL graphistry.networkit.topological_sort()
   YIELD nodeId, topological_sort RETURN nodeId, topological_sort

.. code-block:: cypher

   CALL graphistry.networkit.approx_closeness({directed: false, params: {nSamples: 64, epsilon: 0.1}})
   YIELD nodeId, approx_closeness RETURN nodeId, approx_closeness

.. code-block:: cypher

   CALL graphistry.networkit.approx_betweenness({directed: false, params: {epsilon: 0.2, delta: 0.1}})
   YIELD nodeId, approx_betweenness RETURN nodeId, approx_betweenness

.. code-block:: cypher

   CALL graphistry.networkit.reverse_bfs({params: {source: 'node-1'}})
   YIELD nodeId, reverse_bfs RETURN nodeId, reverse_bfs

.. code-block:: cypher

   CALL graphistry.networkit.reachable_nodes()
   YIELD nodeId, reachable_nodes RETURN nodeId, reachable_nodes

.. code-block:: cypher

   CALL graphistry.networkit.reachable_nodes_lower_bound()
   YIELD nodeId, reachable_nodes_lower_bound RETURN nodeId, reachable_nodes_lower_bound

.. code-block:: cypher

   CALL graphistry.networkit.reachable_nodes_upper_bound()
   YIELD nodeId, reachable_nodes_upper_bound RETURN nodeId, reachable_nodes_upper_bound

.. code-block:: cypher

   CALL graphistry.networkit.independent_set({directed: false})
   YIELD nodeId, independent_set RETURN nodeId, independent_set

.. code-block:: cypher

   CALL graphistry.networkit.k_path_centrality({directed: false, params: {alpha: 0.2, k: 4}})
   YIELD nodeId, k_path_centrality RETURN nodeId, k_path_centrality

.. code-block:: cypher

   CALL graphistry.networkit.spectral_partitioner({directed: false, params: {count: 2}})
   YIELD nodeId, spectral_partitioner RETURN nodeId, spectral_partitioner

get_degrees
~~~~~~~~~~~

Calculate degree centrality for nodes (in-degree, out-degree, and total degree).

**Parameters:**

.. list-table::
   :header-rows: 1
   :widths: 20 15 15 50

   * - Parameter
     - Type
     - Required
     - Description
   * - col
     - string
     - No
     - Column name for total degree
   * - degree_in
     - string
     - No
     - Column name for in-degree
   * - degree_out
     - string
     - No
     - Column name for out-degree

**Examples:**

.. code-block:: python

    # Calculate all degree types
    g.gfql([
        call('get_degrees', {
            'col': 'total_degree',
            'degree_in': 'in_degree',
            'degree_out': 'out_degree'
        })
    ])
    
    # Calculate only total degree
    g.gfql([
        call('get_degrees', {'col': 'degree'})
    ])
    
    # Filter by degree using let()
    from graphistry import let, ref, call, n, gt

    g.gfql(let({
        'with_degrees': call('get_degrees', {'col': 'degree'}),
        'filtered': ref('with_degrees', [n({'degree': gt(10)})])
    }))

**Schema Effects:** Adds up to 3 columns to nodes (based on parameters provided).

**Local Cypher Modes:**

- **Row mode:** ``g.gfql("CALL graphistry.degree()")`` returns row state with default ``nodeId``, ``degree``, ``degree_in``, and ``degree_out`` columns in ``_nodes`` and an empty placeholder ``_edges`` frame (for example, ``assert result._edges.empty``). Add ``YIELD ... RETURN ...`` when you want to project or sort those rows explicitly.
- **Graph mode:** ``g.gfql("CALL graphistry.degree.write()")`` materializes ``degree``, ``degree_in``, and ``degree_out`` on nodes while preserving the graph for later matches with traversable edges (for example, ``assert not result._edges.empty``).

get_indegrees
~~~~~~~~~~~~~

Calculate only in-degree for nodes.

**Parameters:**

.. list-table::
   :header-rows: 1
   :widths: 20 15 15 50

   * - Parameter
     - Type
     - Required
     - Description
   * - col
     - string
     - No
     - Column name for in-degree (default: 'in_degree')

**Example:**

.. code-block:: python

    g.gfql([
        call('get_indegrees', {'col': 'incoming_connections'})
    ])

**Schema Effects:** Adds one column to nodes.

get_outdegrees
~~~~~~~~~~~~~~

Calculate only out-degree for nodes.

**Parameters:**

.. list-table::
   :header-rows: 1
   :widths: 20 15 15 50

   * - Parameter
     - Type
     - Required
     - Description
   * - col
     - string
     - No
     - Column name for out-degree (default: 'out_degree')

**Example:**

.. code-block:: python

    g.gfql([
        call('get_outdegrees', {'col': 'outgoing_connections'})
    ])

**Schema Effects:** Adds one column to nodes.

get_topological_levels
~~~~~~~~~~~~~~~~~~~~~~

Compute topological levels for directed acyclic graphs (DAGs).

**Parameters:**

.. list-table::
   :header-rows: 1
   :widths: 20 15 15 50

   * - Parameter
     - Type
     - Required
     - Description
   * - level_col
     - string
     - No
     - Column name for level (default: 'level')
   * - allow_cycles
     - boolean
     - No
     - Whether to allow cycles (default: True)

**Example:**

.. doc-test: xfail

.. code-block:: python

    # Compute DAG levels
    g.gfql([
        call('get_topological_levels', {
            'level_col': 'topo_level',
            'allow_cycles': False
        })
    ])

**Schema Effects:** Adds one column to nodes.

Layout Methods
--------------

layout_cugraph
~~~~~~~~~~~~~~

Compute GPU-accelerated graph layouts.

**Parameters:**

.. list-table::
   :header-rows: 1
   :widths: 20 15 15 50

   * - Parameter
     - Type
     - Required
     - Description
   * - layout
     - string
     - No
     - Layout algorithm (default: 'force_atlas2')
   * - params
     - dict
     - No
     - Layout-specific parameters
   * - kind
     - string
     - No
     - Graph type hints
   * - directed
     - boolean
     - No
     - Whether to treat graph as directed
   * - bind_position
     - boolean
     - No
     - Whether to bind positions to nodes
   * - x_out_col
     - string
     - No
     - X coordinate column name
   * - y_out_col
     - string
     - No
     - Y coordinate column name
   * - play
     - integer
     - No
     - Animation frames

**Supported Layouts:**

- **force_atlas2**: Force-directed layout

**Example:**

.. code-block:: python

    g.gfql([
        call('layout_cugraph', {
            'layout': 'force_atlas2',
            'params': {
                'iterations': 500,
                'outbound_attraction_distribution': True,
                'edge_weight_influence': 1.0
            }
        })
    ])

**Schema Effects:** Modifies node positions or adds position columns.

layout_igraph
~~~~~~~~~~~~~

Compute CPU-based graph layouts using igraph.

**Parameters:**

.. list-table::
   :header-rows: 1
   :widths: 20 15 15 50

   * - Parameter
     - Type
     - Required
     - Description
   * - layout
     - string
     - Yes
     - Layout algorithm name
   * - params
     - dict
     - No
     - Layout-specific parameters
   * - directed
     - boolean
     - No
     - Whether to treat graph as directed
   * - use_vids
     - boolean
     - No
     - Whether to use vertex IDs
   * - bind_position
     - boolean
     - No
     - Whether to bind positions
   * - x_out_col
     - string
     - No
     - X coordinate column name
   * - y_out_col
     - string
     - No
     - Y coordinate column name
   * - play
     - integer
     - No
     - Animation frames

**Supported Layouts:**

- **kamada_kawai**: Kamada-Kawai layout
- **fruchterman_reingold**: Fruchterman-Reingold force-directed
- **circle**: Circular layout
- **grid**: Grid layout
- **random**: Random layout
- **drl**: Distributed Recursive Layout
- **lgl**: Large Graph Layout
- **graphopt**: GraphOpt layout
- Many more...

**Example:**

.. doc-test: xfail

.. code-block:: python

    g.gfql([
        call('layout_igraph', {
            'layout': 'fruchterman_reingold',
            'params': {'niter': 500}
        })
    ])

**Schema Effects:** Modifies node positions or adds position columns.

layout_graphviz
~~~~~~~~~~~~~~~

Compute layouts using Graphviz algorithms.

**Parameters:**

.. list-table::
   :header-rows: 1
   :widths: 20 15 15 50

   * - Parameter
     - Type
     - Required
     - Description
   * - prog
     - string
     - No
     - Graphviz program (default: 'dot')
   * - args
     - string
     - No
     - Additional Graphviz arguments
   * - directed
     - boolean
     - No
     - Whether graph is directed
   * - bind_position
     - boolean
     - No
     - Whether to bind positions
   * - x_out_col
     - string
     - No
     - X coordinate column name
   * - y_out_col
     - string
     - No
     - Y coordinate column name
   * - play
     - integer
     - No
     - Animation frames

**Supported Programs:**

- **dot**: Hierarchical layout
- **neato**: Spring model layout
- **fdp**: Force-directed layout
- **sfdp**: Scalable force-directed
- **circo**: Circular layout
- **twopi**: Radial layout

**Example:**

.. code-block:: python

    # Hierarchical layout
    g.gfql([
        call('layout_graphviz', {
            'prog': 'dot',
            'directed': True
        })
    ])
    
    # Circular layout
    g.gfql([
        call('layout_graphviz', {'prog': 'circo'})
    ])

**Schema Effects:** Modifies node positions or adds position columns.

fa2_layout
~~~~~~~~~~

Apply ForceAtlas2 layout algorithm (CPU-based implementation).

.. note::
   This is a CPU-based ForceAtlas2 implementation. For GPU acceleration, use ``call('layout_cugraph', {'layout': 'force_atlas2'})`` instead.

**Parameters:**

.. list-table::
   :header-rows: 1
   :widths: 20 15 15 50

   * - Parameter
     - Type
     - Required
     - Description
   * - fa2_params
     - dict
     - No
     - ForceAtlas2 parameters

**Example:**

.. doc-test: xfail

.. code-block:: python

    g.gfql([
        call('fa2_layout', {
            'fa2_params': {
                'iterations': 1000,
                'gravity': 1.0,
                'scaling_ratio': 2.0
            }
        })
    ])

**Schema Effects:** Modifies node positions.

group_in_a_box_layout
~~~~~~~~~~~~~~~~~~~~~

Apply group-in-a-box layout that organizes nodes into rectangular regions by community.

PyGraphistry's implementation is optimized for large graphs on both CPU and GPU.

**References:**
- Paper: `Group-in-a-box Layout for Multi-faceted Analysis of Communities <https://www.cs.umd.edu/users/ben/papers/Rodrigues2011Group.pdf>`_
- Blog post: `GPU Group-In-A-Box Layout for Larger Social Media Investigations <https://www.graphistry.com/blog/gpu-group-in-a-box-layout-for-larger-social-media-investigations>`_

**Parameters:**

.. list-table::
   :header-rows: 1
   :widths: 20 15 15 50

   * - Parameter
     - Type
     - Required
     - Description
   * - partition_alg
     - string
     - No
     - Community detection algorithm (e.g., 'louvain')
   * - partition_params
     - dict
     - No
     - Parameters for partition algorithm
   * - layout_alg
     - string/callable
     - No
     - Layout algorithm for each box
   * - layout_params
     - dict
     - No
     - Parameters for layout algorithm
   * - x
     - number
     - No
     - X coordinate of bounding box
   * - y
     - number
     - No
     - Y coordinate of bounding box
   * - w
     - number
     - No
     - Width of bounding box
   * - h
     - number
     - No
     - Height of bounding box
   * - encode_colors
     - boolean
     - No
     - Whether to encode communities as colors
   * - colors
     - list[string]
     - No
     - List of colors for communities
   * - partition_key
     - string
     - No
     - Existing column to use as partition
   * - engine
     - string
     - No
     - Engine ('auto', 'cpu', 'gpu', 'pandas', 'cudf')

**Examples:**

.. doc-test: xfail

.. code-block:: python

    # Basic usage - auto-detect communities
    g.gfql([
        call('group_in_a_box_layout')
    ])
    
    # Use specific partition algorithm
    g.gfql([
        call('group_in_a_box_layout', {
            'partition_alg': 'louvain',
            'engine': 'cpu'
        })
    ])
    
    # Use existing partition column
    g.gfql([
        call('group_in_a_box_layout', {
            'partition_key': 'department',
            'encode_colors': True
        })
    ])
    
    # Full control over layout
    g.gfql([
        call('group_in_a_box_layout', {
            'partition_alg': 'louvain',
            'layout_alg': 'force_atlas2',
            'x': 0, 'y': 0, 'w': 1000, 'h': 1000,
            'colors': ['#ff0000', '#00ff00', '#0000ff']
        })
    ])

**Schema Effects:** Modifies node positions and optionally adds color encoding.

circle_layout
~~~~~~~~~~~~~

Arrange nodes in a circular layout.

**Parameters:**

.. list-table::
   :header-rows: 1
   :widths: 20 15 15 50

   * - Parameter
     - Type
     - Required
     - Description
   * - bounding_box
     - list[number]
     - No
     - ``[cx, cy, width, height]`` bounding box. If omitted, the graph must already have ``x``/``y`` node positions.
   * - ring_spacing
     - number
     - No
     - Spacing between rings
   * - point_spacing
     - number
     - No
     - Spacing between points
   * - partition_by
     - string or list[string]
     - No
     - Node column(s) for partitioned circles
   * - sort_by
     - string or list[string]
     - No
     - Accepted but currently has no effect; circle order is always by node id
   * - ascending
     - boolean or list[boolean]
     - No
     - Accepted but currently has no effect
   * - na_position
     - string
     - No
     - ``'first'`` or ``'last'``; accepted but currently has no effect
   * - ignore_index
     - boolean
     - No
     - Accepted but currently has no effect
   * - engine
     - string
     - No
     - Engine (``'auto'``, ``'pandas'``, ``'cudf'``, ``'dask'``, ``'dask_cudf'``)

**Example:**

.. code-block:: python

    g.gfql([
        call('circle_layout', {
            'bounding_box': [0, 0, 1000, 1000],
            'engine': 'pandas'
        })
    ])

**Schema Effects:** Modifies node positions.

tree_layout
~~~~~~~~~~~

Apply the Sugiyama-style layered layout to a tree, DAG or cyclic graph. Disconnected components are placed side by side.

**Parameters:**

.. list-table::
   :header-rows: 1
   :widths: 20 15 15 50

   * - Parameter
     - Type
     - Required
     - Description
   * - level_col
     - string
     - No
     - Output level column
   * - level_sort_values_by
     - string or list[string]
     - No
     - Column(s) for ordering nodes within levels
   * - level_sort_values_by_ascending
     - boolean
     - No
     - Sort direction for level ordering
   * - width
     - number
     - No
     - Layout width multiplier
   * - height
     - number
     - No
     - Layout height multiplier
   * - rotate
     - number
     - No
     - Rotation in degrees
   * - allow_cycles
     - boolean
     - No
     - Whether to tolerate cyclic inputs
   * - root
     - string/number/boolean
     - No
     - Optional root node id

**Example:**

.. code-block:: python

    g.gfql([
        call('tree_layout', {'level_col': 'level'})
    ])

**Schema Effects:** Modifies node positions and adds a level column.

mercator_layout
~~~~~~~~~~~~~~~

Project latitude/longitude node columns into local Mercator coordinates.

**Parameters:**

.. list-table::
   :header-rows: 1
   :widths: 20 15 15 50

   * - Parameter
     - Type
     - Required
     - Description
   * - scale_for_graphistry
     - boolean
     - No
     - Use scaled coordinates suitable for Graphistry visualization

**Example:**

.. code-block:: python

    geo_nodes = pd.DataFrame({
        'id': ['nyc', 'sf'],
        'latitude': [40.7128, 37.7749],
        'longitude': [-74.0060, -122.4194],
    })

    graphistry.nodes(geo_nodes, 'id').gfql([
        call('mercator_layout')
    ])

**Schema Effects:** Modifies node positions.

modularity_weighted_layout
~~~~~~~~~~~~~~~~~~~~~~~~~~

Prepare a community-weighted layout by weighting edges within and across communities.

**Parameters:**

.. list-table::
   :header-rows: 1
   :widths: 20 15 15 50

   * - Parameter
     - Type
     - Required
     - Description
   * - community_col
     - string
     - No
     - Existing node community column
   * - community_alg
     - string
     - No
     - Community algorithm when ``community_col`` is omitted
   * - community_params
     - dict
     - No
     - Community algorithm parameters
   * - same_community_weight
     - number
     - No
     - Edge weight for within-community edges
   * - cross_community_weight
     - number
     - No
     - Edge weight for cross-community edges
   * - edge_influence
     - number
     - No
     - Graphistry edge influence setting
   * - engine
     - string
     - No
     - Engine (``'auto'``, ``'pandas'``, ``'cudf'``)

**Example:**

.. code-block:: python

    g.gfql([
        call('modularity_weighted_layout', {'community_col': 'department'})
    ])

**Schema Effects:** Adds edge weight columns and binds edge weight. May add a community column when ``community_col`` is omitted.

Filtering and Transformation Methods
------------------------------------

filter_nodes_by_dict
~~~~~~~~~~~~~~~~~~~~

Filter nodes based on attribute values.

**Parameters:**

.. list-table::
   :header-rows: 1
   :widths: 20 15 15 50

   * - Parameter
     - Type
     - Required
     - Description
   * - filter_dict
     - dict
     - Yes
     - Dictionary of attribute: value pairs to match

**Examples:**

.. code-block:: python

    # Filter by single attribute
    g.gfql([
        call('filter_nodes_by_dict', {
            'filter_dict': {'type': 'person'}
        })
    ])
    
    # Filter by multiple attributes
    g.gfql([
        call('filter_nodes_by_dict', {
            'filter_dict': {'type': 'server', 'status': 'active'}
        })
    ])

**Schema Effects:** None (only filters existing data).

filter_edges_by_dict
~~~~~~~~~~~~~~~~~~~~

Filter edges based on attribute values.

**Parameters:**

.. list-table::
   :header-rows: 1
   :widths: 20 15 15 50

   * - Parameter
     - Type
     - Required
     - Description
   * - filter_dict
     - dict
     - Yes
     - Dictionary of attribute: value pairs to match

**Example:**

.. code-block:: python

    g.gfql([
        call('filter_edges_by_dict', {
            'filter_dict': {'weight': 1.0, 'type': 'strong'}
        })
    ])

**Schema Effects:** None (only filters existing data).

hop
~~~

Traverse the graph N steps from current nodes.

**Parameters:**

.. list-table::
   :header-rows: 1
   :widths: 20 15 15 50

   * - Parameter
     - Type
     - Required
     - Description
   * - hops
     - integer
     - No*
     - Number of hops (required unless to_fixed_point=True)
   * - to_fixed_point
     - boolean
     - No
     - Traverse until no new nodes found
   * - direction
     - string
     - No
     - 'forward', 'reverse', or 'undirected'
   * - edge_match
     - dict
     - No
     - Filter edges during traversal
   * - source_node_match
     - dict
     - No
     - Filter source nodes
   * - destination_node_match
     - dict
     - No
     - Filter destination nodes
   * - source_node_query
     - string
     - No
     - Query string for source nodes
   * - edge_query
     - string
     - No
     - Query string for edges
   * - destination_node_query
     - string
     - No
     - Query string for destination nodes
   * - return_as_wave_front
     - boolean
     - No
     - Return only new nodes from last hop

**Examples:**

.. code-block:: python

    # Simple N-hop traversal
    g.gfql([
        n({'id': 'start'}),
        call('hop', {'hops': 2, 'direction': 'forward'})
    ])
    
    # Traverse to fixed point
    g.gfql([
        n({'infected': True}),
        call('hop', {
            'to_fixed_point': True,
            'direction': 'undirected'
        })
    ])
    
    # Filtered traversal
    g.gfql([
        n({'type': 'server'}),
        call('hop', {
            'hops': 3,
            'edge_match': {'protocol': 'ssh'},
            'destination_node_match': {'status': 'active'}
        })
    ])

**Schema Effects:** None (returns subgraph).

collapse
~~~~~~~~

Merge nodes based on a shared attribute value.

**Parameters:**

.. list-table::
   :header-rows: 1
   :widths: 20 15 15 50

   * - Parameter
     - Type
     - Required
     - Description
   * - column
     - string
     - Yes
     - Column to group nodes by
   * - attribute_columns
     - list[string]
     - No
     - Columns to aggregate
   * - col_aggregations
     - dict
     - No
     - Aggregation functions per column
   * - self_edges
     - boolean
     - No
     - Whether to keep self-edges

**Example:**

.. doc-test: xfail

.. code-block:: python

    # Collapse by department
    g.gfql([
        call('collapse', {
            'column': 'department',
            'self_edges': False
        })
    ])

**Schema Effects:** Modifies node structure based on collapse.

drop_nodes
~~~~~~~~~~

Remove nodes based on a column value.

**Parameters:**

.. list-table::
   :header-rows: 1
   :widths: 20 15 15 50

   * - Parameter
     - Type
     - Required
     - Description
   * - nodes
     - list or dict
     - Yes
     - Node IDs to drop (list) or filter specification (dict)

**Example:**

.. code-block:: python

    # Drop specific nodes by ID
    g.gfql([
        call('drop_nodes', {'nodes': ['node_id_1', 'node_id_2']})
    ])

    # Drop nodes matching a filter — use filter_nodes_by_dict first, then drop
    inactive = g._nodes[g._nodes['status'] == 'inactive']['id'].tolist()
    g.gfql([
        call('drop_nodes', {'nodes': inactive})
    ])

**Schema Effects:** None (only removes nodes).

keep_nodes
~~~~~~~~~~

Keep only nodes where a column is True.

**Parameters:**

.. list-table::
   :header-rows: 1
   :widths: 20 15 15 50

   * - Parameter
     - Type
     - Required
     - Description
   * - nodes
     - list or dict
     - Yes
     - Node IDs to keep (list) or filter specification (dict)

**Example:**

.. code-block:: python

    # Keep specific nodes by ID
    g.gfql([
        call('keep_nodes', {'nodes': ['node_id_1', 'node_id_2']})
    ])

    # Keep nodes matching a filter — use dict form for column-based filtering
    g.gfql([
        call('keep_nodes', {'nodes': {'importance': [True]}})
    ])

**Schema Effects:** None (only filters nodes).

materialize_nodes
~~~~~~~~~~~~~~~~~

Generate a node table from edges when only edges are provided.

**Parameters:**

.. list-table::
   :header-rows: 1
   :widths: 20 15 15 50

   * - Parameter
     - Type
     - Required
     - Description
   * - reuse
     - boolean
     - No
     - Whether to reuse existing node table

**Example:**

.. code-block:: python

    # Create nodes from edges
    g_edges_only = graphistry.edges(edges, 's', 'd')
    g_edges_only.gfql([
        call('materialize_nodes')
    ])

**Schema Effects:** Creates node table if missing.

prune_self_edges
~~~~~~~~~~~~~~~~

Remove edges where source equals destination.

**Parameters:** None

**Example:**

.. code-block:: python

    g.gfql([
        call('prune_self_edges')
    ])

**Schema Effects:** None (only removes edges).

Visual Encoding Methods
-----------------------

encode_point_color
~~~~~~~~~~~~~~~~~~

Map node attributes to colors.

**Parameters:**

.. list-table::
   :header-rows: 1
   :widths: 20 15 15 50

   * - Parameter
     - Type
     - Required
     - Description
   * - column
     - string
     - Yes
     - Column to encode as color
   * - palette
     - list
     - No
     - Color palette
   * - as_continuous
     - boolean
     - No
     - Treat as continuous scale
   * - as_categorical
     - boolean
     - No
     - Treat as categorical
   * - categorical_mapping
     - dict
     - No
     - Explicit value-to-color mapping
   * - default_mapping
     - string/int
     - No
     - Default color for unmapped values

**Example:**

.. code-block:: python

    # Categorical color mapping
    g.gfql([
        call('encode_point_color', {
            'column': 'department',
            'categorical_mapping': {
                'sales': 'blue',
                'engineering': 'green',
                'marketing': 'red'
            }
        })
    ])
    
    # Continuous color scale
    g.gfql([
        call('encode_point_color', {
            'column': 'risk_score',
            'palette': ['green', 'yellow', 'red'],
            'as_continuous': True
        })
    ])

**Schema Effects:** Adds color encoding column.

encode_edge_color
~~~~~~~~~~~~~~~~~

Map edge attributes to colors.

**Parameters:**

.. list-table::
   :header-rows: 1
   :widths: 20 15 15 50

   * - Parameter
     - Type
     - Required
     - Description
   * - column
     - string
     - Yes
     - Column to encode as color
   * - palette
     - list
     - No
     - Color palette
   * - as_continuous
     - boolean
     - No
     - Treat as continuous scale
   * - as_categorical
     - boolean
     - No
     - Treat as categorical
   * - categorical_mapping
     - dict
     - No
     - Explicit value-to-color mapping
   * - default_mapping
     - string/int
     - No
     - Default color for unmapped values

**Example:**

.. code-block:: python

    g.gfql([
        call('encode_edge_color', {
            'column': 'relationship_type',
            'categorical_mapping': {
                'friend': 'blue',
                'colleague': 'green',
                'family': 'purple'
            }
        })
    ])

**Schema Effects:** Adds color encoding column to edges.

encode_point_size
~~~~~~~~~~~~~~~~~

Map node attributes to sizes.

**Parameters:**

.. list-table::
   :header-rows: 1
   :widths: 20 15 15 50

   * - Parameter
     - Type
     - Required
     - Description
   * - column
     - string
     - Yes
     - Column to encode as size
   * - categorical_mapping
     - dict
     - No
     - Value-to-size mapping
   * - default_mapping
     - number
     - No
     - Default size

**Example:**

.. code-block:: python

    g.gfql([
        call('encode_point_size', {
            'column': 'importance',
            'categorical_mapping': {
                'low': 10,
                'medium': 20,
                'high': 40
            }
        })
    ])

**Schema Effects:** Adds size encoding column.

encode_point_icon
~~~~~~~~~~~~~~~~~

Map node attributes to icons.

**Parameters:**

.. list-table::
   :header-rows: 1
   :widths: 20 15 15 50

   * - Parameter
     - Type
     - Required
     - Description
   * - column
     - string
     - Yes
     - Column to encode as icon
   * - categorical_mapping
     - dict
     - No
     - Value-to-icon mapping
   * - default_mapping
     - string
     - No
     - Default icon

**Example:**

.. code-block:: python

    g.gfql([
        call('encode_point_icon', {
            'column': 'device_type',
            'categorical_mapping': {
                'server': 'server',
                'laptop': 'laptop',
                'phone': 'mobile'
            }
        })
    ])

**Schema Effects:** Adds icon encoding column.

Utility Methods
---------------

name
~~~~

Set the visualization name.

**Parameters:**

.. list-table::
   :header-rows: 1
   :widths: 20 15 15 50

   * - Parameter
     - Type
     - Required
     - Description
   * - name
     - string
     - Yes
     - Name for the visualization

**Example:**

.. code-block:: python

    g.gfql([
        call('name', {'name': 'Network Analysis Results'})
    ])

**Schema Effects:** None (sets metadata).

description
~~~~~~~~~~~

Set the visualization description.

**Parameters:**

.. list-table::
   :header-rows: 1
   :widths: 20 15 15 50

   * - Parameter
     - Type
     - Required
     - Description
   * - description
     - string
     - Yes
     - Description text

**Example:**

.. code-block:: python

    g.gfql([
        call('description', {
            'description': 'PageRank analysis of social network'
        })
    ])

**Schema Effects:** None (sets metadata).

Error Handling
--------------

Call operations validate all parameters and will raise specific errors:

.. code-block:: python

    from graphistry.compute.exceptions import GFQLTypeError, ErrorCode
    
    try:
        # Wrong: function not in safelist
        g.gfql([call('invalid_function')])
    except GFQLTypeError as e:
        print(f"Error {e.code}: {e.message}")  # E303: Function not in safelist
    
    try:
        # Wrong: missing required parameter
        g.gfql([call('filter_nodes_by_dict')])
    except GFQLTypeError as e:
        print(f"Error {e.code}: {e.message}")  # E105: Missing required parameter
    
    try:
        # Wrong: invalid parameter type
        g.gfql([call('hop', {'hops': 'two'})])
    except GFQLTypeError as e:
        print(f"Error {e.code}: {e.message}")  # E201: Type mismatch

Common Error Codes:

- **E303**: Function not in safelist
- **E105**: Missing required parameter
- **E201**: Parameter type mismatch
- **E303**: Unknown parameter
- **E301**: Required column not found (runtime)

Best Practices
--------------

1. **Use Specific Algorithms**: Instead of generic "pagerank", use the appropriate compute method:

   .. code-block:: python

       # Good: Explicit algorithm selection
       call('compute_cugraph', {'alg': 'pagerank'})  # GPU
       call('compute_igraph', {'alg': 'pagerank'})   # CPU
       
       # Bad: Non-existent generic method
       call('pagerank')  # ERROR: Not in safelist

2. **Filter Early**: Place filtering operations early in chains:

   .. code-block:: python

       # Good: Filter before expensive operations
       g.gfql([
           call('filter_nodes_by_dict', {'filter_dict': {'active': True}}),
           call('compute_cugraph', {'alg': 'pagerank'})
       ])

3. **Name Output Columns**: Use descriptive column names:

   .. code-block:: python

       # Good: Clear column naming
       call('compute_cugraph', {
           'alg': 'louvain',
           'out_col': 'community_id'
       })

4. **Check Schema Effects**: Be aware of columns added by operations:

   .. code-block:: python

       # After get_degrees, these columns exist - use let() for mixed operations:
       from graphistry import let, ref, call, n, gt

       g.gfql(let({
           'enriched': call('get_degrees', {
               'col': 'total',
               'degree_in': 'incoming',
               'degree_out': 'outgoing'
           }),
           'filtered': ref('enriched', [n({'total': gt(10)})])  # Filter on degree
       }))

See Also
--------

- :ref:`gfql-quick` - GFQL quick reference
- :ref:`gfql-specifications` - Complete GFQL specification  
- :ref:`gfql-predicates-quick` - Predicate reference for filtering
