.. _10min-gfql:

10 Minutes to GFQL
==================

.. image:: _static/gfql-mascot.png
   :alt: GFQL mascot
   :width: 200px
   :align: center

Follow transactions in your dataframes with Cypher or Python. No graph database required.
GFQL vectorizes queries on CPU or GPU, starting with 20 edges.
A one-hop CPU query ran on a graph with :doc:`nearly 2 billion edges in seconds <benchmark_graphframes>`.

Key Benefits
------------

- **Query your existing dataframes.** Start with pandas, Polars, or cuDF and
  :doc:`choose an engine <engines>` for your data.
- **Run on CPU or GPU.** See how GFQL :doc:`compares with Kuzu, Memgraph,
  Neo4j, and Spark GraphFrames <performance>`.
- **Write Cypher or Python.** Install GFQL with pip and run Cypher strings or
  Python chains without setting up a server.
- **Catch errors before execution.** :doc:`Validate queries <validation/fundamentals>`
  and use structured error codes to :doc:`help agents correct them <validation/llm>`.
- **Use results in Python.** Analyze the returned dataframes with your usual
  tools or visualize the graph with PyGraphistry.

Choose a Python package
-----------------------

- For local queries, run ``python -m pip install gfql``. The
  :doc:`quickstart` walks through a complete example, including visualization.
- For the full PyGraphistry API, run ``python -m pip install graphistry``.
  If you already use PyGraphistry, you can query your graphs directly.

Both installs include pandas.

Sample Dataset
--------------

Use the same people, company, and transactions for either package.

.. raw:: html

   <figure class="align-center">
     <img src="../_static/gfql/gfql_sample_graph.svg" alt="Sample GFQL graph rendered with plot_static" style="width: 90%;" />
     <figcaption>Sample graph rendered with <code>plot_static()</code>.</figcaption>
   </figure>

.. code-block:: python

    import pandas as pd

    nodes_df = pd.DataFrame({
        'id': ['a', 'b', 'c', 'tx1', 'tx2'],
        'type': ['person', 'person', 'company', 'transaction', 'transaction'],
        'risk1': [False, False, False, True, False],
        'risk2': [False, False, False, False, True],
    })
    edges_df = pd.DataFrame({
        'src': ['a', 'b', 'a', 'tx1', 'tx2'],
        'dst': ['b', 'c', 'tx1', 'tx2', 'c'],
        'e_type': ['knows', 'works_at', 'sent', 'transfer', 'received'],
        'interesting': [True, True, False, False, False],
    })

Build the graph with either package
-----------------------------------

**With gfql**, use ``Graph`` to bind the tables. A query that returns rows
exposes them as ``.nodes``. Call ``to_graphistry()`` to use the full API for
the rest of this guide. It returns the underlying graph without copying the data.

.. doc-test: skip

.. code-block:: python

    import gfql

    graph = gfql.Graph(nodes=nodes_df, edges=edges_df, node="id",
                       source="src", destination="dst")
    people = graph.gfql("MATCH (n {type: 'person'}) RETURN n.id AS id")
    print(people.nodes)
    g = graph.to_graphistry()

**With PyGraphistry**, bind the same columns directly. Read returned rows
from ``._nodes``.

.. code-block:: python

    import graphistry

    g = graphistry.edges(edges_df, "src", "dst").nodes(nodes_df, "id")
    people = g.gfql("MATCH (n {type: 'person'}) RETURN n.id AS id")
    print(people._nodes)

Both queries return the person IDs ``a`` and ``b``. Either path leaves you with
a PyGraphistry graph named ``g`` for the following examples.

Two Syntax Styles
------------------

GFQL supports two syntax styles through the same ``g.gfql(...)`` entrypoint:

**Cypher strings** — familiar if you know SQL or Cypher:

.. code-block:: python

    # Filter nodes — returns a DataFrame
    nodes_df = g.gfql("MATCH (n {type: 'person'}) RETURN n")._nodes

.. doc-test: skip

.. code-block:: python

    # Extract a subgraph — returns a graph with ._nodes and ._edges
    g2 = g.gfql("GRAPH { MATCH (a)-[e]->(b) WHERE e.interesting = true }")

**Native chain syntax** — composable Python objects:

.. code-block:: python

    from graphistry import n, e_forward

    # Same node filter, chain form
    nodes_df = g.gfql([ n({"type": "person"}) ])._nodes

.. doc-test: skip

.. code-block:: python

    # Same subgraph extraction, chain form
    g2 = g.gfql([ e_forward({"interesting": True}) ])

Both styles run on the same vectorized engine, with the same CPU/GPU
acceleration. Use whichever you prefer — or mix them.

Examples
--------

1. Find Nodes of a Certain Type
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    # Cypher style — returns a DataFrame of matching nodes
    nodes_df = g.gfql("MATCH (n {type: 'person'}) RETURN n")._nodes

    # Equivalent chain style
    from graphistry import n
    nodes_df = g.gfql([ n({"type": "person"}) ])._nodes
    # nodes_df: DataFrame with 'a' and 'b' (the person nodes)

.. graphviz::

   digraph filter_nodes {
       rankdir=LR;
       node [shape=ellipse];

       a [label="a\nperson", style="filled,bold", fillcolor="#90EE90", penwidth=3, color="#228B22"];
       b [label="b\nperson", style="filled,bold", fillcolor="#90EE90", penwidth=3, color="#228B22"];
       c [label="c\ncompany", shape=box, style=filled, fillcolor="#D3D3D3", color="#A9A9A9", fontcolor="#696969"];
       tx1 [label="tx1\ntransaction", shape=diamond, style=filled, fillcolor="#D3D3D3", color="#A9A9A9", fontcolor="#696969"];
       tx2 [label="tx2\ntransaction", shape=diamond, style=filled, fillcolor="#D3D3D3", color="#A9A9A9", fontcolor="#696969"];

       a -> b [color="#A9A9A9"];
       b -> c [color="#A9A9A9"];
       a -> tx1 [color="#A9A9A9"];
       tx1 -> tx2 [color="#A9A9A9"];
       tx2 -> c [color="#A9A9A9"];
   }

2. Find 2-Hop Edge Sequences with an Attribute
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Find paths of exactly two hops where both edges have ``interesting=True``.
The Cypher query returns the path ``a → b → c`` as a graph.

.. code-block:: python

    g2 = g.gfql("""
        GRAPH {
            MATCH (a)-[e1]->(b)-[e2]->(c)
            WHERE e1.interesting = true AND e2.interesting = true
        }
    """)

For **up to two hops**, use a Python traversal. It finds the same two
edges in this example. If only ``a → b`` were marked interesting, the
traversal would keep that edge and the two-hop Cypher query would return
an empty graph.

.. code-block:: python

    from graphistry import e_forward

    nearby = g.gfql([e_forward({"interesting": True}, hops=2)])

If you have registered with Graphistry, call ``g2.plot()`` to visualize
the two-hop paths.

.. graphviz::

   digraph two_hop {
       rankdir=LR;
       node [shape=ellipse];

       a [label="a\nperson", style="filled,bold", fillcolor="#90EE90", penwidth=3, color="#228B22"];
       b [label="b\nperson", style="filled,bold", fillcolor="#90EE90", penwidth=3, color="#228B22"];
       c [label="c\ncompany", shape=box, style="filled,bold", fillcolor="#90EE90", penwidth=3, color="#228B22"];
       tx1 [label="tx1\ntransaction", shape=diamond, style=filled, fillcolor="#D3D3D3", color="#A9A9A9", fontcolor="#696969"];
       tx2 [label="tx2\ntransaction", shape=diamond, style=filled, fillcolor="#D3D3D3", color="#A9A9A9", fontcolor="#696969"];

       a -> b [label="interesting", style=bold, color="#228B22", penwidth=2];
       b -> c [label="interesting", style=bold, color="#228B22", penwidth=2];
       a -> tx1 [color="#A9A9A9"];
       tx1 -> tx2 [color="#A9A9A9"];
       tx2 -> c [color="#A9A9A9"];
   }

3. Find Nodes 1-2 Hops Away and Label Each Hop
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Label hops in your traversal to analyze specific relationships.

**Example: Find nodes up to 2 hops away from node "a" and label each hop**

.. code-block:: python

    from graphistry import n, e_undirected

    g_2_hops = g.gfql([
        n({g._node: "a"}),
        e_undirected(name="hop1"),
        e_undirected(name="hop2")
    ])
    first_hop_edges = g_2_hops._edges[ g_2_hops._edges.hop1 == True ]
    # first_hop_edges: edges directly connected to 'a' (hop1=True)

The Cypher form returns the same subgraph. Cypher has no per-hop label, so use
the chain form when you need the ``hop1`` / ``hop2`` columns:

.. code-block:: python

    g_2_hops_cypher = g.gfql("GRAPH { MATCH (a {id: 'a'})-[hop1]-(b)-[hop2]-(c) }")
    assert set(g_2_hops_cypher._nodes['id']) == set(g_2_hops._nodes['id'])

**Explanation:**

- ``n({g._node: "a"})`` starts the traversal from node ``"a"`` where ``g._node`` is the identifying column name.
- ``e_undirected(name="hop1")`` traverses undirected edges and labels them as ``hop1``.
- ``e_undirected(name="hop2")`` continues traversal and labels edges as ``hop2``.
- The labels allow you to filter and analyze edges from specific hops.

.. graphviz::

   digraph labeled_hops {
       rankdir=LR;
       node [shape=ellipse];

       a [label="a (start)", style="filled,bold", fillcolor="#87CEEB", penwidth=3, color="#4682B4"];
       b [label="b\nhop1", style="filled,bold", fillcolor="#90EE90", penwidth=3, color="#228B22"];
       c [label="c\nhop2", shape=box, style="filled,bold", fillcolor="#90EE90", penwidth=3, color="#228B22"];
       tx1 [label="tx1\nhop1", shape=diamond, style="filled,bold", fillcolor="#90EE90", penwidth=3, color="#228B22"];
       tx2 [label="tx2\nhop2", shape=diamond, style=filled, fillcolor="#D3D3D3", color="#A9A9A9", fontcolor="#696969"];

       a -> b [label="hop1", style=bold, color="#228B22", penwidth=2];
       b -> c [label="hop2", style=bold, color="#228B22", penwidth=2];
       a -> tx1 [label="hop1", style=bold, color="#228B22", penwidth=2];
       tx1 -> tx2 [label="hop2", color="#A9A9A9"];
       tx2 -> c [color="#A9A9A9"];
   }

4. Query for Transaction Nodes Between Risky Nodes
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Chain multiple traversals to find patterns between nodes.

**Example: Find risk2 transactions reachable from risk1 nodes**

.. code-block:: python

    from graphistry import n, e_forward

    g_risky = g.gfql([
        n({"risk1": True}),
        e_forward(to_fixed_point=True),
        n({"type": "transaction", "risk2": True}, name="hit")
    ])
    hits = g_risky._nodes[ g_risky._nodes["hit"] == True ]
    assert sorted(hits['id']) == ['tx2']
    # hits: transaction nodes flagged risk2 that a risk1 node reaches (tx1 -> tx2)

The Cypher form uses a variable-length path for ``to_fixed_point``:

.. code-block:: python

    hits_df = g.gfql(
        "MATCH (r {risk1: true})-[*1..]->(t {type: 'transaction', risk2: true}) "
        "RETURN t.id AS id"
    )._nodes
    assert sorted(hits_df['id']) == ['tx2']

**Explanation:**

- Starts from nodes with ``risk1 == True`` (``tx1``).
- Follows forward edges to a fixed point (every node reachable from the start set).
- Keeps transaction nodes with ``risk2 == True`` and labels them ``hit`` (``tx2``).

.. graphviz::

   digraph risk_pattern {
       rankdir=LR;
       node [shape=ellipse];

       a [label="a\nperson", style=filled, fillcolor="#D3D3D3", color="#A9A9A9", fontcolor="#696969"];
       b [label="b\nperson", style=filled, fillcolor="#D3D3D3", color="#A9A9A9", fontcolor="#696969"];
       c [label="c\ncompany", shape=box, style=filled, fillcolor="#D3D3D3", color="#A9A9A9", fontcolor="#696969"];
       tx1 [label="tx1\nrisk1=True\n(start)", shape=diamond, style="filled,bold", fillcolor="#FFB6C1", penwidth=3, color="#DC143C"];
       tx2 [label="tx2\nrisk2=True\n(end)", shape=diamond, style="filled,bold", fillcolor="#FFB6C1", penwidth=3, color="#DC143C"];

       a -> b [color="#A9A9A9"];
       b -> c [color="#A9A9A9"];
       a -> tx1 [color="#A9A9A9"];
       tx1 -> tx2 [label="path", style=bold, color="#DC143C", penwidth=2];
       tx2 -> c [color="#A9A9A9"];
   }

5. Filter by Multiple Node Types Using ``is_in``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use the ``is_in`` predicate to filter nodes or edges by multiple values.

**Example: Filter nodes and edges by multiple types**

.. code-block:: python

    from graphistry import n, e_forward, is_in

    g_filtered = g.gfql([
        n({"type": is_in(["person", "company"])}),
        e_forward({"e_type": is_in(["sent", "transfer"])}, to_fixed_point=True),
        n({"type": is_in(["transaction", "account"])}, name="hit")
    ])
    hits = g_filtered._nodes[ g_filtered._nodes["hit"] == True ]
    assert sorted(hits['id']) == ['tx1', 'tx2']
    # hits: transaction/account nodes reached over sent/transfer edges (a -> tx1 -> tx2)

In Cypher, ``is_in`` is ``IN``. This single-hop form returns the first transaction;
variable-length paths with ``IN`` filters on several aliases are not yet supported
(`#2019 <https://github.com/graphistry/pygraphistry/issues/2019>`_):

.. code-block:: python

    hits_df = g.gfql(
        "MATCH (a)-[e]->(t {type: 'transaction'}) "
        "WHERE a.type IN ['person', 'company'] AND e.e_type IN ['sent', 'transfer'] "
        "RETURN t.id AS id"
    )._nodes
    assert sorted(hits_df['id']) == ['tx1']

**Explanation:**

- Filters start nodes of type ``"person"`` or ``"company"``.
- Follows forward edges of type ``"sent"`` or ``"transfer"`` to a fixed point.
- Keeps nodes of type ``"transaction"`` or ``"account"`` and labels them ``hit``.

.. graphviz::

   digraph is_in_filter {
       rankdir=LR;
       node [shape=ellipse];

       subgraph cluster_start {
           label="n(type ∈ [person, company])";
           style=rounded;
           bgcolor="#E6F3FF";
           person [label="person", style="filled,bold", fillcolor="#87CEEB", penwidth=2, color="#4682B4"];
           company [label="company", style="filled,bold", fillcolor="#87CEEB", penwidth=2, color="#4682B4"];
       }

       subgraph cluster_hit {
           label="n(type ∈ [transaction, account])\nname='hit'";
           style=rounded;
           bgcolor="#FFFDE7";
           tx [label="transaction\nor account", shape=box, style="filled,bold", fillcolor="#FFFACD", penwidth=2, color="#DAA520"];
       }

       subgraph cluster_end {
           label="n(risk2=True)";
           style=rounded;
           bgcolor="#FFEBEE";
           risk2 [label="risk2=True", style="filled,bold", fillcolor="#FFB6C1", penwidth=2, color="#DC143C"];
       }

       person -> tx [label="e_forward\nowns|reviews", color="#4682B4", penwidth=2, style=bold];
       company -> tx [label="e_forward\nowns|reviews", color="#4682B4", penwidth=2, style=bold];
       tx -> risk2 [label="e_reverse\n*", color="#DC143C", penwidth=2, style=bold, dir=back];
   }

Using GPU Acceleration
---------------------------

GFQL is optimized for GPU acceleration using ``cudf`` and ``rapids``. When using GPU dataframes, GFQL automatically executes queries on the GPU.

6. Automatic GPU Acceleration
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Example: Run GFQL queries with GPU dataframes**

::

    import cudf
    import graphistry

    # Load data into GPU dataframes
    e_gdf = cudf.read_parquet('edges.parquet')
    n_gdf = cudf.read_parquet('nodes.parquet')

    # Create a graph with GPU dataframes
    g_gpu = graphistry.edges(e_gdf, 'src', 'dst').nodes(n_gdf, 'id')

    # Run GFQL query (executes on GPU); Cypher strings work the same way
    g_result = g_gpu.gfql([ ... ])
    g_result = g_gpu.gfql("MATCH (n {type: 'person'}) RETURN n")

**Explanation:**

- ``cudf.read_parquet()`` loads data directly into GPU memory.
- GFQL detects ``cudf`` dataframes and runs the query on the GPU.
- Achieves significant performance improvements on large datasets.

7. Selecting an Engine (CPU and GPU)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

You can explicitly set the execution engine. The same query returns identical
results on every engine — see :doc:`Choosing an Engine <engines>`.

**Example: CPU columnar speedup (no GPU)**

.. code-block:: python

    people = g.gfql("MATCH (n {type: 'person'}) RETURN n", engine='polars')._nodes
    assert len(people) == 2   # same answer as the pandas engine

**Example: Force GFQL to use a GPU engine**

::

    g_result = g_gpu.gfql([ ... ], engine='cudf')        # NVIDIA GPU, eager
    g_result = g_gpu.gfql([ ... ], engine='polars-gpu')  # NVIDIA GPU, fused plan

**Explanation:**

- ``engine='polars'`` runs the columnar CPU engine — the biggest win without a GPU.
- ``engine='cudf'`` / ``'polars-gpu'`` force GPU-accelerated execution.
- Useful when you want to ensure the query runs on a specific engine.

Integration with PyData Ecosystem
---------------------------------

GFQL works with the PyData ecosystem, so you can combine it with libraries like ``pandas``, ``networkx``, ``igraph``, and ``PyTorch``.

8. Combining GFQL with Graph Algorithms
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Example: Compute PageRank on the resulting graph**

::

    # Assuming g_result is the result from a GFQL query

    # Compute PageRank using cuGraph (GPU)
    g_enriched = g_result.compute_cugraph('pagerank')

    # View top nodes by PageRank
    top_nodes = g_enriched._nodes.sort_values('pagerank', ascending=False).head(5)
    # top_nodes[['id', 'pagerank']]: DataFrame with highest PageRank nodes

**Explanation:**

- ``compute_cugraph('pagerank')`` computes the PageRank of nodes using GPU acceleration.
- The enriched graph now contains a ``pagerank`` column in the nodes dataframe.

9. Visualizing the Graph
~~~~~~~~~~~~~~~~~~~~~~~~~

Use PyGraphistry's visualization capabilities to explore your graph.

**Example: Visualize high PageRank nodes**

::

    from graphistry import n, e

    # Filter nodes with high PageRank
    g_high_pagerank = g_enriched.gfql([
        n(query='pagerank > 0.1'),
        e(),
        n(query='pagerank > 0.1')
    ])

    # Plot the subgraph
    g_high_pagerank.plot()

**Explanation:**

- Filters nodes where ``pagerank > 0.1``.
- Visualizes the subgraph consisting of high PageRank nodes.

.. graphviz::

   digraph high_pagerank {
       rankdir=LR;
       node [shape=ellipse];

       a [label="a\npagerank=0.18", style="filled,bold", fillcolor="#90EE90", penwidth=3, color="#228B22"];
       b [label="b\npagerank=0.12", style="filled,bold", fillcolor="#90EE90", penwidth=3, color="#228B22"];
       c [label="c\npagerank=0.05", shape=box, style=filled, fillcolor="#D3D3D3", color="#A9A9A9", fontcolor="#696969"];
       tx1 [label="tx1", shape=diamond, style=filled, fillcolor="#D3D3D3", color="#A9A9A9", fontcolor="#696969"];
       tx2 [label="tx2\npagerank=0.16", shape=diamond, style="filled,bold", fillcolor="#90EE90", penwidth=3, color="#228B22"];

       a -> b [color="#228B22", penwidth=2];
       b -> c [color="#A9A9A9"];
       a -> tx1 [color="#A9A9A9"];
       tx1 -> tx2 [color="#228B22", penwidth=2];
       tx2 -> c [color="#A9A9A9"];
   }

10. Sequencing Programs with Let
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

GFQL's Let bindings enable you to sequence complex graph programs as directed acyclic graphs (DAGs). This allows you to build sophisticated analysis pipelines with named operations that reference each other:

A Let binding name selects a result with ``output=``; it does not add a boolean
column. This node-only example uses the sample graph above:

.. code-block:: python

    from graphistry import let, ref, n

    stages = let({
        'people': n({'type': 'person'}),
        'first_person': ref('people', [n({'id': 'a'})])
    })
    people = g.gfql(stages, output='people')._nodes
    first_person = g.gfql(stages, output='first_person')._nodes
    assert sorted(people['id']) == ['a', 'b']
    assert sorted(first_person['id']) == ['a']

**Example: Multi-stage fraud analysis (requires cuGraph and matching data)**

::

    from graphistry import let, ref, call, n, e_forward, e, gt

    fraud_analysis = let({
        # Stage 1: Find suspicious accounts
        'suspicious_accounts': n({'risk_score': gt(80), 'created_recent': True}),

        # Stage 2: Trace money flows from suspicious accounts
        'money_flows': [
            n({'risk_score': gt(80), 'created_recent': True}),
            e_forward({'type': 'transfer', 'amount': gt(10000)}, hops=3),
            n()
        ],

        # Stage 3: Compute PageRank to find central nodes
        'ranked': ref('money_flows', [
            call('compute_cugraph', {'alg': 'pagerank'})
        ]),

        # Stage 4: Identify high-risk clusters
        'high_risk_clusters': ref('ranked', [
            n({'pagerank': gt(0.01)}),
            e(),
            n(),
            call('compute_cugraph', {'alg': 'louvain'})
        ])
    })

    # Select the graph returned by each execution
    suspicious = g.gfql(fraud_analysis, output='suspicious_accounts')._nodes
    clusters = g.gfql(fraud_analysis, output='high_risk_clusters')._nodes
    # suspicious: nodes flagged in stage 1
    # clusters['community']: community assignments from stage 4

**Key benefits of Let bindings:**

- **Declarative DAG**: Express complex multi-stage analysis as a clear computation graph
- **Efficient execution**: All stages execute in a single optimized pass
- **Named results**: Access intermediate results by name for detailed analysis
- **Composability**: Build complex patterns from simpler named operations

.. graphviz::

   digraph let_dag {
       rankdir=TB;
       node [shape=box, style="filled,bold", fillcolor="#FFFACD", penwidth=2, color="#DAA520"];

       suspicious [label="suspicious_accounts\n(stage 1)"];
       flows [label="money_flows\n(stage 2)"];
       ranked [label="ranked\n(stage 3)"];
       clusters [label="high_risk_clusters\n(stage 4)", fillcolor="#90EE90", color="#228B22"];

       suspicious -> flows [label="ref", style=bold, color="#4682B4", penwidth=2];
       flows -> ranked [label="ref", style=bold, color="#4682B4", penwidth=2];
       ranked -> clusters [label="ref", style=bold, color="#4682B4", penwidth=2];
   }

11. Run remotely
~~~~~~~~~~~~~~~~

You may want to run GFQL remotely because the data is remote or a GPU is available remotely:

**Example: Run GFQL remotely**

::

    from graphistry import n, e

    g2 = g1.gfql_remote([n(), e(), n()])

**Example: Run GFQL remotely, and decouple the upload step**

::

    from graphistry import n, e

    g2 = g1.upload()
    assert g2._dataset_id is not None, "Uploading sets ``dataset_id`` for subsequent calls"
    g3 = g2.gfql_remote([n(), e(), n()])

Additional parameters enable controlling options such as the execution ``engine`` and what is returned 

**Example: Bind to existing remote data and fetch it**

::

    import graphistry
    from graphistry import n

    g2 = graphistry.bind(dataset_id='my-dataset-id')

    nodes_df = g2.gfql_remote([n()])._nodes
    edges_df = g2.gfql_remote([e()])._edges

**Example: Run Python on remote GPUs over remote data**

::

    def compute_shape(g):
        g2 = g.materialize_nodes()
        return {
            'nodes': g2._nodes.shape,
            'edges': g2._edges.shape
        }

    g = graphistry.bind(dataset_id='my-dataset-id')
    shape_info = g.python_remote_json(compute_shape)
    # shape_info: {'nodes': (1000, 5), 'edges': (5000, 3)}

**Example: Run Python on remote GPUs and return a graph**

::

    def compute_shape(g):
        g2 = g.materialize_nodes()
        return g2

    g = graphistry.bind(dataset_id='my-dataset-id')
    g2 = g.python_remote_g(compute_shape)
    # g2._nodes: DataFrame returned from remote execution

Conclusion and Next Steps
-------------------------

Congratulations! You've covered the basics of GFQL in just 10 minutes. You've learned how to:

- Query and filter nodes and edges using GFQL.
- Chain multiple hops and apply advanced predicates.
- Use GPU acceleration for large graphs.
- Integrate GFQL with graph algorithms and visualization tools.

**Next Steps:**


- **Try GFQL on Your Data:** Apply what you've learned to your datasets and see the benefits firsthand.
- :ref:`gfql-translate`
- :ref:`gfql-quick`
- :ref:`10min-pygraphistry`: Utilize PyGraphistry for advanced visualization and analysis.
- :ref:`Join the Community <community>`: Connect with other users and developers on the Graphistry community Discord.

GFQL runs graph analysis at scale without a database to manage. It fits the Python ecosystem and moves to a GPU with one keyword.

Happy graph querying!
