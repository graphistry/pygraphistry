Standalone quickstart
=====================

Find the neighbors of node ``a`` with the ``gfql`` Python package. Start with
pandas, then draw the matching edges. You only need an account for the
optional Graphistry Hub step.

Install GFQL
------------

.. code-block:: bash

   python -m pip install gfql

This installs pandas and the matching version of PyGraphistry. If you use
uv, run ``uv add gfql``. Already have a PyGraphistry graph? See
:doc:`about` for the equivalent ``import graphistry`` example.

Query two dataframes
--------------------

Each edge connects a source ID in ``src`` to a destination ID in ``dst``.
Both columns refer to the ``id`` column in the nodes table.

.. code-block:: python

   import gfql
   import pandas as pd

   nodes = pd.DataFrame({"id": ["a", "b", "c", "d"]})
   edges = pd.DataFrame({"src": ["a", "a", "c"], "dst": ["b", "c", "d"]})
   graph = gfql.Graph(nodes=nodes, edges=edges, node="id",
                      source="src", destination="dst")

   targets = graph.gfql("MATCH (a {id: 'a'})-[]->(b) RETURN b.id AS target")
   print(targets.nodes)

The Cypher ``RETURN`` clause produces a table with one column, ``target``,
containing ``b`` and ``c``. Node ``d`` is two hops from ``a``.

Return a graph with Cypher
--------------------------

Wrap the pattern in ``GRAPH { ... }`` to keep the matched nodes and edges
together. You can query the result again, run an algorithm, or draw it.

.. code-block:: python

   result = graph.gfql("GRAPH { MATCH (a {id: 'a'})-[e]->(b) }")
   print(result.nodes["id"].tolist())
   print(result.edges[["src", "dst"]])

The graph contains ``a → b`` and ``a → c``. It leaves out ``c → d``.
Use ``result`` to :ref:`draw the graph locally <gfql-draw-result>` or
:ref:`explore it on Graphistry Hub <gfql-explore-result>`.

Express the same traversal in Python
-------------------------------------

If you prefer to build queries from Python objects, pass a list of steps
to ``gfql()`` or give the chain a name and reuse it.

.. code-block:: python

   neighbors = gfql.Chain([
       gfql.n({"id": "a"}),
       gfql.e_forward(),
       gfql.n(),
   ])
   matches = graph.gfql(neighbors)
   print(matches.edges[["src", "dst"]])

Both queries select the same nodes and edges. Cypher also marks the
matches for each named variable with a boolean column.

Other install options
---------------------

- **Polars on CPU.** Run ``python -m pip install "gfql[polars]"`` or
  ``uv add "gfql[polars]"`` for eager and lazy dataframes.
- **cuDF on GPU.** Install RAPIDS for your CUDA version using the
  `RAPIDS install guide <https://docs.rapids.ai/install/>`_. For CUDA 12, run
  ``python -m pip install --extra-index-url=https://pypi.nvidia.com gfql cudf-cu12``.
- **Polars on GPU.** For CUDA 12, run
  ``python -m pip install --extra-index-url=https://pypi.nvidia.com "gfql[polars]" cudf-cu12 cudf-polars-cu12``.
  For CUDA 13, use the corresponding ``-cu13`` packages.
- **Managed environment.** Use ``python -m pip install --no-deps gfql``
  only if your environment already provides the matching ``graphistry``
  release and its dependencies.
- **Local checkout.** From the root of the
  `GFQL repository <https://github.com/graphistry/gfql>`_, run
  ``python -m pip install -e ".[polars]"``. Try ``python examples/quickstart.py``
  and ``python examples/quickstart_polars.py``.

Polars
~~~~~~

Use Cypher to select a neighborhood, then count its outgoing edges with
Polars. For lazy input, pass ``nodes.lazy()`` and ``edges.lazy()`` to ``Graph``.

.. doc-test: skip

.. code-block:: python

   import gfql
   import polars as pl

   nodes = pl.DataFrame({"id": ["a", "b", "c", "d"]})
   edges = pl.DataFrame({"src": ["a", "a", "c"], "dst": ["b", "c", "d"]})
   g = gfql.Graph(nodes=nodes, edges=edges, node="id",
                  source="src", destination="dst")
   links = g.gfql("GRAPH { MATCH (a {id: 'a'})-[e]->(b) }", engine="polars")
   print(links.edges.group_by("src").len())

The query returns Polars dataframes for ``links.nodes`` and ``links.edges``.
The grouped table has one row with ``src = "a"`` and ``len = 2``.
The separate ``g.get_degrees().nodes`` helper returns a pandas dataframe.

cuDF
~~~~

Bind ``cudf.DataFrame`` tables and pass ``engine="cudf"``:

.. code-block:: python

   import cudf
   from gfql import Graph

   nodes = cudf.DataFrame({"id": ["a", "b", "c"]})
   edges = cudf.DataFrame({"src": ["a", "a"], "dst": ["b", "c"]})
   g = Graph(nodes=nodes, edges=edges, node="id", source="src", destination="dst")

   print(g.gfql("MATCH (a)-[r]->(b) RETURN b.id AS target", engine="cudf").nodes)

Polars GPU
~~~~~~~~~~

Bind eager or lazy Polars frames and pass ``engine="polars-gpu"`` to execute
plans on the GPU through ``cudf_polars``:

.. doc-test: skip

.. code-block:: python

   import polars as pl
   from gfql import Graph

   nodes = pl.DataFrame({"id": ["a", "b", "c"]}).lazy()
   edges = pl.DataFrame({"src": ["a", "a"], "dst": ["b", "c"]}).lazy()
   g = Graph(nodes=nodes, edges=edges, node="id", source="src", destination="dst")

   print(g.gfql("MATCH (a)-[r]->(b) RETURN b.id AS target", engine="polars-gpu").nodes)

Optional algorithm plugins
--------------------------

Install algorithm plugins separately from your dataframe backend to run
``CALL graphistry.<backend>.*`` procedures inside Cypher queries.

CPU extras forwarded by ``gfql``:

- ``graphblas``: sparse linear algebra graph algorithms via ``graphistry.graphblas.*``.
- ``igraph``: community detection, centrality, and shortest paths via ``graphistry.igraph.*``.
- ``networkx``: Python graph algorithms via ``graphistry.nx.*``.
- ``networkit``: multi-threaded graph analytics via ``graphistry.networkit.*``.

Install one extra or all four:

.. code-block:: bash

   pip install "gfql[graphblas,igraph,networkx,networkit]"
   # or with uv:
   uv add "gfql[graphblas,igraph,networkx,networkit]"

For GPU graph algorithms via ``CALL graphistry.cugraph.*``, add RAPIDS
``cugraph`` alongside ``cudf``:

.. code-block:: bash

   pip install --extra-index-url=https://pypi.nvidia.com cugraph-cu12

Enrich a graph in stages
~~~~~~~~~~~~~~~~~~~~~~~~

With ``gfql[igraph]`` installed, use the pandas ``graph`` from the first
example. Name the matched graph ``links``, then use it as input to the
degree calculation. Pass that enriched graph to PageRank.

.. doc-test: skip

.. code-block:: python

   scored = graph.gfql("""
       GRAPH links = GRAPH { MATCH (a {id: 'a'})-[e]->(b) }
       GRAPH degrees = GRAPH { USE links CALL graphistry.degree.write() }
       GRAPH { USE degrees CALL graphistry.igraph.pagerank.write() }
   """)
   print(scored.nodes[["id", "degree", "pagerank"]])
   print(scored.edges[["src", "dst"]])

Each ``.write()`` adds columns to the graph it returns and preserves the
edges for the next step. Both algorithms run on the two matched edges.
Node ``a`` has degree two. Nodes ``b`` and ``c`` each have degree one and
tie for the highest PageRank.

.. _gfql-draw-result:

Draw a small graph as a static image
------------------------------------

For a small graph in a notebook or report, render the pandas ``result``
locally. Install
`Graphviz <https://graphviz.org/download/>`_ and its development headers,
then install the Python bindings.

.. code-block:: bash

   python -m pip install pygraphviz

``to_graphistry()`` returns the graph behind the standalone result.
``plot_static()`` saves the drawing as ``neighbors.svg`` and displays it
inline in a notebook. The data stays on your machine.

.. doc-test: skip

.. code-block:: python

   view = result.to_graphistry()
   view.plot_static(format="svg", path="neighbors.svg")

.. graphviz::
   :alt: Two directed edges lead from a to b and from a to c.
   :align: center

   digraph neighbors {
       a -> b;
       a -> c;
   }

.. _gfql-explore-result:

Explore and share larger graphs on Graphistry Hub
-------------------------------------------------

For larger results, use GPU visualization to zoom, filter, and inspect
connections interactively. Sign up or sign in at
`Graphistry Hub <https://hub.graphistry.com/>`_. Register a client and
bind the result tables to it. Calling ``plot()`` uploads those tables to
Hub, so only use data you can share with the service.

.. code-block:: python

   from getpass import getpass
   import graphistry

   graphistry.register(
       api=3,
       server="hub.graphistry.com",
       username=input("Graphistry username: "),
       password=getpass("Graphistry password: "),
   )
   g = graphistry.edges(result.edges, "src", "dst").nodes(result.nodes, "id")
   url = g.plot(render=False)
   print(url)

Open the URL to explore the graph. Check the graph’s sharing settings
before sending the link to collaborators who have access.
For more queries, continue with :doc:`about` or :doc:`translate`.
