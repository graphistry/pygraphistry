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

   nodes = pd.DataFrame({"id": ["a", "b", "c"]})
   edges = pd.DataFrame({"src": ["a", "a"], "dst": ["b", "c"]})
   graph = gfql.Graph(nodes=nodes, edges=edges, node="id",
                      source="src", destination="dst")

   targets = graph.gfql("MATCH (a {id: 'a'})-[]->(b) RETURN b.id AS target")
   print(targets.nodes)

The Cypher query returns a table with one column, ``target``, containing
``b`` and ``c``. To keep the edges for visualization, follow the same
outgoing links with a Python chain.

.. code-block:: python

   result = graph.gfql([gfql.n({"id": "a"}), gfql.e_forward(), gfql.n()])
   print(result.edges)
   print(result.get_degrees().nodes)

The result contains the edges ``a → b`` and ``a → c``. Node ``a`` has degree
two. Nodes ``b`` and ``c`` each have degree one. Keep ``result`` for
:ref:`gfql-draw-result`, or try another backend first.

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

Use the same bindings with Polars dataframes. For lazy input, pass
``nodes.lazy()`` and ``edges.lazy()`` instead.

.. doc-test: skip

.. code-block:: python

   import gfql
   import polars as pl

   nodes = pl.DataFrame({"id": ["a", "b", "c"]})
   edges = pl.DataFrame({"src": ["a", "a"], "dst": ["b", "c"]})
   g = gfql.Graph(nodes=nodes, edges=edges, node="id",
                  source="src", destination="dst")
   print(g.gfql("MATCH (a)-[]->(b) RETURN b.id AS target", engine="polars").nodes)

The targets are still ``b`` and ``c``. With Polars inputs,
``g.get_degrees().nodes`` returns a pandas dataframe.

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

With ``gfql[igraph]`` installed, compute PageRank for a three-node cycle.

.. doc-test: skip

.. code-block:: python

   import pandas as pd
   from gfql import Graph

   nodes = pd.DataFrame({"id": ["a", "b", "c"]})
   edges = pd.DataFrame({"src": ["a", "b", "c"], "dst": ["b", "c", "a"]})
   g = Graph(nodes=nodes, edges=edges, node="id", source="src", destination="dst")

   scores = g.gfql(
       "CALL graphistry.igraph.pagerank() YIELD nodeId, pagerank RETURN nodeId, pagerank"
   )
   print(scores.nodes)

.. _gfql-draw-result:

Draw the result locally
-----------------------

Use the pandas ``result`` from the first example. Install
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

Explore the result on Graphistry Hub
------------------------------------

For interactive GPU visualization, sign up or sign in at
`Graphistry Hub <https://hub.graphistry.com/>`_. Register a client and
bind the result tables to it. Calling ``plot()`` uploads those tables to
Hub, so only use data you can share with the service.

.. code-block:: python

   from getpass import getpass
   import graphistry

   hub = graphistry.register(
       api=3,
       server="hub.graphistry.com",
       username=input("Graphistry username: "),
       password=getpass("Graphistry password: "),
   )
   hub.edges(result.edges, "src", "dst").nodes(result.nodes, "id").plot()

Zoom in on node ``a`` and select it to inspect its two outgoing edges.
For more queries, continue with :doc:`about` or :doc:`translate`.
