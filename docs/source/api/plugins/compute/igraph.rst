.. _igraph:


igraph
------------------------------------------------

igraph is a popular graph library that PyGraphistry can interface with. This allows you to leverage igraph's layout algorithms, and optionally, algorithmic enrichments. It is CPU-based and can generally handle small/medium-sized graphs.

Direction defaults depend on the algorithm. ``compute_igraph`` accepts
``directed=None`` by default and first builds a directed graph; algorithms that
raise ``NotImplementedError`` are retried on an undirected graph. PageRank and
betweenness therefore default to directed behavior, while supported
undirected-only community algorithms can use the fallback. Set
``directed=False`` to request an undirected graph directly. An explicit
unsupported value is passed to igraph and its error is surfaced.

.. automodule:: graphistry.plugins.igraph
   :members:
   :undoc-members:
   :show-inheritance:

.. rubric:: Constants

.. autodata:: graphistry.plugins.igraph.compute_algs

.. autodata:: graphistry.plugins.igraph.layout_algs

