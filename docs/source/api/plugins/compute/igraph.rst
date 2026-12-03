.. _igraph:


igraph
------------------------------------------------

igraph is a popular graph library that PyGraphistry can interface with. This allows you to leverage igraph's layout algorithms, and optionally, algorithmic enrichments. It is CPU-based and can generally handle small/medium-sized graphs.

Install the optional dependency:

.. code-block:: console

   pip install 'graphistry[igraph]'

Direction defaults depend on the algorithm. ``compute_igraph`` accepts
``directed=None`` by default and first builds a directed graph; algorithms that
raise ``NotImplementedError`` are retried on an undirected graph. PageRank and
betweenness therefore default to directed behavior, while supported
undirected-only community algorithms can use the fallback. Set
``directed=False`` to request an undirected graph directly. An explicit
unsupported value is passed to igraph and its error is surfaced.

``out_col=None`` uses the algorithm name. PageRank returns float64 scores;
integer-valued algorithms such as triangle counts and community membership
return integer node values. The supported algorithm list and full parameter
set are documented by the API reference below. pandas, Polars, and cuDF
frames are accepted. igraph computes on CPU; Polars input returns eager Polars
frames and cuDF input returns cuDF frames.

Pass weights using the option required by the selected igraph algorithm.
Direction and duplicate-edge behavior follow igraph's graph and algorithm
semantics. Invalid algorithm names and unsupported parameters raise errors
from this wrapper or igraph.

Local Cypher can call supported algorithms directly:

.. code-block:: cypher

   CALL graphistry.igraph.pagerank({directed: false})
   YIELD nodeId, pagerank RETURN nodeId, pagerank

.. automodule:: graphistry.plugins.igraph
   :members:
   :undoc-members:
   :show-inheritance:

.. rubric:: Constants

.. autodata:: graphistry.plugins.igraph.compute_algs

.. autodata:: graphistry.plugins.igraph.layout_algs

