.. _igraph:


igraph
------------------------------------------------

Use igraph for CPU layouts and a broad set of graph algorithms. See the supported algorithm list below.

Install the optional dependency:

.. code-block:: console

   pip install 'graphistry[igraph]'

Direction defaults depend on the algorithm. ``compute_igraph`` accepts
``directed=None`` by default and first builds a directed graph; algorithms that
raise ``NotImplementedError`` are retried on an undirected graph. PageRank and
betweenness therefore default to directed behavior, while supported
undirected-only community algorithms can use the fallback. Set
``directed=False`` to request an undirected graph directly. ``compute_igraph``
forwards algorithm options to igraph; unsupported algorithms raise an error.

``out_col=None`` uses the algorithm name. PageRank returns float64 scores, and
community membership returns integer labels. The API reference lists supported
algorithms and parameters. pandas, Polars, and cuDF frames are accepted.
igraph computes on CPU. Polars input returns eager Polars frames, and cuDF
input returns cuDF frames.

Pass weights using the option required by the selected igraph algorithm.
Direction and duplicate-edge behavior follow igraph's graph and algorithm
semantics. Invalid algorithm names and unsupported parameters raise errors
from this wrapper or igraph.

Local Cypher calls an igraph algorithm with ``CALL``. The procedure name is
``graphistry.igraph.<algorithm>``. Pass one optional map with the same options
as ``compute_igraph``. For example, ``directed`` selects graph direction, and
algorithm options such as ``damping`` are forwarded to igraph. The result yields
``nodeId`` and the algorithm output column. This query returns undirected
PageRank scores:

.. code-block:: cypher

   CALL graphistry.igraph.pagerank({directed: false, damping: 0.9})
   YIELD nodeId, pagerank
   RETURN nodeId, pagerank

.. automodule:: graphistry.plugins.igraph
   :members:
   :undoc-members:
   :show-inheritance:

.. rubric:: Constants

.. autodata:: graphistry.plugins.igraph.compute_algs

.. autodata:: graphistry.plugins.igraph.layout_algs
