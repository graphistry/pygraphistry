When to choose a GPU backend
---------------------------

Choose a GPU backend when you need graph algorithms to run on the GPU. igraph
computes on CPU, including when the input or returned frame uses cuDF.

.. _igraph:


igraph
------------------------------------------------

Compare CPU algorithm options in :doc:`cpu_backends`.

Use igraph for CPU layouts and a broad set of graph algorithms. See the supported algorithm list below.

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

``out_col=None`` uses the algorithm name. PageRank returns float64 scores, and
community membership returns integer labels. The API reference lists supported
algorithms and parameters. pandas, Polars, and cuDF frames are accepted.
igraph computes on CPU. Polars input returns eager Polars frames, and cuDF
input returns cuDF frames.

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

Provenance
----------

``graphistry/tests/plugins/test_igraph.py`` checks result types, output dtypes,
and cuDF frame handling.

