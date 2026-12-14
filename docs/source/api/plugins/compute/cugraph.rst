.. _cugraph:


cuGraph
---------------

cuGraph provides GPU graph algorithms in the NVIDIA RAPIDS ecosystem. PyGraphistry lets you call these algorithms on graph data through its plugin API.

``compute_cugraph`` defaults to ``directed=True`` for PageRank, Louvain,
betweenness, and other algorithms that accept this option. PageRank and
betweenness also accept ``directed=False``. Unsupported direction settings
raise the cuGraph error. For example, some cuGraph versions require Louvain
to use an undirected graph. This wrapper does not expose ``triangles``.

For ``kind="Graph"`` and ``kind="MultiGraph"``, PageRank sums parallel input
rows into edge weights. With ``directed=False``, it adds each edge in both
directions and handles self-loops like CPU PageRank. Zero-weight self-loops
represent isolates in this temporary graph. The caller's edge rows stay
unchanged. ``BiPartiteGraph`` keeps its existing graph construction and does
not receive these PageRank semantics.

With Dask-cuDF inputs, edge ingestion stays distributed. Isolate discovery
collects node identifiers and unique edge endpoints on one GPU. The node set
must fit on that GPU.

When to choose another backend
------------------------------

Choose a CPU backend when the node set cannot fit on one GPU or you need
triangle counts. Isolate discovery collects node IDs on one GPU, and this API
does not expose triangle counts.

Provenance
----------

``graphistry/tests/plugins/test_cugraph.py`` checks the supported cuGraph
algorithms. ``graphistry/tests/plugins/test_dispatch.py`` checks GPU PageRank
selection and frame handling.

.. automodule:: graphistry.plugins.cugraph
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:

.. rubric:: Constants

.. autodata:: graphistry.plugins.cugraph.compute_algs

.. autodata:: graphistry.plugins.cugraph.layout_algs

.. autodata:: graphistry.plugins_types.cugraph_types.CuGraphKind
