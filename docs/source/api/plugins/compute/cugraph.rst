.. _cugraph:


cuGraph
---------------

cuGraph is a GPU-accelerated graph library that leverages the Nvidia RAPIDS ecosystem. PyGraphistry provides a more fluent interface to enrich and transform your data with cuGraph methods without the boilerplate.

``compute_cugraph`` defaults to ``directed=True`` for PageRank, Louvain,
betweenness, and other algorithms that accept the flag. PageRank and
betweenness also accept ``directed=False``. The wrapper passes direction to
cuGraph without an algorithm-specific guard, so unsupported directed
combinations (including Louvain on versions that require an undirected graph)
raise the underlying cuGraph error. ``triangles`` is not exposed by this
wrapper.

For ``kind="Graph"`` and ``kind="MultiGraph"``, PageRank builds a temporary
weighted graph whose parallel input rows are summed by edge and whose
undirected arcs match the symmetric CPU CSR representation. Isolates are
represented by zero-weight self-loops in this temporary graph. The caller's
edge rows are unchanged. These parity guarantees do not apply to
``kind="BiPartiteGraph"``, which retains its existing graph-construction path.

With Dask-cuDF inputs, edge ingestion stays distributed. Isolate discovery
computes the node identifiers and unique edge endpoints on one GPU, so this
step is sized by the node set and is not fully distributed.

.. automodule:: graphistry.plugins.cugraph
   :members:
   :undoc-members:
   :show-inheritance:

.. rubric:: Constants

.. autodata:: graphistry.plugins.cugraph.compute_algs

.. autodata:: graphistry.plugins.cugraph.layout_algs

.. autodata:: graphistry.plugins_types.cugraph_types.CuGraphKind
