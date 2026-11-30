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

.. automodule:: graphistry.plugins.cugraph
   :members:
   :undoc-members:
   :show-inheritance:

.. rubric:: Constants

.. autodata:: graphistry.plugins.cugraph.compute_algs

.. autodata:: graphistry.plugins.cugraph.layout_algs

.. autodata:: graphistry.plugins_types.cugraph_types.CuGraphKind
