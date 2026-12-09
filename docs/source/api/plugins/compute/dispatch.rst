Backend-neutral PageRank
========================

Compare CPU algorithm options in :doc:`cpu_backends`.

``compute_pagerank`` selects a PageRank implementation from the dataframe engine
or accepts an explicit backend. The ``engine`` argument selects dataframe execution;
the ``backend`` argument selects the graph algorithm implementation.

In this page, *plugin* means an optional PyGraphistry integration package,
*backend* means the graph algorithm implementation, and *engine* means the
dataframe execution system. These terms describe separate choices.

Install the backend you want to use:

.. code-block:: bash

   pip install 'graphistry[scipy]'
   pip install 'graphistry[graphblas]'
   pip install 'graphistry[networkit]'
   # Install graphistry and a RAPIDS/cuGraph build that matches your CUDA platform.

Automatic selection uses cuGraph for ``cudf`` and ``polars-gpu``. CPU frames use
the first available backend in this order: GraphBLAS, SciPy, NetworKit, then
igraph. Availability is checked before computation; failures during a selected
backend's computation are raised and do not trigger another fallback. Set
``backend`` to a supported name to choose directly; requesting an unavailable
backend raises an import error.
Dispatch exposes PageRank only. Its ``directed`` default is ``True`` and both
``True`` and ``False`` are accepted by the selected backend. Louvain,
triangles, and betweenness are not exposed through this dispatcher.

.. list-table:: PageRank options
   :header-rows: 1
   :widths: 20 25 55

   * - Option
     - Default
     - Description
   * - ``backend``
     - ``'auto'``
     - ``cugraph``, ``graphblas``, ``scipy``, ``networkit``, or ``igraph``.
   * - ``engine``
     - ``'auto'``
     - Dataframe engine: ``pandas``, ``polars``, ``cudf``, or ``polars-gpu``.
   * - ``out_col``
     - ``'pagerank'``
     - Output node column.
   * - ``directed``
     - ``True``
     - Whether to follow edge direction.
   * - ``damping``
     - ``0.85``
     - PageRank damping factor.
   * - ``max_iter``
     - ``100``
     - Maximum iterations where supported.
   * - ``tol``
     - ``1e-6``
     - Convergence tolerance where supported.
   * - ``weights``
     - ``None``
     - Edge-weight column or sequence where supported. cuGraph requires an edge column.
   * - ``params``
     - ``None``
     - Backend-specific options. Values override matching common options.

The result dataframe family depends on the input and ``engine`` values.

.. list-table:: PageRank result dataframe family
   :header-rows: 1
   :widths: 25 25 25 25

   * - Input frames
     - ``engine='auto'``
     - ``engine='pandas'``
     - ``engine='polars'``
   * - pandas
     - pandas
     - pandas
     - pandas
   * - Polars
     - Polars
     - pandas
     - Polars

cuDF and ``polars-gpu`` use the GPU engine and return GPU frames. A pandas
input stays pandas when ``engine='polars'``. A Polars input converts to pandas
when ``engine='pandas'``.

.. code-block:: python

   import graphistry
   import pandas as pd

   edges = pd.DataFrame({
       "src": ["a", "b", "a"],
       "dst": ["b", "c", "c"],
       "strength": [1.0, 1.0, 1.0],
   })
   g = graphistry.edges(edges, "src", "dst").materialize_nodes()

   cpu = g.compute_pagerank(backend='graphblas', directed=False)
   gpu = g.compute_pagerank(backend='cugraph', engine='cudf', directed=False)

PageRank in GFQL and Cypher
---------------------------

GFQL and local Cypher use the same dispatcher options as Python. Set
``backend`` to select an algorithm library. Set ``engine`` to select dataframe
execution. The backend order stays the same when ``backend='auto'``.

.. code-block:: python

   from graphistry.compute.ast import call
   scored = g.gfql([call('compute_pagerank', {
       'backend': 'networkit', 'directed': False, 'weights': 'strength'
   })])

.. code-block:: cypher

   CALL graphistry.pagerank.write({
     backend: 'networkit', directed: false, weights: 'strength', out_col: 'score'
   })

The row form returns node identifiers and PageRank values. The ``.write()``
form stores the values on the graph's node frame.

When to choose a direct backend
-------------------------------

Choose a direct backend method for algorithms beyond PageRank, such as
triangles or betweenness. Dispatch selects PageRank implementations only. See
:doc:`scipy`, :doc:`graphblas`, and :doc:`networkit` for their algorithms.

.. automodule:: graphistry.plugins.dispatch
   :members: compute_pagerank
   :undoc-members:

.. autodata:: graphistry.plugins.dispatch.CPU_BACKEND_ORDER

.. autodata:: graphistry.plugins.dispatch.SUPPORTED_BACKENDS
