Installation Guide - Extended
=============================

This extended guide provides detailed instructions for installing PyGraphistry, including optional configurations for enhanced performance and functionality.

GPU Mode System Requirements (Optional)
---------------------------------------

* **NVIDIA RAPIDS**: Supported NVIDIA GPU architectures, CUDA toolkits, and driver floors depend on your RAPIDS release — check the `RAPIDS System Requirements <https://docs.rapids.ai/install/#system-req>`_. In practice, PyGraphistry runs well on consumer GPUs (e.g., **RTX 3080**) and accessible cloud GPUs (e.g., **NVIDIA T4**), as well as datacenter GPUs.

  * **cuDF**: Required for ``engine='cudf'``.
  * **cudf-polars**: Required for ``engine='polars-gpu'`` (ships in calendar lockstep with RAPIDS, e.g., ``cudf-polars-cu12`` / ``cudf-polars-cu13``; see the `Polars GPU Support Guide <https://docs.pola.rs/user-guide/gpu-support/>`_).
  * **cuML**, **cuGraph**: Recommended for GPU ML and graph algorithms.

* **PyTorch**: ``PyGraphistry[AI]`` further aligns with PyTorch for some of its more advanced methods.

Core Dependencies (Installed by Default)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

PyGraphistry depends on a small set of standard CPU-based Python data science libraries such as pandas, pyarrow, and numpy. If your system is missing these dependencies, they will get installed automatically.

Optional Dependencies
---------------------

PyGraphistry supports a variety of optional dependencies to extend its functionality.

.. _cpu-acceleration:

CPU Acceleration (Polars & Graph Libraries)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

No GPU is required for fast GFQL queries or CPU graph analytics:

- **Polars (``engine='polars'``)**: Install ``pip install polars`` for columnar Rust-backed GFQL execution on CPU. **Polars 1.32+ and 2.x** are supported; **latest stable Polars (2.x)** is recommended for CPU-only environments (when using ``engine='polars-gpu'``, Polars is bounded by the installed ``cudf-polars`` release).
- **CPU Graph Libraries**: For fast, broad CPU graph algorithm coverage, **igraph** is the strongest general-purpose default, paired with **NetworKit** when multi-core speed on large graphs matters; **SciPy** provides a clean, low-friction baseline, and **NetworkX** is supported for ecosystem interoperability (see :ref:`gfql-engines` for engine selection).

.. _rapids-version-support:

GPU Acceleration with RAPIDS
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To enable GPU acceleration for DataFrames and graph analytics, install **cuDF**, **cuML**, and **cuGraph** from the NVIDIA RAPIDS suite (and ``cudf-polars`` for ``engine='polars-gpu'``).

Follow the instructions at the `NVIDIA RAPIDS Installation Guide <https://rapids.ai/start.html>`_ and check `RAPIDS System Requirements <https://docs.rapids.ai/install/#system-req>`_ for your GPU and CUDA toolkit. For ``polars-gpu`` version pairing between ``polars`` and ``cudf-polars``, see the `Polars GPU Support Guide <https://docs.pola.rs/user-guide/gpu-support/>`_.

GFQL GPU Engine Floors
^^^^^^^^^^^^^^^^^^^^^^

**Latest stable RAPIDS (26.02+) is recommended.** Minimum supported floors and verified upper range:

.. list-table::
   :header-rows: 1
   :widths: 18 22 24 36

   * - GFQL Engine
     - Minimum Floor
     - Recommended
     - Notes
   * - ``cudf``
     - RAPIDS 25.02+
     - RAPIDS 26.02+ (tested through 26.10)
     - Legacy 25.02 limits below; compatibility selectors live in ``graphistry.compute.gfql.cudf_compat``.
   * - ``polars-gpu``
     - RAPIDS 25.10+ (Polars 1.32+)
     - RAPIDS 26.02+ (tested through 26.10)
     - Operator coverage grows with ``cudf-polars``; unsupported ops raise ``GFQLUnsupportedError`` under strict mode.

Platform Notes
^^^^^^^^^^^^^^

Each version-specific caveat links its tracking issue/PR so docs, compatibility gates, and tests can be retired together when a floor advances:

- **RAPIDS 25.02 — cuDF map/list null abort** (`rapidsai/cudf#18117 <https://github.com/rapidsai/cudf/pull/18117>`_): cuDF 25.02 can abort the Python process (uncatchable C++ ``Invalid type_id``) when a Cypher query builds a map or list holding ``null`` or ``NaN`` (e.g. ``RETURN {k: null}``) after earlier cuDF work. Fixed to a catchable error in cuDF 25.04; on 25.02, use ``engine='pandas'`` for such queries.
- **RAPIDS 25.02 — ``polars-gpu`` unavailable** (`#2167 <https://github.com/graphistry/pygraphistry/issues/2167>`_): RAPIDS 25.02 pins Polars 1.21, below GFQL's ``polars-gpu`` floor. The ``cudf`` engine is unaffected.
- **All RAPIDS — multi-frame ``polars-gpu`` collection** (`#2523 <https://github.com/graphistry/pygraphistry/issues/2523>`_, `NVIDIA/cudf#22840 <https://github.com/NVIDIA/cudf/issues/22840>`_): upstream ``cudf-polars`` does not yet support ``polars.collect_all(..., engine='gpu')``, so ``graphistry.compute.gfql.lazy.collect_all`` collects multi-frame GPU plans per frame.
- **RAPIDS < 26.10 — ``polars-gpu`` ``coalesce``** (`#2549 <https://github.com/graphistry/pygraphistry/issues/2549>`_): ``cudf-polars`` below 26.10 declines ``coalesce`` on GPU (raising ``GFQLUnsupportedError`` under strict ``engine='polars-gpu'``); 26.10+ executes it natively on GPU.
- **RAPIDS 26.10 — cuDF Arrow ``string_view``** (`#2547 <https://github.com/graphistry/pygraphistry/issues/2547>`_): cuDF 26.10 rejects Arrow ``string_view`` conversion (``array_filter`` has no kernel); ``object``, ``StringDtype``, and Arrow ``string`` / ``large_string`` index natively.

Additional Optional Dependencies
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Many of the following can be used in both CPU mode and GPU mode.

- **AI Libraries**:

  - `torch` (1GB+): PyTorch and related libraries for advanced AI methods in the PyGraphistry AI packages.

    Install with:

    .. code-block:: bash

      pip install graphistry[ai]

- **Graph Libraries**:

  - `networkx`: Integration with NetworkX graphs.

    Install with:

    .. code-block:: bash

      pip install graphistry[networkx]

  - `igraph`: Support for igraph graphs.

    Install with:

    .. code-block:: bash

      pip install graphistry[igraph]

  - `pygraphviz`: Rendering graphs with Graphviz layouts.

    Install with:

    .. code-block:: bash

      pip install graphistry[pygraphviz]

- **Graph Databases and Protocols**:

  - `gremlinpython`: Working with Gremlin graph databases.

    Install with:

    .. code-block:: bash

      pip install graphistry[gremlin]

  - `neo4j`, `neotime`: Connecting to Neo4j via the Bolt protocol.

    Install with:

    .. code-block:: bash

      pip install graphistry[bolt]

- **Data Formats**:

  - `openpyxl`, `xlrd`: Reading NodeXL files.

    Install with:

    .. code-block:: bash

      pip install graphistry[nodexl]

- **Machine Learning and AI**:

  - `umap-learn`, `dirty-cat`, `scikit-learn`: For dimensionality reduction and clustering.

    Install with:

    .. code-block:: bash

      pip install graphistry[umap-learn]

  - `scipy`, `dgl`, `torch<2`, `sentence-transformers`, `faiss-cpu`, `joblib`: Advanced AI functionalities.

    Install with:

    .. code-block:: bash

      pip install graphistry[ai]

- **Jupyter Support**:

  - `ipython`: Enhanced Jupyter notebook integration.

    Install with:

    .. code-block:: bash

      pip install graphistry[jupyter]

Installing Multiple Extras
~~~~~~~~~~~~~~~~~~~~~~~~~~

You can install multiple extras by listing them separated by commas:

.. code-block:: bash

  pip install graphistry[networkx,umap-learn]

Installing All Optional Dependencies
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To install all optional dependencies (not generally recommended due to size and potential conflicts):

.. code-block:: bash

  pip install graphistry[all]

Common Questions
----------------

Do I Need a Server?
~~~~~~~~~~~~~~~~~~~

- **No**, you can run GFQL and other PyGraphistry CPU and GPU components locally. To use the full visualization capabilities, you do need access to a Graphistry server.

- **Options**:

  - **Graphistry Hub**: Use the public Graphistry Hub at `hub.graphistry.com <https://hub.graphistry.com/>`_.

  - **Self-Hosted Server**: Set up your own Graphistry server by following the deployment instructions in the `Graphistry CLI Admin Guide <https://github.com/graphistry/graphistry-cli>`_.

Can I Use PyGraphistry Without GPU Support?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- **Yes**, PyGraphistry can be used without GPU support.

- **GPU Acceleration**: To leverage GPU acceleration, install optional GPU libraries like cuDF and have compatible hardware.

What Are the Benefits of Installing Optional Dependencies?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- **Enhanced Functionality**: Support for different graph formats, advanced analytics, machine learning, and integration with various tools and databases. For example, for visualization users needing careful layout of small trees, we recommend `pygraphviz`, while for users of big GFQL workloads, we recommend RAPIDS.

- **Customization**: Install only what you need for your specific use case.

How Do I Install Development Dependencies?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For contributors and developers who wish to work on PyGraphistry itself, we recommend using Docker, or for native development:

- **Install with**:

  .. code-block:: bash

    pip install graphistry[dev]

- **Includes**: Testing tools, documentation tools, and other development dependencies like `ruff`, `pytest`, `sphinx`, etc.

References
----------

- **PyGraphistry GitHub Repository**: `https://github.com/graphistry/pygraphistry <https://github.com/graphistry/pygraphistry>`_
- **Graphistry Get Started**: `https://www.graphistry.com/get-started <https://www.graphistry.com/get-started>`_
- **Graphistry CLI Admin Guide**: `https://github.com/graphistry/graphistry-cli <https://github.com/graphistry/graphistry-cli>`_
- **NVIDIA RAPIDS Installation Guide**: `https://rapids.ai/start.html <https://rapids.ai/start.html>`_
- **Graphistry Documentation**: `https://hub.graphistry.com/docs/ <https://hub.graphistry.com/docs/>`_

Happy graphing!
