.. _gfql-engines:

Choosing a GFQL Engine: pandas, Polars, cuDF, Polars-GPU
========================================================

GFQL runs the same query on four execution engines. You choose the engine with one
keyword, ``engine=``, on ``g.gfql()`` and ``g.hop()``. With ``engine='polars'``,
GFQL runs vectorized dataframe operations in Rust on CPU.
Use ``engine='polars-gpu'`` for GPU acceleration. Supported queries
return the same results across engines. Set an explicit engine to control execution; the default
``engine='auto'`` selects from the input frames.

This page assumes you have a graph ``g`` and a ``query``. If not, start with
:doc:`about`.

Switch engines with one keyword
-------------------------------

.. doc-test: skip

.. code-block:: python

   import graphistry
   g = graphistry.edges(df, 'src', 'dst')   # df: your edges dataframe (pandas / Polars / cuDF)
   query = "MATCH (a)-[e]->(b) RETURN b"     # any GFQL / Cypher query

   g.gfql(query)                       # engine='auto': follows the input frames
   g.gfql(query, engine='pandas')      # CPU, pandas frames
   g.gfql(query, engine='polars')      # CPU, columnar
   g.gfql(query, engine='cudf')        # NVIDIA GPU (RAPIDS)
   g.gfql(query, engine='polars-gpu')  # the Polars plan on the GPU

Start with Polars for CPU graph analytics. On the ``prrao87/graph-benchmark`` Cypher
suite it beats pandas on :bench-tally:`graphbench.20k|polars|pandas` queries at
20,000 people and :bench-tally:`graphbench.100k|polars|pandas` at 100,000 people.
See :doc:`performance` for the per-query times.

Your existing pandas, Polars, or cuDF graph works as-is. GFQL converts the input frames
once, at the start of the call. Results come back in the engine's frame type: Polars
frames for ``'polars'`` and ``'polars-gpu'``, ``cudf.DataFrame`` for ``'cudf'``. Convert
once when downstream code needs pandas:

.. doc-test: skip

.. code-block:: python

   out = g.gfql(query, engine='polars')       # or 'cudf' / 'polars-gpu'
   nodes_pd = out._nodes.to_pandas()          # pandas for matplotlib, scikit-learn, .iloc, ...

**Already a Polars user?** The default ``engine='auto'`` follows your frames: a graph built
from Polars frames uses Polars when the query is supported. If the query is unsupported,
``auto`` runs it on pandas. Pass ``engine='polars'`` to require Polars execution.
For cuDF input, ``auto`` can use Polars-GPU when available and returns cuDF frames;
it otherwise uses cuDF. Select an explicit engine for reproducible comparisons:

.. doc-test: skip

.. code-block:: python

   import polars as pl, graphistry
   g = graphistry.edges(edges_pl, 'src', 'dst').nodes(nodes_pl, 'id')  # polars frames
   out = g.gfql(query)                    # auto -> Polars engine (out._nodes is polars)
   out = g.gfql(query, engine='polars')   # same, but an unsupported feature raises

The four engines
----------------

.. list-table::
   :header-rows: 1
   :widths: 16 14 18 12 40

   * - Engine
     - Hardware
     - Frame type
     - Selection
     - In one line
   * - ``pandas``
     - CPU
     - ``pandas``
     - ``auto`` for pandas input, or explicit
     - CPU execution with pandas frames.
   * - ``polars``
     - CPU
     - ``polars``
     - ``auto`` for Polars input, or explicit
     - Columnar CPU execution with combined operations and indexed lookups.
   * - ``cudf``
     - NVIDIA GPU
     - ``cudf``
     - ``auto`` for cuDF input, or explicit
     - RAPIDS operations on cuDF frames.
   * - ``polars-gpu``
     - NVIDIA GPU
     - ``polars``
     - explicit, or selected by ``auto`` for cuDF input
     - Polars plans execute through ``cudf_polars``; some query paths use CPU operations.

Result order without ``ORDER BY``
---------------------------------

For in-memory queries, GFQL returns rows in the same order on repeated runs with the
same engine, data, and installed engine versions, including ``pandas``, ``polars``,
``polars-gpu``, and ``cudf``. This is a repeatability guarantee; GFQL does not promise
which sequence a query without ``ORDER BY`` will use. A library upgrade can change it.

Different engines can return rows in different orders. Use a total ``ORDER BY`` when
the sequence must match across engines or be chosen explicitly. Out-of-core and
streaming execution are outside this guarantee; their row-order behavior is still to
be determined.

Polars combines operations into lazy plans and uses direct row selection for some
indexed queries. A query can execute several plans. With ``polars-gpu``, plans submitted
to the GPU must be supported by ``cudf_polars`` or raise an error. CPU operations can
still run before, between, or instead of those plans. The :doc:`performance` page
identifies measured queries that execute entirely on CPU with this engine setting.

Which engine for which work
---------------------------

.. list-table::
   :header-rows: 1
   :widths: 32 25 43

   * - Workload
     - Start with
     - What to check
   * - Filters and aggregations on CPU
     - ``polars``
     - Compare the full query, including input conversion.
   * - Bulk one-hop expansion on CPU
     - ``polars``
     - Selective filters can reduce the rows passed into joins.
   * - Large multi-hop queries
     - ``polars-gpu``
     - Compare CPU Polars too; GPU overhead and intermediate result sizes affect the outcome.
   * - Full-graph aggregation on GPU
     - ``polars-gpu`` / ``cudf``
     - Measure execution time and peak memory on your query.
   * - Results larger than available memory
     - Polars streaming modes
     - See :ref:`gfql-larger-than-memory` for input and intermediate-memory limits.
   * - Small filters and interactive queries
     - The engine matching your input frames
     - Input conversion can cost more than the query itself.
   * - Queries starting from a few known nodes
     - ``pandas`` / ``polars`` with an adjacency index
     - Build indexes once and reuse them across queries; see :ref:`gfql-adjacency-index`.
   * - Features the Polars engine does not support
     - ``pandas``
     - Explicit Polars raises for unsupported queries; ``auto`` can run them on pandas.

Three rules cover most decisions:

- **Compare CPU and GPU on your query.** GPU launches and data transfers add overhead.
  Large joins and aggregations can benefit from GPU execution; small results often
  finish faster on CPU.
- **Reuse indexes for repeated lookups.** Build them with ``g.gfql_index_all()`` so
  queries from known nodes can read their neighborhoods. Start with a CPU engine for
  small neighborhoods. See :ref:`gfql-adjacency-index`.
- **Check which operations use the GPU.** The ``polars-gpu`` setting selects GPU
  execution for submitted lazy plans. It does not guarantee that every query uses the
  GPU. Unsupported GPU plans raise an error.

Inspect Polars scans and collections
-------------------------------------

To see when GFQL reads a lazy input, run the query locally with
``include_engine_plans=True``. For example, given a graph whose edges come from
``pl.scan_parquet("edges.parquet").filter(pl.col("cost") > 1).select("s", "d")``:

.. code-block:: python

   from graphistry import n, e_forward

   report = g.gfql_explain([n(), e_forward(), n()], engine="polars", include_engine_plans=True)
   print(report["lazy_summary"])
   for entry in report["engine_plans"]:
       print(entry["site"], entry["engine"], entry["output_shape"], entry["scans"])

Each ``scans`` item describes a recognized file scan in the optimized plan.
With four columns on disk, look for ``projected_columns=3`` and ``total_columns=4``:
Polars needs ``cost`` to filter rows even though the output has only two columns.
``has_selection=True`` means the scan itself shows a predicate. Plan formatting
varies by Polars version. Missing annotations do not prove that pushdown failed.

On CPU Polars, ``lazy_summary`` records which inputs started lazy, the engines
requested and the number of collection attempts. An engine of ``auto`` leaves
the choice to Polars and its configured affinity. A ``collect_all`` counts once and
returns a list of shapes. The site distinguishes traversal (``chain``) from
finishing result rows (``row-finish``). A ``let()`` call can also collect endpoint
columns to build missing nodes (``columns``) and read the full frame for
conversion (``to-pandas``). Each ``off_engine_calls`` item names
the function, its target engine and how many collections preceded the switch.

The query runs once. ``total_ms`` includes plan capture and ``collect_ms`` sums
the recorded collect times. The summary reuses those plans without reading
the data again. Raw plans may contain file paths and filter values.

CPU Polars collect engine
-------------------------

GFQL chooses the CPU collect engine from the collect site, the installed Polars version,
and, at the finished-row site, the resident edge-row count and the shape of the following
aggregation. Traversal sites and the finished-row site use the in-memory engine on Polars 2.0
and later. On Polars 2.2 and later, a finished-row collect for a grouped count uses the
streaming engine once the resident edge graph reaches 3,000,000 rows below 24 Polars
threads, or 1,000,000 rows at 24 or more; projections, keyless and distinct aggregates stay
in-memory. Earlier versions, including versions whose string cannot be parsed, use Polars'
default engine. Call ``set_cpu_row_finish_streaming_min_edge_rows("group-count", 100_000)``
to override the edge-row threshold; pass ``None`` to restore the table. The policy records its
verified versions and should be
remeasured when Polars adds a minor release. These site policies apply to resident graph
queries. If an edge frame is still lazy when the finished-row rule is evaluated, that collect
stays in-memory because no row count is known without collecting it; the chain path may
materialize lazy graph frames at the traversal site before that decision.

On the same engine, the first hop of a binding query is cut to the seed ids before the join when
the filtered first node keeps at most a tenth of the nodes and the edge table has at least
1,000,000 rows (10,000,000 when another filter already applies to that edge).

These size thresholds are experimental: they were measured on an 8-vCPU host and a 24-thread
host with Polars 2.2, and the tables and setters that hold them may change.

When a process goes from a streaming finish back to an in-memory query, that first in-memory
query can pay a few tens of milliseconds while Polars' allocator takes back pages it had
released. This happens at each such switch, not once per process, so a client that alternates
large grouped counts with small queries pays it repeatedly. An application that owns its process
can keep the pages by setting ``_RJEM_MALLOC_CONF=dirty_decay_ms:-1,muzzy_decay_ms:-1`` before
``polars`` is first imported; freed memory is then never returned to the operating system. GFQL
does not set this.

Bounded Parquet traversal via ``hop(limits=...)`` runs its collects on the streaming engine
through a per-query out-of-core collect scope. This scope does not imply bounded support for
``chain()`` or Cypher queries.

For CPU runs with a tighter memory budget, set ``GFQL_POLARS_CPU_STREAMING=1`` or call
``set_cpu_streaming(True)`` before the query. Streaming and in-memory return the same rows, but
row order without an explicit ``ORDER BY`` can differ by engine. This CPU setting does not
change ``polars-gpu`` execution.

.. _gfql-vs-external-tools:

Coming from another graph tool
------------------------------

GFQL runs inside your Python process on the pandas, Polars, or cuDF frame you already
have. There is no database server to run, no load step, no projection, and no cluster to
size. The query, the analytic and the scoring run in one pipeline over one set of frames.

.. list-table::
   :header-rows: 1
   :widths: 16 30 54

   * - Coming from
     - What changes
     - What you gain, and where it is measured
   * - **Neo4j + GDS**
     - The same ``MATCH ... RETURN`` Cypher.
     - GFQL removes the database server, the GDS projection step, and the write-back. One
       call runs the filter, PageRank and scoring over frames that are already in memory,
       on CPU or GPU, so a pipeline is one function instead of three systems. Measured
       pipeline times against Neo4j + GDS on the 30M-edge GPlus graph:
       :doc:`benchmark_filter_pagerank`.
   * - **Memgraph**
     - The same Cypher.
     - GFQL removes the server round trip and keeps results as dataframes. Indexed
       message-content and creator lookups lead the matched SNB-derived comparison
       on :doc:`performance`.
   * - **Kuzu**
     - The same Cypher.
     - Query the frame already in memory, with nothing to load or index first. The q1–q9
       board on :doc:`performance` shows every query, wins and losses.
   * - **networkx**
     - A query language over frames instead of Python object graphs.
     - Columnar CPU execution and a one-keyword move to the GPU.
   * - **igraph**
     - Nothing to give up: igraph is GFQL's CPU PageRank backend.
     - A query layer, the Polars engines and the GPU path on top of igraph analytics.
   * - **Spark GraphFrames**
     - Cypher instead of a DataFrame API; one machine, no cluster.
     - Interactive latency for filters and traversals on CPU, and GPU PageRank. The
       head-to-head with results: :doc:`benchmark_graphframes`.

Motif, triangle and other cyclic multi-way-join patterns run in GFQL but are not
benchmarked; this documentation makes no performance claim about them.

.. _gfql-offengine-calls:

Analytics under Polars (``umap`` / ``hypergraph`` / ``compute_cugraph`` …)
-------------------------------------------------------------------------------

A GFQL ``call()`` that runs a whole-graph analytic (``umap``, ``hypergraph``,
``compute_cugraph`` / ``compute_igraph``, the ``*_layout`` ops, ``collapse``) wraps a
pandas, cuDF or GPU library and has no Polars implementation. Under ``engine='polars'``
or ``'polars-gpu'`` these calls run off-engine:

- **``call_mode='auto'`` (default):** the analytic runs on pandas for ``polars`` and on
  cuDF for ``polars-gpu``. The result comes back as Polars frames without loss, and GFQL
  warns once per analytic. ``polars-gpu`` raises if the cuDF stack is missing; it never
  moves a GPU analytic to the CPU.
- **``call_mode='strict'``:** raise instead of running the analytic off-engine. Use this
  when a run must stay on one engine, or to hold a hard memory ceiling.

.. note::
   **Memory on a very large graph.** The off-engine run makes one copy of the graph in
   the analytic's format: pandas in host memory for ``polars``, cuDF in device memory for
   ``polars-gpu``. This is the same allocation the analytic makes on ``engine='cudf'``.
   GFQL sets no size cap of its own. If that copy is a concern, set
   ``call_mode='strict'`` or run under an RMM or container memory limit, as for any cuDF
   workload.

``call_mode`` controls whole-graph analytics. It does not force every traversal,
filter, or row operation onto the GPU. Set it from Python or the environment;
a Python setting overrides the environment:

.. doc-test: skip

.. code-block:: python

   from graphistry.compute.gfql.lazy import set_call_mode, CALL_MODES  # ('auto', 'strict')

   set_call_mode('strict')   # raise on off-engine analytics (pass None to reset to env/default)
   # or: export GFQL_POLARS_CALL_MODE=strict

Direct ``compute_igraph`` / ``layout_igraph`` calls on Polars graphs use pandas;
``compute_cugraph`` / ``layout_cugraph`` use cuDF. They return eager Polars frames
with binding ID dtypes preserved, collecting lazy input first. ``call_mode`` governs
GFQL ``call()`` only; these direct methods choose their backend by algorithm.

Direct layouts accept Polars input and return eager Polars frames by default;
they do not inherit a previous GFQL query's engine. See the
:doc:`Cypher graph-result example </api/gfql/cypher>` and
:doc:`layout API </api/layout/index>` for usage and backend choices.

cuDF vs Polars-GPU
------------------

Both can execute dataframe work on an NVIDIA GPU.

- ``cudf`` operates directly on ``cudf.DataFrame`` objects through RAPIDS.
- ``polars-gpu`` keeps Polars frames and submits lazy plans to ``cudf_polars`` for GPU
  execution. Query execution can also include CPU operations.
- A graph built from pandas frames works with either engine after input conversion.
- Both need the RAPIDS GPU stack; ``polars-gpu`` also uses ``cudf_polars``. CPU
  ``polars`` needs only ``pip install polars``.

.. _gfql-larger-than-memory:

Larger-than-memory: streaming execution
---------------------------------------

The Polars engines run in memory by default, which is fastest while the graph and the
query's intermediate results fit in RAM or GPU memory. Two opt-in streaming modes trade a
little latency for a much larger working set:

.. list-table::
   :header-rows: 1
   :widths: 22 20 58

   * - Mode
     - Engine
     - What it does
   * - ``GFQL_POLARS_CPU_STREAMING=1``
     - ``polars``
     - Runs the plan with Polars' streaming engine: batches, with spill to disk, so
       intermediate results can exceed RAM.
   * - ``GFQL_POLARS_GPU_EXECUTOR=streaming``
     - ``polars-gpu``
     - Uses the cudf-polars streaming executor for results larger than GPU memory.

Both are off by default because they slow down small, interactive work. Results are
identical to the default modes. Set them by environment variable:

.. code-block:: bash

   # CPU: batched + disk-spill for larger-than-RAM intermediates
   export GFQL_POLARS_CPU_STREAMING=1

   # GPU: streaming executor for larger-than-device-memory results
   export GFQL_POLARS_GPU_EXECUTOR=streaming

or from Python at runtime; a Python setting overrides the environment:

.. doc-test: skip

.. code-block:: python

   from graphistry.compute.gfql.lazy import (
       set_cpu_streaming, set_cpu_row_finish_streaming_min_edge_rows,
       set_gpu_executor, GPU_EXECUTORS,
   )

   set_cpu_streaming(True)          # CPU streaming collect (pass None to reset to env/default)
   set_cpu_row_finish_streaming_min_edge_rows("group-count", 100_000)  # grouped-count finished-row threshold
   set_gpu_executor('streaming')    # one of GPU_EXECUTORS == ('in-memory', 'streaming')

Then call ``g.gfql(query, engine='polars')`` or ``engine='polars-gpu'`` as before.

.. note::
   These modes stream the query, which helps when the input fits in memory but the
   intermediate or final results do not. The source graph must still fit in memory:
   ``graphistry`` materializes edge and node frames at ingestion, and a
   ``polars.LazyFrame`` is collected immediately. Building GFQL directly on a lazy
   ``pl.scan_parquet`` source, so that a graph larger than RAM never fully materializes,
   is work in progress; see the Friendster discussion on the GraphFrames benchmark page.

Same results on every engine
----------------------------

- Every engine returns the same result as pandas. This is tested across forward,
  reverse and undirected traversal, one to three hops, filters and aggregations.
- Explicit ``engine='polars'`` runs supported queries in Polars and raises for unsupported
  features. With ``auto``, unsupported Polars queries can run on pandas.
- Plans submitted to ``cudf_polars`` raise if GPU execution is unsupported. Other
  operations in the query can still use CPU execution.
- Whole-graph analytics can convert frames to another engine and warn: see
  :ref:`gfql-offengine-calls`. ``call_mode='strict'`` makes those calls raise.

Install
-------

.. code-block:: bash

   pip install graphistry          # base; pandas engine works out of the box
   pip install graphistry polars   # adds the CPU 'polars' engine
   # 'cudf' and 'polars-gpu' require the NVIDIA RAPIDS stack (GPU);
   # 'polars-gpu' additionally uses cudf_polars.

For supported RAPIDS floors (``cudf``: RAPIDS 25.02+; ``polars-gpu``: RAPIDS 25.10+ / Polars 1.32+;
**26.02+ recommended**) and tracked platform notes, see :ref:`rapids-version-support`.
GPU operator coverage grows with your installed ``cudf-polars`` release; unsupported expressions
raise ``GFQLUnsupportedError`` under strict ``engine='polars-gpu'``.

Provenance
----------

The query comparisons above use these datasets and measurement profiles.

.. bench-provenance:: graphbench-q1q9-20k-master-2d64913b5-20261003 graphbench-q1q9-100k-master-2d64913b5-20261003
   :fields: measured_at,host

See also
--------

- :doc:`performance` — measured results against graph databases
- :doc:`benchmark_filter_pagerank` — a Cypher + PageRank pipeline vs Neo4j + GDS
- :ref:`gfql-adjacency-index` — queries that start from known nodes
- :doc:`/api/gfql/index` — GFQL API reference
- :doc:`remote` — run GFQL on a remote GPU

CPU graph algorithms
--------------------

For CPU graph algorithm choices, see :doc:`../api/plugins/compute/cpu_backends`.

Selecting a PageRank backend
----------------------------

The dataframe ``engine`` and the algorithm ``backend`` are separate choices.
``compute_pagerank(backend='auto')`` uses cuGraph for ``cudf`` and
``polars-gpu`` engines. CPU frames prefer GraphBLAS, then SciPy, NetworKit, and
igraph, choosing the first installed library. Set ``backend`` explicitly when
you want a particular solver.

.. code-block:: python

   g.compute_pagerank(engine='polars', backend='auto')
   g.compute_pagerank(engine='cudf', backend='cugraph')

Local Cypher uses the same selection options:

.. code-block:: cypher

   CALL graphistry.pagerank.write({backend: 'scipy', engine: 'polars'})
