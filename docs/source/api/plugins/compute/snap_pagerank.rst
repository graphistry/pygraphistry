SNAP PageRank timings
=====================

This table compares five PageRank backends on three SNAP graphs. It reports
conversion time separately from the median of three warm calls. The runner
passes ``directed=False`` to every backend. All five return scores that match
igraph. NetworKit uses ``tol=1e-10``; the other iterative backends use
``tol=1e-6`` where supported.

.. list-table:: PageRank seconds, measured 2026-12-11
   :header-rows: 1
   :widths: 16 17 15 15 15

   * - SNAP graph
     - Backend
     - Version
     - Conversion
     - Warm median
   * - ego-Facebook
     - igraph
     - 1.0.0
     - :bench:`snap.pagerank.ego_facebook.igraph.conversion`
     - :bench:`snap.pagerank.ego_facebook.igraph.warm_median`
   * - ego-Facebook
     - SciPy
     - 1.16.3
     - :bench:`snap.pagerank.ego_facebook.scipy.conversion`
     - :bench:`snap.pagerank.ego_facebook.scipy.warm_median`
   * - ego-Facebook
     - GraphBLAS
     - python-graphblas 2026.11.0
     - :bench:`snap.pagerank.ego_facebook.graphblas.conversion`
     - :bench:`snap.pagerank.ego_facebook.graphblas.warm_median`
   * - ego-Facebook
     - NetworKit
     - 11.3
     - :bench:`snap.pagerank.ego_facebook.networkit.conversion`
     - :bench:`snap.pagerank.ego_facebook.networkit.warm_median`
   * - ego-Facebook
     - cuGraph
     - 26.2.0
     - :bench:`snap.pagerank.ego_facebook.cugraph.conversion`
     - :bench:`snap.pagerank.ego_facebook.cugraph.warm_median`
   * - ca-AstroPh
     - igraph
     - 1.0.0
     - :bench:`snap.pagerank.ca_astroph.igraph.conversion`
     - :bench:`snap.pagerank.ca_astroph.igraph.warm_median`
   * - ca-AstroPh
     - SciPy
     - 1.16.3
     - :bench:`snap.pagerank.ca_astroph.scipy.conversion`
     - :bench:`snap.pagerank.ca_astroph.scipy.warm_median`
   * - ca-AstroPh
     - GraphBLAS
     - python-graphblas 2026.11.0
     - :bench:`snap.pagerank.ca_astroph.graphblas.conversion`
     - :bench:`snap.pagerank.ca_astroph.graphblas.warm_median`
   * - ca-AstroPh
     - NetworKit
     - 11.3
     - :bench:`snap.pagerank.ca_astroph.networkit.conversion`
     - :bench:`snap.pagerank.ca_astroph.networkit.warm_median`
   * - ca-AstroPh
     - cuGraph
     - 26.2.0
     - :bench:`snap.pagerank.ca_astroph.cugraph.conversion`
     - :bench:`snap.pagerank.ca_astroph.cugraph.warm_median`
   * - com-Youtube
     - igraph
     - 1.0.0
     - :bench:`snap.pagerank.com_youtube.igraph.conversion`
     - :bench:`snap.pagerank.com_youtube.igraph.warm_median`
   * - com-Youtube
     - SciPy
     - 1.16.3
     - :bench:`snap.pagerank.com_youtube.scipy.conversion`
     - :bench:`snap.pagerank.com_youtube.scipy.warm_median`
   * - com-Youtube
     - GraphBLAS
     - python-graphblas 2026.11.0
     - :bench:`snap.pagerank.com_youtube.graphblas.conversion`
     - :bench:`snap.pagerank.com_youtube.graphblas.warm_median`
   * - com-Youtube
     - NetworKit
     - 11.3
     - :bench:`snap.pagerank.com_youtube.networkit.conversion`
     - :bench:`snap.pagerank.com_youtube.networkit.warm_median`
   * - com-Youtube
     - cuGraph
     - 26.2.0
     - :bench:`snap.pagerank.com_youtube.cugraph.conversion`
     - :bench:`snap.pagerank.com_youtube.cugraph.warm_median`

GraphBLAS had the fastest CPU warm time on ca-AstroPh and com-Youtube. cuGraph
had the shortest warm time of the five backends on com-Youtube. Conversion was
excluded from the warm-call measurement. The cuGraph conversion and algorithm
both ran on the GPU.

The graphs are SNAP's `ego-Facebook
<https://snap.stanford.edu/data/egonets-Facebook.html>`_, `ca-AstroPh
<https://snap.stanford.edu/data/ca-AstroPh.html>`_, and `com-Youtube
<https://snap.stanford.edu/data/com-Youtube.html>`_ edge lists. McAuley and
Leskovec introduced ego-Facebook at NIPS 2012; Leskovec, Kleinberg, and
Faloutsos introduced ca-AstroPh in ACM TKDD 2007; Yang and Leskovec introduced
com-Youtube at ICDM 2012. The compressed source checksums are:

- ego-Facebook: ``125e84db872eeba443d270c70315c256b0af43a502fcfe51f50621166ad035d7``
- ca-AstroPh: ``51bf1e2cace269b884481a8502474efa67c0fd01d998ff7f5a154d7d3e527f27``
- com-Youtube: ``dff1b97ba7d2fa9c59884b67dcd2275e717ff9501f86ed82ce6582ed4971f3e0``

The ca-AstroPh source file contains mirrored records and self-loops. After
collapsing mirrored edges and excluding self-loops, its undirected edge count
matches the SNAP page.
Runtime versions were igraph 1.0.0, SciPy 1.16.3, python-graphblas 2026.11.0
with SuiteSparse GraphBLAS 10.5.2.0, NetworKit 11.3, and cuGraph 26.2.0 from
RAPIDS 26.02. NetworKit 11.3 was built from upstream source. The `dated results
<https://github.com/graphistry/pyg-bench/blob/91b8ede5dcf176f6b120aa571b8222253cfcad7/benchmarks/realworld/results-2026-12-08.md>`_
include source checksums, runtime versions, parity results, and peak memory.
The `runner source
<https://github.com/graphistry/pyg-bench/blob/91b8ede5dcf176f6b120aa571b8222253cfcad7/benchmarks/realworld/snap_pagerank.py>`_
records the benchmark procedure.
The benchmark runner source is pinned to pyg-bench commit
``91b8ede5dcf176f6b120aa571b8222253cfcad7``. Its SHA-256 is
``4512c7b97173727168d35af5c8b155e50f069adeced3b6d6fc8b3dae1fdd06d9``.
The Graphistry source was pinned to ``5b4fce7d0bcb8c64cbea01aab496c4e2cd0c3f7a``. The develop update ``2cbffef54`` changes only the publish workflow and ``docs/source/gfql/combo.rst``, neither of which is measured here.

.. bench-provenance:: snap-pagerank-p0787-20261211
