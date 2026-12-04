"""Context-aware PageRank dispatch across optional graph plugins."""

from __future__ import annotations

import importlib
import logging
from typing import Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd

from graphistry.Engine import Engine, EngineAbstractType, resolve_engine
from graphistry.Plottable import Plottable
from graphistry._output_column import resolve_output_column
from graphistry.plugins._cpu_graph_substrate import guard_pagerank_output_column

compute_algs = ("pagerank",)
CPU_BACKEND_ORDER = ("graphblas", "scipy", "networkit", "igraph")
SUPPORTED_BACKENDS = ("auto", "cugraph", "graphblas", "scipy", "networkit", "igraph")
DEFAULT_PAGERANK_MAX_ITER = 100
DEFAULT_PAGERANK_TOL = 1e-6
logger = logging.getLogger(__name__)


def _available_backends() -> tuple[str, ...]:
    modules = {
        "cugraph": "cugraph",
        "graphblas": "graphblas",
        "scipy": "scipy",
        "networkit": "networkit",
        "igraph": "igraph",
    }
    available = []
    for backend, module in modules.items():
        try:
            importlib.import_module(module)
        except Exception:
            # Optional modules may be discoverable but still fail to import.
            continue
        available.append(backend)
    return tuple(available)


def _select_backend(engine: Engine, backend: str, available: Sequence[str]) -> str:
    if backend not in SUPPORTED_BACKENDS:
        raise ValueError(f"PageRank backend must be one of {SUPPORTED_BACKENDS}; got {backend!r}. Choose a listed backend or use backend='auto'.")
    if backend != "auto":
        return backend
    if engine in {Engine.CUDF, Engine.POLARS_GPU}:
        if "cugraph" not in available:
            raise ImportError("GPU PageRank requires cuGraph; install RAPIDS or choose engine='pandas' with a CPU backend.")
        return "cugraph"
    for candidate in CPU_BACKEND_ORDER:
        if candidate in available:
            return candidate
    raise ImportError(
        "CPU PageRank requires graphblas, scipy, networkit, or igraph; install one optional backend or select an available backend explicitly. "
        "install at least one optional backend, for example graphistry[scipy]"
    )


def compute_pagerank(
    self: Plottable,
    backend: str = "auto",
    engine: EngineAbstractType = "auto",
    out_col: Optional[str] = None,
    directed: bool = True,
    damping: float = 0.85,
    max_iter: int = DEFAULT_PAGERANK_MAX_ITER,
    tol: float = DEFAULT_PAGERANK_TOL,
    weights: Optional[Union[str, Sequence[float], np.ndarray, pd.Series]] = None,
    params: Optional[Mapping[str, Union[str, int, float, bool, Sequence[float], np.ndarray, pd.Series]]] = None,
) -> Plottable:
    """Compute PageRank with the preferred backend for the frame engine."""
    if engine == "auto":
        frame = self._edges if self._edges is not None else self._nodes
        concrete_engine = resolve_engine(engine, frame)
    else:
        concrete_engine = resolve_engine(engine)
    selected = _select_backend(concrete_engine, backend, _available_backends())
    options = dict(params or {})
    options.setdefault("damping", damping)
    options.setdefault("tol", tol)
    options.setdefault("max_iter", max_iter)
    if weights is not None:
        options.setdefault("weights", weights)

    if not isinstance(directed, bool):
        raise ValueError("PageRank directed must be a bool; pass True or False.")
    output_column = resolve_output_column(out_col, "pagerank")
    guard_pagerank_output_column(self, output_column)
    for name in ("damping", "tol"):
        value = options[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"PageRank {name} must be a non-bool number; pass a valid numeric value.")
    if isinstance(options["max_iter"], bool) or not isinstance(options["max_iter"], int):
        raise ValueError("PageRank max_iter must be a non-bool positive integer; pass an integer iteration count.")

    if backend == "auto":
        logger.info("PageRank auto dispatch selected backend=%s engine=%s", selected, concrete_engine.value)

    if selected == "cugraph":
        cugraph_target = self
        weight_column = options.pop("weights", None)
        if weight_column is not None:
            if not isinstance(weight_column, str):
                raise ValueError("cuGraph PageRank requires weights to be an edge-column name; pass a column string or choose a CPU backend for sequence weights.")
            cugraph_target = self.bind(edge_weight=weight_column)
        return cugraph_target.compute_cugraph(
            "pagerank",
            out_col=out_col,
            directed=directed,
            params={"alpha": options.pop("damping"), **options},
        )
    if selected == "graphblas":
        return self.compute_graphblas(
            "pagerank", out_col=out_col, directed=directed, params=options,
        )
    if selected == "scipy":
        return self.compute_scipy(
            "pagerank", out_col=out_col, directed=directed, params=options,
        )
    if selected == "networkit":
        return self.compute_networkit(
            "pagerank", out_col=out_col, directed=directed, params=options,
        )
    if selected == "igraph":
        explicit_options = dict(params or {})
        unsupported = set(explicit_options) - {"damping", "weights"}
        if unsupported:
            raise ValueError(f"igraph PageRank does not support parameters: {sorted(unsupported)}; use only damping/weights or choose SciPy, GraphBLAS, or NetworKit.")
        if tol != DEFAULT_PAGERANK_TOL or max_iter != DEFAULT_PAGERANK_MAX_ITER:
            raise ValueError("igraph PageRank does not support tol or max_iter; use SciPy, GraphBLAS, or NetworKit when those controls are required.")
        igraph_params = {"damping": options["damping"]}
        if "weights" in options:
            igraph_params["weights"] = options["weights"]
        return self.compute_igraph(
            "pagerank", out_col=out_col, directed=directed, params=igraph_params,
        )
    raise AssertionError(f"Unhandled PageRank backend {selected!r}; choose one of {SUPPORTED_BACKENDS} or report this internal dispatch error.")
