"""Context-aware PageRank dispatch across optional graph plugins."""

from __future__ import annotations

from importlib.util import find_spec
from typing import Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd

from graphistry.Engine import Engine, EngineAbstractType, resolve_engine
from graphistry.Plottable import Plottable

compute_algs = ("pagerank",)
CPU_BACKEND_ORDER = ("graphblas", "scipy", "networkit", "igraph")
SUPPORTED_BACKENDS = ("auto", "cugraph", "graphblas", "scipy", "networkit", "igraph")
DEFAULT_PAGERANK_MAX_ITER = 100
DEFAULT_PAGERANK_TOL = 1e-6


def _available_backends() -> tuple[str, ...]:
    modules = {
        "cugraph": "cugraph",
        "graphblas": "graphblas",
        "scipy": "scipy",
        "networkit": "networkit",
        "igraph": "igraph",
    }
    return tuple(backend for backend, module in modules.items() if find_spec(module) is not None)


def _select_backend(engine: Engine, backend: str, available: Sequence[str]) -> str:
    if backend not in SUPPORTED_BACKENDS:
        raise ValueError(f"backend must be one of {SUPPORTED_BACKENDS}; got {backend!r}")
    if backend != "auto":
        return backend
    if engine in {Engine.CUDF, Engine.POLARS_GPU}:
        if "cugraph" not in available:
            raise ImportError("GPU PageRank requires cuGraph; install RAPIDS or choose an explicit CPU engine")
        return "cugraph"
    for candidate in CPU_BACKEND_ORDER:
        if candidate in available:
            return candidate
    raise ImportError("CPU PageRank requires graphblas, scipy, networkit, or igraph")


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

    if selected == "cugraph":
        cugraph_target = self
        weight_column = options.pop("weights", None)
        if weight_column is not None:
            if not isinstance(weight_column, str):
                raise ValueError("cuGraph PageRank requires weights to be an edge column name")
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
            raise ValueError(f"igraph PageRank does not support parameters: {sorted(unsupported)}")
        if tol != DEFAULT_PAGERANK_TOL or max_iter != DEFAULT_PAGERANK_MAX_ITER:
            raise ValueError("igraph PageRank does not support tol or max_iter")
        igraph_params = {"damping": options["damping"]}
        if "weights" in options:
            igraph_params["weights"] = options["weights"]
        return self.compute_igraph(
            "pagerank", out_col=out_col, directed=directed, params=igraph_params,
        )
    raise AssertionError(f"Unhandled PageRank backend: {selected}")
