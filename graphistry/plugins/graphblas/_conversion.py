"""GraphBLAS adjacency conversion with dense temporary node IDs."""

from __future__ import annotations

from contextlib import nullcontext
import logging
from types import ModuleType
from typing import TYPE_CHECKING, Optional, Sequence, Tuple, Union

import numpy as np
from graphistry.Plottable import Plottable
from graphistry.otel import otel_enabled, otel_span
from graphistry.plugins._cpu_graph_substrate import (
    DenseGraphInput,
    prepare_dense_graph_input,
    validate_nonnegative_finite_weights,
)
from graphistry.util import setup_logger

logger = setup_logger(__name__)

if TYPE_CHECKING:
    from graphistry.compute.gfql.index.types import MatrixBuildPath
    from graphistry.compute.typing import ArrowConvertibleSeries, SeriesT

WeightInput = Optional[Union[str, Sequence[float], np.ndarray, "SeriesT", "ArrowConvertibleSeries"]]

if TYPE_CHECKING:
    import graphblas as gb  # type: ignore[import-not-found]


def _graphblas() -> ModuleType:
    try:
        import graphblas as gb
    except ImportError as exc:
        raise ImportError(
            "GraphBLAS operations require python-graphblas; install python-graphblas or choose SciPy, NetworKit, or igraph."
        ) from exc
    return gb


def _uint64_indices(ids: np.ndarray) -> np.ndarray:
    """Zero-copy uint64 view of dense non-negative int64 endpoint ids (copy only if needed)."""
    if ids.dtype == np.uint64 and ids.flags.c_contiguous:
        return ids
    if ids.dtype == np.int64 and ids.flags.c_contiguous:
        return ids.view(np.uint64)
    return np.ascontiguousarray(ids, dtype=np.uint64)


def to_graphblas(
    self: Plottable,
    directed: bool = True,
    weights: WeightInput = None,
) -> "gb.Matrix":
    """Build a GraphBLAS adjacency matrix from bound node and edge tables."""
    matrix, _data = _to_graphblas_with_data(self, directed, weights)
    return matrix


def _to_graphblas_with_data(
    self: Plottable,
    directed: bool,
    weights: WeightInput,
    *,
    validate_nonnegative_finite: bool = False,
    validate_finite_weights: bool = False,
    weight_context: str = "algorithm",
    lightest_parallel_edge: bool = False,
) -> Tuple["gb.Matrix", DenseGraphInput]:
    """Build the adjacency matrix, summing parallel edges or keeping the lightest one."""
    if not isinstance(directed, bool):
        raise ValueError("GraphBLAS directed must be a bool; pass True or False.")
    tracing_otel = otel_enabled()
    span_cm = (
        otel_span(
            "graphistry.plugins.graphblas.to_graphblas",
            attrs={
                "graphistry.directed": directed,
                "graphistry.lightest_parallel_edge": lightest_parallel_edge,
            },
        )
        if tracing_otel
        else nullcontext(None)
    )
    with span_cm as span:
        gb = _graphblas()
        data = prepare_dense_graph_input(self, False, {"weights": weights}, plugin_name="GraphBLAS")
        if validate_nonnegative_finite:
            validate_nonnegative_finite_weights(data.weight_values, context=weight_context)
        elif validate_finite_weights and data.weight_values is not None:
            try:
                raw_weights = np.asarray(data.weight_values, dtype=np.float64)
            except (TypeError, ValueError) as exc:
                raise ValueError("GraphBLAS shortest-path weights must be finite numbers.") from exc
            if not np.isfinite(raw_weights).all():
                raise ValueError("GraphBLAS shortest-path weights must be finite numbers.")
        src_ids = data.src_ids
        dst_ids = data.dst_ids
        values = np.ones(len(src_ids), dtype=np.float64) if data.weight_values is None else np.asarray(data.weight_values)
        dup_op = gb.binary.min if lightest_parallel_edge else gb.binary.plus
        matrix_build_path: MatrixBuildPath
        if not directed and (lightest_parallel_edge or data.weight_values is None):
            matrix_build_path = "ewise_add"
            matrix = gb.Matrix.from_coo(
                _uint64_indices(src_ids),
                _uint64_indices(dst_ids),
                values,
                nrows=len(data.row_vids),
                ncols=len(data.row_vids),
                dtype=gb.dtypes.FP64,
                dup_op=dup_op,
            )
            result = matrix.ewise_add(matrix.T, op=dup_op).new()
        else:
            if not directed:
                matrix_build_path = "coo_2e"
                sources = _uint64_indices(np.concatenate((src_ids, dst_ids)))
                targets = _uint64_indices(np.concatenate((dst_ids, src_ids)))
                values = np.concatenate((values, values))
            else:
                matrix_build_path = "coo_directed"
                sources = _uint64_indices(src_ids)
                targets = _uint64_indices(dst_ids)
            result = gb.Matrix.from_coo(
                sources,
                targets,
                values,
                nrows=len(data.row_vids),
                ncols=len(data.row_vids),
                dtype=gb.dtypes.FP64,
                dup_op=dup_op,
            )
        pairs_materialized = data._pairs is not None
        if data._trace_step is not None:
            data._trace_step["matrix_build_path"] = matrix_build_path
            data._trace_step["pairs_materialized"] = pairs_materialized
        if span is not None:
            span.set_attribute("graphistry.matrix_build_path", matrix_build_path)
            span.set_attribute("graphistry.pairs_materialized", pairs_materialized)
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "GraphBLAS to_graphblas: matrix_build_path=%s directed=%s lightest_parallel_edge=%s "
                "has_weights=%s pairs_materialized=%s",
                matrix_build_path,
                directed,
                lightest_parallel_edge,
                data.weight_values is not None,
                pairs_materialized,
            )
        return result, data
