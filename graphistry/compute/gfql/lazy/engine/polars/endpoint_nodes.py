"""Polars node materialization for an edges-only graph: the endpoint ids of both columns, cast to
one supertype. Kept out of ``ComputeMixin`` so the platform-neutral mixin carries no Polars dtype
rules. Polars imported lazily (optional dependency), per engine convention.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from graphistry.compute.gfql.lazy.engine.polars.dtypes import endpoint_supertype

if TYPE_CHECKING:
    import polars as pl


def empty_endpoint_nodes(edges: "pl.DataFrame", src: str, dst: str, node_id: str) -> "pl.DataFrame":
    """The node frame of an edges-only graph with no edges, typed as the endpoints' supertype."""
    nodes = edges.select(src).rename({src: node_id})
    target_dt = endpoint_supertype(edges.schema[src], edges.schema[dst])
    if target_dt is not None and target_dt != edges.schema[src]:
        nodes = nodes.cast({node_id: target_dt})
    return nodes


def endpoint_nodes(edges: "pl.DataFrame", src: str, dst: str, node_id: str) -> "pl.DataFrame":
    """Distinct endpoint ids in first-seen order (``unique(maintain_order=True)``, the polars twin of
    pandas ``drop_duplicates``), both columns cast strictly to their supertype first.

    Raises ``pl.exceptions.SchemaError`` for endpoint families with no common id type."""
    import polars as pl

    src_series, dst_series = edges[src], edges[dst]
    if src_series.dtype != dst_series.dtype:
        target_dt = endpoint_supertype(src_series.dtype, dst_series.dtype)
        if target_dt is None:
            raise pl.exceptions.SchemaError(
                f"Cannot materialize Polars nodes from incompatible endpoint dtypes: {src_series.dtype} and {dst_series.dtype}"
            )
        if src_series.dtype != target_dt:
            src_series = src_series.cast(target_dt, strict=True)
        if dst_series.dtype != target_dt:
            dst_series = dst_series.cast(target_dt, strict=True)
    return pl.concat([src_series, dst_series]).rename(node_id).unique(maintain_order=True).to_frame()
