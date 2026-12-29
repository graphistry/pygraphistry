from __future__ import annotations

import typing

import pandas as pd

from graphistry.Engine import Engine, EngineAbstract, is_cudf_series, is_polars_df
from graphistry.compute.typing import DataFrameT, SeriesT
from graphistry.compute.gfql.cudf_compat import uses_cudf_nullable_integer_isin_workaround

# Preserve the caller's pandas/cuDF/Polars frame flavor; DataFrameT is pandas-only in type checks.
EndpointFrameT = typing.TypeVar("EndpointFrameT")


def endpoint_membership_domain(ids: SeriesT, engine: typing.Union[Engine, EngineAbstract]) -> SeriesT:
    """Drop null RHS IDs for nullable cuDF integers on 26.10+, where ``isin`` misses matches."""
    if (
        (engine == Engine.CUDF or engine == EngineAbstract.CUDF)
        and is_cudf_series(ids)
        and uses_cudf_nullable_integer_isin_workaround()
        and isinstance(ids.dtype, (pd.Int64Dtype, pd.UInt64Dtype))
        and ids.null_count > 0
    ):
        return ids.dropna()
    return ids


def endpoint_isin(
    values: SeriesT,
    ids: SeriesT,
    engine: typing.Union[Engine, EngineAbstract],
) -> SeriesT:
    """Match endpoint values against an ID domain with engine-specific null handling."""
    return values.isin(endpoint_membership_domain(ids, engine))


def _drop_null_endpoint_edges_pandas_cudf(
    frame: DataFrameT, source: str, destination: str
) -> DataFrameT:
    source_null = frame[source].isna()
    destination_null = frame[destination].isna()
    if not (bool(source_null.any()) or bool(destination_null.any())):
        return frame
    return frame.loc[~(source_null | destination_null)]


def drop_null_endpoint_edges(
    frame: EndpointFrameT, source: str, destination: str
) -> EndpointFrameT:
    """Return only edges whose source and destination are identities."""
    if is_polars_df(frame):
        import polars as pl

        result: DataFrameT = frame.filter(
            pl.col(source).is_not_null() & pl.col(destination).is_not_null()
        )
        return result
    result = _drop_null_endpoint_edges_pandas_cudf(frame, source, destination)
    return result
