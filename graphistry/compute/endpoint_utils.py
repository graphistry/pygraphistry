from __future__ import annotations

import typing

import numpy as np
import pandas as pd
from typing_extensions import Protocol

from graphistry.Engine import Engine, EngineAbstract, is_cudf_series, is_polars_df
from graphistry.compute.typing import DataFrameT, SeriesT
from graphistry.compute.gfql.cudf_compat import uses_cudf_nullable_integer_isin_workaround

if typing.TYPE_CHECKING:
    from graphistry.compute.gfql.index.registry import ColStatsFact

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


def _float64_rounds_some(values: np.ndarray) -> bool:
    """Whether any integer in ``values`` changes when it is held as float64."""
    held = values.astype(np.float64)
    past_range = 2.0 ** 64 if values.dtype.kind == "u" else 2.0 ** 63
    if bool((held >= past_range).any()):
        return True
    return bool((held.astype(values.dtype) != values).any())


_FLOAT64_EXACT_INT = 2 ** 53


def _within_float64_exact(end: SeriesT, fact: "typing.Optional[ColStatsFact]") -> bool:
    """Whether every value lies within +/-2**53, from a verified column fact when there is one, else the column's own min and max."""
    if fact is not None and fact.null_count == 0 and fact.min_val is not None and fact.max_val is not None:
        low, high = fact.min_val, fact.max_val
    else:
        low, high = end.min(), end.max()
        if pd.isna(low):  # empty or all null: nothing to round
            return True
    return bool(-_FLOAT64_EXACT_INT <= int(low) and int(high) <= _FLOAT64_EXACT_INT)


class _HasNumpyDtype(Protocol):
    """pandas masked and Arrow dtypes."""

    numpy_dtype: np.dtype


def _is_uint64(dtype: "typing.Union[np.dtype, pd.api.extensions.ExtensionDtype]") -> bool:
    """NumPy (and cuDF) uint64, pandas UInt64 and Arrow uint64; the extension dtypes expose their NumPy dtype."""
    if isinstance(dtype, pd.SparseDtype):
        return False
    plain = dtype if isinstance(dtype, np.dtype) else typing.cast("_HasNumpyDtype", dtype).numpy_dtype  # hygiene-ok: explicit-cast -- the other integer dtypes here are masked or Arrow ones
    return bool(plain.kind == "u" and plain.itemsize == 8)


def check_mixed_sign_ids_exact(
    edges: DataFrameT, src: str, dst: str,
    facts: "typing.Optional[typing.Callable[[], typing.Tuple[typing.Optional[ColStatsFact], typing.Optional[ColStatsFact]]]]" = None,
) -> None:
    """Refuse node ids taken from a signed and an unsigned 64-bit endpoint column when float64 cannot hold them.

    Every other pair of integer types has an exact common type. ``facts`` is asked only for that pair."""
    ends = [edges[src], edges[dst]]
    kinds = [end.dtype.kind for end in ends]
    if sorted(kinds) != ["i", "u"] or not _is_uint64(ends[kinds.index("u")].dtype):
        return
    column_facts = (None, None) if facts is None else facts()
    if all(_within_float64_exact(end, fact) for end, fact in zip(ends, column_facts)):
        return
    columns = [end.dropna().to_numpy(dtype="int64" if kind == "i" else "uint64") for end, kind in zip(ends, kinds)]
    if any(_float64_rounds_some(values) for values in columns):
        raise ValueError(
            "cannot match on an edges-only graph whose source and destination mix signed and unsigned integers with ids that "
            "cannot be held exactly; cast both columns to one integer type")
