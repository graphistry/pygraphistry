"""NaN -> null coercion for polars frames entering GFQL (pandas missing-semantics parity).

pandas treats float NaN as MISSING (skipna/dropna drop it); polars distinguishes NaN from
null. Frames entering the GFQL surface are coerced here so polars/Arrow/cuDF input carrying
genuine NaN is treated as MISSING like the pandas oracle. Without this, ``engine='polars'``
on a frame with a real NaN keeps rows a filter/aggregation should drop (silent divergence
from pandas). Polars imported lazily (optional dependency), per engine convention.
"""
from __future__ import annotations

import weakref
from typing import TYPE_CHECKING, Set

if TYPE_CHECKING:
    import polars as pl
    from .dtypes import PolarsFrame


# NaN-free frame ids; bound frames are IMMUTABLE — bind df.clone() or call gfql_clear_caches() after in-place edits.
_nan_free_frame_id_cache: Set[int] = set()


def _mark_pl_nan_clean(df: "pl.DataFrame") -> None:
    frame_id = id(df)
    _nan_free_frame_id_cache.add(frame_id)
    try:
        weakref.finalize(df, _nan_free_frame_id_cache.discard, frame_id)
    except TypeError:  # pragma: no cover - pl.DataFrame is weakref-able; guard anyway
        _nan_free_frame_id_cache.discard(frame_id)


from graphistry.compute.gfql.cache_registry import register_clearable_dict as _register_clearable
_register_clearable("_nan_free_frame_id_cache", _nan_free_frame_id_cache)


def _pl_nan_to_null(df: "PolarsFrame", *, gpu: bool = False) -> "PolarsFrame":
    """Convert NaN -> null in float columns of a polars frame.

    Takes/returns the ``PolarsFrame`` UNION rather than the constrained ``PolarsT`` TypeVar
    (which would preserve eager-in -> eager-out): callers behind ``is_polars_df`` hold a frame
    they only know to be *polars*, and a constrained TypeVar rejects a union argument outright.
    An ``@overload`` set would recover the per-flavour precision, but it cannot be used here --
    polars is TYPE_CHECKING-only, so on the polars-less type-lint lane every signature collapses
    to ``Any -> Any`` and mypy rejects the set as unmatchable.

    Matches ``pl.from_pandas(nan_to_null=True)`` (the pandas-input path) so a *native*
    polars / Arrow / cuDF input carrying genuine NaN is treated as MISSING like the pandas
    oracle (which skipna/dropna's NaN). No-op when there are no float columns.

    On GPU, normalize float columns in one strict lazy plan. Null counts determine whether
    the original frame can be reused. On CPU, an eager DataFrame is probed for real NaN (``is_nan().any()`` per
    float column); a clean frame is returned UNCHANGED (same object) and its verdict
    cached (sound under the immutability contract above; ``gfql_clear_caches()`` flushes
    it). Only columns that genuinely carry NaN are rewritten -- values identical to the
    old unconditional ``fill_nan``."""
    import polars as pl
    if isinstance(df, pl.DataFrame) and id(df) in _nan_free_frame_id_cache:
        return df
    # collect_schema(): LazyFrame.schema is deprecated and warns.
    schema = df.collect_schema() if isinstance(df, pl.LazyFrame) else df.schema
    float_cols = [c for c, dt in schema.items() if dt in (pl.Float32, pl.Float64)]
    if not float_cols:
        return df
    if isinstance(df, pl.DataFrame):
        from graphistry.compute.gfql.lazy import ExecutionTarget, active_target, collect_active, target_mode
        if gpu or active_target() == ExecutionTarget.GPU:
            with target_mode(ExecutionTarget.GPU):
                cleaned = collect_active(df.lazy().with_columns([pl.col(c).fill_nan(None) for c in float_cols]))
            # fill_nan only adds nulls. Compare validity counts to preserve clean-frame identity.
            if all(df.get_column(c).null_count() == cleaned.get_column(c).null_count() for c in float_cols):
                cleaned = df
            _mark_pl_nan_clean(cleaned)
            return cleaned
        nan_cols = [c for c in float_cols if df.get_column(c).is_nan().any()]
        if not nan_cols:
            _mark_pl_nan_clean(df)
            return df
        cleaned = df.with_columns([pl.col(c).fill_nan(None) for c in nan_cols])
        _mark_pl_nan_clean(cleaned)
        return cleaned
    # LazyFrame: no eager NaN probe available -> keep the unconditional rewrite.
    return df.with_columns([pl.col(c).fill_nan(None) for c in float_cols])
