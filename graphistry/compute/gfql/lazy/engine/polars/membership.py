"""Version-stable id-set membership (``Expr.is_in`` against a ``Series``) for the native
polars GFQL engine.

polars changed the ``is_in`` right-hand-side contract in 1.28.0:

* ``< 1.28``: a bare ``Series`` RHS is set membership. A List-typed RHS is matched ROW-WISE and
  must have the column's length, so the length-1 ``ids.implode()`` raises
  ``ComputeError: shapes don't match: expected N elements in 'is_in' comparison, got 1``
  (RAPIDS 25.02 pins polars 1.21 through cudf-polars).
* ``>= 1.28``: a bare same-dtype ``Series`` RHS emits ``DeprecationWarning`` ("ambiguous ...
  use implode") and the imploded RHS is the supported spelling.

ONE helper so the spelling cannot drift per call site. Boundary pinned by a per-release sweep
over polars 1.21.0..1.35.2: the imploded RHS fails through 1.27.1 and passes from 1.28.0; the
bare RHS passes on every release and warns from 1.28.0.

The ``< 1.28`` branch is NOT dead code even though the ``polars`` extra declares
``polars>=1.29`` (setup.py): the supported RAPIDS 25.02 environment pins polars 1.21 through
cudf-polars, and the polars CPU engine must run there too.
"""
from __future__ import annotations

from functools import lru_cache
import math
import struct
from numbers import Integral, Real
from typing import TYPE_CHECKING, Dict, Iterable, List, Optional

from packaging.version import InvalidVersion, Version

from graphistry.compute.gfql.cache_registry import register_process_singleton
from .dtypes import is_float, is_int

if TYPE_CHECKING:
    import polars as pl
    from .dtypes import PolarsDType

IMPLODED_RHS_FLOOR = Version("1.28.0")
ORDERED_JOIN_FLOOR = Version("1.21.0")


def imploded_rhs_supported(polars_version: str) -> bool:
    """True when ``is_in(ids.implode())`` is the correct, warning-free spelling.

    An unparseable version falls back to the bare-Series RHS, which is CORRECT on every
    release 1.21..1.35 and merely warns from 1.28 -- the safe side of the branch."""
    try:
        return Version(polars_version) >= IMPLODED_RHS_FLOOR
    except InvalidVersion:
        return False


def ordered_joins_supported(polars_version: str) -> bool:
    """Whether joins support explicit left-then-right output ordering."""
    try:
        return Version(polars_version) >= ORDERED_JOIN_FLOOR
    except InvalidVersion:
        return False


@lru_cache(maxsize=1)
def _installed_polars_implodes() -> bool:
    import polars as pl
    return imploded_rhs_supported(pl.__version__)


@lru_cache(maxsize=1)
def _installed_ordered_joins() -> bool:
    import polars as pl
    return ordered_joins_supported(pl.__version__)


register_process_singleton(
    _installed_ordered_joins,
    "ordered cross joins for installed polars version")


register_process_singleton(
    _installed_polars_implodes,
    "is_in RHS spelling for the installed polars; a function of the environment, not of caller input")


def id_set(ids: "pl.Series") -> "pl.Series":
    """``ids`` as the ``is_in`` right-hand side for the installed polars: one List row
    (``implode()``) on >= 1.28, the flat Series below. Hoist it when the same set is tested
    against several columns."""
    if _installed_polars_implodes():
        return ids.implode()
    return ids


def ordered_joins_available() -> bool:
    """True for Polars releases with the ``maintain_order`` join option."""
    return _installed_ordered_joins()


def _numeric_rhs_series(values: List[object], lhs_dtype: PolarsDType) -> "Optional[pl.Series]":
    """Build an ``is_in`` RHS with ``lhs_dtype`` without lossy numeric coercion.

    A cross-numeric member is retained only when it is exactly representable by the LHS
    dtype. This mirrors Python numeric equality (including large ints) rather than casting
    both sides through Float64. ``None`` means the RHS is not a homogeneous numeric list and
    the caller should keep the existing Polars path.
    """
    import polars as pl

    signed: Dict[PolarsDType, tuple[int, int]] = {
        pl.Int8: (-(2**7), 2**7 - 1), pl.Int16: (-(2**15), 2**15 - 1),
        pl.Int32: (-(2**31), 2**31 - 1), pl.Int64: (-(2**63), 2**63 - 1),
    }
    unsigned: Dict[PolarsDType, tuple[int, int]] = {
        pl.UInt8: (0, 2**8 - 1), pl.UInt16: (0, 2**16 - 1),
        pl.UInt32: (0, 2**32 - 1), pl.UInt64: (0, 2**64 - 1),
    }
    if lhs_dtype not in signed and lhs_dtype not in unsigned and lhs_dtype not in (pl.Float32, pl.Float64):
        return None
    numeric_values: List[Optional[Real]] = []
    for value in values:
        if value is None:
            numeric_values.append(None)
        elif isinstance(value, bool) or not isinstance(value, Real):
            return None
        else:
            numeric_values.append(value)

    normalized: List[object] = []
    if lhs_dtype in signed or lhs_dtype in unsigned:
        bounds = signed.get(lhs_dtype)
        if bounds is None:
            bounds = unsigned[lhs_dtype]
        low, high = bounds
        for value in numeric_values:
            if value is None:
                normalized.append(None)
                continue
            if isinstance(value, Integral):
                integer = int(value)
            else:
                numeric = float(value)
                if not math.isfinite(numeric) or not numeric.is_integer():
                    continue
                integer = int(numeric)
            if low <= integer <= high:
                normalized.append(integer)
        return pl.Series("__gfql_membership_ids__", normalized, dtype=lhs_dtype)

    def _round_to_lhs_float(value: float) -> Optional[float]:
        if lhs_dtype == pl.Float64:
            return value
        try:
            return struct.unpack("!f", struct.pack("!f", value))[0]
        except (OverflowError, struct.error):
            return None

    for value in numeric_values:
        if value is None:
            normalized.append(None)
            continue
        try:
            numeric = float(value)
        except OverflowError:
            continue
        rounded = _round_to_lhs_float(numeric)
        if rounded is None:
            continue
        if isinstance(value, Integral):
            if math.isfinite(rounded) and int(rounded) == int(value):
                normalized.append(rounded)
        elif math.isnan(numeric):
            normalized.append(rounded)
        elif rounded == numeric:
            normalized.append(rounded)
    return pl.Series("__gfql_membership_ids__", normalized, dtype=lhs_dtype)


def _integer_bounds(dtype: "PolarsDType") -> tuple[int, int]:
    import polars as pl
    widths: Dict[PolarsDType, int] = {
        pl.Int8: 8, pl.Int16: 16, pl.Int32: 32, pl.Int64: 64,
        pl.UInt8: 8, pl.UInt16: 16, pl.UInt32: 32, pl.UInt64: 64,
    }
    bits = widths[dtype]
    if dtype in (pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64):
        return 0, 2**bits - 1
    return -(2 ** (bits - 1)), 2 ** (bits - 1) - 1


def is_in_values(
    expr: "pl.Expr", values: Iterable[object], lhs_dtype: Optional[PolarsDType] = None,
) -> "pl.Expr":
    """Membership for literal values, safely normalizing homogeneous numeric RHS values."""
    members = list(values)
    if lhs_dtype is not None:
        rhs = _numeric_rhs_series(members, lhs_dtype)
        if rhs is not None:
            return expr.is_in(id_set(rhs))
    return expr.is_in(members)


def is_in_ids(
    expr: "pl.Expr", ids: "pl.Series", lhs_dtype: Optional[PolarsDType] = None,
) -> "pl.Expr":
    """``expr`` is a member of the id set ``ids`` — spelled for the installed polars.

    Set semantics on every supported version: nulls in ``expr`` are null (callers keep their
    own ``fill_null(False)``), a null in ``ids`` matches nothing, an empty ``ids`` matches nothing.
    """
    if (lhs_dtype is not None and ids.dtype != lhs_dtype
            and ((is_int(lhs_dtype) and is_float(ids.dtype))
                 or (is_float(lhs_dtype) and is_int(ids.dtype)))):
        import polars as pl

        value_col = "__gfql_membership_source__"
        source_frame = ids.rename(value_col).to_frame()
        used_names = set(source_frame.columns)
        cast_col = "__gfql_membership_cast__"
        while cast_col in used_names:
            cast_col += "_"
        roundtrip_col = "__gfql_membership_roundtrip__"
        while roundtrip_col in used_names or roundtrip_col == cast_col:
            roundtrip_col += "_"
        source = pl.col(value_col)
        casted = source.cast(lhs_dtype, strict=False)
        roundtrip = casted.cast(ids.dtype, strict=False)
        valid = casted.is_not_null() & roundtrip.is_not_null() & (roundtrip == source)
        if is_float(ids.dtype) and is_int(lhs_dtype):
            low, high = _integer_bounds(lhs_dtype)
            valid = (
                valid & source.is_finite() & (source == source.floor())
                & (source >= low) & (source < high + 1)
            )
        elif is_int(ids.dtype) and is_float(lhs_dtype):
            low, high = _integer_bounds(ids.dtype)
            valid = valid & (casted >= low) & (casted < high + 1)
        normalized = (
            source_frame
            .with_columns(casted.alias(cast_col), roundtrip.alias(roundtrip_col))
            .filter(valid)
            .get_column(cast_col)
        )
        ids = normalized
    return expr.is_in(id_set(ids))
