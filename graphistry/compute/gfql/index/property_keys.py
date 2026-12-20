"""Native property dictionaries and conservative query-key preparation."""
from __future__ import annotations

from bisect import bisect_left
from datetime import datetime
from numbers import Integral, Real
from sys import getsizeof
from typing import TYPE_CHECKING, Dict, Iterator, Mapping, Optional, Sequence, Tuple, cast

import numpy as np
import pandas as pd

from graphistry.Engine import Engine, POLARS_ENGINES, resolve_engine
from graphistry.compute.predicates.ASTPredicate import ASTPredicate
from graphistry.compute.predicates.is_in import IsIn
from graphistry.compute.typing import ArrayLike, ArrayNamespace, DataFrameT, DType, IndexT, SeriesT
from .engine_arrays import array_namespace, as_eager_polars_frame, col_to_array, sorted_unique
from .registry import ColStatsRole, GfqlIndexRegistry, NodePropIndex

if TYPE_CHECKING:
    import polars as pl


_NATIVE_STRING_DICTIONARY_MAX_BYTES = 8 * 1024 * 1024


def _require_eager_polars(frame: DataFrameT) -> "pl.DataFrame":
    eager = as_eager_polars_frame(frame)
    if eager is None:
        raise TypeError(f"property index keys need an eager polars DataFrame, got {type(frame).__name__}")
    return eager


def is_arrow_string_view_dtype(dtype: pd.ArrowDtype) -> bool:
    """Identify PyArrow string_view storage without requiring a recent PyArrow API."""
    return isinstance(dtype, pd.ArrowDtype) and str(dtype.pyarrow_dtype) == "string_view"


def is_string_property(frame: DataFrameT, column: str, engine: Engine) -> bool:
    """Admit homogeneous text, without coercing mixed object or categorical keys."""
    if column not in frame.columns:
        return False
    if engine in POLARS_ENGINES:
        import polars as pl
        eager = as_eager_polars_frame(frame)
        return eager is not None and eager.schema[column] == pl.String
    series = frame[column]
    if engine == Engine.CUDF:
        dtype = series.dtype
        if dtype == np.dtype("object"):
            return True
        if isinstance(dtype, pd.StringDtype):
            return True
        if isinstance(dtype, pd.ArrowDtype):
            import pyarrow as pa
            logical_type = dtype.pyarrow_dtype
            return pa.types.is_string(logical_type) or pa.types.is_large_string(logical_type)
        return False
    if isinstance(series.dtype, pd.ArrowDtype):
        import pyarrow as pa
        logical_type = series.dtype.pyarrow_dtype
        return (
            pa.types.is_string(logical_type)
            or pa.types.is_large_string(logical_type)
            or is_arrow_string_view_dtype(series.dtype)
        )
    return isinstance(series.dtype, pd.StringDtype) or series.dtype.kind == "U" or (
        series.dtype == np.dtype("object")
        and pd.api.types.infer_dtype(series, skipna=True) == "string"
    )


def is_bool_property(frame: DataFrameT, column: str, engine: Engine) -> bool:
    """Classify native Boolean storage (nullable BooleanDtype included)."""
    if column not in frame.columns:
        return False
    if engine in POLARS_ENGINES:
        import polars as pl
        eager = as_eager_polars_frame(frame)
        return eager is not None and eager.schema[column] == pl.Boolean
    dtype = frame[column].dtype
    if isinstance(dtype, pd.BooleanDtype):
        return True
    if isinstance(dtype, pd.ArrowDtype):
        import pyarrow as pa
        return pa.types.is_boolean(dtype.pyarrow_dtype)
    return dtype.kind == "b"


def bool_property_keys(frame: DataFrameT, column: str, engine: Engine) -> ArrayLike:
    """Extract non-null native Boolean storage without a version-dependent object bridge."""
    if engine in POLARS_ENGINES:
        import polars as pl
        eager = _require_eager_polars(frame)
        values = eager.get_column(column)
        if values.dtype == pl.Boolean:
            # UInt8 materializes Polars Boolean before version-dependent object bridging.
            return cast(  # hygiene-ok: explicit-cast -- normalized Boolean NumPy array implements the shared bounded array protocol
                ArrayLike, values.cast(pl.UInt8).to_numpy().astype(bool),
            )
    if engine == Engine.CUDF:
        # CUDF Boolean needs backend-native cuPy rather than NumPy materialization.
        return col_to_array(frame, column, engine)
    series = frame[column]
    if isinstance(series.dtype, (pd.BooleanDtype, pd.ArrowDtype)):
        # Rows are null-filtered; explicit bool avoids nullable extension object bridging.
        return cast(ArrayLike, series.to_numpy(dtype="bool", na_value=False))  # hygiene-ok: explicit-cast -- nullable Boolean converts to a native bounded NumPy array
    return cast(ArrayLike, series.to_numpy())  # hygiene-ok: explicit-cast -- classified Boolean storage converts to a bounded NumPy array


def is_integer_property(frame: DataFrameT, column: str, engine: Engine) -> bool:
    """Classify integer storage before excluding nullable rows."""
    if column not in frame.columns:
        return False
    if engine in POLARS_ENGINES:
        eager = as_eager_polars_frame(frame)
        return eager is not None and eager.schema[column].is_integer()
    return frame[column].dtype.kind in ("i", "u")


def is_float_property(frame: DataFrameT, column: str, engine: Engine) -> bool:
    if column not in frame.columns:
        return False
    if engine in POLARS_ENGINES:
        eager = as_eager_polars_frame(frame)
        return eager is not None and eager.schema[column].is_float()
    return frame[column].dtype.kind == "f"


def float_property_keys(frame: DataFrameT, column: str, engine: Engine) -> ArrayLike:
    """Extract non-null, non-NaN native floating storage without an object bridge."""
    if engine in POLARS_ENGINES:
        eager = _require_eager_polars(frame)
        values = eager.get_column(column).to_numpy()
    elif engine == Engine.CUDF:
        values = frame[column].values
    else:
        column_values = frame[column]
        values = column_values.to_numpy(dtype=f"f{column_values.dtype.itemsize}")
    return cast(  # hygiene-ok: explicit-cast -- native float NumPy/CuPy arrays implement the shared bounded array protocol
        ArrayLike, values,
    )


def _float_query_values(index: NodePropIndex, members: Sequence[object], xp: ArrayNamespace) -> Optional[ArrayLike]:
    """Float casts produce candidate supersets; canonical comparisons stay exact."""
    if not all(isinstance(value, Real) and not isinstance(value, bool) for value in members):
        return None
    try:
        if any(np.isnan(float(value)) for value in members if isinstance(value, Real)):
            return None  # AST membership can select null/NaN rows excluded at build.
        values = xp.asarray(members, dtype=index.keys_sorted.dtype)
    except (TypeError, ValueError, OverflowError):
        return None  # Canonical filtering owns incomparable/out-of-range query behavior.
    return values if int(values.shape[0]) <= 1 else sorted_unique(xp, values)


def is_categorical_property(frame: DataFrameT, column: str, engine: Engine) -> bool:
    if column not in frame.columns:
        return False
    if engine in POLARS_ENGINES:
        import polars as pl
        eager = as_eager_polars_frame(frame)
        return eager is not None and eager.schema[column] in (pl.Categorical, pl.Enum)
    return isinstance(frame[column].dtype, pd.CategoricalDtype) or (
        engine == Engine.CUDF and frame[column].dtype.name == "category"
    )


def is_timestamp_property(frame: DataFrameT, column: str, engine: Engine) -> bool:
    if column not in frame.columns:
        return False
    if engine in POLARS_ENGINES:
        import polars as pl
        eager = as_eager_polars_frame(frame)
        return eager is not None and isinstance(eager.schema[column], pl.Datetime)
    dtype = frame[column].dtype
    if isinstance(dtype, pd.ArrowDtype):
        import pyarrow as pa
        return pa.types.is_timestamp(dtype.pyarrow_dtype)
    return dtype.kind == "M"


def valid_property_index(
    registry: GfqlIndexRegistry, role: ColStatsRole, frame: DataFrameT,
    column: str, engine: Engine,
) -> Optional[NodePropIndex]:
    """Valid resident property encoding, including the shared eager Polars sidecar."""
    index = registry.get_property_valid(role, column, frame, engine)
    if index is None and engine in POLARS_ENGINES:
        other = Engine.POLARS_GPU if engine == Engine.POLARS else Engine.POLARS
        index = registry.get_property_valid(role, column, frame, other)
    return index


def uncovered_property_column(
    frame: DataFrameT, filters: Mapping[str, object], engine: Engine,
    *, registry: Optional[GfqlIndexRegistry] = None, role: ColStatsRole = "nodes",
    binding_column: Optional[str] = None,
) -> Optional[str]:
    """Trace-only proof that no property predicate has a supported encoding.

    Reuse build admission; never construct an index or export source values.
    Unknown/missing columns and lazy frames remain canonical execution's concern.
    """
    if not filters or engine not in (Engine.PANDAS, Engine.CUDF, *POLARS_ENGINES):
        return None
    actual_engine = resolve_engine("auto", frame)
    if actual_engine != engine and not (actual_engine in POLARS_ENGINES and engine in POLARS_ENGINES):
        return None
    if engine in POLARS_ENGINES and as_eager_polars_frame(frame) is None:
        return None
    for column, predicate in filters.items():
        if column not in frame.columns:
            return None
        if isinstance(predicate, ASTPredicate) and not isinstance(predicate, IsIn):
            continue
        members = predicate.options if isinstance(predicate, IsIn) else (
            predicate if isinstance(predicate, (list, tuple)) else [predicate]
        )
        if any(value is None or isinstance(value, (float, np.floating)) and np.isnan(value) for value in members):
            if column != binding_column:
                continue  # Property keys exclude null/NaN rows for every supported dtype.
        if not any(classify(frame, column, engine) for classify in (
            is_integer_property, is_float_property, is_categorical_property,
            is_timestamp_property, is_string_property, is_bool_property,
        )):
            continue
        if column == binding_column and isinstance(predicate, Real) and not isinstance(predicate, bool) and (
            is_integer_property(frame, column, engine) or is_float_property(frame, column, engine)
        ):
            return None  # Numeric node-id lookup admits scalars that node_prop can decline.
        if registry is None:
            return None
        index = valid_property_index(registry, role, frame, column, engine)
        if index is None:
            return None  # Supported storage with missing/stale encoding is not a capability gap.
        xp, _ = array_namespace(engine)
        if property_query_values(index, predicate, xp) is not None:
            return None
    return min(filters)


def categorical_property_keys(
    frame: DataFrameT, column: str, engine: Engine,
) -> Tuple[ArrayLike, Optional[SeriesT], Optional[IndexT]]:
    """Reuse physical category codes; never coerce numeric labels to strings."""
    if engine in POLARS_ENGINES:
        import polars as pl
        from graphistry.compute.gfql.polars_compat import literal_polars_column
        eager = _require_eager_polars(frame)
        decoded = eager.with_columns(literal_polars_column(column).cast(pl.String))
        codes, dictionary = string_property_keys(
            cast(DataFrameT, decoded), column, engine,  # hygiene-ok: explicit-cast -- the eager Polars frame uses the shared engine-polymorphic frame vocabulary
        )
        return codes, dictionary, None
    values = frame[column]
    native_codes = values.cat.codes
    return cast(  # hygiene-ok: explicit-cast -- native NumPy/CuPy category codes implement the bounded array protocol
        ArrayLike, native_codes.values if engine == Engine.CUDF else native_codes.to_numpy(),
    ), None, values.cat.categories


def timestamp_property_keys(frame: DataFrameT, column: str, engine: Engine) -> Tuple[ArrayLike, DType]:
    """Native integer keys; Polars buckets cover canonical comparison casts."""
    if engine in POLARS_ENGINES:
        eager = _require_eager_polars(frame)
        import polars as pl
        values = eager.get_column(column)
        timestamp_type = values.dtype
        if not isinstance(timestamp_type, pl.Datetime):  # pragma: no cover - is_timestamp_property admitted it
            raise TypeError(f"timestamp index keys need a polars Datetime column, got {timestamp_type}")
        if timestamp_type.time_unit == "ns":
            # Canonical scalar casts require microsecond candidates; residuals retain exact ns equality.
            values = values.cast(pl.Datetime("us", timestamp_type.time_zone))
        return cast(  # hygiene-ok: explicit-cast -- Polars physical integer storage is a NumPy array compatible with the shared array protocol
            ArrayLike, values.cast(pl.Int64).to_numpy(),
        ), values.dtype
    values = frame[column]
    if engine == Engine.PANDAS and isinstance(values.dtype, pd.ArrowDtype):
        import pyarrow as pa
        integers = pa.array(values.array).cast(pa.int64()).to_numpy(zero_copy_only=False)
    else:
        integers = values.astype("int64")
        integers = integers.values if engine == Engine.CUDF else integers.to_numpy()
    return cast(  # hygiene-ok: explicit-cast -- build-time native integer extraction implements the shared array protocol
        ArrayLike, integers,
    ), values.dtype


def _timestamp_query_values(
    index: NodePropIndex, dtype: DType, members: Sequence[object], is_membership: bool, xp: ArrayNamespace,
) -> Optional[ArrayLike]:
    if not all(isinstance(value, (datetime, np.datetime64, str)) for value in members):
        return None
    if index.engine in POLARS_ENGINES:
        import polars as pl
        native_dtype = cast(  # hygiene-ok: explicit-cast -- the engine and timestamp builder establish a concrete Polars Datetime dtype
            "pl.Datetime", dtype,
        )
        # Canonical temporal membership coercion differs from scalar equality.
        if is_membership:
            return None
        value = members[0]
        if isinstance(value, str):
            from graphistry.compute.gfql.lazy.engine.polars.predicates import _parse_temporal_filter_scalar
            value = _parse_temporal_filter_scalar(value, native_dtype)
            if value is None:
                return None
        if isinstance(value, pd.Timestamp) and value.nanosecond:
            return None  # Polars literal precision differs across supported versions.
        try:
            if type(value) is datetime and value.tzinfo is None and native_dtype.time_zone is None:
                # Bounded literal metadata: avoid planning a one-row temporal cast.
                delta = value - datetime(1970, 1, 1)
                microseconds = (delta.days * 86400 + delta.seconds) * 1000000 + delta.microseconds
                ticks = microseconds * 1000 if native_dtype.time_unit == "ns" else (
                    microseconds // 1000 if native_dtype.time_unit == "ms" else microseconds
                )
                if native_dtype.time_unit == "ns" and not -(2**63) <= ticks <= 2**63 - 1:
                    return xp.zeros(0, dtype=xp.int64)
                return xp.asarray([ticks], dtype=xp.int64)
            else:
                encoded = pl.select(pl.lit(value).cast(native_dtype).to_physical()).to_series().to_numpy()
        except (TypeError, ValueError, OverflowError, pl.exceptions.PolarsError):
            return None  # No comparable native literal; canonical filter owns errors.
        return xp.asarray(encoded)
    if isinstance(dtype, pd.ArrowDtype):
        unit = dtype.pyarrow_dtype.unit
        timezone = dtype.pyarrow_dtype.tz
    elif isinstance(dtype, pd.DatetimeTZDtype):
        unit, timezone = dtype.unit, dtype.tz
    else:
        unit, timezone = np.datetime_data(dtype)[0], None
    timestamp_ticks = []
    for value in members:  # bounded query literals, never source rows
        try:
            stamp = pd.Timestamp(value)
        except (TypeError, ValueError, OverflowError):
            return None
        if pd.isna(stamp) or (stamp.tz is None) != (timezone is None):
            return None
        timestamp_ticks.append(stamp.asm8.astype(f"datetime64[{unit}]").astype(np.int64))
    encoded_ticks = xp.asarray(timestamp_ticks, dtype=xp.int64)
    return encoded_ticks if int(encoded_ticks.shape[0]) <= 1 else sorted_unique(xp, encoded_ticks)



def string_property_keys(
    frame: DataFrameT, column: str, engine: Engine,
) -> Tuple[ArrayLike, SeriesT]:
    """Non-null string rows -> integer codes and their sorted native dictionary."""
    if engine in POLARS_ENGINES:
        eager = _require_eager_polars(frame)
        # Keep wrapper expressions literal for regex-like column names.
        values = eager.get_column(column).rename("__gfql_index_values__")
        keys = values.unique().sort()
        codes = _values_to_codes_polars(keys, values)
        return codes, cast(  # hygiene-ok: explicit-cast -- SeriesT is the engine-polymorphic stored column vocabulary
            SeriesT, keys.rename(column),
        )
    values = frame[column]
    keys = values.drop_duplicates().sort_values().reset_index(drop=True)
    if engine == Engine.PANDAS:
        keys = pd.Series(keys.to_numpy(dtype=object), dtype=object)
    return keys.searchsorted(values), keys


def _values_to_codes_polars(keys: "pl.Series", values: "pl.Series") -> ArrayLike:
    """Polars native string search returns host integer positions."""
    return cast(  # hygiene-ok: explicit-cast -- Polars emits a NumPy integer array; ArrayLike protocol has stricter operator annotations
        ArrayLike, keys.search_sorted(values).to_numpy(),
    )


class _StringKeyPositions(Mapping[str, int]):
    """Owned read-only lookup metadata, compatible with copy and pickle."""

    __slots__ = ("_positions", "_fence_keys")

    def __init__(self, positions: Dict[str, int], fence_keys: Optional[Tuple[str, ...]] = None) -> None:
        self._positions = positions
        self._fence_keys = fence_keys

    def __getitem__(self, key: str) -> int:
        return self._positions[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._positions)

    def __len__(self) -> int:
        return len(self._positions)

    def query_bounds(self, value: str, size: int) -> Optional[Tuple[int, int]]:
        """A sampled dictionary narrows a native probe; a complete one resolves misses."""
        if self._fence_keys is None:
            return None
        position = bisect_left(self._fence_keys, value)
        lower = self._positions[self._fence_keys[position - 1]] + 1 if position else 0
        upper = self._positions[self._fence_keys[position]] if position < len(self._fence_keys) else size
        return lower, upper


def bounded_string_key_positions(
    keys: Optional[SeriesT], engine: Engine,
) -> Tuple[Optional[Mapping[str, int]], int]:
    """Build bounded CPU dictionary metadata once, without exporting source rows."""
    if keys is None or engine != Engine.POLARS:
        return None, 0
    native_keys = cast("pl.Series", keys)  # hygiene-ok: explicit-cast -- CPU Polars builders supply a native text dictionary
    native_keys = native_keys.rename("__gfql_index_fence_keys__")
    # Query probes must not export source strings.
    stride = max(1, (len(native_keys) + 1023) // 1024)
    selected = native_keys if stride == 1 else native_keys.gather(list(range(0, len(native_keys), stride)))
    if selected.estimated_size() > 64 * 1024:
        return None, 0
    positions = dict(zip(selected.to_list(), range(0, len(native_keys), stride)))
    fence_keys = tuple(positions) if stride > 1 else None
    frozen = _StringKeyPositions(positions, fence_keys)
    nbytes = (getsizeof(frozen) + getsizeof(positions)
              + (getsizeof(fence_keys) if fence_keys is not None else 0)
              + sum(getsizeof(key) + getsizeof(value) for key, value in positions.items()))
    return (frozen, nbytes) if nbytes <= 256 * 1024 else (None, 0)


class _NativeStringKeySequence:
    """Public scalar item reads for dictionary bisect, without Series indexing dispatch."""

    __slots__ = ("_keys",)

    def __init__(self, keys: "pl.Series") -> None:
        self._keys = keys

    def __len__(self) -> int:
        return len(self._keys)

    def __getitem__(self, position: int) -> str:
        return cast(  # hygiene-ok: explicit-cast -- the stored native dictionary contains non-null strings
            str, self._keys.item(position),
        )


def _string_query_codes(
    index: NodePropIndex, keys: SeriesT, members: Sequence[str], xp: ArrayNamespace,
) -> ArrayLike:
    size = len(keys)
    if size == 0 or not members:
        return xp.zeros(0, dtype=xp.int64)
    native_bounds: Optional[Tuple[int, int]] = None
    if len(members) == 1 and type(members[0]) is str and index.string_key_positions is not None:
        position = index.string_key_positions.get(members[0])
        if position is not None:
            return xp.asarray([position], dtype=index.keys_sorted.dtype)
        if isinstance(index.string_key_positions, _StringKeyPositions):
            native_bounds = index.string_key_positions.query_bounds(members[0], size)
        if native_bounds is None:
            return xp.zeros(0, dtype=index.keys_sorted.dtype)
    if (index.engine == Engine.CUDF and len(members) == 1 and type(members[0]) is str
            and string_literals_are_utf8(members[0])):
        if keys.memory_usage(index=False, deep=True) <= _NATIVE_STRING_DICTIONARY_MAX_BYTES:
            matches = xp.asarray((keys == members[0]).values)
            return xp.asarray(xp.nonzero(matches)[0], dtype=index.keys_sorted.dtype)
        value = members[0]
        position = int(keys.searchsorted(value))
        if position < size and keys.iloc[position:position + 1].to_arrow()[0].as_py() == value:
            return xp.asarray([position], dtype=index.keys_sorted.dtype)
        return xp.zeros(0, dtype=index.keys_sorted.dtype)
    if index.engine == Engine.PANDAS and len(members) == 1 and type(members[0]) is str:
        # Exotic string subclasses retain pandas' vector comparison semantics.
        value = members[0]
        position = int(keys.searchsorted(value))
        if position >= size:
            return xp.zeros(0, dtype=index.keys_sorted.dtype)
        key = keys.iloc[position]
        if type(key) is str:
            return (xp.asarray([position], dtype=index.keys_sorted.dtype) if key == value
                    else xp.zeros(0, dtype=index.keys_sorted.dtype))
    if index.engine in POLARS_ENGINES:
        import polars as pl
        native_keys = cast(  # hygiene-ok: explicit-cast -- index.engine establishes the concrete type of the native stored dictionary
            "pl.Series", keys,
        )
        if len(members) == 1 and type(members[0]) is str:
            value = members[0]
            # Scalar probes use public native dictionary items without exporting source rows.
            lower, upper = native_bounds if native_bounds is not None else (0, size)
            position = bisect_left(_NativeStringKeySequence(native_keys), value, lower, upper)
            if position < size and native_keys.item(position) == value:
                return xp.asarray([position], dtype=index.keys_sorted.dtype)
            return xp.zeros(0, dtype=index.keys_sorted.dtype)
        values = pl.Series(members, dtype=pl.String)
        positions = xp.asarray(_values_to_codes_polars(native_keys, values))
        clipped = xp.minimum(positions, size - 1)
        hits = xp.asarray((native_keys.gather(np.asarray(clipped)) == values).to_numpy())
    else:
        if index.engine == Engine.CUDF:
            import cudf
            values = cudf.Series(members, dtype="str")
        else:
            values = pd.Series(members, dtype=keys.dtype)
        positions = xp.asarray(keys.searchsorted(values))
        clipped = xp.minimum(positions, size - 1)
        equal = keys.iloc[clipped].reset_index(drop=True) == values
        hits = equal.values if index.engine == Engine.CUDF else equal.to_numpy(dtype=bool)
    return sorted_unique(xp, positions[(positions < size) & hits])


def string_literals_are_utf8(predicate: object) -> bool:
    if isinstance(predicate, str) and str.isascii(predicate):
        return True
    members = predicate.options if isinstance(predicate, IsIn) else (
        predicate if isinstance(predicate, (list, tuple, set, frozenset)) else (predicate,)
    )
    for value in members:
        if isinstance(value, str) and not str.isascii(value):
            try:
                str.encode(value, "utf-8")
            except UnicodeEncodeError:
                return False
    return True


def property_query_values(index: NodePropIndex, predicate: object, xp: ArrayNamespace) -> Optional[ArrayLike]:
    """Encode supported equality/membership values; decline ambiguous coercions."""
    members = predicate.options if isinstance(predicate, IsIn) else (
        predicate if isinstance(predicate, (list, tuple)) else [predicate]
    )
    if index.timestamp_dtype is not None:
        return _timestamp_query_values(
            index, index.timestamp_dtype, members, isinstance(predicate, (IsIn, list, tuple)), xp,
        )
    if index.category_keys is not None:
        if not all(isinstance(value, (str, Integral, float, bool)) for value in members):
            return None
        if not members:
            return xp.zeros(0, dtype=xp.int64)
        if any(isinstance(value, float) and np.isnan(value) for value in members):
            return None  # AST IsIn can match null rows; the index excludes them.
        kinds = {
            "str" if isinstance(value, str) else "bool" if isinstance(value, bool)
            else "int" if isinstance(value, Integral) else "float"
            for value in members
        }
        if len(kinds) != 1:
            return None  # Native Index inference can coerce mixed keys or reject them.
        if (index.engine == Engine.PANDAS and type(index.category_keys) is pd.Index and len(members) == 1
                and (kinds == {"str"} or type(members[0]) is int
                     and isinstance(index.category_keys.dtype, np.dtype) and index.category_keys.dtype.kind in "iu")):
            # Exact scalar keys avoid a temporary Index; specialized types retain get_indexer.
            try:
                position = index.category_keys.get_loc(members[0])
            except KeyError:
                return xp.zeros(0, dtype=index.keys_sorted.dtype)
            return xp.asarray([position], dtype=index.keys_sorted.dtype)
        if index.engine == Engine.CUDF:
            if kinds == {"int"} and any(int(v) < 0 for v in members if isinstance(v, Integral)) and any(
                int(v) > np.iinfo(np.int64).max for v in members if isinstance(v, Integral)
            ):
                return None

            import cudf
            values = cudf.Index(members)
        else:
            values = pd.Index(members, dtype=object)
        codes = xp.asarray(index.category_keys.get_indexer(values))
        return sorted_unique(xp, codes[codes > -1])
    if index.string_keys is not None:
        if not all(isinstance(value, str) for value in members):
            return None
        if index.engine in POLARS_ENGINES and not string_literals_are_utf8(predicate):
            return None
        return _string_query_codes(
            index, index.string_keys, [value for value in members if isinstance(value, str)], xp,
        )
    if index.keys_sorted.dtype.kind == "b":
        if not all(isinstance(value, bool) for value in members):
            return None
        return xp.asarray(sorted(set(members)), dtype=index.keys_sorted.dtype)
    if index.keys_sorted.dtype.kind == "f":
        return _float_query_values(index, members, xp)
    if not all(isinstance(value, Integral) and not isinstance(value, bool) for value in members):
        return None
    bounds = np.iinfo(index.keys_sorted.dtype)
    admitted = [int(value) for value in members if isinstance(value, Integral) and bounds.min <= int(value) <= bounds.max]
    if index.engine == Engine.CUDF and len(admitted) <= 1024:
        return xp.asarray(sorted(set(admitted)), dtype=index.keys_sorted.dtype)
    values = xp.asarray(admitted, dtype=index.keys_sorted.dtype)
    return values if int(values.shape[0]) <= 1 else sorted_unique(xp, values)
