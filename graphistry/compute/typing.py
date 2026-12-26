import datetime
import numpy as np
import pandas as pd
from typing import Any, Dict, Iterator, Mapping, Optional, Protocol, TYPE_CHECKING, Tuple, SupportsInt, Type, TypeVar, Union, runtime_checkable

if TYPE_CHECKING:
    import pyarrow as pa

NodeId = Union[int, float, str, bool, bytes, datetime.date, np.generic]

# TODO stubs for Union[cudf.DataFrame, dask.DataFrame, ..] at checking time
if TYPE_CHECKING:
    DataFrameT = pd.DataFrame
    SeriesT = pd.Series
    IndexT = pd.Index
    DomainT = Union[pd.Index, pd.Series]
else:
    DataFrameT = Any
    SeriesT = Any
    IndexT = Any
    DomainT = Any

# --- polars vocabulary -------------------------------------------------------------
#
# ``DataFrameT`` is *deliberately* pinned to ``pd.DataFrame`` at checking time (widening it to
# a cross-engine union fans out across every one of the ~325 checked modules). So a helper that
# is UNCONDITIONALLY polars -- not an engine dispatcher, a polars-only kernel -- must not be
# annotated ``DataFrameT``: it should say polars, and these are the names for that.
#
# TYPE_CHECKING-only (no runtime symbol) because polars is an OPTIONAL dependency: importing it
# at module scope would make every importer of this module require polars. This is the shape
# already proven in ``compute/gfql/lazy/engine/polars/dtypes.py``, which now re-exports from
# here so there is one definition. Consumers import these under their own ``if TYPE_CHECKING:``
# and write the annotation as a string (or rely on ``from __future__ import annotations``).
if TYPE_CHECKING:
    import polars as pl

    #: Either polars frame flavour. Use for a parameter that accepts eager *or* lazy.
    PolarsFrame = Union["pl.DataFrame", "pl.LazyFrame"]
    #: A polars dtype as either an instance or the bare class.
    PolarsDType = Union["pl.DataType", Type["pl.DataType"]]

    #: Eager-in -> eager-out / lazy-in -> lazy-out. CONSTRAINED (not bound) on purpose: a
    #: ``PolarsFrame`` return would lose the flavour and type-error at every call site that
    #: goes on to use an eager-only method.
    PolarsT = TypeVar("PolarsT", "pl.DataFrame", "pl.LazyFrame")

    #: A polars Series -- the polars counterpart of ``SeriesT``.
    PolarsSeriesT = pl.Series


@runtime_checkable
class ArrowConvertibleSeries(Protocol):
    """Engine series that can expose Arrow data, whether or not it converts to NumPy."""

    def to_arrow(self) -> Union["pa.Array", "pa.ChunkedArray"]: ...

# Engine-polymorphic column dtype: numpy dtype / pandas ExtensionDtype / polars DataType.
# Honestly Any -- the concrete type is engine-dependent and only ever passed to dtype-inspection
# helpers that accept Any and fail closed.
DType = Any
NodeDtypes = Mapping[str, DType]

# Honestly Any: the admissible literals are open and every consumer dispatches on the runtime type.
FilterValue = Any
FilterDict = Dict[str, FilterValue]

# Scalar equality filters accepted by the seeded specialization admission gate.
ScalarFilterValue = Union[int, float, str, bool]
ScalarFilterDict = Dict[str, ScalarFilterValue]

# Seed filter for the native lanes: scalars plus a membership tuple of ids on the node-id key.
SeedFilterValue = Union[ScalarFilterValue, Tuple[int, ...]]
SeedFilterDict = Dict[str, SeedFilterValue]

# Type variable for return type preservation in predicates
T = TypeVar('T')

class ArrayLike(Protocol):
    """Small numpy/cupy-like 1-D array surface used by compute kernels."""

    shape: Tuple[int, ...]
    dtype: Any
    nbytes: int

    def __iter__(self) -> Iterator[SupportsInt]:
        ...

    def __getitem__(self, key: Any) -> "ArrayLike":
        ...

    def min(self) -> SupportsInt:
        ...

    def max(self) -> SupportsInt:
        ...

    def __setitem__(self, key: Any, value: Any) -> None:
        ...

    def __ne__(self, other: Any) -> "ArrayLike":  # type: ignore[override]
        ...

    def __eq__(self, other: Any) -> "ArrayLike":  # type: ignore[override]
        ...

    def __lt__(self, other: Any) -> "ArrayLike":
        ...

    def __gt__(self, other: Any) -> "ArrayLike":
        ...

    def __invert__(self) -> "ArrayLike":
        ...

    def __and__(self, other: Any) -> "ArrayLike":
        ...

    def __rand__(self, other: Any) -> "ArrayLike":
        ...

    def __add__(self, other: Any) -> "ArrayLike":
        ...

    def __radd__(self, other: Any) -> "ArrayLike":
        ...

    def __mul__(self, other: Any) -> "ArrayLike":  # hygiene-ok: explicit-any -- ufunc accepts array|scalar operands (numpy/cupy)
        ...

    def __mod__(self, other: Any) -> "ArrayLike":  # hygiene-ok: explicit-any -- ufunc accepts array|scalar operands (numpy/cupy)
        ...

    def __sub__(self, other: Any) -> "ArrayLike":
        ...

    def __rsub__(self, other: Any) -> "ArrayLike":
        ...

    def astype(self, dtype: DType, *, copy: bool = True) -> "ArrayLike":
        ...

    def view(self, dtype: Any) -> "ArrayLike":  # hygiene-ok: explicit-any -- numpy/cupy dtype, as in astype
        ...

    def all(self) -> Any:  # hygiene-ok: explicit-any -- numpy returns np.bool_, cupy a 0-d device array
        ...

    def any(self) -> Any:  # hygiene-ok: explicit-any -- numpy returns np.bool_, cupy a 0-d device array
        ...

    def copy(self) -> "ArrayLike":
        ...

    def sum(self) -> Any:
        ...


class ArrayNamespace(Protocol):
    """Small numpy/cupy namespace surface used by compute kernels."""

    int64: Any

    int16: Any  # hygiene-ok: explicit-any -- numpy/cupy dtype objects, same shape as int64 above
    int8: Any  # hygiene-ok: explicit-any -- numpy/cupy dtype objects, same shape as int64 above
    int32: Any  # hygiene-ok: explicit-any -- numpy/cupy dtype objects, same shape as int64 above
    uint64: Any  # hygiene-ok: explicit-any -- numpy/cupy dtype objects, same shape as int64 above

    def equal(self, a: Any, b: Any, out: "Optional[ArrayLike]" = None) -> ArrayLike:  # hygiene-ok: explicit-any -- ufunc accepts array|scalar operands (numpy/cupy)
        ...

    def logical_or(self, a: ArrayLike, b: ArrayLike,
                   out: "Optional[ArrayLike]" = None) -> ArrayLike:
        ...

    def logical_and(self, a: ArrayLike, b: ArrayLike,
                    out: "Optional[ArrayLike]" = None) -> ArrayLike:
        ...

    def take(self, a: ArrayLike, indices: ArrayLike,
             out: "Optional[ArrayLike]" = None) -> ArrayLike:
        ...

    def dot(self, a: ArrayLike, b: ArrayLike) -> SupportsInt:
        ...

    def zeros(self, shape: Any, dtype: Any = ...) -> ArrayLike:
        ...

    def ones(self, shape: Any, dtype: Any = ...) -> ArrayLike:
        ...

    def empty(self, shape: Any, dtype: Any = ...) -> ArrayLike:  # hygiene-ok: explicit-any -- numpy/cupy shape+dtype args, same shape as zeros/ones above
        ...

    def full(self, shape: Any, fill_value: Any, dtype: Any = ...) -> ArrayLike:  # hygiene-ok: explicit-any -- numpy/cupy shape+dtype
        ...

    def subtract(self, a: Any, b: Any, out: "Optional[ArrayLike]" = None) -> ArrayLike:  # hygiene-ok: explicit-any -- ufunc accepts array|scalar operands (numpy/cupy)
        ...

    def argsort(self, a: ArrayLike) -> ArrayLike:
        ...

    def bincount(self, a: ArrayLike, weights: "Optional[ArrayLike]" = None, minlength: int = 0) -> ArrayLike:
        ...

    def nonzero(self, a: ArrayLike) -> Tuple[ArrayLike, ...]:
        ...

    def count_nonzero(self, a: ArrayLike) -> SupportsInt:
        ...

    def concatenate(self, arrays: Any) -> ArrayLike:
        ...

    def asarray(self, a: Any, dtype: Any = ...) -> ArrayLike:
        ...

    def cumsum(self, a: ArrayLike) -> ArrayLike:
        ...

    def arange(self, *args: Any, **kwargs: Any) -> ArrayLike:
        ...

    def searchsorted(self, a: ArrayLike, v: ArrayLike, side: str = ...) -> ArrayLike:
        ...

    def minimum(self, a: Any, b: Any) -> ArrayLike:  # hygiene-ok: explicit-any -- ufunc accepts array|scalar operands (numpy/cupy)
        ...

    def repeat(self, a: ArrayLike, repeats: Any) -> ArrayLike:  # hygiene-ok: explicit-any -- int or int array repeats (numpy/cupy)
        ...

    def lexsort(self, keys: Any) -> ArrayLike:  # hygiene-ok: explicit-any -- sequence of key arrays (numpy/cupy)
        ...

    def where(self, condition: ArrayLike, x: Any, y: Any) -> ArrayLike:
        ...

    def sort(self, a: ArrayLike) -> ArrayLike:
        ...

    def unique(self, a: ArrayLike) -> ArrayLike:
        ...

    def isin(self, element: ArrayLike, test_elements: ArrayLike) -> ArrayLike:
        ...

    def isnan(self, a: ArrayLike) -> ArrayLike:
        ...

    def promote_types(self, type1: Any, type2: Any) -> Any:
        ...
