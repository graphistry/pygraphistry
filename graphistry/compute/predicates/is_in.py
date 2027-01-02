from typing import Any, Dict, List, Union
from datetime import date, datetime, time
import numpy as np
import pandas as pd

from graphistry.Engine import is_cudf_series
from graphistry.compute.typing import SeriesT
from graphistry.models.gfql.coercions.temporal import to_native
from graphistry.models.gfql.types.guards import is_any_temporal, is_basic_scalar
from graphistry.models.gfql.types.predicates import IsInElementInput
from graphistry.models.gfql.types.temporal import DateTimeWire, DateWire, TemporalWire, TimeWire
from graphistry.utils.json import JSONVal, assert_json_serializable
from .ASTPredicate import ASTPredicate
from .types import NormalizedIsInElement, NormalizedNumeric, NormalizedScalar


def integer_column_isin_options(
    s: SeriesT, options: List['NormalizedIsInElement']
) -> List['NormalizedIsInElement']:
    """Keep options from changing the dtype a pandas or cuDF integer column is compared in.

    pandas and cuDF compare a mixed int/float list in float64, which merges
    integers above 2**53. A float equals an integer only when it is integral,
    so those become exact ints and the rest (fractions, NaN, inf) drop. An integer
    outside the column's range matches nothing, but it makes pandas compare the whole
    list in another dtype and cuDF raise OverflowError, so it drops too.
    """
    if not (
        (isinstance(s, pd.Series) or is_cudf_series(s))
        and pd.api.types.is_integer_dtype(s.dtype)
        and str(s.dtype) != "category"  # pandas reads a cuDF category of ints as an integer dtype
        and not isinstance(s.dtype, pd.SparseDtype)
    ):
        return options
    dtype = s.dtype
    # Int64 and int64[pyarrow] name their numpy dtype in numpy_dtype
    bounds = np.iinfo(dtype if isinstance(dtype, np.dtype) else dtype.numpy_dtype)
    # cuDF and Arrow-backed pandas read a list of Python ints as int64, so uint64 columns need uint64 scalars
    as_uint64 = (is_cudf_series(s) or isinstance(dtype, pd.ArrowDtype)) and bounds.max > np.iinfo(np.int64).max
    ints = [opt for opt in options if type(opt) is int]
    if not as_uint64 and ints and len(ints) == len(options) and bounds.min <= min(ints) and max(ints) <= bounds.max:
        return options
    if not as_uint64 and not any(
        isinstance(opt, (float, np.floating, np.integer))
        or (isinstance(opt, int) and not bounds.min <= opt <= bounds.max)
        for opt in options
    ):
        return options
    exact: List['NormalizedIsInElement'] = []
    for opt in options:
        if isinstance(opt, bool):
            exact.append(np.uint64(opt) if as_uint64 else opt)
        elif isinstance(opt, (int, np.integer)):
            # A numpy integer of another signedness would move the comparison to float64; compare by value.
            value = int(opt)
            if bounds.min <= value <= bounds.max:
                exact.append(np.uint64(value) if as_uint64 else value)
        elif not isinstance(opt, (float, np.floating)):
            exact.append(opt)
        elif np.isfinite(opt) and float(opt).is_integer() and bounds.min <= int(opt) <= bounds.max:
            exact.append(np.uint64(int(opt)) if as_uint64 else int(opt))
    return exact


class IsIn(ASTPredicate):
    def __init__(self, options: List[IsInElementInput]) -> None:
        self.options = self._normalize_options(options)

    def _normalize_options(
        self, options: List[IsInElementInput]
    ) -> List['NormalizedIsInElement']:
        """Normalize options list to handle temporal values"""
        normalized = []
        has_temporal = False
        has_numeric = False

        for val in options:
            norm_val = self._normalize_value(val)
            normalized.append(norm_val)

            # Track types for validation
            if isinstance(norm_val, (pd.Timestamp, date, time)):
                has_temporal = True
            elif isinstance(norm_val, (int, float, np.number)):
                has_numeric = True

        # Validate no mixing of temporal and numeric types
        if has_temporal and has_numeric:
            raise ValueError(
                "Cannot mix temporal and numeric values in is_in. "
                "Found both temporal and numeric values."
            )

        return normalized

    def _normalize_value(
        self, val: IsInElementInput
    ) -> 'NormalizedIsInElement':
        """Convert various input types to internal representation"""
        # IsIn predicate needs:
        # - Basic scalars (including strings) as-is
        # - Temporals as native/pandas types (for .isin() method)
        # - Everything else passes through
        if is_basic_scalar(val):
            return val
        elif is_any_temporal(val):
            return to_native(val)
        else:
            # At this point, val should only be wire format dicts that aren't temporal
            # Since is_any_temporal catches TemporalValue, we can safely cast
            return val

    def __call__(self, s: SeriesT) -> SeriesT:
        # Check if we have any temporal values in options
        has_temporal = any(
            isinstance(opt, (pd.Timestamp, date, time))
            for opt in self.options
        )

        if has_temporal and hasattr(s, 'dt'):
            # For datetime series with time-only values in options,
            # we need special handling
            time_opts = [opt for opt in self.options if isinstance(opt, time)]
            other_opts = [
                opt for opt in self.options if not isinstance(opt, time)
            ]

            if time_opts:
                time_matches = s.dt.time.isin(time_opts)
                if other_opts:
                    # Also check other values
                    other_matches = s.isin(other_opts)
                    return time_matches | other_matches
                else:
                    return time_matches

        return s.isin(integer_column_isin_options(s, self.options))

    def _validate_fields(self) -> None:
        """Validate predicate fields."""
        from graphistry.compute.exceptions import ErrorCode, GFQLTypeError
        
        if not isinstance(self.options, list):
            raise GFQLTypeError(
                ErrorCode.E201,
                "options must be a list",
                field="options",
                value=type(self.options).__name__
            )
        
        # Check normalized options are JSON serializable
        # (temporal values are converted to pandas types which are serializable)
        try:
            # Create a test list with JSON-compatible versions
            json_test: List[Any] = []
            for opt in self.options:
                if isinstance(opt, pd.Timestamp):
                    json_test.append(opt.isoformat())
                elif isinstance(opt, (date, time)):
                    json_test.append(str(opt))
                elif isinstance(opt, dict):
                    # Handle wire format temporal types
                    json_test.append(opt)
                else:
                    # Handle numeric, string, None types
                    json_test.append(opt)
            assert_json_serializable(json_test)
        except Exception as e:
            raise GFQLTypeError(
                ErrorCode.E201,
                f"Options not JSON serializable: {e}",
                field="options",
                value=str(self.options)
            )

    def to_json(self, validate=True) -> dict:
        """Override to handle temporal values in options"""
        if validate:
            self.validate()

        # Convert temporal values back to tagged dicts
        json_options: List[Any] = []
        for opt in self.options:
            if isinstance(opt, pd.Timestamp):
                # Convert back to tagged dict
                datetime_wire: DateTimeWire = {
                    "type": "datetime",
                    "value": opt.isoformat(),
                    "timezone": str(opt.tz) if opt.tz else "UTC"
                }
                json_options.append(datetime_wire)
            elif isinstance(opt, date) and not isinstance(opt, datetime):
                date_wire: DateWire = {
                    "type": "date",
                    "value": opt.isoformat()
                }
                json_options.append(date_wire)
            elif isinstance(opt, time):
                time_wire: TimeWire = {
                    "type": "time",
                    "value": opt.isoformat()
                }
                json_options.append(time_wire)
            else:
                json_options.append(opt)

        return {
            'type': self.__class__.__name__,
            'options': json_options
        }


def is_in(options: List[IsInElementInput]) -> IsIn:
    return IsIn(options)


class IsNotIn(ASTPredicate):
    """Value is not in the list, with nulls as in Cypher ``NOT x IN list``.

    A null cell never matches, and a null in the list matches nothing: every comparison with it is
    unknown. An empty list matches every row, null included.

    Not a subclass of IsIn: engines take any IsIn as the list of values to keep.
    """

    def __init__(self, options: List[IsInElementInput]) -> None:
        self.is_in = IsIn(options)
        self.options = self.is_in.options

    @property
    def has_null_option(self) -> bool:
        return any(opt is None or opt is pd.NaT for opt in self.options)

    def __call__(self, s: SeriesT) -> SeriesT:
        mask = ~self.is_in(s)
        if not self.options:
            return mask
        return mask & s.notna() & (not self.has_null_option)

    def _validate_fields(self) -> None:
        self.is_in._validate_fields()

    def to_json(self, validate: bool = True) -> Dict[str, JSONVal]:
        return {**self.is_in.to_json(validate), 'type': self.__class__.__name__}


def is_not_in(options: List[IsInElementInput]) -> IsNotIn:
    """Keep values that are not in the list, e.g. ``n({"type": is_not_in(["bot", "spam"])})``."""
    return IsNotIn(options)
