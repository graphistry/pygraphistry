"""Vectorized row ORDER BY helpers for GFQL row-pipeline execution."""

from __future__ import annotations

import ast
import math
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

import pandas as pd
from graphistry.compute.gfql.merge import gfql_merge_preserve_integer_payloads
from graphistry.Engine import Engine, s_cons
from graphistry.compute.typing import SeriesT

from graphistry.compute.gfql.series_str_compat import (
    is_non_textual_scalar_dtype,
    series_sequence_len,
    series_str_extract,
    series_str_fullmatch,
    series_str_match,
)
from graphistry.compute.gfql.temporal.constructors import (
    DATETIME_CALL_TEXT_RE,
    DATE_CALL_TEXT_RE,
    LOCALDATETIME_CALL_TEXT_RE,
    LOCALTIME_CALL_TEXT_RE,
    TIME_CALL_TEXT_RE,
)


_GFQL_LIST_NUMERIC_TEXT_RE = re.compile(r"^[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?$")
_GFQL_LIST_TEXT_RE = re.compile(r"^(?:\[.*\]|\(.*\))$")
_GFQL_TIME_TEXT_RE = re.compile(
    r"^(?P<h>\d{2}):(?P<m>\d{2})"
    r"(?::(?P<s>\d{2})(?:\.(?P<f>\d{1,9}))?)?"
    r"(?:(?P<z>Z)|(?P<off_sign>[+-])(?P<off_h>\d{2}):(?P<off_m>\d{2}))?$"
)
_GFQL_DATE_TEXT_RE = re.compile(r"^(?P<y>[+-]?\d{4,9})-(?P<mo>\d{2})-(?P<d>\d{2})$")
_GFQL_DATETIME_TEXT_RE = re.compile(
    r"^(?P<y>[+-]?\d{4,9})-(?P<mo>\d{2})-(?P<d>\d{2})T"
    r"(?P<h>\d{2}):(?P<m>\d{2})"
    r"(?::(?P<s>\d{2})(?:\.(?P<f>\d{1,9}))?)?"
    r"(?:(?P<z>Z)|(?P<off_sign>[+-])(?P<off_h>\d{2}):(?P<off_m>\d{2}))?$"
)

NullMaskFn = Callable[[Any, Any], Any]
BroadcastScalarFn = Callable[[Any, Any], Any]
FreshColNameFn = Callable[[Any, str], str]


def is_null_scalar(value: Any) -> bool:
    if value is None:
        return True
    try:
        marker = pd.isna(value)
    except Exception:
        return False
    return bool(marker) if isinstance(marker, bool) else False


def validate_order_series_vector_safe(series: Any, expr: str) -> None:
    dtype_txt = str(getattr(series, "dtype", "")).lower()
    if dtype_txt != "object" and dtype_txt != "string":
        return
    if not hasattr(series, "isna") or not hasattr(series, "astype"):
        return
    null_mask = series.isna()
    non_null = ~null_mask
    if hasattr(non_null, "any") and not bool(non_null.any()):
        return
    text = series.astype(str)
    if not hasattr(text, "str"):
        return
    actual_string = _actual_string_mask(series, text, null_mask)
    list_shape_string_match = series_str_match(text.str.strip(), _GFQL_LIST_TEXT_RE.pattern, na=False)
    bool_mask = (~null_mask) & (~actual_string) & text.isin(["True", "False"])
    number_mask = (~null_mask) & (~actual_string) & series_str_fullmatch(text, _GFQL_LIST_NUMERIC_TEXT_RE.pattern, na=False)
    datetime_mask = (~null_mask) & (~actual_string) & (
        series_str_fullmatch(text, _GFQL_DATE_TEXT_RE.pattern, na=False)
        | series_str_fullmatch(text, _GFQL_DATETIME_TEXT_RE.pattern, na=False)
        | series_str_fullmatch(text, _GFQL_TIME_TEXT_RE.pattern, na=False)
    )
    list_shape_string_mask = (~null_mask) & actual_string & list_shape_string_match
    plain_string_mask = (~null_mask) & actual_string & ~list_shape_string_match
    classified_mask = null_mask | bool_mask | number_mask | datetime_mask | list_shape_string_mask | plain_string_mask
    families = set()
    if hasattr(bool_mask, "any") and bool(bool_mask.any()):
        families.add("bool")
    if hasattr(number_mask, "any") and bool(number_mask.any()):
        families.add("number")
    if hasattr(datetime_mask, "any") and bool(datetime_mask.any()):
        families.add("datetime")
    if hasattr(plain_string_mask, "any") and bool(plain_string_mask.any()):
        families.add("str")
    if hasattr(list_shape_string_mask, "any") and bool(list_shape_string_mask.any()):
        families.add("list_string")
    unsupported_mask = ~classified_mask
    if hasattr(unsupported_mask, "any") and bool(unsupported_mask.any()):
        families.add("unsupported")
    if len(families) == 0:
        return
    if "unsupported" in families or len(families) > 1:
        fams = ", ".join(sorted(families))
        raise ValueError(
            "unsupported order_by expression for vectorized execution; "
            f"mixed/dynamic value families ({fams}) in {expr!r}"
        )


def _actual_string_mask(series: Any, text: Any, null_mask: Any) -> Any:
    try:
        mask = series == text
    except Exception:
        return null_mask & False
    if hasattr(mask, "where"):
        return mask.where(~null_mask, False)
    return mask


def _is_non_listable_dtype(series: Any) -> bool:
    """True for numeric/bool/complex columns, which can never hold list values or
    list-syntax *text*. Lets list/temporal detection skip the spurious
    ``astype(str)`` + regex scan on these columns (byte-identical — the scan
    returns False/None for them anyway). Mirrors the #1650/#1651 dtype gate."""
    return is_non_textual_scalar_dtype(getattr(series, "dtype", None))


def order_detect_list_series(series: Any) -> bool:
    if not hasattr(series, "isna") or not hasattr(series, "astype"):
        return False
    if _is_non_listable_dtype(series):
        return False
    null_mask = series.isna()
    non_null = ~null_mask
    if hasattr(non_null, "any") and not bool(non_null.any()):
        return False
    text = series.astype(str)
    if not hasattr(text, "str"):
        return False
    actual_string = _actual_string_mask(series, text, null_mask)
    list_like = series_str_match(text.str.strip(), _GFQL_LIST_TEXT_RE.pattern, na=False)
    valid = (~null_mask) & (~actual_string) & list_like
    if hasattr(valid, "where"):
        return bool(valid.where(~null_mask, True).all())
    return False


def order_detect_stringified_list_series(series: Any) -> bool:
    """Return True when every non-null entry is a string matching ``[...]`` syntax.

    Complements ``order_detect_list_series`` (which only matches Python-list values).
    Lets ``ORDER BY <col>`` apply Cypher list-orderability semantics when the
    underlying dataframe stores list properties as strings (a common shape when
    data round-trips through CSV / Arrow string columns).
    """
    if not hasattr(series, "isna") or not hasattr(series, "astype"):
        return False
    if _is_non_listable_dtype(series):
        return False
    null_mask = series.isna()
    non_null = ~null_mask
    if hasattr(non_null, "any") and not bool(non_null.any()):
        return False
    text = series.astype(str)
    if not hasattr(text, "str"):
        return False
    actual_string = _actual_string_mask(series, text, null_mask)
    list_like = series_str_match(text.str.strip(), _GFQL_LIST_TEXT_RE.pattern, na=False)
    valid = (~null_mask) & actual_string & list_like
    if not (hasattr(valid, "where") and bool(valid.where(~null_mask, True).all())):
        return False
    return bool(((~null_mask) & actual_string).any())


def _is_cudf_series(series: Any) -> bool:
    return hasattr(series, "__class__") and series.__class__.__module__.startswith("cudf")


def parse_stringified_list_series(series: Any) -> Optional[SeriesT]:
    """Parse a stringified-list column into a Python-list column via ``ast.literal_eval``.

    Returns a parsed list-typed series (cudf when input is cudf, otherwise pandas)
    with original list/tuple values passed through, or ``None`` if any non-null
    entry fails to parse to a list/tuple.

    Caller contract: when assigning into a cuDF table, prefer coercing any
    pandas-series fallback back to a cuDF series first; only host-bridge as a
    defensive fallback if that coercion fails.
    """
    source_values: List[Any]
    if hasattr(series, "to_arrow"):
        source_values = series.to_arrow().to_pylist()
    elif hasattr(series, "to_pandas"):
        source_values = series.to_pandas().tolist()
    elif hasattr(series, "tolist"):
        source_values = series.tolist()
    else:
        source_values = list(series)

    parsed: List[Any] = []
    for value in source_values:
        if is_null_scalar(value):
            parsed.append(None)
            continue
        if isinstance(value, (list, tuple)):
            parsed.append(list(value))
            continue
        if isinstance(value, str):
            try:
                literal = ast.literal_eval(value)
            except (SyntaxError, ValueError):
                return None
            if isinstance(literal, (list, tuple)):
                parsed.append(list(literal))
                continue
        return None
    out_index = getattr(series, "index", None)
    if _is_cudf_series(series):
        return s_cons(Engine.CUDF)(parsed, index=out_index)
    if out_index is not None and hasattr(out_index, "to_pandas"):
        try:
            out_index = out_index.to_pandas()
        except (AttributeError, TypeError, ValueError):
            out_index = None
    return s_cons(Engine.PANDAS)(parsed, index=out_index, dtype="object")


_GFQL_TEMPORAL_SNIFF_SAMPLE = 16
_GFQL_TEMPORAL_TEXT_MODES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("date", (_GFQL_DATE_TEXT_RE.pattern,)),
    ("datetime", (_GFQL_DATETIME_TEXT_RE.pattern,)),
    ("time", (_GFQL_TIME_TEXT_RE.pattern,)),
    ("date_constructor", (DATE_CALL_TEXT_RE.pattern,)),
    ("datetime_constructor", (LOCALDATETIME_CALL_TEXT_RE.pattern, DATETIME_CALL_TEXT_RE.pattern)),
    ("time_constructor", (LOCALTIME_CALL_TEXT_RE.pattern, TIME_CALL_TEXT_RE.pattern)),
)


def order_detect_temporal_mode(series: Any) -> Optional[str]:
    if not hasattr(series, "dropna"):
        return None
    # Temporal values are text (Cypher date/time literals/constructors); numeric/bool/
    # complex can't match those regexes, so skip the astype(str)+scan for them (#1650).
    if is_non_textual_scalar_dtype(getattr(series, "dtype", None)):
        return None
    non_null = series.dropna()
    if len(non_null) == 0 or not hasattr(non_null, "astype"):
        return None
    # Rendering is the cost, so the sample is rendered on its own: each mode is an all-rows conjunction.
    sample_rows = non_null.head(_GFQL_TEMPORAL_SNIFF_SAMPLE) if hasattr(non_null, "head") else non_null
    sample = sample_rows.astype(str)
    if not hasattr(sample, "str"):
        return None

    def _all_match(values: SeriesT, patterns: Tuple[str, ...]) -> bool:
        hits = series_str_fullmatch(values, patterns[0], na=False)
        for pattern in patterns[1:]:
            hits = hits | series_str_fullmatch(values, pattern, na=False)
        return bool(hits.all())

    candidates = [(mode, patterns) for mode, patterns in _GFQL_TEMPORAL_TEXT_MODES if _all_match(sample, patterns)]
    if not candidates:
        return None
    text = non_null.astype(str)
    for mode, patterns in candidates:
        if _all_match(text, patterns):
            return mode
    return None


def order_detect_native_temporal_mode(series: Any) -> Optional[str]:  # hygiene-ok: explicit-any -- pandas/cuDF series probe, module-wide idiom
    """Temporal mode for a series whose *dtype* is already temporal (pandas/cuDF
    ``datetime64``, tz-naive or tz-aware).

    ``order_detect_temporal_mode`` only recognises temporals stored as TEXT, so a
    real datetime column used to skip the temporal comparison path entirely and fall
    through to a ``datetime64``-vs-``str`` compare. Kept separate from
    the text detector so ORDER BY keeps its existing native-dtype sort path.
    """
    dtype = getattr(series, "dtype", None)
    if dtype is None or not hasattr(series, "astype"):
        return None
    # Arrow dates also report kind 'M', but compare as calendar dates, not instants.
    if str(dtype).startswith(("date32[", "date64[")):
        return "date"
    # pandas datetime64[ns] and DatetimeTZDtype both report kind 'M'; so does cuDF.
    if getattr(dtype, "kind", None) == "M":
        return "datetime_native"
    return None


# Rebases native epoch keys onto the text path's civil-calendar Julian day scale.
_GFQL_JULIAN_DAY_AT_EPOCH = 2_440_588


_GFQL_DATETIME_UNIT_NANOSECONDS = {"s": 1_000_000_000, "ms": 1_000_000, "us": 1_000, "ns": 1}
_GFQL_DATETIME_UNIT_RE = re.compile(r"datetime64\[(?P<unit>[a-zA-Z]+)")


def _native_temporal_unit_nanoseconds(dtype: Any) -> int:  # hygiene-ok: explicit-any -- pandas/cuDF dtype probe, module-wide idiom
    """Nanoseconds per stored tick of a native datetime dtype.

    ``astype('int64')`` on a datetime column yields the raw ticks in the dtype's OWN
    resolution, which is not always nanoseconds: pandas 3 dropped the datetime64[ns]
    coercion, so ``pd.to_datetime([...])`` now returns datetime64[us] where pandas 2
    returned datetime64[ns]. Ask the dtype for its unit rather than assuming ns.
    """
    unit = getattr(dtype, "unit", None)  # pandas/cuDF tz-aware dtypes expose it directly
    if not isinstance(unit, str):
        match = _GFQL_DATETIME_UNIT_RE.search(str(dtype))
        unit = match.group("unit") if match is not None else None
    return _GFQL_DATETIME_UNIT_NANOSECONDS.get(unit or "", 1)


def _native_epoch_ticks(value: Any) -> Any:  # hygiene-ok: explicit-any -- pandas/cuDF datetime series in/int64 series out, module-wide idiom
    """UTC epoch ticks (in the dtype's own unit) for a native datetime series.

    Tz-aware normalises to UTC first.
    """
    if getattr(getattr(value, "dtype", None), "tz", None) is not None:
        try:
            value = value.dt.tz_convert("UTC").dt.tz_localize(None)
        except (AttributeError, TypeError, ValueError):
            pass
    return value.astype("int64")


def build_list_sort_columns(
    work_df: Any,
    sort_col: str,
    key_prefix: str,
    *,
    null_mask_fn: NullMaskFn,
    broadcast_scalar_fn: BroadcastScalarFn,
    fresh_col_name_fn: FreshColNameFn,
) -> Tuple[Any, list[str]]:
    row_col = fresh_col_name_fn(work_df.columns, f"{key_prefix}__row")
    list_col = fresh_col_name_fn(work_df.columns, f"{key_prefix}__list")
    len_col = fresh_col_name_fn(work_df.columns, f"{key_prefix}__len")
    pos_col = fresh_col_name_fn(work_df.columns, f"{key_prefix}__pos")
    tok_col = fresh_col_name_fn(work_df.columns, f"{key_prefix}__tok")

    base = work_df.assign(**{row_col: range(len(work_df)), list_col: work_df[sort_col]})[[row_col, list_col]]
    try:
        lengths = series_sequence_len(base[list_col])
    except Exception as exc:
        raise ValueError("order_by list sorting requires string/list accessor support") from exc
    base = base.assign(**{len_col: lengths})
    expanded = base[[row_col, list_col, len_col]].explode(list_col)
    if len(expanded) > 0:
        expanded = expanded.assign(**{pos_col: expanded.groupby(row_col, sort=False).cumcount()})
        keep = null_mask_fn(expanded, expanded[len_col]) | (expanded[pos_col] < expanded[len_col])
        expanded = expanded.loc[keep]

    if len(expanded) == 0:
        key_cols = [f"{key_prefix}_0"]
        key_frame = base[[row_col]].assign(**{key_cols[0]: ""})
    else:
        value = expanded[list_col]
        value_str = value.astype(str)
        null_mask = null_mask_fn(expanded, value)
        lower_str = value_str.str.lower() if hasattr(value_str, "str") else value_str
        bool_mask = (~null_mask) & lower_str.isin(["true", "false"])
        num_mask = (~null_mask) & (~bool_mask) & series_str_fullmatch(value_str, _GFQL_LIST_NUMERIC_TEXT_RE.pattern, na=False)
        str_mask = (~null_mask) & (~bool_mask) & (~num_mask)

        num_values = value_str.where(num_mask, None).astype("float64")
        num_rank = num_values.rank(method="dense")
        str_values = value_str.where(str_mask, None)
        str_rank = str_values.rank(method="dense")

        token = broadcast_scalar_fn(expanded, "9:000000000000")
        if hasattr(str_mask, "any") and bool(str_mask.any()):
            str_token = "5:" + str_rank.fillna(0).astype("int64").astype(str).str.zfill(12)
            token = token.where(~str_mask, str_token)
        if hasattr(num_mask, "any") and bool(num_mask.any()):
            num_token = "7:" + num_rank.fillna(0).astype("int64").astype(str).str.zfill(12)
            token = token.where(~num_mask, num_token)
        if hasattr(bool_mask, "any") and bool(bool_mask.any()):
            bool_token = "6:" + lower_str.where(bool_mask, "false").replace({"false": "0", "true": "1"})
            token = token.where(~bool_mask, bool_token)

        expanded = expanded.assign(**{tok_col: token})
        key_wide = expanded.pivot(index=row_col, columns=pos_col, values=tok_col).sort_index(axis=1)
        key_wide = key_wide.reset_index()
        rename_map: Dict[Any, str] = {}
        for col in key_wide.columns:
            if col == row_col:
                continue
            rename_map[col] = f"{key_prefix}_{int(col)}"
        key_wide = key_wide.rename(columns=rename_map)
        key_cols = [col for col in key_wide.columns if col != row_col]
        key_frame = gfql_merge_preserve_integer_payloads(base[[row_col]], key_wide, on=row_col, how="left", sort=False)
        for col in key_cols:
            key_frame[col] = key_frame[col].fillna("")

    merged = gfql_merge_preserve_integer_payloads(work_df.assign(**{row_col: range(len(work_df))}),
        key_frame[[row_col] + key_cols],
        on=row_col,
        how="left",
        sort=False,
    )
    merged = merged.drop(columns=[row_col])
    return merged, key_cols


def build_temporal_sort_columns(
    work_df: Any,
    sort_col: str,
    key_prefix: str,
    mode: str,
    *,
    month_shift: int = 0,
    nanosecond_shift: int = 0,
    null_mask_fn: NullMaskFn,
    fresh_col_name_fn: FreshColNameFn,
) -> Tuple[Any, list[str]]:
    value = work_df[sort_col]
    day_nanos = 86_400 * 1_000_000_000
    if mode == "datetime_native":
        # The instant is already exact, so key straight off the UTC epoch.
        if month_shift != 0:
            raise ValueError("native datetime order_by duration support currently rejects year/month offsets")
        native_null_mask = null_mask_fn(work_df, value)
        # Key in the dtype's OWN unit: assuming nanoseconds overflows int64 for [s]/[ms].
        unit_nanos = _native_temporal_unit_nanoseconds(getattr(value, "dtype", None))
        ticks_per_day = day_nanos // unit_nanos
        shift_ticks, shift_nanos_remainder = divmod(nanosecond_shift, unit_nanos)
        epoch_ticks = _native_epoch_ticks(value)
        if hasattr(epoch_ticks, "where"):
            epoch_ticks = epoch_ticks.where(~native_null_mask, 0)
        epoch_ticks = epoch_ticks + shift_ticks
        native_days = epoch_ticks // ticks_per_day
        native_day_col = fresh_col_name_fn(work_df.columns, f"{key_prefix}_day")
        native_nanos_col = fresh_col_name_fn(work_df.columns, f"{key_prefix}_ns")
        nanos_of_day = (epoch_ticks - native_days * ticks_per_day) * unit_nanos + shift_nanos_remainder
        out = work_df.assign(
            **{
                native_day_col: (native_days + _GFQL_JULIAN_DAY_AT_EPOCH).where(
                    ~native_null_mask, 9_223_372_036_854_775_000
                ),
                native_nanos_col: nanos_of_day.where(
                    ~native_null_mask, day_nanos + 1
                ),
            }
        )
        return out, [native_day_col, native_nanos_col]
    text = value.astype(str)
    null_mask = null_mask_fn(work_df, value)
    if mode == "date":
        parts = series_str_extract(text, _GFQL_DATE_TEXT_RE.pattern)
        year = parts["y"].fillna("0").astype("int64")
        month = parts["mo"].fillna("1").astype("int64")
        day = parts["d"].fillna("1").astype("int64")
        hour = minute = second = nanos = off_hours = off_minutes = None
        off_sign = None
    elif mode == "datetime":
        parts = series_str_extract(text, _GFQL_DATETIME_TEXT_RE.pattern)
        year = parts["y"].fillna("0").astype("int64")
        month = parts["mo"].fillna("1").astype("int64")
        day = parts["d"].fillna("1").astype("int64")
        hour = parts["h"].fillna("0").astype("int64")
        minute = parts["m"].fillna("0").astype("int64")
        second = parts["s"].fillna("0").replace("", "0").astype("int64")
        frac = parts["f"].fillna("").str.pad(9, side="right", fillchar="0").replace("", "0")
        nanos = frac.astype("int64")
        off_sign = parts["off_sign"].fillna("+")
        off_hours = parts["off_h"].fillna("0").replace("", "0").astype("int64")
        off_minutes = parts["off_m"].fillna("0").replace("", "0").astype("int64")
    elif mode == "time":
        parts = series_str_extract(text, _GFQL_TIME_TEXT_RE.pattern)
        year = month = day = None
        hour = parts["h"].fillna("0").astype("int64")
        minute = parts["m"].fillna("0").astype("int64")
        second = parts["s"].fillna("0").replace("", "0").astype("int64")
        frac = parts["f"].fillna("").str.pad(9, side="right", fillchar="0").replace("", "0")
        nanos = frac.astype("int64")
        off_sign = parts["off_sign"].fillna("+")
        off_hours = parts["off_h"].fillna("0").replace("", "0").astype("int64")
        off_minutes = parts["off_m"].fillna("0").replace("", "0").astype("int64")
    elif mode == "date_constructor":
        parts = series_str_extract(text, DATE_CALL_TEXT_RE.pattern)
        year = parts["year"].fillna("0").astype("int64")
        month = parts["month"].fillna("1").astype("int64")
        day = parts["day"].fillna("1").astype("int64")
        hour = minute = second = nanos = off_hours = off_minutes = None
        off_sign = None
    elif mode == "datetime_constructor":
        dt_parts = series_str_extract(text, DATETIME_CALL_TEXT_RE.pattern)
        local_parts = series_str_extract(text, LOCALDATETIME_CALL_TEXT_RE.pattern)
        use_dt = series_str_match(text, DATETIME_CALL_TEXT_RE.pattern, na=False)
        year = dt_parts["year"].where(use_dt, local_parts["year"]).fillna("0").astype("int64")
        month = dt_parts["month"].where(use_dt, local_parts["month"]).fillna("1").astype("int64")
        day = dt_parts["day"].where(use_dt, local_parts["day"]).fillna("1").astype("int64")
        hour = dt_parts["hour"].where(use_dt, local_parts["hour"]).fillna("0").astype("int64")
        minute = dt_parts["minute"].where(use_dt, local_parts["minute"]).fillna("0").astype("int64")
        second = dt_parts["second"].where(use_dt, local_parts["second"]).fillna("0").replace("", "0").astype("int64")
        frac = (
            dt_parts["nano"].where(use_dt, local_parts["nano"]).fillna("").str.pad(9, side="right", fillchar="0").replace("", "0")
        )
        nanos = frac.astype("int64")
        timezone = dt_parts["tz"].fillna("")
        off_sign = timezone.str[:1].where(use_dt, "+").replace("", "+")
        off_hours = timezone.str[1:3].where(use_dt, "0").replace("", "0").astype("int64")
        off_minutes = timezone.str[4:6].where(use_dt, "0").replace("", "0").astype("int64")
    else:
        time_parts = series_str_extract(text, TIME_CALL_TEXT_RE.pattern)
        local_parts = series_str_extract(text, LOCALTIME_CALL_TEXT_RE.pattern)
        use_tz = series_str_match(text, TIME_CALL_TEXT_RE.pattern, na=False)
        year = month = day = None
        hour = time_parts["hour"].where(use_tz, local_parts["hour"]).fillna("0").astype("int64")
        minute = time_parts["minute"].where(use_tz, local_parts["minute"]).fillna("0").astype("int64")
        second = time_parts["second"].where(use_tz, local_parts["second"]).fillna("0").replace("", "0").astype("int64")
        frac = (
            time_parts["nano"].where(use_tz, local_parts["nano"]).fillna("").str.pad(9, side="right", fillchar="0").replace("", "0")
        )
        nanos = frac.astype("int64")
        timezone = time_parts["tz"].fillna("")
        off_sign = timezone.str[:1].where(use_tz, "+").replace("", "+")
        off_hours = timezone.str[1:3].where(use_tz, "0").replace("", "0").astype("int64")
        off_minutes = timezone.str[4:6].where(use_tz, "0").replace("", "0").astype("int64")

    if mode in {"date", "date_constructor"}:
        time_nanos = month.astype("int64") * 0
        if nanosecond_shift % day_nanos != 0:
            raise ValueError("date order_by duration support currently requires whole-day offsets")
        day_time_shift = nanosecond_shift // day_nanos
    else:
        if (  # pragma: no cover - every non-date mode parses time fields
            hour is None
            or minute is None
            or second is None
            or nanos is None
            or off_sign is None
            or off_hours is None
            or off_minutes is None
        ):
            raise RuntimeError(f'temporal sort mode {mode!r} must parse time fields')
        sign_mult = off_sign.eq("-").astype("int64")
        sign_mult = sign_mult.where(sign_mult == 0, -1)
        sign_mult = sign_mult.where(sign_mult != 0, 1)
        offset_total_minutes = sign_mult * (off_hours * 60 + off_minutes)
        time_nanos = (
            (hour * 3600 + minute * 60 + second) * 1_000_000_000
            + nanos
            - offset_total_minutes * 60 * 1_000_000_000
        )
        if nanosecond_shift != 0:
            time_nanos = time_nanos + nanosecond_shift
        day_time_shift = 0

    if mode in {"time", "time_constructor"}:
        if month_shift != 0:
            raise ValueError("time order_by duration support currently rejects year/month offsets")
        key_col = fresh_col_name_fn(work_df.columns, f"{key_prefix}_time_ns")
        normalized_time_nanos = ((time_nanos % day_nanos) + day_nanos) % day_nanos
        out = work_df.assign(**{key_col: normalized_time_nanos.where(~null_mask, 9_223_372_036_854_775_000)})
        return out, [key_col]

    if year is None or month is None or day is None:
        raise RuntimeError(f'temporal sort mode {mode!r} must parse date fields')
    if month_shift != 0:
        total_months = year * 12 + (month - 1) + month_shift
        year = total_months // 12
        month = (total_months % 12) + 1
        leap = ((year % 4 == 0) & ((year % 100 != 0) | (year % 400 == 0))).astype("int64")
        max_day = month * 0 + 31
        max_day = max_day.where(~month.isin([4, 6, 9, 11]), 30)
        max_day = max_day.where(month != 2, 28 + leap)
        day = day.where(day <= max_day, max_day)
    a = (14 - month) // 12
    y2 = year + 4800 - a
    m2 = month + 12 * a - 3
    julian_day = day + ((153 * m2 + 2) // 5) + (365 * y2) + (y2 // 4) - (y2 // 100) + (y2 // 400) - 32045
    if mode in {"date", "date_constructor"}:
        day_adjust = day_time_shift
        nanos_of_day = month * 0
    else:
        day_adjust = (time_nanos // day_nanos) + day_time_shift
        nanos_of_day = time_nanos - ((time_nanos // day_nanos) * day_nanos)
    day_key = julian_day + day_adjust
    day_col = fresh_col_name_fn(work_df.columns, f"{key_prefix}_day")
    nanos_col = fresh_col_name_fn(work_df.columns, f"{key_prefix}_ns")
    out = work_df.assign(
        **{
            day_col: day_key.where(~null_mask, 9_223_372_036_854_775_000),
            nanos_col: nanos_of_day.where(~null_mask, day_nanos + 1),
        }
    )
    return out, [day_col, nanos_col]
