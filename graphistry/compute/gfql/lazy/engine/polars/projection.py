"""Native polars cypher result projection (Phase 2).

Lives in ``gfql.lazy.engine.polars`` (not the pandas-audited ``cypher`` package) so polars-only
rendering doesn't depress the pandas gfql coverage audit. Parity-or-NIE: no pandas bridge;
differential parity vs pandas is the release gate. The #1650 default (``structured=True``)
FLATTENS whole-entity ``RETURN n`` to ``{output}.{field}`` columns natively for ANY dtype
(float/temporal/nested just become columns, no rendering). Legacy display-string rendering
(``structured=False``) is native for int/string/bool node entities, including multi-node
binding rows (boolean ``label__*`` flags included); float/temporal/nested entity text, edge
entities, and exotic expressions raise NotImplementedError.
"""
from __future__ import annotations

import typing
from dataclasses import dataclass

from typing_extensions import Literal

from graphistry.Plottable import Plottable
from graphistry.compute.gfql.cypher.projection_columns import alias_field_sources

if typing.TYPE_CHECKING:
    import polars as pl
    from graphistry.compute.typing import DataFrameT, PolarsFrame
    from graphistry.compute.gfql.cypher.lowering import ResultProjectionPlan
    from graphistry.compute.gfql.cypher.result_postprocess import WholeRowProjectionMeta


from graphistry.Engine import is_polars_df as _is_polars_frame
from graphistry.compute.gfql.row.entity_props import (
    LABEL_FLAG_PREFIX,
    NODE_INTERNAL_COLS,
    label_flag_columns,
)


@dataclass(frozen=True)
class _AliasView:
    frame: pl.DataFrame
    columns: typing.Mapping[str, str]
    presence_column: str
    presence_source: str
    node_id_column: typing.Optional[str]


def _has_temporal_constructor_text(rows_df: pl.DataFrame, col: str) -> bool:
    """True if a String property column holds Cypher temporal-constructor text (``date({...})``,
    ``datetime({...})``, …). The TCK graph builder stores temporal properties as these strings;
    the pandas projection normalizes them to ISO ('1910-05-06') via
    _normalize_temporal_constructor_series, not yet ported — so standalone temporal-property
    projection declines (NIE) rather than leak raw constructor text. Cheap native scan. Only
    standalone property projection needs this guard: whole-entity returns flatten the same raw
    column but are re-rendered downstream via render_entity_text."""
    return _columns_have_temporal_constructor_text(rows_df, [col])


def _columns_have_temporal_constructor_text(
    rows_df: pl.DataFrame, columns: typing.Sequence[str],
) -> bool:
    """Check whether any selected string column contains temporal-constructor text."""
    import polars as pl
    from graphistry.compute.gfql.temporal.constructors import TEMPORAL_CALL_EXPR_RE
    from graphistry.compute.gfql.lazy import active_target, ExecutionTarget
    # ^-anchored so values merely CONTAINING "date" (update({...}), candidate(...),
    # my date({x})) don't false-positive — these columns hold a WHOLE constructor string.
    pattern = r"^\s*" + TEMPORAL_CALL_EXPR_RE.pattern
    if not columns:
        return False
    try:
        if rows_df.height == 1 and active_target() != ExecutionTarget.GPU:
            values = [rows_df.get_column(col).item() for col in columns]
            if all(value is None or isinstance(value, str) and "(" not in value for value in values):
                return False
        # A constructor string always contains "(", so a column without one cannot match.
        candidates = [
            col for col, hit in zip(
                columns,
                rows_df.select([
                    pl.col(col).str.contains("(", literal=True).any() for col in columns
                ]).row(0),
            )
            if hit
        ]
        if not candidates:
            return False
        return bool(
            rows_df.select(pl.any_horizontal([
                pl.col(col).str.contains(pattern).any() for col in candidates
            ])).item()
        )
    except Exception:
        return False


def _native_scalar_text_expr(col: str, dtype: pl.DataType) -> typing.Optional[pl.Expr]:
    """Per-dtype cypher value rendering as a polars expression, or None to bail. Matches the
    pandas entity renderer for safe scalars: ints raw, bools lowercased, strings single-quoted
    with ``\\``→``\\\\`` then ``'``→``\\'``. Floats (scientific/NaN repr diverges from pandas),
    temporal, and nested types return None → caller NIEs for those entities."""
    import polars as pl
    from .dtypes import is_int
    if is_int(dtype):
        return pl.col(col).cast(pl.String)
    if dtype == pl.Boolean:
        return pl.when(pl.col(col)).then(pl.lit("true")).otherwise(pl.lit("false"))
    if dtype == pl.String:
        escaped = pl.col(col).str.replace_all("\\", "\\\\", literal=True).str.replace_all("'", "\\'", literal=True)
        return pl.lit("'") + escaped + pl.lit("'")
    return None


def _alias_view_polars(
    rows_df: pl.DataFrame, alias: str, node_id_column: typing.Optional[str] = None,
) -> typing.Optional[_AliasView]:
    import polars as pl

    field_sources = alias_field_sources(rows_df.columns, alias)
    if field_sources is None and node_id_column is not None:
        # Recover a grouped alias marker from its qualified native node ID.
        id_source = f"{alias}.{node_id_column}"
        if id_source in rows_df.columns:
            field_sources = {
                str(column)[len(alias) + 1:]: str(column)
                for column in rows_df.columns
                if str(column).startswith(f"{alias}.")
            }
            field_sources.setdefault(alias, id_source)
    if field_sources is None:
        return None
    if node_id_column is not None:
        id_source = f"{alias}.{node_id_column}"
        alias_property_source = f"{alias}.{alias}"
        qualified = [
            str(column) for column in rows_df.columns
            if str(column).startswith(f"{alias}.")
        ]
        # Joined and grouped rows lack the bare ID or alias column; their other columns are not this node's.
        if {node_id_column, alias, id_source}.issubset(rows_df.columns) and all(
            column in {id_source, alias_property_source} for column in qualified
        ):
            # Merge collision provenance while leaving other source properties untouched.
            direct_sources: typing.Dict[str, str] = {}
            for column in rows_df.columns:
                source = str(column)
                if source == alias:
                    if alias_property_source in rows_df.columns:
                        direct_sources[alias] = alias_property_source
                    continue
                if source in qualified:
                    if source == id_source:
                        direct_sources[node_id_column] = source
                    continue
                if source.startswith("__"):
                    continue
                direct_sources.setdefault(source, source)
            field_sources = direct_sources
    presence_candidates = (
        [f"{alias}.{node_id_column}", node_id_column]
        if node_id_column is not None
        else []
    ) + [alias]
    presence_source = next(
        (source for source in presence_candidates if source in rows_df.columns),
        None,
    )
    if presence_source is None or presence_source not in rows_df.columns:
        return None
    presence_column = f"__gfql_alias_presence_{alias}"
    while presence_column in field_sources or presence_column in rows_df.columns:
        presence_column += "_"
    if all(field == source for field, source in field_sources.items()) and presence_source == alias:
        return _AliasView(
            frame=rows_df,
            columns=field_sources,
            presence_column=alias,
            presence_source=alias,
            node_id_column=node_id_column,
        )
    frame = rows_df.select(
        [pl.col(source).alias(field) for field, source in field_sources.items()]
        + [pl.col(presence_source).alias(presence_column)]
    )
    return _AliasView(
        frame=frame,
        columns=field_sources,
        presence_column=presence_column,
        presence_source=presence_source,
        node_id_column=node_id_column,
    )


def _native_node_labels_text_expr(view: _AliasView) -> typing.Optional[pl.Expr]:
    """Native text form of labels(alias), using the alias's original field sources."""
    import polars as pl

    schema = view.frame.schema
    if "labels" in schema and schema["labels"] not in (pl.String, pl.Null):
        return None  # list-backed legacy labels need their own parity contract
    # The pandas reader ignores actual string labels columns (including the
    # empty TCK fixture's String placeholder); only list-valued labels override flags.
    label_columns = label_flag_columns(schema)
    if any(schema[column] not in (pl.Boolean, pl.Null) for column, _ in label_columns):
        return None
    segments = [
        pl.when(pl.col(view.columns.get(column, column)).fill_null(False))
        .then(pl.lit(f"'{label}'")).otherwise(None)
        for column, label in label_columns
    ]
    if "type" in schema:
        if schema["type"] not in (pl.String, pl.Null):
            return None
        value = pl.col(view.columns.get("type", "type"))
        segments.append(pl.lit("'") + value + pl.lit("'"))
    body = pl.concat_str(segments, separator=", ", ignore_nulls=True) if segments else pl.lit("")
    rendered = pl.lit("[") + body + pl.lit("]")
    return pl.when(pl.col(view.presence_source).is_null()).then(None).otherwise(rendered)


def _native_node_entity_text_expr(
    view: _AliasView, alias: str, exclude: typing.Sequence[str]
) -> typing.Optional[pl.Expr]:
    """Render a native node entity expression from one alias view."""
    import polars as pl

    rows_df = view.frame
    cols = list(rows_df.columns)
    has_node_entity_shape = view.presence_column in cols and "type" not in cols
    if not has_node_entity_shape:
        return None

    def _c(field: str) -> pl.Expr:
        return pl.col(view.columns.get(field, field))

    from .dtypes import is_int
    schema = rows_df.schema
    excluded = set(str(c) for c in (exclude or ()))
    alias_collision_marker = (
        alias in cols
        and view.columns.get(alias, alias) == alias
        and view.presence_source != alias
    )
    bare_boolean_alias_marker = (
        alias in cols
        and schema[alias] == pl.Boolean
    )
    include_id = "id" in cols and is_int(schema["id"])
    prop_cols = [
        str(c) for c in cols
        if not (str(c) == alias and (alias_collision_marker or bare_boolean_alias_marker))
        if str(c) != view.node_id_column
        if not (
            str(c) == alias
            and view.columns.get(str(c), str(c)) == view.presence_source
        )
        and str(c) not in excluded
        and not str(c).startswith("__") and not str(c).startswith(LABEL_FLAG_PREFIX)
        and (str(c) not in NODE_INTERNAL_COLS or (include_id and str(c) == "id"))
    ]
    label_cols = label_flag_columns(cols)
    if any(schema[c] != pl.Boolean for c, _ in label_cols):
        return None  # non-boolean label flags -> defer (NIE)
    labels = (
        pl.concat_str([
            pl.when(_c(c).fill_null(False)).then(pl.lit(":" + label_name)).otherwise(pl.lit(""))
            for c, label_name in label_cols
        ], separator="")
        if label_cols else pl.lit("")
    )
    segments = []
    for col in prop_cols:
        val = _native_scalar_text_expr(view.columns.get(col, col), schema[col])
        if val is None:
            return None
        segments.append(pl.when(_c(col).is_null()).then(None).otherwise(pl.lit(f"{col}: ") + val))
    if not segments:
        rendered = pl.lit("(") + labels + pl.lit(")")
    else:
        props = pl.concat_str(segments, separator=", ", ignore_nulls=True)
        has_props = props.str.len_chars() > 0
        label_sep = pl.when(has_props & (labels.str.len_chars() > 0)).then(pl.lit(" ")).otherwise(pl.lit(""))
        prop_suffix = pl.when(has_props).then(label_sep + pl.lit("{") + props + pl.lit("}")).otherwise(pl.lit(""))
        rendered = pl.lit("(") + labels + prop_suffix + pl.lit(")")
    # Nullify absent (OPTIONAL-MATCH miss) rows — alias marker is null there and an absent
    # entity must render null, not "()" (mirrors pandas _nullify_missing_alias_rows); a real
    # property-less node keeps "()".
    return pl.when(pl.col(view.presence_source).is_null()).then(None).otherwise(rendered)


def _flat_entity_columns_polars(
    view: _AliasView,
    projection: ResultProjectionPlan,
    source_alias: str,
    output_name: str,
    id_column: typing.Optional[str],
) -> typing.Optional[typing.Sequence[pl.Series]]:
    """Flatten one alias view using its existing native columns."""
    from dataclasses import replace
    from graphistry.compute.gfql.cypher.result_postprocess import _flat_entity_field_names

    source_projection = projection if source_alias == projection.alias else replace(projection, alias=source_alias)
    fields = _flat_entity_field_names(view.frame, source_projection, id_column)
    if not fields:
        return None  # synthesized absent entity -> caller falls back to text
    out = []
    for field in fields:
        src = view.columns.get(field)
        if src is None:
            return None
        out.append(view.frame.get_column(field).alias(f"{output_name}.{field}"))
    return out


def _record_entity_meta(
    entity_meta: typing.MutableMapping[str, WholeRowProjectionMeta],
    view: _AliasView,
    projection: ResultProjectionPlan,
    source_alias: str,
    output_name: str,
    id_column: typing.Optional[str],
) -> None:
    """Record row-aligned identity metadata for one whole-entity output."""
    rows_df = view.frame
    if id_column is None or id_column not in rows_df.columns:  # pragma: no cover - defensive: node re-entry always carries the id column
        return
    entity_meta[output_name] = {
        "table": projection.table,
        "alias": source_alias,
        "id_column": id_column,
        "ids": rows_df.get_column(id_column).clone(),
    }


def _try_native_projection(
    result: Plottable,
    rows_df: pl.DataFrame,
    projection: ResultProjectionPlan,
    structured: bool,
    source_node_id: typing.Optional[str] = None,
) -> typing.Optional[Plottable]:
    """Native projection for property/expr columns already in the polars row table + structured-
    flat or entity-text whole-entity returns; None → caller raises NIE."""
    import polars as pl

    exprs: typing.List[typing.Union[pl.Expr, pl.Series]] = []
    entity_meta: typing.Dict[str, WholeRowProjectionMeta] = {}
    id_column = result._node if result._node is not None else source_node_id
    primary = _alias_view_polars(rows_df, projection.alias, id_column)
    primary_columns = primary.columns if primary is not None else {}
    for column in projection.columns:
        if column.kind == "whole_row":
            if projection.table != "nodes":
                return None  # edge entity rendering -> defer (NIE)
            source_alias = column.source_name or projection.alias
            view = _alias_view_polars(rows_df, source_alias, id_column)
            if view is None:
                return None
            if structured:
                flat = _flat_entity_columns_polars(view, projection, source_alias, column.output_name, id_column)
                if flat is not None:
                    exprs.extend(flat)
                    _record_entity_meta(entity_meta, view, projection, source_alias, column.output_name, id_column)
                    continue
            ent = _native_node_entity_text_expr(view, source_alias, projection.exclude_columns)
            if ent is None:
                return None
            exprs.append(ent.alias(column.output_name))
            _record_entity_meta(entity_meta, view, projection, source_alias, column.output_name, id_column)
            continue
        src = column.source_name
        if src is not None and not (column.kind == "expr" and src in rows_df.columns):
            src = primary_columns.get(src, src)
        if src is None or src not in rows_df.columns:
            return None  # expression needing evaluation / missing -> defer (NIE)
        dtype = rows_df.schema[src]
        if isinstance(dtype, pl.List) and not isinstance(dtype.inner, (pl.List, pl.Struct, pl.Object)):
            # Preserve public collected values; hidden identity companions travel separately.
            exprs.append(rows_df.get_column(src).alias(column.output_name))
            continue
        if dtype in (pl.Date, pl.Datetime, pl.Duration, pl.Time) or isinstance(dtype, (pl.List, pl.Struct, pl.Object)):
            return None  # temporal/nested rendering -> defer (NIE)
        if dtype == pl.String and _has_temporal_constructor_text(rows_df, src):
            return None  # temporal-constructor-string property -> defer (NIE)
        exprs.append(rows_df.get_column(src).alias(column.output_name))
    # decline (NIE): duplicate output names — pandas tolerates them (RETURN n, n.val emits n.val
    # twice: flattened entity + explicit) but polars .select rejects them; don't diverge or crash.
    out_names = [e.name if isinstance(e, pl.Series) else e.meta.output_name() for e in exprs]
    if len(out_names) != len(set(out_names)):
        return None
    from .row_pipeline import _project_eager_columns
    projected = _project_eager_columns(rows_df, (), exprs)
    out = result.bind()
    out._nodes = rows_df.select(exprs) if projected is None else projected
    if entity_meta:
        out._cypher_entity_projection_meta = entity_meta
    edges_df = result._edges
    if edges_df is not None:
        out._edges = edges_df.clear() if _is_polars_frame(edges_df) else edges_df[:0]
    return out


def apply_result_projection_polars(
    result: Plottable,
    projection: ResultProjectionPlan,
    *,
    structured: bool = True,
    source_node_id: typing.Optional[str] = None,
) -> Plottable:
    """Native polars result projection, or honest NotImplementedError (no pandas fallback).

    ``structured=True`` (#1650 default): flatten whole-entity returns to ``{output}.{field}``
    columns (any dtype, near-free). ``structured=False``: legacy Cypher display string, native
    for int/string/bool node entities, including multi-node binding rows, with boolean
    ``label__*`` flags. Edge entity-text and (text mode) float/temporal/nested columns are not yet
    native → raise rather than secretly run the pandas renderer.
    """
    rows_df = result._nodes
    native = _try_native_projection(result, rows_df, projection, structured, source_node_id)
    if native is not None:
        return native
    raise NotImplementedError(
        "polars engine does not yet natively render this cypher result projection "
        "(unsupported node entity text, edge entities, or exotic expressions); "
        "use engine='pandas' or engine='cudf' for this query "
        "(no silent fallback; parity-or-error by design)"
    )


_SPECIAL_TEXT_PATTERN = r"^(True|False)$|^-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?$"
_STRIPPED_SPECIAL_TEXT_PATTERN = r"^\[.*\]$|^\{.*\}$"


def _render_entity_text_decline(detail: str) -> NotImplementedError:
    return NotImplementedError(
        f"polars engine does not yet natively support render_entity_text for {detail}; "
        "use engine='pandas' or engine='cudf' for this result "
        "(no silent fallback; parity-or-error by design)"
    )


def _entity_value_text_expr(frame: pl.DataFrame, col: str) -> pl.Expr:
    """Render one property value like pandas ``render_scalar_value_text`` or decline."""
    import polars as pl

    dtype = frame.schema[col]
    if dtype == pl.Null:
        return pl.lit(None, dtype=pl.String)
    if dtype == pl.String:
        # pandas un-quotes / normalizes bool-, number-, list-, map- and temporal-looking text.
        special = frame.select(
            (
                pl.col(col).str.contains(_SPECIAL_TEXT_PATTERN)
                | pl.col(col).str.strip_chars().str.contains(_STRIPPED_SPECIAL_TEXT_PATTERN)
            ).any()
        ).item()
        if special or _columns_have_temporal_constructor_text(frame, [col]):
            raise _render_entity_text_decline(f"literal-looking string property {col!r}")
    expr = _native_scalar_text_expr(col, dtype)
    if expr is None:
        raise _render_entity_text_decline(f"property {col!r} of dtype {dtype}")
    return expr


def _entity_label_text_expr(frame: pl.DataFrame, table: Literal["nodes", "edges"]) -> pl.Expr:
    """Node ``:A:B`` labels (``label__*`` flags, else ``type``) or edge ``:TYPE`` text."""
    import polars as pl
    from .dtypes import is_int

    schema = frame.schema
    if table == "nodes":
        label_cols = label_flag_columns(frame.columns)
        if label_cols:
            if any(schema[c] not in (pl.Boolean, pl.Null) for c, _ in label_cols):
                raise _render_entity_text_decline("non-boolean label flag columns")
            return pl.concat_str([
                pl.when(pl.col(c).cast(pl.Boolean).fill_null(False)).then(pl.lit(":" + name)).otherwise(pl.lit(""))
                for c, name in label_cols
            ], separator="")
    if "type" not in frame.columns or schema["type"] == pl.Null:
        return pl.lit("")
    if schema["type"] != pl.String and not is_int(schema["type"]):
        raise _render_entity_text_decline(f"entity type column of dtype {schema['type']}")
    type_text = pl.col("type").cast(pl.String)
    include = type_text.is_not_null()
    if table == "edges":
        include = include & (type_text.str.strip_chars() != "")
    return pl.when(include).then(pl.lit(":") + type_text).otherwise(pl.lit(""))


def render_entity_text_polars(
    rows_df: PolarsFrame,
    alias: str,
    marker_frame: typing.Optional[pl.DataFrame],
    table: Literal["nodes", "edges"],
) -> pl.Series:
    """Native polars ``render_entity_text``: same text as the pandas renderer, or NIE.

    Reads ``{alias}.{field}`` columns into a fresh frame (callers' frames are untouched);
    absent rows come from presence metadata when present, else from all-null fields.
    A ``LazyFrame`` result is rejected up front: rendering reads eager values.
    """
    import polars as pl
    from graphistry.compute.gfql.row.entity_props import edge_property_columns, node_property_columns
    from .dtypes import is_lazy

    if is_lazy(rows_df):
        raise NotImplementedError(
            "render_entity_text needs an eager polars DataFrame result; "
            "call .collect() on the LazyFrame first"
        )
    prefix = f"{alias}."
    field_cols = [col for col in rows_df.columns if col.startswith(prefix)]
    if not field_cols:
        raise ValueError(f"no flattened columns found for alias {alias!r}")
    frame = rows_df.select([pl.col(col).alias(col[len(prefix):]) for col in field_cols])
    if marker_frame is not None:
        if marker_frame.height != rows_df.height:
            raise ValueError("entity presence metadata is not aligned with result rows")
        present: pl.Expr = pl.lit(marker_frame.get_column(marker_frame.columns[0]).is_not_null())
    else:
        present = pl.any_horizontal([pl.col(field).is_not_null() for field in frame.columns])
    columns_of = node_property_columns if table == "nodes" else edge_property_columns
    prop_cols = columns_of(typing.cast("DataFrameT", frame), alias, ())  # hygiene-ok: explicit-cast -- engine-dispatching helper typed DataFrameT (pandas-pinned) reads polars columns
    labels = _entity_label_text_expr(frame, table)
    segments = [
        pl.when(pl.col(col).is_null()).then(None).otherwise(pl.lit(f"{col}: ") + _entity_value_text_expr(frame, col))
        for col in prop_cols
    ]
    if segments:
        has_props = pl.any_horizontal([pl.col(col).is_not_null() for col in prop_cols])
        label_sep = pl.when(has_props & (labels != "")).then(pl.lit(" ")).otherwise(pl.lit(""))
        props = pl.concat_str(segments, separator=", ", ignore_nulls=True)
        body = labels + pl.when(has_props).then(label_sep + pl.lit("{") + props + pl.lit("}")).otherwise(pl.lit(""))
    else:
        body = labels
    open_, close = ("(", ")") if table == "nodes" else ("[", "]")
    rendered = pl.lit(open_) + body + pl.lit(close)
    return frame.select(
        pl.when(present).then(rendered).otherwise(pl.lit(None, dtype=pl.String)).alias(alias)
    ).to_series()


def _has_temporal_constructor_text_value(value: str) -> bool:
    """Whether one string is Cypher temporal-constructor text (the scalar form of the scan)."""
    import re

    from graphistry.compute.gfql.temporal.constructors import TEMPORAL_CALL_EXPR_RE

    return re.match(r"^\s*" + TEMPORAL_CALL_EXPR_RE.pattern, value) is not None
