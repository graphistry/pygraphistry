"""Per-engine lowering context for the native polars GFQL engine.

Contextvars threaded around a polars row-op lowering pass so the pure expr-lowering helpers
(``lower_expr`` and friends) can read ambient state without plumbing it through every signature.
Set + reset them as a pair around a lowering call — see ``_lower_with_schema`` in ``row_pipeline.py``.

Declared together in one place per engine (the contextvar analogue of ``reserved_columns.py``) so
the lowering's ambient state is discoverable rather than inlined across the executor. New
polars-lowering contextvars SHOULD be added here.
"""
import contextvars
from typing import TYPE_CHECKING, FrozenSet, Mapping, Optional, Tuple

from typing_extensions import Literal

if TYPE_CHECKING:
    import polars as pl

#: Table schema (column name -> polars dtype) of the frame being lowered — lets float-operand
#: inference run for the NaN guard without a scan.
SCHEMA: "contextvars.ContextVar[dict]" = contextvars.ContextVar("gfql_polars_schema", default={})

#: The empty frame last built for ``SCHEMA``, with the dict it was built from: dtype probes reuse it
#: while that same dict is active. Reset with ``SCHEMA``, so nothing outlives a lowering.
SCHEMA_PROBE: "contextvars.ContextVar[Optional[Tuple[dict, pl.LazyFrame]]]" = contextvars.ContextVar(
    "gfql_polars_schema_probe", default=None
)

# All-null cuDF 26.10 string columns seen while lowering an eager GPU projection.
ALL_NULL_COLUMNS: "contextvars.ContextVar[FrozenSet[str]]" = contextvars.ContextVar(
    "gfql_polars_all_null_columns", default=frozenset()
)

#: Active graph node-id column name — lets ``lower_expr`` resolve the bare whole-entity identity
#: sentinel (``same_path_types.NODE_IDENTITY_COLUMN``) to the real id column. None when unknown, so
#: the identity sentinel then declines to an honest NIE rather than resolving to a wrong column.
NODE_ID: "contextvars.ContextVar[Optional[str]]" = contextvars.ContextVar("gfql_polars_node_id", default=None)

#: Declared node bindings from the existing row execution metadata. Scalar or
#: relationship columns must not be interpreted as nodes merely because they exist.
NODE_ALIASES: "contextvars.ContextVar[FrozenSet[str]]" = contextvars.ContextVar(
    "gfql_polars_node_aliases", default=frozenset()
)

#: Declared edge bindings (parallel to NODE_ALIASES): known even when no ``alias.`` column is in the row table.
EDGE_ALIASES: "contextvars.ContextVar[FrozenSet[str]]" = contextvars.ContextVar(
    "gfql_polars_edge_aliases", default=frozenset()
)

#: Edge bindings whose internal identity column we added, so a read of that name is not a user property.
ADDED_IDENTITY_ALIASES: "contextvars.ContextVar[FrozenSet[str]]" = contextvars.ContextVar(
    "gfql_polars_added_identity_aliases", default=frozenset()
)

#: How a dotted property read of a projected value column lowers: the pandas type error, null, or a decline.
ValueColumnRead = Literal["type_error", "null", "decline"]

#: Non-alias, non-internal value columns of the row table -> how a dotted read of each lowers.
VALUE_COLUMNS: "contextvars.ContextVar[Optional[Mapping[str, ValueColumnRead]]]" = contextvars.ContextVar(
    "gfql_polars_value_columns", default=None
)

#: Alias -> unpruned source frame columns, so projected-out real properties decline instead of reporting absent.
ALIAS_FRAME_COLUMNS: "contextvars.ContextVar[Optional[Mapping[str, FrozenSet[str]]]]" = contextvars.ContextVar(
    "gfql_polars_alias_frame_columns", default=None
)

#: Caller's declaration that every FLOAT COLUMN of the frame being lowered is already NaN-free, so
#: a comparison whose operand is a DIRECT COLUMN REFERENCE may skip the IEEE NaN mask ``_nan_guard``
#: would otherwise add. Set ONLY by callers filtering a frame that came through gfql ingest, where
#: ``nan_clean._pl_nan_to_null`` has normalized NaN -> null (the same reasoning
#: ``predicates.filter_expr_by_dict_polars`` already relies on for the ``filter_by_dict`` lowering).
#:
#: DEFAULT False = guard ON: the general row-table lowering runs over frames that have NOT been
#: through gfql ingest, so any caller that does not explicitly opt in keeps the mask.
#:
#: Scope is deliberately COLUMN REFERENCES ONLY. A COMPUTED float operand (``0.0/0.0``,
#: ``sqrt(n.x)`` with x<0) manufactures NaN inside the query, which no ingest-time normalization
#: can have removed, so those operands keep the mask even when this is True.
COLUMNS_NAN_FREE: "contextvars.ContextVar[bool]" = contextvars.ContextVar(
    "gfql_polars_columns_nan_free", default=False
)
