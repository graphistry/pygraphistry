from __future__ import annotations

from typing import TYPE_CHECKING, Any, List, NoReturn, Optional, Sequence, Tuple, Union, cast

import pandas as pd

from graphistry.Engine import (
    Engine,
    EngineAbstract,
    EngineAbstractType,
    df_to_engine,
    drop_columns,
    is_polars_df,
    ordered_left_join,
)
from graphistry.Plottable import Plottable
from graphistry.compute.exceptions import ErrorCode, GFQLValidationError
from graphistry.compute.gfql.merge import gfql_merge_preserve_integer_payloads
from graphistry.compute.typing import DataFrameT

if TYPE_CHECKING:
    import polars as pl
    from graphistry.compute.typing import PolarsDType, PolarsFrame


def raise_missing_backend_dependency(
    compiled_call: Any,
    *,
    dependency: str,
    suggestion: str,
    exc: Exception,
) -> NoReturn:
    raise GFQLValidationError(
        ErrorCode.E108,
        f"{compiled_call.procedure} requires the optional '{dependency}' dependency",
        field="call",
        value=compiled_call.procedure,
        suggestion=suggestion,
        line=compiled_call.line,
        column=compiled_call.column,
        language="cypher",
    ) from exc


def materialized_graph(
    base_graph: Plottable,
    engine: Optional[EngineAbstractType] = None,
) -> Plottable:
    """Materialize nodes for a CALL target, keeping ``engine``'s frame family.

    ``engine=None`` keeps the legacy ``EngineAbstract.AUTO`` behavior; callers that already
    resolved a concrete engine pass it so a Polars graph is not converted to pandas by
    ``materialize_nodes``'s input-format resolution.
    """
    graph_with_nodes = base_graph.materialize_nodes(
        engine=EngineAbstract.AUTO if engine is None else engine
    )
    if graph_with_nodes._nodes is None or graph_with_nodes._node is None:
        raise GFQLValidationError(
            ErrorCode.E108,
            "Graphistry Cypher CALL requires a materialized node table",
            field="call",
            value="nodes",
            suggestion="Bind or materialize nodes before using graphistry.* CALL procedures.",
            language="cypher",
        )
    return graph_with_nodes


def as_pandas_frame(df: Any, columns: Tuple[str, ...]) -> pd.DataFrame:
    subset = df[list(columns)]
    if hasattr(subset, "to_pandas"):
        return cast(pd.DataFrame, subset.to_pandas())
    return pd.DataFrame(subset)


def _incompatible_join_key(col: str, source_dtype: "PolarsDType", target_dtype: "PolarsDType") -> NoReturn:
    import polars as pl

    raise pl.exceptions.SchemaError(
        f"Cannot align Polars join key {col!r}: {source_dtype} cannot be converted to {target_dtype} "
        "without loss; incompatible endpoint key types are rejected instead of cast."
    )


def _cast_polars_join_key(
    col: str,
    source_dtype: "PolarsDType",
    target_dtype: "PolarsDType",
    series: "pl.Series",
) -> "pl.Series":
    """Cast a right-hand join key to the left dtype, only where the conversion is lossless.

    The conversions needed for procedure rows that round-tripped through pandas are
    ``Categorical -> Enum`` (same string values) and ``Datetime -> Date`` when every
    timestamp is midnight. Anything else -- including the reverse widening
    ``Date -> Datetime``, whose cast can overflow-wrap on some Polars versions --
    is rejected before the join rather than silently truncated into a match.
    """
    import polars as pl

    if source_dtype == pl.Null:
        # An empty right frame's key columns carry no values to lose.
        return series.cast(target_dtype)
    if isinstance(target_dtype, pl.Enum) and source_dtype == pl.Categorical:
        try:
            return series.cast(pl.String).cast(target_dtype, strict=True)
        except (pl.exceptions.InvalidOperationError, pl.exceptions.ComputeError):
            _incompatible_join_key(col, source_dtype, target_dtype)
    if isinstance(target_dtype, pl.Date) and isinstance(source_dtype, pl.Datetime):
        date_series = series.cast(target_dtype)
        if len(series):
            try:
                roundtrips = bool((date_series.cast(source_dtype) == series).all())
            except (pl.exceptions.InvalidOperationError, pl.exceptions.ComputeError):
                _incompatible_join_key(col, source_dtype, target_dtype)
            if not roundtrips:
                _incompatible_join_key(col, source_dtype, target_dtype)
        return date_series
    _incompatible_join_key(col, source_dtype, target_dtype)


def _align_polars_join_keys(left: "PolarsFrame", right: DataFrameT, *, keys: Sequence[str]) -> DataFrameT:
    import polars as pl

    if not isinstance(left, pl.DataFrame):
        return right
    right_pl = (
        right
        if isinstance(right, pl.DataFrame)
        else (right if is_polars_df(right) else df_to_engine(right, Engine.POLARS))
    )
    if not isinstance(right_pl, pl.DataFrame):
        return right_pl
    casts: List[pl.Series] = []
    for col in keys:
        try:
            left_dtype = left.get_column(col).dtype
            right_col = right_pl.get_column(col)
        except pl.exceptions.ColumnNotFoundError:
            continue
        if right_col.dtype != left_dtype:
            casts.append(_cast_polars_join_key(col, right_col.dtype, left_dtype, right_col))
    return right_pl.with_columns(casts) if casts else right_pl


def _left_join_property_rows(merge_base: DataFrameT, projected_rows: DataFrameT, *, on: Union[str, Sequence[str]]) -> DataFrameT:
    """Left-join CALL result rows onto the base table, keeping base row order.

    Polars frames have no ``.merge``, so they take the Polars join; pandas and cuDF
    keep the shared merge that preserves integer payloads.
    """
    keys = [on] if isinstance(on, str) else list(on)
    if is_polars_df(merge_base):
        projected_rows = _align_polars_join_keys(merge_base, projected_rows, keys=keys)
        return ordered_left_join(merge_base, projected_rows, on=keys)
    return gfql_merge_preserve_integer_payloads(merge_base, projected_rows, on=keys, how="left")


def merge_node_property_rows(
    base_graph: Plottable,
    rows_df: DataFrameT,
    *,
    source_value_col: str,
    output_value_col: str,
) -> Plottable:
    graph_with_nodes = materialized_graph(base_graph)
    if graph_with_nodes._nodes is None or graph_with_nodes._node is None:  # pragma: no cover
        raise RuntimeError("Cypher CALL: node table or node id binding missing after materialized_graph")
    node_col = graph_with_nodes._node
    nodes_df = graph_with_nodes._nodes
    merge_base = drop_columns(nodes_df, [output_value_col]) if output_value_col in nodes_df.columns else nodes_df
    projected_rows = rows_df.rename(columns={"nodeId": node_col, source_value_col: output_value_col})[
        [node_col, output_value_col]
    ]
    merged_nodes = _left_join_property_rows(merge_base, projected_rows, on=node_col)
    return graph_with_nodes.nodes(merged_nodes, node=node_col)


def merge_node_property_columns(
    base_graph: Plottable,
    rows_df: DataFrameT,
    *,
    value_columns: Sequence[str],
) -> Plottable:
    graph_with_nodes = materialized_graph(base_graph)
    if graph_with_nodes._nodes is None or graph_with_nodes._node is None:  # pragma: no cover
        raise RuntimeError("Cypher CALL: node table or node id binding missing after materialized_graph")
    node_col = graph_with_nodes._node
    nodes_df = graph_with_nodes._nodes
    existing_value_columns = [col for col in value_columns if col in nodes_df.columns]
    merge_base = drop_columns(nodes_df, existing_value_columns) if existing_value_columns else nodes_df
    projected_rows = rows_df.rename(columns={"nodeId": node_col})[[node_col, *value_columns]]
    merged_nodes = _left_join_property_rows(merge_base, projected_rows, on=node_col)
    return graph_with_nodes.nodes(merged_nodes, node=node_col)


def merge_edge_property_rows(
    base_graph: Plottable,
    rows_df: DataFrameT,
    *,
    source_value_col: str,
    output_value_col: str,
) -> Plottable:
    graph_with_edges = base_graph.bind()
    if (
        graph_with_edges._edges is None
        or graph_with_edges._source is None
        or graph_with_edges._destination is None
    ):
        raise GFQLValidationError(
            ErrorCode.E108,
            "Graphistry Cypher CALL requires an edge table for edge-enriching procedures",
            field="call",
            value="edges",
            suggestion="Bind edges before using edge-returning graphistry.* CALL procedures.",
            language="cypher",
        )
    source_col = graph_with_edges._source
    destination_col = graph_with_edges._destination
    edges_df = graph_with_edges._edges
    merge_base = drop_columns(edges_df, [output_value_col]) if output_value_col in edges_df.columns else edges_df
    projected_rows = rows_df.rename(
        columns={
            "source": source_col,
            "destination": destination_col,
            source_value_col: output_value_col,
        }
    )[[source_col, destination_col, output_value_col]]
    # one value per endpoint pair, so parallel edges do not multiply in the join
    endpoint_cols = [source_col, destination_col]
    if is_polars_df(projected_rows):
        projected_rows = projected_rows.unique(subset=endpoint_cols, keep="first", maintain_order=True)
    else:
        projected_rows = projected_rows.drop_duplicates(subset=endpoint_cols)
    merged_edges = _left_join_property_rows(merge_base, projected_rows, on=[source_col, destination_col])
    return graph_with_edges.edges(merged_edges, source_col, destination_col)
