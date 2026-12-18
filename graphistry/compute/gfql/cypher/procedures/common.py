from __future__ import annotations

from typing import Any, NoReturn, Sequence, Tuple, Union, cast

import pandas as pd

from graphistry.Engine import drop_columns, ensure_eager_df, is_polars_df, ordered_left_join
from graphistry.Plottable import Plottable
from graphistry.compute.exceptions import ErrorCode, GFQLValidationError
from graphistry.compute.gfql.merge import gfql_merge_preserve_integer_payloads
from graphistry.compute.typing import DataFrameT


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


def materialized_graph(base_graph: Plottable) -> Plottable:
    graph_with_nodes = base_graph.materialize_nodes()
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


def _left_join_property_rows(merge_base: DataFrameT, projected_rows: DataFrameT, *, on: Union[str, Sequence[str]]) -> DataFrameT:
    """Left-join CALL result rows onto the base table, keeping base row order.

    Polars frames have no ``.merge``, so they take the Polars join; pandas and cuDF
    keep the shared merge that preserves integer payloads.
    """
    if is_polars_df(merge_base):
        return ordered_left_join(merge_base, projected_rows, on=on)
    keys = on if isinstance(on, str) else list(on)
    return gfql_merge_preserve_integer_payloads(merge_base, projected_rows, on=keys, how="left")


def merge_node_property_rows(
    base_graph: Plottable,
    rows_df: DataFrameT,
    *,
    source_value_col: str,
    output_value_col: str,
) -> Plottable:
    graph_with_nodes = materialized_graph(base_graph)
    assert graph_with_nodes._nodes is not None
    assert graph_with_nodes._node is not None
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
    assert graph_with_nodes._nodes is not None
    assert graph_with_nodes._node is not None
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
    # the CALL result rows are eager, so collect lazy edges like materialized_graph does for nodes
    edges_df = ensure_eager_df(graph_with_edges._edges)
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
