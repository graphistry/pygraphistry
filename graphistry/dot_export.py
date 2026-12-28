"""Export small graphs as Graphviz DOT or Mermaid flowchart text.

Import and call the helpers directly::

    from graphistry.dot_export import to_dot, to_mermaid
    print(to_dot(g))
    print(to_mermaid(g))
"""

from typing import TYPE_CHECKING, List, Optional, Tuple

from graphistry.Engine import ensure_eager_df, is_polars_df, series_to_pylist

if TYPE_CHECKING:
    from graphistry.compute.typing import DataFrameT
    from graphistry.Plottable import Plottable


def _dot_escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _mermaid_escape(value: str) -> str:
    return value.replace("#", "#35;").replace("<", "#60;").replace(">", "#62;").replace('"', "#quot;").replace("\n", "<br/>")


def _column_names(df: "DataFrameT") -> List[str]:
    return df.collect_schema().names() if is_polars_df(df) else list(df.columns)


def _reduce_node_ids(nodes: "DataFrameT", column: Optional[str], max_nodes: int) -> List[str]:
    if column is None:
        if not is_polars_df(nodes):
            reduced = nodes.index.to_series().dropna().astype(str).drop_duplicates().sort_values().head(max_nodes)
            return [str(value) for value in series_to_pylist(reduced)]
        return []
    if is_polars_df(nodes):
        import polars as pl

        dtype = nodes.collect_schema()[column]
        expression = (
            pl.col(column).cast(pl.String).str.to_titlecase()
            if isinstance(dtype, pl.Boolean)
            else pl.col(column).cast(pl.String)
        )
        reduced = (
            nodes.select(expression.alias("__dot_id__"))
            .drop_nulls("__dot_id__")
            .unique(subset="__dot_id__", keep="first", maintain_order=True)
            .sort("__dot_id__")
            .head(max_nodes)
        )
        reduced = ensure_eager_df(reduced)
        return [str(value) for value in series_to_pylist(reduced["__dot_id__"])]
    reduced = (
        nodes[[column]]
        .dropna(subset=[column])
        .astype(str)
        .drop_duplicates()
        .reset_index(drop=True)
        .sort_values(column)
        .head(max_nodes)
    )
    return [str(value) for value in series_to_pylist(reduced[column])]


def _reduce_edges(edges: "DataFrameT", columns: Tuple[str, str], node_ids: List[str], max_edges: int) -> "DataFrameT":
    if is_polars_df(edges):
        import polars as pl

        source, destination = columns
        unique_columns = list(dict.fromkeys(columns))
        schema = edges.collect_schema()

        def text_expression(name: str) -> "pl.Expr":
            dtype = schema[name]
            if isinstance(dtype, pl.Boolean):
                return pl.col(name).cast(pl.String).str.to_titlecase()
            return pl.col(name).cast(pl.String)

        selected = edges.select(text_expression(name).alias(name) for name in unique_columns)
        masks = (
            pl.col(source).is_in(node_ids)
            if destination == source
            else pl.col(source).is_in(node_ids) & pl.col(destination).is_in(node_ids)
        )
        present = selected.filter(masks).drop_nulls(unique_columns)
        ordered = present.unique(subset=unique_columns, keep="first", maintain_order=True).sort(unique_columns)
        return ensure_eager_df(ordered.head(max_edges))
    unique_columns = list(dict.fromkeys(columns))
    reduced = edges[unique_columns].dropna(subset=unique_columns).astype(str)
    masks = reduced[unique_columns[0]].isin(node_ids)
    if len(unique_columns) == 2:
        masks &= reduced[unique_columns[1]].isin(node_ids)
    reduced = reduced[masks]
    return reduced.drop_duplicates().reset_index(drop=True).sort_values(unique_columns).head(max_edges)


def _nodes_and_links(g: "Plottable", max_nodes: int, max_edges: int) -> Tuple[List[str], List[Tuple[str, str]]]:
    if max_nodes < 0 or max_edges < 0:
        raise ValueError("max_nodes and max_edges must be non-negative")
    if g._nodes is None and g._edges is None:
        return [], []
    graph = g
    if graph._nodes is None and not is_polars_df(graph._edges):
        edges = graph._edges
        columns = list(dict.fromkeys((graph._source, graph._destination)))
        canonical_edges = edges[columns].dropna(subset=columns).astype(str).drop_duplicates().reset_index(drop=True)
        graph = graph.edges(canonical_edges, graph._source, graph._destination)
    if graph._nodes is None:
        graph = graph.materialize_nodes()
    nodes = graph._nodes
    node_column = graph._node
    if node_column is None and "id" in _column_names(nodes):
        node_column = "id"
    node_ids = _reduce_node_ids(nodes, node_column, max_nodes)
    src_col = graph._source if graph._source is not None else "s"
    dst_col = graph._destination if graph._destination is not None else "d"
    links: List[Tuple[str, str]] = []
    edges = graph._edges
    has_edges = edges is not None and (is_polars_df(edges) or len(edges) > 0)
    if has_edges and {src_col, dst_col} <= set(_column_names(edges)):
        reduced_edges = _reduce_edges(edges, (src_col, dst_col), node_ids, max_edges)
        sources = series_to_pylist(reduced_edges[src_col])
        destinations = series_to_pylist(reduced_edges[dst_col])
        links = list(zip(sources, destinations))
    return node_ids, links


def to_dot(g: "Plottable", max_nodes: int = 64, max_edges: int = 128) -> str:
    """Return deterministic Graphviz DOT text for a small graph."""
    node_ids, links = _nodes_and_links(g, max_nodes, max_edges)

    lines = ["digraph G {"]
    for node_id in node_ids:
        label = _dot_escape(node_id)
        lines.append(f'  "{label}" [label="{label}"];')
    for src, dst in links:
        src_q = _dot_escape(src)
        dst_q = _dot_escape(dst)
        lines.append(f'  "{src_q}" -> "{dst_q}";')
    lines.append("}")
    return "\n".join(lines) + "\n"


def to_mermaid(g: "Plottable", max_nodes: int = 64, max_edges: int = 128) -> str:
    """Return deterministic Mermaid flowchart text for a small graph."""
    node_ids, links = _nodes_and_links(g, max_nodes, max_edges)

    index = {node_id: i for i, node_id in enumerate(node_ids)}
    lines = ["flowchart LR"]
    for node_id in node_ids:
        label = _mermaid_escape(node_id)
        lines.append(f'  n{index[node_id]}["{label}"]')
    for src, dst in links:
        lines.append(f"  n{index[src]} --> n{index[dst]}")
    return "\n".join(lines) + "\n"
