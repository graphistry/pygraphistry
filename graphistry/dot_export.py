"""Export small graphs as Graphviz DOT or Mermaid flowchart text.

Import and call the helpers directly::

    from graphistry.dot_export import to_dot, to_mermaid
    print(to_dot(g))
    print(to_mermaid(g))
"""

from typing import TYPE_CHECKING, List, Optional, Tuple

from graphistry.Engine import ensure_eager_df, is_polars_df, series_to_pylist

if TYPE_CHECKING:
    import polars as pl

    from graphistry.compute.typing import DataFrameT, SeriesT
    from graphistry.Plottable import Plottable


def _dot_escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _mermaid_escape(value: str) -> str:
    return value.replace("#", "#35;").replace("<", "#60;").replace(">", "#62;").replace('"', "#quot;").replace("\n", "<br/>")


def _id_text(values: "SeriesT") -> "SeriesT":
    """Spell pandas or cuDF ids as text, keeping missing values missing.

    A whole-number float is written as an integer. The spelling depends only on the
    value, so an id matches itself whichever column, table or dtype holds it.
    """
    present = values.notna()
    text = values.astype(str)
    if values.dtype.kind == "f":
        numbers = values.astype("float64")  # Arrow floats have no remainder operator
        whole = (numbers.notna() & (numbers % 1 == 0) & (numbers.abs() < float(2**63))).fillna(False)
        text = text.where(~whole, numbers.where(whole, 0.0).astype("int64").astype(str))
    return text.where(present, None)


def _polars_id_text(name: str, dtype: "pl.DataType") -> "pl.Expr":
    """The polars form of :func:`_id_text`."""
    import polars as pl

    column = pl.col(name)
    if isinstance(dtype, pl.Boolean):
        return column.cast(pl.String).str.to_titlecase()
    if dtype not in (pl.Float32, pl.Float64):
        return column.cast(pl.String)
    number = column.fill_nan(None)
    return (
        pl.when((number % 1 == 0) & (number.abs() < 2**63))
        .then(number.cast(pl.Int64, strict=False).cast(pl.String))
        .otherwise(number.cast(pl.String))
        .alias(name)
    )


def _with_id_text(df: "DataFrameT", columns: List[str]) -> "DataFrameT":
    """Replace the id columns that exist in ``df`` with their text spelling."""
    present = [name for name in dict.fromkeys(columns) if name in df.columns]
    if is_polars_df(df):
        return df.with_columns([_polars_id_text(name, df.schema[name]) for name in present])
    result = df.copy(deep=False)
    for name in present:
        result[name] = _id_text(df[name])
    return result


def _reduce_node_ids(nodes: "DataFrameT", column: Optional[str], max_nodes: int) -> List[str]:
    if column is None:
        if not is_polars_df(nodes):
            reduced = _id_text(nodes.index.to_series()).dropna().drop_duplicates().sort_values().head(max_nodes)
            return [str(value) for value in series_to_pylist(reduced)]
        return []
    if is_polars_df(nodes):
        import polars as pl

        reduced = (
            nodes.select(pl.col(column).alias("__dot_id__"))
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

        selected = edges.select(unique_columns)
        masks = (
            pl.col(source).is_in(node_ids)
            if destination == source
            else pl.col(source).is_in(node_ids) & pl.col(destination).is_in(node_ids)
        )
        reduced = ensure_eager_df(selected.filter(masks).drop_nulls(unique_columns))
        return reduced.unique(subset=unique_columns, keep="first", maintain_order=True).sort(unique_columns).head(max_edges)
    unique_columns = list(dict.fromkeys(columns))
    reduced = edges[unique_columns].dropna(subset=unique_columns)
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
    src_col = graph._source if graph._source is not None else "s"
    dst_col = graph._destination if graph._destination is not None else "d"
    if graph._nodes is not None:
        node_id = graph._node if graph._node is not None else "id"
        graph = graph.nodes(_with_id_text(graph._nodes, [node_id]), graph._node)
    if graph._edges is not None:
        edges = _with_id_text(graph._edges, [src_col, dst_col])
        if graph._nodes is None:
            # drop unusable pairs before nodes are derived from the endpoints
            columns = list(dict.fromkeys((graph._source, graph._destination)))
            if is_polars_df(edges):
                edges = edges.drop_nulls(columns)
            else:
                edges = edges[columns].dropna(subset=columns).drop_duplicates().reset_index(drop=True)
        graph = graph.edges(edges, graph._source, graph._destination)
    if graph._nodes is None:
        graph = graph.materialize_nodes()
    nodes = graph._nodes
    node_column = graph._node
    if node_column is None and "id" in nodes.columns:
        node_column = "id"
    node_ids = _reduce_node_ids(nodes, node_column, max_nodes)
    links: List[Tuple[str, str]] = []
    edges = graph._edges
    if edges is not None and len(edges) > 0 and src_col in edges.columns and dst_col in edges.columns:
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
