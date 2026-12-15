"""Staged lazy-Parquet helpers for seeded Cypher traversals."""

from __future__ import annotations

from functools import reduce
from operator import or_
from typing import TYPE_CHECKING, Dict, Optional, Sequence, Tuple, Union

from packaging.version import Version

from graphistry.Plottable import Plottable
from graphistry.compute.ast import ASTEdge, ASTNode

if TYPE_CHECKING:
    import polars as pl


_SEMI_JOIN_THRESHOLD = 100_000
_SPARSE_FRONTIER_FLOOR = Version("2.1.0")


def filter_lazy_by_ids(
    lf: "pl.LazyFrame", column: str, ids: "pl.Series", *, semi_threshold: int = _SEMI_JOIN_THRESHOLD
) -> "pl.LazyFrame":
    """Push a bounded ID frontier into a lazy Parquet scan."""
    import polars as pl
    from graphistry.compute.gfql.lazy.engine.polars.membership import is_in_ids

    if ids.len() == 0:
        return lf.limit(0)
    if ids.len() > semi_threshold:
        return lf.join(ids.to_frame(column).lazy(), on=column, how="semi")
    column_expr = pl.col(column)
    if (
        1 <= ids.len() <= 16
        and ids.null_count() == 0
        and Version(pl.__version__) >= _SPARSE_FRONTIER_FLOOR
    ):
        return lf.filter(reduce(
            or_,
            (column_expr == pl.lit(value, dtype=ids.dtype) for value in ids),
        ))
    membership = is_in_ids(column_expr, ids) & column_expr.is_between(
        pl.lit(ids.min(), dtype=ids.dtype), pl.lit(ids.max(), dtype=ids.dtype)
    )
    return lf.filter(membership)


def _temporary_name(used: set[str], stem: str) -> str:
    name = f"__gfql_seeded_lazy_{stem}__"
    suffix = 0
    while name in used:
        suffix += 1
        name = f"__gfql_seeded_lazy_{stem}_{suffix}__"
    used.add(name)
    return name


def _empty_output(
    select_items: Sequence[Tuple[str, str, str]],
    node_schema: "pl.Schema",
    edge_schema: "pl.Schema",
) -> "pl.DataFrame":
    import polars as pl

    schema = {}
    for output, side, prop in select_items:
        schema[output] = edge_schema.get(prop) if side == "edge" else node_schema.get(prop)
    return pl.DataFrame(schema=schema)


def _collect(plan: "pl.LazyFrame") -> "pl.DataFrame":
    from graphistry.compute.gfql.lazy import (
        CollectProfile, CpuCollectSite, collect, collect_profile_mode,
    )

    with collect_profile_mode(CollectProfile.OUT_OF_CORE):
        return collect(plan, site=CpuCollectSite.DEFAULT, engine="streaming")


def execute_seeded_lazy_single_hop(
    nodes: "pl.LazyFrame", edges: "pl.LazyFrame", n0: ASTNode, e1: ASTEdge, n2: ASTNode,
    select_items: Sequence[Tuple[str, str, str]], source: str, destination: str, node: str,
) -> Optional[Tuple["pl.DataFrame", "pl.DataFrame"]]:
    """Serve a seeded one-hop property projection with scan-level ID pushdown."""
    import polars as pl
    from graphistry.compute.gfql.lazy.engine.polars.predicates import filter_by_dict_polars
    from graphistry.Engine import Engine
    from graphistry.compute.gfql.index.api import _record_indexed_traversal

    def _record_native_lazy_projection() -> None:
        _record_indexed_traversal(
            seam="seeded_lazy_projection",
            engine=Engine.POLARS,
            served=False,
            reason="native_lazy_projection",
            hop_count=1,
            public_seed_scan=node not in (n0.filter_dict or {}),
            hop_details=[{"hop": 1}],
        )

    if not isinstance(nodes, pl.LazyFrame) or not isinstance(edges, pl.LazyFrame):
        return None
    if e1.direction not in ("forward", "reverse"):
        return None
    if n0.query is not None or n2.query is not None:
        return None
    if e1.source_node_match or e1.destination_node_match or e1.edge_query is not None:
        return None

    node_schema = nodes.collect_schema()
    edge_schema = edges.collect_schema()
    from_column, to_column = (source, destination) if e1.direction == "forward" else (destination, source)
    if node not in node_schema or from_column not in edge_schema or to_column not in edge_schema:
        return None
    if node_schema[node] != edge_schema[from_column] or node_schema[node] != edge_schema[to_column]:
        return None
    for prop in (n0.filter_dict or {}):
        if prop not in node_schema:
            return None
    for prop in (n2.filter_dict or {}):
        if prop not in node_schema:
            return None
    for prop in (e1.edge_match or {}):
        if prop not in edge_schema:
            return None
    for _, side, prop in select_items:
        if side not in ("seed", "dst", "edge"):
            return None
        if side == "edge":
            if prop in (source, destination) or prop not in edge_schema:
                return None
        elif prop not in node_schema:
            return None

    used = set(node_schema.names()) | set(edge_schema.names())
    order_key = _temporary_name(used, "order")
    from_key = _temporary_name(used, "from")
    to_key = _temporary_name(used, "to")
    seed_aliases = {
        prop: _temporary_name(used, "seed")
        for _, side, prop in select_items
        if side == "seed" and prop != node
    }
    dst_aliases = {
        prop: _temporary_name(used, "dst")
        for _, side, prop in select_items
        if side == "dst" and prop != node
    }
    edge_aliases = {prop: _temporary_name(used, "edge") for _, side, prop in select_items if side == "edge"}
    from graphistry.compute.gfql_fast_paths import _empty_edges_with_alias_marker

    empty_edges = _empty_edges_with_alias_marker(
        pl.DataFrame(schema=dict(edge_schema)), e1._name, True
    )

    def _empty_result() -> Tuple["pl.DataFrame", "pl.DataFrame"]:
        _record_native_lazy_projection()
        return _empty_output(select_items, node_schema, edge_schema), empty_edges

    seed_plan = filter_by_dict_polars(nodes, n0.filter_dict).select(
        [pl.col(node).alias(from_key)]
        + [pl.col(prop).alias(alias) for prop, alias in seed_aliases.items()]
    )
    seed_rows = _collect(seed_plan)
    if seed_rows.height == 0:
        return _empty_result()
    seed_ids = seed_rows.get_column(from_key).drop_nulls().unique()
    if seed_ids.len() == 0:
        return _empty_result()
    edge_plan = filter_lazy_by_ids(
        filter_by_dict_polars(edges, e1.edge_match).filter(pl.col(to_column).is_not_null()),
        from_column,
        seed_ids,
    ).with_row_index(order_key).select(
        [pl.col(order_key), pl.col(from_column).alias(from_key), pl.col(to_column).alias(to_key)]
        + [pl.col(prop).alias(alias) for prop, alias in edge_aliases.items()]
    )
    matched_edges = _collect(edge_plan)
    if matched_edges.height == 0:
        return _empty_result()
    dst_ids = matched_edges.get_column(to_key).drop_nulls().unique()
    dst_plan = filter_by_dict_polars(nodes, n2.filter_dict)
    dst_plan = filter_lazy_by_ids(dst_plan, node, dst_ids).select(
        [pl.col(node).alias(to_key)]
        + [pl.col(prop).alias(alias) for prop, alias in dst_aliases.items()]
    )
    dst_rows = _collect(dst_plan)
    if dst_rows.height == 0:
        return _empty_result()
    combined = matched_edges.join(seed_rows, on=from_key, maintain_order="left").join(
        dst_rows, on=to_key, maintain_order="left"
    ).sort(order_key)
    output_columns = []
    for output, side, prop in select_items:
        if side == "seed":
            alias = from_key if prop == node else seed_aliases[prop]
        elif side == "dst":
            alias = to_key if prop == node else dst_aliases[prop]
        else:
            alias = edge_aliases[prop]
        output_columns.append(pl.col(alias).alias(output))
    output_frame = combined.select(output_columns)
    _record_native_lazy_projection()
    return output_frame, empty_edges


def execute_seeded_lazy_two_hop(
    graph: Plottable,
    n0: ASTNode, e1: ASTEdge, n1: ASTNode, e2: ASTEdge, n2: ASTNode,
    select_items: Sequence[Tuple[str, str, str]], source: str, destination: str, node: str,
    *, semi_threshold: int = _SEMI_JOIN_THRESHOLD,
    e1_match: Optional[Dict[str, Union[str, int, float, bool]]] = None,
    e2_match: Optional[Dict[str, Union[str, int, float, bool]]] = None,
) -> Optional[Tuple["pl.DataFrame", "pl.DataFrame"]]:
    """Serve a distinct seeded two-hop node projection with staged frontier pushdown."""
    import polars as pl
    from graphistry.compute.gfql_fast_paths import _empty_edges_with_alias_marker
    from graphistry.compute.gfql.lazy.engine.polars.predicates import filter_by_dict_polars
    from graphistry.compute.predicates.is_in import IsIn

    nodes, edges = graph._nodes, graph._edges
    if not isinstance(nodes, pl.LazyFrame) or not isinstance(edges, pl.LazyFrame):
        return None
    if n0.query is not None or n1.query is not None or n2.query is not None:
        return None
    if e1.source_node_match or e1.destination_node_match or e1.edge_query is not None:
        return None
    if e2.source_node_match or e2.destination_node_match or e2.edge_query is not None:
        return None
    if e1.direction not in ("forward", "reverse") or e1.direction != e2.direction:
        return None
    node_schema = nodes.collect_schema()
    edge_schema = edges.collect_schema()
    e1_match_values = e1_match if e1_match is not None else e1.edge_match
    e2_match_values = e2_match if e2_match is not None else e2.edge_match
    for alias in (n0._name, n1._name, n2._name):
        if alias is not None and alias in node_schema.names():
            return None
    for alias in (e1._name, e2._name):
        if alias is not None and alias in edge_schema.names():
            return None
    if (
        (e1._name is not None and e1._name == e2._name)
        or (n0._name is not None and n0._name == n2._name)
    ):
        return None
    from1, to1 = (source, destination) if e1.direction == "forward" else (destination, source)
    from2, to2 = from1, to1
    if node not in node_schema:
        return None
    if any(column not in edge_schema for column in (from1, to1, from2, to2)):
        return None
    if any(node_schema[node] != edge_schema[column] for column in (from1, to1, from2, to2)):
        return None
    for filter_dict, schema in ((n0.filter_dict, node_schema), (n1.filter_dict, node_schema), (n2.filter_dict, node_schema)):
        if any(column not in schema for column in (filter_dict or {})):
            return None
    for edge in (e1, e2):
        if any(column not in edge_schema for column in (edge.edge_match or {})):
            return None
    if any(column not in edge_schema for column in (e1_match_values or {})):
        return None
    if any(column not in edge_schema for column in (e2_match_values or {})):
        return None
    for _, side, prop in select_items:
        if side != "dst" or prop not in node_schema:
            return None

    from_key = "__gfql_seeded_lazy_two_hop_from__"
    to_key = "__gfql_seeded_lazy_two_hop_to__"
    while from_key in node_schema.names() or from_key in edge_schema.names():
        from_key += "_"
    while to_key in node_schema.names() or to_key in edge_schema.names():
        to_key += "_"
    empty_edges = _empty_edges_with_alias_marker(
        pl.DataFrame(schema=dict(edge_schema)), e1._name, True
    )

    seed_filter = n0.filter_dict or {}
    seed_predicate = seed_filter[node]
    if isinstance(seed_predicate, IsIn):
        seed_values = seed_predicate.options
    elif isinstance(seed_predicate, dict) and seed_predicate.get("type") == "IsIn" and isinstance(
        seed_predicate.get("options"), list
    ):
        seed_values = seed_predicate["options"]
    else:
        return None
    seed_ids = pl.Series(node, seed_values, dtype=node_schema[node]).drop_nulls().unique()
    if seed_ids.len() == 0:
        return _empty_output(select_items, node_schema, edge_schema), empty_edges

    hop1_plan = filter_lazy_by_ids(
        filter_by_dict_polars(edges, e1_match_values).filter(
            pl.col(from1).is_not_null() & pl.col(to1).is_not_null()
        ),
        from1,
        seed_ids,
        semi_threshold=semi_threshold,
    ).select(pl.col(from1).alias(from_key), pl.col(to1).alias(to_key))
    hop1_edges = _collect(hop1_plan)
    if hop1_edges.height == 0:
        return _empty_output(select_items, node_schema, edge_schema), empty_edges
    if hop1_edges.filter(pl.col(from_key) == pl.col(to_key)).height:
        return None

    mid_ids = hop1_edges.get_column(to_key).drop_nulls().unique()
    mid_rows = _collect(filter_lazy_by_ids(
        filter_by_dict_polars(nodes, n1.filter_dict), node, mid_ids,
        semi_threshold=semi_threshold,
    ).select(pl.col(node).alias(to_key)))
    if mid_rows.height == 0:
        return _empty_output(select_items, node_schema, edge_schema), empty_edges
    mid_ids = mid_rows.get_column(to_key).drop_nulls().unique()

    target_rows = _collect(filter_lazy_by_ids(
        filter_by_dict_polars(edges, e2_match_values).filter(
            pl.col(from2).is_not_null() & pl.col(to2).is_not_null()
        ),
        from2,
        mid_ids,
        semi_threshold=semi_threshold,
    ).select(pl.col(to2)).unique())
    target_ids = target_rows.get_column(to2).drop_nulls().unique()
    if target_ids.len() == 0:
        return _empty_output(select_items, node_schema, edge_schema), empty_edges

    target_sources = list(dict.fromkeys(
        [node] + [prop for _, _, prop in select_items if prop != node]
    ))
    target_nodes = _collect(filter_lazy_by_ids(
        filter_by_dict_polars(nodes, n2.filter_dict), node, target_ids,
        semi_threshold=semi_threshold,
    ).select([pl.col(column) for column in target_sources]))
    if target_nodes.height == 0:
        return _empty_output(select_items, node_schema, edge_schema), empty_edges
    output_columns = []
    for output, _, prop in select_items:
        output_columns.append(pl.col(node if prop == node else prop).alias(output))
    return target_nodes.select(output_columns), empty_edges
