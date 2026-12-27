"""A lazy one-hop ``MATCH`` with ``RETURN``, ``ORDER BY`` and ``LIMIT``: read the matching edges and their endpoints only."""
from __future__ import annotations

from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Set, Tuple, Union

from graphistry.Plottable import Plottable
from graphistry.compute.ast import ASTCall, ASTEdge, ASTNode
from graphistry.compute.gfql.cypher.lowering import _fresh_temp_name
from graphistry.compute.gfql.lazy.engine.polars.chain_specializations.seeded_lazy import _collect
from graphistry.compute.gfql.lazy.engine.polars.hop_parquet import _filter_ids

if TYPE_CHECKING:
    import polars as pl
    from graphistry.compute.execution_context import ExecutionContext
    from graphistry.compute.gfql.cypher.lowering import CompiledCypherQuery
    from graphistry.compute.gfql.ir.compilation import PhysicalPlan
    from graphistry.compute.gfql.policy import PolicyDict
    from graphistry.compute.typing import DataFrameT
    from graphistry.Engine import EngineAbstract

_PAGES = (["order_by", "limit"], ["order_by", "skip", "limit"])  # each optionally after ["distinct"]
_ROWS_PARAMS = {"table", "binding_ops", "alias_prefilters", "attach_prop_aliases", "attach_prop_columns"}
#: Served only while the matching relationships number at most this many per node row. Far above it their endpoints are
#: most of the node table, so reading only those saves nothing and the extra joins cost time and memory.
LAZY_HOP_MAX_MATCHES_PER_NODE = 4


def _referenced(expression: str, aliases: Tuple[str, str]) -> Optional[Set[Tuple[str, str]]]:
    """``(alias, property)`` pairs the expression reads; None when it uses a whole alias or any other name."""
    from graphistry.compute.gfql.expr_parser import (
        ExprNode, Identifier, PropertyAccessExpr, parse_expr, walk_expr_nodes,
    )

    found: Set[Tuple[str, str]] = set()
    names: List[str] = []
    accessed: List[str] = []

    def enter(node: ExprNode) -> None:
        if isinstance(node, PropertyAccessExpr) and isinstance(node.value, Identifier) and node.value.name in aliases:
            found.add((node.value.name, node.property))
            accessed.append(node.value.name)
        elif isinstance(node, Identifier):
            alias, _, prop = node.name.partition(".")
            if alias in aliases and prop and "." not in prop:
                found.add((alias, prop))
            else:
                names.append(node.name)

    walk_expr_nodes(parse_expr(expression), enter=enter)
    return found if sorted(names) == sorted(accessed) else None


def _matches_are_few(nodes: "pl.LazyFrame", edges: "pl.LazyFrame", edge_match: Dict[str, object]) -> bool:
    """Judged from row counts, which a Parquet scan holds in its metadata; a filter is read only when that is not enough."""
    import polars as pl
    from graphistry.compute.gfql.lazy import collect
    from graphistry.compute.gfql.lazy.engine.polars.predicates import filter_by_dict_polars

    def rows(plan: "pl.LazyFrame") -> int:
        return int(collect(plan.select(pl.len())).item())

    limit = rows(nodes) * LAZY_HOP_MAX_MATCHES_PER_NODE
    if rows(edges) <= limit:
        return True
    return bool(edge_match) and rows(filter_by_dict_polars(edges, edge_match)) <= limit


def _top_rows(
    joined: "pl.LazyFrame", found: "pl.DataFrame", items: Sequence[Sequence[object]], paging: List[ASTCall],
    distinct: bool, read: Set[Tuple[str, str]],
) -> Optional["pl.LazyFrame"]:
    """The match table cut to the rows the query can return, so it is never held whole; None keeps it whole.

    Cuts only when every returned column is a plain property read and the sort is one a plain sort reproduces."""
    import polars as pl
    from graphistry.compute.gfql.lazy.engine.polars.row_pipeline import _order_keys_hold_list_like_values

    source = {str(output): str(expression) for output, expression in items}
    if not set(source.values()) <= set(joined.collect_schema().names()):
        return None
    counts: List[int] = []
    for call in paging[1:]:
        value = call.params.get("value")
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            return None
        counts.append(value)
    # judged on every endpoint value, not only on the rows kept: the sort of list-like text differs
    if _order_keys_hold_list_like_values(found, [pl.col(prop) for prop in sorted({prop for _, prop in read})]):
        return None
    if distinct:
        joined = joined.unique(subset=list(dict.fromkeys(source.values())), keep="any")
    sort_cols: List[str] = []
    descending: List[bool] = []
    seen_cols: Set[str] = set()
    for key, direction in paging[0].params.get("keys", []):
        col = source[str(key)]
        if col not in seen_cols:
            seen_cols.add(col)
            sort_cols.append(col)
            descending.append(str(direction).lower() == "desc")
    # openCypher: null is the largest value
    return joined.sort(sort_cols, descending=descending,
                       nulls_last=[not d for d in descending]).head(sum(counts))


def try_execute_lazy_hop_rows(
    base_graph: Plottable,
    compiled_query: "CompiledCypherQuery",
    physical_plan: "PhysicalPlan",
    *,
    engine: Union["EngineAbstract", str],
    policy: Optional["PolicyDict"],
    context: "ExecutionContext",
    start_nodes: Optional["DataFrameT"],
) -> Optional[Plottable]:
    """The rows of one forward or reverse relationship between two named nodes, or None to decline.

    Served: ``RETURN [DISTINCT]`` expressions over node properties, no ``WHERE`` clause, ``ORDER BY`` naming
    every returned column (so which of equal rows survive cannot matter), then ``[SKIP] LIMIT``. The row table is
    built here and the query's own projection, sort and cut run on it. Declines dense matches, see
    ``LAZY_HOP_MAX_MATCHES_PER_NODE``."""
    import polars as pl
    from graphistry.Engine import Engine, EngineAbstract, resolve_engine
    from graphistry.compute.ast import from_json

    if (
        policy is not None
        or start_nodes is not None
        or compiled_query.empty_result_row is not None
        or compiled_query.result_projection is not None
        or compiled_query.chain.where != []
        or resolve_engine(EngineAbstract(engine) if isinstance(engine, str) else engine, base_graph) != Engine.POLARS
        or physical_plan.route not in ("same_path", "row_pipeline")
    ):
        return None
    extras = compiled_query.execution_extras
    if extras is not None and (
        extras.connected_match_join is not None or extras.connected_optional_match is not None
    ):
        return None
    nodes, edges = base_graph._nodes, base_graph._edges
    node, source, destination = base_graph._node, base_graph._source, base_graph._destination
    if (
        not isinstance(nodes, pl.LazyFrame) or not isinstance(edges, pl.LazyFrame)
        or node is None or source is None or destination is None
    ):
        return None

    ops = list(compiled_query.chain.chain)
    lead = next((index for index, op in enumerate(ops) if isinstance(op, ASTCall)), len(ops))
    calls = [op for op in ops[lead:] if isinstance(op, ASTCall)]
    # The pattern may also stand in front of rows(binding_ops=...), which binds it again; nothing else may.
    if lead not in (0, 3) or len(calls) != len(ops) - lead or len(calls) < 4:
        return None
    raw_rows, projection, suffix = calls[0], calls[1], calls[2:]
    paging = suffix[1:] if suffix[0].function == "distinct" else suffix
    params = raw_rows.params
    if (
        raw_rows.function != "rows" or projection.function not in ("select", "return_")
        or [call.function for call in paging] not in _PAGES
        or params.get("table") != "nodes" or params.get("source") is not None
        or params.get("alias_endpoints") is not None or params.get("alias_prefilters")
        or set(params) - _ROWS_PARAMS
    ):
        return None
    pattern = [from_json(op, validate=False) for op in params.get("binding_ops") or []]
    if len(pattern) != 3:
        return None
    a_op, e_op, b_op = pattern
    if not (isinstance(a_op, ASTNode) and isinstance(e_op, ASTEdge) and isinstance(b_op, ASTNode)):
        return None
    a, b = a_op._name, b_op._name
    if (
        not isinstance(a, str) or not isinstance(b, str) or a == b
        or a_op.query is not None or b_op.query is not None
        or e_op.direction not in ("forward", "reverse") or e_op.to_fixed_point or not e_op.is_simple_single_hop()
        or e_op.source_node_match or e_op.destination_node_match or e_op.edge_query is not None
    ):
        return None

    node_schema, edge_schema = nodes.collect_schema(), edges.collect_schema()
    if any(name is not None and (name in node_schema or name in edge_schema) for name in (a, e_op._name, b)):
        return None
    if node not in node_schema or source not in edge_schema or destination not in edge_schema:
        return None
    if node_schema[node] != edge_schema[source] or node_schema[node] != edge_schema[destination]:
        return None
    a_match, e_match, b_match = dict(a_op.filter_dict or {}), dict(e_op.edge_match or {}), dict(b_op.filter_dict or {})
    if any(column not in node_schema for column in (*a_match, *b_match)) or any(c not in edge_schema for c in e_match):
        return None

    items = projection.params.get("items")
    if not isinstance(items, list) or not all(
        isinstance(item, (list, tuple)) and len(item) == 2 and isinstance(item[1], str) for item in items
    ):
        return None
    read: Set[Tuple[str, str]] = set()
    for _, expression in items:
        refs = _referenced(expression, (a, b))
        if refs is None or any(prop not in node_schema for _, prop in refs):
            return None
        read |= refs
    outputs = {str(output) for output, _ in items}
    if not read or {str(key) for key, _ in paging[0].params.get("keys", [])} != outputs:
        return None
    if node in a_match or node in b_match:
        return None

    from graphistry.compute.gfql.lazy.engine.polars.nan_clean import _pl_nan_to_null
    from graphistry.compute.gfql.lazy.engine.polars.predicates import filter_by_dict_polars
    from graphistry.compute.gfql.lazy.engine.polars.projection import _columns_have_temporal_constructor_text

    # counted on the scans as given, before any rewrite, so a plain scan answers from its metadata
    if not _matches_are_few(nodes, edges, e_match):
        return None
    # The general path reads NaN as null on entry: in ids, and in every value a filter compares.
    nodes, edges = _pl_nan_to_null(nodes), _pl_nan_to_null(edges)
    taken = set(node_schema.names()) | set(edge_schema.names())
    from_a = _fresh_temp_name(taken, "__gfql_hop1_a__")
    from_b = _fresh_temp_name(taken, "__gfql_hop1_b__")
    a_end, b_end = (source, destination) if e_op.direction == "forward" else (destination, source)
    pairs = _collect(filter_by_dict_polars(edges, e_match).filter(
        pl.col(a_end).is_not_null() & pl.col(b_end).is_not_null()
    ).select(pl.col(a_end).alias(from_a), pl.col(b_end).alias(from_b)))

    wanted = list(dict.fromkeys([node, *a_match, *b_match, *(prop for _, prop in sorted(read))]))
    ends = pl.concat([pairs.get_column(from_a), pairs.get_column(from_b)]).unique()
    found = _pl_nan_to_null(_collect(_filter_ids(nodes, node, ends).select(wanted)))

    def side(alias: str, match: Dict[str, object], key: str) -> Optional["pl.DataFrame"]:
        rows = filter_by_dict_polars(found, match).join(
            pairs.select(pl.col(key).alias(node)).unique(), on=node, how="semi")
        if rows.get_column(node).n_unique() != rows.height:
            return None  # duplicate node ids multiply rows; the general path counts that
        return rows.select([
            pl.col(node).alias(key), pl.col(node).alias(alias),
            *[pl.col(prop).alias(f"{alias}.{prop}") for owner, prop in sorted(read) if owner == alias]])

    a_rows, b_rows = side(a, a_match, from_a), side(b, b_match, from_b)
    if a_rows is None or b_rows is None:
        return None
    joined = (pairs.lazy().join(a_rows.lazy(), on=from_a, how="inner")
              .join(b_rows.lazy(), on=from_b, how="inner").drop([from_a, from_b]))
    cut = _top_rows(joined, found, items, paging, suffix[0].function == "distinct", read)
    # a cut table does not show every value, so then the endpoint values are checked, before it is built
    checked = (pairs.join(a_rows, on=from_a, how="inner").join(b_rows, on=from_b, how="inner").drop([from_a, from_b])
               if cut is None else found)
    text = [column for column in checked.columns if checked.schema[column] == pl.String]
    if _columns_have_temporal_constructor_text(checked, text):
        return None  # the general path normalizes or declines this text; never return it raw
    table = checked if cut is None else _collect(cut)

    from graphistry.compute.chain import chain as chain_impl
    from graphistry.compute.gfql_fast_paths import _empty_edges_with_alias_marker

    result = base_graph.bind()
    result._nodes = table
    result._edges = _empty_edges_with_alias_marker(pl.DataFrame(schema=dict(edge_schema)), e_op._name, True)
    return chain_impl(result, [projection, *suffix], engine=engine, policy=policy, context=context)
