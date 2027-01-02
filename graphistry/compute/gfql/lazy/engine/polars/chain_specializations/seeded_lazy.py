"""Staged lazy-Parquet helpers for seeded Cypher traversals."""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Optional, Sequence, Tuple, Union

from graphistry.Plottable import Plottable
from graphistry.compute.ast import ASTCall, ASTEdge, ASTNode, ASTObject
from graphistry.compute.gfql.lazy.engine.polars.hop_parquet import _filter_ids as filter_lazy_by_ids
from graphistry.compute.gfql.cypher.lowering import _fresh_temp_name

if TYPE_CHECKING:
    import polars as pl
    from graphistry.compute.gfql.cypher.lowering import CompiledCypherQuery
    from graphistry.compute.gfql.ir.compilation import PhysicalPlan
    from graphistry.compute.execution_context import ExecutionContext
    from graphistry.compute.gfql.policy import PolicyDict
    from graphistry.compute.typing import DataFrameT
    from graphistry.Engine import EngineAbstract


_TwoHopScalar = Union[str, int, float, bool]
_TwoHopMatches = Tuple[Dict[str, _TwoHopScalar], Dict[str, _TwoHopScalar]]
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


def _collect(plan: "pl.LazyFrame", stream: bool = True) -> "pl.DataFrame":
    from graphistry.compute.gfql.lazy import (
        CollectProfile, CpuCollectSite, collect, collect_profile_mode,
    )

    if not stream:  # streaming start-up outweighs the work on small in-memory inputs
        return collect(plan, site=CpuCollectSite.DEFAULT)
    with collect_profile_mode(CollectProfile.OUT_OF_CORE):
        return collect(plan, site=CpuCollectSite.DEFAULT, engine="streaming")


def _edge_equality_matches(
    raw_rows: ASTCall, where_expr: Optional[str], aliases: Tuple[str, ...],
) -> Optional[Tuple[Dict[str, _TwoHopScalar], ...]]:
    """Per relationship alias, the scalar equalities the rows call and its filter put on it."""
    from graphistry.compute.gfql.expr_parser import (
        BinaryOp, ExprNode, Identifier, Literal, PropertyAccessExpr, parse_expr,
    )

    if len(set(aliases)) != len(aliases):
        return None

    def merge(
        matches: Dict[str, Dict[str, _TwoHopScalar]], alias: str, prop: str, value: _TwoHopScalar,
    ) -> bool:
        if alias not in aliases or prop in matches[alias]:
            return False
        matches[alias][prop] = value
        return True

    def equalities(node: ExprNode) -> Optional[Dict[str, Dict[str, _TwoHopScalar]]]:
        matches: Dict[str, Dict[str, _TwoHopScalar]] = {alias: {} for alias in aliases}

        def visit(current: ExprNode) -> bool:
            if isinstance(current, BinaryOp) and current.op == "and":
                return visit(current.left) and visit(current.right)
            if not (
                isinstance(current, BinaryOp)
                and current.op == "="
                and isinstance(current.left, PropertyAccessExpr)
                and isinstance(current.left.value, Identifier)
                and isinstance(current.right, Literal)
            ):
                return False
            return merge(
                matches, current.left.value.name, current.left.property, current.right.value
            )

        return matches if visit(node) else None

    params = raw_rows.params or {}
    binding_ops = params.get("binding_ops")
    raw_prefilters = params.get("alias_prefilters")
    if not isinstance(binding_ops, list) or len(binding_ops) != 2 * len(aliases) + 1:
        return None
    prefilter_specs = raw_prefilters or {}
    if not isinstance(prefilter_specs, dict) or (
        prefilter_specs and set(prefilter_specs) != set(aliases)
    ):
        return None
    prefilter_matches: Dict[str, Dict[str, _TwoHopScalar]] = {alias: {} for alias in aliases}
    for alias, specs in prefilter_specs.items():
        if not isinstance(specs, list) or len(specs) != 1:
            return None
        spec = specs[0]
        if not isinstance(spec, dict) or spec.get("kind") != "expr" or not isinstance(spec.get("text"), str):
            return None
        parsed = equalities(parse_expr(spec["text"]))
        if parsed is None:
            return None
        prefilter_matches[alias] = parsed[alias]
    if where_expr is not None and equalities(parse_expr(where_expr)) != prefilter_matches:
        return None
    return tuple(prefilter_matches[alias] for alias in aliases)


def _two_hop_edge_matches(
    raw_rows: ASTCall, where_expr: Optional[str], first_alias: str, second_alias: str,
) -> Optional[_TwoHopMatches]:
    matches = _edge_equality_matches(raw_rows, where_expr, (first_alias, second_alias))
    return None if matches is None else (matches[0], matches[1])


def _two_hop_pattern_ops(
    raw_rows: ASTCall,
) -> Optional[Tuple[ASTNode, ASTEdge, ASTNode, ASTEdge, ASTNode]]:
    binding_ops = (raw_rows.params or {}).get("binding_ops")
    if not isinstance(binding_ops, list) or len(binding_ops) != 5:
        return None
    seed, first, middle, second, target = binding_ops
    if not all(isinstance(item, dict) for item in (seed, first, middle, second, target)):
        return None
    if not (
        seed.get("type") == "Node"
        and first.get("type") == "Edge"
        and middle.get("type") == "Node"
        and second.get("type") == "Edge"
        and target.get("type") == "Node"
        and first.get("hops") == 1
        and second.get("hops") == 1
        and first.get("to_fixed_point") is False
        and second.get("to_fixed_point") is False
    ):
        return None
    direction = first.get("direction")
    if direction not in ("forward", "reverse") or second.get("direction") != direction:
        return None
    for item in (seed, middle, target):
        if item.get("query") is not None:
            return None
    for item in (first, second):
        if item.get("source_node_match") or item.get("destination_node_match") or item.get("edge_query"):
            return None
    return (
        ASTNode.from_json(seed, validate=False),
        ASTEdge.from_json(first, validate=False),
        ASTNode.from_json(middle, validate=False),
        ASTEdge.from_json(second, validate=False),
        ASTNode.from_json(target, validate=False),
    )


def execute_seeded_lazy_single_hop(
    nodes: "pl.LazyFrame", edges: "pl.LazyFrame", n0: ASTNode, e1: ASTEdge, n2: ASTNode,
    select_items: Sequence[Tuple[str, str, str]], source: str, destination: str, node: str,
) -> Optional[Tuple["pl.DataFrame", "pl.DataFrame"]]:
    """Serve a seeded one-hop property projection; ``None`` declines to the general executor."""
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

    from graphistry.compute.gfql.lazy.engine.polars.nan_clean import _pl_nan_to_null
    nodes, edges = _pl_nan_to_null(nodes), _pl_nan_to_null(edges)  # NaN is missing: it must not pass n.v > 0
    used = set(node_schema.names()) | set(edge_schema.names())
    order_key = _fresh_temp_name(used, "__gfql_seeded_lazy_order__")
    from_key = _fresh_temp_name(used, "__gfql_seeded_lazy_from__")
    to_key = _fresh_temp_name(used, "__gfql_seeded_lazy_to__")
    seed_aliases = {
        prop: _fresh_temp_name(used, "__gfql_seeded_lazy_seed__")
        for _, side, prop in select_items
        if side == "seed" and prop != node
    }
    dst_aliases = {
        prop: _fresh_temp_name(used, "__gfql_seeded_lazy_dst__")
        for _, side, prop in select_items
        if side == "dst" and prop != node
    }
    edge_aliases = {
        prop: _fresh_temp_name(used, "__gfql_seeded_lazy_edge__")
        for _, side, prop in select_items if side == "edge"
    }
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
    from graphistry.compute.gfql.lazy.engine.polars.row_pipeline import _select_emits_temporal_constructor_text

    if _select_emits_temporal_constructor_text(output_frame):
        return None
    _record_native_lazy_projection()
    return output_frame, empty_edges


def _two_hop_top_rows(
    nodes: "pl.LazyFrame", second: "pl.LazyFrame", reused: "Optional[pl.LazyFrame]",
    hop1_edges: "pl.DataFrame", mid_ids: "pl.Series", to_key: str,
    from1: str, from2: str, to2: str, node: str,
    target_filter: Optional[Dict[str, object]], select_items: Sequence[Tuple[str, str, str]],
    edge_columns: Sequence[str], descending: bool, wanted: int,
) -> Optional["pl.DataFrame"]:
    """The first ``wanted`` rows per path in target-id order, counting paths per target instead of building them.

    ``second`` holds the second-hop edges leaving the middles; ``reused`` the seed self loops that one path may not
    walk twice. None declines (duplicate target ids); a frame without columns means no rows."""
    import polars as pl
    from graphistry.compute.gfql.lazy.engine.polars.predicates import filter_by_dict_polars

    taken = {to_key, node, *edge_columns, *(prop for _, _, prop in select_items)}
    paths = _fresh_temp_name(taken, "__gfql_two_hop_paths__")
    twice = _fresh_temp_name(taken | {paths}, "__gfql_two_hop_twice__")
    start = _fresh_temp_name(taken | {paths, twice}, "__gfql_two_hop_start__")

    first = (
        hop1_edges.join(mid_ids.to_frame(), on=to_key, how="semi")
        .group_by(to_key).agg(pl.len().cast(pl.Int64).alias(paths))
    )
    counts = (
        second.join(first.lazy(), left_on=from2, right_on=to_key)
        .group_by(pl.col(to2).alias(node)).agg(pl.col(paths).sum())
    )
    if reused is not None:
        minus = reused.group_by(pl.col(from1).alias(node)).agg(pl.len().cast(pl.Int64).alias(twice))
        counts = counts.join(minus, on=node, how="left").select(
            pl.col(node), (pl.col(paths) - pl.col(twice).fill_null(0)).alias(paths),
        ).filter(pl.col(paths) > 0)
    per_target = _collect(counts)
    if per_target.height == 0:
        return pl.DataFrame()

    columns = list(dict.fromkeys([node] + [prop for _, _, prop in select_items]))
    found = _collect(filter_lazy_by_ids(
        filter_by_dict_polars(nodes, target_filter), node, per_target.get_column(node),
    ).select(columns))
    if found.get_column(node).n_unique() != found.height:
        return None  # duplicate node ids multiply rows; the general path counts that
    ranked = (
        found.join(per_target, on=node)
        .sort(node, descending=descending)
        .with_columns((pl.col(paths).cum_sum() - pl.col(paths)).alias(start))
        .filter(pl.col(start) < wanted)
    )
    if ranked.height == 0:
        return pl.DataFrame()
    take = pl.min_horizontal(pl.col(paths), pl.lit(wanted) - pl.col(start))
    rows = ranked.select(pl.int_range(pl.len()).repeat_by(take).explode()).to_series()
    return ranked[rows].select([pl.col(prop).alias(output) for output, _, prop in select_items])


def execute_seeded_lazy_two_hop(
    graph: Plottable,
    n0: ASTNode, e1: ASTEdge, n1: ASTNode, e2: ASTEdge, n2: ASTNode,
    select_items: Sequence[Tuple[str, str, str]], source: str, destination: str, node: str,
    e1_match: Optional[Dict[str, Union[str, int, float, bool]]] = None,
    e2_match: Optional[Dict[str, Union[str, int, float, bool]]] = None,
    top_rows: Optional[Tuple[bool, int]] = None,
) -> Optional[Tuple["pl.DataFrame", "pl.DataFrame"]]:
    """Serve a seeded two-hop node projection with staged frontier pushdown.

    Distinct targets by default; with ``top_rows`` (descending, rows wanted), one row per path, ordered by the target
    id and cut."""
    import polars as pl
    from graphistry.compute.gfql_fast_paths import _empty_edges_with_alias_marker
    from graphistry.compute.gfql.lazy.engine.polars.predicates import filter_by_dict_polars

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
    def merged_edge_match(
        base: Optional[Dict[str, _TwoHopScalar]], extra: Optional[Dict[str, _TwoHopScalar]],
    ) -> Optional[Dict[str, _TwoHopScalar]]:
        combined = dict(base or {})
        for prop, value in (extra or {}).items():
            if prop in combined and combined[prop] != value:
                return None
            combined[prop] = value
        return combined

    e1_match_values = merged_edge_match(e1.edge_match, e1_match)
    e2_match_values = merged_edge_match(e2.edge_match, e2_match)
    if e1_match_values is None or e2_match_values is None:
        return None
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
    from2, to2 = (source, destination) if e2.direction == "forward" else (destination, source)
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

    from graphistry.compute.gfql.lazy.engine.polars.nan_clean import _pl_nan_to_null
    nodes, edges = _pl_nan_to_null(nodes), _pl_nan_to_null(edges)  # as in the one-hop route
    from_key = "__gfql_seeded_lazy_two_hop_from__"
    to_key = "__gfql_seeded_lazy_two_hop_to__"
    while from_key in node_schema.names() or from_key in edge_schema.names():
        from_key += "_"
    while to_key in node_schema.names() or to_key in edge_schema.names():
        to_key += "_"
    empty_edges = _empty_edges_with_alias_marker(
        pl.DataFrame(schema=dict(edge_schema)), e1._name, True
    )

    seed_rows = _collect(filter_by_dict_polars(nodes, n0.filter_dict).select(
        pl.col(node).alias(from_key)
    ))
    seed_ids = seed_rows.get_column(from_key).drop_nulls().unique()
    if seed_ids.len() == 0:
        return _empty_output(select_items, node_schema, edge_schema), empty_edges
    if top_rows is not None and seed_ids.len() != seed_rows.height:
        return None  # duplicate or null seed ids; rows per path are counted by the general path

    hop1_plan = filter_lazy_by_ids(
        filter_by_dict_polars(edges, e1_match_values).filter(
            pl.col(from1).is_not_null() & pl.col(to1).is_not_null()
        ),
        from1,
        seed_ids,
    ).select(pl.col(from1).alias(from_key), pl.col(to1).alias(to_key))
    hop1_edges = _collect(hop1_plan)
    if hop1_edges.height == 0:
        return _empty_output(select_items, node_schema, edge_schema), empty_edges
    loops = hop1_edges.filter(pl.col(from_key) == pl.col(to_key))
    if top_rows is None and loops.height:
        return None

    mid_ids = hop1_edges.get_column(to_key).drop_nulls().unique()
    mid_rows = _collect(filter_lazy_by_ids(
        filter_by_dict_polars(nodes, n1.filter_dict), node, mid_ids,
    ).select(pl.col(node).alias(to_key)))
    if mid_rows.height == 0:
        return _empty_output(select_items, node_schema, edge_schema), empty_edges
    mid_ids = mid_rows.get_column(to_key).drop_nulls().unique()

    if top_rows is not None:
        if mid_ids.len() != mid_rows.height:
            return None
        second = filter_by_dict_polars(edges, e2_match_values).filter(
            pl.col(from2).is_not_null() & pl.col(to2).is_not_null()
        )
        # within one MATCH a seed self loop is not walked twice; separate MATCH clauses may reuse it
        reused = None
        if loops.height and e1.relationship_scope == e2.relationship_scope:
            looped = loops.join(mid_ids.to_frame(), on=to_key, how="semi").get_column(to_key).unique()
            reused = filter_lazy_by_ids(
                filter_by_dict_polars(filter_by_dict_polars(edges, e1_match_values), e2_match_values)
                .filter(pl.col(from1) == pl.col(to1)),
                from1, looped,
            )
        ranked = _two_hop_top_rows(
            nodes, filter_lazy_by_ids(second, from2, mid_ids), reused, hop1_edges, mid_ids, to_key,
            from1, from2, to2, node, n2.filter_dict, select_items, edge_schema.names(), *top_rows,
        )
        if ranked is None:
            return None
        if ranked.width == 0:
            return _empty_output(select_items, node_schema, edge_schema), empty_edges
        return ranked, empty_edges

    target_rows = _collect(filter_lazy_by_ids(
        filter_by_dict_polars(edges, e2_match_values).filter(
            pl.col(from2).is_not_null() & pl.col(to2).is_not_null()
        ),
        from2,
        mid_ids,
    ).select(pl.col(to2)).unique())
    target_ids = target_rows.get_column(to2).drop_nulls().unique()
    if target_ids.len() == 0:
        return _empty_output(select_items, node_schema, edge_schema), empty_edges

    target_sources = list(dict.fromkeys(
        [node] + [prop for _, _, prop in select_items if prop != node]
    ))
    target_nodes = _collect(filter_lazy_by_ids(
        filter_by_dict_polars(nodes, n2.filter_dict), node, target_ids,
    ).select([pl.col(column) for column in target_sources]))
    if target_nodes.height == 0:
        return _empty_output(select_items, node_schema, edge_schema), empty_edges
    output_columns = []
    for output, _, prop in select_items:
        output_columns.append(pl.col(node if prop == node else prop).alias(output))
    output_frame = target_nodes.select(output_columns)
    from graphistry.compute.gfql.lazy.engine.polars.row_pipeline import _select_emits_temporal_constructor_text

    if _select_emits_temporal_constructor_text(output_frame):
        return None
    return output_frame, empty_edges


def try_execute_seeded_lazy_two_hop(
    base_graph: Plottable,
    compiled_query: "CompiledCypherQuery",
    physical_plan: "PhysicalPlan",
    *,
    engine: Union["EngineAbstract", str],
    policy: Optional["PolicyDict"],
    context: "ExecutionContext",
    start_nodes: Optional["DataFrameT"],
) -> Optional[Plottable]:
    from graphistry.Engine import Engine, EngineAbstract, resolve_engine
    import polars as pl

    if (
        policy is not None
        or start_nodes is not None
        or compiled_query.empty_result_row is not None
        or compiled_query.result_projection is not None
        or compiled_query.chain.where != []
        or resolve_engine(
            EngineAbstract(engine) if isinstance(engine, str) else engine, base_graph
        ) != Engine.POLARS
        or physical_plan.route not in ("same_path", "row_pipeline")
    ):
        return None
    extras = compiled_query.execution_extras
    if extras is not None and (
        extras.connected_match_join is not None or extras.connected_optional_match is not None
    ):
        return None
    nodes, edges = base_graph._nodes, base_graph._edges
    if isinstance(nodes, pl.DataFrame) and isinstance(edges, pl.DataFrame):
        from graphistry.compute.gfql.index.api import index_policy_may_serve

        if index_policy_may_serve(base_graph):
            return None  # an index policy or resident index serves the seeded hop on its own route
        # eager frames take the same frontier-pushdown route through zero-copy lazy views
        lazy_view = base_graph.bind()
        lazy_view._nodes, lazy_view._edges = nodes.lazy(), edges.lazy()
        base_graph, nodes, edges = lazy_view, lazy_view._nodes, lazy_view._edges
    node_column, source_column, destination_column = (
        base_graph._node, base_graph._source, base_graph._destination
    )
    if (
        not isinstance(nodes, pl.LazyFrame)
        or not isinstance(edges, pl.LazyFrame)
        or node_column is None
        or source_column is None
        or destination_column is None
    ):
        return None

    ops = list(compiled_query.chain.chain)
    suffix_ops: list = []
    raw_rows: Optional[ASTCall] = None
    raw_where: Optional[ASTCall] = None
    raw_select: Optional[ASTCall] = None
    where_expr: Optional[str] = None
    if (
        len(ops) >= 4
        and isinstance(ops[0], ASTCall) and ops[0].function == "rows"
        and isinstance(ops[1], ASTCall) and ops[1].function == "where_rows"
        and isinstance(ops[2], ASTCall) and ops[2].function == "select"
        and isinstance(ops[3], ASTCall) and ops[3].function in ("distinct", "order_by")
        and all(isinstance(op, ASTCall) and op.function in ("order_by", "skip", "limit") for op in ops[4:])
    ):
        raw_rows, raw_where, raw_select = ops[0], ops[1], ops[2]
        suffix_ops = ops[3:]
    elif (
        len(ops) >= 8
        and isinstance(ops[5], ASTCall) and ops[5].function == "rows"
        and isinstance(ops[6], ASTCall) and ops[6].function == "select"
        and isinstance(ops[7], ASTCall) and ops[7].function in ("distinct", "order_by")
    ):
        raw_rows, raw_select = ops[5], ops[6]
        suffix_ops = ops[7:]
    if raw_rows is None or raw_select is None or not suffix_ops:
        return None
    if any(
        not isinstance(op, ASTCall) or op.function not in ("distinct", "order_by", "skip", "limit")
        for op in suffix_ops
    ):
        return None
    functions = [op.function for op in suffix_ops]
    per_path = functions[0] != "distinct"
    if per_path and functions not in (["order_by", "limit"], ["order_by", "skip", "limit"]):
        return None

    pattern_ops = _two_hop_pattern_ops(raw_rows)
    if pattern_ops is None:
        return None
    seed_op, first_edge, middle_op, second_edge, target_op = pattern_ops
    # unnamed relationships are served too: the route never compares edge identities (a first-hop self loop declines below)
    first_alias = first_edge._name if first_edge._name is not None else "__gfql_unnamed_0__"
    second_alias = second_edge._name if second_edge._name is not None else "__gfql_unnamed_1__"
    if not isinstance(first_alias, str) or not isinstance(second_alias, str):
        return None
    if not first_edge.is_simple_single_hop() or not second_edge.is_simple_single_hop():
        return None
    if not (
        seed_op.filter_dict
        and any(not str(key).startswith("label__") for key in seed_op.filter_dict)
    ):
        return None

    rows_params = raw_rows.params or {}
    if (
        rows_params.get("table") != "nodes"
        or rows_params.get("source") is not None
        or rows_params.get("alias_endpoints") is not None
        or set(rows_params) - {
            "table", "binding_ops", "alias_prefilters", "attach_prop_aliases", "attach_prop_columns",
        }
    ):
        return None
    if raw_where is not None:
        where_params = raw_where.params or {}
        if set(where_params) != {"expr"} or not isinstance(where_params.get("expr"), str):
            return None
        where_expr = where_params["expr"]

    raw_items = (raw_select.params or {}).get("items")
    select_items: list = []
    if isinstance(raw_items, (list, tuple)) and target_op._name is not None:
        prefix = target_op._name + "."
        for item in raw_items:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                select_items = []
                break
            output, reference = map(str, item)
            if not reference.startswith(prefix):
                select_items = []
                break
            select_items.append((output, "dst", reference[len(prefix):]))
    if not select_items:
        return None

    edge_matches = _two_hop_edge_matches(
        raw_rows, where_expr, first_alias, second_alias
    )
    if edge_matches is None:
        return None

    top_rows: Optional[Tuple[bool, int]] = None
    if per_path:
        # Rows with the same target id are identical, so ordering by it first makes the cut well defined.
        keys = (suffix_ops[0].params or {}).get("keys") or []
        cuts = [(op.params or {}).get("value") for op in suffix_ops[1:]]
        id_outputs = {output for output, _, prop in select_items if prop == node_column}
        if (
            not keys
            or str(keys[0][0]).strip("`") not in id_outputs
            or not all(type(cut) is int and cut >= 0 for cut in cuts)
        ):
            return None
        top_rows = (str(keys[0][1]).lower() == "desc", sum(int(cut) for cut in cuts if cut is not None))

    two_hop_result = execute_seeded_lazy_two_hop(
        base_graph,
        seed_op, first_edge, middle_op, second_edge, target_op,
        select_items,
        source_column, destination_column, node_column,
        e1_match=edge_matches[0], e2_match=edge_matches[1], top_rows=top_rows,
    )
    if two_hop_result is None:
        return None
    from graphistry.compute.chain import chain as chain_impl

    two_hop_graph = base_graph.bind()
    two_hop_graph._nodes, two_hop_graph._edges = two_hop_result
    if suffix_ops:
        return chain_impl(
            two_hop_graph, suffix_ops, engine=engine, policy=policy, context=context
        )
    return two_hop_graph
