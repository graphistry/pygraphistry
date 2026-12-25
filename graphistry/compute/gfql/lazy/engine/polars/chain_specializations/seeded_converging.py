"""Staged CPU-Polars execution for seeded converging two-edge patterns."""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Optional, Sequence, Tuple, Union

from graphistry.Plottable import Plottable
from graphistry.compute.ast import ASTCall, ASTEdge, ASTNode, ASTObject
from graphistry.compute.gfql.lazy.engine.polars.chain_specializations.seeded_converging_counts import (
    count_paths, count_side, parse_count_suffix,
)
from graphistry.compute.gfql.lazy.engine.polars.chain_specializations.seeded_lazy import (
    carried_seed_ids_polars,
)
from graphistry.compute.gfql.lazy.engine.polars.hop_parquet import _filter_ids

_EdgeMatch = Dict[str, Union[str, int, float, bool]]
# Up to this many rows per eager input, starting the streaming engine costs more than the work it runs.
_SMALL_FRAME_ROWS = 100_000

if TYPE_CHECKING:
    import polars as pl
    from graphistry.compute.gfql.cypher.lowering import CompiledCypherQuery
    from graphistry.compute.gfql.ir.compilation import PhysicalPlan
    from graphistry.compute.execution_context import ExecutionContext
    from graphistry.compute.gfql.policy import PolicyDict
    from graphistry.compute.typing import DataFrameT
    from graphistry.Engine import EngineAbstract


def _empty_output(
    select_items: Sequence[Tuple[str, str, str]], node_schema: "pl.Schema",
) -> "pl.DataFrame":
    import polars as pl

    schema = {}
    for output, _, prop in select_items:
        schema[output] = node_schema.get(prop)
    return pl.DataFrame(schema=schema)


def _collect_frontier(plan: "pl.DataFrame | pl.LazyFrame", stream: bool = True) -> "pl.DataFrame":
    import polars as pl
    from graphistry.compute.gfql.lazy import (
        CollectProfile, CpuCollectSite, collect, collect_profile_mode,
    )

    if not isinstance(plan, pl.LazyFrame):
        return plan
    if not stream:
        return collect(plan, site=CpuCollectSite.DEFAULT)
    with collect_profile_mode(CollectProfile.OUT_OF_CORE):
        return collect(plan, site=CpuCollectSite.DEFAULT, engine="streaming")


def _edge_plan(
    edges: "pl.DataFrame | pl.LazyFrame", edge_match: Optional[_EdgeMatch], column: str, ids: "pl.Series",
    source: str, destination: str, source_alias: str, middle_alias: str,
    valid_sources: Optional["pl.DataFrame | pl.LazyFrame"] = None, source_key: Optional[str] = None,
) -> "pl.LazyFrame":
    import polars as pl
    from graphistry.compute.gfql.lazy.engine.polars.predicates import filter_by_dict_polars

    plan = _filter_ids(
        filter_by_dict_polars(edges.lazy(), edge_match).filter(
            pl.col(source).is_not_null() & pl.col(destination).is_not_null()
        ),
        column,
        ids,
    )
    if valid_sources is not None and source_key is not None:
        plan = plan.join(valid_sources.lazy().select(source_key), left_on=source, right_on=source_key, how="semi")
    return plan.select(
        pl.col(source).alias(source_alias),
        pl.col(destination).alias(middle_alias),
    )


def _edge_frontier(
    edges: "pl.DataFrame | pl.LazyFrame", edge_match: Optional[_EdgeMatch], column: str, ids: "pl.Series",
    source: str, destination: str, source_alias: str, middle_alias: str,
    valid_sources: Optional["pl.DataFrame | pl.LazyFrame"] = None, source_key: Optional[str] = None,
    stream: bool = True,
) -> "pl.DataFrame":
    return _collect_frontier(_edge_plan(
        edges, edge_match, column, ids, source, destination, source_alias,
        middle_alias, valid_sources, source_key,
    ), stream)


def _edges_matching_both(
    seed_edges: "pl.DataFrame", seed_match: Optional[_EdgeMatch], far_match: Optional[_EdgeMatch],
    edges: "pl.DataFrame | pl.LazyFrame", ids: "pl.Series", source: str, destination: str,
    source_alias: str, middle_alias: str, stream: bool = True,
) -> "pl.DataFrame":
    """The rows of ``seed_edges`` that the far relationship matches too: one edge that could fill both roles."""
    import polars as pl
    from graphistry.compute.gfql.lazy.engine.polars.predicates import filter_by_dict_polars

    seed, far = seed_match or {}, far_match or {}
    if seed == far:
        return seed_edges
    schema = edges.collect_schema()
    # Two different strings exclude each other only on text; a datetime has spellings, a list has members.
    if any(isinstance(seed[key], str) and isinstance(far[key], str) and seed[key] != far[key]
           and schema[key] in (pl.String, pl.Categorical, pl.Enum)
           for key in seed.keys() & far.keys()):
        return seed_edges.clear()
    return _edge_frontier(
        filter_by_dict_polars(edges.lazy(), seed_match), far_match, source, ids, source, destination,
        source_alias, middle_alias, stream=stream)


def _middles_with_two_edges(
    seed_edges: "pl.DataFrame", far_edges: "pl.DataFrame | pl.LazyFrame", both: "pl.DataFrame", middle: str,
) -> "pl.DataFrame":
    """Middles with a seed edge and a far edge that are different edges. Counts only: row numbers taken
    from separate reads of a lazy frame need not name the same edge."""
    import polars as pl

    far_counts = _collect_frontier(far_edges.group_by(middle).agg((pl.len() >= 2).alias("far_several")))
    seed_counts = seed_edges.group_by(middle).agg((pl.len() >= 2).alias("seed_several"))
    met = seed_counts.join(far_counts, on=middle)
    one_and_one = met.filter(~pl.col("seed_several") & ~pl.col("far_several")).join(both, on=middle, how="semi")
    return met.join(one_and_one, on=middle, how="anti").select(middle)


def _suffix_allowed(ops: Sequence[ASTObject]) -> bool:
    if not ops or not isinstance(ops[0], ASTCall) or ops[0].function != "distinct":
        return False
    state = {"order_by": False, "skip": False, "limit": False}
    for op in ops[1:]:
        if not isinstance(op, ASTCall) or op.function not in state or state[op.function]:
            return False
        if op.function == "skip" and (state["skip"] or state["limit"]):
            return False
        if op.function == "order_by" and (state["skip"] or state["limit"]):
            return False
        state[op.function] = True
    return True


def _project_items(
    raw_select: ASTCall, middle_alias: Optional[str], node_schema: "pl.Schema",
) -> Optional[list[Tuple[str, str, str]]]:
    items = (raw_select.params or {}).get("items")
    if not isinstance(items, (list, tuple)) or middle_alias is None:
        return None
    prefix = middle_alias + "."
    projected: list[Tuple[str, str, str]] = []
    for item in items:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            return None
        output, reference = map(str, item)
        if not reference.startswith(prefix):
            return None
        prop = reference[len(prefix):]
        if "." in prop or prop not in node_schema:
            return None
        projected.append((output, "dst", prop))
    return projected


def _count_query_ops(ops: Sequence[ASTObject]) -> list[ASTObject]:
    """A count query carries its pattern only inside ``rows(binding_ops=...)``; put it in front, as DISTINCT has it."""
    from graphistry.compute.ast import from_json

    rows_op = ops[0] if ops else None
    if not isinstance(rows_op, ASTCall) or rows_op.function != "rows" or parse_count_suffix(ops[1:]) is None:
        return list(ops)
    return [from_json(op, validate=False) for op in rows_op.params.get("binding_ops") or []] + list(ops)


def try_execute_seeded_converging_two_hop(
    base_graph: Plottable,
    compiled_query: "CompiledCypherQuery",
    physical_plan: "PhysicalPlan",
    *,
    engine: Union["EngineAbstract", str],
    policy: Optional["PolicyDict"],
    context: "ExecutionContext",
    start_nodes: Optional["DataFrameT"],
    unique_seeds: Optional[Tuple[str, "DataFrameT"]] = None,
) -> Optional[Plottable]:
    """Serve seeded converging patterns without materializing binding rows."""
    import polars as pl
    from graphistry.Engine import Engine, EngineAbstract, resolve_engine
    from graphistry.compute.predicates.is_in import IsIn
    from graphistry.compute.gfql.lazy.engine.polars.predicates import filter_by_dict_polars
    from graphistry.compute.gfql.lazy import ExecutionTarget, active_target
    from graphistry.compute.gfql_fast_paths import _empty_edges_with_alias_marker

    if (
        policy is not None
        or (start_nodes is not None and unique_seeds is None)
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
    node, source, destination = base_graph._node, base_graph._source, base_graph._destination
    if (
        nodes is None or edges is None
        or node is None or source is None or destination is None
        or not isinstance(nodes, (pl.DataFrame, pl.LazyFrame))
        or not isinstance(edges, (pl.DataFrame, pl.LazyFrame))
    ):
        return None
    ops = _count_query_ops(compiled_query.chain.chain)
    if len(ops) < 8 or not isinstance(ops[5], ASTCall) or ops[5].function != "rows":
        return None
    counts = parse_count_suffix(ops[6:])
    if counts is None and not _suffix_allowed(ops[7:]):
        return None
    a_op, e1_op, x_op, e2_op, b_op, rows_op, raw_select = ops[:7]
    if not (
        isinstance(a_op, ASTNode) and isinstance(e1_op, ASTEdge)
        and isinstance(x_op, ASTNode) and isinstance(e2_op, ASTEdge)
        and isinstance(b_op, ASTNode)
        and isinstance(rows_op, ASTCall) and rows_op.function == "rows"
        and isinstance(raw_select, ASTCall) and raw_select.function == ("select" if counts is None else "with_")
    ):
        return None
    if (
        active_target() == ExecutionTarget.GPU
        or e1_op.direction != "forward" or e2_op.direction != "reverse"
        or e1_op.to_fixed_point or e2_op.to_fixed_point
        or not e1_op.is_simple_single_hop() or not e2_op.is_simple_single_hop()
        or e1_op.source_node_match or e1_op.destination_node_match or e1_op.edge_query is not None
        or e2_op.source_node_match or e2_op.destination_node_match or e2_op.edge_query is not None
        or a_op.query is not None or x_op.query is not None or b_op.query is not None
        or a_op._name is None or x_op._name is None or b_op._name is None
        or len({a_op._name, x_op._name, b_op._name}) != 3
        or (e1_op._name is not None and e1_op._name == e2_op._name)
        or rows_op.params.get("table") != "nodes"
        or not {"table", "binding_ops"} <= set(rows_op.params)
        or not set(rows_op.params) <= {"table", "binding_ops", "attach_prop_aliases", "attach_prop_columns"}
    ):
        return None

    node_schema = nodes.collect_schema()
    edge_schema = edges.collect_schema()
    if node_schema[node] != edge_schema[source] or node_schema[node] != edge_schema[destination]:
        return None
    from graphistry.compute.gfql.lazy.engine.polars.nan_clean import _pl_nan_to_null
    if node_schema[node].is_float():  # the general path reads NaN as null, so NaN ids never connect
        nodes, edges = _pl_nan_to_null(nodes), _pl_nan_to_null(edges)
    may_repeat = e1_op.relationship_scope != e2_op.relationship_scope  # separate MATCH clauses may reuse a relationship
    used = set(node_schema.names()) | set(edge_schema.names())
    for alias in (a_op._name, x_op._name, b_op._name):
        if alias in used:
            return None
    for edge_alias in (e1_op._name, e2_op._name):
        if edge_alias is not None and edge_alias in edge_schema.names():
            return None
    for edge in (e1_op, e2_op):
        if any(prop not in edge_schema for prop in (edge.edge_match or {})):
            return None
    for node_op in (a_op, x_op, b_op):
        if any(prop not in node_schema for prop in (node_op.filter_dict or {})):
            return None
    side: Optional[str] = None
    select_items: list[Tuple[str, str, str]] = []
    if counts is None:
        select_items = _project_items(raw_select, x_op._name, node_schema) or []
        if not select_items:
            return None
    else:
        side = count_side(counts, node, x_op._name, b_op._name)
        if side is None:
            return None

    def selective_id(op: ASTNode) -> bool:
        filter_dict = op.filter_dict or {}
        predicate = filter_dict.get(node)
        if isinstance(predicate, IsIn) and predicate.options:
            return True
        return (
            isinstance(predicate, dict) and predicate.get("type") == "IsIn"
            and isinstance(predicate.get("options"), list) and bool(predicate["options"])
        )

    carried_a_ids: Optional[pl.Series] = None
    if unique_seeds is not None:
        if unique_seeds[0] != a_op._name:
            return None
        carried_a_ids = carried_seed_ids_polars(unique_seeds, node)
        if carried_a_ids is None:
            return None

    a_selective = carried_a_ids is not None or selective_id(a_op)
    b_selective = selective_id(b_op)
    if not a_selective and not b_selective:
        return None
    if counts is not None and (not a_selective or b_selective or b_op.filter_dict):
        return None

    from graphistry.compute.gfql.cypher.lowering import _fresh_temp_name

    temporary_names = set(used)
    a_key = _fresh_temp_name(temporary_names, "__gfql_converging_a__")
    b_key = _fresh_temp_name(temporary_names, "__gfql_converging_b__")
    mid_key = _fresh_temp_name(temporary_names, "__gfql_converging_x__")
    empty_edges = _empty_edges_with_alias_marker(
        pl.DataFrame(schema=dict(edge_schema)), e1_op._name, True
    )

    stream = not all(
        isinstance(frame, pl.DataFrame) and frame.height <= _SMALL_FRAME_ROWS for frame in (nodes, edges))

    def empty_result() -> Plottable:
        empty_graph = base_graph.bind()
        if counts is None:
            empty_graph._nodes = _empty_output(select_items, node_schema)
        else:
            empty_graph._nodes = pl.DataFrame(schema={
                output: node_schema[node] if source_name == counts.key_output else pl.Int64
                for output, source_name in counts.columns})
        empty_graph._edges = empty_edges
        return empty_graph

    def carried_a_rows(ids: pl.Series) -> Tuple[pl.DataFrame, pl.Series]:
        seed_frame = ids.to_frame(a_key)
        if not a_op.filter_dict:
            return seed_frame, ids
        passing = _collect_frontier(
            filter_by_dict_polars(nodes, a_op.filter_dict).select(pl.col(node).alias(a_key)), stream)
        matched = seed_frame.join(passing, on=a_key, how="semi")
        return matched, matched.get_column(a_key)

    if a_selective and b_selective:
        if carried_a_ids is not None:
            a_rows, a_ids = carried_a_rows(carried_a_ids)
        else:
            a_rows = _collect_frontier(filter_by_dict_polars(nodes, a_op.filter_dict).select(
                pl.col(node).alias(a_key)
            ))
            a_ids = a_rows.get_column(a_key).drop_nulls().unique()
        b_rows = _collect_frontier(filter_by_dict_polars(nodes, b_op.filter_dict).select(
            pl.col(node).alias(b_key)
        ))
        b_ids = b_rows.get_column(b_key).drop_nulls().unique()
        if a_ids.len() == 0 or b_ids.len() == 0:
            return empty_result()
        left_edges = _edge_frontier(
            edges, e1_op.edge_match, source, a_ids, source, destination,
            a_key, mid_key,
        )
        right_edges = _edge_frontier(
            edges, e2_op.edge_match, source, b_ids, source, destination,
            b_key, mid_key,
        )
        if left_edges.height == 0 or right_edges.height == 0:
            return empty_result()
        both = left_edges.clear() if may_repeat else _edges_matching_both(
            left_edges, e1_op.edge_match, e2_op.edge_match, edges, a_ids, source, destination, a_key, mid_key)
        entities = _middles_with_two_edges(
            left_edges, right_edges, both.join(b_ids.to_frame(b_key), left_on=a_key, right_on=b_key, how="semi"), mid_key)
    elif a_selective:
        if b_op.filter_dict:
            return None
        if carried_a_ids is not None:
            a_rows, a_ids = carried_a_rows(carried_a_ids)
        else:
            a_rows = _collect_frontier(filter_by_dict_polars(nodes, a_op.filter_dict).select(
                pl.col(node).alias(a_key)
            ))
            a_ids = a_rows.get_column(a_key).drop_nulls().unique()
        if a_ids.len() == 0:
            return empty_result()
        left_edges = _edge_frontier(
            edges, e1_op.edge_match, source, a_ids, source, destination,
            a_key, mid_key, stream=stream,
        )
        if left_edges.height == 0:
            return empty_result()
        if counts is not None and side is not None:
            if a_rows.height != a_ids.len():
                return None  # duplicate node ids multiply paths; the row pipeline counts that
            mids = left_edges.get_column(mid_key).unique()
            far_edges = _edge_frontier(
                edges, e2_op.edge_match, destination, mids, source, destination, b_key, mid_key, stream=stream)
            far_ids = far_edges.get_column(b_key).unique()
            far_nodes = _collect_frontier(
                _filter_ids(nodes.lazy(), node, far_ids).select(pl.col(node).alias(b_key)), stream)
            middle_nodes = _collect_frontier(_filter_ids(
                filter_by_dict_polars(nodes, x_op.filter_dict).lazy(), node, mids,
            ).select(pl.col(node).alias(mid_key)), stream)
            if (far_nodes.height != far_nodes.get_column(b_key).n_unique()
                    or middle_nodes.height != middle_nodes.get_column(mid_key).n_unique()):
                return None
            output = count_paths(
                side,
                left_edges.join(middle_nodes, on=mid_key, how="semi"),
                far_edges.join(far_nodes, on=b_key, how="semi").join(middle_nodes, on=mid_key, how="semi"),
                # no pair is one relationship twice when the two sit in separate clauses
                left_edges.clear() if may_repeat else _edges_matching_both(
                    left_edges, e1_op.edge_match, e2_op.edge_match, edges, a_ids, source, destination,
                    a_key, mid_key, stream=stream),
                counts, a_key, mid_key, b_key, temporary_names)
            result_graph = base_graph.bind()
            result_graph._nodes = output
            result_graph._edges = empty_edges
            return result_graph
        opposite_plan = _edge_plan(
            edges, e2_op.edge_match, destination, left_edges.get_column(mid_key).unique(),
            source, destination, b_key, mid_key,
            valid_sources=filter_by_dict_polars(nodes, b_op.filter_dict).select(node),
            source_key=node,
        )
        both = left_edges.clear() if may_repeat else _edges_matching_both(
            left_edges, e1_op.edge_match, e2_op.edge_match, edges, a_ids, source, destination, a_key, mid_key)
        entities = _middles_with_two_edges(left_edges, opposite_plan, both, mid_key)
    else:
        if a_op.filter_dict:
            return None
        b_rows = _collect_frontier(filter_by_dict_polars(nodes, b_op.filter_dict).select(
            pl.col(node).alias(b_key)
        ))
        b_ids = b_rows.get_column(b_key).drop_nulls().unique()
        if b_ids.len() == 0:
            return empty_result()
        right_edges = _edge_frontier(
            edges, e2_op.edge_match, source, b_ids, source, destination,
            b_key, mid_key,
        )
        if right_edges.height == 0:
            return empty_result()
        opposite_plan = _edge_plan(
            edges, e1_op.edge_match, destination, right_edges.get_column(mid_key).unique(),
            source, destination, a_key, mid_key,
            valid_sources=filter_by_dict_polars(nodes, a_op.filter_dict).select(node),
            source_key=node,
        )
        both = right_edges.clear() if may_repeat else _edges_matching_both(
            right_edges, e2_op.edge_match, e1_op.edge_match, edges, b_ids, source, destination, b_key, mid_key)
        entities = _middles_with_two_edges(right_edges, opposite_plan, both, mid_key)
    if entities.height == 0:
        return empty_result()

    target_plan = _filter_ids(
        filter_by_dict_polars(nodes, x_op.filter_dict).lazy(), node, entities.get_column(mid_key).unique(),
    )
    target_columns = list(dict.fromkeys(
        [node] + [prop for _, _, prop in select_items if prop != node]
    ))
    target_rows = _pl_nan_to_null(_collect_frontier(target_plan.select(
        [pl.col(prop).alias(mid_key if prop == node else prop) for prop in target_columns]
    )))
    if target_rows.height == 0:
        return empty_result()
    output_frame = target_rows.select([
        pl.col(mid_key if prop == node else prop).alias(output)
        for output, _, prop in select_items
    ])
    from graphistry.compute.gfql.lazy.engine.polars.projection import _columns_have_temporal_constructor_text

    if any(
        node_schema[prop] == pl.String
        and _columns_have_temporal_constructor_text(target_rows, [prop])
        for _, _, prop in select_items
    ):
        return None
    output_frame = output_frame.unique(subset=[output for output, _, _ in select_items], keep="first", maintain_order=True)
    skip_value: Optional[int] = None
    limit_value: Optional[int] = None
    for suffix in ops[6:]:
        if not isinstance(suffix, ASTCall):
            return None
        if suffix.function == "order_by":
            keys = suffix.params.get("keys", [])
            output_names = {output for output, _, _ in select_items}
            if not all(isinstance(key, str) and key in output_names for key, _ in keys):
                return None
            output_frame = output_frame.sort(
                [key for key, _ in keys],
                descending=[str(direction).lower() == "desc" for _, direction in keys],
                nulls_last=[str(direction).lower() != "desc" for _, direction in keys],
            )
        elif suffix.function == "skip":
            skip_value = suffix.params.get("value")
            if type(skip_value) is not int or skip_value < 0:
                return None
        elif suffix.function == "limit":
            limit_value = suffix.params.get("value")
            if type(limit_value) is not int or limit_value < 0:
                return None
    if skip_value is not None:
        output_frame = output_frame.slice(skip_value)
    if limit_value is not None:
        output_frame = output_frame.slice(0, limit_value if skip_value is None else limit_value)
    result_graph = base_graph.bind()
    result_graph._nodes = output_frame
    result_graph._edges = empty_edges
    return result_graph
