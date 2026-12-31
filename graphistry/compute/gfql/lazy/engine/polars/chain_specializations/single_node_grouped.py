"""Fused CPU-Polars execution for required single-node grouped aggregates."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Sequence, Tuple, Union

from graphistry.Plottable import Plottable
from graphistry.compute.ast import ASTCall, ASTNode, ASTObject

if TYPE_CHECKING:
    import polars as pl
    from graphistry.compute.gfql.cypher.lowering import CompiledCypherQuery
    from graphistry.compute.gfql.ir.compilation import PhysicalPlan
    from graphistry.compute.gfql.policy import PolicyDict
    from graphistry.compute.typing import DataFrameT
    from graphistry.Engine import EngineAbstract


def _suffix_plan(
    plan: "pl.LazyFrame", ops: Sequence[ASTObject], outputs: Sequence[str],
) -> Optional["pl.LazyFrame"]:
    import polars as pl
    from graphistry.compute.gfql_fast_paths import _reordered_outputs

    saw_skip = saw_limit = False
    for op in ops:
        reordered = _reordered_outputs(op, outputs) if op is ops[-1] else None
        if reordered is not None:
            return plan.select(reordered)
        if not isinstance(op, ASTCall) or op.function not in {"order_by", "skip", "limit"}:
            return None
        if op.function == "order_by":
            if saw_skip or saw_limit:
                return None
            keys = op.params.get("keys", [])
            if not keys:
                return None
            exprs: list[pl.Expr] = []
            descending: list[bool] = []
            for key in keys:
                if not isinstance(key, (list, tuple)) or len(key) != 2:
                    return None
                output, direction = key
                if not isinstance(output, str) or output not in outputs:
                    return None
                exprs.append(pl.col(output))
                descending.append(str(direction).lower() == "desc")
            nulls_last = [not value for value in descending]
            plan = plan.sort(exprs, descending=descending, nulls_last=nulls_last)
        elif op.function == "skip":
            if saw_skip or saw_limit:
                return None
            value = op.params.get("value")
            if type(value) is not int or value < 0:
                return None
            plan = plan.slice(value)
            saw_skip = True
        else:
            if saw_limit:
                return None
            value = op.params.get("value")
            if type(value) is not int or value < 0:
                return None
            plan = plan.slice(0, value)
            saw_limit = True
    return plan


def try_execute_single_node_grouped_aggregate(
    base_graph: Plottable,
    compiled_query: "CompiledCypherQuery",
    physical_plan: "PhysicalPlan",
    *,
    engine: Union["EngineAbstract", str],
    policy: Optional["PolicyDict"],
    start_nodes: Optional["DataFrameT"],
) -> Optional[Plottable]:
    """Fuse one required-node MATCH with native filter, group, and paging ops."""
    from graphistry.Engine import Engine, EngineAbstract, resolve_engine
    from graphistry.compute.gfql.lazy import ExecutionTarget, active_target, collect

    if (
        policy is not None or start_nodes is not None
        or compiled_query.empty_result_row is not None
        or compiled_query.result_projection is not None
        or compiled_query.optional_reentry
        or compiled_query.optional_projection_row_guard is not None
        or compiled_query.reentry_plan is not None
        or compiled_query.chain.where != []
        or resolve_engine(EngineAbstract(engine) if isinstance(engine, str) else engine, base_graph) != Engine.POLARS
        or physical_plan.route not in ("same_path", "row_pipeline")
        or active_target() == ExecutionTarget.GPU
    ):
        return None

    import polars as pl
    from graphistry.compute.gfql.lazy.engine.polars.nan_clean import _pl_nan_to_null
    from graphistry.compute.gfql.lazy.engine.polars.predicates import filter_by_dict_polars
    from graphistry.compute.gfql.lazy.engine.polars.projection import _columns_have_temporal_constructor_text
    from graphistry.compute.gfql.lazy.engine.polars.row_pipeline import lower_select_items

    extras = compiled_query.execution_extras
    if extras is not None and (
        extras.connected_match_join is not None or extras.connected_optional_match is not None
    ):
        return None
    nodes = base_graph._nodes
    node = base_graph._node
    if nodes is None or node is None or not isinstance(nodes, (pl.DataFrame, pl.LazyFrame)):
        return None
    ops = list(compiled_query.chain.chain)
    if len(ops) < 5 or not isinstance(ops[0], ASTNode):
        return None
    if isinstance(ops[4], ASTCall) and ops[4].function == "select":
        return None  # nothing orders or pages the groups before the projection
    node_op = ops[0]
    rows_op, projection_op, group_op = ops[1:4]
    if not (
        isinstance(rows_op, ASTCall) and isinstance(projection_op, ASTCall)
        and isinstance(group_op, ASTCall)
    ):
        return None
    if (
        node_op.query is not None or node_op._name is None
        or rows_op.function != "rows" or rows_op.params.get("table") != "nodes"
        or rows_op.params.get("source") != node_op._name
        or projection_op.function not in {"select", "with_"}
        or group_op.function != "group_by"
    ):
        return None
    alias = node_op._name
    node_schema = nodes.collect_schema()
    if node not in node_schema or alias in node_schema or any(column not in node_schema for column in (node_op.filter_dict or {})):
        return None
    items = projection_op.params.get("items")
    if not isinstance(items, list):
        return None
    source_plan = filter_by_dict_polars(_pl_nan_to_null(nodes.lazy()), node_op.filter_dict).lazy()
    lower_columns = list(node_schema.names()) + [alias]
    lowered = lower_select_items(items, lower_columns)
    if lowered is None:
        return None
    outputs: list[str] = []
    sources: dict[str, str] = {}
    alias_presence_outputs: set[str] = set()
    for item in items:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            return None
        output, expression = map(str, item)
        if expression == alias:
            source_prop = node
            alias_presence_outputs.add(output)
        elif expression.startswith(alias + ".") and expression[len(alias) + 1:]:
            source_prop = expression[len(alias) + 1:]
            if "." in source_prop:
                return None
        else:
            return None
        if output in outputs:
            return None
        if source_prop != node and source_prop not in node_schema:
            return None
        outputs.append(output)
        sources[output] = source_prop
    aggregate_columns = {
        str(aggregation[2]) for aggregation in (group_op.params or {}).get("aggregations", [])
        if isinstance(aggregation, (list, tuple)) and len(aggregation) == 3 and isinstance(aggregation[2], str)
    }
    if not aggregate_columns.issubset(outputs):
        return None
    plan = source_plan.select([
        pl.col(sources[output]).alias(output) for output in outputs
    ])

    keys = [str(key) for key in (group_op.params or {}).get("keys", [])]
    aggregations = (group_op.params or {}).get("aggregations", [])
    if not keys or any(key not in outputs for key in keys) or not isinstance(aggregations, list) or len(aggregations) != 1:
        return None
    aggregation = aggregations[0]
    if not isinstance(aggregation, (list, tuple)) or len(aggregation) not in {2, 3}:
        return None
    output_alias = str(aggregation[0])
    function = str(aggregation[1]).lower()
    operand = aggregation[2] if len(aggregation) == 3 else None
    if output_alias in outputs or function not in {"count"}:
        return None
    if function == "count" and (operand is None or operand == "*"):
        aggregate = pl.len().fill_null(0).alias(output_alias)
    elif isinstance(operand, str) and operand in alias_presence_outputs:
        aggregate = pl.len().fill_null(0).alias(output_alias)
    elif isinstance(operand, str) and operand in sources:
        aggregate = pl.col(operand).count().fill_null(0).alias(output_alias)
    else:
        return None
    order_calls = [
        op for op in ops[4:]
        if isinstance(op, ASTCall) and op.function == "order_by"
    ]
    covers_all_keys = bool(order_calls) and all(
        any(
            isinstance(key, (list, tuple)) and len(key) == 2 and key[0] == group_key
            for order_call in order_calls
            for key in (order_call.params or {}).get("keys", [])
        )
        for group_key in keys
    )
    plan = plan.group_by(keys, maintain_order=not covers_all_keys).agg(aggregate)
    grouped = collect(plan, engine="streaming")
    if any(
        grouped.schema[key] == pl.String and _columns_have_temporal_constructor_text(grouped, [key])
        for key in keys
    ):
        return None
    final_plan = _suffix_plan(grouped.lazy(), ops[4:], keys + [output_alias])
    if final_plan is None:
        return None
    result = base_graph.bind()
    result._nodes = collect(final_plan)
    return result
