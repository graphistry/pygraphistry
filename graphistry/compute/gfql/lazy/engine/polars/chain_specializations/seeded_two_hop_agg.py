"""Fused lazy Polars plans for seeded two-hop aggregates.

Two shapes are served on the CPU Polars target only:

- ``MATCH (a {id: ...})-[e1]->(b)-[e2]->(c) RETURN count(DISTINCT c.prop)``
  (one fused plan, relationship uniqueness enforced within a MATCH scope), and
- the filtered grouped count ``RETURN c2.id AS target, count(*) AS paths
  ORDER BY ... LIMIT ...`` over a seeded two-hop binding pattern.

Each entry point parses the lowered ops into a small immutable shape record,
validates the graph frames and metadata once, builds the lazy plan in one
place, and projects the single collected count frame. Anything outside the
exact validated shape declines (``None``) to the general pipeline.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple

from graphistry.Engine import Engine
from graphistry.Plottable import Plottable
from graphistry.compute.ast import ASTCall, ASTEdge, ASTNode, ASTObject
from graphistry.compute.chain import Chain

if TYPE_CHECKING:
    import polars as pl

_DISTINCT_INTERNAL_NAMES = (
    "__gfql_s2h_seed__", "__gfql_s2h_mid__", "__gfql_s2h_end__", "__gfql_s2h_val__",
    "__gfql_s2h_eid__", "__gfql_s2h_e1id__", "__gfql_s2h_e2id__",
)
_GROUPED_INTERNAL_NAMES = (
    "__gfql_s2h_n0__", "__gfql_s2h_n1__", "__gfql_s2h_n2__",
    "__gfql_s2h_eid__", "__gfql_s2h_e1__", "__gfql_s2h_e2__",
)


@dataclass(frozen=True)
class _DistinctShape:
    n0: ASTNode
    e1: ASTEdge
    n1: ASTNode
    e2: ASTEdge
    n2: ASTNode
    node_names: Tuple[str, str, str]
    out_alias: str
    stat_prop: str


@dataclass(frozen=True)
class _GroupedShape:
    n0: ASTNode
    e1: ASTEdge
    n1: ASTNode
    e2: ASTEdge
    n2: ASTNode
    node_names: Tuple[str, str, str]
    out_specs: Tuple[Tuple[str, str, str], ...]
    group_keys: Tuple[str, ...]
    agg_specs: Tuple[str, ...]
    order_keys: Tuple[Tuple[str, bool], ...]
    limit_value: Optional[int]


@dataclass(frozen=True)
class _PolarsFrames:
    nodes: "pl.DataFrame"
    edges: "pl.DataFrame"
    node_col: str
    src_col: str
    dst_col: str
    node_cols: FrozenSet[str]
    edge_cols: FrozenSet[str]


def _cpu_polars_target(requested_engine: Engine) -> bool:
    from graphistry.compute.gfql.lazy import ExecutionTarget, active_target

    return requested_engine is Engine.POLARS and active_target() != ExecutionTarget.GPU


def _grouped_count_deferred_to_index(base_graph: Plottable) -> bool:
    """The grouped plan scans the whole edge table, so it defers when the index policy may serve the query.

    The distinct count does not defer: the path it would fall back to lets one relationship fill both hops.
    """
    from graphistry.compute.gfql.index.api import index_policy_may_serve, record_fast_path_decision

    if not index_policy_may_serve(base_graph):
        return False
    record_fast_path_decision(
        path="seeded_typed_hop", served=False, reason="deferred to the index policy", engine=Engine.POLARS)
    return True


def _edge_sides(edge_op: ASTEdge, src_col: str, dst_col: str) -> Tuple[str, str]:
    return (src_col, dst_col) if edge_op.direction == "forward" else (dst_col, src_col)


def _edge_is_admissible(edge: ASTEdge) -> bool:
    return (
        edge.is_simple_single_hop()
        and edge.direction in ("forward", "reverse")
        and not edge.source_node_match
        and not edge.destination_node_match
        and edge.source_node_query is None
        and edge.destination_node_query is None
        and edge.edge_query is None
        and not edge.prune_to_endpoints
        and not edge.include_zero_hop_seed
    )


def _validate_pattern(
    n0: ASTNode, e1: ASTEdge, n1: ASTNode, e2: ASTEdge, n2: ASTNode,
) -> Optional[Tuple[str, str, str]]:
    n0_name, n1_name, n2_name = n0._name, n1._name, n2._name
    if not (
        isinstance(n0_name, str) and n0_name and isinstance(n1_name, str) and n1_name
        and isinstance(n2_name, str) and n2_name
    ):
        return None
    if len({n0_name, n1_name, n2_name}) != 3:
        return None
    for node_op in (n0, n1, n2):
        if node_op.query is not None:
            return None
        if node_op.filter_dict is not None and not isinstance(node_op.filter_dict, dict):
            return None
    n0_filter = n0.filter_dict
    if not isinstance(n0_filter, dict) or not any(
        not str(key).startswith("label__") for key in n0_filter
    ):
        return None
    for edge_op in (e1, e2):
        if edge_op.edge_match is not None and not isinstance(edge_op.edge_match, dict):
            return None
        if not _edge_is_admissible(edge_op):
            return None
    if e1._name is not None and e1._name == e2._name:
        return None
    return (n0_name, n1_name, n2_name)


def _has_label_filter(node_op: ASTNode) -> bool:
    filter_dict = node_op.filter_dict
    if not isinstance(filter_dict, dict):
        return False
    return any(
        isinstance(key, str) and key.startswith("label__") and value is True
        for key, value in filter_dict.items()
    )


def _has_label_destination_col(edge_op: ASTEdge, node_cols: FrozenSet[str]) -> Optional[str]:
    edge_match = edge_op.edge_match
    if not isinstance(edge_match, dict):
        return None
    edge_type = edge_match.get("type")
    if not isinstance(edge_type, str) or not edge_type.startswith("HAS_"):
        return None
    suffix = edge_type[len("HAS_"):]
    if suffix == "":
        return None
    label = "".join(part.capitalize() for part in suffix.split("_") if part)
    label_col = f"label__{label}"
    return label_col if label_col in node_cols else None


def _has_label_duplicate_guard(
    edge_op: ASTEdge, next_op: ASTNode, frames: _PolarsFrames, has_duplicate_ids: bool,
) -> bool:
    """Decline HAS_<Label> narrowing when reached duplicate node ids can collide."""
    if edge_op.direction != "forward" or _has_label_filter(next_op):
        return False
    if _has_label_destination_col(edge_op, frames.node_cols) is None:
        return False
    return has_duplicate_ids


def _node_ids_duplicated(nodes: "pl.DataFrame", node_col: str) -> bool:
    return bool(nodes.get_column(node_col).is_duplicated().any())


def _attached_columns_covered(
    attach: Mapping[str, Sequence[str]], edges: Sequence[ASTEdge],
) -> bool:
    """True when attached edge columns are non-empty and already constrained by each edge's match."""
    if not isinstance(attach, dict) or not attach:
        return False
    by_alias: Dict[str, ASTEdge] = {}
    for edge_op in edges:
        if isinstance(edge_op._name, str) and edge_op._name:
            by_alias[edge_op._name] = edge_op
    for alias, columns in attach.items():
        if not isinstance(alias, str) or alias not in by_alias:
            return False
        if not isinstance(columns, (list, tuple)):
            return False
        edge_match = by_alias[alias].edge_match
        enforced = edge_match if isinstance(edge_match, dict) else {}
        for column in columns:
            if not isinstance(column, str) or column not in enforced:
                return False
    return True


def _validate_polars_graph(
    base_graph: Plottable,
    *,
    node_aliases: Sequence[str],
    edge_ops: Sequence[ASTEdge],
) -> Optional[_PolarsFrames]:
    import polars as pl

    nodes = base_graph._nodes
    edges = base_graph._edges
    node_col, src_col, dst_col = base_graph._node, base_graph._source, base_graph._destination
    if not isinstance(nodes, pl.DataFrame) or not isinstance(edges, pl.DataFrame):
        return None
    if node_col is None or src_col is None or dst_col is None or src_col == dst_col:
        return None
    if node_col not in nodes.columns or src_col not in edges.columns or dst_col not in edges.columns:
        return None
    if nodes.schema[node_col] != edges.schema[src_col] or nodes.schema[node_col] != edges.schema[dst_col]:
        return None
    node_cols = frozenset(map(str, nodes.columns))
    edge_cols = frozenset(map(str, edges.columns))
    if any(alias in node_cols for alias in node_aliases):
        return None
    if any(edge_op._name in edge_cols for edge_op in edge_ops if edge_op._name is not None):
        return None
    return _PolarsFrames(
        nodes=nodes, edges=edges, node_col=node_col, src_col=src_col, dst_col=dst_col,
        node_cols=node_cols, edge_cols=edge_cols,
    )


def _project_result(base_graph: Plottable, plan: "pl.LazyFrame", edges: "pl.DataFrame") -> Plottable:
    from graphistry.compute.gfql.lazy import collect as _lazy_collect

    out = base_graph.bind()
    out._nodes = _lazy_collect(plan)
    out._edges = edges.head(0)
    return out


def _parse_distinct_projection(select_op: ASTCall, n2_name: str) -> Optional[str]:
    select_params = select_op.params
    if not isinstance(select_params, dict) or set(select_params) != {"items"}:
        return None
    raw_items = select_params.get("items")
    if not isinstance(raw_items, (list, tuple)) or len(raw_items) != 2:
        return None
    agg_ref: Optional[str] = None
    has_group_literal = False
    for item in raw_items:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            return None
        name, ref = item
        if name == "__cypher_group__" and ref == 1:
            has_group_literal = True
        elif name == "__cypher_agg__" and isinstance(ref, str):
            agg_ref = ref
        else:
            return None
    if not has_group_literal or agg_ref is None or "." not in agg_ref:
        return None
    ref_alias, stat_prop = agg_ref.split(".", 1)
    if ref_alias != n2_name or not stat_prop or "." in stat_prop:
        return None
    return stat_prop


def _parse_distinct_aggregate(group_op: ASTCall) -> Optional[str]:
    group_params = group_op.params
    if not isinstance(group_params, dict) or set(group_params) != {"keys", "aggregations"}:
        return None
    if group_params.get("keys") != ["__cypher_group__"]:
        return None
    raw_aggs = group_params.get("aggregations")
    if not isinstance(raw_aggs, list) or len(raw_aggs) != 1:
        return None
    agg = raw_aggs[0]
    if not isinstance(agg, (list, tuple)) or len(agg) != 3:
        return None
    out_alias, func, expr_alias = agg
    if (
        not isinstance(out_alias, str) or not out_alias or str(func).lower() != "count_distinct"
        or expr_alias != "__cypher_agg__"
    ):
        return None
    return out_alias


def _parse_distinct_final(final_op: ASTCall, out_alias: str) -> bool:
    final_params = final_op.params
    if not isinstance(final_params, dict) or set(final_params) != {"items"}:
        return False
    final_items = final_params.get("items")
    if not isinstance(final_items, (list, tuple)) or len(final_items) != 1:
        return False
    final_item = final_items[0]
    return (
        isinstance(final_item, (list, tuple)) and len(final_item) == 2
        and final_item[0] == out_alias and final_item[1] == out_alias
    )


def _parse_binding_ops_five(
    rows_op: ASTCall,
) -> Optional[Tuple[ASTNode, ASTEdge, ASTNode, ASTEdge, ASTNode]]:
    binding_ops = rows_op.params.get("binding_ops")
    if not isinstance(binding_ops, list) or len(binding_ops) != 5:
        return None
    from graphistry.compute.ast import from_json as ast_from_json

    parsed = [ast_from_json(op_json, validate=False) for op_json in binding_ops]
    n0, e1, n1, e2, n2 = parsed
    if not (
        isinstance(n0, ASTNode) and isinstance(e1, ASTEdge) and isinstance(n1, ASTNode)
        and isinstance(e2, ASTEdge) and isinstance(n2, ASTNode)
    ):
        return None
    return (n0, e1, n1, e2, n2)


def _parse_distinct_shape(chain: Chain) -> Optional[_DistinctShape]:
    ops = list(chain.chain)
    if chain.where or len(ops) not in (4, 9):
        return None
    if len(ops) == 4:
        rows_op, select_op, group_op, final_op = ops
        if not (
            isinstance(rows_op, ASTCall) and isinstance(select_op, ASTCall)
            and isinstance(group_op, ASTCall) and isinstance(final_op, ASTCall)
        ):
            return None
        if not (
            rows_op.function == "rows" and select_op.function in ("with_", "select")
            and group_op.function == "group_by" and final_op.function == "select"
        ):
            return None
        rows_params = rows_op.params
        if (
            not isinstance(rows_params, dict)
            or not set(rows_params) <= {"table", "binding_ops", "attach_prop_aliases", "attach_prop_columns"}
            or rows_params.get("table", "nodes") != "nodes"
        ):
            return None
        parsed = _parse_binding_ops_five(rows_op)
        if parsed is None:
            return None
        n0_op, e1_op, n1_op, e2_op, n2_op = parsed
        names = _validate_pattern(n0_op, e1_op, n1_op, e2_op, n2_op)
        if names is None:
            return None
        _, _, n2_name = names
        if "attach_prop_aliases" in rows_params:
            raw_apa = rows_params["attach_prop_aliases"]
            if not isinstance(raw_apa, (list, tuple)) or not raw_apa or any(a != n2_name for a in raw_apa):
                return None
        if "attach_prop_columns" in rows_params and not _attached_columns_covered(
            rows_params["attach_prop_columns"], (e1_op, e2_op),
        ):
            return None
    else:
        raw_n0, raw_e1, raw_n1, raw_e2, raw_n2, rows_op, select_op, group_op, final_op = ops
        if not (
            isinstance(raw_n0, ASTNode) and isinstance(raw_e1, ASTEdge) and isinstance(raw_n1, ASTNode)
            and isinstance(raw_e2, ASTEdge) and isinstance(raw_n2, ASTNode)
            and isinstance(rows_op, ASTCall) and isinstance(select_op, ASTCall)
            and isinstance(group_op, ASTCall) and isinstance(final_op, ASTCall)
        ):
            return None
        n0_op, e1_op, n1_op, e2_op, n2_op = raw_n0, raw_e1, raw_n1, raw_e2, raw_n2
        if not (
            rows_op.function == "rows" and select_op.function in ("with_", "select")
            and group_op.function == "group_by" and final_op.function == "select"
        ):
            return None
        rows_params = rows_op.params
        if not isinstance(rows_params, dict) or not set(rows_params) <= {"table", "source"}:
            return None
        if rows_params.get("table", "nodes") != "nodes":
            return None
        names = _validate_pattern(n0_op, e1_op, n1_op, e2_op, n2_op)
        if names is None:
            return None
        _, _, n2_name = names
        if rows_params.get("source") != n2_name:
            return None
    stat_prop = _parse_distinct_projection(select_op, n2_name)
    if stat_prop is None:
        return None
    out_alias = _parse_distinct_aggregate(group_op)
    if out_alias is None or not _parse_distinct_final(final_op, out_alias):
        return None
    return _DistinctShape(
        n0=n0_op, e1=e1_op, n1=n1_op, e2=e2_op, n2=n2_op, node_names=names,
        out_alias=out_alias, stat_prop=stat_prop,
    )


def _prepare_distinct_frames(
    base_graph: Plottable, shape: _DistinctShape,
) -> Optional[_PolarsFrames]:
    frames = _validate_polars_graph(
        base_graph, node_aliases=shape.node_names, edge_ops=(shape.e1, shape.e2),
    )
    if frames is None:
        return None
    if shape.stat_prop not in frames.node_cols:
        return None
    used = frames.node_cols | frames.edge_cols | {shape.out_alias}
    if any(name in used for name in _DISTINCT_INTERNAL_NAMES):
        return None
    has_duplicate_ids = _node_ids_duplicated(frames.nodes, frames.node_col)
    if _has_label_duplicate_guard(shape.e1, shape.n1, frames, has_duplicate_ids):
        return None
    if _has_label_duplicate_guard(shape.e2, shape.n2, frames, has_duplicate_ids):
        return None
    return frames


def _build_distinct_plan(shape: _DistinctShape, frames: _PolarsFrames) -> Optional["pl.LazyFrame"]:
    import polars as pl
    from graphistry.compute.gfql.lazy.engine.polars.predicates import filter_expr_by_dict_polars

    nodes, edges = frames.nodes, frames.edges
    node_col, src_col, dst_col = frames.node_col, frames.src_col, frames.dst_col
    (
        seed_key, mid_key, end_key, val_key, edge_id_col, e1_id_key, e2_id_key,
    ) = _DISTINCT_INTERNAL_NAMES
    n0_expr = filter_expr_by_dict_polars(nodes, shape.n0.filter_dict)
    if n0_expr is None:
        return None
    n1_expr = filter_expr_by_dict_polars(nodes, shape.n1.filter_dict) if shape.n1.filter_dict else None
    n2_expr = filter_expr_by_dict_polars(nodes, shape.n2.filter_dict) if shape.n2.filter_dict else None
    e1_expr = filter_expr_by_dict_polars(edges, shape.e1.edge_match) if shape.e1.edge_match else None
    e2_expr = filter_expr_by_dict_polars(edges, shape.e2.edge_match) if shape.e2.edge_match else None
    nodes_lf = nodes.lazy()
    seed_lf = nodes_lf.filter(n0_expr).select(pl.col(node_col).alias(seed_key))
    n1_lf = (nodes_lf if n1_expr is None else nodes_lf.filter(n1_expr)).select(node_col)
    n2_lf = nodes_lf if n2_expr is None else nodes_lf.filter(n2_expr)
    edges_lf = edges.lazy().with_row_index(edge_id_col)
    prev1, next1 = _edge_sides(shape.e1, src_col, dst_col)
    prev2, next2 = _edge_sides(shape.e2, src_col, dst_col)
    first_lf = edges_lf if e1_expr is None else edges_lf.filter(e1_expr)
    first_lf = first_lf.filter(pl.col(prev1).is_not_null() & pl.col(next1).is_not_null())
    first_lf = first_lf.join(seed_lf, left_on=prev1, right_on=seed_key, how="semi")
    first_lf = first_lf.select([
        pl.col(next1).alias(mid_key),
        pl.col(edge_id_col).alias(e1_id_key),
    ])
    first_lf = first_lf.join(n1_lf, left_on=mid_key, right_on=node_col, how="semi")
    second_lf = edges_lf if e2_expr is None else edges_lf.filter(e2_expr)
    second_lf = second_lf.filter(pl.col(prev2).is_not_null() & pl.col(next2).is_not_null())
    second_lf = second_lf.select([
        pl.col(prev2).alias(mid_key),
        pl.col(next2).alias(end_key),
        pl.col(edge_id_col).alias(e2_id_key),
    ])
    paths_lf = first_lf.join(second_lf, on=mid_key, how="inner")
    if shape.e1.relationship_scope == shape.e2.relationship_scope:
        paths_lf = paths_lf.filter(pl.col(e1_id_key) != pl.col(e2_id_key))
    if shape.stat_prop == node_col:
        ends_lf = paths_lf.select(pl.col(end_key)).join(
            n2_lf.select(node_col), left_on=end_key, right_on=node_col, how="semi"
        ).drop_nulls(end_key)
        return ends_lf.select(pl.col(end_key).n_unique().cast(pl.Int64).alias(shape.out_alias))
    value_expr = pl.col(shape.stat_prop)
    if nodes.schema[shape.stat_prop] in (pl.Float32, pl.Float64):
        value_expr = value_expr.fill_nan(None)
    lookup_lf = n2_lf.select([
        pl.col(node_col).alias(end_key), value_expr.alias(val_key),
    ])
    vals_lf = paths_lf.select(pl.col(end_key)).join(
        lookup_lf, on=end_key, how="inner"
    ).drop_nulls(val_key)
    return vals_lf.select(pl.col(val_key).n_unique().cast(pl.Int64).alias(shape.out_alias))


def _parse_grouped_rows(
    rows_op: ASTCall,
) -> Optional[Tuple[ASTNode, ASTEdge, ASTNode, ASTEdge, ASTNode]]:
    if rows_op.function != "rows":
        return None
    rows_params = rows_op.params
    if not isinstance(rows_params, dict):
        return None
    if not set(rows_params) <= {"table", "binding_ops", "attach_prop_columns"}:
        return None
    if rows_params.get("table", "nodes") != "nodes":
        return None
    return _parse_binding_ops_five(rows_op)


def _parse_grouped_select(
    select_op: ASTCall, aliases: Sequence[str],
) -> Optional[Tuple[Tuple[str, str, str], ...]]:
    select_params = select_op.params
    if (
        not isinstance(select_params, dict)
        or set(select_params) != {"items", "extend"}
        or select_params.get("extend") is not True
    ):
        return None
    raw_items = select_params.get("items")
    if not isinstance(raw_items, (list, tuple)) or not raw_items:
        return None
    out_specs: List[Tuple[str, str, str]] = []
    for item in raw_items:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            return None
        out_name, ref = item
        if not isinstance(out_name, str) or not isinstance(ref, str) or "." not in ref:
            return None
        ref_alias, prop = ref.split(".", 1)
        if ref_alias not in aliases or not prop or "." in prop:
            return None
        if any(out_name == existing for existing, _, _ in out_specs):
            return None
        out_specs.append((out_name, ref_alias, prop))
    return tuple(out_specs)


def _parse_grouped_aggregations(
    group_op: ASTCall,
    out_specs: Sequence[Tuple[str, str, str]],
) -> Optional[Tuple[Tuple[str, ...], Tuple[str, ...]]]:
    group_params = group_op.params
    if not isinstance(group_params, dict) or set(group_params) != {"keys", "aggregations"}:
        return None
    group_keys_raw = group_params.get("keys")
    if (
        not isinstance(group_keys_raw, list) or not group_keys_raw
        or not all(isinstance(key, str) for key in group_keys_raw)
    ):
        return None
    group_keys = tuple(group_keys_raw)
    out_names = {out_name for out_name, _, _ in out_specs}
    if any(key not in out_names for key in group_keys):
        return None
    raw_aggs = group_params.get("aggregations")
    if not isinstance(raw_aggs, list) or not raw_aggs:
        return None
    agg_specs: List[str] = []
    for agg in raw_aggs:
        if not isinstance(agg, (list, tuple)) or len(agg) != 2:
            return None
        agg_alias, func = agg
        if not isinstance(agg_alias, str) or not agg_alias or str(func).lower() != "count":
            return None
        if agg_alias in group_keys or agg_alias in agg_specs or agg_alias in out_names:
            return None
        agg_specs.append(agg_alias)
    return group_keys, tuple(agg_specs)


def _parse_grouped_suffix(
    tail: Sequence[ASTObject],
    group_keys: Tuple[str, ...],
    agg_specs: Tuple[str, ...],
) -> Optional[Tuple[Tuple[Tuple[str, bool], ...], Optional[int]]]:
    order_keys: List[Tuple[str, bool]] = []
    allowed_order_names = set(group_keys) | set(agg_specs)
    limit_value: Optional[int] = None
    order_seen = False
    for op in tail:
        if not isinstance(op, ASTCall):
            return None
        params = op.params
        if not isinstance(params, dict):
            return None
        if op.function == "order_by" and not order_seen and limit_value is None:
            if set(params) != {"keys"}:
                return None
            raw_order = params.get("keys")
            if not isinstance(raw_order, list) or not raw_order:
                return None
            for item in raw_order:
                if (
                    not isinstance(item, (list, tuple)) or len(item) != 2
                    or not isinstance(item[0], str)
                ):
                    return None
                key_name, direction = item
                direction_l = str(direction).lower()
                if (
                    key_name not in allowed_order_names
                    or key_name in {key for key, _ in order_keys}
                    or direction_l not in ("asc", "ascending", "desc", "descending")
                ):
                    return None
                order_keys.append((key_name, direction_l in ("desc", "descending")))
            order_seen = True
        elif op.function == "limit" and limit_value is None:
            if set(params) != {"value"}:
                return None
            raw_limit = params.get("value")
            if not isinstance(raw_limit, int) or isinstance(raw_limit, bool) or raw_limit < 0:
                return None
            limit_value = raw_limit
        else:
            return None
    if not order_keys or not set(group_keys).issubset({key for key, _ in order_keys}):
        return None
    return tuple(order_keys), limit_value


def _parse_grouped_shape(ops: Sequence[ASTObject]) -> Optional[_GroupedShape]:
    if len(ops) < 3 or len(ops) > 5:
        return None
    rows_op, select_op, group_op = ops[0], ops[1], ops[2]
    if not (
        isinstance(rows_op, ASTCall) and isinstance(select_op, ASTCall)
        and isinstance(group_op, ASTCall)
    ):
        return None
    if select_op.function not in ("with_", "select") or group_op.function != "group_by":
        return None
    parsed = _parse_grouped_rows(rows_op)
    if parsed is None:
        return None
    n0, e1, n1, e2, n2 = parsed
    names = _validate_pattern(n0, e1, n1, e2, n2)
    if names is None:
        return None
    if "attach_prop_columns" in rows_op.params and not _attached_columns_covered(
        rows_op.params["attach_prop_columns"], (e1, e2),
    ):
        return None
    out_specs = _parse_grouped_select(select_op, names)
    if out_specs is None:
        return None
    aggregations = _parse_grouped_aggregations(group_op, out_specs)
    if aggregations is None:
        return None
    group_keys, agg_specs = aggregations
    suffix = _parse_grouped_suffix(ops[3:], group_keys, agg_specs)
    if suffix is None:
        return None
    order_keys, limit_value = suffix
    return _GroupedShape(
        n0=n0, e1=e1, n1=n1, e2=e2, n2=n2, node_names=names, out_specs=out_specs,
        group_keys=group_keys, agg_specs=agg_specs, order_keys=order_keys,
        limit_value=limit_value,
    )


def _prepare_grouped_frames(
    base_graph: Plottable, shape: _GroupedShape,
) -> Optional[_PolarsFrames]:
    import polars as pl
    from graphistry.compute.gfql.lazy.engine.polars.dtypes import is_stringlike

    frames = _validate_polars_graph(
        base_graph, node_aliases=shape.node_names, edge_ops=(shape.e1, shape.e2),
    )
    if frames is None:
        return None
    used = (
        frames.node_cols | frames.edge_cols
        | {out_name for out_name, _, _ in shape.out_specs}
        | set(shape.group_keys) | set(shape.agg_specs)
    )
    if any(name in used for name in _GROUPED_INTERNAL_NAMES):
        return None
    for _, _, prop in shape.out_specs:
        if prop not in frames.node_cols:
            return None
        prop_dtype = frames.nodes.schema[prop]
        if is_stringlike(prop_dtype) and prop_dtype != pl.String:
            return None
    has_duplicate_ids = _node_ids_duplicated(frames.nodes, frames.node_col)
    if _has_label_duplicate_guard(shape.e1, shape.n1, frames, has_duplicate_ids):
        return None
    if _has_label_duplicate_guard(shape.e2, shape.n2, frames, has_duplicate_ids):
        return None
    return frames


def _alias_projection(
    alias_name: str, key_name: str, out_specs: Sequence[Tuple[str, str, str]], node_col: str,
) -> List["pl.Expr"]:
    import polars as pl

    return [pl.col(node_col).alias(key_name)] + [
        pl.col(prop).alias(out_name)
        for out_name, ref_alias, prop in out_specs
        if ref_alias == alias_name
    ]


def _build_grouped_plan(shape: _GroupedShape, frames: _PolarsFrames) -> Optional["pl.LazyFrame"]:
    import polars as pl
    from graphistry.compute.gfql.agg_types import polars_conform_agg_dtype
    from graphistry.compute.gfql.lazy.engine.polars.predicates import filter_expr_by_dict_polars

    nodes, edges = frames.nodes, frames.edges
    node_col, src_col, dst_col = frames.node_col, frames.src_col, frames.dst_col
    (
        n0_key, n1_key, n2_key, edge_id_col, e1_id_col, e2_id_col,
    ) = _GROUPED_INTERNAL_NAMES
    n0_name, n1_name, n2_name = shape.node_names
    n0_expr = filter_expr_by_dict_polars(nodes, shape.n0.filter_dict)
    if n0_expr is None:
        return None
    n1_expr = filter_expr_by_dict_polars(nodes, shape.n1.filter_dict) if shape.n1.filter_dict else None
    n2_expr = filter_expr_by_dict_polars(nodes, shape.n2.filter_dict) if shape.n2.filter_dict else None
    e1_expr = filter_expr_by_dict_polars(edges, shape.e1.edge_match) if shape.e1.edge_match else None
    e2_expr = filter_expr_by_dict_polars(edges, shape.e2.edge_match) if shape.e2.edge_match else None
    nodes_lf = nodes.lazy()
    n0_lf = nodes_lf.filter(n0_expr).select(
        _alias_projection(n0_name, n0_key, shape.out_specs, node_col))
    n1_lf = (nodes_lf if n1_expr is None else nodes_lf.filter(n1_expr)).select(
        _alias_projection(n1_name, n1_key, shape.out_specs, node_col))
    n2_lf = (nodes_lf if n2_expr is None else nodes_lf.filter(n2_expr)).select(
        _alias_projection(n2_name, n2_key, shape.out_specs, node_col))
    prev1, next1 = _edge_sides(shape.e1, src_col, dst_col)
    prev2, next2 = _edge_sides(shape.e2, src_col, dst_col)
    edges_lf = edges.lazy().with_row_index(edge_id_col)
    first_lf = edges_lf if e1_expr is None else edges_lf.filter(e1_expr)
    first_lf = first_lf.filter(pl.col(prev1).is_not_null() & pl.col(next1).is_not_null())
    first_cols = [
        pl.col(next1).alias(n1_key),
        pl.col(edge_id_col).alias(e1_id_col),
    ] + [
        pl.col(out_name) for out_name, ref_alias, _ in shape.out_specs if ref_alias == n0_name
    ]
    first_lf = first_lf.join(n0_lf, left_on=prev1, right_on=n0_key, how="inner").select(first_cols)
    work_lf = first_lf.join(n1_lf, on=n1_key, how="inner")
    second_lf = edges_lf if e2_expr is None else edges_lf.filter(e2_expr)
    second_lf = second_lf.filter(pl.col(prev2).is_not_null() & pl.col(next2).is_not_null())
    second_lf = second_lf.select([
        pl.col(prev2).alias(n1_key),
        pl.col(next2).alias(n2_key),
        pl.col(edge_id_col).alias(e2_id_col),
    ])
    may_repeat = shape.e1.relationship_scope != shape.e2.relationship_scope
    work_lf = work_lf.join(second_lf, on=n1_key, how="inner")
    if not may_repeat:
        work_lf = work_lf.filter(pl.col(e1_id_col) != pl.col(e2_id_col))
    work_lf = work_lf.join(n2_lf, on=n2_key, how="inner")
    agg_exprs = [
        polars_conform_agg_dtype(pl.len(), "count", None, agg_alias) for agg_alias in shape.agg_specs
    ]
    out_lf = work_lf.group_by(list(shape.group_keys), maintain_order=True).agg(agg_exprs)
    out_lf = out_lf.sort(
        [key for key, _ in shape.order_keys],
        descending=[desc for _, desc in shape.order_keys],
        nulls_last=[not desc for _, desc in shape.order_keys],
    )
    if shape.limit_value is not None:
        out_lf = out_lf.head(shape.limit_value)
    return out_lf


def seeded_two_hop_distinct_count_polars(
    base_graph: Plottable,
    chain: Chain,
    *,
    requested_engine: Engine,
) -> Optional[Plottable]:
    """Fused lazy Polars plan for a seeded two-hop count(DISTINCT property)."""
    if not _cpu_polars_target(requested_engine):
        return None
    shape = _parse_distinct_shape(chain)
    if shape is None:
        return None
    frames = _prepare_distinct_frames(base_graph, shape)
    if frames is None:
        return None
    plan = _build_distinct_plan(shape, frames)
    if plan is None:
        return None
    return _project_result(base_graph, plan, frames.edges)


def seeded_two_hop_grouped_aggregate_polars(
    base_graph: Plottable,
    ops: Sequence[ASTObject],
    *,
    requested_engine: Engine,
) -> Optional[Plottable]:
    """Fused lazy Polars plan for a seeded two-hop grouped count."""
    if not _cpu_polars_target(requested_engine):
        return None
    shape = _parse_grouped_shape(list(ops))
    if shape is None or _grouped_count_deferred_to_index(base_graph):
        return None
    frames = _prepare_grouped_frames(base_graph, shape)
    if frames is None:
        return None
    plan = _build_grouped_plan(shape, frames)
    if plan is None:
        return None
    return _project_result(base_graph, plan, frames.edges)


# Backward-compatible aliases for the names previously defined in gfql_fast_paths.
_seeded_two_hop_distinct_count_polars = seeded_two_hop_distinct_count_polars
_seeded_two_hop_grouped_aggregate_polars = seeded_two_hop_grouped_aggregate_polars
