"""Index-driven fixed-hop connected binding rows.

This module is deliberately semantic rather than query-shaped: it recognizes a
small, exact subset of alternating node/edge ASTs and returns a same-engine path
bag, or ``None`` before visible mutation when the resident indexes, semantics,
or cost are unsuitable. Canonical row builders remain responsible for property
attachment and every suffix operation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from numbers import Integral
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union, cast

from graphistry.Engine import Engine, df_concat
from graphistry.Plottable import Plottable
from graphistry.compute.typing import ArrayLike, ArrayNamespace, DataFrameT
from graphistry.compute.util import generate_safe_column_name_from
from graphistry.compute.gfql.identifiers import WALK_CURRENT_COL
from graphistry.compute.gfql.edge_alias_endpoints import edge_alias_endpoint_plan
from graphistry.compute.gfql.same_path_types import EDGE_IDENTITY_COLUMN, carries_edge_identity

from .api import (
    _record_indexed_traversal,
    _trace_active,
    get_index_policy,
    get_registry,
)
from graphistry.compute.dataframe.join import (
    plan_path_ordered_expand_join,
    semijoin_by_column,
)

from .cost import cost_gate_frac
from .engine_arrays import array_namespace, col_to_array, sorted_unique, take_rows
from .lookup import (
    _align_query,
    lookup_degree,
    lookup_edge_rows,
    lookup_node_rows,
)
from .registry import (
    EDGE_IN_ADJ,
    EDGE_OUT_ADJ,
    NODE_ID,
    AdjacencyIndex,
    GfqlIndexRegistry,
    NodeIdIndex,
    NodePropIndex,
)
from .traverse import _indices_for_direction


_CURRENT = WALK_CURRENT_COL
_FROM = "__gfql_ib_from__"
_TO = "__gfql_ib_to__"
_PATH_ORD = "__gfql_ib_path_ord__"
_EDGE_ORD = "__gfql_ib_edge_ord__"
_ORIENT_ORD = "__gfql_ib_orient_ord__"
_LEFT_N = "__gfql_ib_left_n__"
_RIGHT_N = "__gfql_ib_right_n__"
_ROW_POS = "__gfql_ib_row_pos__"
_INTERNAL = {
    _CURRENT, _FROM, _TO, _PATH_ORD, _EDGE_ORD, _ORIENT_ORD,
    _LEFT_N, _RIGHT_N, _ROW_POS,
}


@dataclass(frozen=True)
class IndexedBindingsState:
    """A complete fixed-hop path bag ready for canonical materialization."""

    state: DataFrameT
    alias_frames: Dict[str, DataFrameT]
    engine: Engine
    hop_count: int
    estimated_rows: int
    edge_template: Optional[DataFrameT] = None
    admission_details: List[Dict[str, object]] = field(default_factory=list)


def _plain_scalar_filter(value: Any) -> bool:
    from graphistry.compute.filter_by_dict import _is_membership_filter_value
    from graphistry.compute.predicates.ASTPredicate import ASTPredicate

    return (
        value is not None
        and not isinstance(value, (ASTPredicate, dict))
        and not _is_membership_filter_value(value)
    )


def _membership_seed_ids(value: object) -> Optional[List[int]]:
    """The integral ids a membership filter on the node-id column names, else None."""
    from graphistry.compute.filter_by_dict import _is_membership_filter_value
    from graphistry.compute.predicates.ASTPredicate import ASTPredicate
    from graphistry.compute.predicates.is_in import IsIn

    if type(value) is IsIn:  # A subclass can enforce conditions beyond membership.
        options = list(value.options)
    elif not isinstance(value, ASTPredicate) and _is_membership_filter_value(value):
        options = list(value)  # type: ignore[call-overload]  # _is_membership_filter_value admits only iterables
    else:
        return None
    ids: List[int] = []
    for option in options:
        if isinstance(option, bool) or not isinstance(option, Integral):
            return None
        ids.append(int(option))
    return sorted(set(ids))


def _seed_filter_dict(value: object, node_id: str) -> bool:
    """The first op's filter: non-empty plain scalars, where the node-id key may also be a membership set."""
    if not isinstance(value, Mapping) or not value:
        return False
    return all(
        isinstance(key, str)
        and (_plain_scalar_filter(item) or (key == node_id and _membership_seed_ids(item) is not None))
        for key, item in value.items()
    )


def _simple_filter_dict(value: Any, *, allow_empty: bool = True) -> bool:
    if value is None:
        return allow_empty
    return (
        isinstance(value, Mapping)
        and (allow_empty or bool(value))
        and all(isinstance(key, str) and _plain_scalar_filter(item)
                for key, item in value.items())
    )


_HOP_EDGE_PREFIX = "__gfql_ib_hop_edge_"


def _edge_matches_disjoint(
    left: Optional[Mapping[str, object]], right: Optional[Mapping[str, object]],
) -> bool:
    """True when no edge can satisfy both hops: a shared ``edge_match`` key with distinct values.

    Only same-type ``str`` or non-bool ``int`` values count, so ``True``/``1`` and NaN
    never prove disjointness.
    """
    left_match: Mapping[str, object] = left or {}
    right_match: Mapping[str, object] = right or {}
    for key, value in left_match.items():
        other = right_match.get(key)
        if (
            key in right_match
            and type(value) is type(other)
            and isinstance(value, (str, int))
            and not isinstance(value, bool)
            and value != other
        ):
            return True
    return False


def _hops_may_share_edges(ops: Sequence[Any]) -> bool:
    """Whether two edge steps of a pattern could bind the same relationship."""
    edge_steps = [(op.edge_match, op.relationship_scope) for op in ops[1::2]]
    return any(
        left_scope == right_scope
        and not _edge_matches_disjoint(left_match, right_match)
        for i, (left_match, left_scope) in enumerate(edge_steps)
        for right_match, right_scope in edge_steps[i + 1:]
    )


def _drop_reused_edges(state: DataFrameT, hop_col: str, earlier: Sequence[str], engine: Engine) -> DataFrameT:
    """Cypher relationship uniqueness: drop paths whose new hop reuses an earlier hop's edge."""
    if not earlier:
        return state
    if engine == Engine.POLARS:
        import polars as pl

        keep = pl.all_horizontal([pl.col(hop_col) != pl.col(col) for col in earlier])
        return state.filter(keep)
    mask = state[hop_col] != state[earlier[0]]
    for col in earlier[1:]:
        mask &= state[hop_col] != state[col]
    return state.loc[mask].reset_index(drop=True)


def _integer_index(index: Union[AdjacencyIndex, NodeIdIndex, NodePropIndex]) -> bool:
    """Whether an index's keys (and, for adjacency, its neighbor ids) are integral.

    The vectorized gather promotes dtypes rather than narrowing, so non-integral
    keys are declined rather than risking a lossy compare.
    """
    key_ok = index.keys_sorted.dtype.kind in ("i", "u")
    if isinstance(index, NodeIdIndex) and index.source_ref is not None:
        key_ok = key_ok and index.n_nodes == len(index.source_ref)
    if not isinstance(index, AdjacencyIndex):
        return key_ok
    return key_ok and index.other_values.dtype.kind in ("i", "u")


def _filter_compatible(frame: DataFrameT, filter_dict: Optional[dict]) -> bool:
    """Cheap schema/type parity gate; decline so canonical filtering raises."""
    if not filter_dict:
        return True
    from graphistry.compute.filter_by_dict import (
        _is_numeric_dtype_safe,
        _is_string_dtype_safe,
        resolve_filter_column_or_absent,
    )

    try:
        for col, value in filter_dict.items():
            resolved_pair = resolve_filter_column_or_absent(frame, col, value)
            if resolved_pair is None:
                return False  # absent name; the canonical path applies the 3VL verdict (#1916)
            resolved, resolved_value = resolved_pair
            series = (
                frame.get_column(resolved)
                if "polars" in type(frame).__module__
                else frame[resolved]
            )
            dtype = series.dtype
            if _is_numeric_dtype_safe(dtype) and isinstance(resolved_value, str):
                return False
            if (
                _is_string_dtype_safe(dtype)
                and isinstance(resolved_value, (int, float))
                and not isinstance(resolved_value, bool)
            ):
                return False
        return True
    except (AttributeError, KeyError, TypeError, ValueError):
        return False


def _filter_frame(
    frame: DataFrameT, filter_dict: Optional[dict], engine: Engine,
) -> DataFrameT:
    if engine == Engine.POLARS:
        from graphistry.compute.gfql.lazy.engine.polars.predicates import (
            filter_by_dict_polars,
        )

        # frame is DataFrameT (engine-neutral); on this branch it IS a polars frame,
        # which the helper's constrained TypeVar cannot see through the alias
        return cast(DataFrameT, filter_by_dict_polars(frame, filter_dict))
    from graphistry.compute.filter_by_dict import filter_by_dict

    return filter_by_dict(frame, filter_dict, engine)  # type: ignore[arg-type]


def _with_marker(frame: DataFrameT, name: Optional[str], engine: Engine) -> DataFrameT:
    if not isinstance(name, str):
        return frame
    if engine == Engine.POLARS:
        # Native Polars intentionally omits pandas' alias-marker residue.
        return frame
    return cast(DataFrameT, frame.assign(**{name: True}))


def _take_filtered_rows(
    frame: DataFrameT,
    positions: ArrayLike,
    filter_dict: Optional[dict],  # hygiene-ok: bare-generic -- the filter dict `_filter_frame` takes, passed through unchanged
    engine: Engine,
) -> DataFrameT:
    """``_filter_frame(take_rows(frame, positions))`` with the predicate evaluated first.

    The wide gather-then-filter pays the filter across every column; evaluating the
    UNCHANGED filter on just the predicate columns (plus a row-position column)
    and gathering the survivors is the same rows in the same order. Absent
    predicate columns keep the wide path so its 3VL verdict is unchanged.
    """
    columns = set(map(str, frame.columns))
    if not filter_dict or any(str(col) not in columns for col in filter_dict):
        return _filter_frame(take_rows(frame, positions, engine), filter_dict, engine)
    predicate_cols = list(filter_dict)
    if engine == Engine.POLARS:
        narrow = frame.select(predicate_cols)
    else:
        narrow = frame[predicate_cols]
    narrow = take_rows(narrow, positions, engine)
    narrow = _with_positions(narrow, _ROW_POS, positions, engine)
    kept = _filter_frame(narrow, filter_dict, engine)
    if int(kept.shape[0]) == int(narrow.shape[0]):
        return take_rows(frame, positions, engine)
    return take_rows(frame, col_to_array(kept, _ROW_POS, engine), engine)


def _covers_ids(
    frame: DataFrameT, column: str, ids: ArrayLike, engine: Engine, xp: ArrayNamespace,
) -> bool:
    """Whether ``frame[column]`` (a gather by ``ids``) still holds EVERY id in ``ids``."""
    found = sorted_unique(xp, col_to_array(frame, column, engine))
    return int(found.shape[0]) == int(ids.shape[0])


def _with_positions(
    frame: DataFrameT, name: str, positions: ArrayLike, engine: Engine,
) -> DataFrameT:
    if engine == Engine.POLARS:
        import numpy as np
        import polars as pl

        return cast(
            DataFrameT,
            frame.with_columns(pl.Series(name, np.asarray(positions))),
        )
    return cast(DataFrameT, frame.assign(**{name: positions}))


def _frame_with_positions(
    frame: DataFrameT, positions: ArrayLike, engine: Engine,
) -> DataFrameT:
    """Tag gathered edge rows with their source row positions, the traversal tiebreak."""
    return _with_positions(frame, _EDGE_ORD, positions, engine)


def _orient_edges(
    gathered: DataFrameT,
    *,
    src: str,
    dst: str,
    direction: str,
    alias: Optional[str],
    engine: Engine,
    node_keys: ArrayLike,
    xp: ArrayNamespace,
    attach_prop_columns: Optional[Mapping[str, Sequence[str]]] = None,
) -> DataFrameT:
    payload = [
        col for col in gathered.columns
        if col not in (src, dst, _EDGE_ORD)
    ]
    endpoint_plan = edge_alias_endpoint_plan(
        list(gathered.columns),
        alias=alias,
        src=src,
        dst=dst,
        attach_prop_columns=attach_prop_columns,
    )
    if engine == Engine.POLARS:
        import polars as pl

        work = gathered
        endpoint_renames = {temp: target for temp, (_, target) in endpoint_plan.items()}
        if isinstance(alias, str):
            renames = {col: f"{alias}.{col}" for col in payload}
            endpoint_exprs = [
                pl.col(source_col).alias(temp_col)
                for temp_col, (source_col, _) in endpoint_plan.items()
            ]
            if endpoint_exprs:
                work = work.with_columns(endpoint_exprs)
        else:
            work = work.select([src, dst, _EDGE_ORD])
            renames = {}

        def one(from_col: str, to_col: str, orient: int) -> DataFrameT:
            out = work.rename({from_col: _FROM, to_col: _TO})
            if renames:
                out = out.rename(renames)
            if endpoint_renames:
                out = out.rename(endpoint_renames)
            return cast(
                DataFrameT,
                out.with_columns(pl.lit(orient).alias(_ORIENT_ORD)),
            )

    else:
        work = gathered
        endpoint_renames = {temp: target for temp, (_, target) in endpoint_plan.items()}
        if isinstance(alias, str):
            # Canonical bindings restore user payload shadowed by alias markers.
            if alias not in gathered.columns:
                work = gathered.assign(**{alias: True})
                payload = payload + [alias]
            renames = {col: f"{alias}.{col}" for col in payload}
            endpoint_copies: Dict[str, Any] = {
                temp_col: gathered[source_col]
                for temp_col, (source_col, _) in endpoint_plan.items()
            }
            if endpoint_copies:
                work = work.assign(**endpoint_copies)
        else:
            renames = {}

        # Projected endpoint properties must retain their original dtype.
        for endpoint in (src, dst):
            dtype = work[endpoint].dtype
            if dtype.kind not in "iu" or dtype.kind == node_keys.dtype.kind:
                continue
            edge_dtype = f"{dtype.kind}{dtype.itemsize}"
            if xp.promote_types(edge_dtype, node_keys.dtype).kind != "f":
                continue
            values = col_to_array(work, endpoint, engine)
            aligned, _, valid = _align_query(values, node_keys, xp)
            if valid is not None:
                work = work.assign(**{endpoint: aligned})[valid]

        def one(from_col: str, to_col: str, orient: int) -> DataFrameT:
            out = work.rename(columns={from_col: _FROM, to_col: _TO})
            if renames:
                out = out.rename(columns=renames)
            if endpoint_renames:
                out = out.rename(columns=endpoint_renames)
            return cast(DataFrameT, out.assign(**{_ORIENT_ORD: orient}))

    if direction == "undirected":
        forward = one(src, dst, 0)
        reverse = one(dst, src, 1)
        if engine == Engine.POLARS:
            reverse = reverse.select(forward.columns)
        combined = cast(DataFrameT, df_concat(engine)([forward, reverse], ignore_index=True))
        # A self-loop's two undirected orientations are the SAME binding: drop the per-ordinal twin.
        if _EDGE_ORD in combined.columns:
            if engine == Engine.POLARS:
                combined = cast(  # hygiene-ok: explicit-cast -- DataFrameT narrowing, module-wide idiom
                    DataFrameT,
                    combined.unique(
                        subset=[_FROM, _TO, _EDGE_ORD], keep="first", maintain_order=True
                    ),
                )
            else:
                combined = cast(  # hygiene-ok: explicit-cast -- DataFrameT narrowing, module-wide idiom
                    DataFrameT,
                    combined.drop_duplicates(
                        subset=[_FROM, _TO, _EDGE_ORD], keep="first", ignore_index=True
                    ),
                )
        return combined
    if direction == "reverse":
        return one(dst, src, 0)
    return one(src, dst, 0)


def _policy_is_active() -> bool:
    from graphistry.compute.gfql.call.executor import _thread_local

    return getattr(_thread_local, "policy", None) is not None


def _seed_rows_via_property_index(
    registry: GfqlIndexRegistry,
    nodes: DataFrameT,
    first_filter: Mapping[str, Any],
    engine: Engine,
    xp: Any,
    *,
    policy: str,
    record_decision: bool = False,
    cost_declines: Optional[List[str]] = None,
) -> Optional[Any]:
    """Node row positions for the most selective indexed scalar seed predicate.

    The seed of a fixed-hop pattern is usually a high-selectivity equality on a
    business key (``{id: 42}``) that is NOT the graph's node-id binding, which
    otherwise costs a full node scan. When a resident, still-valid property index
    covers such a column, gather its candidates instead; the caller re-applies the
    WHOLE filter to them, so the result is identical to the scan either way.

    Returns None (keep scanning) when nothing is indexed, no predicate is a supported
    equality/membership seed, or the estimated candidate count is not selective enough to
    beat the scan (``force`` skips the cost gate). The consumer records the
    complete traversal decision by default; other callers may request a property receipt.
    """
    from .property_lookup import property_candidate_positions_from_registry

    seed_filter = {
        column: predicate for column, predicate in first_filter.items()
        if not (isinstance(predicate, tuple) and not predicate)
    }
    if engine == Engine.CUDF:
        for predicate in seed_filter.values():
            # Tuple seeds are sorted integer metadata from _seeded_seed_filters.
            if isinstance(predicate, tuple) and predicate and (
                predicate[0] < -(2**63) or predicate[-1] > 2**63 - 1
            ):
                return None  # Canonical cuDF isin infers signed Python-literal arrays.
    return property_candidate_positions_from_registry(
        registry, "nodes", nodes, seed_filter, engine, policy, record_decision=record_decision,
        cost_declines=cost_declines,
    )


def _try_indexed_connected_bindings_state(
    base_graph: Plottable,
    ops: Sequence[Any],
    *,
    engine: Engine,
    start_nodes: Optional[DataFrameT] = None,
    alias_prefilters: Optional[Any] = None,
    candidate_edge_rows: Optional[ArrayLike] = None,
    attach_prop_columns: Optional[Mapping[str, Sequence[str]]] = None,
    identity_aliases: Optional[Sequence[str]] = None,
    decline_reasons: Optional[List[str]] = None,
) -> Optional[IndexedBindingsState]:
    """Return an exact indexed fixed-hop path bag, or safely decline with ``None``."""
    from graphistry.compute.ast import ASTEdge, ASTNode

    if (
        engine not in (Engine.PANDAS, Engine.CUDF, Engine.POLARS)
        or start_nodes is not None
        or alias_prefilters
        or _policy_is_active()
        or get_index_policy(base_graph) == "off"
        or len(ops) < 3
        or len(ops) % 2 == 0
        or (candidate_edge_rows is not None and len(ops) != 3)
    ):
        return None

    nodes = base_graph._nodes
    edges = base_graph._edges
    node_id = base_graph._node
    src = base_graph._source
    dst = base_graph._destination
    if nodes is None or edges is None or node_id is None or src is None or dst is None:
        return None
    node_id, src, dst = str(node_id), str(src), str(dst)

    aliases = [
        op._name for op in ops
        if isinstance(op, (ASTNode, ASTEdge)) and isinstance(op._name, str)
    ]
    if (
        len(aliases) != len(set(aliases))
        or _INTERNAL.intersection(set(map(str, nodes.columns)))
        or _INTERNAL.intersection(set(map(str, edges.columns)))
        or _INTERNAL.intersection(set(cast(Sequence[str], aliases)))
    ):
        return None

    for index, op in enumerate(ops):
        if index % 2 == 0:
            if (
                not isinstance(op, ASTNode)
                or op.query is not None
                or op._name == node_id
                or not (_seed_filter_dict(op.filter_dict, node_id)
                        if index == 0 and candidate_edge_rows is None else _simple_filter_dict(op.filter_dict))
            ):
                return None
        else:
            if (
                not isinstance(op, ASTEdge)
                or not op.is_simple_single_hop()
                or op._name in (src, dst)
                or op.direction not in ("forward", "reverse", "undirected")
                or not _simple_filter_dict(op.edge_match)
                or any(value is not None for value in (
                    op.source_node_match, op.destination_node_match,
                    op.source_node_query, op.destination_node_query,
                    op.edge_query,
                ))
                or op.prune_to_endpoints
                or op.include_zero_hop_seed
                or not _filter_compatible(edges, op.edge_match)
            ):
                return None
    enforce_unique_edges = _hops_may_share_edges(ops)
    if enforce_unique_edges and set(aliases).intersection(
        f"{_HOP_EDGE_PREFIX}{edge_index}__" for edge_index in range(1, len(ops), 2)
    ):
        return None
    if engine in (Engine.PANDAS, Engine.CUDF):
        unaliased_edges = sum(
            isinstance(op, ASTEdge) and not isinstance(op._name, str)
            for op in ops
        )
        edge_payload = set(map(str, edges.columns)).difference((src, dst))
        if unaliased_edges >= 4 and edge_payload:
            # Preserve the canonical pandas/cuDF fallback boundary: its fourth
            # repeated anonymous edge payload can collide with accumulated
            # merge suffixes. Aliased edges and payload-free frames are safe.
            return None

    first_op = ops[0]
    if not isinstance(first_op, ASTNode) or (
        candidate_edge_rows is None and not _seed_filter_dict(first_op.filter_dict, node_id)
    ):
        return None

    if any(
        isinstance(op, ASTNode)
        and not _filter_compatible(nodes, op.filter_dict)
        for op in ops[::2]
    ):
        return None

    registry = get_registry(base_graph)
    node_index = cast(
        Optional[NodeIdIndex],
        registry.get_valid(NODE_ID, nodes, (node_id,), engine),
    )
    if candidate_edge_rows is not None:
        from graphistry.compute.chain_fast_paths import _resident_node_id_index
        node_ctx = _resident_node_id_index(base_graph, nodes, node_id)
        node_index = node_ctx[0] if node_ctx is not None else None
    if node_index is None or not _integer_index(node_index):
        return None

    if engine == Engine.POLARS and (
        nodes.schema[node_id] != edges.schema[src]
        or nodes.schema[node_id] != edges.schema[dst]
    ):
        return None

    direction_indexes: Dict[int, Sequence[AdjacencyIndex]] = {}
    key_gate_counts: Dict[int, int] = {}
    for edge_index in range(1, len(ops), 2):
        edge_op = cast(ASTEdge, ops[edge_index])
        indexes = _indices_for_direction(
            registry, edge_op.direction, edges, (src, dst), engine, edge_op.edge_match,
        )
        if candidate_edge_rows is not None:
            from graphistry.compute.chain_fast_paths import _resident_seed_indexes
            seed_ctx = _resident_seed_indexes(base_graph, nodes, edges, node_id, src, dst, edge_op.direction)
            indexes = [seed_ctx[1]] if seed_ctx is not None else None
        if indexes is None or not all(_integer_index(index) for index in indexes):
            return None
        direction_indexes[edge_index] = indexes
        # Preserve the ordinary-key frontier crossover; typed CSR narrows only the gather estimate.
        if candidate_edge_rows is None:
            baseline_counts = []
            for adjacency in indexes:
                ordinary = registry.get_valid(adjacency.kind, edges, (src, dst), engine)
                baseline_counts.append(max(
                    adjacency.n_keys,
                    ordinary.n_keys if isinstance(ordinary, AdjacencyIndex) else 0,
                ))
            key_gate_counts[edge_index] = min(baseline_counts)
        else:
            key_gate_counts[edge_index] = min(adjacency.n_keys for adjacency in indexes)

    first_filter = first_op.filter_dict or {}
    xp, _ = array_namespace(engine)
    if candidate_edge_rows is not None:
        candidate_edges = take_rows(edges, candidate_edge_rows, engine)
        seed_column = dst if ops[1].direction == "reverse" else src
        seed_ids = sorted_unique(xp, col_to_array(candidate_edges, seed_column, engine))
        seed_rows = xp.sort(lookup_node_rows(node_index, seed_ids, xp))
        first_nodes = _filter_frame(take_rows(nodes, seed_rows, engine), first_filter, engine)
    elif node_id in first_filter:
        seed_members = _membership_seed_ids(first_filter[node_id])
        if seed_members is not None:
            from bisect import bisect_left, bisect_right

            import numpy as np

            # Mixed signed and unsigned IDs can round through float64 during array inference.
            key_dtype = node_index.keys_sorted.dtype
            bounds = np.iinfo(key_dtype)
            lo = bisect_left(seed_members, int(bounds.min))
            hi = bisect_right(seed_members, int(bounds.max))
            seed_ids = xp.asarray(seed_members[lo:hi], dtype=key_dtype)
        elif (
            not isinstance(first_filter[node_id], Integral)
            or isinstance(first_filter[node_id], bool)
        ):
            return None
        else:
            seed_ids = xp.asarray([first_filter[node_id]])
        seed_rows = xp.sort(lookup_node_rows(node_index, seed_ids, xp))
        first_nodes = take_rows(nodes, seed_rows, engine)
        # Reapplying membership to the original Python integers can overflow in cuDF.
        residual = first_filter if seed_members is None else {
            col: value for col, value in first_filter.items() if col != node_id
        }
        if residual:
            first_nodes = _filter_frame(first_nodes, residual, engine)
    else:
        seed_declines: Optional[List[str]] = [] if decline_reasons is not None else None
        prop_rows = _seed_rows_via_property_index(
            registry, nodes, first_filter, engine, xp, policy=get_index_policy(base_graph),
            cost_declines=seed_declines,
        )
        if prop_rows is not None:
            # Secondary index hit: gather the candidates, then let the UNCHANGED
            # filter apply every remaining predicate to that small frame.
            first_nodes = _filter_frame(
                take_rows(nodes, prop_rows, engine), first_filter, engine,
            )
        else:
            hop_count = (len(ops) - 1) // 2
            if int(nodes.shape[0]) >= hop_count * int(edges.shape[0]):
                if decline_reasons is not None and seed_declines:
                    decline_reasons.extend(seed_declines)
                return None
            first_nodes = _filter_frame(nodes, first_filter, engine)

    first_alias = first_op._name
    alias_frames: Dict[str, DataFrameT] = {}
    first_alias_frame = _with_marker(first_nodes, first_alias, engine)
    if isinstance(first_alias, str):
        alias_frames[first_alias] = first_alias_frame

    if engine == Engine.POLARS:
        import polars as pl

        state = first_nodes.select(pl.col(node_id).alias(_CURRENT))
        if isinstance(first_alias, str):
            state = state.with_columns(pl.col(_CURRENT).alias(first_alias))
    else:
        state = first_nodes[[node_id]].rename(columns={node_id: _CURRENT})
        if isinstance(first_alias, str):
            state = state.assign(**{first_alias: state[_CURRENT]})

    estimated_rows = int(state.shape[0])
    policy = get_index_policy(base_graph)
    n_edges = int(edges.shape[0])
    admission_details: List[Dict[str, object]] = []
    hop_edge_cols: List[str] = []

    for edge_index in range(1, len(ops), 2):
        edge_op = cast(ASTEdge, ops[edge_index])
        frontier = sorted_unique(xp, col_to_array(state, _CURRENT, engine))
        edge_indexes = direction_indexes[edge_index]
        # Polars-only IC4 defaults; trace needs per-hop, not engine-wide, fractions.
        trace_active = _trace_active()
        key_frac = cost_gate_frac(
            engine, default=0.04 if engine == Engine.POLARS else None,
        )
        gather_frac = cost_gate_frac(
            engine, default=0.06 if engine == Engine.POLARS else None,
        )
        threshold = key_frac * key_gate_counts[edge_index]
        gather_estimate: Optional[int] = None
        if trace_active or policy != "force":
            gather_estimate = sum(
                lookup_degree(index, frontier, xp) for index in edge_indexes
            )
            if trace_active:
                admission_details.append({
                    "hop": (edge_index // 2) + 1,
                    "frontier_n": int(frontier.shape[0]),
                    "n_keys": int(key_gate_counts[edge_index]),
                    "key_threshold_frac": key_frac,
                    "key_threshold": threshold,
                    "gather_estimate": int(gather_estimate),
                    "n_edges": n_edges,
                    "gather_threshold_frac": gather_frac,
                    "gather_threshold": gather_frac * n_edges,
                })
        if policy != "force":
            if int(frontier.shape[0]) >= threshold:
                if decline_reasons is not None:
                    decline_reasons.append("cost_frontier")
                return None
            if gather_estimate is None:  # pragma: no cover - computed above whenever policy != "force"
                raise RuntimeError("indexed bindings: gather estimate missing for the cost gate")
            if gather_estimate >= gather_frac * n_edges:
                if decline_reasons is not None:
                    decline_reasons.append("cost_frontier")
                return None

        row_parts = [
            lookup_edge_rows(index, frontier, xp)[0] for index in edge_indexes
        ]
        rows = (
            row_parts[0] if len(row_parts) == 1
            else xp.concatenate(row_parts)
        )
        rows = sorted_unique(xp, rows)
        if candidate_edge_rows is not None:
            rows = rows[xp.isin(rows, candidate_edge_rows)]
        gathered = take_rows(edges, rows, engine)
        gathered = _frame_with_positions(gathered, rows, engine)
        if (isinstance(edge_op._name, str) and EDGE_IDENTITY_COLUMN not in gathered.columns
                and carries_edge_identity(identity_aliases, edge_op._name, base_graph._edge)):
            # same row positions the walk numbers relationships by
            gathered = _with_positions(gathered, EDGE_IDENTITY_COLUMN, rows, engine)
        gathered = _filter_frame(gathered, edge_op.edge_match, engine)
        oriented = _orient_edges(
            gathered,
            src=src,
            dst=dst,
            direction=edge_op.direction,
            alias=edge_op._name,
            engine=engine,
            node_keys=node_index.keys_sorted,
            xp=xp,
            attach_prop_columns=attach_prop_columns,
        )

        next_op = ops[edge_index + 1]
        if not isinstance(next_op, ASTNode):
            return None
        endpoint_ids = sorted_unique(xp, col_to_array(oriented, _TO, engine))
        node_rows = xp.sort(lookup_node_rows(node_index, endpoint_ids, xp))
        next_nodes = _take_filtered_rows(nodes, node_rows, next_op.filter_dict, engine)
        next_alias_frame = _with_marker(next_nodes, next_op._name, engine)
        if not _covers_ids(next_nodes, node_id, endpoint_ids, engine, xp):
            # Every surviving endpoint id still present makes this semi-join the identity.
            oriented = semijoin_by_column(
                oriented, next_nodes, left_on=_TO, right_on=node_id, engine=engine,
            )

        hop_edge_col = f"{_HOP_EDGE_PREFIX}{edge_index}__"
        if enforce_unique_edges:
            if engine == Engine.POLARS:
                import polars as pl

                oriented = oriented.with_columns(pl.col(_EDGE_ORD).alias(hop_edge_col))
            else:
                oriented = oriented.assign(**{hop_edge_col: oriented[_EDGE_ORD]})
        expansion = plan_path_ordered_expand_join(
            state,
            oriented,
            current_col=_CURRENT,
            from_col=_FROM,
            to_col=_TO,
            path_order_col=_PATH_ORD,
            tiebreak_cols=(_ORIENT_ORD, _EDGE_ORD),
            alias=next_op._name,
            engine=engine,
        )
        estimated_rows = expansion.rows
        if trace_active and admission_details:
            admission_details[-1]["estimated_rows"] = estimated_rows
        if policy != "force" and estimated_rows > 0 and estimated_rows >= n_edges:
            if decline_reasons is not None:
                decline_reasons.append("cost_frontier")
            return None
        state = expansion.expand()
        if enforce_unique_edges:
            state = _drop_reused_edges(state, hop_edge_col, hop_edge_cols, engine)
            hop_edge_cols.append(hop_edge_col)
        if isinstance(next_op._name, str):
            alias_frames[next_op._name] = next_alias_frame

    if hop_edge_cols:
        if engine == Engine.POLARS:
            state = state.drop(hop_edge_cols)
        else:
            state = state.drop(columns=hop_edge_cols)

    return IndexedBindingsState(
        state, alias_frames, engine, (len(ops) - 1) // 2, estimated_rows,
        admission_details=admission_details,
    )




def _connected_decline_reason(
    base_graph: Plottable,
    ops: Sequence[Any],
    *,
    engine: Engine,
    start_nodes: Optional[DataFrameT],
    alias_prefilters: Optional[Any],
) -> str:
    """Classify a completed safe decline without changing canonical behavior."""
    from graphistry.compute.ast import ASTEdge

    if engine not in (Engine.PANDAS, Engine.CUDF, Engine.POLARS):
        return "unsupported_engine"
    if _policy_is_active():
        return "policy_active"
    if get_index_policy(base_graph) == "off":
        return "index_policy_off"
    if start_nodes is not None or alias_prefilters:
        return "unsupported_shape"
    nodes, edges = base_graph._nodes, base_graph._edges
    node_id, src, dst = base_graph._node, base_graph._source, base_graph._destination
    if nodes is None or edges is None or node_id is None or src is None or dst is None:
        return "unsupported_shape"

    registry = get_registry(base_graph)
    required: List[Tuple[Any, Any, Tuple[str, ...]]] = [(NODE_ID, nodes, (str(node_id),))]
    for op in ops[1::2]:
        if not isinstance(op, ASTEdge):
            return "unsupported_shape"
        if op.direction in ("forward", "undirected"):
            required.append((EDGE_OUT_ADJ, edges, (str(src), str(dst))))
        if op.direction in ("reverse", "undirected"):
            required.append((EDGE_IN_ADJ, edges, (str(src), str(dst))))
    for kind, frame, columns in required:
        raw = registry.get(kind)
        if raw is None:
            return "index_missing"
        valid = registry.get_valid(kind, frame, columns, engine)
        if valid is None:
            return "index_stale"
        if not _integer_index(valid):
            return "unsupported_dtype"

    return "unsupported_shape"


def try_indexed_connected_bindings_state(
    base_graph: Plottable,
    ops: Sequence[Any],
    *,
    engine: Engine,
    start_nodes: Optional[DataFrameT] = None,
    alias_prefilters: Optional[Any] = None,
    attach_prop_columns: Optional[Mapping[str, Sequence[str]]] = None,
    identity_aliases: Optional[Sequence[str]] = None,
) -> Optional[IndexedBindingsState]:
    """Attempt the indexed path; only explicit safe declines fall through."""
    from graphistry.compute.ast import ASTNode

    hop_count = max(0, (len(ops) - 1) // 2)
    first_op_any = ops[0] if ops else None
    first_filter = (
        first_op_any.filter_dict if isinstance(first_op_any, ASTNode) else None
    )
    node_id = base_graph._node
    public_seed_scan = not (
        isinstance(first_filter, Mapping)
        and node_id is not None
        and str(node_id) in first_filter
    )
    decline_reasons: Optional[List[str]] = [] if _trace_active() else None
    result = _try_indexed_connected_bindings_state(
        base_graph,
        ops,
        engine=engine,
        start_nodes=start_nodes,
        alias_prefilters=alias_prefilters,
        decline_reasons=decline_reasons,
        attach_prop_columns=attach_prop_columns,
        identity_aliases=identity_aliases,
    )
    if result is None:
        reason = "not_traced"
        if decline_reasons is not None:
            reason = decline_reasons[0] if decline_reasons else _connected_decline_reason(
                base_graph, ops, engine=engine, start_nodes=start_nodes, alias_prefilters=alias_prefilters,
            )
        _record_indexed_traversal(
            seam="connected_bindings",
            engine=engine,
            served=False,
            reason=reason,
            hop_count=hop_count,
            public_seed_scan=public_seed_scan,
        )
        return None
    _record_indexed_traversal(
        seam="connected_bindings",
        engine=engine,
        served=True,
        reason="served",
        hop_count=result.hop_count,
        public_seed_scan=public_seed_scan,
        hop_details=(
            result.admission_details
            if result.admission_details
            else [{"hop": hop + 1, "estimated_rows": result.estimated_rows}
                  for hop in range(result.hop_count)]
        ),
    )
    return result
