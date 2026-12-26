"""Fast-path specialization helpers for the unified GFQL executor.

Extracted verbatim from gfql_unified.py (#1731) to keep that orchestrator readable: the
connected-join single/two-star fast paths and the grouped-aggregate / two-hop-count fast
paths, plus the seeded typed-hop cypher dispatcher (#1755, _execute_seeded_typed_hop_fast_path).
Pure code moves, no behavior change. gfql_unified imports from here (one direction);
no back-edge into gfql_unified (the .chain import is a leaf-ward edge, cycle-free).
"""
# ruff: noqa: E501

from dataclasses import replace
import pandas as pd
from types import MappingProxyType
from typing import Any, Callable, Dict, Final, List, Literal, Mapping, Optional, Protocol, Sequence, Set, Tuple, TYPE_CHECKING, Union, cast
from graphistry.Plottable import Plottable

if TYPE_CHECKING:
    import polars as pl
    from graphistry.compute.gfql.index.api import ColStatsOutcome
    from graphistry.compute.gfql.index.registry import ColStatsFact, DegreeFact, NodeIdIndex, PartitionValue
    from graphistry.compute.typing import ArrayLike, ArrayNamespace
    from graphistry.compute.chain_fast_paths import SeededReturn
    from graphistry.compute.gfql.cypher.reentry_plan import ReentryPlan
from graphistry.Engine import Engine, EngineAbstract, POLARS_ENGINES, df_concat, df_cons, df_to_engine, df_unique, is_polars_df, resolve_engine
from graphistry.compute.endpoint_utils import endpoint_isin, endpoint_membership_domain
from graphistry.util import setup_logger
from .ast import ASTObject, ASTLet, ASTNode, ASTEdge, ASTCall, serialize_binding_ops
from .chain import Chain, chain as chain_impl
from .gfql.query_types import GFQLQuery
from .chain_let import chain_let as chain_let_impl
from .execution_context import ExecutionContext
from .gfql.policy import (
    CompileSummary,
    PolicyContext,
    PolicyException,
    PolicyFunction,
    PolicyDict,
    QueryType,
    expand_policy
)
from graphistry.compute.gfql.same_path_types import (
    NODE_IDENTITY_COLUMN,
    WhereComparison,
    normalize_where_entries,
    parse_where_json,
)
from graphistry.compute.exceptions import ErrorCode, GFQLValidationError
from graphistry.compute.gfql.agg_types import (
    GFQL_NUMERIC_ONLY_AGGREGATIONS,
    numeric_agg_all_null_value,
    pandas_agg_kernel_null_fill,
    pandas_dtype_is_numeric_for_agg,
    pandas_non_numeric_agg_dtype,
    pandas_object_series_is_bool_like,
    polars_all_null_agg_literal,
    polars_conform_agg_dtype,
    polars_non_numeric_agg_dtype,
    raise_non_numeric_aggregation,
)
from graphistry.compute.gfql.cypher.parser import parse_cypher
from graphistry.compute.gfql.cypher.lowering import (
    ConnectedMatchJoinPlan,
    CompiledCypherGraphQuery,
    CompiledCypherQuery,
    CompiledCypherUnionQuery,
    CompiledGraphResidualFilter,
    ConnectedOptionalMatchPlan,
    compile_cypher_query,
)
from graphistry.compute.filter_by_dict import _node_dtypes_for_pushdown
from graphistry.compute.gfql.cypher.reentry.execution import (
    REENTRY_DUPLICATE_CARRIED_ROWS_REASON as _REENTRY_DUPLICATE_CARRIED_ROWS_REASON,
    REENTRY_WHOLE_ROW_SUGGESTION as _REENTRY_WHOLE_ROW_SUGGESTION,
    apply_optional_reentry_null_fill as _apply_optional_reentry_null_fill,
    compiled_query_freeform_reentry_state as _compiled_query_freeform_reentry_state,
    compiled_query_reentry_state as _compiled_query_reentry_state,
    compiled_query_scalar_reentry_state as _compiled_query_scalar_reentry_state,
    freeform_broadcast_row_to_nodes as _freeform_broadcast_row_to_nodes,
    reentry_validation_error as _reentry_validation_error,
    union_scalar_reentry_results as _union_scalar_reentry_results,
)
from graphistry.compute.gfql.cypher.call_procedures import execute_cypher_call
from graphistry.compute.gfql.cypher.result_postprocess import (
    apply_result_projection,
    entity_projection_meta_entry as _entity_projection_meta_entry,
    graph_edge_endpoint_columns,
)
from graphistry.compute.gfql.df_executor import (
    DFSamePathExecutor,
    build_same_path_inputs,
    execute_same_path_chain,
)
from graphistry.compute.dataframe import (
    binding_join_columns as _binding_join_columns,
    connected_inner_join_rows as _connected_inner_join_rows,
    joined_alias_columns as _joined_alias_columns,
    joined_hidden_scalar_columns as _joined_hidden_scalar_columns,
)
from graphistry.compute.filter_by_dict import filter_by_dict
from graphistry.compute.gfql.ir.compilation import PhysicalPlan, PlanContext
from graphistry.compute.gfql.ir.logical_plan import LogicalPlan
from graphistry.compute.gfql.physical_planner import PhysicalPlanner
from graphistry.compute.gfql.passes import DEFAULT_LOGICAL_PASSES, DEFAULT_TIER2_PASSES, PassManager
from graphistry.compute.gfql.row.pipeline import _RowPipelineAdapter, is_row_pipeline_call
from graphistry.compute.gfql.search_any import search_any_mask
from graphistry.compute.typing import DataFrameT, FilterDict, ScalarFilterDict, SeriesT, NodeDtypes
from graphistry.compute.gfql.lazy import CpuCollectSite, collect as _lazy_collect, collect_all as _lazy_collect_all
from graphistry.compute.util.generate_safe_column_name import generate_safe_column_name
from graphistry.compute.validate.validate_schema import validate_chain_schema
from graphistry.compute.gfql_validate import gfql_validate as gfql_preflight_validate
from graphistry.otel import otel_traced, otel_detail_enabled


def _is_connected_fast_single_hop(edge_op: ASTEdge, *, named_ok: bool = False) -> bool:
    return (
        getattr(edge_op, "direction", None) == "forward"
        and getattr(edge_op, "hops", None) in (None, 1)
        and getattr(edge_op, "min_hops", None) is None
        and getattr(edge_op, "max_hops", None) is None
        and getattr(edge_op, "output_min_hops", None) is None
        and getattr(edge_op, "output_max_hops", None) is None
        and getattr(edge_op, "label_node_hops", None) is None
        and getattr(edge_op, "label_edge_hops", None) is None
        and not bool(getattr(edge_op, "label_seeds", False))
        and not bool(getattr(edge_op, "to_fixed_point", False))
        and getattr(edge_op, "source_node_match", None) is None
        and getattr(edge_op, "destination_node_match", None) is None
        and getattr(edge_op, "source_node_query", None) is None
        and getattr(edge_op, "destination_node_query", None) is None
        and getattr(edge_op, "edge_query", None) is None
        and (named_ok or edge_op._name is None)
        and not bool(getattr(edge_op, "include_zero_hop_seed", False))
    )




_CACHE_MISSING = object()

#: Scratch column names of the two-hop count lanes. Internal to this module: the lanes
#: decline rather than answer when a caller's edge frame already carries one.
_TWO_HOP_IN_COUNT_COL: Final[str] = "__in_count__"
_TWO_HOP_OUT_COUNT_COL: Final[str] = "__out_count__"
_TWO_HOP_SELF_LOOP_COL: Final[str] = "__self_loops__"
_TWO_HOP_SCALAR_COL: Final[str] = "__two_hop_scalar__"


def _connected_join_filter_value_cache_key(value: Any) -> Optional[Tuple[str, str]]:
    if isinstance(value, bool):
        return "bool", "true" if value else "false"
    if isinstance(value, str):
        return "str", value
    if isinstance(value, int) and not isinstance(value, bool):
        return "int", str(value)
    if isinstance(value, float):
        return "float", repr(value)
    if value is None:
        return "none", ""

    predicate_value = getattr(value, "val", _CACHE_MISSING)
    if predicate_value is not _CACHE_MISSING:
        scalar_key = _connected_join_filter_value_cache_key(predicate_value)
        if scalar_key is None:
            return None
        return f"{type(value).__module__}.{type(value).__qualname__}", f"{scalar_key[0]}:{scalar_key[1]}"

    regex_pattern = getattr(value, "pat", _CACHE_MISSING)
    regex_case = getattr(value, "case", _CACHE_MISSING)
    regex_flags = getattr(value, "flags", _CACHE_MISSING)
    regex_na = getattr(value, "na", _CACHE_MISSING)
    if (
        regex_pattern is not _CACHE_MISSING
        and regex_case is not _CACHE_MISSING
        and regex_flags is not _CACHE_MISSING
        and regex_na is not _CACHE_MISSING
    ):
        pattern_key = _connected_join_filter_value_cache_key(regex_pattern)
        case_key = _connected_join_filter_value_cache_key(regex_case)
        flags_key = _connected_join_filter_value_cache_key(regex_flags)
        na_key = _connected_join_filter_value_cache_key(regex_na)
        if pattern_key is None or case_key is None or flags_key is None or na_key is None:
            return None
        return (
            f"{type(value).__module__}.{type(value).__qualname__}",
            f"pat={pattern_key[0]}:{pattern_key[1]}|case={case_key[0]}:{case_key[1]}|flags={flags_key[0]}:{flags_key[1]}|na={na_key[0]}:{na_key[1]}",
        )

    predicates = getattr(value, "predicates", _CACHE_MISSING)
    if predicates is not _CACHE_MISSING and isinstance(predicates, (list, tuple)):
        child_keys = []
        for predicate in predicates:
            child_key = _connected_join_filter_value_cache_key(predicate)
            if child_key is None:
                return None
            child_keys.append(f"{child_key[0]}:{child_key[1]}")
        return f"{type(value).__module__}.{type(value).__qualname__}", "|".join(child_keys)

    return None


def _connected_join_simple_filter_cache_key(filter_dict: Optional[dict]) -> Optional[Tuple[Tuple[str, str, str], ...]]:
    if not filter_dict:
        return ()
    items: List[Tuple[str, str, str]] = []
    for key, value in filter_dict.items():
        if not isinstance(key, str):
            return None
        value_key = _connected_join_filter_value_cache_key(value)
        if value_key is None:
            return None
        items.append((key, value_key[0], value_key[1]))
    return tuple(sorted(items))


_PROJECT_LAZY_MIN_ROWS = 1_000_000  # below this the lazy plan's fixed cost outweighs narrow-gather savings


def _filter_project(
    frame: DataFrameT,
    match: Optional[Dict[str, Any]],
    project: Optional[Sequence[str]],
    *,
    engine: Engine,
) -> DataFrameT:
    """filter_by_dict with an optional column projection, on every engine.

    WHEN to project is a STATIC plan property: a caller passes ``project`` iff its
    plan provably reads only those columns (e.g. a count-shaped fast path reads
    only node id and edge endpoint columns).

    - polars: the SAME validated expr (built against the full schema) runs as
      one lazy filter+select, so the engine gathers only the requested columns.
    - pandas/cudf: the boolean mask is built without materializing anything
      (``filter_mask_by_dict`` — same column resolution, same typed errors),
      then ``.loc[mask, project]`` gathers only the requested columns.

    The filter may reference projected-away columns in every arm.
    ``project=None`` is byte-identical to the plain filter. Contract with
    columns: AT LEAST ``project`` post-filter (the polars small-frame arm skips
    narrowing entirely; pandas/cudf mask+loc is narrow at every size).
    """
    if engine in POLARS_ENGINES:
        from graphistry.compute.gfql.lazy.engine.polars.predicates import filter_expr_by_dict_polars
        expr = filter_expr_by_dict_polars(frame, match)
        if project is None:
            return cast(DataFrameT, frame.filter(expr) if expr is not None else frame)
        if len(frame) < _PROJECT_LAZY_MIN_ROWS:
            # Small frame: skip narrowing -- byte-identical to the pre-projection path.
            # Contract here is AT LEAST the projected columns; consumers must tolerate extras.
            return cast(DataFrameT, frame.filter(expr) if expr is not None else frame)
        lf = frame.lazy()  # engine seam: polars frame rides DataFrameT
        if expr is not None:
            lf = lf.filter(expr)
        return cast(DataFrameT, _lazy_collect(lf.select(list(project))))
    if project is None:
        return filter_by_dict(frame, match, engine=EngineAbstract(engine.value))
    if not match:
        return cast(DataFrameT, frame[list(project)])
    from graphistry.compute.filter_by_dict import filter_mask_by_dict
    mask = filter_mask_by_dict(frame, match)
    return cast(DataFrameT, frame.loc[mask, list(project)])


def _connected_join_cached_node_filter(
    base_graph: Plottable,
    nodes_obj: DataFrameT,
    node_match: Optional[dict],
    *,
    engine: Engine,
    cache_store: Optional[Dict[str, Any]] = None,
    project: Optional[Sequence[str]] = None,
) -> DataFrameT:
    cache_key = _connected_join_simple_filter_cache_key(node_match)
    if cache_key is None:
        return _filter_project(df_to_engine(nodes_obj, engine), node_match, project, engine=engine)

    cache_attr = "_gfql_connected_join_node_filter_cache"
    # Per-execution cache only (threaded via cache_store); NEVER setattr onto the caller's
    # Plottable -- that leaked results across gfql() calls keyed by id(), returning stale
    # answers after an in-place edge/node mutation (BLOCKER 1). None => no caching.
    cache = cache_store.setdefault(cache_attr, {}) if cache_store is not None else None
    proj_key = tuple(project) if project is not None else None
    full_key = (id(nodes_obj), engine.value, cache_key, proj_key)
    if cache is not None and full_key in cache:
        return cast(DataFrameT, cache[full_key])

    filtered = _filter_project(df_to_engine(nodes_obj, engine), node_match, project, engine=engine)
    if cache is not None:
        cache[full_key] = filtered
    return cast(DataFrameT, filtered)


def _connected_join_cached_node_ids(  # pragma: no cover - polars-only, covered by polars lane
    base_graph: Plottable,
    nodes_obj: DataFrameT,
    node_matches: Sequence[Optional[dict]],
    *,
    node_col: str,
    engine: Engine,
    cache_store: Optional[Dict[str, Any]] = None,
) -> Optional[DataFrameT]:
    if engine not in POLARS_ENGINES:
        return None

    match_keys: List[Tuple[Tuple[str, str, str], ...]] = []
    for node_match in node_matches:
        match_key = _connected_join_simple_filter_cache_key(node_match)
        if match_key is None:
            return None
        match_keys.append(match_key)

    cache_attr = "_gfql_connected_join_node_ids_cache"
    # Per-execution cache only (threaded via cache_store); NEVER setattr onto the caller's
    # Plottable -- that leaked results across gfql() calls keyed by id(), returning stale
    # answers after an in-place edge/node mutation (BLOCKER 1). None => no caching.
    cache = cache_store.setdefault(cache_attr, {}) if cache_store is not None else None
    full_key = (id(nodes_obj), engine.value, node_col, tuple(match_keys))
    if cache is not None and full_key in cache:
        return cast(DataFrameT, cache[full_key])

    from graphistry.compute.gfql.lazy.engine.polars.predicates import filter_by_dict_polars

    nodes = df_to_engine(nodes_obj, engine)
    filtered = nodes
    for node_match in node_matches:
        filtered = cast(DataFrameT, filter_by_dict_polars(filtered, node_match))
    ids = cast(DataFrameT, filtered.select(node_col).unique())
    if cache is not None:
        cache[full_key] = ids
    return ids


def _connected_join_cached_edge_filter(
    base_graph: Plottable,
    edges_obj: DataFrameT,
    edge_match: Optional[dict],
    *,
    engine: Engine,
    cache_store: Optional[Dict[str, Any]] = None,
    project: Optional[Sequence[str]] = None,
) -> DataFrameT:
    cache_key = _connected_join_simple_filter_cache_key(edge_match)
    if cache_key is None:
        return _filter_project(df_to_engine(edges_obj, engine), edge_match, project, engine=engine)

    cache_attr = "_gfql_connected_join_edge_filter_cache"
    # Per-execution cache only (threaded via cache_store); NEVER setattr onto the caller's
    # Plottable -- that leaked results across gfql() calls keyed by id(), returning stale
    # answers after an in-place edge/node mutation (BLOCKER 1). None => no caching.
    cache = cache_store.setdefault(cache_attr, {}) if cache_store is not None else None
    proj_key = tuple(project) if project is not None else None
    full_key = (id(edges_obj), engine.value, cache_key, proj_key)
    if cache is not None and full_key in cache:
        return cast(DataFrameT, cache[full_key])

    filtered = _filter_project(df_to_engine(edges_obj, engine), edge_match, project, engine=engine)
    if cache is not None:
        cache[full_key] = filtered
    return cast(DataFrameT, filtered)


def _connected_join_cached_singleton_dst_source_counts(  # pragma: no cover
    base_graph: Plottable,
    edges_obj: DataFrameT,
    edge_domain: DataFrameT,
    edge_match: Optional[dict],
    singleton_dst: Any,
    *,
    src_col: str,
    dst_col: str,
    engine: Engine,
    cache_store: Optional[Dict[str, Any]] = None,
) -> Optional[DataFrameT]:
    edge_key = _connected_join_simple_filter_cache_key(edge_match)
    dst_key = _connected_join_filter_value_cache_key(singleton_dst)
    if edge_key is None or dst_key is None:
        return None

    cache_attr = "_gfql_connected_join_singleton_dst_source_counts_cache"
    # Per-execution cache only (threaded via cache_store); NEVER setattr onto the caller's
    # Plottable -- that leaked results across gfql() calls keyed by id(), returning stale
    # answers after an in-place edge/node mutation (BLOCKER 1). None => no caching.
    cache = cache_store.setdefault(cache_attr, {}) if cache_store is not None else None
    full_key = (id(edges_obj), engine.value, src_col, dst_col, edge_key, dst_key)
    if cache is not None and full_key in cache:
        return cast(DataFrameT, cache[full_key])

    if engine in POLARS_ENGINES:  # pragma: no cover - polars-only, covered by polars lane
        import polars as pl
        counts = cast(
            DataFrameT,
            edge_domain
            .filter(pl.col(dst_col) == singleton_dst)
            .group_by(src_col)
            .len("__left_count__"),
        )
    else:
        filtered = edge_domain[edge_domain[dst_col] == singleton_dst]
        counts = cast(DataFrameT, filtered.groupby(src_col, sort=False).size().reset_index(name="__left_count__"))

    if cache is not None:
        cache[full_key] = counts
    return counts


def _connected_join_cached_first_arm_shared_counts(  # pragma: no cover - polars-only, covered by polars lane
    base_graph: Plottable,
    nodes_obj: DataFrameT,
    edges_obj: DataFrameT,
    first_edges: DataFrameT,
    shared_ids: DataFrameT,
    first_edge_match: Optional[dict],
    first_start_match: Optional[dict],
    second_start_match: Optional[dict],
    singleton_dst: Any,
    *,
    shared_alias: str,
    src_col: str,
    dst_col: str,
    engine: Engine,
    cache_store: Optional[Dict[str, Any]] = None,
) -> Optional[DataFrameT]:
    if engine not in POLARS_ENGINES:
        return None

    edge_key = _connected_join_simple_filter_cache_key(first_edge_match)
    first_start_key = _connected_join_simple_filter_cache_key(first_start_match)
    second_start_key = _connected_join_simple_filter_cache_key(second_start_match)
    dst_key = _connected_join_filter_value_cache_key(singleton_dst)
    if edge_key is None or first_start_key is None or second_start_key is None or dst_key is None:
        return None

    cache_attr = "_gfql_connected_join_first_arm_shared_counts_cache"
    # Per-execution cache only (threaded via cache_store); NEVER setattr onto the caller's
    # Plottable -- that leaked results across gfql() calls keyed by id(), returning stale
    # answers after an in-place edge/node mutation (BLOCKER 1). None => no caching.
    cache = cache_store.setdefault(cache_attr, {}) if cache_store is not None else None
    full_key = (
        id(nodes_obj),
        id(edges_obj),
        engine.value,
        shared_alias,
        src_col,
        dst_col,
        edge_key,
        first_start_key,
        second_start_key,
        dst_key,
    )
    if cache is not None and full_key in cache:
        return cast(DataFrameT, cache[full_key])

    import polars as pl

    counts = (
        first_edges
        .filter(pl.col(dst_col) == singleton_dst)
        .join(shared_ids, left_on=src_col, right_on=shared_alias, how="semi")
        .group_by(src_col)
        .len("__left_count__")
        .rename({src_col: shared_alias})
    )
    if cache is not None:
        cache[full_key] = counts
    return cast(DataFrameT, counts)


def _connected_join_cached_second_arm_group_rows(  # pragma: no cover - polars-only, covered by polars lane
    base_graph: Plottable,
    nodes_obj: DataFrameT,
    edges_obj: DataFrameT,
    second_edges: DataFrameT,
    shared_ids: DataFrameT,
    second_leaf_ids: DataFrameT,
    second_leaf_nodes: DataFrameT,
    first_start_match: Optional[dict],
    second_start_match: Optional[dict],
    second_leaf_match: Optional[dict],
    second_edge_match: Optional[dict],
    second_leaf_singleton: Any,
    group_prop_refs: List[Tuple[str, str]],
    output_group_keys: List[str],
    *,
    node_col: str,
    src_col: str,
    dst_col: str,
    engine: Engine,
    cache_store: Optional[Dict[str, Any]] = None,
) -> Optional[DataFrameT]:
    if engine not in POLARS_ENGINES:
        return None

    first_start_key = _connected_join_simple_filter_cache_key(first_start_match)
    second_start_key = _connected_join_simple_filter_cache_key(second_start_match)
    second_leaf_key = _connected_join_simple_filter_cache_key(second_leaf_match)
    second_edge_key = _connected_join_simple_filter_cache_key(second_edge_match)
    if first_start_key is None or second_start_key is None or second_leaf_key is None or second_edge_key is None:
        return None

    prop_key = tuple((str(out_col), str(prop)) for out_col, prop in group_prop_refs)
    output_key = tuple(str(key) for key in output_group_keys)
    cache_attr = "_gfql_connected_join_second_arm_group_rows_cache"
    # Per-execution cache only (threaded via cache_store); NEVER setattr onto the caller's
    # Plottable -- that leaked results across gfql() calls keyed by id(), returning stale
    # answers after an in-place edge/node mutation (BLOCKER 1). None => no caching.
    cache = cache_store.setdefault(cache_attr, {}) if cache_store is not None else None
    full_key = (
        id(nodes_obj),
        id(edges_obj),
        engine.value,
        node_col,
        src_col,
        dst_col,
        first_start_key,
        second_start_key,
        second_leaf_key,
        second_edge_key,
        prop_key,
        output_key,
    )
    if cache is not None and full_key in cache:
        return cast(DataFrameT, cache[full_key])

    import polars as pl

    if second_leaf_singleton is _CACHE_MISSING:
        right_base = (
            second_edges
            .join(shared_ids, left_on=src_col, right_on=node_col, how="semi")
            .join(second_leaf_ids, left_on=dst_col, right_on=node_col, how="semi")
        )
    else:
        right_base = (
            second_edges
            .filter(pl.col(dst_col) == second_leaf_singleton)
            .join(shared_ids, left_on=src_col, right_on=node_col, how="semi")
        )
    if group_prop_refs:
        lookup_key = "__gfql_fast_second_leaf_id__"
        lookup_exprs = [pl.col(node_col).alias(lookup_key)] + [pl.col(prop).alias(out_col) for out_col, prop in group_prop_refs]
        # Dedup by node identity (matches pandas drop_duplicates(subset=[node_col])); a
        # duplicate node row would otherwise multiply the join and over-count.
        second_lookup = second_leaf_nodes.select(lookup_exprs).unique(subset=[lookup_key])
        right_base = right_base.join(second_lookup, left_on=dst_col, right_on=lookup_key, how="inner")
    right_rows = right_base.select([pl.col(src_col)] + [pl.col(key) for key in output_group_keys])
    if cache is not None:
        cache[full_key] = right_rows
    return cast(DataFrameT, right_rows)


def _two_hop_equal_domain_degree_counts(
    domain_nodes: DataFrameT,
    edge_domain: DataFrameT,
    *,
    node_col: str,
    src_col: str,
    dst_col: str,
    engine: Engine,
) -> Tuple[DataFrameT, DataFrameT, int]:
    """In/out degree frames + trail-illegal self-loop count over the equal-domain edges.

    The third value is ``|{e in the domain-restricted edges : src(e) == dst(e)}|``.
    On the EQUAL-domain shape that count IS the whole relationship-uniqueness
    correction: one relationship can serve both hops only as a self-loop, and the
    single domain covers all three node roles.

    PURE -- no memo. A memo keyed by ``id()`` of the caller's Plottable answers STALE
    after an in-place frame mutation; cross-call reuse belongs in the DECLARED index
    layer, whose identity+fingerprint contract invalidates on rebind and reshape.
    """
    counts: Tuple[DataFrameT, DataFrameT, int]
    if engine in POLARS_ENGINES:
        import polars as pl
        domain_ids = domain_nodes.lazy().select(node_col)
        filtered_edges = (
            edge_domain.lazy()
            .join(domain_ids, left_on=src_col, right_on=node_col, how="semi")
            .join(domain_ids, left_on=dst_col, right_on=node_col, how="semi")
        )
        in_counts, out_counts, loops = _lazy_collect_all([
            filtered_edges.group_by(dst_col).len(_TWO_HOP_IN_COUNT_COL),
            filtered_edges.group_by(src_col).len(_TWO_HOP_OUT_COUNT_COL),
            filtered_edges.select((pl.col(src_col) == pl.col(dst_col)).sum().alias(_TWO_HOP_SELF_LOOP_COL)),
        ])
        counts = (in_counts, out_counts, int(loops.item() or 0))  # polars frames; DataFrameT pins pandas
    else:
        domain_ids = endpoint_membership_domain(domain_nodes[node_col].drop_duplicates(), engine)
        filtered_edges = edge_domain[edge_domain[src_col].isin(domain_ids) & edge_domain[dst_col].isin(domain_ids)]
        counts = (
            filtered_edges.groupby(dst_col, sort=False).size().reset_index(name=_TWO_HOP_IN_COUNT_COL),
            filtered_edges.groupby(src_col, sort=False).size().reset_index(name=_TWO_HOP_OUT_COUNT_COL),
            int((filtered_edges[src_col] == filtered_edges[dst_col]).sum()),
        )
    return counts


def _connected_join_post_property_columns(plan: ConnectedMatchJoinPlan, alias: str) -> List[str]:
    prefix = f"{alias}."
    out: List[str] = []

    def walk(value: Any) -> None:
        if isinstance(value, str):
            if value.startswith(prefix):
                prop = value[len(prefix):]
                if prop and prop not in out:
                    out.append(prop)
            return
        if isinstance(value, Mapping):
            for item in value.values():
                walk(item)
            return
        if isinstance(value, (list, tuple)):
            for item in value:
                walk(item)

    for op in plan.post_join_chain.chain:
        if isinstance(op, ASTCall):
            walk(op.params)
    return out


def _connected_join_two_star_split_residuals(
    plan: ConnectedMatchJoinPlan,
    alias_targets: Mapping[str, ASTObject],
    materialized_aliases: Set[str],
) -> Optional[Tuple[Dict[str, List[str]], "Chain"]]:
    """Split leading post-join ``where_rows`` residuals by single node alias.

    #1729's connected-join lowering emits row predicates it cannot push into ``filter_dict``
    (e.g. ``toLower(i.interest) = toLower('fine dining')``) as leading ``where_rows`` ops in
    ``post_join_chain``. The structural fast paths cannot apply a residual to the aggregated
    frame, but a residual that references exactly ONE node alias the fast path materializes can
    be applied to that alias's node set before counting. Returns ``(alias -> [expr, ...],
    remaining_chain)`` when every leading residual is so attributable, or ``None`` when any
    leading residual spans >1 alias, references a non-materialized alias, or is not a bare
    ``expr`` residual -- the caller then declines to the slow path.
    """
    from graphistry.compute.gfql.cypher.lowering import _expr_match_aliases

    ops = list(plan.post_join_chain.chain)
    residuals: Dict[str, List[str]] = {}
    consumed = 0
    for op in ops:
        if not (isinstance(op, ASTCall) and op.function == "where_rows"):
            break
        params = op.params or {}
        expr = params.get("expr")
        if params.get("filter_dict") or not isinstance(expr, str):
            return None
        try:
            aliases = _expr_match_aliases(
                expr, alias_targets=alias_targets, params=None, field="where", line=0, column=0
            )
        except Exception:
            return None
        attributable = {alias for alias in aliases if alias in materialized_aliases}
        if len(aliases) != 1 or len(attributable) != 1:
            return None
        residuals.setdefault(next(iter(attributable)), []).append(expr)
        consumed += 1
    rest = Chain(ops[consumed:], where=plan.post_join_chain.where)
    return residuals, rest


def _residual_polars_expr(
    expr: str, alias: str, schema: NodeDtypes
) -> Optional['pl.Expr']:
    """Translate a single-alias residual to a native polars expression, or None to fall back.

    Behaviour -- coverage, declines, and parity with the ``where_rows`` fallback --
    is specified by ``test_residual_polars_native.py``, not restated here.

    Two things that file cannot express:

    * Guards are INHERITED, not reimplemented. This calls the same parser and same
      ``lower_expr`` as the fallback over a bijection of the same frame, so adding a
      guard here would duplicate one that already applies. Tests would still pass.
    * ``columns_nan_free=True`` (#1832) skips the NaN mask for BARE COLUMN operands
      only: frames here are projections of ``_nodes``, which ingest ran through
      ``nan_clean._pl_nan_to_null``, and projection cannot introduce NaN. A COMPUTED
      float operand keeps the mask, because in-query math manufactures NaN no ingest
      removed. Get this wrong and answers are silently incorrect on NaN.
    """
    from graphistry.compute.gfql.lazy.engine.polars.row_pipeline import (
        lower_single_alias_predicate,
    )

    return lower_single_alias_predicate(expr, alias, schema, columns_nan_free=True)


def _connected_join_apply_node_residuals(
    base_graph: Plottable,
    node_frame: DataFrameT,
    alias: str,
    exprs: Sequence[str],
    node_col: str,
    *,
    engine: Engine,
) -> DataFrameT:
    """Filter a fast-path node frame by single-alias post-join residual expressions.

    Native lane (polars): the residual is lowered by the SAME native polars row lowering the
    fallback's ``where_rows`` chain would use (``_residual_polars_expr``), so it becomes one
    ``frame.filter(expr)`` with no chain dispatch. Whatever that lowering declines falls
    back to the chain below, so semantics never diverge — the native lane's accept set, its
    decline set and its answers are the fallback's, by construction.

    ALL-OR-NOTHING per alias: one untranslatable expr sends the WHOLE group to the fallback
    rather than mixing a native filter with a chain filter, so a group is only ever evaluated
    by one of the two routes.

    Fallback: reuses the row pipeline's ``where_rows`` evaluator (identical semantics to
    the slow path, so toLower/etc. behave exactly as they would post-join) by aliasing
    the node columns to ``alias.col`` and dispatching a where_rows chain, then renaming
    back. ``validate_schema`` is disabled because the residual references flat
    ``alias.col`` columns rather than a bound graph element.
    """
    is_polars = "polars" in type(node_frame).__module__
    if is_polars:
        translated = [_residual_polars_expr(e, alias, dict(node_frame.schema)) for e in exprs]
        if all(t is not None for t in translated):
            out = node_frame
            for t in translated:
                out = out.filter(t)
            return cast(DataFrameT, out)
        aliased = node_frame.rename({col: f"{alias}.{col}" for col in node_frame.columns})
    else:
        aliased = node_frame.rename(columns={col: f"{alias}.{col}" for col in node_frame.columns})
    from graphistry.compute.chain import chain as _chain_fn

    aliased_graph = base_graph.nodes(aliased, f"{alias}.{node_col}")
    filtered_graph = _chain_fn(
        aliased_graph,
        [ASTCall("where_rows", {"expr": expr}) for expr in exprs],
        engine=EngineAbstract(engine.value),
        validate_schema=False,
    )
    filtered = cast(DataFrameT, filtered_graph._nodes)
    if is_polars:
        return cast(DataFrameT, filtered.rename({f"{alias}.{col}": col for col in node_frame.columns}))
    return cast(DataFrameT, filtered.rename(columns={f"{alias}.{col}": col for col in node_frame.columns}))


def _connected_join_filter_node_frames_by_residuals(
    base_graph: Plottable,
    residual_map: Mapping[str, Sequence[str]],
    frames: Mapping[str, DataFrameT],
    node_col: str,
    *,
    engine: Engine,
) -> Dict[str, DataFrameT]:
    """Apply each alias's post-join residuals to its materialized node frame."""
    out: Dict[str, DataFrameT] = dict(frames)
    for alias, exprs in residual_map.items():
        if alias in out and exprs:
            out[alias] = _connected_join_apply_node_residuals(
                base_graph, out[alias], alias, exprs, node_col, engine=engine
            )
    return out



def _connected_join_two_star_fused_polars(
    nodes: DataFrameT,
    edges: DataFrameT,
    *,
    node_col: str,
    src_col: str,
    dst_col: str,
    residual_map: Dict[str, List[Any]],
    shared_alias: str,
    first_end_alias: str,
    second_end_alias: str,
    first_start_fd: Optional[dict],
    second_start_fd: Optional[dict],
    first_end_fd: Optional[dict],
    second_end_fd: Optional[dict],
    first_edge_match: Optional[dict],
    second_edge_match: Optional[dict],
    group_prop_refs: List[Tuple[str, str]],
    output_group_keys: List[str],
    agg_alias: str,
    order_keys: List[Tuple[str, bool]],
    limit_value: Optional[int],
    select_items: Optional[List[Tuple[str, str]]],
) -> Optional[DataFrameT]:
    """FUSED lazy lane (#1755 lane-1): the whole two-star grouped-count as ONE lazy
    plan, collected once. Value-identical to the eager lane, including the
    empty-match boundary (openCypher n=0 single-row vs 0x0 frame). Returns None to
    decline (untranslatable residual, missing group property) so the caller falls
    through to the eager path. Both frames must already be engine-converted polars
    frames.

    Minimal-join plan: two provably redundant restrictions are dropped -- the
    left arm's shared-domain semi-join (subsumed by the final inner join on the
    shared key) and the right arm's second-leaf semi-join when the unique-keyed
    group-property lookup subsumes it. The subsumption proofs, plan shapes, and
    boundary parity are pinned in test_residual_polars_native.py (plan-shape pins
    + both-sides differential).
    """
    import polars as pl
    from graphistry.compute.gfql.lazy.engine.polars.predicates import filter_expr_by_dict_polars

    if isinstance(nodes, pl.LazyFrame) or isinstance(edges, pl.LazyFrame):
        return None  # eager lane owns LazyFrame inputs (schema probes on a LazyFrame warn/cost)
    frame_aliases = {shared_alias, first_end_alias, second_end_alias}
    node_schema = dict(nodes.schema)
    residual_exprs: Dict[str, List["pl.Expr"]] = {}
    for r_alias, r_exprs in residual_map.items():
        if r_alias not in frame_aliases:
            continue  # mirror the eager path: residuals for unbound aliases are not applied here
        r_translated = [_residual_polars_expr(e, r_alias, node_schema) for e in r_exprs]
        if any(t is None for t in r_translated):
            return None
        residual_exprs[r_alias] = [t for t in r_translated if t is not None]
    for _, prop in group_prop_refs:
        if prop not in nodes.columns:
            return None
    # Branch-local scans avoid Polars 2.x CSE CACHE overhead (about 2x here).
    def _alias_nodes_lf(fds: List[Optional[dict]], r_alias: str) -> "pl.LazyFrame":
        lf = nodes.lazy()
        for fd in fds:
            fe = filter_expr_by_dict_polars(nodes, fd)
            if fe is not None:
                lf = lf.filter(fe)
        for rexpr in residual_exprs.get(r_alias, []):
            lf = lf.filter(rexpr)
        return lf

    shared_lf = _alias_nodes_lf([first_start_fd, second_start_fd], shared_alias)
    second_leaf_lf = _alias_nodes_lf([second_end_fd], second_end_alias)
    shared_ids_lf = shared_lf.select(node_col).unique()
    first_leaf_ids_lf = _alias_nodes_lf([first_end_fd], first_end_alias).select(node_col).unique()
    second_leaf_ids_lf = second_leaf_lf.select(node_col).unique()
    fe1 = filter_expr_by_dict_polars(edges, first_edge_match)
    fe2 = filter_expr_by_dict_polars(edges, second_edge_match)
    first_edges_lf = edges.lazy().filter(fe1) if fe1 is not None else edges.lazy()
    second_edges_lf = edges.lazy().filter(fe2) if fe2 is not None else edges.lazy()
    # Left arm: no shared-domain semi-join -- subsumed by the final inner join on the shared key (pinned).
    left_arm_lf = first_edges_lf.join(first_leaf_ids_lf, left_on=dst_col, right_on=node_col, how="semi")
    left_counts_lf = left_arm_lf.group_by(src_col).len("__left_count__").rename({src_col: shared_alias})
    right_base_lf = second_edges_lf.join(shared_ids_lf, left_on=src_col, right_on=node_col, how="semi")
    if group_prop_refs:
        fused_lookup_key = "__gfql_fast_second_leaf_id__"
        lookup_lf = second_leaf_lf.select(
            [pl.col(node_col).alias(fused_lookup_key)]
            + [pl.col(prop).alias(out_col) for out_col, prop in group_prop_refs]
        ).unique(subset=[fused_lookup_key])
        # Unique-keyed inner lookup subsumes the second-leaf semi-join (pinned).
        right_base_lf = right_base_lf.join(lookup_lf, left_on=dst_col, right_on=fused_lookup_key, how="inner")
    else:
        right_base_lf = right_base_lf.join(second_leaf_ids_lf, left_on=dst_col, right_on=node_col, how="semi")
    right_rows_lf = right_base_lf.select(
        [pl.col(src_col).alias(shared_alias)] + [pl.col(key) for key in output_group_keys]
    )
    joined_lf = right_rows_lf.join(left_counts_lf, on=shared_alias, how="inner")
    # One collect; boundary-only plans collect only on the empty match.
    if output_group_keys and limit_value != 0:
        # LIMIT != 0 keeps out_df empty <=> joined empty; LIMIT 0 takes the eager tail (pinned).
        out_lf = joined_lf.group_by(output_group_keys, maintain_order=True).agg(
            pl.col("__left_count__").sum().cast(pl.Int64).alias(agg_alias))
        if order_keys:
            out_lf = out_lf.sort(
                [key for key, _ in order_keys],
                descending=[desc for _, desc in order_keys],
                nulls_last=[not desc for _, desc in order_keys],
            )
        if limit_value is not None:
            out_lf = out_lf.head(limit_value)
        if select_items is not None:
            out_lf = out_lf.select([pl.col(s_col).alias(d_col) for s_col, d_col in select_items])
        out_df = _lazy_collect(out_lf, site=CpuCollectSite.CHAIN)
        if len(out_df) == 0:
            # 0x0 frame, matching the eager generic branch (pinned).
            out_df = out_df.select([])
    else:
        joined = _lazy_collect(joined_lf, site=CpuCollectSite.CHAIN)
        if len(joined) == 0:
            # Empty-match parity probe: eager-lane left counts (WITH the shared-domain
            # restriction) decide n=0 single-row vs 0x0 frame (pinned).
            emit_zero_row = False
            if not output_group_keys:
                left_counts_df = (
                    left_arm_lf
                    .join(shared_ids_lf, left_on=src_col, right_on=node_col, how="semi")
                    .group_by(src_col)
                    .len("__left_count__")
                    .pipe(_lazy_collect)
                )
                emit_zero_row = (
                    len(left_counts_df) > 0
                    and bool(left_counts_df.select((pl.col("__left_count__") == 1).all()).item())
                )
            if not emit_zero_row:
                empty_grouped: DataFrameT = joined.select([])
                return empty_grouped
            out_df = pl.DataFrame({agg_alias: [0]}).with_columns(pl.col(agg_alias).cast(pl.Int64))
        elif output_group_keys:
            # Reachable only for LIMIT 0 grouped shapes (the lazy tail owns the rest).
            out_df = joined.group_by(output_group_keys, maintain_order=True).agg(
                pl.col("__left_count__").sum().cast(pl.Int64).alias(agg_alias))
        else:
            out_df = joined.select(pl.col("__left_count__").sum().cast(pl.Int64).alias(agg_alias))
        if order_keys:
            out_df = out_df.sort(
                [key for key, _ in order_keys],
                descending=[desc for _, desc in order_keys],
                nulls_last=[not desc for _, desc in order_keys],
            )
        if limit_value is not None:
            out_df = out_df.head(limit_value)
        if select_items is not None:
            out_df = out_df.select([pl.col(s_col).alias(d_col) for s_col, d_col in select_items])
    return cast(DataFrameT, out_df)


def _connected_join_two_star_fast_grouped_count(
    base_graph: Plottable,
    plan: ConnectedMatchJoinPlan,
    *,
    engine: Engine,
    cache_store: Optional[Dict[str, Any]] = None,
) -> Optional[DataFrameT]:
    # Per-execution cache scope: a fresh store when none is threaded in, so intra-query reuse
    # is preserved without ever persisting caches on the caller's Plottable (BLOCKER 1).
    if cache_store is None:
        cache_store = {}
    if len(plan.pattern_chains) != 2 or len(plan.pattern_shared_node_aliases) != 1:
        return None
    if len(plan.pattern_shared_node_aliases[0]) != 1:
        return None
    shared_alias = plan.pattern_shared_node_aliases[0][0]

    parsed = []
    for pattern_chain in plan.pattern_chains:
        if pattern_chain.where:
            return None
        ops = list(pattern_chain.chain)
        if len(ops) != 3:
            return None
        start_op, edge_op, end_op = ops
        if not isinstance(start_op, ASTNode) or not isinstance(edge_op, ASTEdge) or not isinstance(end_op, ASTNode):
            return None
        if getattr(start_op, "query", None) is not None or getattr(end_op, "query", None) is not None:
            return None
        if not _is_connected_fast_single_hop(edge_op):
            return None
        start_alias = getattr(start_op, "_name", None)
        end_alias = getattr(end_op, "_name", None)
        if start_alias != shared_alias or not isinstance(end_alias, str):
            return None
        parsed.append((start_op, edge_op, end_op, end_alias))

    first_start, first_edge, first_end, first_end_alias = parsed[0]
    second_start, second_edge, second_end, second_end_alias = parsed[1]
    if first_end_alias == second_end_alias:
        return None

    alias_targets: Dict[str, ASTObject] = {
        shared_alias: first_start,
        first_end_alias: first_end,
        second_end_alias: second_end,
    }
    materialized_aliases = {shared_alias, first_end_alias, second_end_alias}
    split = _connected_join_two_star_split_residuals(plan, alias_targets, materialized_aliases)
    if split is None:
        return None
    residual_map, rest_chain = split

    post_ops = [op for op in rest_chain.chain if isinstance(op, ASTCall)]
    if len(post_ops) not in (2, 3, 4, 5):
        return None
    if post_ops[0].function != "with_" or post_ops[1].function != "group_by":
        return None
    suffix = post_ops[2:]
    order_call: Optional[ASTCall] = None
    limit_call: Optional[ASTCall] = None
    select_call: Optional[ASTCall] = None
    for op in suffix:
        if op.function == "order_by" and order_call is None and limit_call is None and select_call is None:
            order_call = op
        elif op.function == "limit" and limit_call is None and select_call is None:
            limit_call = op
        elif op.function == "select" and select_call is None:
            select_call = op
        else:
            return None

    with_items_raw = post_ops[0].params.get("items")
    group_keys_raw = post_ops[1].params.get("keys")
    aggs_raw = post_ops[1].params.get("aggregations")
    if not isinstance(with_items_raw, list) or not isinstance(group_keys_raw, list) or not isinstance(aggs_raw, list):
        return None
    if len(aggs_raw) != 1:
        return None
    agg = aggs_raw[0]
    if not isinstance(agg, (tuple, list)) or len(agg) != 3 or str(agg[1]).lower() != "count":
        return None
    agg_alias = str(agg[0])
    agg_input = agg[2]

    with_items: Dict[str, Any] = {}
    for item in with_items_raw:
        if not isinstance(item, (tuple, list)) or len(item) != 2 or not isinstance(item[0], str):
            return None
        with_items[item[0]] = item[1]
    # count(p) over the shared alias now lowers `p` to its identity column
    # `p.__gfql_node_id__` (see _connected_join_alias_identity_expr); accept either the
    # bare shared alias or that identity form -- the fast count is shared-node multiplicity
    # regardless, so the identity rewrite does not change the computation.
    shared_identity = f"{shared_alias}.{NODE_IDENTITY_COLUMN}"
    if not isinstance(agg_input, str) or with_items.get(agg_input) not in (shared_alias, shared_identity):
        return None

    group_keys = [str(key) for key in group_keys_raw]
    group_prop_refs: List[Tuple[str, str]] = []
    output_group_keys: List[str] = []
    for key in group_keys:
        expr = with_items.get(key)
        if key == "__cypher_group__" and expr == 1:
            continue
        prop_ref = _property_ref(expr, (second_end_alias,))
        if prop_ref is None:
            return None
        output_group_keys.append(key)
        group_prop_refs.append((key, prop_ref[1]))

    order_keys: List[Tuple[str, bool]] = []
    if order_call is not None:
        raw_order = order_call.params.get("keys")
        if not isinstance(raw_order, list):
            return None
        available = set(output_group_keys) | {agg_alias}
        for item in raw_order:
            if not isinstance(item, (tuple, list)) or len(item) != 2 or not isinstance(item[0], str):
                return None
            if item[0] not in available:
                return None
            direction = str(item[1]).lower()
            if direction not in {"asc", "ascending", "desc", "descending"}:
                return None
            order_keys.append((item[0], direction in {"desc", "descending"}))

    limit_value: Optional[int] = None
    if limit_call is not None:
        raw_limit = limit_call.params.get("value")
        if not isinstance(raw_limit, int) or raw_limit < 0:
            return None
        limit_value = raw_limit

    select_items: Optional[List[Tuple[str, str]]] = None
    if select_call is not None:
        raw_select = select_call.params.get("items")
        if not isinstance(raw_select, list):
            return None
        select_items = []
        available = set(output_group_keys) | {agg_alias}
        for item in raw_select:
            if not isinstance(item, (tuple, list)) or len(item) != 2 or not isinstance(item[0], str) or not isinstance(item[1], str):
                return None
            if item[0] not in available:
                return None
            select_items.append((item[0], item[1]))

    nodes_obj = getattr(base_graph, "_nodes", None)
    edges_obj = getattr(base_graph, "_edges", None)
    node_col = getattr(base_graph, "_node", None)
    src_col = getattr(base_graph, "_source", None)
    dst_col = getattr(base_graph, "_destination", None)
    if nodes_obj is None or edges_obj is None or node_col is None or src_col is None or dst_col is None:
        return None
    node_col = str(node_col)
    src_col = str(src_col)
    dst_col = str(dst_col)
    if node_col not in nodes_obj.columns or src_col not in edges_obj.columns or dst_col not in edges_obj.columns:
        return None

    nodes_source = cast(DataFrameT, nodes_obj)
    nodes = df_to_engine(nodes_source, engine)
    edges = cast(DataFrameT, edges_obj)

    if engine in POLARS_ENGINES:  # pragma: no cover - polars-only, covered by polars lane
        import polars as pl
        from graphistry.compute.gfql.lazy.engine.polars.predicates import filter_by_dict_polars

        # Residual node filters (e.g. toLower(...)) must be applied to the materialized node
        # frames, so residual queries use the direct (non-cached) path -- the id/count caches
        # re-derive node sets from filter_dict alone and would drop the residual.
        if isinstance(nodes_obj, (pl.DataFrame, pl.LazyFrame)) and not residual_map:
            shared_ids = _connected_join_cached_node_ids(
                base_graph,
                nodes_source,
                [cast(Optional[dict], first_start.filter_dict), cast(Optional[dict], second_start.filter_dict)],
                node_col=node_col,
                engine=engine,
                cache_store=cache_store,
            )
            first_leaf_ids = _connected_join_cached_node_ids(
                base_graph,
                nodes_source,
                [cast(Optional[dict], first_end.filter_dict)],
                node_col=node_col,
                engine=engine,
                cache_store=cache_store,
            )
            second_leaf_ids = _connected_join_cached_node_ids(
                base_graph,
                nodes_source,
                [cast(Optional[dict], second_end.filter_dict)],
                node_col=node_col,
                engine=engine,
                cache_store=cache_store,
            )
            first_leaf_nodes = _connected_join_cached_node_filter(base_graph, nodes_source, cast(Optional[dict], first_end.filter_dict), engine=engine, cache_store=cache_store)
            second_leaf_nodes = _connected_join_cached_node_filter(base_graph, nodes_source, cast(Optional[dict], second_end.filter_dict), engine=engine, cache_store=cache_store)
            if shared_ids is None or first_leaf_ids is None or second_leaf_ids is None:
                return None
        else:
            # FUSED lazy lane (#1755 lane-1): one lazy plan, one collect at the join.
            # Returns None to fall through to the eager path (untranslatable residual,
            # missing group property). Edges are engine-converted HERE because the
            # fused lane runs native polars ops directly on them (the eager path's
            # cached edge filter does its own conversion) -- pandas edges with
            # engine='polars' (incl. WITH..MATCH reentry frames) crash otherwise.
            fused_out = _connected_join_two_star_fused_polars(
                nodes,
                df_to_engine(edges, engine),
                node_col=node_col,
                src_col=src_col,
                dst_col=dst_col,
                residual_map=residual_map,
                shared_alias=shared_alias,
                first_end_alias=first_end_alias,
                second_end_alias=second_end_alias,
                first_start_fd=cast(Optional[dict], first_start.filter_dict),
                second_start_fd=cast(Optional[dict], second_start.filter_dict),
                first_end_fd=cast(Optional[dict], first_end.filter_dict),
                second_end_fd=cast(Optional[dict], second_end.filter_dict),
                first_edge_match=cast(Optional[dict], first_edge.edge_match),
                second_edge_match=cast(Optional[dict], second_edge.edge_match),
                group_prop_refs=group_prop_refs,
                output_group_keys=output_group_keys,
                agg_alias=agg_alias,
                order_keys=order_keys,
                limit_value=limit_value,
                select_items=select_items,
            )
            if fused_out is not None:
                return fused_out
            shared_nodes = filter_by_dict_polars(nodes, cast(Optional[dict], first_start.filter_dict))
            shared_nodes = filter_by_dict_polars(shared_nodes, cast(Optional[dict], second_start.filter_dict))
            first_leaf_nodes = filter_by_dict_polars(nodes, cast(Optional[dict], first_end.filter_dict))
            second_leaf_nodes = filter_by_dict_polars(nodes, cast(Optional[dict], second_end.filter_dict))
            if residual_map:
                _frames = _connected_join_filter_node_frames_by_residuals(
                    base_graph,
                    residual_map,
                    {shared_alias: shared_nodes, first_end_alias: first_leaf_nodes, second_end_alias: second_leaf_nodes},
                    node_col,
                    engine=engine,
                )
                shared_nodes, first_leaf_nodes, second_leaf_nodes = _frames[shared_alias], _frames[first_end_alias], _frames[second_end_alias]
            shared_ids = shared_nodes.select(node_col).unique()
            first_leaf_ids = first_leaf_nodes.select(node_col).unique()
            second_leaf_ids = second_leaf_nodes.select(node_col).unique()
        first_edges = _connected_join_cached_edge_filter(base_graph, edges, cast(Optional[dict], first_edge.edge_match), engine=engine, cache_store=cache_store)
        second_edges = _connected_join_cached_edge_filter(base_graph, edges, cast(Optional[dict], second_edge.edge_match), engine=engine, cache_store=cache_store)

        for _, prop in group_prop_refs:
            if prop not in second_leaf_nodes.columns:
                return None

        def singleton_id(ids: Any) -> Any:
            if not isinstance(ids, pl.DataFrame) or len(ids) != 1:
                return _CACHE_MISSING
            return ids.get_column(node_col)[0]

        first_leaf_singleton = singleton_id(first_leaf_ids)
        second_leaf_singleton = singleton_id(second_leaf_ids)

        cached_left_counts: Optional[DataFrameT] = None
        if first_leaf_singleton is not _CACHE_MISSING and not residual_map:
            shared_ids_for_left = shared_ids.rename({node_col: shared_alias}) if node_col != shared_alias else shared_ids
            cached_left_counts = _connected_join_cached_first_arm_shared_counts(
                base_graph,
                nodes_source,
                edges,
                first_edges,
                shared_ids_for_left,
                cast(Optional[dict], first_edge.edge_match),
                cast(Optional[dict], first_start.filter_dict),
                cast(Optional[dict], second_start.filter_dict),
                first_leaf_singleton,
                shared_alias=shared_alias,
                src_col=src_col,
                dst_col=dst_col,
                engine=engine,
                cache_store=cache_store,
            )
            # Unreachable under the current lowering: _connected_join_cached_first_arm_shared_counts
            # only returns None when a filter/edge/dst cache key is uncacheable, but every value
            # that reaches this cached polars path is cacheable (scalar equality pushes as scalars;
            # comparisons/toLower/ranges lower to residuals routed off the cached path). Kept as a
            # defensive fallback; excluded from coverage since no legitimate query reaches it.
            if cached_left_counts is None:  # pragma: no cover
                cached_left_counts = _connected_join_cached_singleton_dst_source_counts(
                    base_graph,
                    edges,
                    first_edges,
                    cast(Optional[dict], first_edge.edge_match),
                    first_leaf_singleton,
                    src_col=src_col,
                    dst_col=dst_col,
                    engine=engine,
                    cache_store=cache_store,
                )
        if cached_left_counts is not None:
            if shared_alias in cached_left_counts.columns:
                left_counts = cached_left_counts
            else:
                left_counts = (
                    cached_left_counts
                    .join(shared_ids, left_on=src_col, right_on=node_col, how="semi")
                    .rename({src_col: shared_alias})
                )
        elif first_leaf_singleton is _CACHE_MISSING:
            left_edges = (
                first_edges
                .join(shared_ids, left_on=src_col, right_on=node_col, how="semi")
                .join(first_leaf_ids, left_on=dst_col, right_on=node_col, how="semi")
            )
            left_counts = (
                left_edges
                .group_by(src_col)
                .len("__left_count__")
                .rename({src_col: shared_alias})
            )
        else:
            left_edges = (
                first_edges
                .filter(pl.col(dst_col) == first_leaf_singleton)
                .join(shared_ids, left_on=src_col, right_on=node_col, how="semi")
            )
            left_counts = (
                left_edges
                .group_by(src_col)
                .len("__left_count__")
                .rename({src_col: shared_alias})
            )
        cached_right_rows = None if residual_map else _connected_join_cached_second_arm_group_rows(
            base_graph,
            nodes_source,
            edges,
            second_edges,
            shared_ids,
            second_leaf_ids,
            second_leaf_nodes,
            cast(Optional[dict], first_start.filter_dict),
            cast(Optional[dict], second_start.filter_dict),
            cast(Optional[dict], second_end.filter_dict),
            cast(Optional[dict], second_edge.edge_match),
            second_leaf_singleton,
            group_prop_refs,
            output_group_keys,
            node_col=node_col,
            src_col=src_col,
            dst_col=dst_col,
            engine=engine,
            cache_store=cache_store,
        )
        if cached_right_rows is not None:
            right_rows = cached_right_rows if src_col == shared_alias else cached_right_rows.rename({src_col: shared_alias})
        else:
            if second_leaf_singleton is _CACHE_MISSING:
                right_base = (
                    second_edges
                    .join(shared_ids, left_on=src_col, right_on=node_col, how="semi")
                    .join(second_leaf_ids, left_on=dst_col, right_on=node_col, how="semi")
                )
            else:
                right_base = (
                    second_edges
                    .filter(pl.col(dst_col) == second_leaf_singleton)
                    .join(shared_ids, left_on=src_col, right_on=node_col, how="semi")
                )
            if group_prop_refs:
                lookup_key = "__gfql_fast_second_leaf_id__"
                lookup_exprs = [pl.col(node_col).alias(lookup_key)] + [pl.col(prop).alias(out_col) for out_col, prop in group_prop_refs]
                # Dedup by node identity to match the pandas drop_duplicates(subset=[node_col]);
                # a duplicate node row would otherwise multiply the join and over-count.
                second_lookup = second_leaf_nodes.select(lookup_exprs).unique(subset=[lookup_key])
                right_base = right_base.join(second_lookup, left_on=dst_col, right_on=lookup_key, how="inner")
            right_rows = right_base.select([pl.col(src_col).alias(shared_alias)] + [pl.col(key) for key in output_group_keys])
        if not output_group_keys and len(left_counts) > 0 and bool(left_counts.select((pl.col("__left_count__") == 1).all()).item()):
            matched_rows = right_rows.join(left_counts.select(shared_alias), on=shared_alias, how="semi")
            out_df = matched_rows.select(pl.len().cast(pl.Int64).alias(agg_alias))
        else:
            joined = right_rows.join(left_counts, on=shared_alias, how="inner")
            if len(joined) == 0:
                empty_grouped: DataFrameT = joined.select([])
                return empty_grouped
            if output_group_keys:
                out_df = joined.group_by(output_group_keys, maintain_order=True).agg(pl.col("__left_count__").sum().cast(pl.Int64).alias(agg_alias))
            else:
                out_df = joined.select(pl.col("__left_count__").sum().cast(pl.Int64).alias(agg_alias))
        if order_keys:
            # openCypher orders NULL as the largest value: ASC -> nulls last, DESC -> nulls
            # first. Polars defaults to nulls-first, which flips WHICH ROW an ORDER BY ... LIMIT
            # returns, so pin nulls_last per key.
            out_df = out_df.sort(
                [key for key, _ in order_keys],
                descending=[desc for _, desc in order_keys],
                nulls_last=[not desc for _, desc in order_keys],
            )
        if limit_value is not None:
            out_df = out_df.head(limit_value)
        if select_items is not None:
            out_df = out_df.select([pl.col(src).alias(dst) for src, dst in select_items])
        return cast(DataFrameT, out_df)

    filter_engine = EngineAbstract(engine.value)
    shared_nodes = filter_by_dict(nodes, cast(Optional[dict], first_start.filter_dict), engine=filter_engine)
    shared_nodes = filter_by_dict(shared_nodes, cast(Optional[dict], second_start.filter_dict), engine=filter_engine)
    first_leaf_nodes = filter_by_dict(nodes, cast(Optional[dict], first_end.filter_dict), engine=filter_engine)
    second_leaf_nodes = filter_by_dict(nodes, cast(Optional[dict], second_end.filter_dict), engine=filter_engine)
    if residual_map:
        _frames = _connected_join_filter_node_frames_by_residuals(
            base_graph,
            residual_map,
            {shared_alias: shared_nodes, first_end_alias: first_leaf_nodes, second_end_alias: second_leaf_nodes},
            node_col,
            engine=engine,
        )
        shared_nodes, first_leaf_nodes, second_leaf_nodes = _frames[shared_alias], _frames[first_end_alias], _frames[second_end_alias]
    first_edges = _connected_join_cached_edge_filter(base_graph, edges, cast(Optional[dict], first_edge.edge_match), engine=engine, cache_store=cache_store)
    second_edges = _connected_join_cached_edge_filter(base_graph, edges, cast(Optional[dict], second_edge.edge_match), engine=engine, cache_store=cache_store)

    shared_ids = endpoint_membership_domain(shared_nodes[node_col].drop_duplicates(), engine)
    first_leaf_ids = endpoint_membership_domain(first_leaf_nodes[node_col].drop_duplicates(), engine)
    second_leaf_ids = endpoint_membership_domain(second_leaf_nodes[node_col].drop_duplicates(), engine)
    for _, prop in group_prop_refs:
        if prop not in second_leaf_nodes.columns:
            return None

    left_edges = first_edges[first_edges[src_col].isin(shared_ids) & first_edges[dst_col].isin(first_leaf_ids)]
    left_counts = left_edges.groupby(src_col, sort=False).size().reset_index(name="__left_count__").rename(columns={src_col: shared_alias})
    right_base = second_edges[second_edges[src_col].isin(shared_ids) & second_edges[dst_col].isin(second_leaf_ids)]
    if group_prop_refs:
        lookup_key = "__gfql_fast_second_leaf_id__"
        prop_cols = []
        for _, prop in group_prop_refs:
            # A group prop naming the node-id column reads the key series, exactly like the grouped-aggregate lookup below: selecting it twice yields a duplicate-column frame whose per-column reads are frames, not series.
            if prop != node_col and prop not in prop_cols:
                prop_cols.append(prop)
        second_lookup_src = second_leaf_nodes[[node_col] + prop_cols].drop_duplicates(subset=[node_col])
        # ONE frame construction, not rename()-then-per-column writes (twin of the
        # grouped-aggregate lookup below): column-by-column writes leave the frame
        # unconsolidated and the merge pays per-block take + vstack for it (#1918).
        projected: Dict[str, SeriesT] = {lookup_key: second_lookup_src[node_col]}
        for out_col, prop in group_prop_refs:
            projected[out_col] = projected[lookup_key] if prop == node_col else second_lookup_src[prop]
        second_lookup = df_cons(engine)(projected)
        right_base = right_base.merge(second_lookup, left_on=dst_col, right_on=lookup_key, how="inner")
    right_rows = right_base[[src_col] + output_group_keys].rename(columns={src_col: shared_alias})
    joined = right_rows.merge(left_counts, on=shared_alias, how="inner")
    if len(joined) == 0:
        return df_cons(engine)()
    if output_group_keys:
        out_df = joined.groupby(output_group_keys, sort=False, dropna=False)["__left_count__"].sum().reset_index(name=agg_alias)
    else:
        out_df = pd.DataFrame({agg_alias: [int(joined["__left_count__"].sum())]})
    if order_keys:
        out_df = cast(DataFrameT, out_df.sort_values(by=[key for key, _ in order_keys], ascending=[not desc for _, desc in order_keys]))
    if limit_value is not None:
        out_df = cast(DataFrameT, out_df.head(limit_value))
    if select_items is not None:
        out_df = out_df[[src for src, _ in select_items]].rename(columns={src: dst for src, dst in select_items})
    return df_to_engine(out_df.reset_index(drop=True), engine)


def _connected_join_two_star_fast_rows(
    base_graph: Plottable,
    plan: ConnectedMatchJoinPlan,
    *,
    engine: Engine,
    cache_store: Optional[Dict[str, Any]] = None,
) -> Optional[DataFrameT]:
    """Fast rows for T1 two-star connected joins.

    Supported shape: ``(p)-[r1]->(i), (p)-[r2]->(c)`` where both arms are fixed
    forward one-hop patterns, share the same start node alias, have no residual
    per-arm row filters, and downstream projections need at most properties from
    the second leaf alias. The returned frame preserves row multiplicity, then
    the normal row pipeline handles RETURN/GROUP/ORDER/LIMIT.
    """
    # Per-execution cache scope (see _connected_join_two_star_fast_grouped_count); never
    # persisted on the caller's Plottable.
    if cache_store is None:
        cache_store = {}
    if len(plan.pattern_chains) != 2 or len(plan.pattern_shared_node_aliases) != 1:
        return None
    if len(plan.pattern_shared_node_aliases[0]) != 1:
        return None
    shared_alias = plan.pattern_shared_node_aliases[0][0]

    parsed = []
    for pattern_chain in plan.pattern_chains:
        if pattern_chain.where:
            return None
        ops = list(pattern_chain.chain)
        if len(ops) != 3:
            return None
        start_op, edge_op, end_op = ops
        if not isinstance(start_op, ASTNode) or not isinstance(edge_op, ASTEdge) or not isinstance(end_op, ASTNode):
            return None
        if getattr(start_op, "query", None) is not None or getattr(end_op, "query", None) is not None:
            return None
        if not _is_connected_fast_single_hop(edge_op):
            return None
        start_alias = getattr(start_op, "_name", None)
        end_alias = getattr(end_op, "_name", None)
        if start_alias != shared_alias or not isinstance(end_alias, str):
            return None
        parsed.append((start_op, edge_op, end_op, end_alias))

    first_start, first_edge, first_end, first_end_alias = parsed[0]
    second_start, second_edge, second_end, second_end_alias = parsed[1]
    if first_end_alias == second_end_alias:
        return None

    attach_aliases = plan.pattern_attach_prop_aliases
    if not attach_aliases or len(attach_aliases) != 2:
        return None
    normalized_attach_aliases: List[Tuple[str, ...]] = []
    for aliases in attach_aliases:
        if aliases is None:
            return None
        normalized_attach_aliases.append(aliases)
    needed_attach_aliases = {alias for aliases in normalized_attach_aliases for alias in aliases}
    if any(alias != second_end_alias for alias in needed_attach_aliases):
        return None
    second_props_needed = _connected_join_post_property_columns(plan, second_end_alias)
    # A bare aggregate over the second leaf (count(c) / count(DISTINCT c)) lowers `c` to its
    # identity column c.__gfql_node_id__, which is NOT a materializable node property here --
    # fast_rows would drop it and post_join's count(c.__gfql_node_id__) would dereference a
    # missing column. Decline to the (correct) slow path in that case.
    if NODE_IDENTITY_COLUMN in second_props_needed:
        return None
    if second_end_alias in needed_attach_aliases and not second_props_needed:
        return None

    nodes_obj = getattr(base_graph, "_nodes", None)
    edges_obj = getattr(base_graph, "_edges", None)
    node_col = getattr(base_graph, "_node", None)
    src_col = getattr(base_graph, "_source", None)
    dst_col = getattr(base_graph, "_destination", None)
    if nodes_obj is None or edges_obj is None or node_col is None or src_col is None or dst_col is None:
        return None
    node_col = str(node_col)
    src_col = str(src_col)
    dst_col = str(dst_col)
    if node_col not in nodes_obj.columns or src_col not in edges_obj.columns or dst_col not in edges_obj.columns:
        return None

    nodes = df_to_engine(cast(DataFrameT, nodes_obj), engine)
    edges = cast(DataFrameT, edges_obj)

    if engine in POLARS_ENGINES:
        import polars as pl
        from graphistry.compute.gfql.lazy.engine.polars.predicates import filter_by_dict_polars

        shared_nodes = filter_by_dict_polars(nodes, cast(Optional[dict], first_start.filter_dict))
        shared_nodes = filter_by_dict_polars(shared_nodes, cast(Optional[dict], second_start.filter_dict))
        first_leaf_nodes = filter_by_dict_polars(nodes, cast(Optional[dict], first_end.filter_dict))
        second_leaf_nodes = filter_by_dict_polars(nodes, cast(Optional[dict], second_end.filter_dict))
        first_edges = _connected_join_cached_edge_filter(base_graph, edges, cast(Optional[dict], first_edge.edge_match), engine=engine, cache_store=cache_store)
        second_edges = _connected_join_cached_edge_filter(base_graph, edges, cast(Optional[dict], second_edge.edge_match), engine=engine, cache_store=cache_store)

        shared_ids = shared_nodes.select(node_col).unique()
        first_leaf_ids = first_leaf_nodes.select(node_col).unique()
        second_leaf_ids = second_leaf_nodes.select(node_col).unique()
        second_props = [col for col in second_props_needed if col in second_leaf_nodes.columns]

        left_rows = (
            first_edges
            .join(shared_ids, left_on=src_col, right_on=node_col, how="semi")
            .join(first_leaf_ids, left_on=dst_col, right_on=node_col, how="semi")
            .select(pl.col(src_col).alias(shared_alias))
        )
        right_base = (
            second_edges
            .join(shared_ids, left_on=src_col, right_on=node_col, how="semi")
            .join(second_leaf_ids, left_on=dst_col, right_on=node_col, how="semi")
        )
        if second_props:
            second_lookup_key = "__gfql_fast_second_leaf_id__"
            # Dedup by node identity (matches pandas drop_duplicates(subset=[node_col])); a
            # duplicate node row would otherwise multiply the join and inflate row multiplicity.
            second_lookup = second_leaf_nodes.select([node_col] + second_props).unique(subset=[node_col]).rename({node_col: second_lookup_key})
            second_lookup = second_lookup.rename({col: f"{second_end_alias}.{col}" for col in second_props})
            right_base = right_base.join(second_lookup, left_on=dst_col, right_on=second_lookup_key, how="inner")
        right_select = [pl.col(src_col).alias(shared_alias)] + [pl.col(f"{second_end_alias}.{col}") for col in second_props]
        right_rows = right_base.select(right_select)
        return cast(DataFrameT, left_rows.join(right_rows, on=shared_alias, how="inner"))

    filter_engine = EngineAbstract(engine.value)
    shared_nodes = filter_by_dict(nodes, cast(Optional[dict], first_start.filter_dict), engine=filter_engine)
    shared_nodes = filter_by_dict(shared_nodes, cast(Optional[dict], second_start.filter_dict), engine=filter_engine)
    first_leaf_nodes = filter_by_dict(nodes, cast(Optional[dict], first_end.filter_dict), engine=filter_engine)
    second_leaf_nodes = filter_by_dict(nodes, cast(Optional[dict], second_end.filter_dict), engine=filter_engine)
    first_edges = _connected_join_cached_edge_filter(base_graph, edges, cast(Optional[dict], first_edge.edge_match), engine=engine, cache_store=cache_store)
    second_edges = _connected_join_cached_edge_filter(base_graph, edges, cast(Optional[dict], second_edge.edge_match), engine=engine, cache_store=cache_store)

    shared_ids = endpoint_membership_domain(shared_nodes[node_col].drop_duplicates(), engine)
    first_leaf_ids = endpoint_membership_domain(first_leaf_nodes[node_col].drop_duplicates(), engine)
    second_leaf_ids = endpoint_membership_domain(second_leaf_nodes[node_col].drop_duplicates(), engine)
    second_props = [col for col in second_props_needed if col in second_leaf_nodes.columns]

    left_edges = first_edges[first_edges[src_col].isin(shared_ids) & first_edges[dst_col].isin(first_leaf_ids)]
    left_rows = left_edges[[src_col]].rename(columns={src_col: shared_alias})
    right_base = second_edges[second_edges[src_col].isin(shared_ids) & second_edges[dst_col].isin(second_leaf_ids)]
    if second_props:
        second_lookup_key = "__gfql_fast_second_leaf_id__"
        second_lookup_cols = [node_col] + second_props
        second_lookup = second_leaf_nodes[second_lookup_cols].drop_duplicates(subset=[node_col]).rename(
            columns={
                node_col: second_lookup_key,
                **{col: f"{second_end_alias}.{col}" for col in second_props},
            }
        )
        right_base = right_base.merge(second_lookup, left_on=dst_col, right_on=second_lookup_key, how="inner")
    right_cols = [src_col] + [f"{second_end_alias}.{col}" for col in second_props]
    right_rows = right_base[right_cols].rename(columns={src_col: shared_alias})
    return cast(DataFrameT, left_rows.merge(right_rows, on=shared_alias, how="inner"))


def _self_loop_rows(
    edges: DataFrameT,
    *,
    src_col: str,
    dst_col: str,
    engine: Engine,
) -> DataFrameT:
    """The ``src == dst`` rows of ``edges``. NULL endpoints drop: ``null == null`` is False."""
    if engine in POLARS_ENGINES:
        import polars as pl
        pl_edges: "pl.DataFrame" = edges  # engine seam: polars frame rides engine-agnostic DataFrameT
        return pl_edges.filter(pl.col(src_col) == pl.col(dst_col))
    return cast(DataFrameT, edges[edges[src_col] == edges[dst_col]])


def _self_loops_in_domains_polars(
    loops: "pl.DataFrame",
    domains: Sequence["pl.DataFrame"],
    *,
    node_col: str,
    src_col: str,
) -> int:
    """Polars arm of ``_self_loops_in_domains`` -- fully typed, no ignores."""
    for domain in domains:
        if loops.height == 0:
            return 0
        loops = loops.join(
            domain.select(node_col).unique(),
            left_on=src_col, right_on=node_col, how="semi",
        )
    return loops.height


def _self_loops_in_domains_indexable(
    loops: DataFrameT,
    domains: Sequence[DataFrameT],
    *,
    node_col: str,
    src_col: str,
    engine: Engine,
) -> int:
    """cudf arm of ``_self_loops_in_domains`` -- device-side hashing, no host round-trip."""
    for domain in domains:
        if len(loops) == 0:
            return 0
        ids = endpoint_membership_domain(domain[node_col], engine)
        loops = loops[loops[src_col].isin(ids)]
    return int(len(loops))


#: Unique-loop-value count up to which the pandas arm probes each value with one
#: vectorized equality scan instead of hashing a whole domain column (pinned).
_SELF_LOOP_PROBE_LIMIT: Final[int] = 16


def _self_loops_in_domains_pandas(
    loops: DataFrameT,
    domains: Sequence[DataFrameT],
    *,
    node_col: str,
    src_col: str,
) -> int:
    """pandas arm of ``_self_loops_in_domains``.

    Never hashes a domain column: self-loop rows are few, so membership is answered
    by per-value equality scans (or, past the probe limit, by hashing the loop side).
    """
    loop_vals = loops[src_col]
    for domain in domains:
        if len(loop_vals) == 0:
            return 0
        domain_arr = domain[node_col].to_numpy()
        unique_vals = pd.unique(loop_vals.to_numpy())
        if len(unique_vals) <= _SELF_LOOP_PROBE_LIMIT:
            present = [value for value in unique_vals if (domain_arr == value).any()]
        else:
            domain_series = pd.Series(domain_arr)
            present = list(pd.unique(domain_series[domain_series.isin(unique_vals)]))
        loop_vals = loop_vals[loop_vals.isin(present)]
    return int(len(loop_vals))


def _self_loops_in_domains(
    loops: DataFrameT,
    domains: Sequence[DataFrameT],
    *,
    node_col: str,
    src_col: str,
    engine: Engine,
) -> int:
    """``|{e in loops : src(e) is in EVERY domain}|``, given the self-loop rows."""
    if engine in POLARS_ENGINES:
        pl_loops: "pl.DataFrame" = loops  # engine seam: polars frame rides engine-agnostic DataFrameT
        pl_domains: Sequence["pl.DataFrame"] = domains  # engine seam: polars frames ride engine-agnostic DataFrameT
        return _self_loops_in_domains_polars(
            pl_loops, pl_domains, node_col=node_col, src_col=src_col)
    if engine == Engine.PANDAS:
        return _self_loops_in_domains_pandas(
            loops, domains, node_col=node_col, src_col=src_col)
    return _self_loops_in_domains_indexable(
        loops, domains, node_col=node_col, src_col=src_col, engine=engine)


def _self_loops_in_all_domains(
    edges: DataFrameT,
    domains: Sequence[DataFrameT],
    *,
    node_col: str,
    src_col: str,
    dst_col: str,
    engine: Engine,
) -> int:
    """``|{e : src(e) == dst(e) == v and v is in EVERY domain}|``.

    NULL endpoints never count: ``null == null`` is False on all three engines.
    """
    loops = _self_loop_rows(edges, src_col=src_col, dst_col=dst_col, engine=engine)
    return _self_loops_in_domains(loops, domains, node_col=node_col, src_col=src_col, engine=engine)


def _edges_passing_both_relationship_filters(
    edges_obj: DataFrameT,
    first_match: Optional[FilterDict],
    second_match: Optional[FilterDict],
    *,
    src_col: str,
    dst_col: str,
    engine: Engine,
) -> DataFrameT:
    """Base edges passing BOTH arms' relationship filters, projected to endpoints."""
    both = _filter_project(df_to_engine(edges_obj, engine), first_match, None, engine=engine)
    return _filter_project(both, second_match, [src_col, dst_col], engine=engine)


def _two_hop_trail_illegal_pairs(
    edges_obj: DataFrameT,
    start_nodes: DataFrameT,
    middle_nodes: DataFrameT,
    end_nodes: DataFrameT,
    first_edges: DataFrameT,
    first_match: Optional[FilterDict],
    second_match: Optional[FilterDict],
    *,
    node_col: str,
    src_col: str,
    dst_col: str,
    engine: Engine,
) -> int:
    """Two-hop bindings the degree product counts but relationship uniqueness forbids.

    A binding is illegal iff both hops bind the SAME relationship, which under
    ``dst(r1) == src(r2) == b`` forces a self-loop at ``b`` passing both relationship
    filters with ``b`` in all three node domains: exactly one illegal pair per such
    edge, and none at all on a self-loop-free edge domain.
    """
    loops = _self_loop_rows(first_edges, src_col=src_col, dst_col=dst_col, engine=engine)
    if len(loops) == 0:
        return 0
    if first_match != second_match:
        loops = _self_loop_rows(
            _edges_passing_both_relationship_filters(
                edges_obj, first_match, second_match, src_col=src_col, dst_col=dst_col, engine=engine),
            src_col=src_col, dst_col=dst_col, engine=engine)
    return _self_loops_in_domains(
        loops, (start_nodes, middle_nodes, end_nodes),
        node_col=node_col, src_col=src_col, engine=engine)


def _filter_nodes_for_fast_count(nodes: DataFrameT, filter_dict: Optional[dict], *, engine: Engine) -> DataFrameT:
    if engine in POLARS_ENGINES:
        from graphistry.compute.gfql.lazy.engine.polars.predicates import filter_by_dict_polars
        # engine-neutral DataFrameT that IS a polars frame on this branch (see gate above)
        return cast(DataFrameT, filter_by_dict_polars(nodes, filter_dict))
    return filter_by_dict(nodes, filter_dict, engine=EngineAbstract(engine.value))


def _two_hop_count_alias(chain: Chain) -> Optional[str]:
    ops = list(chain.chain)
    if len(ops) != 4 or not all(isinstance(op, ASTCall) for op in ops):
        return None
    rows_call, with_call, group_call, select_call = cast(Tuple[ASTCall, ASTCall, ASTCall, ASTCall], tuple(ops))
    if rows_call.function != "rows" or with_call.function != "with_" or group_call.function != "group_by" or select_call.function != "select":
        return None
    if rows_call.params.get("table") != "nodes":
        return None
    if with_call.params.get("items") != [("__cypher_group__", 1)]:
        return None
    aggs = group_call.params.get("aggregations")
    if group_call.params.get("keys") != ["__cypher_group__"] or not isinstance(aggs, list) or len(aggs) != 1:
        return None
    agg = aggs[0]
    if not isinstance(agg, (tuple, list)) or len(agg) != 2 or str(agg[1]).lower() != "count":
        return None
    alias = str(agg[0])
    if select_call.params.get("items") != [(alias, alias)]:
        return None
    return alias


def _polars_scalar_int(frame: "pl.DataFrame") -> int:
    """One-cell polars frame -> int; an EMPTY sink reads as 0 (count over no rows)."""
    return 0 if frame.height == 0 else int(frame.item() or 0)


def _two_hop_count_fused_polars(
    start_nodes: DataFrameT,
    middle_nodes: DataFrameT,
    end_nodes: DataFrameT,
    first_edges: DataFrameT,
    second_edges: DataFrameT,
    *,
    node_col: str,
    src_col: str,
    dst_col: str,
    alias: str,
    illegal_pairs: Optional[int] = 0,
) -> Optional[DataFrameT]:
    """FUSED lazy lane for the DISTINCT-DOMAIN two-hop count:
    ``MATCH (a)-[]->(b)-[]->(c) RETURN count(*)`` where the three node domains and/or
    the two edge domains are not all equal.

    The eager twin in ``_execute_two_hop_count_fast_path`` issues one ``collect()``
    per op, so every intermediate materializes with every edge column attached -- the
    4-semi-join chain built a 199,939-row wide frame that the degree join immediately
    reduced to 120,586. Expressing the same five ops (3 id-dedups, 2 semi-join +
    degree-count arms, 1 degree-product sum) as ONE lazy plan lets polars push the
    src/dst projection into the semi-joins and collect once.

    Collects on the ACTIVE execution target (#1824): CPU for POLARS, the
    GPU-or-error engine for POLARS_GPU -- a non-GPU-executable plan raises NIE,
    which the dispatch records as a decline and the chain route answers.

    Algebra is character-identical to the eager twin -- the same semi-joins, the same
    ``group_by().len()``, the same ``(in*out).sum().fill_null(0).cast(Int64)`` -- so the
    value is identical, including openCypher's count-over-no-rows 0 on an empty match.
    Returns None to DECLINE (non-eager polars input, reserved count-column collision)
    so the caller falls through to the eager twin rather than answering differently.

    ``illegal_pairs`` is the relationship-uniqueness correction. An int is subtracted as
    given; ``None`` asks this lane to derive it, which it can do ONLY when both hops read
    the SAME filtered edge frame -- then the illegal ``(r, r)`` pairs are exactly the
    self-loops at nodes in all three domains. It DECLINES ``None`` on distinct frames.
    """
    import polars as pl

    frames = (start_nodes, middle_nodes, end_nodes, first_edges, second_edges)
    if not all(isinstance(frame, pl.DataFrame) for frame in frames):
        # LazyFrame (or a non-polars frame) input: the eager twin owns those. Schema
        # probes on a LazyFrame warn, and a non-polars frame has no .lazy().
        return None
    for edge_frame in (first_edges, second_edges):
        if _TWO_HOP_IN_COUNT_COL in edge_frame.columns or _TWO_HOP_OUT_COUNT_COL in edge_frame.columns:
            # DEFENSIVE decline: an edge column already carrying a degree-counter name.
            # On polars 1.42 both lanes still agree (group_by().len() replaces the
            # column, and projection pushdown drops it), but whether a name collision
            # survives projection pushdown is a polars-version-dependent detail and the
            # eager twin answers this shape correctly -- so hand it back rather than bet.
            return None

    correction_needs_both_relationship_filters = illegal_pairs is None and second_edges is not first_edges
    if correction_needs_both_relationship_filters:
        return None

    lf_first: "pl.LazyFrame" = first_edges.lazy()
    lf_second: "pl.LazyFrame" = lf_first if second_edges is first_edges else second_edges.lazy()

    def ids_of(frame: DataFrameT) -> "pl.LazyFrame":
        pl_frame: "pl.DataFrame" = frame  # engine seam: polars frame rides engine-agnostic DataFrameT
        return pl_frame.lazy().select(node_col)

    # Reuse the SAME sub-plan when the caller aliased the frames (equal filter dicts).
    start_ids = ids_of(start_nodes)
    middle_ids = start_ids if middle_nodes is start_nodes else ids_of(middle_nodes)
    end_ids = (
        start_ids
        if end_nodes is start_nodes
        else middle_ids
        if end_nodes is middle_nodes
        else ids_of(end_nodes)
    )

    in_counts = (
        lf_first
        .join(start_ids, left_on=src_col, right_on=node_col, how="semi")
        .join(middle_ids, left_on=dst_col, right_on=node_col, how="semi")
        .group_by(dst_col)
        .len(_TWO_HOP_IN_COUNT_COL)
    )
    out_counts = (
        lf_second
        .join(middle_ids, left_on=src_col, right_on=node_col, how="semi")
        .join(end_ids, left_on=dst_col, right_on=node_col, how="semi")
        .group_by(src_col)
        .len(_TWO_HOP_OUT_COUNT_COL)
    )
    if illegal_pairs is None:
        self_loops_in_all_domains_lf = (
            lf_first
            .filter(pl.col(src_col) == pl.col(dst_col))
            .join(start_ids, left_on=src_col, right_on=node_col, how="semi")
            .join(middle_ids, left_on=src_col, right_on=node_col, how="semi")
            .join(end_ids, left_on=src_col, right_on=node_col, how="semi")
            .select(pl.len().alias(_TWO_HOP_SCALAR_COL))
        )
        product_lf = (
            in_counts
            .join(out_counts, left_on=dst_col, right_on=src_col, how="inner")
            .select((pl.col(_TWO_HOP_IN_COUNT_COL) * pl.col(_TWO_HOP_OUT_COUNT_COL))
                    .sum().fill_null(0).alias(_TWO_HOP_SCALAR_COL))
        )
        product_df, loops_df = _lazy_collect_all([product_lf, self_loops_in_all_domains_lf])
        total = _polars_scalar_int(product_df) - _polars_scalar_int(loops_df)
        counted: "pl.DataFrame" = pl.DataFrame({alias: [total]}, schema={alias: pl.Int64})
        return counted  # engine seam: polars frame rides engine-agnostic DataFrameT

    total_lf = (
        in_counts
        .join(out_counts, left_on=dst_col, right_on=src_col, how="inner")
        .select(
            # `.cast(pl.Int64)` below is `pl.Expr.cast` -- a polars RUNTIME dtype conversion,
            # not `typing.cast`. The hygiene guard matches any call named `cast`, so the
            # suppression rides the line the guard reports (the head of the chained call).
            ((pl.col(_TWO_HOP_IN_COUNT_COL) * pl.col(_TWO_HOP_OUT_COUNT_COL))  # hygiene-ok: explicit-cast -- polars dtype cast
             .sum().fill_null(0) - illegal_pairs)
            .cast(pl.Int64).alias(alias)
        )
    )
    return cast(DataFrameT, _lazy_collect(total_lf))


def _two_hop_count_binding_ops(chain: Chain) -> Optional[Tuple[ASTNode, ASTEdge, ASTNode, ASTEdge, ASTNode]]:
    if not chain.chain or not isinstance(chain.chain[0], ASTCall):
        return None
    rows_call = cast(ASTCall, chain.chain[0])
    binding_ops = rows_call.params.get("binding_ops")
    if not isinstance(binding_ops, list) or len(binding_ops) != 5:
        return None
    from graphistry.compute.ast import from_json as ast_from_json
    ops = [ast_from_json(op_json, validate=False) for op_json in binding_ops]
    n0, e0, n1, e1, n2 = ops
    if not isinstance(n0, ASTNode) or not isinstance(e0, ASTEdge) or not isinstance(n1, ASTNode) or not isinstance(e1, ASTEdge) or not isinstance(n2, ASTNode):
        return None
    if not _is_connected_fast_single_hop(e0) or not _is_connected_fast_single_hop(e1):
        return None
    return n0, e0, n1, e1, n2


def _property_ref(expr: Any, valid_aliases: Sequence[str]) -> Optional[Tuple[str, str]]:
    if not isinstance(expr, str) or "." not in expr:
        return None
    alias, prop = expr.split(".", 1)
    if alias not in valid_aliases or not prop:
        return None
    return alias, prop


_GROUPED_AGG_LOOKUP_KEY_FMT = "__gfql_t3_{alias}_id__"

_LOWCARD_COUNT_MAX_GROUPS = 32
_LOWCARD_COUNT_MAX_INPUT_ROWS = 100_000


def _low_cardinality_pure_count_key(
    group_keys: Sequence[str],
    agg_specs: Sequence[Tuple[str, str, Optional[str]]],
) -> Optional[Tuple[str, str]]:
    """``(group_key, out_alias)`` iff this is a single-key, pure ``count(*)`` aggregate.

    Pure ``count(*)`` is the ONLY aggregate the alternative formulation below can express,
    and the only one value-identical to ``pl.len()``. Anything else -- a second
    group key, a second aggregate, ``avg``/``sum``/``min``/``max``, or a ``count`` over a
    named property (which counts NON-NULL values, not rows) -- declines here.

    ``out_alias == group_key`` also declines: both formulations raise polars
    ``DuplicateError`` on it, and declining keeps the twin's error rather than minting a
    second one.
    """
    if len(group_keys) != 1 or len(agg_specs) != 1:
        return None
    out_alias, func, expr_col = agg_specs[0]
    if func != "count" or expr_col is not None:
        return None
    group_key = group_keys[0]
    if out_alias == group_key:
        return None
    return group_key, out_alias


def _low_cardinality_pure_count_plan(
    work_lf: "pl.LazyFrame",
    *,
    node_col: str,
    group_keys: Sequence[str],
    agg_specs: Sequence[Tuple[str, str, Optional[str]]],
    needed_by_alias: Mapping[str, Sequence[Tuple[str, str]]],
    frames_by_alias: Mapping[str, DataFrameT],
    edge_rows: int,
) -> Optional["pl.LazyFrame"]:
    """STRICTLY ADDITIVE alternative for a single-key pure ``count(*)``: emit
    ``value_counts`` instead of ``group_by(..).agg(pl.len())``. Returns ``None`` on every
    decline and the caller keeps the existing ``group_by`` formulation, so the blast radius
    is a decline away from zero.

    The two formulations are VALUE-IDENTICAL wherever this admits -- same key rows, same
    counts, same INTEGER count dtype (both conformed off agg_types), same treatment of
    null / NaN / empty-input keys --
    and the caller's gate has already made the following ``sort`` TOTAL over the output
    rows, so neither formulation's internal row order can reach the answer. Choosing
    between them is a routing decision, not a semantic one.

    THE BOUNDS ARE STATIC AND THEY ARE UPPER BOUNDS:

    * **group cardinality <= height of the alias node frame supplying the group key.**
      The group key column is produced by an inner join that reads ``prop`` out of that one
      frame, so every group value in the aggregate input is a ``prop`` value of some row of
      it; distinct values cannot exceed its height. ``height`` is metadata.
    * **aggregate input rows <= height of the (already filtered) edge frame.** A domain
      semi-join only removes edge rows. The property inner-join can MULTIPLY them when a
      node id repeats in the node frame -- the lane deliberately does not dedup, because
      the eager twin does not -- so the bound only holds once the sole property join is
      known to be non-multiplying. Hence the two structural conditions below: exactly one
      alias may carry properties, and its node ids must be unique. That uniqueness check
      runs on a frame already known to be <= ``_LOWCARD_COUNT_MAX_GROUPS`` rows.

    BOTH BOUNDS ARE LOOSE IN THE SAFE DIRECTION: over-estimating can only make this DECLINE
    a shape the alternative would have served, never route a high-cardinality or high-row
    aggregate into the wrong formulation.

    DECLINES: a non-single-key or non-pure-``count(*)`` aggregate; a group key not supplied
    by exactly one alias; a second alias also contributing property columns (the row bound
    stops holding); a group-key alias frame taller than ``_LOWCARD_COUNT_MAX_GROUPS``,
    missing its node-id column, or carrying duplicate node ids; an edge frame taller than
    ``_LOWCARD_COUNT_MAX_INPUT_ROWS``.
    """
    import polars as pl

    keyed = _low_cardinality_pure_count_key(group_keys, agg_specs)
    if keyed is None:
        return None
    group_key, out_alias = keyed

    owners = [
        alias
        for alias, props in needed_by_alias.items()
        if any(out_col == group_key for out_col, _ in props)
    ]
    if len(owners) != 1:
        return None
    owner = owners[0]
    if any(alias != owner and props for alias, props in needed_by_alias.items()):
        return None

    owner_frame = frames_by_alias.get(owner)
    if owner_frame is None or not isinstance(owner_frame, pl.DataFrame):
        return None
    if owner_frame.height > _LOWCARD_COUNT_MAX_GROUPS:
        return None
    if node_col not in owner_frame.columns:
        return None
    if owner_frame.get_column(node_col).n_unique() != owner_frame.height:
        return None
    if edge_rows > _LOWCARD_COUNT_MAX_INPUT_ROWS:
        return None
    from graphistry.compute.gfql.lazy import ExecutionTarget, active_target
    if active_target() == ExecutionTarget.GPU:
        return None  # cudf-polars has no unnest map function; the group_by formulation is GPU-executable

    # ``name=`` (polars >= 1.0, and the declared floor is 1.29) keeps the count column out
    # of a rename, so a group key literally named ``count`` is served rather than crashing.
    counts = work_lf.select(pl.col(group_key).value_counts(name=out_alias)).unnest(group_key)
    return counts.with_columns(
        polars_conform_agg_dtype(pl.col(out_alias), "count", None, out_alias))


def _single_hop_grouped_aggregate_fused_polars(
    start_nodes: DataFrameT,
    end_nodes: DataFrameT,
    edges: DataFrameT,
    *,
    node_col: str,
    src_col: str,
    dst_col: str,
    start_alias: str,
    end_alias: str,
    needed_by_alias: Mapping[str, Sequence[Tuple[str, str]]],
    edge_keys: Mapping[str, str] = MappingProxyType({}),
    group_keys: Sequence[str],
    agg_specs: Sequence[Tuple[str, str, Optional[str]]],
    order_keys: Sequence[Tuple[str, bool]],
    limit_value: Optional[int],
) -> Optional[DataFrameT]:
    """FUSED lazy lane for the single-hop GROUPED AGGREGATE (graph-bench q1/q3/q4 shape):
    ``MATCH (a {..})-[{..}]->(b {..}) [WHERE ..] RETURN <prop> AS k, <agg> AS v
    ORDER BY .. [LIMIT n]``.

    The eager twin below issues one ``lazy().collect(_eager=True)`` per op -- two
    semi-joins, two property inner-joins, a group_by/agg, a sort and a head -- so every
    intermediate materializes and neither the ``select([src, dst])`` projection nor the
    ``head()`` can be pushed across an op boundary. Expressing the SAME op sequence as
    one lazy plan collected once lets polars push the projection into the semi-joins and
    plan the property joins against it.

    Algebra is value-identical to the eager twin: same un-deduplicated property lookups,
    same ``group_by(maintain_order=True).agg(..)``, same per-key ``nulls_last`` sort, same
    ``head``. The one deliberate divergence is that an endpoint's domain semi-join is
    emitted ONLY when that alias carries no property columns -- when it does, the property
    inner-join below hits the same filtered node frame on the same key and subsumes the
    membership restriction with identical multiplicity (see the work_lf comment), so
    dropping the semi-join cannot change the row multiset. Row ORDER stays determined
    because this lane only serves a TOTAL ORDER BY (gate below), and openCypher's
    null-largest ordering is pinned in the sort.

    ONE aggregate shape has a second, value-identical polars formulation: see
    :func:`_low_cardinality_pure_count_plan`. It is chosen only when static bounds prove
    both the group cardinality and the aggregate input rows are low, and it declines to
    this ``group_by`` everywhere else.

    Collects on the ACTIVE execution target (#1824): CPU for POLARS, the GPU-or-error
    engine for POLARS_GPU (NIE on a non-GPU-executable plan; dispatch declines to the
    chain route).

    DECLINES (returns None; the caller falls through to the untouched eager twin, so a
    decline can never answer differently):

    * a non-eager-polars input frame -- LazyFrame schema probes warn, and a
      non-polars frame has no polars ``.lazy()``;
    * a needed property column missing from its alias' node frame. The eager twin
      discovers this mid-chain and returns ``None`` from the whole fast path, so this
      METADATA-ONLY guard is hoisted BEFORE any plan is built -- otherwise the fused lane
      would answer a query the fast path is supposed to decline;
    * source and destination bound to the SAME edge column (the twin's
      ``select([src, dst])`` cannot name a column twice);
    * a projected output column that collides with an edge endpoint column or with the
      internal lookup key;
    * an aggregate the expression builder cannot translate;
    * a Categorical/Enum property column -- the twin CASTS those to ``String`` before it
      groups or aggregates, and this lane does not;
    * ``sum``/``avg`` over a non-numeric or all-null column -- the twin owns the one cypher
      aggregate type contract (``gfql/agg_types.py``), and declining keeps that contract from
      depending on which of the two lanes served the query;
    * **a result row order that ORDER BY does not fully determine** -- i.e. no ORDER BY,
      or an ORDER BY that does not mention every group key. When the sort is total over
      the output rows (group keys are unique per row, so naming them all makes it total),
      neither ``maintain_order=True`` nor sort stability can affect the answer. When it is
      NOT total, the twin's row order falls back to group FIRST-APPEARANCE order in the
      joined frame, which is join-output order -- a property a lazy plan is free to change
      by reordering or re-siding joins, and one that ``LIMIT`` turns from a cosmetic
      difference into a different ROW SET. That shape stays with the eager twin.
    """
    import polars as pl

    from graphistry.compute.gfql.lazy.engine.polars.dtypes import is_stringlike

    if not isinstance(start_nodes, pl.DataFrame) or not isinstance(end_nodes, pl.DataFrame):
        return None
    if not isinstance(edges, pl.DataFrame):
        return None
    if src_col == dst_col:
        return None
    ordered_keys = {key for key, _ in order_keys}
    if not ordered_keys or not set(group_keys).issubset(ordered_keys):
        return None

    lookup_keys = {
        start_alias: _GROUPED_AGG_LOOKUP_KEY_FMT.format(alias=start_alias),
        end_alias: _GROUPED_AGG_LOOKUP_KEY_FMT.format(alias=end_alias),
    }
    reserved_out_cols = {src_col, dst_col} | set(lookup_keys.values())
    prop_dtypes: Dict[str, Any] = {}
    for alias, node_frame in ((start_alias, start_nodes), (end_alias, end_nodes)):
        for out_col, prop in needed_by_alias.get(alias, ()):
            if prop not in node_frame.columns:
                return None
            if out_col in reserved_out_cols:
                return None
            prop_dtype = node_frame.schema[prop]
            # Categorical/Enum is a STRING column to cypher, and the eager twin CASTS it to
            # `String` before aggregating or grouping -- both to match the row pipelines and to
            # dodge the polars 1.35.2 rust panic on a grouped min/max over a Categorical. This
            # lane does not cast, so it DECLINES rather than answer with a different dtype.
            if is_stringlike(prop_dtype) and prop_dtype != pl.String:
                return None
            prop_dtypes[out_col] = prop_dtype

    for column in edge_keys.values():  # the twin casts Categorical/Enum keys to String; this lane does not
        if is_stringlike(edges.schema[column]) and edges.schema[column] != pl.String:
            return None

    agg_exprs: List["pl.Expr"] = []
    for out_alias, func, expr_col in agg_specs:
        # ONE cypher type contract for sum()/avg() whichever lane serves the query (see
        # gfql/agg_types.py). A non-numeric or all-null input is the eager twin's job -- it
        # raises GFQLTypeError(E302), or substitutes cypher's `0`/`null` for an all-null column
        # -- so decline instead of letting `.collect()` surface a raw `polars.exceptions.*`.
        if func in GFQL_NUMERIC_ONLY_AGGREGATIONS and expr_col is not None:
            agg_dtype = prop_dtypes.get(expr_col)
            if (
                agg_dtype is None
                or agg_dtype == pl.Null
                or polars_non_numeric_agg_dtype(agg_dtype) is not None
            ):
                return None
        result_dtype = prop_dtypes.get(expr_col) if expr_col is not None else None
        if func == "count" and expr_col is None:
            agg_exprs.append(polars_conform_agg_dtype(pl.len(), func, None, out_alias))
        elif expr_col is None:
            return None
        elif func == "count":
            agg_exprs.append(
                polars_conform_agg_dtype(pl.col(expr_col).count(), func, result_dtype, out_alias))
        elif func == "avg":
            agg_exprs.append(pl.col(expr_col).mean().alias(out_alias))
        elif func == "sum":
            agg_exprs.append(
                polars_conform_agg_dtype(pl.col(expr_col).sum(), func, result_dtype, out_alias))
        elif func == "min":
            agg_exprs.append(pl.col(expr_col).min().alias(out_alias))
        elif func == "max":
            agg_exprs.append(pl.col(expr_col).max().alias(out_alias))
        else:
            return None

    # An endpoint's domain semi-join is SUBSUMED by that endpoint's property inner-join
    # below whenever the alias carries properties: both joins hit the SAME filtered node
    # frame on the SAME key, an inner join keeps exactly the member rows a semi-join
    # keeps (null endpoint ids match neither), and row MULTIPLICITY is identical too --
    # a semi-join never multiplies, and the inner join's multiplication on duplicate
    # node ids happens with or without the semi-join in front of it. So the semi-join is
    # emitted ONLY for an endpoint with no property join, where it is the sole membership
    # restriction.
    work_lf: "pl.LazyFrame" = edges.lazy()
    for alias, node_frame, edge_col in (
        (start_alias, start_nodes, src_col),
        (end_alias, end_nodes, dst_col),
    ):
        if needed_by_alias.get(alias, ()):
            continue
        members = node_frame.lazy().select(node_col)
        if edge_col not in edge_keys.values():
            members = members.unique()  # a semi join never multiplies; an endpoint key adds no pass for it
        work_lf = work_lf.join(members, left_on=edge_col, right_on=node_col, how="semi")
    work_lf = work_lf.select([src_col, dst_col])
    for alias, node_frame, edge_col in (
        (start_alias, start_nodes, src_col),
        (end_alias, end_nodes, dst_col),
    ):
        props = needed_by_alias.get(alias, ())
        if not props:
            continue
        lookup_key = lookup_keys[alias]
        # NOT deduplicated by node id -- the eager twin does not dedup either, so a node
        # table carrying the same id twice multiplies matched rows on both lanes.
        lookup_lf = node_frame.lazy().select(
            [pl.col(node_col).alias(lookup_key)]
            + [pl.col(prop).alias(out_col) for out_col, prop in props]
        )
        work_lf = work_lf.join(lookup_lf, left_on=edge_col, right_on=lookup_key, how="inner")
    if edge_keys:
        work_lf = work_lf.with_columns([pl.col(column).alias(out_col) for out_col, column in edge_keys.items()])

    # STRICTLY ADDITIVE: a single-key pure count(*) whose group cardinality and input rows
    # are both statically bounded low takes the value_counts formulation, which skips
    # polars' partitioned group-by coordination. Every other shape -- and every shape whose
    # bounds are not provably low -- keeps the group_by below, unchanged.
    out_lf = _low_cardinality_pure_count_plan(
        work_lf,
        node_col=node_col,
        group_keys=group_keys,
        agg_specs=agg_specs,
        needed_by_alias=needed_by_alias,
        frames_by_alias={start_alias: start_nodes, end_alias: end_nodes},
        edge_rows=edges.height,
    )
    if out_lf is None:
        out_lf = work_lf.group_by(list(group_keys), maintain_order=True).agg(agg_exprs)
    # openCypher orders NULL as the largest value (ASC -> nulls last, DESC -> nulls
    # first); polars defaults nulls-first, so pin nulls_last per key exactly as the twin
    # does. The gate above guarantees this sort is TOTAL over the output rows.
    out_lf = out_lf.sort(
        [key for key, _ in order_keys],
        descending=[desc for _, desc in order_keys],
        nulls_last=[not desc for _, desc in order_keys],
    )
    if limit_value is not None:
        out_lf = out_lf.head(limit_value)
    return cast(DataFrameT, _lazy_collect(out_lf))


def _has_edge_destination_disambiguated_nodes(
    nodes: DataFrameT,
    start_nodes: DataFrameT,
    edges: DataFrameT,
    *,
    node_col: str,
    src_col: str,
    dst_col: str,
    label_col: str,
    engine: Engine,
) -> Optional[DataFrameT]:
    """HAS_<Label> destination disambiguation for the single-hop fast path.

    Twin of pandas ``RowPipelineMixin._gfql_disambiguate_has_edge_destination_nodes`` at
    its pipeline position: the candidate destination set is the base node rows whose id is
    a dst of a (filtered) edge leaving a (filtered) start node; iff those candidate ids
    COLLIDE, the destination domain narrows to the ``label__<Label>``-true rows of the
    full node table. Returns the narrowed node frame, or None for "no narrowing" (unique
    candidates — pandas does not narrow there either, even on a duplicate-id table)."""
    if engine in POLARS_ENGINES:
        import polars as pl
        tbl_dup = bool(_lazy_collect(
            nodes.lazy()
            .select(pl.col(node_col).is_duplicated().any())
        ).item())
        if not tbl_dup:
            return None
        start_ids = start_nodes.lazy().select(node_col).unique()
        cand_ids = (
            edges.lazy()
            .join(start_ids, left_on=src_col, right_on=node_col, how="semi")
            .select(pl.col(dst_col).alias(node_col))
            .unique()
        )
        cand_dup = bool(_lazy_collect(
            nodes.lazy()
            .join(cand_ids, on=node_col, how="semi")
            .select(pl.col(node_col).is_duplicated().any())
        ).item())
        if not cand_dup:
            return None
        return nodes.filter(pl.col(label_col).fill_null(False).cast(pl.Boolean))
    if not bool(nodes[node_col].duplicated(keep=False).any()):
        return None
    start_ids = endpoint_membership_domain(start_nodes[node_col].drop_duplicates(), engine)
    if engine is Engine.CUDF:
        from graphistry.compute.gfql.cudf_compat import uses_legacy_cudf_single_match_mask_selection
        if uses_legacy_cudf_single_match_mask_selection():
            cand_ids = edges[dst_col][edges[src_col].isin(start_ids)].drop_duplicates()
        else:
            cand_ids = edges.loc[edges[src_col].isin(start_ids), dst_col].drop_duplicates()
    else:
        cand_ids = edges.loc[edges[src_col].isin(start_ids), dst_col].drop_duplicates()
    cand = nodes[endpoint_isin(nodes[node_col], cand_ids, engine)]
    if not bool(cand[node_col].duplicated(keep=False).any()):
        return None
    return nodes[nodes[label_col].fillna(False).astype(bool)]


def _rows_without_null(
    frame: DataFrameT,
    columns: Sequence[str],
    *,
    base_graph: Optional[Plottable] = None,
    base_frame: Optional[DataFrameT] = None,
    role: Optional[Literal["nodes", "edges"]] = None,
    engine: Optional[Engine] = None,
) -> DataFrameT:
    """Drop pandas / cuDF rows with a null in ``columns``; skips work when dtype, ColStatsFact, or hasnans proves none."""
    import numpy as np
    reg = None
    if base_graph is not None and base_frame is not None and role is not None and engine is not None:
        from graphistry.compute.gfql.index.api import get_registry
        reg = get_registry(base_graph)
    for column in columns:
        if reg is not None and base_frame is not None and role is not None and engine is not None:
            fact = reg.get_col_stats_valid(role, column, base_frame, engine)
            if fact is not None and fact.null_count == 0:
                continue
        values = frame[column]
        if isinstance(values, pd.Series):
            if isinstance(values.dtype, np.dtype) and values.dtype.kind in "iub":
                continue  # numpy integer/bool columns hold no null (cuDF integer columns can)
            if not bool(values.hasnans):
                continue
            frame = frame[values.notna()]
        elif values.null_count != 0:
            frame = frame[values.notna()]
    return frame


def _reordered_outputs(op: ASTObject, outputs: Sequence[str]) -> Optional[List[str]]:
    """The column order of a projection that only reorders ``outputs``; None for any other op."""
    if not isinstance(op, ASTCall) or op.function != "select":
        return None
    items = op.params.get("items", [])
    if any(name != source for name, source in items):
        return None
    names = [name for name, _ in items]
    return names if sorted(names) == sorted(outputs) else None


def _filtered_columns_of_lazy(
    frame: DataFrameT, match: Optional[FilterDict], project: Sequence[str], *, engine: Engine,
) -> DataFrameT:
    """Filter and project a polars LazyFrame in its plan, so only ``project`` of the matching rows is collected."""
    import polars as pl
    from graphistry.compute.gfql.lazy import (
        CpuCollectSite, ExecutionTarget, PolarsCollectEngine, collect, target_mode,
    )
    from graphistry.compute.gfql.lazy.engine.polars.dtypes import is_lazy
    from graphistry.compute.gfql.lazy.engine.polars.nan_clean import _pl_nan_to_null
    from graphistry.compute.gfql.lazy.engine.polars.predicates import filter_expr_by_dict_polars

    assert isinstance(frame, pl.LazyFrame)
    plan = _pl_nan_to_null(frame)  # as df_to_engine does before any filter sees the values
    assert is_lazy(plan)
    expr = filter_expr_by_dict_polars(plan, match)
    if expr is not None:
        plan = plan.filter(expr)
    on_gpu = engine == Engine.POLARS_GPU
    collect_engine: Optional[PolarsCollectEngine] = None if on_gpu else "streaming"
    with target_mode(ExecutionTarget.GPU if on_gpu else ExecutionTarget.CPU):
        collected = collect(plan.select(list(project)), site=CpuCollectSite.DEFAULT, engine=collect_engine)
    return df_to_engine(collected, engine)  # already clean and in-engine; hands back the engine-agnostic type


def _same_dtype(left: DataFrameT, left_column: str, right: DataFrameT, right_column: str) -> bool:
    if is_polars_df(left) and is_polars_df(right):
        return left.collect_schema()[left_column] == right.collect_schema()[right_column]
    return left[left_column].dtype == right[right_column].dtype


def unique_reentry_seeds(
    plan: Optional["ReentryPlan"], start_nodes: Optional[DataFrameT], node_col: Optional[str],
) -> Optional[Tuple[str, DataFrameT]]:
    """``(alias, ids)`` carried by a ``WITH DISTINCT <node>`` prefix, when no id repeats; else None.

    Unique ids restrict the first node exactly, so a count route can take them as part of its domain."""
    if plan is None or start_nodes is None or node_col is None or not plan.seed_only_distinct:
        return None
    if plan.scalar_only or plan.free_form or plan.row_token_enabled or plan.scalar_columns:
        return None
    if is_polars_df(start_nodes):
        import polars as pl
        if not isinstance(start_nodes, pl.DataFrame):
            return None
    if node_col not in start_nodes.columns:
        return None
    ids = start_nodes[[node_col]]
    # a null seed matches nothing, and pandas membership would match it to a null node id
    ids = ids.drop_nulls() if is_polars_df(ids) else ids.dropna()
    if len(ids) == 0:
        return None  # nothing to save, and the general path shapes the empty answer
    distinct = ids.unique() if is_polars_df(ids) else ids.drop_duplicates()
    if len(distinct) != len(ids):
        return None
    return plan.reentry_alias_name, ids


def _restrict_to_seeds(nodes: DataFrameT, seeds: DataFrameT, node_col: str, *, engine: Engine) -> DataFrameT:
    ids = df_to_engine(seeds, engine)
    if is_polars_df(nodes):
        return nodes.join(ids, on=node_col, how="semi")
    return nodes[endpoint_isin(nodes[node_col], ids[node_col], engine)]


def _execute_single_hop_grouped_aggregate_fast_path(
    base_graph: Plottable,
    chain: Chain,
    *,
    engine: Union[EngineAbstract, str],
    reentry_start_nodes: Optional[DataFrameT] = None,
    policy: Optional[PolicyDict] = None,
    unique_seeds: Optional[Tuple[str, DataFrameT]] = None,
) -> Optional[Plottable]:
    if reentry_start_nodes is not None and unique_seeds is None:
        # seed comes from filter_dicts alone; engaging would widen a carried WITH..MATCH seed
        return None
    ops = list(chain.chain)
    if len(ops) not in (3, 4, 5, 6) or not all(isinstance(op, ASTCall) for op in ops):
        return None
    rows_call = cast(ASTCall, ops[0])
    with_call = cast(ASTCall, ops[1])
    group_call = cast(ASTCall, ops[2])
    suffix = [cast(ASTCall, op) for op in ops[3:]]
    if rows_call.function != "rows" or with_call.function != "with_" or group_call.function != "group_by":
        return None
    if rows_call.params.get("table") != "nodes" or with_call.params.get("extend") is not True:
        return None

    order_call: Optional[ASTCall] = None
    limit_call: Optional[ASTCall] = None
    select_call: Optional[ASTCall] = None
    for op in suffix:
        if select_call is None and op.function == "order_by" and order_call is None and limit_call is None:
            order_call = op
        elif select_call is None and op.function == "limit" and limit_call is None:
            limit_call = op
        elif select_call is None and op.function == "select":
            select_call = op
        else:
            return None

    binding_ops = rows_call.params.get("binding_ops")
    if not isinstance(binding_ops, list) or len(binding_ops) != 3:
        return None
    from graphistry.compute.ast import from_json as ast_from_json
    parsed_ops = [ast_from_json(op_json, validate=False) for op_json in binding_ops]
    start_op, edge_op, end_op = parsed_ops
    if not isinstance(start_op, ASTNode) or not isinstance(edge_op, ASTEdge) or not isinstance(end_op, ASTNode):
        return None
    if not _is_connected_fast_single_hop(edge_op, named_ok=True):
        return None
    start_alias = getattr(start_op, "_name", None)
    end_alias = getattr(end_op, "_name", None)
    if not isinstance(start_alias, str) or not isinstance(end_alias, str) or start_alias == end_alias:
        return None
    if unique_seeds is not None and unique_seeds[0] != start_alias:
        return None
    aliases = (start_alias, end_alias)
    edge_alias = edge_op._name
    if edge_alias is not None and edge_alias in aliases:
        return None
    from graphistry.compute.gfql.index import get_index_policy
    if edge_alias is not None and (policy or get_index_policy(base_graph) == "force"):
        return None  # the caller asked for policy hooks or the indexed traversal
    # Without this list the binding builder attaches every alias, and duplicate ids multiply at both ends.
    if edge_alias is not None and rows_call.params.get("attach_prop_aliases") is None:
        return None

    with_items_raw = with_call.params.get("items")
    if not isinstance(with_items_raw, list):
        return None
    with_items: Dict[str, Tuple[str, Optional[str]]] = {}
    edge_keys: Dict[str, str] = {}  # output -> edge column, for items read as ``<edge>.<column>``
    for item in with_items_raw:
        if not isinstance(item, (tuple, list)) or len(item) != 2 or not isinstance(item[0], str):
            return None
        prop_ref = _property_ref(item[1], aliases)
        endpoint_ref = None if edge_alias is None else _property_ref(item[1], (edge_alias,))
        ref: Tuple[str, Optional[str]]
        if prop_ref is not None:
            ref = prop_ref
        elif endpoint_ref is not None:
            # A forward edge's source is the start node's id and its destination the end node's.
            column = endpoint_ref[1]
            if column == base_graph._source and column != base_graph._destination and base_graph._node is not None:
                ref = (start_alias, base_graph._node)
            elif column == base_graph._destination and column != base_graph._source and base_graph._node is not None:
                ref = (end_alias, base_graph._node)
            else:
                return None
            edge_keys[item[0]] = column
        elif item[1] in aliases:
            ref = (cast(str, item[1]), None)
        elif edge_alias is not None and item[1] == edge_alias:
            # count(<edge>) is count(*); any other use of the edge declines below, as it carries no property.
            ref = (start_alias, None)
        else:
            return None
        with_items[item[0]] = ref

    group_keys_raw = group_call.params.get("keys")
    if not isinstance(group_keys_raw, list) or not group_keys_raw or not all(isinstance(key, str) for key in group_keys_raw):
        return None
    group_keys = cast(List[str], group_keys_raw)
    if not all(key in with_items and with_items[key][1] is not None for key in group_keys):
        return None

    aggs_raw = group_call.params.get("aggregations")
    if not isinstance(aggs_raw, list) or not aggs_raw:
        return None
    aggregations: List[Tuple[str, str, Optional[str]]] = []
    for agg in aggs_raw:
        if not isinstance(agg, (tuple, list)) or len(agg) not in (2, 3):
            return None
        alias = str(agg[0])
        func = str(agg[1]).lower()
        expr_alias = agg[2] if len(agg) == 3 else None
        if func not in {"count", "avg", "sum", "min", "max"}:
            return None
        if expr_alias is not None and not isinstance(expr_alias, str):
            return None
        if expr_alias is not None and expr_alias not in with_items:
            return None
        if func != "count" and expr_alias is None:
            return None
        if expr_alias is not None and with_items[expr_alias][1] is None and func != "count":
            return None
        aggregations.append((alias, func, cast(Optional[str], expr_alias)))

    returned_order: Optional[List[str]] = None
    if select_call is not None:
        returned_order = _reordered_outputs(select_call, group_keys + [alias for alias, _, _ in aggregations])
        if returned_order is None:
            return None

    order_keys: List[Tuple[str, bool]] = []
    if order_call is not None:
        raw_order = order_call.params.get("keys")
        if not isinstance(raw_order, list):
            return None
        available = set(group_keys) | {alias for alias, _, _ in aggregations}
        for item in raw_order:
            if not isinstance(item, (tuple, list)) or len(item) != 2 or not isinstance(item[0], str):
                return None
            if item[0] not in available:
                return None
            direction = str(item[1]).lower()
            if direction not in {"asc", "ascending", "desc", "descending"}:
                return None
            order_keys.append((item[0], direction in {"desc", "descending"}))

    limit_value: Optional[int] = None
    if limit_call is not None:
        raw_limit = limit_call.params.get("value")
        if not isinstance(raw_limit, int) or raw_limit < 0:
            return None
        limit_value = raw_limit

    # Without a total ORDER BY the general path's row order, and the rows a LIMIT keeps, would differ.
    if edge_alias is not None and not set(group_keys) <= {key for key, _ in order_keys}:
        return None
    # which rows a LIMIT keeps must not depend on the route; the general path follows the seed order
    if unique_seeds is not None and limit_value is not None and not set(group_keys) <= {key for key, _ in order_keys}:
        return None

    requested_engine = resolve_engine(cast(Any, engine), base_graph)
    nodes_obj = base_graph._nodes
    edges_obj = base_graph._edges
    if (nodes_obj is None or edges_obj is None or base_graph._node is None
            or base_graph._source is None or base_graph._destination is None):
        return None
    node_col: str = base_graph._node
    src_col: str = base_graph._source
    dst_col: str = base_graph._destination
    if node_col not in nodes_obj.columns or src_col not in edges_obj.columns or dst_col not in edges_obj.columns:
        return None
    # The key is read from the node table, so it must carry the edge column's dtype.
    if not all(_same_dtype(edges_obj, column, nodes_obj, node_col) for column in edge_keys.values()):
        return None

    output_name_collides_with_edge_endpoint = any(
        out_col in (src_col, dst_col) for out_col in with_items
    )
    if output_name_collides_with_edge_endpoint:
        return None

    nodes = cast(DataFrameT, nodes_obj)
    if unique_seeds is not None and (start_alias in nodes.columns or end_alias in nodes.columns):
        return None  # an alias that shadows a column keeps the general path's collision rules
    needed_by_alias: Dict[str, List[Tuple[str, str]]] = {start_alias: [], end_alias: []}
    for out_col, ref in with_items.items():
        alias, prop = ref
        # An endpoint key is read from the edge; a node join would repeat rows for duplicate node ids.
        if prop is not None and out_col not in edge_keys:
            needed_by_alias[alias].append((out_col, prop))

    # This plan reads only ids + the referenced props (see _filter_project; pinned).
    # A referenced prop MISSING from the frame stays excluded so the existing
    # missing-prop decline still fires downstream.
    node_cols = set(nodes.columns)
    start_proj = list(dict.fromkeys(
        [node_col] + [prop for _, prop in needed_by_alias[start_alias] if prop in node_cols]))
    end_proj = list(dict.fromkeys(
        [node_col] + [prop for _, prop in needed_by_alias[end_alias] if prop in node_cols]))
    edge_proj = list(dict.fromkeys([src_col, dst_col]))
    lazy_nodes = lazy_edges = False
    if requested_engine in POLARS_ENGINES:
        from graphistry.compute.gfql.lazy.engine.polars.dtypes import is_lazy
        lazy_nodes, lazy_edges = is_lazy(nodes), is_lazy(edges_obj)
    start_match = start_op.filter_dict
    end_match = end_op.filter_dict
    edge_match = edge_op.edge_match
    if lazy_nodes:
        start_nodes = _filtered_columns_of_lazy(nodes, start_match, start_proj, engine=requested_engine)
        end_nodes = (
            start_nodes if not start_match and not end_match and start_proj == end_proj
            else _filtered_columns_of_lazy(nodes, end_match, end_proj, engine=requested_engine))
    else:
        start_nodes = _connected_join_cached_node_filter(base_graph, nodes, start_match, engine=requested_engine, project=start_proj)
        end_nodes = _connected_join_cached_node_filter(base_graph, nodes, end_match, engine=requested_engine, project=end_proj)
    if unique_seeds is not None:
        start_nodes = _restrict_to_seeds(start_nodes, unique_seeds[1], node_col, engine=requested_engine)
    if lazy_edges:
        edges = _filtered_columns_of_lazy(edges_obj, edge_match, edge_proj, engine=requested_engine)
    else:
        edges = _connected_join_cached_edge_filter(base_graph, edges_obj, edge_match, engine=requested_engine, project=edge_proj)
    if requested_engine not in POLARS_ENGINES:
        # Null-free node domains prevent downstream isin/merge from matching null edge endpoints.
        same_end = end_nodes is start_nodes
        start_nodes = _rows_without_null(
            start_nodes, [node_col], base_graph=base_graph, base_frame=nodes_obj, role="nodes", engine=requested_engine)
        end_nodes = start_nodes if same_end else _rows_without_null(
            end_nodes, [node_col], base_graph=base_graph, base_frame=nodes_obj, role="nodes", engine=requested_engine)

    # Unlabeled HAS_<Label> destinations on a duplicate-id table must narrow BEFORE the
    # property joins (they join by node id, so a colliding id attaches every same-id row);
    # same conditional as pandas' `_gfql_disambiguate_has_edge_destination_nodes` oracle.
    from graphistry.compute.gfql.row.pipeline import RowPipelineMixin  # narrowing oracle (#1739)
    dis_label_col = RowPipelineMixin._gfql_has_edge_destination_label_col(edge_op, nodes.columns)
    if (
        dis_label_col is not None
        and not RowPipelineMixin._gfql_node_filter_has_label(end_op.filter_dict)
    ):
        narrowed = _has_edge_destination_disambiguated_nodes(
            nodes, start_nodes, edges,
            node_col=node_col, src_col=src_col, dst_col=dst_col,
            label_col=dis_label_col, engine=requested_engine,
        )
        if narrowed is not None:
            end_nodes = _filter_project(
                df_to_engine(narrowed, requested_engine),  # a lazy node frame narrows lazily
                end_match, end_proj,
                engine=requested_engine,
            )

    if edge_alias is not None and requested_engine not in POLARS_ENGINES:
        if not (start_nodes[node_col].is_unique and end_nodes[node_col].is_unique):
            return None

    fused_out: Optional[DataFrameT] = None
    if requested_engine in POLARS_ENGINES:
        # ONE lazy plan instead of ~7 eager collects. Declines (-> None) fall through to
        # the untouched eager twin below, so the blast radius is a decline away from zero.
        fused_out = _single_hop_grouped_aggregate_fused_polars(
            start_nodes,
            end_nodes,
            edges,
            node_col=node_col,
            src_col=src_col,
            dst_col=dst_col,
            start_alias=start_alias,
            end_alias=end_alias,
            needed_by_alias=needed_by_alias,
            edge_keys=edge_keys,
            group_keys=group_keys,
            agg_specs=[
                (agg_alias, func, expr_alias if expr_alias is not None and with_items[expr_alias][1] is not None else None)
                for agg_alias, func, expr_alias in aggregations
            ],
            order_keys=order_keys,
            limit_value=limit_value,
        )

    if fused_out is not None:
        out_df = fused_out
    elif requested_engine in POLARS_ENGINES:  # pragma: no cover - polars-only, covered by polars lane
        import polars as pl
        start_ids = start_nodes.select(node_col).unique()
        end_ids = end_nodes.select(node_col).unique()
        work = (
            edges
            .join(start_ids, left_on=src_col, right_on=node_col, how="semi")
            .join(end_ids, left_on=dst_col, right_on=node_col, how="semi")
            .select([src_col, dst_col])
        )

        def join_props_polars(work_df: Any, alias: str, node_df: Any, edge_col: str) -> Any:
            props = needed_by_alias.get(alias, [])
            if not props:
                return work_df
            lookup_key = f"__gfql_t3_{alias}_id__"
            exprs = [pl.col(node_col).alias(lookup_key)]
            for out_col, prop in props:
                if prop not in node_df.columns:
                    return None
                exprs.append(pl.col(prop).alias(out_col))
            lookup = node_df.select(exprs)
            return work_df.join(lookup, left_on=edge_col, right_on=lookup_key, how="inner")

        work = join_props_polars(work, start_alias, start_nodes, src_col)
        if work is None:
            return None
        work = join_props_polars(work, end_alias, end_nodes, dst_col)
        if work is None:
            return None
        if edge_keys:
            work = work.with_columns([pl.col(column).alias(out_col) for out_col, column in edge_keys.items()])
        agg_exprs = []
        # Categorical/Enum is a STRING column to cypher; cast it BEFORE any aggregate, matching
        # the row pipelines on both engines (and dodging the polars 1.35.2 rust panic on a
        # grouped min/max over a Categorical). Done on the frame, so `pl.col(...)` below is
        # already the string column.
        from graphistry.compute.gfql.lazy.engine.polars.dtypes import is_stringlike
        cat_cols = [c for c, dt in work.schema.items() if is_stringlike(dt) and dt != pl.String]
        if cat_cols:
            # `pl.Expr.cast` is a polars RUNTIME dtype conversion, not `typing.cast`; bound to a
            # name so the guard's per-line suppression fits inside the 127-col limit.
            to_string = [pl.col(c).cast(pl.String) for c in cat_cols]  # hygiene-ok: explicit-cast -- polars dtype cast
            work = work.with_columns(to_string)
        work_schema = work.schema
        for alias, func, expr_alias in aggregations:
            # Same Cypher sum()/avg() type contract the row-pipeline kernels enforce (see
            # gfql/agg_types.py). This fast path reimplements the aggregates, so without the
            # guard here the exact same query answers differently depending on whether it
            # matched the fast-path shape.
            if func in GFQL_NUMERIC_ONLY_AGGREGATIONS and expr_alias is not None:
                # Dtype first, data second -- see the row-pipeline twin: the null scan runs only
                # on a column the schema already rejects.
                dtype_label = polars_non_numeric_agg_dtype(work_schema.get(expr_alias))
                if work_schema.get(expr_alias) == pl.Null or (
                    dtype_label is not None
                    and work.height > 0
                    and work[expr_alias].null_count() == work.height
                ):
                    agg_exprs.append(polars_all_null_agg_literal(func, alias))
                    continue
                if dtype_label is not None:
                    raise_non_numeric_aggregation(func, expr_alias, dtype_label, alias)
            agg_dtype = work_schema.get(expr_alias) if expr_alias is not None else None
            if func == "count" and (expr_alias is None or with_items[expr_alias][1] is None):
                agg_exprs.append(polars_conform_agg_dtype(pl.len(), func, None, alias))
            elif func == "count" and expr_alias is not None:
                agg_exprs.append(
                    polars_conform_agg_dtype(pl.col(expr_alias).count(), func, agg_dtype, alias))
            elif func == "avg" and expr_alias is not None:
                agg_exprs.append(pl.col(expr_alias).mean().alias(alias))
            elif func == "sum" and expr_alias is not None:
                agg_exprs.append(
                    polars_conform_agg_dtype(pl.col(expr_alias).sum(), func, agg_dtype, alias))
            elif func == "min" and expr_alias is not None:
                agg_exprs.append(pl.col(expr_alias).min().alias(alias))
            elif func == "max" and expr_alias is not None:
                agg_exprs.append(pl.col(expr_alias).max().alias(alias))
            else:
                return None
        out_nodes = work.group_by(group_keys, maintain_order=True).agg(agg_exprs)
        if order_keys:
            # openCypher orders NULL as the largest value (ASC -> nulls last, DESC -> nulls
            # first). Polars defaults nulls-first, which flips WHICH ROW ORDER BY ... LIMIT
            # returns, so pin nulls_last per key.
            out_nodes = out_nodes.sort(
                [key for key, _ in order_keys],
                descending=[desc for _, desc in order_keys],
                nulls_last=[not desc for _, desc in order_keys],
            )
        if limit_value is not None:
            out_nodes = out_nodes.head(limit_value)
        out_df = cast(DataFrameT, out_nodes)
    else:
        start_ids = endpoint_membership_domain(start_nodes[node_col].drop_duplicates(), requested_engine)
        end_ids = endpoint_membership_domain(end_nodes[node_col].drop_duplicates(), requested_engine)
        work = edges[edges[src_col].isin(start_ids) & edges[dst_col].isin(end_ids)][[src_col, dst_col]]

        def join_props_df(work_df: DataFrameT, alias: str, node_df: DataFrameT, edge_col: str) -> Optional[DataFrameT]:
            props = needed_by_alias.get(alias, [])
            if not props:
                return work_df
            prop_cols = []
            for _, prop in props:
                if prop not in node_df.columns:
                    return None
                if prop != node_col and prop not in prop_cols:
                    prop_cols.append(prop)
            lookup_key = f"__gfql_t3_{alias}_id__"
            src_df = node_df[[node_col] + prop_cols].drop_duplicates(subset=[node_col])
            # ONE frame construction, keyed away from node_col so an output named like the
            # node-id column (`a.id AS id`) survives instead of clobbering the key.
            projected: Dict[str, SeriesT] = {lookup_key: src_df[node_col]}
            for prop in prop_cols:
                projected[prop] = src_df[prop]
            for out_col, prop in props:
                projected[out_col] = projected[lookup_key] if prop == node_col else projected[prop]
            lookup = df_cons(requested_engine)(projected)
            return cast(DataFrameT, work_df.merge(lookup, left_on=edge_col, right_on=lookup_key, how="inner"))

        work = cast(DataFrameT, work)
        joined_start = join_props_df(work, start_alias, start_nodes, src_col)
        if joined_start is None:
            return None
        joined_end = join_props_df(joined_start, end_alias, end_nodes, dst_col)
        if joined_end is None:
            return None
        work = joined_end
        if edge_keys:
            work = work.assign(**{out_col: work[column] for out_col, column in edge_keys.items()})
        # cuDF DataFrameGroupBy.size() fails when any column is named 'name'; count a fresh column there
        size_col = None
        if type(work).__module__.startswith("cudf") and "name" in work.columns:
            size_col = generate_safe_column_name("group_size", work, prefix="__gfql_", suffix="__")
            work = work.assign(**{size_col: 1})
        try:
            grouped = work.groupby(group_keys, sort=False, dropna=False)
        except TypeError:
            grouped = work.groupby(group_keys, sort=False)
        sized = grouped[size_col] if size_col is not None else grouped
        out_df = sized.size().reset_index(name="__gfql_group_size__")[group_keys]
        for alias, func, expr_alias in aggregations:
            # Twin of the polars branch above: one Cypher sum()/avg() type contract, enforced on
            # whichever engine runs the fast path (see gfql/agg_types.py).
            if func in GFQL_NUMERIC_ONLY_AGGREGATIONS and expr_alias is not None:
                if not pandas_dtype_is_numeric_for_agg(work[expr_alias]):
                    if len(work) > 0 and bool(work[expr_alias].isna().all()):
                        agg_df = out_df[group_keys].copy()
                        agg_df[alias] = numeric_agg_all_null_value(func)
                        out_df = cast(DataFrameT, out_df.merge(agg_df, on=group_keys, how="left", sort=False))
                        continue
                    dtype_label = pandas_non_numeric_agg_dtype(work[expr_alias])
                    if dtype_label is not None:
                        raise_non_numeric_aggregation(func, expr_alias, dtype_label, alias)
            if func == "count" and (expr_alias is None or with_items[expr_alias][1] is None):
                agg_df = sized.size().reset_index(name=alias)
            elif func == "count" and expr_alias is not None:
                agg_df = grouped[expr_alias].count().reset_index(name=alias)
            elif func == "avg" and expr_alias is not None:
                agg_df = grouped[expr_alias].mean().reset_index(name=alias)
            elif func == "sum" and expr_alias is not None:
                agg_df = grouped[expr_alias].sum().reset_index(name=alias)
                if pandas_object_series_is_bool_like(work[expr_alias]):
                    # Twin of the row-pipeline group_by sum(bool) numeric retype.
                    agg_df = agg_df.assign(**{alias: pd.to_numeric(agg_df[alias])})  # bool sums as int (#1821)
                null_fill = pandas_agg_kernel_null_fill(func, work[expr_alias])
                if null_fill is not None:
                    # Twin of the row-pipeline sum() null repair: cypher sum() never answers null.
                    agg_df = agg_df.assign(**{alias: agg_df[alias].fillna(null_fill)})
            elif func == "min" and expr_alias is not None:
                agg_df = grouped[expr_alias].min().reset_index(name=alias)
            elif func == "max" and expr_alias is not None:
                agg_df = grouped[expr_alias].max().reset_index(name=alias)
            else:
                return None
            out_df = cast(DataFrameT, out_df.merge(agg_df, on=group_keys, how="left", sort=False))
        if order_keys:
            # openCypher orders NULL as the largest value (ASC -> nulls last, DESC -> nulls
            # first), matching the polars branch's per-key nulls_last above. pandas/cuDF
            # sort_values take a SCALAR na_position (can't be per-key), and cuDF has no stable
            # sort (kind='stable' silently falls back to quicksort), so a per-key multi-pass would
            # lose tie order on GPU. Instead express null placement with an explicit per-key
            # null-indicator column and sort in ONE pass: a key sorted ascending=(not desc) with
            # its indicator sorted the same way puts NULL at the correct (largest) end, no stable
            # sort required. The default single sort_values used pandas' na_position='last' for
            # every key, so DESC keys put NULL last, flipping which row an ORDER BY ... LIMIT keeps.
            sort_cols: List[str] = []
            ascending: List[bool] = []
            helper_cols: List[str] = []
            for i, (key, desc) in enumerate(order_keys):
                indicator = f"__gfql_nullrank_{i}__"
                out_df[indicator] = out_df[key].isna()
                sort_cols.extend([indicator, key])
                ascending.extend([not desc, not desc])
                helper_cols.append(indicator)
            out_df = out_df.sort_values(by=sort_cols, ascending=ascending)
            out_df = cast(DataFrameT, out_df.drop(columns=helper_cols))
        if limit_value is not None:
            out_df = cast(DataFrameT, out_df.head(limit_value))
        out_df = df_to_engine(out_df.reset_index(drop=True), requested_engine)

    if returned_order is not None:
        out_df = out_df[returned_order]
    out = base_graph.bind()
    out._nodes = out_df
    out._edges = df_cons(requested_engine)()
    return out


def _dense_interval_polars(s: "pl.Series") -> Optional[Tuple[int, int]]:
    """Polars arm of ``_dense_int_domain_interval`` -- fully typed, no ignores."""
    if not s.dtype.is_integer() or s.null_count() != 0 or len(s) == 0:
        return None
    lo, hi = s.min(), s.max()
    if not isinstance(lo, int) or not isinstance(hi, int):
        return None  # narrows Series.min/max's wide Optional; non-empty int col yields ints
    if s.n_unique() != hi - lo + 1:
        return None
    return lo, hi


class _NullCountable(Protocol):
    """cuDF series contract: a null mask can ride a plain numpy dtype."""

    @property
    def null_count(self) -> int: ...


def _indexable_series_has_nulls(s: SeriesT, *, engine: Engine) -> bool:
    """Null check for numpy-dtype series, dispatched by ENGINE, not by getattr.

    pandas: a series whose dtype passed the ``np.dtype`` + kind-in-"iu" guard cannot
    hold NA at all (extension Int64 already declined on the dtype check), so the
    answer is statically False. cuDF: the null mask rides the numpy dtype, so read
    the typed ``null_count`` property.
    """
    if engine is Engine.CUDF:
        cudf_s: _NullCountable = s  # engine==CUDF => cudf.Series
        return int(cudf_s.null_count) != 0
    return False


def _dense_interval_indexable(s: SeriesT, *, engine: Engine) -> Optional[Tuple[int, int]]:
    """pandas/cudf arm of ``_dense_int_domain_interval`` (numpy-dtype series)."""
    import numpy as np
    dtype = s.dtype
    if not isinstance(dtype, np.dtype) or dtype.kind not in "iu":
        # Extension int dtypes (pandas Int64) can hold NA; plain numpy int cannot.
        return None
    if _indexable_series_has_nulls(s, engine=engine):
        return None
    if len(s) == 0:
        return None
    lo, hi = int(s.min()), int(s.max())
    if int(s.nunique()) != hi - lo + 1:
        return None
    return lo, hi


def _dense_int_domain_interval(
    domain_nodes: DataFrameT,
    node_col: str,
    *,
    engine: Engine,
) -> Optional[Tuple[int, int]]:
    """``(lo, hi)`` iff the domain's ids are a DENSE integer interval, else None.

    Dense means: integer dtype, no nulls, and ``n_unique == hi - lo + 1`` -- so
    interval membership (``lo <= x <= hi``) IS set membership. That equivalence is
    what lets a caller replace a hash semi-join against the id set with a
    bounds proof (see ``_two_hop_equal_domain_dense_total``). Engine-polymorphic
    dispatcher over the typed per-engine helpers above; anything unprovable declines
    with None.
    """
    if engine in POLARS_ENGINES:
        pl_nodes: "pl.DataFrame" = domain_nodes  # engine seam: polars frame rides engine-agnostic DataFrameT
        return _dense_interval_polars(pl_nodes.get_column(node_col))
    return _dense_interval_indexable(domain_nodes[node_col], engine=engine)


def _bounds_within_indexable(s: SeriesT, lo: int, hi: int, *, engine: Engine) -> bool:
    """pandas/cudf arm of ``_edge_cols_bounds_scan`` (numpy-dtype series)."""
    import numpy as np
    dtype = s.dtype
    if not isinstance(dtype, np.dtype) or dtype.kind not in "iu":
        return False
    if _indexable_series_has_nulls(s, engine=engine):
        return False
    if len(s) == 0:
        return False
    return int(s.min()) >= lo and int(s.max()) <= hi


def _edge_cols_bounds_polars(
    frame: "pl.DataFrame",
    src_col: str,
    dst_col: str,
    lo: int,
    hi: int,
) -> Tuple[bool, int]:
    """Polars arm of ``_edge_cols_bounds_scan`` -- fully typed, no ignores.

    All seven reductions (min/max/null_count per endpoint column, plus the self-loop
    count) go in ONE ``select``, so the bounds proof and the count read the same rows.
    """
    import polars as pl
    schema = frame.schema
    for col in (src_col, dst_col):
        if not schema[col].is_integer():
            return False, 0
    if len(frame) == 0:
        return False, 0
    stats = frame.select(
        pl.col(src_col).min().alias("__smin__"),
        pl.col(src_col).max().alias("__smax__"),
        pl.col(src_col).null_count().alias("__snull__"),
        pl.col(dst_col).min().alias("__dmin__"),
        pl.col(dst_col).max().alias("__dmax__"),
        pl.col(dst_col).null_count().alias("__dnull__"),
        (pl.col(src_col) == pl.col(dst_col)).sum().alias(_TWO_HOP_SELF_LOOP_COL),
    )
    smin, smax, snull, dmin, dmax, dnull, loops = stats.row(0)
    if snull != 0 or dnull != 0:
        return False, 0
    within = (int(smin) >= lo and int(smax) <= hi
              and int(dmin) >= lo and int(dmax) <= hi)
    return within, int(loops or 0)


def _edge_cols_bounds_scan(
    frame: DataFrameT,
    src_col: str,
    dst_col: str,
    lo: int,
    hi: int,
    *,
    engine: Engine,
) -> Tuple[bool, Optional[int]]:
    """``(bounds proven, self-loop count)`` for the endpoint columns.

    The first value is True iff BOTH endpoint columns are integer, null-free,
    non-empty and bounded by [lo, hi]. The second is the number of ``src == dst``
    rows when this scan produced it as a by-product, else None ("not computed" --
    the caller then counts them itself).

    Engine dispatcher over the typed arms above: the polars arm answers the count
    from its fused select, the pandas/cudf arm returns None.
    """
    if engine in POLARS_ENGINES:
        pl_frame: "pl.DataFrame" = frame  # engine seam: polars frame rides engine-agnostic DataFrameT
        return _edge_cols_bounds_polars(pl_frame, src_col, dst_col, lo, hi)
    return (_bounds_within_indexable(frame[src_col], lo, hi, engine=engine)
            and _bounds_within_indexable(frame[dst_col], lo, hi, engine=engine)), None


def _facts_prove_bounds(
    facts: Optional[Tuple["ColStatsFact", "ColStatsFact"]],
    lo: int,
    hi: int,
) -> bool:
    """True iff VERIFIED full-frame endpoint facts prove the bounds claim for any
    row subset: integer, null-free, and within [lo, hi].

    APPROXIMATION DIRECTION -- this is an UNDER-approximation of provability:
    True is always sound (full-frame bounds contain every subset's bounds; zero
    nulls on the frame means zero nulls on any subset), while False may be
    over-cautious (the subset can satisfy the claim even when the full frame
    does not). A False falls back to the scan; it can never change an answer,
    and it never declines."""
    if facts is None:
        return False
    for fact in facts:
        if (not fact.is_integer or fact.null_count != 0
                or fact.min_val is None or fact.max_val is None
                or fact.min_val < lo or fact.max_val > hi):
            return False
    return True


def _partition_key_from_match(
    match: Optional[Dict[str, Any]],  # hygiene-ok: explicit-any -- filter values are heterogeneous by contract (scalars, lists, ASTPredicate)
) -> Optional[Tuple[str, "PartitionValue"]]:
    """The single scalar equality a match expresses, iff that is ALL it expresses.

    A partition fact keyed ``(type_column, type_value)`` describes exactly the
    rows matching one scalar equality. BOTH forms a typed pattern lowers to are
    scalar equalities, and both must be admitted: ``(a:Person)`` becomes the
    BOOLEAN ``{"label__Person": True}`` and ``-[:KNOWS]->`` becomes the string
    ``{"type": "KNOWS"}``. Rejecting bools here silently confined the whole
    typed path to explicit property maps (``{kind: 'P'}``) and excluded idiomatic
    Cypher labels, which is the more common form.

    Requiring the match to be exactly ONE equality keeps the DOMAIN claim exact:
    a further-filtered domain is no longer the partition, so its ids need not
    stay dense. Endpoint bound claims would tolerate extra predicates (a
    partition fact upper-bounds any subset of it), but one shared rule keeps the
    gate obvious."""
    if not match or len(match) != 1:
        return None
    (column, value), = match.items()
    if not isinstance(value, (bool, str, int)):
        return None
    return column, value


def _dense_interval_from_fact(fact: Optional["ColStatsFact"]) -> Optional[Tuple[int, int]]:
    """The [min, max] interval iff the fact proves the ids fill it densely."""
    if (fact is None or not fact.is_integer or fact.null_count != 0
            or fact.min_val is None or fact.max_val is None or fact.n_unique is None
            or fact.n_unique != fact.max_val - fact.min_val + 1):
        return None
    return int(fact.min_val), int(fact.max_val)


#: Rows per block of the gather / self-loop reductions below. Every value partitions the
#: SAME reduction, so every value is value-identical (pinned).
_TWO_HOP_SELF_LOOP_BLOCK: Final[int] = 1 << 17


def _self_loop_count(
    src_arr: "ArrayLike", dst_arr: "ArrayLike", *, xp: "ArrayNamespace", blocked: bool
) -> int:
    """``|{e : src(e) == dst(e)}|`` -- the bindings relationship uniqueness forbids.

    ``blocked`` partitions the reduction; host backends pass True, device backends False.
    """
    n = int(src_arr.shape[0])
    if not blocked or n <= _TWO_HOP_SELF_LOOP_BLOCK:
        return int(xp.count_nonzero(src_arr == dst_arr))
    loops = 0
    for i in range(0, n, _TWO_HOP_SELF_LOOP_BLOCK):
        j = i + _TWO_HOP_SELF_LOOP_BLOCK
        loops += int(xp.count_nonzero(src_arr[i:j] == dst_arr[i:j]))
    return loops


def _gather_sum(in_counts: "ArrayLike", src_arr: "ArrayLike", *, blocked: bool) -> int:
    """``sum_e in_counts[src(e)]`` -- the degree product, uncorrected.

    For callers that already KNOW the self-loop count (a degree fact, or the bounds
    scan that produced it), so the gather never reads dst.
    """
    n = int(src_arr.shape[0])
    if not blocked or n <= _TWO_HOP_SELF_LOOP_BLOCK:
        return int(in_counts[src_arr].sum())
    total = 0
    for i in range(0, n, _TWO_HOP_SELF_LOOP_BLOCK):
        total += int(in_counts[src_arr[i:i + _TWO_HOP_SELF_LOOP_BLOCK]].sum())
    return total


def _gather_sum_and_self_loops(
    in_counts: "ArrayLike", src_arr: "ArrayLike", dst_arr: "ArrayLike",
    *, xp: "ArrayNamespace", blocked: bool,
) -> Tuple[int, int]:
    """``(sum_e in_counts[src(e)], self-loop count)`` over ONE partition of the rows.

    Value-identical to ``_gather_sum`` paired with ``_self_loop_count`` by construction:
    a sum and a count over the same partition of the same rows (pinned).
    """
    n = int(src_arr.shape[0])
    if not blocked or n <= _TWO_HOP_SELF_LOOP_BLOCK:
        return (int(in_counts[src_arr].sum()),
                int(xp.count_nonzero(src_arr == dst_arr)))
    total = 0
    loops = 0
    for i in range(0, n, _TWO_HOP_SELF_LOOP_BLOCK):
        j = i + _TWO_HOP_SELF_LOOP_BLOCK
        block = src_arr[i:j]
        total += int(in_counts[block].sum())
        loops += int(xp.count_nonzero(block == dst_arr[i:j]))
    return total, loops


def _two_hop_equal_domain_dense_total(
    domain_nodes: DataFrameT,
    edge_domain: DataFrameT,
    *,
    node_col: str,
    src_col: str,
    dst_col: str,
    engine: Engine,
    edge_endpoint_facts: Optional[Tuple["ColStatsFact", "ColStatsFact"]] = None,
    domain_interval_hint: Optional[Tuple[int, int]] = None,
    degree_fact: Optional["DegreeFact"] = None,
    may_repeat: bool = False,
) -> Optional[int]:
    """PROOF-GATED dense-domain kernel for the EQUAL-DOMAIN two-hop count.

    The equal-domain branch of ``_execute_two_hop_count_fast_path`` restricts the
    rel-filtered edges to domain x domain (two semi-joins on polars, two ``isin``
    masks on pandas/cuDF) before counting per-node degrees.

    When ``_dense_int_domain_interval`` proves the domain ids form a dense integer
    interval [lo, hi] and BOTH endpoint columns are integer, null-free and bounded
    by [lo, hi], every endpoint is in-domain by interval arithmetic: the semi-joins
    are the identity, and the degree product collapses to one ``bincount``
    plus one gather-sum (``sum_b indeg(b)*outdeg(b) == sum_e indeg(src(e))``;
    oracle-pinned in test_lowering.py).
    Dense type-partitioned integer ids are the idiomatic multi-table graph encoding
    (offset-based global ids), so admission is a data property, not a query hack.

    Returns the exact ``count(*)`` total, or None to DECLINE (any guard fails,
    including an empty edge frame) so the caller's existing semi-join / memo path
    answers instead. Value-identical by construction when admitted:
    ``sum_b indeg(b) * outdeg(b)`` over the SAME filtered edge multiset the
    semi-join plan would count, minus the pairs relationship uniqueness forbids (one
    per self-loop, none when ``may_repeat``); multi-edges are included, and the inner join on the middle
    node is subsumed because out-of-domain middles cannot exist under the proof (a
    zero on either side contributes zero to the sum).

    Engine note: arrays ride the index module's polymorphic helpers
    (``array_namespace`` / ``col_to_array``) -- numpy host for pandas/polars(-gpu),
    cupy device for cudf -- the same convention as the CSR index kernels.
    """
    if engine in POLARS_ENGINES:
        import polars as pl
        if isinstance(domain_nodes, pl.LazyFrame) or isinstance(edge_domain, pl.LazyFrame):
            return None  # eager lane owns LazyFrame inputs (same rule as the fused lanes)
    if len(edge_domain) == 0:
        return None  # existing path already answers openCypher count-over-no-rows 0
    # Caller-verified hint (facts on the EXACT domain frame) elides the interval scan.
    interval = domain_interval_hint if domain_interval_hint is not None else \
        _dense_int_domain_interval(domain_nodes, node_col, engine=engine)
    if interval is None:
        return None
    lo, hi = interval
    scanned_self_loops: Optional[int] = None
    if not _facts_prove_bounds(edge_endpoint_facts, lo, hi):
        # Fact miss or insufficient: fall back to the scan -- never decline on facts.
        proven, scanned_self_loops = _edge_cols_bounds_scan(
            edge_domain, src_col, dst_col, lo, hi, engine=engine)
        if not proven:
            return None

    from graphistry.compute.gfql.index.engine_arrays import array_namespace, col_to_array

    xp, _backend = array_namespace(engine)
    n = hi - lo + 1
    table_budget = 4 * len(edge_domain) + 1024
    if n > table_budget:
        # MEMORY guard: a domain far wider than the edge count (huge node space, sparse
        # rel) would allocate count tables the semi-join path never needs -- decline.
        return None
    if (
        degree_fact is not None and degree_fact.lo <= lo and degree_fact.hi >= hi
        and degree_fact.self_loops is not None
    ):
        # Precomputed degrees answer the SAME degree product without touching the edges:
        # sum_e indeg(src(e)) == sum_v indeg(v)*outdeg(v). The interval must match exactly
        # -- the arrays are indexed by id - lo, so a different interval indexes wrong slots.
        # Slice to the domain the caller proved. Endpoints outside [lo, hi] cannot
        # exist here -- that is exactly what _facts_prove_bounds established -- so the
        # slice loses no edge, and nodes outside the domain must not be counted.
        a, b = lo - degree_fact.lo, hi - degree_fact.lo + 1
        product = int(xp.dot(degree_fact.indeg[a:b], degree_fact.outdeg[a:b]))
        return product if may_repeat else product - degree_fact.self_loops
    src_arr = col_to_array(edge_domain, src_col, engine)
    dst_arr = col_to_array(edge_domain, dst_col, engine)
    blocked = _backend == "numpy"
    # bincount emits platform int64 counts; inputs are integer dtype by proof, so no astype.
    if 0 <= lo and hi + 1 <= table_budget:
        # Shift elision: raw arrays, table of hi+1; bounds proof keeps [0, lo) all-zero (pinned).
        in_counts = xp.bincount(dst_arr, minlength=hi + 1)
        if scanned_self_loops is None:
            total, self_loops = _gather_sum_and_self_loops(
                in_counts, src_arr, dst_arr, xp=xp, blocked=blocked)
        else:
            self_loops = scanned_self_loops
            total = _gather_sum(in_counts, src_arr, blocked=blocked)
    elif src_arr.dtype == dst_arr.dtype:
        # Shifted lane through ONE scratch buffer; gather runs strictly after the bincount (pinned).
        self_loops = (scanned_self_loops if scanned_self_loops is not None
                      else _self_loop_count(src_arr, dst_arr, xp=xp, blocked=blocked))
        buf = xp.empty(src_arr.shape[0], dtype=src_arr.dtype)
        xp.subtract(dst_arr, lo, out=buf)
        in_counts = xp.bincount(buf, minlength=n)
        xp.subtract(src_arr, lo, out=buf)
        total = int(in_counts[buf].sum())
    else:
        # Mixed endpoint dtypes: plain shift, no cross-dtype scratch buffer (pinned).
        self_loops = (scanned_self_loops if scanned_self_loops is not None
                      else _self_loop_count(src_arr, dst_arr, xp=xp, blocked=blocked))
        in_counts = xp.bincount(dst_arr - lo, minlength=n)
        total = int(in_counts[src_arr - lo].sum())
    return total if may_repeat else total - self_loops


def _seeded_two_hop_distinct_count_polars(
    base_graph: Plottable,
    chain: Chain,
    *,
    requested_engine: Engine,
) -> Optional[Plottable]:
    """Fused lazy Polars plan for a seeded two-hop count(DISTINCT property)."""
    if requested_engine is not Engine.POLARS or chain.where:
        return None
    ops = list(chain.chain)
    if len(ops) != 9:
        return None
    n0_op, e1_op, n1_op, e2_op, n2_op, rows_op, select_op, group_op, final_op = ops
    if not (
        isinstance(n0_op, ASTNode) and isinstance(e1_op, ASTEdge) and isinstance(n1_op, ASTNode)
        and isinstance(e2_op, ASTEdge) and isinstance(n2_op, ASTNode)
        and isinstance(rows_op, ASTCall) and isinstance(select_op, ASTCall)
        and isinstance(group_op, ASTCall) and isinstance(final_op, ASTCall)
    ):
        return None
    if not (rows_op.function == "rows" and select_op.function in ("with_", "select")
            and group_op.function == "group_by" and final_op.function == "select"):
        return None
    rows_params = rows_op.params or {}
    if rows_params.get("table", "nodes") != "nodes" or rows_params.get("binding_ops") is not None:
        return None
    if not e1_op.is_simple_single_hop() or not e2_op.is_simple_single_hop():
        return None
    if e1_op.direction not in ("forward", "reverse") or e2_op.direction not in ("forward", "reverse"):
        return None
    n0_name, n1_name, n2_name = n0_op._name, n1_op._name, n2_op._name
    if not (isinstance(n0_name, str) and n0_name and isinstance(n1_name, str) and n1_name
            and isinstance(n2_name, str) and n2_name) or len({n0_name, n1_name, n2_name}) != 3:
        return None
    if rows_params.get("source") != n2_name:
        return None
    n0_filter = n0_op.filter_dict
    if not isinstance(n0_filter, dict) or not any(not str(k).startswith("label__") for k in n0_filter):
        return None
    for node_op in (n1_op, n2_op):
        if node_op.filter_dict is not None and not isinstance(node_op.filter_dict, dict):
            return None
    for edge_op in (e1_op, e2_op):
        if edge_op.edge_match is not None and not isinstance(edge_op.edge_match, dict):
            return None
    raw_items = (select_op.params or {}).get("items")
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
    group_params = group_op.params or {}
    if group_params.get("keys") != ["__cypher_group__"]:
        return None
    raw_aggs = group_params.get("aggregations")
    if not isinstance(raw_aggs, list) or len(raw_aggs) != 1:
        return None
    agg = raw_aggs[0]
    if not isinstance(agg, (list, tuple)) or len(agg) != 3:
        return None
    out_alias, func, expr_alias = agg
    if (not isinstance(out_alias, str) or str(func).lower() != "count_distinct"
            or expr_alias != "__cypher_agg__"):
        return None
    final_items = (final_op.params or {}).get("items")
    if not isinstance(final_items, (list, tuple)) or len(final_items) != 1:
        return None
    final_item = final_items[0]
    if (not isinstance(final_item, (list, tuple)) or len(final_item) != 2
            or final_item[0] != out_alias or final_item[1] != out_alias):
        return None
    import polars as pl
    from graphistry.compute.gfql.lazy.engine.polars.predicates import filter_expr_by_dict_polars
    nodes = base_graph._nodes
    edges = base_graph._edges
    node_col, src_col, dst_col = base_graph._node, base_graph._source, base_graph._destination
    if not isinstance(nodes, pl.DataFrame) or not isinstance(edges, pl.DataFrame):
        return None
    if node_col is None or src_col is None or dst_col is None or src_col == dst_col:
        return None
    if node_col not in nodes.columns or src_col not in edges.columns or dst_col not in edges.columns:
        return None
    if stat_prop not in nodes.columns:
        return None
    if nodes.schema[node_col] != edges.schema[src_col] or nodes.schema[node_col] != edges.schema[dst_col]:
        return None
    node_cols = set(map(str, nodes.columns))
    edge_cols = set(map(str, edges.columns))
    if any(alias in node_cols for alias in (n0_name, n1_name, n2_name)):
        return None
    if any(edge_op._name in edge_cols for edge_op in (e1_op, e2_op) if edge_op._name is not None):
        return None
    internal_names = (
        "__gfql_s2h_seed__", "__gfql_s2h_mid__", "__gfql_s2h_end__", "__gfql_s2h_val__",
    )
    if any(name in node_cols or name in edge_cols or name == out_alias for name in internal_names):
        return None
    seed_key, mid_key, end_key, val_key = internal_names
    n0_expr = filter_expr_by_dict_polars(nodes, n0_filter)
    if n0_expr is None:
        return None
    n1_expr = filter_expr_by_dict_polars(nodes, n1_op.filter_dict) if n1_op.filter_dict else None
    n2_expr = filter_expr_by_dict_polars(nodes, n2_op.filter_dict) if n2_op.filter_dict else None
    e1_expr = filter_expr_by_dict_polars(edges, e1_op.edge_match) if e1_op.edge_match else None
    e2_expr = filter_expr_by_dict_polars(edges, e2_op.edge_match) if e2_op.edge_match else None
    nodes_lf = nodes.lazy()
    edges_lf = edges.lazy()
    seed_lf = nodes_lf.filter(n0_expr).select(pl.col(node_col).alias(seed_key))
    n1_lf = nodes_lf if n1_expr is None else nodes_lf.filter(n1_expr)
    n1_lf = n1_lf.select(node_col)
    n2_lf = nodes_lf if n2_expr is None else nodes_lf.filter(n2_expr)
    def _edge_sides(edge_op: ASTEdge) -> Tuple[str, str]:
        return (src_col, dst_col) if edge_op.direction == "forward" else (dst_col, src_col)
    prev1, next1 = _edge_sides(e1_op)
    prev2, next2 = _edge_sides(e2_op)
    first_lf = edges_lf if e1_expr is None else edges_lf.filter(e1_expr)
    first_lf = first_lf.filter(pl.col(prev1).is_not_null() & pl.col(next1).is_not_null())
    first_lf = first_lf.join(seed_lf, left_on=prev1, right_on=seed_key, how="semi")
    first_lf = first_lf.select(pl.col(next1).alias(mid_key))
    first_lf = first_lf.join(n1_lf, left_on=mid_key, right_on=node_col, how="semi")
    second_lf = edges_lf if e2_expr is None else edges_lf.filter(e2_expr)
    second_lf = second_lf.filter(pl.col(prev2).is_not_null() & pl.col(next2).is_not_null())
    second_lf = second_lf.select([
        pl.col(prev2).alias(mid_key),
        pl.col(next2).alias(end_key),
    ])
    paths_lf = first_lf.join(second_lf, on=mid_key, how="inner")
    if stat_prop == node_col:
        ends_lf = paths_lf.select(pl.col(end_key)).join(
            n2_lf.select(node_col), left_on=end_key, right_on=node_col, how="semi"
        ).drop_nulls(end_key)
        counted_lf = ends_lf.select(pl.col(end_key).n_unique().cast(pl.Int64).alias(out_alias))
    else:
        lookup_lf = n2_lf.select([
            pl.col(node_col).alias(end_key), pl.col(stat_prop).alias(val_key)
        ])
        vals_lf = paths_lf.select(pl.col(end_key)).join(
            lookup_lf, on=end_key, how="inner"
        ).drop_nulls(val_key)
        counted_lf = vals_lf.select(pl.col(val_key).n_unique().cast(pl.Int64).alias(out_alias))
    out = base_graph.bind()
    out._nodes = _lazy_collect(counted_lf)
    out._edges = edges.head(0)
    return out


def _execute_two_hop_count_fast_path(
    base_graph: Plottable,
    chain: Chain,
    *,
    engine: Union[EngineAbstract, str],
    reentry_start_nodes: Optional[DataFrameT] = None,
    unique_seeds: Optional[Tuple[str, DataFrameT]] = None,
) -> Optional[Plottable]:
    if reentry_start_nodes is not None and unique_seeds is None:
        # same seed-blindness as the grouped-aggregate path above
        return None
    requested_engine = resolve_engine(engine, base_graph)  # type: ignore[arg-type]  # str engines resolve at runtime
    if unique_seeds is None:
        seeded_distinct = _seeded_two_hop_distinct_count_polars(
            base_graph, chain, requested_engine=requested_engine,
        )
        if seeded_distinct is not None:
            return seeded_distinct
    alias = _two_hop_count_alias(chain)
    if alias is None:
        return None
    ops = _two_hop_count_binding_ops(chain)
    if ops is None:
        return None
    start_op, first_edge, middle_op, second_edge, end_op = ops
    if unique_seeds is not None and unique_seeds[0] != start_op._name:
        return None
    may_repeat = first_edge.relationship_scope != second_edge.relationship_scope  # separate MATCH clauses

    nodes_obj = base_graph._nodes
    edges_obj = base_graph._edges
    if (nodes_obj is None or edges_obj is None or base_graph._node is None
            or base_graph._source is None or base_graph._destination is None):
        return None
    node_col: str = base_graph._node
    src_col: str = base_graph._source
    dst_col: str = base_graph._destination
    if node_col not in nodes_obj.columns or src_col not in edges_obj.columns or dst_col not in edges_obj.columns:
        return None

    nodes = cast(DataFrameT, nodes_obj)
    if unique_seeds is not None and any(op._name in nodes.columns for op in (start_op, middle_op, end_op)):
        return None  # an alias that shadows a column keeps the general path's collision rules
    # Count shape reads only these columns (see _filter_project; pinned per engine).
    node_proj = [node_col]
    edge_proj = list(dict.fromkeys([src_col, dst_col]))
    start_nodes = _connected_join_cached_node_filter(base_graph, nodes, cast(Optional[dict], start_op.filter_dict), engine=requested_engine, project=node_proj)
    middle_nodes = (
        start_nodes
        if middle_op.filter_dict == start_op.filter_dict
        else _connected_join_cached_node_filter(base_graph, nodes, cast(Optional[dict], middle_op.filter_dict), engine=requested_engine, project=node_proj)
    )
    end_nodes = (
        middle_nodes
        if end_op.filter_dict == middle_op.filter_dict
        else start_nodes
        if end_op.filter_dict == start_op.filter_dict
        else _connected_join_cached_node_filter(base_graph, nodes, cast(Optional[dict], end_op.filter_dict), engine=requested_engine, project=node_proj)
    )
    # only after the reuse above: equal filters do not make the middle or end domain the seeds
    if unique_seeds is not None:
        start_nodes = _restrict_to_seeds(start_nodes, unique_seeds[1], node_col, engine=requested_engine)
    edges_frame = cast(DataFrameT, edges_obj)
    first_match = cast(Optional[FilterDict], first_edge.edge_match)
    second_match = cast(Optional[FilterDict], second_edge.edge_match)
    first_edges = _connected_join_cached_edge_filter(base_graph, edges_frame, first_match, engine=requested_engine, project=edge_proj)
    reuse_single_edge_domain = (  # also gates the dense and memoized shortcuts, which assume one domain
        unique_seeds is None
        and start_op.filter_dict == middle_op.filter_dict == end_op.filter_dict
        and first_match == second_match
    )
    second_edges = (
        first_edges
        if first_match == second_match
        else _connected_join_cached_edge_filter(base_graph, edges_frame, second_match, engine=requested_engine, project=edge_proj)
    )

    if requested_engine not in POLARS_ENGINES:
        same_mid = middle_nodes is start_nodes
        same_end_mid = end_nodes is middle_nodes
        same_end_start = end_nodes is start_nodes
        start_nodes = _rows_without_null(
            start_nodes, [node_col], base_graph=base_graph, base_frame=nodes_obj, role="nodes", engine=requested_engine)
        middle_nodes = start_nodes if same_mid else _rows_without_null(
            middle_nodes, [node_col], base_graph=base_graph, base_frame=nodes_obj, role="nodes", engine=requested_engine)
        end_nodes = (
            middle_nodes if same_end_mid else
            start_nodes if same_end_start else
            _rows_without_null(
                end_nodes, [node_col], base_graph=base_graph, base_frame=nodes_obj, role="nodes", engine=requested_engine))

    from graphistry.compute.gfql.lazy import ExecutionTarget, active_target
    # GPU target: the dense kernel and eager twin never collect, so only the lazy fused lane may serve.
    gpu_target = active_target() == ExecutionTarget.GPU

    if reuse_single_edge_domain and not gpu_target:
        # Dense-domain proof kernel (all engines): when the equal domain's ids are a
        # dense integer interval that provably contains every filtered edge endpoint,
        # the domain semi-joins are the identity and the degree product is two
        # bincounts. Declines (None) keep the memoized semi-join path below untouched;
        # when it serves, no cross-call memo is needed.
        from graphistry.compute.gfql.index.api import get_registry, record_col_stats_decision
        _reg = get_registry(base_graph)

        def _note(role: str, column: str, part: Optional[Tuple[str, "PartitionValue"]],
                  fact: Optional["ColStatsFact"], used: bool,
                  why: "ColStatsOutcome") -> None:
            """Make the fact consult visible to gfql_explain. A dead fact is
            otherwise invisible -- values stay correct, so nothing fails."""
            outcome: "ColStatsOutcome" = (
                "served" if used else ("absent" if fact is None else why))
            record_col_stats_decision(
                role=role, column=column,
                type_column=part[0] if part else None,
                type_value=part[1] if part else None,
                outcome=outcome,
                reason=("fact proved the claim; scan skipped" if used else
                        "no fact for this key (never built, or built on another column)"
                        if fact is None else
                        "fact is live but cannot prove what the plan needs"),
            )
        # Whole-frame facts describe every type at once, so on a TYPED graph they
        # can prove nothing about one label's rows: the endpoint interval spans
        # all node types and the domain is a strict subset of the node frame.
        # Partition facts restore both claims per label, keyed by the single
        # equality the typed pattern lowers to. Whole-frame facts stay the
        # fallback; a miss anywhere falls back to the scan, never an answer.
        _edge_part = _partition_key_from_match(first_edge.edge_match)
        _src_fact = _dst_fact = None
        if _edge_part is not None:
            _src_fact = _reg.get_col_stats_valid("edges", src_col, edges_obj, requested_engine, *_edge_part)
            _dst_fact = _reg.get_col_stats_valid("edges", dst_col, edges_obj, requested_engine, *_edge_part)
        if _src_fact is None or _dst_fact is None:
            _src_fact = _reg.get_col_stats_valid("edges", src_col, edges_obj, requested_engine)
            _dst_fact = _reg.get_col_stats_valid("edges", dst_col, edges_obj, requested_engine)
        _interval_hint: Optional[Tuple[int, int]] = None
        _node_part = _partition_key_from_match(start_op.filter_dict)
        if not start_op.filter_dict:
            # Unfiltered domain == the bound node frame, so a fact on THAT frame is
            # EXACT here (no approximation); any missing/insufficient fact just means
            # the interval scan runs -- same under-approximation direction as
            # _facts_prove_bounds: a miss can cost a scan, never an answer.
            _interval_hint = _dense_interval_from_fact(
                _reg.get_col_stats_valid("nodes", node_col, nodes_obj, requested_engine))
        elif _node_part is not None:
            # Domain == exactly one partition, so its fact is EXACT here too.
            _interval_hint = _dense_interval_from_fact(
                _reg.get_col_stats_valid("nodes", node_col, nodes_obj, requested_engine, *_node_part))
        _hint_fact = _reg.get_col_stats_valid(
            "nodes", node_col, nodes_obj, requested_engine,
            *(_node_part if _node_part else (None, None)))
        _note("nodes", node_col, _node_part, _hint_fact,
              _interval_hint is not None, "insufficient")
        for _c, _f in (("src", _src_fact), ("dst", _dst_fact)):
            _note("edges", src_col if _c == "src" else dst_col, _edge_part, _f,
                  _f is not None and _facts_prove_bounds(
                      (_src_fact, _dst_fact) if _src_fact is not None and _dst_fact is not None else None,
                      *(_interval_hint if _interval_hint is not None else (1, 0))),
                  "insufficient")
        # A degree fact answers without touching the edges at all, but ONLY for the
        # exact interval it was built over -- it is keyed by the same partition as
        # the endpoint facts, so a typed pattern gets typed degrees.
        _deg = None
        if _interval_hint is not None:
            _deg = _reg.get_degree_valid(
                src_col, dst_col, edges_obj, requested_engine,
                *(_edge_part if _edge_part else (None, None)))
        dense_total = _two_hop_equal_domain_dense_total(
            start_nodes,
            first_edges,
            node_col=node_col,
            src_col=src_col,
            dst_col=dst_col,
            engine=requested_engine,
            edge_endpoint_facts=(
                (_src_fact, _dst_fact)
                if _src_fact is not None and _dst_fact is not None else None),
            domain_interval_hint=_interval_hint,
            degree_fact=_deg,
            may_repeat=may_repeat,
        )
        if dense_total is not None:
            if requested_engine in POLARS_ENGINES:
                import polars as pl
                dense_nodes = cast(DataFrameT, pl.DataFrame(
                    {alias: [dense_total]}, schema={alias: pl.Int64}))
            else:
                dense_nodes = df_to_engine(pd.DataFrame({alias: [dense_total]}), requested_engine)
            out = base_graph.bind()
            out._nodes = dense_nodes
            out._edges = df_cons(requested_engine)()
            return out

    shared_edge_domain = second_edges is first_edges
    counting_lane_derives_correction = reuse_single_edge_domain or (
        requested_engine in POLARS_ENGINES and shared_edge_domain)
    illegal_pairs = 0 if may_repeat or counting_lane_derives_correction else _two_hop_trail_illegal_pairs(
        edges_frame,
        start_nodes,
        middle_nodes,
        end_nodes,
        first_edges,
        first_match,
        second_match,
        node_col=node_col,
        src_col=src_col,
        dst_col=dst_col,
        engine=requested_engine,
    )

    fused_total: Optional[DataFrameT] = None
    if requested_engine in POLARS_ENGINES and (gpu_target or not reuse_single_edge_domain):
        # Distinct-domain shape: ONE lazy plan instead of five eager collects.
        # The equal-domain shape is deliberately NOT routed here -- it takes the
        # cached degree-count branch below, whose counts are memoized on the Plottable
        # across calls, so fusing it would trade a cache hit for a replan.
        fused_total = _two_hop_count_fused_polars(
            start_nodes,
            middle_nodes,
            end_nodes,
            first_edges,
            second_edges,
            node_col=node_col,
            src_col=src_col,
            dst_col=dst_col,
            alias=alias,
            illegal_pairs=None if shared_edge_domain and not may_repeat else illegal_pairs,
        )

    if fused_total is not None:
        out_nodes = fused_total
    elif gpu_target:
        return None
    elif requested_engine in POLARS_ENGINES:
        import polars as pl
        if reuse_single_edge_domain:
            in_counts, out_counts, self_loops = _two_hop_equal_domain_degree_counts(
                start_nodes,
                first_edges,
                node_col=node_col,
                src_col=src_col,
                dst_col=dst_col,
                engine=requested_engine,
            )
            illegal_pairs = 0 if may_repeat else self_loops
        else:
            start_ids = start_nodes.select(node_col).unique()
            middle_ids = middle_nodes.select(node_col).unique()
            end_ids = end_nodes.select(node_col).unique()
            if shared_edge_domain and not may_repeat:
                illegal_pairs = _self_loops_in_all_domains(
                    first_edges, (start_nodes, middle_nodes, end_nodes),
                    node_col=node_col, src_col=src_col, dst_col=dst_col, engine=requested_engine)
            in_counts = (
                first_edges
                .join(start_ids, left_on=src_col, right_on=node_col, how="semi")
                .join(middle_ids, left_on=dst_col, right_on=node_col, how="semi")
                .group_by(dst_col)
                .len(_TWO_HOP_IN_COUNT_COL)
            )
            out_counts = (
                second_edges
                .join(middle_ids, left_on=src_col, right_on=node_col, how="semi")
                .join(end_ids, left_on=dst_col, right_on=node_col, how="semi")
                .group_by(src_col)
                .len(_TWO_HOP_OUT_COUNT_COL)
            )
        total_df = (
            in_counts
            .join(out_counts, left_on=dst_col, right_on=src_col, how="inner")
            .select(
                ((pl.col(_TWO_HOP_IN_COUNT_COL) * pl.col(_TWO_HOP_OUT_COUNT_COL)).sum().fill_null(0) - illegal_pairs)
                .cast(pl.Int64).alias(alias)  # hygiene-ok: explicit-cast -- polars dtype cast
            )
        )
        out_nodes = cast(DataFrameT, total_df)
    else:
        if reuse_single_edge_domain:
            in_counts, out_counts, self_loops = _two_hop_equal_domain_degree_counts(
                start_nodes,
                first_edges,
                node_col=node_col,
                src_col=src_col,
                dst_col=dst_col,
                engine=requested_engine,
            )
            illegal_pairs = 0 if may_repeat else self_loops
        else:
            start_ids = endpoint_membership_domain(start_nodes[node_col].drop_duplicates(), requested_engine)
            middle_ids = endpoint_membership_domain(middle_nodes[node_col].drop_duplicates(), requested_engine)
            end_ids = endpoint_membership_domain(end_nodes[node_col].drop_duplicates(), requested_engine)
            in_edges = first_edges[first_edges[src_col].isin(start_ids) & first_edges[dst_col].isin(middle_ids)]
            out_edges = second_edges[second_edges[src_col].isin(middle_ids) & second_edges[dst_col].isin(end_ids)]
            in_counts = in_edges.groupby(dst_col, sort=False).size().reset_index(name=_TWO_HOP_IN_COUNT_COL)
            out_counts = out_edges.groupby(src_col, sort=False).size().reset_index(name=_TWO_HOP_OUT_COUNT_COL)
        joined = in_counts.merge(out_counts, left_on=dst_col, right_on=src_col, how="inner")
        total = int((joined[_TWO_HOP_IN_COUNT_COL] * joined[_TWO_HOP_OUT_COUNT_COL]).sum()) if len(joined) else 0
        out_nodes = df_to_engine(pd.DataFrame({alias: [total - illegal_pairs]}), requested_engine)

    out = base_graph.bind()
    out._nodes = out_nodes
    out._edges = df_cons(requested_engine)()
    return out


#: Join key for the seeded typed-hop bag expansion; never a user column.
_SEEDED_BAG_KEY = "__gfql_seeded_bag_key__"


def _seeded_typed_hop_bag_rows(
    dst_rows: DataFrameT, edges: DataFrameT, *, to_col: str, node: str, is_polars: bool,
) -> DataFrameT:
    """One destination-node row per matched edge (openCypher bag), not the node set.

    ``dst_rows`` is deduped by ``node`` and ``edges`` already drops the dangling
    ones, so this re-expands exactly the multiplicity the dedup removed."""
    # Equal heights means the dedup removed nothing (the two sides cover each other).
    if len(edges) == len(dst_rows):
        return dst_rows
    if is_polars:
        import polars as pl
        keys = edges.select(pl.col(to_col).alias(_SEEDED_BAG_KEY))
        keyed = dst_rows.with_columns(pl.col(node).alias(_SEEDED_BAG_KEY))
        return keys.join(keyed, on=_SEEDED_BAG_KEY, how="inner").drop(_SEEDED_BAG_KEY)
    keys = edges[[to_col]].rename(columns={to_col: _SEEDED_BAG_KEY}).reset_index(drop=True)
    joined = keys.merge(dst_rows, left_on=_SEEDED_BAG_KEY, right_on=node, how="inner")
    return joined.drop(columns=[_SEEDED_BAG_KEY]).reset_index(drop=True)


def _seed_rows_have_duplicate_id(seed_rows: DataFrameT, node: str, *, is_polars: bool) -> bool:
    """Whether the matched seed rows retain more than one binding row per ID."""
    if is_polars:
        return bool(seed_rows.get_column(node).is_duplicated().any())
    return bool(seed_rows[node].duplicated().any())


def _pandas_frame_has_extension_dtype(frame: DataFrameT) -> bool:
    """A pandas frame carrying a non-numpy dtype other than the string dtype (categorical,
    nullable): the full path's frame ops widen its neighbours, which the lean paths do not."""
    import numpy as np
    if not isinstance(frame, pd.DataFrame):
        return False
    return any(not isinstance(d, np.dtype) and not isinstance(d, pd.StringDtype) for d in frame.dtypes)


def _pivot_parity_casts(
    rows: DataFrameT, items: Sequence[Tuple[str, str]], node: str, *, keep_source_dtypes: bool,
) -> Optional[Dict[str, str]]:
    """The lean projection's dtype gate: source dtypes are kept on every route, so no
    cast is produced; None for a dtype class the projection does not cover (datetimes,
    extension dtypes), which must take the full path."""
    import numpy as np
    casts: Dict[str, str] = {}
    for out_name, prop in items:
        if prop == node:
            continue
        d = rows[prop].dtype
        if isinstance(d, pd.StringDtype):
            continue
        if not isinstance(d, np.dtype):
            return None
        if d == np.dtype(bool) or d.kind in "iuf":
            continue
        if d.kind != "O":
            return None
    return casts


def _empty_edges_with_alias_marker(edges: DataFrameT, edge_alias: Optional[str], is_polars: bool) -> DataFrameT:
    """The projection result's edge frame: no rows, the edge columns, and the named edge
    alias' boolean marker first, as the full path's chain output carries it."""
    if is_polars:
        import polars as pl
        empty = edges.head(0)
        if edge_alias is None:
            return empty
        return empty.select([pl.lit(True).cast(pl.Boolean).alias(edge_alias)] + [pl.col(c) for c in empty.columns])
    empty = edges.head(0).reset_index(drop=True)
    if edge_alias is not None:
        empty.insert(0, edge_alias, empty[edges.columns[0]].astype(bool))
    return empty


def _seeded_typed_hop_two_alias_frame(
    seed_rows: DataFrameT, dst_rows: DataFrameT, edges: DataFrameT,
    select_items: Sequence[Tuple[str, str, str]], *, from_col: str, to_col: str, node: str,
    is_polars: bool, keep_source_dtypes: bool,
) -> Optional[DataFrameT]:
    """One row per matched edge with properties of ANY pattern alias: the edge's own
    columns ride along, and its endpoints look up the seed rows (from side) and the
    destination rows (to side)."""
    key_from, key_to = f"{_SEEDED_BAG_KEY}from", f"{_SEEDED_BAG_KEY}to"
    seed_props = [prop for _, side, prop in select_items if side == "seed" and prop != node]
    dst_props = [prop for _, side, prop in select_items if side == "dst" and prop != node]
    edge_props = list(dict.fromkeys(prop for _, side, prop in select_items if side == "edge"))

    def _col(side: str, prop: str) -> str:
        if side != "edge" and prop == node:
            return key_from if side == "seed" else key_to
        return f"{_SEEDED_BAG_KEY}{side}.{prop}"

    if is_polars:
        import polars as pl
        joined = pl.DataFrame([edges.get_column(from_col).alias(key_from), edges.get_column(to_col).alias(key_to)]
                              + [edges.get_column(c).alias(_col("edge", c)) for c in edge_props])
        for side, rows, key, props in (("seed", seed_rows, key_from, seed_props),
                                       ("dst", dst_rows, key_to, dst_props)):
            side_key = f"{_SEEDED_BAG_KEY}{side}.{node}"
            lookup = pl.DataFrame([rows.get_column(node).alias(side_key)]
                                 + [rows.get_column(c).alias(_col(side, c)) for c in dict.fromkeys(props)])
            joined = joined.join(lookup, left_on=key, right_on=side_key, how="inner")
        return pl.DataFrame([joined.get_column(_col(side, prop)).alias(out) for out, side, prop in select_items])
    joined = edges[[from_col, to_col] + edge_props].reset_index(drop=True)
    joined.columns = [key_from, key_to] + [_col("edge", c) for c in edge_props]
    for side, rows, key, props in (("seed", seed_rows, key_from, seed_props),
                                   ("dst", dst_rows, key_to, dst_props)):
        side_key = f"{_SEEDED_BAG_KEY}{side}.{node}"
        cols = list(dict.fromkeys(props))
        lookup = rows[[node] + cols].copy()
        lookup.columns = [side_key] + [_col(side, c) for c in cols]
        joined = joined.merge(lookup, left_on=key, right_on=side_key, how="inner")
    # only the destination alias rides the rows pivot; the seed alias, the edge alias and the node id keep their dtypes
    casts = _pivot_parity_casts(
        joined, [(out, _col(side, prop)) for out, side, prop in select_items
                 if prop != node and side == "dst"],
        node, keep_source_dtypes=keep_source_dtypes and len(joined) > 0,
    )
    if casts is None:
        return None
    # column-wise assembly: cuDF cannot select one source column twice
    out_frame = type(joined)({out: joined[_col(side, prop)] for out, side, prop in select_items})
    for out_name, target in casts.items():
        out_frame[out_name] = out_frame[out_name].astype(target)
    return out_frame.reset_index(drop=True)


def _node_lookup_scan_reason(
    base_graph: Plottable, node: str, n0f: ScalarFilterDict,
    nid_ctx: Optional[Tuple["NodeIdIndex", "ArrayNamespace", Engine]],
) -> Literal["index_policy_off", "index_missing", "index_stale", "cost_gate"]:
    """Why a seeded node lookup scanned: policy off, no index, a stale one, or the
    property index's cost gate."""
    from graphistry.compute.gfql.index import get_index_policy, get_registry
    from graphistry.compute.gfql.index.registry import NODE_ID
    if get_index_policy(base_graph) == "off":
        return "index_policy_off"
    registry = get_registry(base_graph)
    if registry.is_empty():
        return "index_missing"
    if node in n0f:
        return "index_stale" if registry.get(NODE_ID) is not None and nid_ctx is None else "index_missing"
    indexed = [c for c in registry.node_prop_cols() if c in n0f]
    if not indexed:
        return "index_missing"
    from graphistry.compute.gfql.index.property_keys import valid_property_index
    nodes = base_graph._nodes
    assert nodes is not None
    frame_engine = _frame_engine_of(nodes)
    return "cost_gate" if any(valid_property_index(registry, "nodes", nodes, c, frame_engine) is not None for c in indexed) else "index_stale"


def _frame_engine_of(frame: DataFrameT) -> Engine:
    from graphistry.compute.chain_fast_paths import _frame_engine
    engine = _frame_engine(frame)
    assert engine is not None
    return engine


def _execute_seeded_node_lookup_fast_path(
    base_graph: Plottable,
    compiled_query: CompiledCypherQuery,
    physical_plan: "PhysicalPlan",
    *,
    engine: Union[EngineAbstract, str],
    policy: Optional[PolicyDict],
    context: ExecutionContext,
    start_nodes: Optional[DataFrameT] = None,
) -> Optional[Plottable]:
    """Fast path for a seeded single-node pattern — ``MATCH (p {id}) RETURN p`` or
    ``RETURN p.a AS x, p.b`` — resolving the seed through the resident node-id or
    node-property index (else one scalar scan) and projecting the matched rows directly.
    Same side-channel declines as the seeded typed hop; value-identical to the full path
    (row order may differ)."""
    if start_nodes is not None or policy or compiled_query.chain.where:
        return None
    if compiled_query.empty_result_row is not None:
        return None
    if compiled_query.execution_extras is not None and (
        compiled_query.execution_extras.connected_match_join is not None
        or compiled_query.execution_extras.connected_optional_match is not None
    ):
        return None
    requested_engine = resolve_engine(engine, base_graph)  # type: ignore[arg-type]  # str engines resolve at runtime
    if requested_engine not in (Engine.PANDAS, Engine.CUDF, Engine.POLARS, Engine.POLARS_GPU):
        return None
    projection = compiled_query.result_projection
    ops = list(compiled_query.chain.chain)
    select_op: Optional[ASTCall] = None
    suffix_ops: List[ASTCall] = []
    if projection is not None:
        proj_cols = projection.columns
        if projection.table != "nodes" or len(proj_cols) != 1 or proj_cols[0].kind != "whole_row":
            return None
        if len(ops) != 2:
            return None
    else:
        if len(ops) < 3 or not isinstance(ops[2], ASTCall) or ops[2].function != "select":
            return None
        select_op = ops[2]
        suffix_ops = [op for op in ops[3:] if isinstance(op, ASTCall)]
        if len(suffix_ops) != len(ops) - 3 or any(
            op.function not in ("distinct", "order_by", "skip", "limit") for op in suffix_ops
        ):
            return None
    n0, call = ops[0], ops[1]
    if not (isinstance(n0, ASTNode) and isinstance(call, ASTCall)) or call.function != "rows":
        return None
    if getattr(n0, "query", None) is not None:
        return None
    call_params = call.params or {}
    if call_params.get("binding_ops") is not None or call_params.get("table", "nodes") != "nodes":
        return None
    alias = projection.alias if projection is not None else str(call_params.get("source", ""))
    if not alias or n0._name != alias:
        return None
    node = base_graph._node
    nodes_frame = base_graph._nodes
    if node is None or nodes_frame is None:
        return None
    if not (n0.filter_dict and any(not str(k).startswith("label__") for k in n0.filter_dict)):
        return None  # n0 must carry a selective (non-label) seed
    from graphistry.Engine import is_polars_df
    from graphistry.compute.chain_fast_paths import (
        _resident_node_id_index, _seed_node_rows, _seeded_scalar_filters,
    )
    is_polars = is_polars_df(nodes_frame)
    if base_graph._edges is not None and is_polars != is_polars_df(base_graph._edges):
        return None
    if (requested_engine in (Engine.POLARS, Engine.POLARS_GPU)) != is_polars:
        return None
    if is_polars:
        import polars as pl
        if not isinstance(nodes_frame, pl.DataFrame):
            return None  # LazyFrame: the full lazy pipeline owns it
    n0f = _seeded_scalar_filters(n0.filter_dict, nodes_frame)
    if n0f is None or not n0f:
        return None
    select_items: Optional[List[Tuple[str, str]]] = None
    if select_op is not None:
        raw_items = (select_op.params or {}).get("items")
        if not raw_items or not isinstance(raw_items, (list, tuple)):
            return None
        nodes_frame_cols = set(map(str, nodes_frame.columns))
        prefix = f"{alias}."
        select_items = []
        for it in raw_items:
            if not (isinstance(it, (list, tuple)) and len(it) == 2):
                return None
            out_name, src_ref = str(it[0]), str(it[1])
            if not src_ref.startswith(prefix):
                return None
            prop = src_ref[len(prefix):]
            if "." in prop or prop not in nodes_frame_cols:
                return None
            select_items.append((out_name, prop))
    from graphistry.compute.gfql.index.api import _record_indexed_traversal, _trace_active
    nid_ctx = _resident_node_id_index(base_graph, nodes_frame, node)
    rows, how = _seed_node_rows(base_graph, nodes_frame, n0f, node, nid_ctx, n0.filter_dict)
    _record_indexed_traversal(
        seam="node_lookup",
        engine=requested_engine,
        served=how != "scan",
        reason="served" if how != "scan" else (
            _node_lookup_scan_reason(base_graph, node, n0f, nid_ctx) if _trace_active() else "not_traced"
        ),
        hop_count=0,
        public_seed_scan=node not in n0f,
        seed_graph=base_graph, seed_filter=n0.filter_dict,
    )
    if select_items is not None:
        if is_polars:
            import polars as pl
            out_frame = pl.DataFrame([rows.get_column(prop).alias(out) for out, prop in select_items])
        else:
            # column-wise assembly: cuDF cannot select one source column twice
            out_frame = type(rows)({out: rows[prop] for out, prop in select_items}).reset_index(drop=True)
        out = base_graph.bind()
        out._nodes = out_frame
        edges = base_graph._edges
        if edges is not None:
            out._edges = edges.head(0) if is_polars else edges.head(0).reset_index(drop=True)
        if suffix_ops:
            tail_ops: List[ASTObject] = list(suffix_ops)
            return chain_impl(out, tail_ops, engine=engine, policy=policy, context=context)
        return out
    assert projection is not None
    if is_polars:
        import polars as pl
        tagged = rows.with_columns(pl.lit(True).alias(projection.alias))
    else:
        tagged = rows.assign(**{projection.alias: True})
    return apply_result_projection(
        base_graph.nodes(tagged),
        projection,
        edge_endpoint_columns=graph_edge_endpoint_columns(base_graph),
    )


def execute_seeded_lazy_single_hop(
    graph: Plottable,
    n0: ASTNode,
    e1: ASTEdge,
    n2: ASTNode,
    select_items: Sequence[Tuple[str, str, str]],
    source: str,
    destination: str,
    node: str,
) -> Optional[Tuple["pl.DataFrame", "pl.DataFrame"]]:
    nodes, edges = graph._nodes, graph._edges
    from graphistry.compute.gfql.lazy.engine.polars.chain_specializations.seeded_lazy import (
        execute_seeded_lazy_single_hop as _execute_seeded_lazy_single_hop,
    )

    return _execute_seeded_lazy_single_hop(
        nodes, edges, n0, e1, n2, select_items, source, destination, node,
    )


def _seeded_two_hop_grouped_aggregate_polars(
    base_graph: Plottable,
    ops: List[ASTObject],
    *,
    requested_engine: Engine,
) -> Optional[Plottable]:
    """Fused lazy Polars plan for a seeded two-hop grouped count."""
    if requested_engine is not Engine.POLARS or len(ops) < 3 or len(ops) > 5:
        return None
    rows_op, select_op, group_op = ops[0], ops[1], ops[2]
    if not (isinstance(rows_op, ASTCall) and isinstance(select_op, ASTCall)
            and isinstance(group_op, ASTCall)):
        return None
    if not (rows_op.function == "rows" and select_op.function in ("with_", "select")
            and group_op.function == "group_by"):
        return None
    rows_params = rows_op.params or {}
    if rows_params.get("table", "nodes") != "nodes":
        return None
    if rows_params.get("attach_prop_aliases") is not None:
        return None
    binding_ops = rows_params.get("binding_ops")
    if not isinstance(binding_ops, list) or len(binding_ops) != 5:
        return None
    from graphistry.compute.ast import from_json as ast_from_json
    parsed = [ast_from_json(op_json, validate=False) for op_json in binding_ops]
    n0, e1, n1, e2, n2 = parsed
    if not (isinstance(n0, ASTNode) and isinstance(e1, ASTEdge) and isinstance(n1, ASTNode)
            and isinstance(e2, ASTEdge) and isinstance(n2, ASTNode)):
        return None
    if not e1.is_simple_single_hop() or not e2.is_simple_single_hop():
        return None
    if e1.direction not in ("forward", "reverse") or e2.direction not in ("forward", "reverse"):
        return None
    n0_name, n1_name, n2_name = n0._name, n1._name, n2._name
    if not (isinstance(n0_name, str) and n0_name and isinstance(n1_name, str) and n1_name
            and isinstance(n2_name, str) and n2_name) or len({n0_name, n1_name, n2_name}) != 3:
        return None
    aliases = (n0_name, n1_name, n2_name)
    n0_filter = n0.filter_dict
    if not isinstance(n0_filter, dict) or not any(not str(k).startswith("label__") for k in n0_filter):
        return None
    for node_op in (n1, n2):
        if node_op.filter_dict is not None and not isinstance(node_op.filter_dict, dict):
            return None
    for edge_op in (e1, e2):
        if edge_op.edge_match is not None and not isinstance(edge_op.edge_match, dict):
            return None
    select_params = select_op.params or {}
    if select_params.get("extend") is not True:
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
    out_names = [out_name for out_name, _, _ in out_specs]
    select_by_name = {out_name: (ref_alias, prop) for out_name, ref_alias, prop in out_specs}
    group_params = group_op.params or {}
    group_keys_raw = group_params.get("keys")
    if (not isinstance(group_keys_raw, list) or not group_keys_raw
            or not all(isinstance(key, str) for key in group_keys_raw)):
        return None
    group_keys: List[str] = list(group_keys_raw)
    if any(key not in select_by_name or select_by_name[key][1] is None for key in group_keys):
        return None
    raw_aggs = group_params.get("aggregations")
    if not isinstance(raw_aggs, list) or not raw_aggs:
        return None
    agg_specs: List[str] = []
    for agg in raw_aggs:
        if not isinstance(agg, (list, tuple)) or len(agg) != 2:
            return None
        agg_alias, func = agg
        if not isinstance(agg_alias, str) or str(func).lower() != "count":
            return None
        if agg_alias in group_keys or agg_alias in agg_specs or agg_alias in out_names:
            return None
        agg_specs.append(agg_alias)
    order_keys: List[Tuple[str, bool]] = []
    allowed_order_names = set(group_keys) | set(agg_specs)
    limit_value: Optional[int] = None
    order_seen = False
    for op in ops[3:]:
        if not isinstance(op, ASTCall):
            return None
        if op.function == "order_by" and not order_seen and limit_value is None:
            raw_order = (op.params or {}).get("keys")
            if not isinstance(raw_order, list) or not raw_order:
                return None
            for item in raw_order:
                if (not isinstance(item, (list, tuple)) or len(item) != 2
                        or not isinstance(item[0], str)):
                    return None
                key_name, direction = item
                direction_l = str(direction).lower()
                if (key_name not in allowed_order_names or key_name in {k for k, _ in order_keys}
                        or direction_l not in ("asc", "ascending", "desc", "descending")):
                    return None
                order_keys.append((key_name, direction_l in ("desc", "descending")))
            order_seen = True
        elif op.function == "limit" and limit_value is None:
            raw_limit = (op.params or {}).get("value")
            if not isinstance(raw_limit, int) or isinstance(raw_limit, bool) or raw_limit < 0:
                return None
            limit_value = raw_limit
        else:
            return None
    if not order_keys or not set(group_keys).issubset({key for key, _ in order_keys}):
        return None
    import polars as pl
    from graphistry.compute.gfql.lazy.engine.polars.predicates import filter_expr_by_dict_polars
    from graphistry.compute.gfql.lazy.engine.polars.dtypes import is_stringlike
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
    node_cols = set(map(str, nodes.columns))
    edge_cols = set(map(str, edges.columns))
    if any(alias in node_cols for alias in aliases):
        return None
    if any(edge_op._name in edge_cols for edge_op in (e1, e2) if edge_op._name is not None):
        return None
    for _, _, prop in out_specs:
        if prop not in node_cols:
            return None
        prop_dtype = nodes.schema[prop]
        if is_stringlike(prop_dtype) and prop_dtype != pl.String:
            return None
    internal_names = (
        "__gfql_s2h_n0__", "__gfql_s2h_n1__", "__gfql_s2h_n2__",
        "__gfql_s2h_eid__", "__gfql_s2h_e1__", "__gfql_s2h_e2__",
    )
    used_names = node_cols | edge_cols | set(out_names) | set(group_keys) | set(agg_specs)
    if any(name in used_names for name in internal_names):
        return None
    n0_key, n1_key, n2_key, edge_id_col, e1_id_col, e2_id_col = internal_names
    n0_expr = filter_expr_by_dict_polars(nodes, n0_filter)
    if n0_expr is None:
        return None
    n1_expr = filter_expr_by_dict_polars(nodes, n1.filter_dict) if n1.filter_dict else None
    n2_expr = filter_expr_by_dict_polars(nodes, n2.filter_dict) if n2.filter_dict else None
    e1_expr = filter_expr_by_dict_polars(edges, e1.edge_match) if e1.edge_match else None
    e2_expr = filter_expr_by_dict_polars(edges, e2.edge_match) if e2.edge_match else None
    def _alias_select(alias_name: str, key_name: str) -> List["pl.Expr"]:
        return [pl.col(node_col).alias(key_name)] + [
            pl.col(prop).alias(out_name)
            for out_name, ref_alias, prop in out_specs
            if ref_alias == alias_name
        ]
    def _edge_sides(edge_op: ASTEdge) -> Tuple[str, str]:
        return (src_col, dst_col) if edge_op.direction == "forward" else (dst_col, src_col)
    nodes_lf = nodes.lazy()
    n0_lf = nodes_lf.filter(n0_expr).select(_alias_select(n0_name, n0_key))
    n1_lf = nodes_lf if n1_expr is None else nodes_lf.filter(n1_expr)
    n1_lf = n1_lf.select(_alias_select(n1_name, n1_key))
    n2_lf = nodes_lf if n2_expr is None else nodes_lf.filter(n2_expr)
    n2_lf = n2_lf.select(_alias_select(n2_name, n2_key))
    prev1, next1 = _edge_sides(e1)
    prev2, next2 = _edge_sides(e2)
    edges_lf = edges.lazy().with_row_index(edge_id_col)
    first_lf = edges_lf if e1_expr is None else edges_lf.filter(e1_expr)
    first_lf = first_lf.filter(pl.col(prev1).is_not_null() & pl.col(next1).is_not_null())
    first_cols = [
        pl.col(next1).alias(n1_key),
        pl.col(edge_id_col).alias(e1_id_col),
    ] + [pl.col(out_name) for out_name, ref_alias, _ in out_specs if ref_alias == n0_name]
    first_lf = first_lf.join(n0_lf, left_on=prev1, right_on=n0_key, how="inner").select(first_cols)
    work_lf = first_lf.join(n1_lf, on=n1_key, how="inner")
    second_lf = edges_lf if e2_expr is None else edges_lf.filter(e2_expr)
    second_lf = second_lf.filter(pl.col(prev2).is_not_null() & pl.col(next2).is_not_null())
    second_lf = second_lf.select([
        pl.col(prev2).alias(n1_key),
        pl.col(next2).alias(n2_key),
        pl.col(edge_id_col).alias(e2_id_col),
    ])
    may_repeat = e1.relationship_scope != e2.relationship_scope  # separate MATCH clauses may reuse a relationship
    work_lf = work_lf.join(second_lf, on=n1_key, how="inner")
    if not may_repeat:
        work_lf = work_lf.filter(pl.col(e1_id_col) != pl.col(e2_id_col))
    work_lf = work_lf.join(n2_lf, on=n2_key, how="inner")
    agg_exprs = [
        polars_conform_agg_dtype(pl.len(), "count", None, agg_alias) for agg_alias in agg_specs
    ]
    out_lf = work_lf.group_by(group_keys, maintain_order=True).agg(agg_exprs)
    out_lf = out_lf.sort(
        [key for key, _ in order_keys],
        descending=[desc for _, desc in order_keys],
        nulls_last=[not desc for _, desc in order_keys],
    )
    if limit_value is not None:
        out_lf = out_lf.head(limit_value)
    out = base_graph.bind()
    out._nodes = _lazy_collect(out_lf)
    out._edges = edges.head(0)
    return out


def _execute_seeded_typed_hop_fast_path(
    base_graph: Plottable,
    compiled_query: CompiledCypherQuery,
    physical_plan: "PhysicalPlan",
    *,
    engine: Union[EngineAbstract, str],
    policy: Optional[PolicyDict],
    context: ExecutionContext,
    start_nodes: Optional[DataFrameT] = None,
) -> Optional[Plottable]:
    """#1755 cypher-surface fast path: a seeded typed 1-hop with a whole-row node
    RETURN — ``MATCH (m {id})-[:T]->(p) RETURN p`` — reduces the graph to the seed's
    1-hop neighborhood with a few DataFrame filters (pandas/cuDF via the shared
    DataFrame API, or polars via polars filters), then applies the RETURN projection
    to just the destination rows (value-identical to the full path: same rows/
    columns/dtypes; row order and RangeIndex may differ; sub-ms because the frame
    is tiny). Returns None to fall through for anything outside this exact shape
    or carrying side-channels (policy, same-path WHERE, OPTIONAL null-row,
    carried reentry seeds)."""
    if start_nodes is not None:
        # A carried seed set (WITH..MATCH reentry) restricts n0 to those rows; the fast
        # path derives its seed from n0.filter_dict alone, so engaging here would
        # silently widen the seed back to the whole graph. Decline.
        return None
    if policy:
        # The full path fires prechain/postchain/postload policy hooks; the lean
        # projection below never enters chain(), so engaging would silently skip
        # them. Policy-gated queries always take the full path (native twin gates
        # identically in chain._try_chain_fast_path).
        return None
    if compiled_query.chain.where:
        # Same-path WHERE entries (e.g. WHERE p.id < m.id) are evaluated by the
        # full pipeline, not by the seed-first reduction — engaging would drop them.
        return None
    if compiled_query.empty_result_row is not None:
        # OPTIONAL MATCH null-row semantics: on no match the full path emits the
        # openCypher null row; the lean projection would return an empty frame.
        return None
    requested_engine = resolve_engine(cast(Any, engine), base_graph)
    if requested_engine not in (Engine.PANDAS, Engine.CUDF, Engine.POLARS, Engine.POLARS_GPU):
        return None
    projection = compiled_query.result_projection
    if projection is not None and projection.table != "nodes":
        return None
    # Only a single whole-row node alias (RETURN p). Multi-alias returns (RETURN
    # m, p) combine aliases into one row per match — different shape — so bail.
    # (Single-alias PROPERTY returns lower with result_projection=None + a select
    # op and are covered by the select-shape branch below.)
    proj_cols = () if projection is None else projection.columns
    if projection is not None and (len(proj_cols) != 1 or proj_cols[0].kind != "whole_row"):
        return None
    if compiled_query.execution_extras is not None and (
        compiled_query.execution_extras.connected_match_join is not None
        or compiled_query.execution_extras.connected_optional_match is not None
    ):
        return None
    if projection is None:
        two_hop_grouped = _seeded_two_hop_grouped_aggregate_polars(
            base_graph, list(compiled_query.chain.chain), requested_engine=requested_engine,
        )
        if two_hop_grouped is not None:
            return two_hop_grouped
    ops = list(compiled_query.chain.chain)
    select_op: Optional[ASTCall] = None
    suffix_ops: List[ASTCall] = []
    if projection is not None:
        if len(ops) != 4:
            return None
    else:
        # property-RETURN lowering: [n0, e1, n2, rows(source=alias), select(items)]
        # (the LDBC IS5 shape: RETURN p.a AS x, p.b). Anything else (ORDER BY /
        # LIMIT / DISTINCT add further ops; exprs lower differently) falls back.
        if len(ops) < 5 or not isinstance(ops[4], ASTCall) or ops[4].function != "select":
            return None
        select_op = ops[4]
        suffix_ops = cast(List[ASTCall], ops[5:])
        if any(
            not isinstance(op, ASTCall)
            or op.function not in ("distinct", "order_by", "skip", "limit")
            for op in suffix_ops
        ):
            return None
        ops = ops[:4]
    n0, e1, n2, call = ops
    if not (isinstance(n0, ASTNode) and isinstance(e1, ASTEdge)
            and isinstance(n2, ASTNode) and isinstance(call, ASTCall)):
        return None
    def _frame_columns(frame: Optional[DataFrameT]) -> Set[str]:
        if frame is None:
            return set()
        from graphistry.Engine import is_polars_df

        if is_polars_df(frame):
            import polars as pl
            if isinstance(frame, pl.LazyFrame):
                return set(map(str, frame.collect_schema().names()))
        return set(map(str, frame.columns))

    nodes_frame_cols = None if base_graph._nodes is None else _frame_columns(base_graph._nodes)
    edges_frame_cols = _frame_columns(base_graph._edges)
    _alias_shadows_a_column = (
        (e1._name is not None and e1._name in edges_frame_cols)
        or any(
            alias in nodes_frame_cols
            for alias in (n0._name, n2._name)
            if alias is not None and nodes_frame_cols is not None
        )
    )
    if _alias_shadows_a_column:
        return None  # an alias that shadows a column of its frame keeps the full path's collision contract
    # Only a genuine SINGLE hop. A variable-length edge (-[*1..2]->) is still one
    # ASTEdge but expands to multiple hops, so the seeded 1-hop reduction below
    # would silently truncate it. Reuse the same canonical gate the native fast
    # path uses (also rejects hop labels / output slicing / fixed-point). See
    # test_engine_polars_chain::TestVarlenAliasHopGate.
    if not e1.is_simple_single_hop():
        return None
    if call.function != "rows":
        return None
    node, src, dst = base_graph._node, base_graph._source, base_graph._destination
    if node is None or src is None or dst is None:
        return None
    # RETURN alias must be the DESTINATION node (n2) and the seed must sit on the
    # source node (n0) — the forward seeded shape MATCH (m {id})-[:T]->(p) RETURN p.
    # Other alias/seed placements (e.g. reverse patterns where the seed is on the
    # RETURN node) fall back to the full path.
    call_params = call.params or {}
    # `binding_ops` is the same seeded shape lowered to one row per matched EDGE.
    binding_ops = call_params.get("binding_ops")
    bag_rows = isinstance(binding_ops, list)
    if bag_rows:
        if serialize_binding_ops(ops[:3]) != binding_ops:
            return None
        return_alias = projection.alias if projection is not None else (n2._name or "")
    else:
        return_alias = projection.alias if projection is not None else str(call_params.get("source", ""))
    if n2._name != return_alias:
        return None
    select_items: Optional[list] = None
    if select_op is not None:
        raw_items = (select_op.params or {}).get("items")
        if not raw_items or not isinstance(raw_items, (list, tuple)):
            return None
        if nodes_frame_cols is None:
            return None
        prefix = f"{return_alias}."
        # a bag lowering may project from every alias of the hop: the seed rows and the
        # matched edges are already held
        seed_alias = n0._name if bag_rows and n0._name and n0._name != return_alias else None
        seed_prefix = None if seed_alias is None else f"{seed_alias}."
        edge_alias = e1._name if bag_rows and e1._name and e1._name not in (return_alias, seed_alias) else None
        edge_prefix = None if edge_alias is None else f"{edge_alias}."
        select_items = []
        for it in raw_items:
            if not (isinstance(it, (list, tuple)) and len(it) == 2):
                return None
            out_name, src_ref = str(it[0]), str(it[1])
            # the bare property must exist on its frame (absent -> full path's
            # null/error semantics must apply)
            if src_ref.startswith(prefix):
                side, prop, cols = "dst", src_ref[len(prefix):], nodes_frame_cols
            elif seed_prefix is not None and src_ref.startswith(seed_prefix):
                side, prop, cols = "seed", src_ref[len(seed_prefix):], nodes_frame_cols
            elif edge_prefix is not None and src_ref.startswith(edge_prefix):
                side, prop, cols = "edge", src_ref[len(edge_prefix):], edges_frame_cols
                if prop in (base_graph._source, base_graph._destination):
                    return None  # endpoint bindings are not edge properties on the full path (absent -> null)
            else:
                return None
            if "." in prop or prop not in cols:
                return None
            select_items.append((out_name, side, prop))
    if not (n0.filter_dict and any(not str(k).startswith("label__") for k in n0.filter_dict)):
        return None  # n0 must carry a selective (non-label) seed
    direction = e1.direction
    # Dispatch on the ACTUAL frame type, not the requested engine: the WITH..MATCH
    # reentry path can request engine=polars while handing us a pandas-materialized
    # intermediate graph, so trusting requested_engine would run polars ops on a
    # pandas frame (and vice versa). The pandas branch also covers cuDF (shared API).
    from graphistry.Engine import is_polars_df
    from graphistry.compute.chain_fast_paths import _resident_seed_indexes
    from graphistry.compute.chain_specializations.hotpaths import _seeded_typed_return_dst_pandas_cudf
    nodes_frame = base_graph._nodes
    is_polars = is_polars_df(nodes_frame)
    if is_polars != is_polars_df(base_graph._edges):
        return None  # mixed-engine node/edge frames: decline, full path decides
    if select_items is not None and (requested_engine in (Engine.POLARS, Engine.POLARS_GPU)) != is_polars:
        # Requested-vs-actual engine mismatch (e.g. polars frames + engine='pandas'):
        # the full path CONVERTS the result to the requested engine, so the lean
        # projection would leak actual-engine frames. Decline; the full path decides.
        return None
    if is_polars:
        if select_items is not None and requested_engine == Engine.POLARS:
            import polars as pl

            if isinstance(base_graph._nodes, pl.LazyFrame) and isinstance(
                base_graph._edges, pl.LazyFrame
            ):
                lazy_result = execute_seeded_lazy_single_hop(
                    base_graph, n0, e1, n2, select_items, src, dst, node,
                )
                if lazy_result is not None:
                    out = base_graph.bind()
                    out._nodes, out._edges = lazy_result
                    if suffix_ops:
                        return chain_impl(
                            out,
                            list(suffix_ops),
                            engine=engine,
                            policy=policy,
                            context=context,
                        )
                    return out
    from graphistry.compute.gfql.index import get_index_policy, get_registry
    from graphistry.compute.gfql.index.api import _record_indexed_traversal
    from graphistry.compute.gfql.index.registry import EDGE_IN_ADJ, EDGE_OUT_ADJ, NODE_ID
    index_ctx = _resident_seed_indexes(
        base_graph, base_graph._nodes, base_graph._edges,
        node, src, dst, direction,
    )
    if get_index_policy(base_graph) == "off":
        index_reason = "index_policy_off"
    elif index_ctx is not None:
        index_reason = "served"
    else:
        registry = get_registry(base_graph)
        adjacency_kind = EDGE_OUT_ADJ if direction == "forward" else EDGE_IN_ADJ
        index_reason = (
            "index_missing"
            if registry.get(NODE_ID) is None or registry.get(adjacency_kind) is None
            else "index_stale"
        )
    def _seeded_helper() -> Callable[..., Optional["SeededReturn"]]:
        if is_polars:
            from graphistry.compute.gfql.lazy.engine.polars.chain_specializations.hotpaths import (
                _seeded_typed_return_dst_polars,
            )

            return _seeded_typed_return_dst_polars
        return _seeded_typed_return_dst_pandas_cudf

    helper = _seeded_helper()
    wants_multi_alias = select_items is not None and any(side != "dst" for _, side, _ in select_items)
    dst_res = helper(base_graph, n0, n2, e1, src, dst, node, direction)
    if dst_res is None:
        _record_indexed_traversal(
            seam="destination_return",
            engine=requested_engine,
            served=False,
            reason="unsupported_shape",
            hop_count=1,
            public_seed_scan=node not in n0.filter_dict,
        )
        return None
    p_rows, _edges, seed_rows, kernel_admits = dst_res
    if _seed_rows_have_duplicate_id(seed_rows, node, is_polars=is_polars):
        # The property bag expansion keys on endpoint IDs, so duplicate seed IDs
        # would lose seed-row multiplicity. The full positional pipeline serves it.
        _record_indexed_traversal(
            seam="destination_return",
            engine=requested_engine,
            served=False,
            reason="duplicate_seed_id",
            hop_count=1,
            public_seed_scan=node not in cast(Dict[str, Any], n0.filter_dict),
        )
        return None
    _record_indexed_traversal(
        seam="destination_return",
        engine=requested_engine,
        served=index_ctx is not None,
        reason=index_reason,
        hop_count=1,
        public_seed_scan=node not in cast(Dict[str, Any], n0.filter_dict),
        hop_details=[{"hop": 1}] if index_ctx is not None else None,
    )
    canonical_keeps_source_dtypes = True  # the general chain path keeps source dtypes on every route
    if wants_multi_alias:
        assert select_items is not None
        out_frame = _seeded_typed_hop_two_alias_frame(
            seed_rows, p_rows, _edges, select_items,
            from_col=src if direction == "forward" else dst,
            to_col=dst if direction == "forward" else src,
            node=node, is_polars=is_polars,
            keep_source_dtypes=canonical_keeps_source_dtypes,
        )
        if out_frame is None:
            return None
        out = base_graph.bind()
        out._nodes = out_frame
        out._edges = _empty_edges_with_alias_marker(_edges, e1._name, is_polars)
        if suffix_ops:
            tail_ops: List[ASTObject] = list(suffix_ops)
            return chain_impl(out, tail_ops, engine=engine, policy=policy, context=context)
        return out
    if bag_rows:
        p_rows = _seeded_typed_hop_bag_rows(
            p_rows, _edges,
            to_col=dst if direction == "forward" else src, node=node, is_polars=is_polars,
        )
        if projection is not None and len(p_rows) == 0:
            return None
    if select_items is not None:
        # Lean property projection (IS5 shape): the deduped destination rows carry
        # the raw property columns — rename/select directly, same values the
        # rows-pivot + select pipeline emits (row order may differ; documented
        # value-identical contract).
        if is_polars:
            import polars as pl
            out_frame = pl.DataFrame([p_rows.get_column(prop).alias(out) for out, _, prop in select_items])
        else:
            casts = _pivot_parity_casts(
                p_rows, [(out, prop) for out, _, prop in select_items], node,
                keep_source_dtypes=canonical_keeps_source_dtypes and len(p_rows) > 0,
            )
            if casts is None:
                return None
            # column-wise assembly: cuDF cannot select one source column twice
            out_frame = type(p_rows)({out: p_rows[prop] for out, _, prop in select_items})
            for out_name, target in casts.items():
                out_frame[out_name] = out_frame[out_name].astype(target)
        out = base_graph.bind()
        out._nodes = out_frame
        # full-path parity: a property RETURN yields an EMPTY edges frame with the
        # edge schema (never None — res._edges must stay usable). The helper's
        # edges are the matched hop edges, so take their zero-row head.
        out._edges = _empty_edges_with_alias_marker(_edges, e1._name, is_polars)
        if suffix_ops:
            tail_ops_indexed: List[ASTObject] = list(suffix_ops)
            return chain_impl(
                out,
                tail_ops_indexed,
                engine=engine,
                policy=policy,
                context=context,
            )
        return out
    assert projection is not None  # narrowed by the gate above
    if _pandas_frame_has_extension_dtype(p_rows):
        return None  # the pandas whole-row path widens the other columns next to an extension dtype
    # Lean projection: p_rows already IS the RETURN-alias (destination) node set.
    # Tag with the alias and reuse apply_result_projection for the exact
    # column-order/flatten semantics.
    if is_polars:
        import polars as pl
        tagged = p_rows.with_columns(pl.lit(True).alias(projection.alias))
    else:
        tagged = p_rows.assign(**{projection.alias: True})
    result = base_graph.nodes(tagged)
    return apply_result_projection(
        result,
        projection,
        edge_endpoint_columns=graph_edge_endpoint_columns(base_graph),
    )
