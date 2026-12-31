"""The polars chain specializations: the generalized single-hop responder, seeded lane, and
seeded typed RETURN-destination reduction. Each
lane sits next to its admission predicate (``admission.py``); ``chain.py`` only dispatches."""
# ruff: noqa: E501

from typing import Any, Dict, Optional, Sequence, Tuple, TYPE_CHECKING, Union, cast

from graphistry.Plottable import Plottable
from graphistry.Engine import Engine
from graphistry.compute.ast import ASTObject, ASTNode, ASTEdge, Direction
from graphistry.compute.chain_specializations.admission import _indexed_kernel_admits
from graphistry.compute.chain_fast_paths import (
    _ids_to_key_array, _index_edge_rows, _index_node_rows, _record_native_seed_lane,
    _resident_node_id_index, _resident_seed_indexes, _seed_node_rows, _seeded_scalar_filters, _seeded_seed_filters,
    SeededReturn,
)
from graphistry.compute.endpoint_utils import drop_null_endpoint_edges
from graphistry.compute.gfql.identifiers import shadow_restore_column, shadow_restore_wanted
from graphistry.compute.typing import ArrayLike, ArrayNamespace, DataFrameT
from graphistry.compute.gfql.lazy.engine.polars.dtypes import endpoint_ids
from graphistry.compute.gfql.lazy.engine.polars.hop_eager import ensure_nodes_polars
from graphistry.compute.gfql.lazy.engine.polars.membership import id_set, is_in_ids
from graphistry.compute.gfql.lazy.engine.polars.predicates import filter_by_dict_polars
from .admission import polars_seeded_lane_admits

if TYPE_CHECKING:
    import polars as pl
    from graphistry.compute.gfql.index.registry import AdjacencyIndex, NodeIdIndex
    from graphistry.compute.gfql.lazy.engine.polars.dtypes import PolarsFrame


def _admitted_single_hop(ops: Sequence[ASTObject]) -> Tuple[ASTNode, ASTEdge, ASTNode]:
    """The node, edge, node ops of a chain whose admission predicate accepted this shape."""
    n0, e1, n2 = ops
    if not (isinstance(n0, ASTNode) and isinstance(e1, ASTEdge) and isinstance(n2, ASTNode)):  # pragma: no cover - admission checked the shape
        raise TypeError(f"single-hop lane expects node, edge, node ops, got {[type(op).__name__ for op in ops]}")
    return n0, e1, n2


def _single_node_polars(g: Plottable, ops: Sequence[ASTObject], start_nodes: Optional[DataFrameT] = None) -> Optional[Plottable]:
    """Select node rows, intersect start nodes, and attach the node alias marker."""
    import polars as pl
    from graphistry.Engine import Engine, EngineAbstract, df_to_engine
    from graphistry.compute.chain_specializations.hotpaths import _single_node_rows_via_index_or_filter
    from graphistry.compute.gfql.lazy.engine.polars.chain import _align_seed_dtype, _bound_edge_endpoints, _exec
    op0 = ops[0]
    if not isinstance(op0, ASTNode):  # pragma: no cover - the dispatcher sends single-node chains only
        raise TypeError(f"single-node lane expects an ASTNode, got {type(op0).__name__}")
    g0 = ensure_nodes_polars(g)
    nc = g0._node
    if nc is None:
        raise ValueError("Must set node id binding, not just nodes; set via .bind() or .nodes()")
    edge_src, edge_dst = _bound_edge_endpoints(g)
    if start_nodes is not None:
        seed = _align_seed_dtype(df_to_engine(start_nodes, Engine.POLARS), nc, g0._nodes)
        return _exec(op0, g0, seed, None)
    nodes = _single_node_rows_via_index_or_filter(g0, op0, EngineAbstract.POLARS)
    if op0._name is not None:
        from graphistry.compute.gfql.lazy.engine.polars.pattern_apply import alias_node_id_with_property_polars
        nodes = alias_node_id_with_property_polars(nodes, op0._name, nc)
    return g0.nodes(nodes, nc).edges(g0._edges.clear(), edge_src, edge_dst)


def _plain_seeded_index_hop_polars(g: Plottable, ops: Sequence[ASTObject]) -> Optional[Plottable]:
    """Consult the resident index for the plain seeded single hop; None when it declines."""
    from graphistry.Engine import Engine
    from graphistry.compute.gfql.index import get_index_policy, get_registry, maybe_index_hop
    from graphistry.compute.gfql.lazy import active_target, ExecutionTarget
    n0, e1, n2 = _admitted_single_hop(ops)
    policy = get_index_policy(g)
    if get_registry(g).is_empty() and policy not in ("auto", "force"):
        return None
    gf0 = ensure_nodes_polars(g)
    seed0 = filter_by_dict_polars(gf0._nodes, n0.filter_dict)
    engine = Engine.POLARS_GPU if active_target() == ExecutionTarget.GPU else Engine.POLARS
    return maybe_index_hop(
        gf0, engine, nodes=seed0, hops=1, direction=e1.direction,
        return_as_wave_front=False, to_fixed_point=False, policy=policy,
        destination_node_match=n2.filter_dict or None,
    )


OPEN_ENDPOINT_MIN_EDGES_PER_MATCH = 16
OPEN_ENDPOINT_SAMPLE_ROWS = 16_384


def _sample_is_crowded(keys: "pl.Series", ids: "pl.Series") -> bool:
    """Whether evenly spaced edges already match too often; small tables are not sampled."""
    import polars as pl
    if keys.len() < 4 * OPEN_ENDPOINT_SAMPLE_ROWS:
        return False
    sample = keys.gather_every((keys.len() // OPEN_ENDPOINT_SAMPLE_ROWS) | 1)
    hits = sample.to_frame("key").select(is_in_ids(pl.col("key"), ids).sum()).item()
    return int(hits) * OPEN_ENDPOINT_MIN_EDGES_PER_MATCH > sample.len()


def _open_endpoint_column(
    from_frame: Optional[DataFrameT], to_frame: Optional[DataFrameT], node_table: DataFrameT, from_col: str, to_col: str,
) -> Optional[str]:
    """The edge column of the only unfiltered endpoint, or None when both or neither side is filtered."""
    if (from_frame is node_table) == (to_frame is node_table):
        return None
    return from_col if from_frame is node_table else to_col


def _plain_single_hop_polars(
    g: Plottable, ops: Sequence[ASTObject], *, record_unused_index: bool = True
) -> Optional[Plottable]:
    """Serve a simple one-hop chain with one filtered edge pass and endpoint sets."""
    import polars as pl
    from graphistry.compute.gfql.lazy import active_target, ExecutionTarget
    from graphistry.compute.gfql.lazy.engine.polars.chain import _align_edge_endpoints, _restore_edge_dtypes
    from graphistry.compute.gfql.index.api import record_fast_path_decision
    from graphistry.compute.gfql.index.coverage import index_may_serve_hop, record_unused_adjacency
    from graphistry.Engine import Engine
    from graphistry.compute.util import generate_safe_column_name
    n0, e1, n2 = _admitted_single_hop(ops)
    if active_target() == ExecutionTarget.GPU:
        # Decline so the general lazy chain path collects on the requested GPU target.
        return None
    if index_may_serve_hop(g, e1.direction, Engine.POLARS):
        return None
    gf = ensure_nodes_polars(g)
    ncol, scol, dcol = gf._node, gf._source, gf._destination
    if ncol is None or scol is None or dcol is None:
        raise ValueError("Must set node id, source and destination bindings; set via .bind(), .nodes() or .edges()")
    nodes_df, edges_df = gf._nodes, gf._edges
    if nodes_df is None or edges_df is None:
        return None
    if not isinstance(nodes_df, pl.DataFrame) or not isinstance(edges_df, pl.DataFrame):
        return None
    if n0._name is not None and n0._name == n2._name:
        return None
    if e1._name is not None and e1._name in (scol, dcol, gf._edge):
        return None
    if gf._edge is not None:
        edge_ids = edges_df.get_column(gf._edge)
        if edge_ids.null_count() > 0 or edge_ids.n_unique() != edge_ids.len():
            return None

    gf, restore = _align_edge_endpoints(gf, ncol, scol, dcol)
    edges = drop_null_endpoint_edges(gf._edges, scol, dcol)
    raw_edge_rows = edges.height
    if e1.edge_match:
        edges = filter_by_dict_polars(edges, e1.edge_match)

    n_from, n_to = n0, n2
    from_has = bool(n_from.filter_dict or e1.source_node_match)
    to_has = bool(n_to.filter_dict or e1.destination_node_match)

    def _apply_node_filters(frame: DataFrameT, node_op: ASTNode, extra: Optional[Dict[str, object]]) -> DataFrameT:
        if node_op.filter_dict:
            frame = filter_by_dict_polars(frame, node_op.filter_dict)
        if extra:
            frame = filter_by_dict_polars(frame, extra)
        return frame

    def _node_ids(frame: DataFrameT) -> "pl.Series":
        return frame.get_column(ncol).drop_nulls().unique()

    needs_roles = any(alias is not None and alias != ncol for alias in (n0._name, n2._name))
    oriented_pairs = None
    open_reason: Optional[str] = None
    check_cols: Tuple[str, ...] = ()
    deferred_other: Optional[Tuple[str, ASTNode, Optional[Dict[str, object]]]] = None
    undir_bound: Optional[Tuple[bool, "pl.Series"]] = None
    undir_single_bound_roles = False
    bound_role_ids: Optional["pl.Series"] = None
    from_frame: Optional[DataFrameT] = None
    to_frame: Optional[DataFrameT] = None
    crowded = False
    open_enabled = _open_endpoint_column(None, gf._nodes, gf._nodes, scol, dcol) is not None

    if open_enabled and not from_has and not to_has and e1.edge_match and edges.height * OPEN_ENDPOINT_MIN_EDGES_PER_MATCH <= raw_edge_rows:
        open_reason = "selective edge match"
        check_cols = (scol, dcol) if scol != dcol else (scol,)
    elif e1.direction == "undirected":
        if open_enabled and from_has != to_has:
            bound_is_from = from_has
            bound_frame = _apply_node_filters(
                gf._nodes, n_from if bound_is_from else n_to,
                e1.source_node_match if bound_is_from else e1.destination_node_match,
            )
            bound_ids = _node_ids(bound_frame)
            if _sample_is_crowded(edges.get_column(scol), bound_ids) or _sample_is_crowded(edges.get_column(dcol), bound_ids):
                crowded = True
            else:
                fwd_m = is_in_ids(pl.col(scol), bound_ids)
                rev_m = is_in_ids(pl.col(dcol), bound_ids)
                matched = edges.select((fwd_m | rev_m).alias("matched")).to_series()
                if int(matched.sum()) * OPEN_ENDPOINT_MIN_EDGES_PER_MATCH > edges.height:
                    crowded = True
                else:
                    edges = edges.filter(matched)
                    open_reason = "one unfiltered endpoint (undirected)"
                    check_cols = (scol, dcol) if scol != dcol else (scol,)
                    undir_bound = (bound_is_from, bound_ids)
        if open_reason is None:
            from_frame = _apply_node_filters(gf._nodes, n_from, e1.source_node_match) if from_has else gf._nodes
            to_frame = _apply_node_filters(gf._nodes, n_to, e1.destination_node_match) if to_has else gf._nodes
            from_ids = _node_ids(from_frame)
            to_ids = from_ids if from_frame is to_frame else _node_ids(to_frame)
            forward_match = is_in_ids(pl.col(scol), from_ids) & is_in_ids(pl.col(dcol), to_ids)
            if from_frame is to_frame:
                edges = edges.filter(forward_match)
            else:
                reverse_match = is_in_ids(pl.col(dcol), from_ids) & is_in_ids(pl.col(scol), to_ids)
                if e1.direction == "undirected" and from_has != to_has and needs_roles:
                    undir_single_bound_roles = True
                    bound_role_ids = from_ids if from_has else to_ids
                role_pairs = edges.select([scol, dcol] if scol != dcol else [scol]) if needs_roles and not undir_single_bound_roles else None
                masks = edges.select([forward_match.alias("__forward__"), reverse_match.alias("__reverse__")])
                forward_mask = masks.get_column("__forward__")
                reverse_mask = masks.get_column("__reverse__")
                if role_pairs is not None:
                    oriented_pairs = (role_pairs.filter(forward_mask), role_pairs.filter(reverse_mask))
                if undir_single_bound_roles:
                    pre_filter_endpoints = (edges.get_column(scol), edges.get_column(dcol))
                edges = edges.filter(forward_mask | reverse_mask)
    else:
        from_col, to_col = (dcol, scol) if e1.direction == "reverse" else (scol, dcol)
        if from_has != to_has:
            bound_col = from_col if from_has else to_col
            open_col = to_col if from_has else from_col
            bound_frame = _apply_node_filters(
                gf._nodes, n_from if from_has else n_to,
                e1.source_node_match if from_has else e1.destination_node_match,
            )
            bound_ids = _node_ids(bound_frame)
            if not open_enabled:
                edges = edges.filter(is_in_ids(pl.col(bound_col), bound_ids) & is_in_ids(pl.col(open_col), _node_ids(gf._nodes)))
            elif _sample_is_crowded(edges.get_column(bound_col), bound_ids):
                edges = edges.filter(is_in_ids(pl.col(bound_col), bound_ids) & is_in_ids(pl.col(open_col), _node_ids(gf._nodes)))
                crowded = True
            else:
                matched = edges.select(is_in_ids(pl.col(bound_col), bound_ids).alias("matched")).to_series()
                if int(matched.sum()) * OPEN_ENDPOINT_MIN_EDGES_PER_MATCH > edges.height:
                    edges = edges.filter(pl.lit(matched) & is_in_ids(pl.col(open_col), _node_ids(gf._nodes)))
                    crowded = True
                else:
                    edges = edges.filter(matched)
                    open_reason = "one unfiltered endpoint"
                    check_cols = (open_col,)
        elif from_has and to_has:
            # Try filtering edges on a selective side first so broad destination/source labels run only on matched nodes.
            if open_enabled:
                for side_col, other_col, side_op, side_extra, other_op, other_extra, is_from_side in (
                    (from_col, to_col, n_from, e1.source_node_match, n_to, e1.destination_node_match, True),
                    (to_col, from_col, n_to, e1.destination_node_match, n_from, e1.source_node_match, False),
                ):
                    cand_frame = _apply_node_filters(gf._nodes, side_op, side_extra)
                    if is_from_side:
                        from_frame = cand_frame
                    else:
                        to_frame = cand_frame
                    cand_ids = _node_ids(cand_frame)
                    if _sample_is_crowded(edges.get_column(side_col), cand_ids):
                        crowded = True
                        continue
                    matched = edges.select(is_in_ids(pl.col(side_col), cand_ids).alias("matched")).to_series()
                    if int(matched.sum()) * OPEN_ENDPOINT_MIN_EDGES_PER_MATCH > edges.height:
                        crowded = True
                        continue
                    edges = edges.filter(matched)
                    open_reason = "deferred opposite endpoint filter"
                    deferred_other = (other_col, other_op, other_extra)
                    break
            if open_reason is None:
                if from_frame is None:
                    from_frame = _apply_node_filters(gf._nodes, n_from, e1.source_node_match)
                if to_frame is None:
                    to_frame = _apply_node_filters(gf._nodes, n_to, e1.destination_node_match)
                edges = edges.filter(is_in_ids(pl.col(from_col), _node_ids(from_frame)) & is_in_ids(pl.col(to_col), _node_ids(to_frame)))
        else:
            all_ids = _node_ids(gf._nodes)
            edges = edges.filter(is_in_ids(pl.col(from_col), all_ids) & is_in_ids(pl.col(to_col), all_ids))

    record_fast_path_decision(
        path="hop_open_endpoint",
        served=open_reason is not None,
        reason=(open_reason if open_reason is not None
                else "too many matched edges" if crowded else "both endpoint sets needed"),
        engine="polars",
    )
    if record_unused_index:
        record_unused_adjacency(g, e1.direction, Engine.POLARS)

    if undir_single_bound_roles or (
        e1.direction == "undirected" and from_has != to_has and open_reason is None and not needs_roles
    ):
        row_col = generate_safe_column_name("gfql_row", gf._nodes, prefix="__gfql_", suffix="__")
        indexed_nodes = gf._nodes.with_row_index(row_col)
        all_endpoints = pl.concat([
            edges.select(pl.col(scol).alias(ncol)), edges.select(pl.col(dcol).alias(ncol)),
        ])
        raw_nodes = (
            indexed_nodes.join(all_endpoints, on=ncol, how="semi")
            .sort(row_col)
            .drop(row_col)
        )
        endpoints = None
    else:
        endpoints = endpoint_ids(edges, scol, dcol, ncol).get_column(ncol).drop_nulls().unique()
        raw_nodes = gf._nodes.filter(is_in_ids(pl.col(ncol), endpoints))
    if deferred_other is not None:
        other_col, other_op, other_extra = deferred_other
        valid_other_ids = _node_ids(_apply_node_filters(raw_nodes, other_op, other_extra))
        present = edges.filter(is_in_ids(pl.col(other_col), valid_other_ids))
        if present.height != edges.height:
            edges = present
            endpoints = endpoint_ids(edges, scol, dcol, ncol).get_column(ncol).drop_nulls().unique()
            raw_nodes = raw_nodes.filter(is_in_ids(pl.col(ncol), endpoints))
    elif check_cols:
        node_id_col = raw_nodes.get_column(ncol)
        keep_expr = is_in_ids(pl.col(check_cols[0]), node_id_col)
        for c in check_cols[1:]:
            keep_expr = keep_expr & is_in_ids(pl.col(c), node_id_col)
        present = edges.filter(keep_expr)
        if present.height != edges.height:  # dangling endpoints: drop their edges, then their other ends
            edges = present
            endpoints = endpoint_ids(edges, scol, dcol, ncol).get_column(ncol).drop_nulls().unique()
            raw_nodes = raw_nodes.filter(is_in_ids(pl.col(ncol), endpoints))
    nodes = raw_nodes.unique(subset=[ncol], maintain_order=True)
    if undir_bound is not None and needs_roles:
        bound_is_from, bound_ids = undir_bound
        pairs = edges.select([scol, dcol] if scol != dcol else [scol])
        f_col, r_col = (scol, dcol) if bound_is_from else (dcol, scol)
        oriented_pairs = (pairs.filter(is_in_ids(pl.col(f_col), bound_ids)), pairs.filter(is_in_ids(pl.col(r_col), bound_ids)))
    if needs_roles:
        stale_aliases = [a for a in (n0._name, n2._name) if a is not None and a != ncol and a in nodes.columns]
        if stale_aliases:
            nodes = nodes.drop(stale_aliases)
        if undir_single_bound_roles:
            assert bound_role_ids is not None
            bound_alias = n0._name if from_has else n2._name
            far_alias = n2._name if from_has else n0._name
            far_members: Optional["pl.Series"] = None
            if far_alias is not None and far_alias != ncol:
                pre_src, pre_dst = pre_filter_endpoints
                if from_has:
                    far_values = pl.concat([pre_dst.filter(forward_mask), pre_src.filter(reverse_mask)])
                else:
                    far_values = pl.concat([pre_src.filter(forward_mask), pre_dst.filter(reverse_mask)])
                far_keys = nodes.select(ncol).join(pl.DataFrame({ncol: far_values}), on=ncol, how="semi")
                far_members = far_keys.get_column(ncol)
            for alias in (n0._name, n2._name):
                if alias is None or alias == ncol:
                    continue
                if alias == bound_alias:
                    role_ids = bound_role_ids
                else:
                    assert far_members is not None
                    role_ids = far_members
                nodes = nodes.with_columns(is_in_ids(pl.col(ncol), role_ids).alias(alias))
        else:
            for alias, col, opposite in ((n0._name, scol, dcol), (n2._name, dcol, scol)):
                if alias is None or alias == ncol:
                    continue
                if e1.direction != "undirected":
                    role_ids = edges.get_column(opposite if e1.direction == "reverse" else col).unique()
                elif oriented_pairs is None:
                    assert endpoints is not None
                    role_ids = endpoints
                else:
                    forward_edges, reverse_edges = oriented_pairs
                    role_ids = pl.concat([
                        forward_edges.get_column(col), reverse_edges.get_column(opposite),
                    ]).unique()
                nodes = nodes.with_columns(is_in_ids(pl.col(ncol), role_ids).alias(alias))
    if e1._name is not None:
        if e1._name in edges.columns:
            if shadow_restore_wanted():
                restore_alias = shadow_restore_column(e1._name)
                edges = edges.drop([c for c in (restore_alias,) if c in edges.columns]).rename({e1._name: restore_alias})
            else:
                edges = edges.drop([e1._name])
        edges = edges.with_columns(pl.lit(True).alias(e1._name))
    return gf.nodes(nodes, ncol).edges(_restore_edge_dtypes(edges, scol, dcol, restore), scol, dcol)


def _seeded_typed_return_dst_polars(
    g: Plottable, n0: ASTNode, n2: ASTNode, e1: ASTEdge,
    src: str, dst: str, node: str, direction: Direction,
    preserve_input_order: bool = False,
    index_ctx: Optional[Tuple["NodeIdIndex", "AdjacencyIndex", ArrayNamespace, "Engine"]] = None,
    *, record_property_decision: bool = True,
) -> Optional[SeededReturn]:
    """Polars analog of _seeded_typed_return_dst_pandas_cudf: same seed-first
    reduction (seed out-edges -> typed-edge filter -> destination nodes) expressed
    with native Polars filters. Returns ``(dst_node_rows, edges)`` (polars frames) or None to fall back
    to the full lazy pipeline. Value-identical node set to the full path for the
    covered shape (scalar or integral-membership seed, scalar residuals, directed,
    single hop); row order may differ."""
    import polars as pl
    from graphistry.compute.gfql.lazy.engine.polars.predicates import filter_by_dict_polars
    if direction == "undirected":
        return None
    nodes_df, edges_df = g._nodes, g._edges
    # eager polars frames only; mixed-engine node/edge frames take the full path
    if not isinstance(nodes_df, pl.DataFrame) or not isinstance(edges_df, pl.DataFrame):
        return None
    from graphistry.compute.gfql.lazy.engine.polars.chain import _string_vs_nonstring_endpoints
    if _string_vs_nonstring_endpoints(g):
        return None  # is_in cannot cross string/non-string ids: the chain raises the typed E302 (#2367)

    n0f = _seeded_seed_filters(n0.filter_dict, nodes_df, node)
    n2f = _seeded_scalar_filters(n2.filter_dict, nodes_df)
    ef = _seeded_scalar_filters(e1.edge_match, edges_df)
    if n0f is None or n2f is None or ef is None or not n0f:
        return None
    from_col, to_col = (src, dst) if direction == "forward" else (dst, src)

    # membership sets are drop_nulls()'d (null ids never link)
    ctx = index_ctx if index_ctx is not None else _resident_seed_indexes(
        g, nodes_df, edges_df, node, src, dst, direction)
    nid_ctx = (ctx[0], ctx[2], ctx[3]) if ctx is not None else _resident_node_id_index(g, nodes_df, node)
    seed_nodes, how = _seed_node_rows(
        g, nodes_df, n0f, node, nid_ctx, n0.filter_dict, record_property_decision=record_property_decision,
    )
    edges = dstn = None
    kernel_admits = False
    if ctx is not None:
        nid, adj, xp, idx_engine = ctx
        edges = _index_edge_rows(
            adj, seed_nodes.get_column(node), xp, idx_engine, edges_df,
            preserve_input_order=preserve_input_order)
        kernel_admits = _indexed_kernel_admits(
            seed_nodes, edges, n0f, node, how, ctx, len(nodes_df), len(edges_df))
        if edges is not None:
            edges = filter_by_dict_polars(edges, e1.edge_match)
            dstn = _index_node_rows(nid, edges.get_column(to_col), xp, idx_engine, nodes_df)
    if dstn is None:
        from_ids = seed_nodes.get_column(node).drop_nulls()
        if from_ids.len() == 0:
            return nodes_df.clear(), edges_df.clear(), seed_nodes, kernel_admits
        from graphistry.Engine import Engine
        from graphistry.compute.gfql.index.property_lookup import property_candidate_frame
        candidates = property_candidate_frame(g, "edges", edges_df, e1.edge_match, Engine.POLARS)
        # _execute_seeded_typed_hop_fast_path calls this helper outside the chain dtype guard.
        edges = candidates.filter(is_in_ids(pl.col(from_col), from_ids, candidates.schema[from_col]))
        edges = filter_by_dict_polars(edges, e1.edge_match)
        dst_ids = edges.get_column(to_col).drop_nulls().unique()
        # _execute_seeded_typed_hop_fast_path can pass endpoint IDs with another node dtype.
        dstn = nodes_df.filter(is_in_ids(pl.col(node), dst_ids, nodes_df.schema[node]))
    if edges is None or dstn is None:  # pragma: no cover - both branches above assign
        raise RuntimeError("seeded hop must produce edge and destination rows")
    if direction == "forward":
        from graphistry.compute.gfql.row.pipeline import RowPipelineMixin
        label_col = RowPipelineMixin._gfql_has_edge_destination_label_col(e1, dstn.columns)
        if label_col is not None and not RowPipelineMixin._gfql_node_filter_has_label(n2.filter_dict):
            dstn = dstn.filter(
                ~pl.col(node).is_duplicated().any()
                | pl.col(label_col).fill_null(False).cast(pl.Boolean)
            )
    dstn = filter_by_dict_polars(dstn, n2.filter_dict)
    # A sole destination was selected from the sole surviving edge.
    if not (edges.height == 1 and dstn.height == 1):
        keep_ids = dstn.get_column(node).drop_nulls()
        # _execute_seeded_typed_hop_fast_path may also compare node IDs to endpoints here.
        edges = edges.filter(is_in_ids(pl.col(to_col), keep_ids, edges.schema[to_col]))
    if dstn.height > 1:
        dstn = dstn.unique(subset=[node], maintain_order=True)
    return dstn, edges, seed_nodes, kernel_admits



def _try_seeded_chain_polars(g: Plottable, ops: Sequence[ASTObject]) -> Optional[Plottable]:
    """Serve a native directed scalar or integral-membership hop through resident indexes, preserving
    Polars table order and aliases; declines (None) without valid resident indexes."""
    import polars as pl
    from graphistry.compute.gfql.index.api import _record_indexed_traversal
    if not polars_seeded_lane_admits(ops):
        return None
    n0, e1, n2 = _admitted_single_hop(ops)
    if not n0.filter_dict:  # pragma: no cover - the seeded lane admits filtered seeds only
        raise ValueError("seeded lane requires a filtered seed node")
    nodes, edges = g._nodes, g._edges
    node, src, dst = g._node, g._source, g._destination
    if (not isinstance(nodes, pl.DataFrame) or not isinstance(edges, pl.DataFrame)
            or node is None or src is None or dst is None):
        return None
    if nodes.schema[node] != edges.schema[src] or nodes.schema[node] != edges.schema[dst]:
        return None
    aliases = [op._name for op in ops if op._name is not None]
    if len(aliases) != len(set(aliases)):
        return None
    if any(name in nodes.columns for name in (n0._name, n2._name) if name is not None):
        return None
    if e1._name is not None and e1._name in edges.columns:
        return None
    ctx = _resident_seed_indexes(g, nodes, edges, node, src, dst, e1.direction)
    if ctx is None:
        return None
    reduced = _seeded_typed_return_dst_polars(
        g, n0, n2, e1, src, dst, node, e1.direction, preserve_input_order=True, index_ctx=ctx, record_property_decision=False)
    if reduced is None:
        return None
    _, kept_edges, _, _ = reduced
    if not isinstance(kept_edges, pl.DataFrame):
        return None
    endpoint_ids = pl.concat([kept_edges.get_column(src), kept_edges.get_column(dst)])
    # The index lookup deduplicates IDs; drop nulls before any scan fallback.
    if endpoint_ids.null_count():
        endpoint_ids = endpoint_ids.drop_nulls().unique()
    nid_ctx = _resident_node_id_index(g, nodes, node)
    result_nodes = None
    if nid_ctx is not None:
        nid, xp, engine = nid_ctx
        result_nodes = _index_node_rows(nid, endpoint_ids, xp, engine, nodes, preserve_input_order=True)
    if result_nodes is None:
        result_nodes = nodes.filter(is_in_ids(pl.col(node), endpoint_ids))
        if result_nodes.get_column(node).n_unique() != result_nodes.height:
            return None
    if not isinstance(result_nodes, pl.DataFrame):
        return None
    from_col, to_col = (src, dst) if e1.direction == "forward" else (dst, src)
    flags = [
        is_in_ids(pl.col(node), kept_edges.get_column(endpoint)).fill_null(False).alias(name)
        for name, endpoint in ((n0._name, from_col), (n2._name, to_col)) if name is not None
    ]
    if flags:
        if kept_edges.height == 1 and result_nodes.get_column(node).null_count() == 0:
            result_nodes = result_nodes.clone()
            for name, endpoint in ((n0._name, from_col), (n2._name, to_col)):
                if name is not None:
                    matches = result_nodes.get_column(node) == kept_edges.get_column(endpoint).item(0)
                    result_nodes.insert_column(result_nodes.width, matches.alias(name))
        else:
            result_nodes = result_nodes.with_columns(flags)
    if e1._name is not None:
        kept_edges = kept_edges.clone()
        kept_edges.insert_column(kept_edges.width, pl.Series(e1._name, [True]).new_from_index(0, kept_edges.height))
    _record_indexed_traversal(
        seam="native_seeded_hop", engine=ctx[3], served=True, reason="served", hop_count=1,
        public_seed_scan=node not in n0.filter_dict, hop_details=[{"hop": 1}])
    return g.nodes(result_nodes).edges(kept_edges)
