"""The polars chain specializations: the plain single-hop branches (resident-index consult and
the skip-combine pass), the seeded lane and the seeded typed RETURN-destination reduction. Each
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


def _single_node_polars(g: Plottable, ops: Sequence[ASTObject], start_nodes: Optional[DataFrameT] = None) -> Optional[Plottable]:
    """Select node rows, intersect start nodes, and attach the node alias marker."""
    import polars as pl
    from graphistry.Engine import Engine, EngineAbstract, df_to_engine
    from graphistry.compute.chain_specializations.hotpaths import _single_node_rows_via_index_or_filter
    from graphistry.compute.gfql.lazy.engine.polars.chain import _align_seed_dtype, _bound_edge_endpoints, _exec
    op0 = ops[0]
    assert isinstance(op0, ASTNode)
    g0 = ensure_nodes_polars(g)
    nc = g0._node
    assert nc is not None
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
    n0, e1, n2 = ops
    assert isinstance(n0, ASTNode) and isinstance(e1, ASTEdge) and isinstance(n2, ASTNode)  # the predicate admitted this shape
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


def _plain_single_hop_polars(g: Plottable, ops: Sequence[ASTObject]) -> Plottable:
    """Serve the plain single hop as one endpoint-filter pass, skipping forward/backward/combine."""
    import polars as pl
    from graphistry.compute.gfql.lazy.engine.polars.chain import _align_edge_endpoints, _restore_edge_dtypes
    n0, e1, n2 = ops
    assert isinstance(n0, ASTNode) and isinstance(e1, ASTEdge) and isinstance(n2, ASTNode)  # the predicate admitted this shape
    node_table_bound = g._nodes is not None
    gf = ensure_nodes_polars(g)
    ncol, scol, dcol = gf._node, gf._source, gf._destination
    assert ncol is not None and scol is not None and dcol is not None
    gf, restore = _align_edge_endpoints(gf, ncol, scol, dcol)
    edges = drop_null_endpoint_edges(gf._edges, scol, dcol)
    n_from, n_to = (n0, n2) if e1.direction != "reverse" else (n2, n0)
    all_ids = gf._nodes.select(pl.col(ncol))

    def _filter_ids(node_op: ASTNode) -> "Optional[PolarsFrame]":
        if not node_op.filter_dict:
            return None
        return filter_by_dict_polars(gf._nodes, node_op.filter_dict).select(pl.col(ncol))

    filter_sides = ((scol, _filter_ids(n_from)), (dcol, _filter_ids(n_to)))
    for endpoint_col, filter_ids in filter_sides:
        if filter_ids is not None:
            edges = edges.join(filter_ids, left_on=endpoint_col, right_on=ncol, how="semi")
    # A filtered side drew its ids FROM the node table; a synthesized one is vacuously closed.
    sides_not_closed_by_a_filter = (
        [col for col, filter_ids in filter_sides if filter_ids is None]
        if node_table_bound else [])
    endpoints = endpoint_ids(edges, scol, dcol, ncol)
    if sides_not_closed_by_a_filter:
        from graphistry.compute.gfql.lazy import collect_all
        unresolvable, nodes = collect_all([
            endpoints.lazy().join(all_ids.lazy(), on=ncol, how="anti").select(pl.len()),
            gf._nodes.lazy().join(endpoints.lazy(), on=ncol, how="semi"),
        ])
        if unresolvable.item() > 0:
            for endpoint_col in sides_not_closed_by_a_filter:
                edges = edges.join(all_ids, left_on=endpoint_col, right_on=ncol, how="semi")
            nodes = gf._nodes.join(
                endpoint_ids(edges, scol, dcol, ncol), on=ncol, how="semi")
    else:
        nodes = gf._nodes.join(endpoints, on=ncol, how="semi")
    nodes = nodes.unique(subset=[ncol], maintain_order=True)  # one row per node id, as the full chain and pandas collapse duplicate node rows
    return gf.nodes(nodes, ncol).edges(_restore_edge_dtypes(edges, scol, dcol, restore), scol, dcol)


def _undirected_seeded_single_hop_polars(g: Plottable, ops: Sequence[ASTObject]) -> Optional[Plottable]:
    """Serve a named, filtered undirected one-hop chain with one direct Polars edge scan.

    The admitted shape has a filtered first node, an unfiltered final node, and no edge or
    endpoint predicates. Its result is the input edge rows touching a matching node on either
    endpoint, with node rows and aliases derived from those surviving edges. Lazy frames decline
    here so the existing chain remains the fallback for uneager inputs.
    """
    import polars as pl
    from graphistry.compute.gfql.lazy.engine.polars.chain import _align_edge_endpoints, _restore_edge_dtypes

    n0, e1, n2 = ops
    assert isinstance(n0, ASTNode) and isinstance(e1, ASTEdge) and isinstance(n2, ASTNode)
    gf = ensure_nodes_polars(g)
    nodes_df, edges_df = gf._nodes, gf._edges
    ncol, scol, dcol = gf._node, gf._source, gf._destination
    if nodes_df is None or edges_df is None or ncol is None or scol is None or dcol is None:
        return None
    if not isinstance(nodes_df, pl.DataFrame) or not isinstance(edges_df, pl.DataFrame):
        return None
    if n0._name is None or n2._name is None or e1._name is None:
        return None
    if n0._name == ncol or n2._name == ncol or n0._name == n2._name:
        return None
    if e1._name in (scol, dcol, gf._edge):
        return None
    if n0._name in nodes_df.columns or n2._name in nodes_df.columns or e1._name in edges_df.columns:
        return None

    gf, restore = _align_edge_endpoints(gf, ncol, scol, dcol)
    nodes_df, edges_df = gf._nodes, gf._edges
    assert isinstance(nodes_df, pl.DataFrame) and isinstance(edges_df, pl.DataFrame)
    seed_ids = filter_by_dict_polars(nodes_df, n0.filter_dict).get_column(ncol).drop_nulls().unique()
    node_ids = nodes_df.get_column(ncol).drop_nulls().unique()

    # Restrict to seed-touching edges before checking closure against the full node table.
    edges = drop_null_endpoint_edges(edges_df, scol, dcol)
    src_is_seed = is_in_ids(pl.col(scol), seed_ids)
    dst_is_seed = is_in_ids(pl.col(dcol), seed_ids)
    edges = edges.filter(src_is_seed | dst_is_seed)
    edges = edges.filter(is_in_ids(pl.col(scol), node_ids) & is_in_ids(pl.col(dcol), node_ids))
    if e1._name in edges.columns:
        edges = edges.drop(e1._name)
    edges = edges.with_columns(pl.lit(True).alias(e1._name))

    endpoints = endpoint_ids(edges, scol, dcol, ncol).get_column(ncol).drop_nulls().unique()
    connected_seeds = seed_ids.filter(seed_ids.is_in(id_set(endpoints)))
    reached_ids = pl.concat([
        edges.filter(src_is_seed).select(pl.col(dcol).alias(ncol)),
        edges.filter(dst_is_seed).select(pl.col(scol).alias(ncol)),
    ]).get_column(ncol).drop_nulls().unique()
    out_nodes = nodes_df.filter(is_in_ids(pl.col(ncol), endpoints)).unique(subset=[ncol], maintain_order=True)
    for alias in (n0._name, n2._name):
        if alias in out_nodes.columns:
            out_nodes = out_nodes.drop(alias)
    out_nodes = out_nodes.with_columns([
        is_in_ids(pl.col(ncol), connected_seeds).alias(n0._name),
        is_in_ids(pl.col(ncol), reached_ids).alias(n2._name),
    ])
    return gf.nodes(out_nodes, ncol).edges(_restore_edge_dtypes(edges, scol, dcol, restore), scol, dcol)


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
    assert edges is not None and dstn is not None  # both branches above assign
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
    n0, e1, n2 = ops
    assert isinstance(n0, ASTNode) and isinstance(e1, ASTEdge) and isinstance(n2, ASTNode) and n0.filter_dict  # the predicate admitted this shape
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
