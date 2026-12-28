"""The pandas/cuDF chain specializations: the single-node lane, the seeded typed single hop
and the seeded typed RETURN-destination reduction. Each lane sits next to its admission
predicate (``admission.py``); ``chain.py`` only dispatches."""
# ruff: noqa: E501

from typing import Dict, List, Optional, Sequence, Tuple, TYPE_CHECKING, cast

from graphistry.Engine import Engine, EngineAbstract, df_concat, resolve_engine
from graphistry.Plottable import Plottable
from graphistry.compute.endpoint_utils import endpoint_isin, endpoint_membership_domain
from graphistry.compute.ast import ASTObject, ASTNode, ASTEdge, Direction
from graphistry.compute.chain_fast_paths import (
    _ids_to_key_array, _index_edge_rows, _index_node_rows, _record_native_seed_lane,
    _resident_node_id_index, _resident_seed_indexes, _seed_node_rows, _seeded_scalar_filters, _seeded_seed_filters,
    _tag_fast_path_aliases, SeededReturn,
)
from graphistry.compute.predicates.is_in import integer_column_isin_options
from graphistry.compute.typing import ArrayLike, ArrayNamespace, DataFrameT, ScalarFilterDict, SeriesT
from .admission import _indexed_kernel_admits, native_fast_path_admits

if TYPE_CHECKING:
    from graphistry.compute.gfql.index.registry import AdjacencyIndex, NodeIdIndex


def _single_node_rows_via_index_or_filter(
    g: Plottable, n0: ASTNode, engine_abs: "EngineAbstract",
) -> DataFrameT:
    """Resolve a single node op through a resident index or the canonical filter."""
    from graphistry.compute.filter_by_dict import filter_by_dict
    nodes_df = g._nodes
    assert nodes_df is not None
    if not n0.filter_dict:
        return nodes_df
    node = g._node
    n0f = _seeded_seed_filters(n0.filter_dict, nodes_df, node) if node is not None else None
    if node is not None and n0f:
        nid_ctx = _resident_node_id_index(g, nodes_df, node)
        rows, how = _seed_node_rows(g, nodes_df, n0f, node, nid_ctx, n0.filter_dict)
        served = how != "scan"
        _record_native_seed_lane(nodes_df, seam="native_seed_lookup",
                                 reason=how if served else "no_valid_resident_index",
                                 hop_count=0, public_seed_scan=node not in n0.filter_dict,
                                 served=served, seed_graph=g, seed_filter=n0.filter_dict)
        return rows
    from graphistry.compute.gfql.index.property_lookup import property_candidate_frame
    candidates = property_candidate_frame(g, "nodes", nodes_df, n0.filter_dict, resolve_engine(engine_abs, nodes_df))
    return filter_by_dict(candidates, n0.filter_dict, engine_abs)



def _seeded_typed_hop_pandas_cudf(
    g: Plottable, n0: ASTNode, n2: ASTNode, e1: ASTEdge,
    src: str, dst: str, node: str, direction: Direction,
) -> Optional[Plottable]:
    """Engine-generic (pandas + cuDF) fast path for a scalar-filtered
    seeded typed 1-hop. Value-identical to the general seeded branch for the covered
    shape (all node/edge filters are plain scalars, directed) — same rows, columns,
    and dtypes; row order and RangeIndex may differ — collapsing it into a
    few DataFrame filters so a seeded lookup lands sub-ms. Uses only the shared
    pandas/cuDF DataFrame API (no numpy array drops) so the same body runs on both
    engines. Returns None to fall back for anything it does not cover (predicates,
    undirected, missing columns) — the caller then runs the general branch."""
    from graphistry.compute.filter_by_dict import _pandas_eq_scalar
    if direction == "undirected":
        return None

    nodes_df, edges_df = g._nodes, g._edges
    if nodes_df is None or edges_df is None:
        return None
    n0f = _seeded_seed_filters(n0.filter_dict, nodes_df, node)
    n2f = _seeded_scalar_filters(n2.filter_dict, nodes_df)
    ef = _seeded_scalar_filters(e1.edge_match, edges_df)
    if n0f is None or n2f is None or ef is None:
        return None
    from_col, to_col = (src, dst) if direction == "forward" else (dst, src)

    # seed first; valid resident indexes serve the seed, frontier and gather positionally, any decline falls back to the scan body with identical results
    ctx = _resident_seed_indexes(g, nodes_df, edges_df, node, src, dst, direction) if n0f else None
    seed_nodes = edges = cand = None
    if ctx is not None:
        nid, adj, xp, idx_engine = ctx
        seed_nodes, _ = _seed_node_rows(g, nodes_df, n0f, node, (nid, xp, idx_engine), n0.filter_dict)
        edges = _index_edge_rows(adj, seed_nodes[node], xp, idx_engine, edges_df)
        if edges is not None:
            if ef:
                for k, v in ef.items():
                    edges = edges[_pandas_eq_scalar(edges[k], v)]
            if 'cudf' in str(type(edges).__module__):
                import cudf as _cd
                endpoint_ids = _cd.concat([edges[src], edges[dst]])
            else:
                import pandas as _pd
                endpoint_ids = _pd.concat([edges[src], edges[dst]])
            cand = _index_node_rows(nid, endpoint_ids, xp, idx_engine, nodes_df)
    served_via_index = cand is not None
    if cand is None:
        from graphistry.compute.gfql.index.property_lookup import property_candidate_frame
        candidates = property_candidate_frame(g, "edges", edges_df, e1.edge_match, resolve_engine(EngineAbstract.AUTO, edges_df))
        if n0f:
            seed_nodes = nodes_df
            for seed_col, seed_val in sorted(n0f.items(), key=lambda kv: 0 if kv[0] == node else 1):
                seed_nodes = seed_nodes[seed_nodes[seed_col].isin(integer_column_isin_options(seed_nodes[seed_col], list(seed_val)))] if isinstance(seed_val, tuple) else seed_nodes[_pandas_eq_scalar(seed_nodes[seed_col], seed_val)]
            edges = candidates[candidates[from_col].isin(seed_nodes[node].dropna())]
        else:
            edges = candidates
        if ef:  # typed edge (edge_match) — now on the reduced frontier
            for k, v in ef.items():
                edges = edges[_pandas_eq_scalar(edges[k], v)]

        # membership sets are dropna()'d: null ids never link, matching the full path's joins
        cand = nodes_df[
            nodes_df[node].isin(edges[src].dropna()) | nodes_df[node].isin(edges[dst].dropna())
        ].drop_duplicates(subset=[node])
    assert edges is not None and cand is not None  # both branches above assign
    if n0f:
        _record_native_seed_lane(nodes_df, seam="native_seeded_hop", reason="served" if served_via_index else "no_valid_resident_index",
                                 hop_count=1, public_seed_scan=node not in n0f, served=served_via_index)
    tail = _seeded_hop_tail_numeric(cand, edges, n2f, src, dst, to_col, node)
    if tail is not None:
        cand, edges = tail
        return g.nodes(cand).edges(edges)
    if n2f:  # destination-node filter (to-side)
        n2_cand = cand
        for k, v in n2f.items():
            n2_cand = n2_cand[_pandas_eq_scalar(n2_cand[k], v)]
        n2_ok = n2_cand[node]
    else:
        n2_ok = cand[node]
    to_vals = edges[to_col]
    keep = edges[src].isin(cand[node].dropna()) & edges[dst].isin(cand[node].dropna()) & to_vals.isin(n2_ok.dropna())
    edges = edges[keep]
    engine = resolve_engine(EngineAbstract.AUTO, edges)
    src_ids = endpoint_membership_domain(edges[src], engine)
    dst_ids = endpoint_membership_domain(edges[dst], engine)
    cand = cand[cand[node].isin(src_ids) | cand[node].isin(dst_ids)]
    return g.nodes(cand).edges(edges)


def _seeded_hop_tail_numeric(
    cand: DataFrameT, edges: DataFrameT, n2f: ScalarFilterDict, src: str, dst: str, to_col: str, node: str,
) -> Optional[Tuple[DataFrameT, DataFrameT]]:
    """Validate numeric endpoints using arrays native to the frame backend."""
    import pandas as pd
    from graphistry.Engine import resolve_engine
    from graphistry.compute.filter_by_dict import _pandas_eq_scalar
    from graphistry.compute.gfql.index.engine_arrays import array_namespace

    pandas_frames = isinstance(cand, pd.DataFrame) and isinstance(edges, pd.DataFrame)
    if pandas_frames:
        xp, _ = array_namespace(Engine.PANDAS)
        ids = cand[node].to_numpy()
        es, ed = edges[src].to_numpy(), edges[dst].to_numpy()
    else:
        if resolve_engine("auto", cand) != Engine.CUDF or resolve_engine("auto", edges) != Engine.CUDF:
            return None
        if any(column.null_count for column in (cand[node], edges[src], edges[dst])):
            return None
        if any(column.dtype.kind not in "iuf" for column in (cand[node], edges[src], edges[dst])):
            return None
        xp, _ = array_namespace(Engine.CUDF)
        ids = cand[node].values
        es, ed = edges[src].values, edges[dst].values
    if not all(a.dtype.kind in "iuf" and a.dtype == ids.dtype for a in (ids, es, ed)):
        return None
    n2_mask = xp.ones(len(cand), dtype=bool)
    for k, v in n2f.items():
        col = cand[k]
        if col.dtype.kind not in "iufb" and not isinstance(v, str):
            return None
        matches = _pandas_eq_scalar(col, v).fillna(False)
        n2_mask &= matches.to_numpy(dtype=bool) if pandas_frames else matches.values
    valid = ids[~xp.isnan(ids)] if ids.dtype.kind == "f" else ids
    n2_ok = ids[n2_mask]
    n2_ok = n2_ok[~xp.isnan(n2_ok)] if n2_ok.dtype.kind == "f" else n2_ok
    to_vals = es if to_col == src else ed
    keep = xp.isin(es, valid) & xp.isin(ed, valid) & xp.isin(to_vals, n2_ok)
    edges = edges[keep]
    kept = xp.concatenate([es[keep], ed[keep]])
    cand = cand[xp.isin(ids, kept)]
    return cand, edges


def _seeded_typed_return_dst_pandas_cudf(
    g: Plottable, n0: ASTNode, n2: ASTNode, e1: ASTEdge,
    src: str, dst: str, node: str, direction: Direction,
) -> Optional[SeededReturn]:
    """Cypher RETURN-alias fast path: like _seeded_typed_hop_pandas_cudf but
    returns ONLY the destination (RETURN-alias) node rows + surviving edges — no
    seed-node gather, no Plottable round-trip — so the seeded cypher projection
    lands sub-ms. Engine-generic (pandas + cuDF): only the shared DataFrame API,
    no numpy array drops. Returns ``(dst_node_rows, edges)`` or None to fall back."""
    from graphistry.compute.filter_by_dict import _pandas_eq_scalar
    if direction == "undirected":
        return None
    nodes_df, edges_df = g._nodes, g._edges
    if nodes_df is None or edges_df is None:
        return None
    n0f = _seeded_scalar_filters(n0.filter_dict, nodes_df)  # Cypher membership seeds stay with the bindings kernel (#2117)
    n2f = _seeded_scalar_filters(n2.filter_dict, nodes_df)
    ef = _seeded_scalar_filters(e1.edge_match, edges_df)
    if n0f is None or n2f is None or ef is None or not n0f:
        return None
    from_col, to_col = (src, dst) if direction == "forward" else (dst, src)
    # id filter first, then the object filters on the survivors; membership sets are dropna()'d so null ids never link
    ctx = _resident_seed_indexes(g, nodes_df, edges_df, node, src, dst, direction)
    nid_ctx = (ctx[0], ctx[2], ctx[3]) if ctx is not None else _resident_node_id_index(g, nodes_df, node)
    seed_nodes, how = _seed_node_rows(
        g, nodes_df, n0f, node, nid_ctx, n0.filter_dict, record_property_decision=True,
    )
    edges = dstn = None
    kernel_admits = False
    if ctx is not None:
        nid, adj, xp, idx_engine = ctx
        edges = _index_edge_rows(adj, seed_nodes[node], xp, idx_engine, edges_df)
        kernel_admits = _indexed_kernel_admits(
            seed_nodes, edges, n0f, node, how, ctx, len(nodes_df), len(edges_df))
        if edges is not None:
            if ef:
                for k, v in ef.items():
                    edges = edges[_pandas_eq_scalar(edges[k], v)]
            dstn = _index_node_rows(nid, edges[to_col], xp, idx_engine, nodes_df)
    if dstn is None:
        from graphistry.compute.gfql.index.property_lookup import property_candidate_frame
        candidates = property_candidate_frame(g, "edges", edges_df, e1.edge_match, resolve_engine(EngineAbstract.AUTO, edges_df))
        edges = candidates[candidates[from_col].isin(seed_nodes[node].dropna())]
        if ef:
            for k, v in ef.items():
                edges = edges[_pandas_eq_scalar(edges[k], v)]
        # destination nodes: real nodes that are to-endpoints of the surviving edges
        dstn = nodes_df[nodes_df[node].isin(edges[to_col].dropna())]
    assert edges is not None and dstn is not None  # both branches above assign
    if direction == "forward":
        from graphistry.compute.gfql.index.node_uniqueness import node_ids_have_duplicates
        from graphistry.compute.gfql.row.pipeline import RowPipelineMixin

        if (
            RowPipelineMixin._gfql_has_edge_destination_label_col(e1, dstn.columns) is not None
            and not RowPipelineMixin._gfql_node_filter_has_label(n2.filter_dict)
            and node_ids_have_duplicates(
                nodes_df, node, engine=resolve_engine(EngineAbstract.AUTO, nodes_df), base_graph=g,
            )
        ):
            dstn = RowPipelineMixin._gfql_disambiguate_has_edge_destination_nodes(
                dstn, node_id_col=node, edge_op=e1, next_node_op=n2,
            )
    if n2f:
        for k, v in n2f.items():
            dstn = dstn[_pandas_eq_scalar(dstn[k], v)]
    edges = edges[edges[to_col].isin(dstn[node].dropna())]
    dstn = dstn[dstn[node].isin(edges[to_col].dropna())].drop_duplicates(subset=[node])
    return dstn, edges, seed_nodes, kernel_admits



def _as_bool_mask(mask: SeriesT) -> SeriesT:
    return mask if mask.dtype == bool else mask.fillna(False).astype(bool)


def _filtered_undirected_hop_pandas_cudf(
    g: Plottable, n0: ASTNode, e1: ASTEdge, n2: ASTNode,
    src: str, dst: str, node: str,
    alias_n0: Optional[str], alias_e1: Optional[str], alias_n2: Optional[str],
    engine_concrete: Engine,
) -> Optional[Plottable]:
    """Shared pandas/cuDF filtered undirected single hop with far_ids-only n2 alias."""
    import pandas as pd
    from graphistry.compute.filter_by_dict import filter_by_dict
    from graphistry.compute.gfql.identifiers import shadow_restore_wanted
    from graphistry.compute.gfql.index.api import index_policy_may_serve
    if index_policy_may_serve(g):
        return None
    nodes_df, edges_df = g._nodes, g._edges
    if nodes_df is None or edges_df is None:
        return None
    if node not in nodes_df.columns or src not in edges_df.columns or dst not in edges_df.columns:
        return None
    if src == dst:
        return None
    edge_id = g._edge
    if edge_id is not None:
        if alias_e1 == edge_id or edge_id not in edges_df.columns or not edges_df[edge_id].is_unique:
            return None
    node_dtype = nodes_df[node].dtype
    src_dtype = edges_df[src].dtype
    dst_dtype = edges_df[dst].dtype
    if engine_concrete == Engine.CUDF:
        import cudf
        if not (
            isinstance(nodes_df.index, cudf.RangeIndex)
            and nodes_df.index.start == 0
            and nodes_df.index.step == 1
            and isinstance(edges_df.index, cudf.RangeIndex)
            and edges_df.index.start == 0
            and edges_df.index.step == 1
        ):
            return None
        unsupported_cudf = (cudf.ListDtype, cudf.StructDtype, cudf.CategoricalDtype)
        if (
            isinstance(node_dtype, unsupported_cudf)
            or isinstance(src_dtype, unsupported_cudf)
            or isinstance(dst_dtype, unsupported_cudf)
        ):
            return None
    else:
        if not (
            isinstance(nodes_df.index, pd.RangeIndex)
            and nodes_df.index.start == 0
            and nodes_df.index.step == 1
            and isinstance(edges_df.index, pd.RangeIndex)
            and edges_df.index.start == 0
            and edges_df.index.step == 1
        ):
            return None
        unsupported_pd = (pd.CategoricalDtype, pd.ArrowDtype)
        if (
            isinstance(node_dtype, unsupported_pd)
            or isinstance(src_dtype, unsupported_pd)
            or isinstance(dst_dtype, unsupported_pd)
        ):
            return None
    if node_dtype != src_dtype or node_dtype != dst_dtype:
        return None
    if pd.api.types.is_bool_dtype(node_dtype) or not (
        pd.api.types.is_integer_dtype(node_dtype)
        or pd.api.types.is_float_dtype(node_dtype)
        or pd.api.types.is_string_dtype(node_dtype)
        or pd.api.types.is_object_dtype(node_dtype)
    ):
        return None
    if engine_concrete == Engine.PANDAS and pd.api.types.is_object_dtype(node_dtype):
        if any(
            pd.api.types.infer_dtype(col, skipna=True) not in ("string", "empty")
            for col in (nodes_df[node], edges_df[src], edges_df[dst])
        ):
            return None
    if not nodes_df[node].is_unique:
        return None
    aliases = [a for a in (alias_n0, alias_e1, alias_n2) if a is not None]
    if len(aliases) != len(set(aliases)):
        return None
    if alias_n0 == node or alias_n2 == node or alias_e1 in (src, dst):
        return None
    if not n0.filter_dict or any(col not in nodes_df.columns for col in n0.filter_dict):
        return None

    engine_abs = EngineAbstract(engine_concrete.value)
    concat = df_concat(engine_concrete)
    base_node_cols = list(nodes_df.columns)
    base_edge_cols = list(edges_df.columns)
    existing_node_aliases = [a for a in (alias_n0, alias_n2) if a is not None and a in base_node_cols]
    new_node_aliases = [a for a in (alias_n0, alias_n2) if a is not None and a not in base_node_cols]
    existing_edge_aliases = [alias_e1] if (alias_e1 is not None and alias_e1 in base_edge_cols) else []
    new_edge_aliases = [alias_e1] if (alias_e1 is not None and alias_e1 not in base_edge_cols) else []
    if shadow_restore_wanted() and (existing_node_aliases or existing_edge_aliases):
        return None
    remaining_node_cols = [c for c in base_node_cols if c != node and c not in existing_node_aliases]
    ordered_node_cols = [node, *new_node_aliases, *remaining_node_cols, *existing_node_aliases]
    remaining_edge_cols = [c for c in base_edge_cols if c != edge_id and c not in existing_edge_aliases]
    ordered_edge_cols = (
        [edge_id, *new_edge_aliases, *remaining_edge_cols, *existing_edge_aliases]
        if edge_id is not None
        else [*new_edge_aliases, *remaining_edge_cols, *existing_edge_aliases]
    )

    def _empty_result() -> Plottable:
        empty_nodes = nodes_df.iloc[0:0]
        node_assign = {alias: _as_bool_mask(empty_nodes[node].notna()) for alias in (alias_n0, alias_n2) if alias is not None}
        out_nodes = (empty_nodes.assign(**node_assign) if node_assign else empty_nodes)[ordered_node_cols].reset_index(drop=True)
        empty_edges = edges_df.iloc[0:0]
        out_edges = (
            empty_edges.assign(**{alias_e1: _as_bool_mask(empty_edges[src].notna())}) if alias_e1 is not None else empty_edges
        )[ordered_edge_cols].reset_index(drop=True)
        return g.nodes(out_nodes).edges(out_edges)

    seed_nodes = filter_by_dict(nodes_df, n0.filter_dict, engine_abs)
    seed_vals = seed_nodes[node].dropna()
    node_ids = nodes_df[node].dropna()
    src_values, dst_values = edges_df[src], edges_df[dst]
    src_seed = _as_bool_mask(src_values.notna() & endpoint_isin(src_values, seed_vals, engine_concrete))
    dst_seed = _as_bool_mask(dst_values.notna() & endpoint_isin(dst_values, seed_vals, engine_concrete))
    src_in_nodes = _as_bool_mask(src_values.notna() & endpoint_isin(src_values, node_ids, engine_concrete))
    dst_in_nodes = _as_bool_mask(dst_values.notna() & endpoint_isin(dst_values, node_ids, engine_concrete))
    valid_edges = (src_seed | dst_seed) & src_in_nodes & dst_in_nodes
    if not bool(valid_edges.any()):
        return _empty_result()
    final_edges = edges_df[valid_edges]
    src_seed_f = src_seed[valid_edges]
    dst_seed_f = dst_seed[valid_edges]
    far_src = final_edges[dst][src_seed_f]
    far_dst = final_edges[src][dst_seed_f]
    seed_side_src = final_edges[src][src_seed_f]
    seed_side_dst = final_edges[dst][dst_seed_f]
    seed_side_on_nodes = _as_bool_mask(
        endpoint_isin(seed_nodes[node], seed_side_src, engine_concrete)
        | endpoint_isin(seed_nodes[node], seed_side_dst, engine_concrete)
    )
    seeds_in_edges = seed_nodes[seed_side_on_nodes]
    hop_nodes = nodes_df[_as_bool_mask(
        endpoint_isin(nodes_df[node], far_src, engine_concrete)
        | endpoint_isin(nodes_df[node], far_dst, engine_concrete)
    )]
    if len(seeds_in_edges) == 0:
        out_nodes = hop_nodes
    elif len(hop_nodes) == 0:
        out_nodes = seeds_in_edges
    else:
        hop_nodes = hop_nodes[~_as_bool_mask(endpoint_isin(hop_nodes[node], seeds_in_edges[node], engine_concrete))]
        out_nodes = concat([seeds_in_edges, hop_nodes], ignore_index=True)
    node_assign = {}
    if alias_n0 is not None:
        node_assign[alias_n0] = _as_bool_mask(
            endpoint_isin(out_nodes[node], seed_side_src, engine_concrete)
            | endpoint_isin(out_nodes[node], seed_side_dst, engine_concrete)
        )
    if alias_n2 is not None:
        node_assign[alias_n2] = _as_bool_mask(
            endpoint_isin(out_nodes[node], far_src, engine_concrete)
            | endpoint_isin(out_nodes[node], far_dst, engine_concrete)
        )
    out_nodes = (out_nodes.assign(**node_assign) if node_assign else out_nodes)[ordered_node_cols].reset_index(drop=True)
    out_edges = (
        final_edges.assign(**{alias_e1: _as_bool_mask(final_edges[src].notna())}) if alias_e1 is not None else final_edges
    )[ordered_edge_cols].reset_index(drop=True)
    return g.nodes(out_nodes).edges(out_edges)


def _try_chain_fast_path(
    g_in: Plottable,
    ops: List[ASTObject],
    engine_concrete: Engine,
    start_nodes: Optional[DataFrameT] = None,
) -> Optional[Plottable]:
    """Degenerate-shape fast path (pandas/cuDF): node-only ``MATCH (n)`` or a plain
    single-hop ``MATCH (a)-[e]->(b)`` skip the forward/backward/combine BFS machinery.
    Returns the result Plottable, or ``None`` to fall through to the full path.

    Same node/edge sets + VALUES as the full machinery (trackA_golden + hop/chain
    suites); the 1-hop additionally preserves int node dtypes (the full path upcasts
    int→float via merge — the merge is the artifact, int is the Cypher-conformant type).
    Gated to unqueried nodes + a plain single-hop edge; NAMED ops are served (the alias
    flags are reconstructed by `_tag_fast_path_aliases`, or by `_filtered_undirected_hop_pandas_cudf`
    for pandas/cuDF source-filtered undirected 1-hop chains) unless the same alias is reused.
    Seeded chains (``start_nodes``) and polars/dask/spark fall through (own fast path / lazy semantics)."""
    from graphistry.compute.filter_by_dict import filter_by_dict

    shape = native_fast_path_admits(ops, engine_concrete, start_nodes)
    if shape is None:
        return None
    engine_abs = EngineAbstract(engine_concrete.value)

    def _materialize_fast_path_graph() -> Plottable:
        from graphistry.compute.ComputeMixin import _coerce_input_formats  # lazy — avoids circular import
        g = g_in.materialize_nodes(engine=EngineAbstract(engine_concrete.value))
        return _coerce_input_formats(g, engine_concrete)

    if shape == "single-node":
        n0 = ops[0]
        assert isinstance(n0, ASTNode)  # the predicate admitted this shape
        g = _materialize_fast_path_graph()
        if g._nodes is None:
            return None
        nodes = _single_node_rows_via_index_or_filter(g, n0, engine_abs)
        if n0._name is not None:
            alias_was_column = n0._name in nodes.columns
            if alias_was_column:
                nodes = nodes.drop(columns=[n0._name])
            nodes = nodes.assign(**{n0._name: True})
            other_columns = [c for c in nodes.columns if c != n0._name]
            if g._node in other_columns:
                other_columns = [g._node, *[c for c in other_columns if c != g._node]]
            if alias_was_column:
                nodes = nodes[[*other_columns, n0._name]]
            else:
                nodes = nodes[[*other_columns[:1], n0._name, *other_columns[1:]]]
            nodes = nodes.reset_index(drop=True)
        edges = g._edges.iloc[0:0] if g._edges is not None else None
        return g.nodes(nodes).edges(edges) if edges is not None else g.nodes(nodes)

    n0, e1, n2 = ops
    assert isinstance(n0, ASTNode) and isinstance(e1, ASTEdge) and isinstance(n2, ASTNode)  # the predicate admitted this shape
    alias_n0, alias_e1, alias_n2 = n0._name, e1._name, n2._name
    direction = e1.direction
    unconstrained = not n0.filter_dict and not n2.filter_dict
    g = _materialize_fast_path_graph()
    if g._nodes is None or g._edges is None:
        return None
    src, dst, node = g._source, g._destination, g._node
    if src is None or dst is None or node is None:
        return None  # no edge/node bindings -> can't fast-path; full path handles it
    if alias_n0 == node or alias_n2 == node:
        return None  # a node alias equal to the node-id binding: the full path raises, never serve
    if alias_e1 is not None and direction in ("forward", "reverse") \
            and alias_e1 == (src if direction == "forward" else dst):
        return None  # an edge alias equal to the from-side binding: lanes disagree on the node set
    if shape == "undirected-one-hop":
        return _filtered_undirected_hop_pandas_cudf(
            g, n0, e1, n2, src, dst, node, alias_n0, alias_e1, alias_n2, engine_concrete)
    concat = df_concat(engine_concrete)
    if unconstrained:
        node_ids = g._nodes[node].dropna()  # validate both endpoints; NaN ids never match
        from graphistry.compute.gfql.index.property_lookup import property_candidate_frame
        candidates = property_candidate_frame(g, "edges", g._edges, e1.edge_match, engine_concrete)
        edges = candidates[candidates[src].isin(node_ids) & candidates[dst].isin(node_ids)]
        if e1.edge_match:
            edges = filter_by_dict(edges, e1.edge_match, engine_abs)
    else:
        if engine_concrete in (Engine.PANDAS, Engine.CUDF):  # seed-first: reduce edges by the node filters before the edge scan
            _fast_res = _seeded_typed_hop_pandas_cudf(g, n0, n2, e1, src, dst, node, direction)
            if _fast_res is not None:
                return _tag_fast_path_aliases(
                    _fast_res, alias_n0, alias_e1, alias_n2, src, dst, node, direction)
        from_col, to_col = (src, dst) if direction == "forward" else (dst, src)
        from graphistry.compute.gfql.index.property_lookup import property_candidate_frame
        edges = property_candidate_frame(g, "edges", g._edges, e1.edge_match, engine_concrete)
        if n0.filter_dict:
            from_ids = endpoint_membership_domain(
                filter_by_dict(g._nodes, n0.filter_dict, engine_abs)[node], engine_concrete)
            edges = edges[edges[from_col].isin(from_ids)]
        if e1.edge_match:
            edges = filter_by_dict(edges, e1.edge_match, engine_abs)
        if n2.filter_dict:
            to_present = edges[to_col].dropna().unique()
            to_nodes = filter_by_dict(
                g._nodes[g._nodes[node].isin(to_present)], n2.filter_dict, engine_abs)
            edges = edges[endpoint_isin(edges[to_col], to_nodes[node], engine_concrete)]
        ep = concat([
            edges[[src]].rename(columns={src: node}),
            edges[[dst]].rename(columns={dst: node}),
        ]).drop_duplicates()
        cand = g._nodes[endpoint_isin(
            g._nodes[node], ep[node], engine_concrete)].drop_duplicates(subset=[node])
        valid = cand[node].dropna()
        edges = edges[edges[src].isin(valid) & edges[dst].isin(valid)]
        final = concat([
            edges[[src]].rename(columns={src: node}),
            edges[[dst]].rename(columns={dst: node}),
        ]).drop_duplicates()
        nodes = cand[endpoint_isin(cand[node], final[node], engine_concrete)]
        return _tag_fast_path_aliases(
            g.nodes(nodes).edges(edges), alias_n0, alias_e1, alias_n2, src, dst, node, direction)
    endpoints = concat([
        edges[[src]].rename(columns={src: node}),
        edges[[dst]].rename(columns={dst: node}),
    ]).drop_duplicates()
    nodes = g._nodes[endpoint_isin(g._nodes[node], endpoints[node], engine_concrete)]
    nodes = nodes.drop_duplicates(subset=[node])  # the full path's merge collapses duplicate node-id rows
    return _tag_fast_path_aliases(
        g.nodes(nodes).edges(edges), alias_n0, alias_e1, alias_n2, src, dst, node, direction)
