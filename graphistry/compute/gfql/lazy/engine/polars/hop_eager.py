"""Native Polars hop() — Phase 1.

Supports forward/reverse/undirected, integer hops + to_fixed_point, default and
return_as_wave_front seed semantics, edge/source/destination match predicates, and
target_wave_front (chain reverse pass). BFS frontier/visited/allowed sets are polars frames
advanced by semi/anti joins. Parity-or-NIE:
pandas is the oracle; not-yet-ported features (hop labeling, min_hops>1 outside the chain
policy, output_min/max slicing, *_query, prune_to_endpoints, include_zero_hop_seed) raise
NotImplementedError.
"""
from __future__ import annotations

from graphistry.compute.ast import Direction
from typing import TYPE_CHECKING, Any, Optional, Tuple

from graphistry.Plottable import Plottable
from graphistry.constants import DEFAULT_NODE_ID_COLUMN
from graphistry.compute.endpoint_utils import drop_null_endpoint_edges
from graphistry.compute.util import generate_safe_column_name
from .dtypes import endpoint_ids
from .membership import id_set, is_in_ids
from .predicates import filter_by_dict_polars

if TYPE_CHECKING:
    import polars as pl
    from .dtypes import PolarsT


def _unsupported(**kwargs: Any) -> None:
    unsupported = [k for k, v in kwargs.items() if v is not None and v is not False]
    if unsupported:
        raise NotImplementedError(
            "polars hop engine (Phase 1) does not yet support: "
            + ", ".join(sorted(unsupported))
            + ". Use engine='pandas' or extend graphistry/compute/gfql/lazy/engine/polars/hop_eager.py."
        )


def _dedup_output_node_rows(
    out_nodes: "pl.DataFrame", out_edges: "pl.DataFrame", node_col: str
) -> "pl.DataFrame":
    """One output node row per id, matching pandas' edge-guarded hop epilogue.

    The node output is a semi-join against the input table, which emits every
    matching row, so a duplicated input id survives as two rows here where pandas
    emits one. Guarded on ``out_edges`` exactly as pandas guards its drop_duplicates."""
    if out_edges.height == 0:
        return out_nodes
    return out_nodes.unique(subset=[node_col], keep="first", maintain_order=True)


def ensure_nodes_polars(g: Plottable) -> Plottable:
    """Materialize a polars node table from edges when absent (native — avoids the
    pandas-idiom ``materialize_nodes`` path, which uses drop_duplicates/reset_index)."""
    import polars as pl

    if g._nodes is not None:
        return g
    src, dst = g._source, g._destination
    if src is None or dst is None or g._edges is None:
        raise ValueError("Missing edges or source/destination binding; set via .bind() or .edges()")
    node_id = g._node if g._node is not None else DEFAULT_NODE_ID_COLUMN
    ids = endpoint_ids(g._edges, src, dst, node_id).unique()
    return g.nodes(ids, node_id)


def _hop_setup_columns(
    edges: "pl.DataFrame", all_nodes: "pl.DataFrame", node_col: str, edge_binding: Optional[str],
) -> Tuple[str, str, str, str, "pl.DataFrame", bool, "pl.DataType"]:
    """Shared eager+lazy hop setup: safe (FROM, TO, NID, EID) names, the edge-id frame (reuse
    `edge_binding` like the chain's __gfql_edge_index__, else synthesize a row index), and the
    node-id join dtype. Identical on pl.DataFrame and pl.LazyFrame (previously duplicated
    verbatim in hop.py; now de-duplicated)."""
    FROM = generate_safe_column_name("__gfql_from__", edges, prefix="__gfql_", suffix="__")
    TO = generate_safe_column_name("__gfql_to__", edges, prefix="__gfql_", suffix="__")
    NID = generate_safe_column_name("__gfql_nid__", all_nodes, prefix="__gfql_", suffix="__")
    if edge_binding is not None and edge_binding in edges.columns:
        EID, edges_idx, synth_eid = edge_binding, edges, False
    else:
        EID = generate_safe_column_name("__gfql_eid__", edges, prefix="__gfql_", suffix="__")
        edges_idx, synth_eid = edges.with_row_index(EID), True
    return FROM, TO, NID, EID, edges_idx, synth_eid, all_nodes.schema[node_col]


def _build_hop_pairs(
    frame: "PolarsT", direction: str, src: str, dst: str,
    node_dtype: "pl.DataType", FROM: str, TO: str, EID: str,
) -> "PolarsT":
    """Directed-(FROM,TO,EID) builder with join-key dtype aligned. `frame` = edge-id frame,
    eager or lazy; select/concat identical on both."""
    import polars as pl

    def _p(s: str, d: str) -> "PolarsT":
        return frame.select(pl.col(s).cast(node_dtype).alias(FROM),
                            pl.col(d).cast(node_dtype).alias(TO), pl.col(EID))
    if direction == "forward":
        return _p(src, dst)
    if direction == "reverse":
        return _p(dst, src)
    return pl.concat([_p(src, dst), _p(dst, src)], how="vertical_relaxed")


def _ids_an_endpoint_may_resolve_to(
    all_nodes: "pl.DataFrame", target_wave_front: "Optional[pl.DataFrame]", node_col: str,
) -> "pl.Series":
    """The bound node table's ids, widened by any target wavefront (pandas' base_target_nodes)."""
    import polars as pl

    ids = all_nodes.get_column(node_col)
    if target_wave_front is not None and node_col in target_wave_front.columns:
        ids = pl.concat([ids, target_wave_front.get_column(node_col).cast(ids.dtype)])
    return ids


def _keep_edges_with_both_endpoints_resolvable(
    edges_idx: "PolarsT", src: str, dst: str, node_dtype: "pl.DataType",
    resolvable_ids: "pl.Series",
) -> "PolarsT":
    """Filter both endpoints against the non-null identity universe."""
    import polars as pl

    universe = id_set(resolvable_ids)

    def _resolvable(endpoint_col: str) -> "pl.Expr":
        return pl.col(endpoint_col).cast(node_dtype).is_in(universe)

    return edges_idx.filter(_resolvable(src) & _resolvable(dst))


def _null_attribute_stubs(
    stub_ids: "PolarsT", all_nodes: "pl.DataFrame", node_col: str,
) -> "PolarsT":
    """Build ID-only rows with NULL non-id attributes matching ``all_nodes``'s schema."""
    import polars as pl
    null_cols = [
        pl.lit(None, dtype=all_nodes.schema[c]).alias(c)
        for c in all_nodes.columns if c != node_col
    ]
    if null_cols:
        stub_ids = stub_ids.with_columns(null_cols)
    return stub_ids.select(all_nodes.columns)


#: A match on more than one edge in this many keeps the filter on both ends.
SINGLE_PASS_MIN_EDGES_PER_MATCH = 16
#: Evenly spaced edge rows read to see a wide match before every edge is tested.
SINGLE_PASS_SAMPLE_ROWS = 16_384
#: Node tables smaller than this keep the general plan.
SINGLE_PASS_MIN_NODE_ROWS = 1 << 16


def _single_pass_can_pay(node_rows: int) -> bool:
    """Whether the node table is large enough for the one-pass route."""
    return node_rows >= SINGLE_PASS_MIN_NODE_ROWS


def _single_pass_sample_is_wide(keys: "pl.Series", ids: "pl.Series", *more_keys: "pl.Series") -> bool:
    """Whether evenly spaced rows already match too often: a row matches if any of its keys is in ``ids``.
    Small tables are not sampled; a wrong guess only picks the other plan."""
    import polars as pl

    if keys.len() < 4 * SINGLE_PASS_SAMPLE_ROWS:
        return False
    stride = (keys.len() // SINGLE_PASS_SAMPLE_ROWS) | 1
    sample = pl.DataFrame({f"key{i}": column.gather_every(stride) for i, column in enumerate((keys, *more_keys))})
    if ids.len() > sample.height:  # build the lookup table from the smaller side
        ids = ids.filter(ids.is_in(id_set(pl.concat([column.rename("key") for column in sample.get_columns()]).unique())))
    matched = pl.any_horizontal([is_in_ids(pl.col(name), ids) for name in sample.columns])
    return int(sample.select(matched.sum()).item()) * SINGLE_PASS_MIN_EDGES_PER_MATCH > sample.height


def _single_hop_checking_matched_nodes(
    g: Plottable, edges_idx: "pl.DataFrame", seeds: "pl.DataFrame", all_nodes: "pl.DataFrame",
    direction: Direction, node_dtype: "pl.DataType", synth_eid: Optional[str], return_as_wave_front: bool,
    stub_unreached_ends: bool,
) -> Optional[Plottable]:
    """One bounded seeded hop that reads the node table once: filter edges by the seeds, fetch the nodes those
    edges name, drop edges with an end that was not found. None where the general plan should run."""
    import polars as pl
    from graphistry.compute.gfql.index.api import record_fast_path_decision
    from graphistry.compute.gfql.lazy import ExecutionTarget, active_target, collect

    if active_target() == ExecutionTarget.GPU:
        return None
    node_col, src, dst = g._node, g._source, g._destination
    if node_col is None or src is None or dst is None:
        return None

    def note(served: bool, reason: str) -> None:
        record_fast_path_decision(path="hop_single_pass", served=served, reason=reason, engine="polars")

    # each seed with an edge matches at least one, so this many seeds is wide without looking
    if seeds.height * SINGLE_PASS_MIN_EDGES_PER_MATCH > edges_idx.height:
        note(False, "too many seeds for the edge count")
        return None
    seed_ids = seeds.get_column(node_col).cast(node_dtype)
    ends = [src] if direction == "forward" else [dst] if direction == "reverse" else [src, dst]
    keys = [edges_idx.get_column(end).cast(node_dtype) for end in ends]
    if _single_pass_sample_is_wide(keys[0], seed_ids, *keys[1:]):
        note(False, "a sample says the seeds touch too many edges")
        return None
    frontier = seed_ids.drop_nulls().unique()
    src_id, dst_id = pl.col(src).cast(node_dtype), pl.col(dst).cast(node_dtype)
    from_src, from_dst = is_in_ids(src_id, frontier), is_in_ids(dst_id, frontier)
    # each pass over a whole table is a join of its own, collected once
    SEED, ROW = (generate_safe_column_name(name, edges_idx)
                 for name in ("seed", "row"))
    seeds_lf = frontier.alias(SEED).to_frame().lazy()

    def leaving(rows: "pl.LazyFrame", end: "pl.Expr") -> "pl.LazyFrame":
        return rows.join(seeds_lf, left_on=end, right_on=SEED, how="semi", maintain_order="left")

    if direction == "undirected":
        rows_lf = edges_idx.with_row_index(ROW).lazy()
        both = pl.concat([leaving(rows_lf, src_id), leaving(rows_lf, dst_id)]).unique(subset=[ROW])
        candidates = collect(both.sort(ROW).drop(ROW))
    else:
        candidates = collect(leaving(edges_idx.lazy(), src_id if direction == "forward" else dst_id))
    if candidates.height * SINGLE_PASS_MIN_EDGES_PER_MATCH > edges_idx.height:
        note(False, "seeds touch too many edges")
        return None
    named = pl.concat([candidates.get_column(c).cast(node_dtype) for c in (src, dst)]).unique()
    found = collect(all_nodes.lazy().join(named.alias(SEED).to_frame().lazy(), left_on=node_col, right_on=SEED,
                                          how="semi", maintain_order="left"))
    present = found.get_column(node_col)
    kept = candidates.filter(is_in_ids(src_id, present) & is_in_ids(dst_id, present))
    # the general plan joins on the edge id: a bound id seen again, or null, would change the answer
    edge_id = g._edge
    if synth_eid is None and edge_id is not None and edge_id != "__gfql_edge_index__":
        ids_lf = kept.select(pl.col(edge_id)).unique().lazy()
        same_id = collect(edges_idx.lazy().join(ids_lf, on=edge_id, how="semi").select(pl.len())).item()
        if same_id != kept.height:
            note(False, "a kept edge id occurs again or is null")
            return None
    note(True, "seeds touch few edges")
    if not return_as_wave_front:
        ends_found = [kept.get_column(src), kept.get_column(dst)]
    else:
        ends_found = [] if direction == "reverse" else [kept.filter(from_src).get_column(dst)]
        if direction != "forward":
            ends_found.append(kept.filter(from_dst).get_column(src))
    needed = pl.concat([end.cast(node_dtype) for end in ends_found]).unique()
    out_nodes = found.filter(is_in_ids(pl.col(node_col), needed))
    if stub_unreached_ends:
        kept_ends = pl.concat([kept.get_column(end).cast(node_dtype) for end in (src, dst)])
        unreached = is_in_ids(pl.col(node_col), kept_ends) & ~is_in_ids(pl.col(node_col), needed)
        stubs = _null_attribute_stubs(found.filter(unreached).select(node_col), all_nodes, node_col)
        out_nodes = pl.concat([out_nodes, stubs], how="vertical_relaxed")
    if synth_eid is not None:
        kept = kept.drop(synth_eid)
    return g.nodes(_dedup_output_node_rows(out_nodes, kept, node_col), node_col).edges(kept, src, dst)


def _min_hops_labeled_node_output(
    all_nodes: "pl.DataFrame", needed: "pl.DataFrame", labeled: "pl.DataFrame",
    node_col: str, NID: str,
) -> "pl.DataFrame":
    """min_hops CHAIN wavefront node frame, mirroring pandas' labeled (track_node_hops) hop:
    FULL-attribute rows for hop-LABELED nodes (retained-path destinations; rich_nodes inner-merge,
    hop.py:944) + id-only NULL-attribute stubs for remaining retained-edge endpoints (source-side
    nodes pandas adds via the edge-endpoint concat, hop.py:994-1011, non-id cols NaN) — so a
    downstream attribute filter rejects those source-side endpoints (fuzz seed-48: reverse n5/n7,
    kind->NaN, dropped by `kind=y`). Used ONLY under min_hops_label_policy; a direct hop takes the
    plain full-attr join, matching pandas' un-labeled direct hop (hop.py:978-983)."""
    full = all_nodes.join(
        needed.join(labeled, on=NID, how="semi").rename({NID: node_col}), on=node_col, how="semi")
    stub_ids = needed.join(labeled, on=NID, how="anti").rename({NID: node_col})
    if stub_ids.height == 0:
        return full
    import polars as pl
    return pl.concat([full, _null_attribute_stubs(stub_ids, all_nodes, node_col)], how="vertical_relaxed")


def hop_polars(
    self: Plottable,
    nodes: Optional[Any] = None,
    hops: Optional[int] = 1,
    *,
    min_hops: Optional[int] = None,
    max_hops: Optional[int] = None,
    output_min_hops: Optional[int] = None,
    output_max_hops: Optional[int] = None,
    label_node_hops: Optional[str] = None,
    label_edge_hops: Optional[str] = None,
    label_seeds: bool = False,
    to_fixed_point: bool = False,
    direction: str = "forward",
    edge_match: Optional[dict] = None,
    source_node_match: Optional[dict] = None,
    destination_node_match: Optional[dict] = None,
    source_node_query: Optional[str] = None,
    destination_node_query: Optional[str] = None,
    edge_query: Optional[str] = None,
    return_as_wave_front: bool = False,
    include_zero_hop_seed: bool = False,
    target_wave_front: Optional[Any] = None,
    intermediate_universe: Optional[Any] = None,
    min_hops_label_policy: bool = False,
) -> Plottable:
    import polars as pl
    from graphistry.Engine import Engine, df_to_engine

    checked_direction: Direction
    if direction == "forward":
        checked_direction = "forward"
    elif direction == "reverse":
        checked_direction = "reverse"
    elif direction == "undirected":
        checked_direction = "undirected"
    else:
        raise ValueError(
            f'Invalid direction: "{direction}", must be one of: '
            '"forward" (default), "reverse", "undirected"'
        )

    # Resolves BEFORE _unsupported so contradictions raise; import is function-local (cycle).
    from graphistry.compute.hop import resolve_hop_bounds
    resolved_max_hops, _resolved_min_hops, _out_min, _out_max = resolve_hop_bounds(
        hops, min_hops, max_hops, output_min_hops, output_max_hops, to_fixed_point)

    _unsupported(
        # min_hops>1 is NATIVE fwd/rev with finite max_hops, but ONLY in the CHAIN context
        # (min_hops_label_policy=True): the layered walk + NON-anti-joined BFS port pandas'
        # CHAIN/labeled min_hops policy (hop.py:509-776 + track_node_hops node-output rule).
        # decline (NIE): a DIRECT base.hop(engine='polars', min_hops>1) needs pandas' UN-labeled
        # direct-hop node-output (hop.py:978-983) + the chain's target_wave_front threading —
        # without them it silently drops genuinely-reachable nodes; use chain()/gfql() or
        # engine='pandas'. UNDIRECTED min_hops>1 (2-core/components, hop.py:817-887) and
        # min_hops+to_fixed_point also stay deferred.
        min_hops=min_hops if (min_hops is not None and min_hops > 1
                              and (direction == "undirected" or to_fixed_point
                                   or not min_hops_label_policy)) else None,
        output_min_hops=output_min_hops,
        output_max_hops=output_max_hops,
        # Hop labels are NATIVE on the plain (shortest-path) BFS — see the labeling block below.
        # decline (NIE): min_hops>1 runs the NON-anti-joined revisit BFS whose labels come from
        # the layered backward walk (hop.py:676-778), a different rule not yet ported.
        label_node_hops=label_node_hops if (min_hops is not None and min_hops > 1) else None,
        # decline (NIE): label_edge_hops stays deferred at every shape.
        # ITS ORIGINAL REASON IS GONE: "with labels on, the pandas edge output
        # DUPLICATES an undirected edge traversed in both directions (one row per labeled
        # traversal; 448/4800 differential cases)" — that duplication was a missing dedup on
        # the first labeled hop and is fixed; a re-run of the same differential (2879 shapes,
        # direction x hops x seeds) now shows 0 divergences between the labeled and unlabeled
        # pandas edge multiset, down from 628. So there is no longer a questionable artifact to
        # bake in. The decline is KEPT because lifting it is now a FEATURE, not a gate removal:
        # this engine has no edge-label output path at all, and node labels are all that is needed.
        # Whoever adds it inherits a clean pandas oracle.
        label_edge_hops=label_edge_hops,
        label_seeds=(label_seeds or None) if (min_hops is not None and min_hops > 1) else None,
        source_node_query=source_node_query,
        destination_node_query=destination_node_query,
        edge_query=edge_query,
        include_zero_hop_seed=include_zero_hop_seed or None,
    )

    if target_wave_front is not None and nodes is None:
        raise ValueError("target_wave_front requires nodes to target against (for intermediate hops)")

    if nodes is not None:
        nodes = df_to_engine(nodes, Engine.POLARS)
    if target_wave_front is not None:
        target_wave_front = df_to_engine(target_wave_front, Engine.POLARS)

    g = ensure_nodes_polars(self)

    node_col = g._node
    src = g._source
    dst = g._destination
    edges = g._edges
    all_nodes = g._nodes
    if node_col is None or src is None or dst is None or edges is None or all_nodes is None:
        raise ValueError("hop requires edges plus node, source and destination bindings; set via .bind(), .nodes() or .edges()")

    if edge_match is not None:
        from graphistry.Engine import Engine
        from graphistry.compute.gfql.index.property_lookup import property_candidate_frame

        edges = property_candidate_frame(g, "edges", edges, edge_match, Engine.POLARS)
        edges = filter_by_dict_polars(edges, edge_match)

    # resolved_max_hops comes from the shared resolver above (None == run-to-closure).
    FROM, TO, NID, EID, edges_idx, synth_eid, node_dtype = _hop_setup_columns(
        edges, all_nodes, node_col, g._edge)
    edges_idx = drop_null_endpoint_edges(edges_idx, src, dst)

    serves_single_bounded_hop = (
        not to_fixed_point and resolved_max_hops == 1
        and not (label_node_hops is not None or label_edge_hops is not None or label_seeds)
        and not (min_hops is not None and min_hops > 1 and direction in ("forward", "reverse")))

    has_nodes = self._nodes is not None
    if has_nodes and not serves_single_bounded_hop:
        resolvable_ids = _ids_an_endpoint_may_resolve_to(all_nodes, target_wave_front, node_col)
        edges_idx = _keep_edges_with_both_endpoints_resolvable(
            edges_idx, src, dst, node_dtype, resolvable_ids)

    # As in pandas, a range from 0 keeps seeds that have a retained edge; unreached ones get null attributes.
    has_wavefront_seeds = return_as_wave_front and nodes is not None
    strip_wavefront_seeds = has_wavefront_seeds and _resolved_min_hops >= 1
    zero_min_wavefront = has_wavefront_seeds and _resolved_min_hops == 0

    if (serves_single_bounded_hop and nodes is not None and has_nodes
            and _single_pass_can_pay(all_nodes.height)
            and source_node_match is None and destination_node_match is None and target_wave_front is None):
        narrow = _single_hop_checking_matched_nodes(
            g, edges_idx, nodes, all_nodes, checked_direction, node_dtype, EID if synth_eid else None,
            return_as_wave_front, zero_min_wavefront)
        if narrow is not None:
            return narrow

    pairs = _build_hop_pairs(edges_idx, direction, src, dst, node_dtype, FROM, TO, EID)

    def _idframe(df: "pl.DataFrame", col: str) -> "pl.DataFrame":
        return df.select(pl.col(col).cast(node_dtype).alias(NID)).unique()

    # Must stay ABOVE the eager gate construction: the id-frame .unique()s stay inside the lazy plan.
    if serves_single_bounded_hop:
        from graphistry.compute.gfql.lazy import collect_all

        def _idframe_lf(lf: "pl.LazyFrame", col: str) -> "pl.LazyFrame":
            """Key side of a semi-join only — deliberately NOT deduplicated (duplicate keys
            cannot change a semi-join result); callers needing distinct ids apply their own
            `.unique()`."""
            return lf.select(pl.col(col).cast(node_dtype).alias(NID))

        allowed_source_lf = None
        if source_node_match is not None:
            source_filter_domain = all_nodes
            if nodes is not None:
                source_filter_domain = all_nodes.join(
                    _idframe(nodes, node_col).rename({NID: node_col}), on=node_col, how="semi")
            allowed_source_lf = _idframe_lf(
                filter_by_dict_polars(source_filter_domain, source_node_match).lazy(), node_col)
        allowed_dest_lf = (
            _idframe_lf(filter_by_dict_polars(all_nodes, destination_node_match).lazy(), node_col)
            if destination_node_match is not None else None
        )
        target_final_lf = (_idframe_lf(target_wave_front.lazy(), node_col)
                           if target_wave_front is not None else None)
        # the node table's ids alone; target ids are matched by their own semi-join below
        node_ids_lf = (
            all_nodes.get_column(node_col).cast(node_dtype).alias(NID).to_frame().lazy()
            if has_nodes else None)
        frontier_lf = _idframe_lf((nodes if nodes is not None else all_nodes).lazy(), node_col)
        if node_ids_lf is not None and nodes is not None:
            # Only caller seeds can name an id the node table lacks; a target id counts as known.
            known_lf = frontier_lf.join(node_ids_lf, on=NID, how="semi")
            if target_final_lf is not None:
                known_lf = pl.concat([known_lf, frontier_lf.join(target_final_lf, on=NID, how="semi")])
            frontier_lf = known_lf
        if allowed_source_lf is not None:
            frontier_lf = frontier_lf.join(allowed_source_lf, on=NID, how="semi")
        edges_lf = edges_idx.lazy()
        pairs_lf = _build_hop_pairs(edges_lf, direction, src, dst, node_dtype, FROM, TO, EID)
        hop_edges_lf = pairs_lf.join(frontier_lf.rename({NID: FROM}), on=FROM, how="semi")
        if node_ids_lf is not None and target_final_lf is None:  # a target destination is already known
            hop_edges_lf = hop_edges_lf.join(node_ids_lf.rename({NID: TO}), on=TO, how="semi")
        if target_final_lf is not None:   # single hop IS the last hop -> final gate only
            hop_edges_lf = hop_edges_lf.join(target_final_lf.rename({NID: TO}), on=TO, how="semi")
        if allowed_dest_lf is not None:
            hop_edges_lf = hop_edges_lf.join(allowed_dest_lf.rename({NID: TO}), on=TO, how="semi")
        visited_edges_lf = hop_edges_lf.select(pl.col(EID)).unique(subset=[EID])
        out_edges_lf = edges_lf.join(visited_edges_lf, on=EID, how="semi")
        if synth_eid:
            out_edges_lf = out_edges_lf.drop(EID)
        # Node set == one eager iteration: DESTINATIONS ∪ (FROM side unless wavefront); then
        # ∪ retained-edge endpoints unless wavefront-with-seeds (the wave front IS the
        # destinations). Empty out_edges yields empty endpoints — no height guard needed.
        dest_lf = hop_edges_lf.select(pl.col(TO).alias(NID)).unique()
        needed_lf = (dest_lf if return_as_wave_front else pl.concat(
            [hop_edges_lf.select(pl.col(FROM).alias(NID)), dest_lf],
            how="vertical_relaxed").unique(subset=[NID]))
        if not has_wavefront_seeds:
            endpoints_lf = endpoint_ids(out_edges_lf, src, dst, NID, node_dtype).unique(subset=[NID])
            needed_lf = pl.concat([needed_lf, endpoints_lf], how="vertical_relaxed").unique(subset=[NID])
        out_nodes_lf = all_nodes.lazy().join(needed_lf.rename({NID: node_col}), on=node_col, how="semi")
        if zero_min_wavefront:
            endpoints_lf = endpoint_ids(out_edges_lf, src, dst, NID, node_dtype).unique(subset=[NID])
            stub_ids_lf = endpoints_lf.join(needed_lf, on=NID, how="anti").rename({NID: node_col})
            out_nodes_lf = pl.concat(
                [out_nodes_lf, _null_attribute_stubs(stub_ids_lf, all_nodes, node_col)],
                how="vertical_relaxed",
            )
        out_edges_c, out_nodes_c = collect_all([out_edges_lf, out_nodes_lf])
        out_nodes_c = _dedup_output_node_rows(out_nodes_c, out_edges_c, node_col)
        return g.nodes(out_nodes_c, node_col).edges(out_edges_c, src, dst)

    allowed_source = None
    if source_node_match is not None:
        source_filter_domain = all_nodes
        if nodes is not None and not to_fixed_point and resolved_max_hops == 1:
            source_filter_domain = all_nodes.join(
                _idframe(nodes, node_col).rename({NID: node_col}), on=node_col, how="semi")
        allowed_source = _idframe(
            filter_by_dict_polars(source_filter_domain, source_node_match), node_col)
    allowed_dest = (
        _idframe(filter_by_dict_polars(all_nodes, destination_node_match), node_col)
        if destination_node_match is not None else None
    )
    target_final = _idframe(target_wave_front, node_col) if target_wave_front is not None else None
    # Intermediate-hop target gate (pandas hop.py:319-349,529-533): a NON-final hop's TO-node must
    # land in target_wave_front UNION the intermediate universe. The chain passes the multi-hop
    # reverse step's FORWARD WAVEFRONT as intermediate_universe (the only valid intermediate path
    # nodes); standalone hops pass None -> all_nodes, gate vacuous (a standalone hop may pass
    # through any node). Decoupled from the OUTPUT universe (all_nodes at materialization) so a
    # reduced gate never truncates returned nodes. Only the FINAL hop is gated by target alone.
    if target_final is not None:
        _univ = _idframe(intermediate_universe, node_col) if intermediate_universe is not None else _idframe(all_nodes, node_col)
        target_intermediate = pl.concat([target_final, _univ], how="vertical_relaxed").unique(subset=[NID])
    else:
        target_intermediate = None

    # min_hops>1 (fwd/rev, finite max): pandas runs a NON-anti-joined BFS (wavefront carries
    # REVISITS, hop.py:535,620) so a cycle keeps bumping max_reached_hop until max_hops — what
    # lets the lower bound be satisfied on cyclic graphs. The anti-joined (shortest-path)
    # frontier used for plain hops stops after one pass and under-counts the bound.
    min_hops_active = (
        min_hops is not None and min_hops > 1 and direction in ("forward", "reverse") and not to_fixed_point
    )
    # Per-hop label column (populated only when min_hops_active; computed unconditionally so it
    # is a plain str — every use is guarded by `if min_hops_active`).
    HOP = generate_safe_column_name("__gfql_hop__", edges, prefix="__gfql_", suffix="__")
    max_reached_hop = 0
    reached_for_attrs = None  # set in the min_hops gate: the reached-destination set (full attrs)

    empty_ids = all_nodes.select(pl.col(node_col).cast(node_dtype).alias(NID)).clear()

    # Hop labeling — plain (non-min_hops) BFS only. Labels come from every DESTINATION of the
    # hop (`cand`), first-wins against `label_seen_nodes` — NOT from `new_frontier`, which is
    # anti-joined against `visited_nodes` and drives traversal only. That matches pandas
    # (hop.py:540 new_node_ids = all TO ids), so under fwd/rev a seed re-entered at hop 1 IS
    # labeled 1. Only undirected pre-seeds `label_seen_nodes` with the seeds, leaving a seed
    # re-reached by backtracking UNLABELED (null); label_seeds writes hop 0 for seeds instead.
    # Edges take the hop that first traversed them (hop.py:555-557), min-aggregated.
    track_node_hops = (label_node_hops is not None or label_seeds) and not min_hops_active
    node_hop_frames = []                 # list[DataFrame[NID, NHOP]]
    label_seen_nodes = empty_ids         # first-wins guard for node labels
    NHOP = generate_safe_column_name("__gfql_node_hop__", all_nodes, prefix="__gfql_", suffix="__")

    seed = _idframe(nodes if nodes is not None else all_nodes, node_col)
    if track_node_hops and direction == "undirected":
        # Undirected only: seeds count as already-seen for LABELING, so backtracking into a seed
        # leaves it null (pandas). Must not depend on return_as_wave_front — the chain hops in
        # wavefront mode, where `visited_nodes` starts empty, and pandas labels p0 null in BOTH
        # modes. fwd/rev deliberately do NOT pre-seed: pandas labels a re-entered seed there.
        label_seen_nodes = seed
    if track_node_hops and label_seeds:
        # hop.py:361-363 — seeds pre-seeded at hop 0, which also makes them "seen" so a
        # re-reached seed keeps 0 rather than picking up its re-entry distance.
        node_hop_frames.append(seed.with_columns(pl.lit(0, dtype=pl.Int64).alias(NHOP)))
        label_seen_nodes = seed
    frontier = seed                      # DataFrame[NID]
    visited_nodes = empty_ids            # DataFrame[NID]
    visited_edge_frames = []             # collect per-hop EID frames; concat once at end
    current_hop = 0
    first = True

    while True:
        if not to_fixed_point and resolved_max_hops is not None and current_hop >= resolved_max_hops:
            break
        if frontier.height == 0:
            break
        current_hop += 1

        frontier_iter = frontier if allowed_source is None else frontier.join(allowed_source, on=NID, how="semi")
        hop_edges = pairs.join(frontier_iter.rename({NID: FROM}), on=FROM, how="semi")

        is_last = not to_fixed_point and resolved_max_hops is not None and current_hop >= resolved_max_hops
        if target_final is not None and target_intermediate is not None:  # set together
            gate = target_final if is_last else target_intermediate
            hop_edges = hop_edges.join(gate.rename({NID: TO}), on=TO, how="semi")
        if allowed_dest is not None:
            hop_edges = hop_edges.join(allowed_dest.rename({NID: TO}), on=TO, how="semi")

        if first and not return_as_wave_front:
            visited_nodes = hop_edges.select(pl.col(FROM).alias(NID)).unique()
        first = False

        if min_hops_active:
            if hop_edges.height > 0:
                max_reached_hop = current_hop
            visited_edge_frames.append(
                hop_edges.select(pl.col(EID)).with_columns(pl.lit(current_hop, dtype=pl.Int64).alias(HOP))
            )
        else:
            visited_edge_frames.append(hop_edges.select(pl.col(EID)))

        cand = hop_edges.select(pl.col(TO).alias(NID)).unique()
        new_frontier = cand.join(visited_nodes, on=NID, how="anti")
        if track_node_hops:
            # fwd/rev: pandas labels EVERY destination of the hop, first-wins (hop.py:540
            # new_node_ids = all TO ids) — so a seed re-entered at hop 1 IS labeled 1.
            # undirected: the same destinations minus everything already VISITED, so a seed
            # re-reached by backtracking along the edge it arrived on stays unlabeled.
            fresh = cand.join(label_seen_nodes, on=NID, how="anti")
            if fresh.height > 0:
                node_hop_frames.append(fresh.with_columns(pl.lit(current_hop, dtype=pl.Int64).alias(NHOP)))
                label_seen_nodes = pl.concat([label_seen_nodes, fresh], how="vertical_relaxed").unique(subset=[NID])
        visited_nodes = pl.concat([visited_nodes, new_frontier], how="vertical_relaxed").unique(subset=[NID])
        if min_hops_active:
            # Advance with ALL destinations (revisits, hop.py:620) so a cycle-re-entered node
            # re-traverses its edges, but terminate once the cumulative reachable set stops
            # growing. max_reached_hop (set above when the hop had any edge) is then the closure
            # hop the 3-case gate compares to min_hops.
            # That closure break must NOT fire while the min_hops lower bound is still
            # unsatisfied -- a cycle saturates its node set yet keeps admitting longer walks, and
            # breaking there froze max_reached_hop below min_hops so the gate emptied the result.
            # Mirrors the pandas deferral (hop.py, `min_bound_unmet`) so the 400-case chain
            # min_hops parity holds; bounded by resolved_max_hops, and `frontier = cand` empty
            # still exits at the top-of-loop height check, so the loop always terminates.
            if new_frontier.height == 0 and not (
                min_hops is not None and max_reached_hop < min_hops
                and resolved_max_hops is not None
            ):
                break
            frontier = cand
        else:
            frontier = new_frontier

    if visited_edge_frames:
        visited_edges = pl.concat(visited_edge_frames, how="vertical_relaxed").unique(subset=[EID])
    else:
        visited_edges = edges_idx.select(pl.col(EID)).clear()

    if min_hops_active and min_hops is not None:  # min_hops_active implies min_hops is set
        # visited_nodes here = the loop's cumulative reached-DEST accumulation = pandas
        # matches_nodes (hop.py:609-621). `reached` drives the seed-strip; `labeled` the attr carry.
        reached = visited_nodes
        labeled = empty_ids   # nodes that get a retained-path HOP LABEL (-> full attributes)
        # Port of the pandas min_hops gate (hop.py:623-776). Three cases on max_reached_hop / goal:
        if max_reached_hop < min_hops:
            # genuinely can't reach the lower bound (hop.py:623-629) -> empty.
            visited_edges = edges_idx.select(pl.col(EID)).clear()
            reached = empty_ids
        else:
            edge_hops = pl.concat(visited_edge_frames, how="vertical_relaxed").group_by(EID).agg(pl.col(HOP).min())
            edge_rec = pairs.join(edge_hops, on=EID, how="inner")   # FROM, TO, EID, HOP (first-traversal)
            goal = edge_rec.filter(pl.col(HOP) >= min_hops)
            if goal.height == 0:
                # max_reached_hop>=min_hops but NO edge labeled >=min_hops: a cyclic REVISIT
                # satisfied the bound (no NEW node at that depth). pandas skips the prune
                # (hop.py:660 else) -> return the UNPRUNED ball; reached = full loop accumulation.
                # With no layered prune, track_node_hops keeps ALL BFS-reached node rows (seed
                # labels may reset to NA but the ROW remains -> full attrs via the rich-node
                # merge), so every reached node is "labeled". edge_hops is already grouped by
                # EID, so its key column IS the distinct retained set.
                visited_edges = edge_hops.select(pl.col(EID))
                labeled = reached
            else:
                # layered backward-TREE walk (hop.py:688-724): descend level-by-level by edge
                # label, keep edges whose TO is a current target, reset targets = their FROM.
                current_targets = goal.select(pl.col(TO).alias(NID)).unique()
                valid_node = current_targets
                # node hop-labels (hop.py:676-723): goal DESTINATIONS labeled, plus the FROM of a
                # retained edge at level>=2 (label=level-1). A FROM only at level 1 (seed/source
                # side, e.g. seed-48 reverse n5/n7) gets NO label -> null attrs later.
                labeled = current_targets
                max_edge_hop = int(edge_hops.select(pl.col(HOP).max()).item())
                valid_edge_frames = []
                for level in range(max_edge_hop, 0, -1):
                    lvl = edge_rec.filter(pl.col(HOP) == level)
                    # An edge at >= min_hops ends a qualifying walk itself; only sub-min levels feed one.
                    level_is_goal = level >= min_hops  # paired with hop.py, fixes #1944
                    reaching = lvl if level_is_goal else lvl.join(
                        current_targets.rename({NID: TO}), on=TO, how="semi")
                    valid_edge_frames.append(reaching.select(pl.col(EID)))
                    current_targets = reaching.select(pl.col(FROM).alias(NID)).unique()
                    valid_node = pl.concat([valid_node, current_targets], how="vertical_relaxed").unique(subset=[NID])
                    if level >= 2:
                        labeled = pl.concat([labeled, current_targets], how="vertical_relaxed").unique(subset=[NID])
                visited_edges = (
                    pl.concat(valid_edge_frames, how="vertical_relaxed").unique(subset=[EID])
                    if valid_edge_frames else edges_idx.select(pl.col(EID)).clear()
                )
                # matches_nodes ∩ valid_node_series (hop.py:783) — restrict reached to the pruned tree.
                reached = reached.join(valid_node, on=NID, how="semi")

        # min_hops node output = endpoints (src ∪ dst) of RETAINED edges, MINUS seeds not
        # genuinely re-reached at >=min_hops. Pandas' labeled hop keeps a node iff its
        # retained-path label is in [output_min..output_max] OR it's a retained-edge endpoint
        # (hop.py:1117-1140 output-slice mask; no slicing collapses to exactly the endpoints),
        # THEN strips SEEDS absent from matches_nodes (hop.py:1144-1170). So an endpoint seed
        # never re-reached on a >=min path drops (fuzz seed-404 reverse n1), a seed re-reached
        # at >=min keeps (seed-24 forward n2/n5), a reached non-endpoint seed drops (seed-24 n0).
        # The polars chain runs this hop WITHOUT labels, so replicate the labeled+stripped result.
        ep = pairs.join(visited_edges, on=EID, how="semi")
        visited_nodes = endpoint_ids(ep, FROM, TO, NID).unique(subset=[NID])
        if nodes is not None:  # seeds provided (chain wavefront) -> strip unreached seeds
            unreached_seeds = seed.join(reached, on=NID, how="anti")
            visited_nodes = visited_nodes.join(unreached_seeds, on=NID, how="anti")
        reached_for_attrs = labeled

    out_edges = edges_idx.join(visited_edges, on=EID, how="semi")
    if synth_eid:
        out_edges = out_edges.drop(EID)

    # Same rule as the pandas/cuDF hop (seed_rediscovery): keep a seed only on edge-disjoint reach.
    if (direction == "undirected" and strip_wavefront_seeds
            and not (not to_fixed_point and resolved_max_hops is not None
                     and resolved_max_hops <= 1)):
        from .seed_rediscovery import rediscovered_seed_ids
        kept_seeds = rediscovered_seed_ids(out_edges, src, dst, seed.select(NID), NID)
        dropped_seeds = seed.select(NID).join(kept_seeds, on=NID, how="anti")
        if dropped_seeds.height > 0:
            visited_nodes = visited_nodes.join(dropped_seeds, on=NID, how="anti")

    # Final node set: reached ∪ (edge endpoints, unless wavefront-with-seeds and min_hops >= 1).
    reached_nodes = visited_nodes
    needed = visited_nodes
    materialize_endpoints = not strip_wavefront_seeds
    if out_edges.height > 0 and materialize_endpoints:
        endpoints = endpoint_ids(out_edges, src, dst, NID, node_dtype).unique(subset=[NID])
        needed = pl.concat([needed, endpoints], how="vertical_relaxed").unique(subset=[NID])

    if min_hops_active and reached_for_attrs is not None and nodes is not None and min_hops_label_policy:
        out_nodes = _min_hops_labeled_node_output(all_nodes, needed, reached_for_attrs, node_col, NID)
    elif zero_min_wavefront:
        out_nodes = _min_hops_labeled_node_output(all_nodes, needed, reached_nodes, node_col, NID)
    else:
        out_nodes = all_nodes.join(needed.rename({NID: node_col}), on=node_col, how="semi")
    out_nodes = _dedup_output_node_rows(out_nodes, out_edges, node_col)

    if track_node_hops and label_node_hops is not None:
        node_labels = (
            pl.concat(node_hop_frames, how="vertical_relaxed").unique(subset=[NID], keep="first")
            if node_hop_frames else empty_ids.with_columns(pl.lit(None, dtype=pl.Int64).alias(NHOP))
        )
        # Match pandas' resolve_label_col (hop.py:287-297): a requested label column that already
        # exists is redirected to `<name>_1`/`_2`/... rather than clobbered. Without this the
        # left-join below would auto-suffix to `<name>_right` (label lands in the wrong column) or,
        # if it equals the node-id column, raise DuplicateError — both diverging from pandas.
        out_label = label_node_hops
        if out_label in out_nodes.columns:
            _c = 1
            while f"{out_label}_{_c}" in out_nodes.columns:
                _c += 1
            out_label = f"{out_label}_{_c}"
        out_nodes = out_nodes.join(
            node_labels.rename({NID: node_col, NHOP: out_label}), on=node_col, how="left")
    return g.nodes(out_nodes, node_col).edges(out_edges, src, dst)
