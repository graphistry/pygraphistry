"""Route switch for test amplification: make named GFQL hot paths decline for a scope."""
from contextlib import contextmanager
from typing import Iterable, Iterator, List, Tuple

ROUTES = (
    "polars-point-rows", "point-rows", "native-fast", "polars-single-node",
    "polars-seeded", "polars-plain", "index-hop", "indexed-kernel",
    "polars-bindings-select", "cypher-fast", "cross-alias-or", "binding-limit",
    "bindings-skip-traversal", "edge-where-semijoin", "edge-where-pushdown",
    "polars-order-insensitive",
    "polars-row-finish-aggregate",
    "q2-scheduled-precollect",
    "polars-seed-first",
    "polars-destination-first",
    "polars-open-endpoint",
    "polars-single-pass-hop",
    "polars-open-node",
    "polars-khop",
)


def _none(*a, **k):
    return None


def _targets(routes: Iterable[str]) -> List[Tuple[object, str]]:
    import graphistry.compute.chain as chain_mod
    import graphistry.compute.gfql_unified as unified
    import graphistry.compute.gfql.index as index_pkg
    import graphistry.compute.gfql.index.api as index_api
    import graphistry.compute.gfql.index.bindings as bindings
    import graphistry.compute.gfql.index.or_bindings as or_bindings
    import graphistry.compute.gfql.limit_bindings as limit_bindings
    import graphistry.compute.gfql.lazy.engine.polars.chain as pchain
    routes = set(routes)
    unknown = routes - set(ROUTES)
    assert not unknown, f"unknown route(s) {sorted(unknown)}; known: {ROUTES}"
    out: List[Tuple[object, str]] = []
    if "polars-point-rows" in routes:
        out.append((pchain, "_try_point_rows_polars"))
    if "point-rows" in routes:
        out.append((chain_mod, "_try_point_rows"))
    if "native-fast" in routes:
        out.append((chain_mod, "_try_chain_fast_path"))
    if "polars-single-node" in routes:
        out.append((pchain, "_single_node_polars"))
        out.append((unified, "_execute_single_node_grouped_fast_path"))
    if "polars-seeded" in routes:
        out.append((pchain, "_try_seeded_chain_polars"))
    if "polars-plain" in routes:
        out.append((pchain, "polars_plain_single_hop_admits"))
    if "index-hop" in routes:
        out += [(index_pkg, "maybe_index_hop"), (index_api, "maybe_index_hop")]
    if "indexed-kernel" in routes or "polars-bindings-select" in routes:
        # The array specialization is a second implementation of the same indexed kernel,
        # so switching that kernel off must switch this off too.
        out.append((pchain, "try_bindings_select_polars"))
    if "indexed-kernel" in routes:
        out.append((bindings, "_try_indexed_connected_bindings_state"))
    if "cypher-fast" in routes:
        import graphistry.compute.gfql_fast_paths as gfql_fast_paths
        out += [(unified, name) for name in (
            "_execute_seeded_node_lookup_fast_path", "_execute_seeded_typed_hop_fast_path",
            "_execute_single_hop_grouped_aggregate_fast_path", "_execute_two_hop_count_fast_path",
            "_execute_single_node_grouped_fast_path")]
        out += [(gfql_fast_paths, name) for name in (
            "_seeded_two_hop_distinct_count_polars",
            "_seeded_two_hop_grouped_aggregate_polars")]
        # The dispatcher imports these at call time, so patching the defining
        # module is the only switch point (#2990).
        from graphistry.compute.gfql.lazy.engine.polars.chain_specializations import (
            lazy_hop_rows, seeded_converging, seeded_lazy, seeded_three_hop)
        out += [
            (seeded_lazy, "try_execute_seeded_lazy_two_hop"),
            (seeded_converging, "try_execute_seeded_converging_two_hop"),
            (seeded_three_hop, "try_execute_seeded_three_hop"),
            (lazy_hop_rows, "try_execute_lazy_hop_rows"),
        ]
    if "cross-alias-or" in routes or "cypher-fast" in routes:
        out.append((or_bindings, "prepare_indexed_or_bindings"))
    if "bindings-skip-traversal" in routes:
        import graphistry.compute.gfql.rows_skip_traversal as rows_skip
        out.append((rows_skip, "may_skip_unread_middle_traversal"))
    if "binding-limit" in routes or "cypher-fast" in routes:
        out.append((limit_bindings, "try_limited_bindings_state"))
    if "edge-where-semijoin" in routes:
        from graphistry.compute.gfql.same_path import multihop, where_filter
        out += [(where_filter, "semijoin_eval_pairs"), (multihop, "semijoin_eval_pairs")]
    if "edge-where-pushdown" in routes:
        from graphistry.compute.gfql.cypher import row_pushdown
        out.append((row_pushdown, "prepare_edge_join_predicates"))
    if "polars-order-insensitive" in routes:
        out.append((pchain, "_rows_order_unobserved"))
    if "polars-row-finish-aggregate" in routes:
        out.append((pchain, "_fused_row_finish_aggregate"))
    if "q2-scheduled-precollect" in routes:
        import graphistry.compute.gfql.lazy.engine.polars.row_pipeline as row_pipeline
        out.append((row_pipeline, "_apply_pre_collect_predicates"))
    if "polars-seed-first" in routes:
        import graphistry.compute.gfql.lazy.engine.polars.row_pipeline as row_pipeline
        out.append((row_pipeline, "_seed_first_restrict"))
    if "polars-destination-first" in routes:
        import graphistry.compute.gfql.lazy.engine.polars.row_pipeline as row_pipeline
        out.append((row_pipeline, "_destination_first_restrict"))
    if "polars-open-endpoint" in routes:
        import graphistry.compute.gfql.lazy.engine.polars.chain_specializations.hotpaths as hotpaths
        out.append((hotpaths, "_open_endpoint_column"))
    if "polars-single-pass-hop" in routes:
        import graphistry.compute.gfql.lazy.engine.polars.hop_eager as hop_eager
        out.append((hop_eager, "_single_hop_checking_matched_nodes"))
    if "polars-open-node" in routes:
        import graphistry.compute.gfql.lazy.engine.polars.row_pipeline as row_pipeline
        out.append((row_pipeline, "_defers_destination_check"))
    if "polars-khop" in routes:
        out.append((pchain, "try_khop_ball"))
    return out


@contextmanager
def routes_off(routes: Iterable[str]) -> Iterator[None]:
    """Within the block the named routes decline, so the general path answers."""
    saved = []
    for mod, name in _targets(routes):
        saved.append((mod, name, getattr(mod, name)))
        setattr(mod, name, _none)
    try:
        yield
    finally:
        for mod, name, value in reversed(saved):
            setattr(mod, name, value)
