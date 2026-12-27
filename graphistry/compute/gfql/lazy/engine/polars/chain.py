"""Native Polars chain() — Phase 1.

Reimplements the chain forward/backward/combine orchestration in polars, reusing the polars hop
for edge steps. Set ops are semi/anti joins, alias tags are join-based flag
columns. Parity-or-NIE contract: differential
parity vs the pandas chain gates correctness; unsupported shapes raise NotImplementedError
(no silent pandas fallback). Deferred: variable-length/multi-hop edge sub-cases, some
undirected multi-edge combos, node query=.
"""
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Sequence, Set, TYPE_CHECKING, Tuple, Type, Union, cast

from typing_extensions import TypedDict

# Runtime import (not TYPE_CHECKING): AggSpec is a pure typing Union of builtins (engine-
# neutral wire type), and it keeps _GroupByParams introspectable (get_type_hints) at runtime.
from graphistry.compute.gfql.call.support import AggSpec
from graphistry.compute.endpoint_utils import drop_null_endpoint_edges

from graphistry.Plottable import Plottable
from graphistry.compute.ast import ASTObject, ASTNode, ASTEdge, ASTCall, from_json as ast_from_json
from .row_finish_suffix import RowFinishAggregate, RowFinishSuffix, RowFinishSuffixDecline, parse_row_finish_suffix
from .chain_specializations.admission import polars_plain_single_hop_admits, polars_single_node_admits
from .chain_specializations.bindings_select import try_bindings_select_polars
from .chain_specializations.point_rows import _try_point_rows_polars
from .chain_specializations.hotpaths import _plain_seeded_index_hop_polars, _plain_single_hop_polars, _single_node_polars, _try_seeded_chain_polars

if TYPE_CHECKING:
    from graphistry.compute.chain import Chain, _ChainHookSegment
    from graphistry.compute.typing import DataFrameT
    from graphistry.compute.gfql.row.prefilter import PreCollectPredicates
    import polars as pl
    from graphistry.Engine import Engine
    from graphistry.compute.gfql.lazy import RowFinishShape
    from graphistry.compute.gfql.index.bindings import IndexedBindingsState
    from .row_pipeline import RowFinishFusion
    from .dtypes import PolarsFrame, PolarsT
from .hop_eager import ensure_nodes_polars
from .dtypes import is_lazy, colnames, endpoint_ids
from .degrees import get_degrees_polars, get_indegrees_polars, get_outdegrees_polars
from .predicates import filter_by_dict_polars
from .reserved_columns import CHAIN_NODE_HOP
from graphistry.compute.gfql.identifiers import shadow_restore_column, shadow_restore_wanted


def _polars_error_types() -> Tuple[Type[BaseException], ...]:
    """The polars exception hierarchy root, as an ``except`` target.

    A tuple (not the class) so the empty tuple is available as the fail-closed answer when an
    older polars has no ``PolarsError`` base: ``except ()`` matches nothing, which degrades to
    today's behaviour rather than swallowing something unrelated.
    """
    import polars as pl
    base = getattr(pl.exceptions, "PolarsError", None)
    if isinstance(base, type) and issubclass(base, BaseException):
        return (base,)
    return ()


def _semi(df: "PolarsT", ids_df: "PolarsT", df_col: str, id_col: str) -> "PolarsT":
    """Rows of df whose df_col is present in ids_df[id_col] (semi-join).

    Both frames share the ``PolarsT`` TypeVar because polars joins do not mix eagerness:
    ``DataFrame.join`` takes a ``DataFrame`` and ``LazyFrame.join`` takes a ``LazyFrame``, and a
    mixed pair raises at runtime. Same variable in, same variable out — the semi-join preserves
    the left frame's eagerness, so an eager caller keeps its ``.height``/``.columns`` and a lazy
    caller keeps a plan.

    The key frame is deliberately NOT deduplicated; ``test_semi_join_key_frame.py``
    pins why that is safe.
    """
    return df.join(ids_df.select(id_col), left_on=df_col, right_on=id_col, how="semi")


def _align_seed_dtype(seed, node_col, ref_nodes):
    """Cast the seed's node-id column to the node table's id dtype. start_nodes can arrive with a
    divergent dtype (e.g. empty crossfilter selection defaults float64 vs int64 ids); polars won't
    auto-cast, so the combine semi-join raises SchemaError where pandas joins fine. No-op when the
    column is absent or already matches."""
    import polars as pl
    if seed is None or node_col not in seed.columns:
        return seed
    ndt = ref_nodes.schema[node_col]
    if seed.schema[node_col] == ndt:
        return seed
    return seed.with_columns(pl.col(node_col).cast(ndt))


def _align_edge_endpoints(g, node_col, src, dst):
    """Cast edge endpoint columns to the node-id dtype so join keys match.

    Casts endpoint columns to the node-id dtype so the endpoint<->node-id joins match. Returns
    ``(aligned_g, restore)``: restore = original (src_dtype, dst_dtype) to put back on the OUTPUT
    edges (matching pandas' dtype), or None when already matched (common case — no table copy)."""
    import polars as pl
    ndt = g._nodes.schema[node_col]
    sdt, ddt = g._edges.schema[src], g._edges.schema[dst]
    if sdt == ndt and ddt == ndt:
        return g, None
    aligned = g.edges(g._edges.with_columns([pl.col(src).cast(ndt), pl.col(dst).cast(ndt)]), src, dst)
    return aligned, (sdt, ddt)


def _is_str_dtype(dtype: "pl.DataType") -> bool:
    import polars as pl
    return dtype == pl.String or isinstance(dtype, (pl.Categorical, pl.Enum))


def _string_vs_nonstring_endpoints(g: Plottable) -> List[Tuple[str, "pl.DataType"]]:
    """Endpoint ``(column, dtype)`` pairs that are string while the node id is not, or the reverse.
    polars cannot join (or ``is_in``) keys across that divergence; numeric/null mismatches are
    aligned by casting elsewhere and are not reported."""
    if g._nodes is None or g._edges is None or g._node is None or g._source is None or g._destination is None:
        return []
    import polars as pl

    edge_schema = g._edges.collect_schema()
    ndt = g._nodes.collect_schema().get(g._node)
    if ndt is None or ndt == pl.Null:
        return []
    return [
        (col, edge_schema[col]) for col in dict.fromkeys([g._source, g._destination])
        if col in edge_schema and edge_schema[col] != pl.Null and _is_str_dtype(edge_schema[col]) != _is_str_dtype(ndt)
    ]


def _validate_rows_endpoint_dtypes(g: Plottable, ops: Sequence[ASTObject]) -> None:
    """Raise GFQLSchemaError(E302) when a rows() query traverses edges whose endpoint columns are
    string while the node id is not (or the reverse). The rows builder's endpoint<->node-id
    joins cannot match across that divergence and used to decline with an unrelated NIE; checking
    the bound schema up front names the columns and the cast before any rows work starts."""
    from graphistry.compute.ast import ASTCall
    calls = [op for op in ops if isinstance(op, ASTCall)]
    if not any(call.function == "rows" for call in calls):
        return
    # Edges are traversed by the chain itself or by a call's binding_ops (rows, semi_apply_mark, ...).
    if not any(isinstance(op, ASTEdge) for op in ops) and not any(
        isinstance(b, dict) and b.get("type") == "Edge"
        for call in calls for b in ((call.params or {}).get("binding_ops") or [])
    ):
        return
    bad = _string_vs_nonstring_endpoints(g)
    if not bad:
        return
    from graphistry.compute.exceptions import ErrorCode, GFQLSchemaError
    ndt = g._nodes.collect_schema()[g._node]
    cast_target = "String" if _is_str_dtype(ndt) else str(ndt)
    described = ", ".join(f'"{col}" ({dt})' for col, dt in bad)
    casts = ", ".join(f'pl.col("{col}").cast(pl.{cast_target})' for col, _ in bad)
    raise GFQLSchemaError(
        ErrorCode.E302,
        f'Type mismatch: edge endpoint column(s) {described} cannot join node id column '
        f'"{g._node}" ({ndt})',
        field=bad[0][0],
        column_type=str(bad[0][1]),
        node_id_type=str(ndt),
        suggestion=(
            f'Cast the edge endpoints to the node id dtype, e.g. '
            f'edges.with_columns({casts}), or cast node id "{g._node}" to match the endpoints'
        ),
    )


def _restore_edge_dtypes(edges, src, dst, restore):
    """Restore output edge endpoint dtypes recorded by :func:`_align_edge_endpoints`."""
    if restore is None:
        return edges
    import polars as pl
    sdt, ddt = restore
    return edges.with_columns([pl.col(src).cast(sdt), pl.col(dst).cast(ddt)])


# Auto-injected hop-distance label (#1741). pandas' chain asks the hop for node hop labels
# whenever an edge op is variable-length or output-sliced (ast.py:621-625 needs_auto_labels) and
# then gates node ALIASES by that distance (chain.py:456-501). Without the labels the polars chain
# had no distance to gate on, so `MATCH (a)-[*1..2]-(b)` over-flagged a backtracked-to seed.
#
# The concrete column name is resolved once per chain against the user's node columns via
# generate_safe_column_name (see _chain_traversal_polars), so a user column literally named
# `__gfql_chain_node_hop__` can't be clobbered (would otherwise crash on the int/str compare in
# the gate). This base string (declared in reserved_columns.py, the per-engine symbol registry)
# is only the seed + the fallback for callers that don't resolve.
_AUTO_NODE_HOP: str = CHAIN_NODE_HOP


def _auto_node_hop_col(op: ASTObject, name: str = _AUTO_NODE_HOP) -> Optional[str]:
    """The auto-label column for an edge op, or None when labels are unnecessary/unsupported."""
    if not isinstance(op, ASTEdge):
        return None
    if op.min_hops is not None and op.min_hops > 1:
        # min_hops>1 labels come from the layered backward walk, not yet ported -> asking for
        # them would turn a currently-native chain into an NIE. Gap tracked on #1741/#1748.
        return None
    needs = (
        (op.min_hops is not None and op.min_hops > 0)
        or op.output_min_hops is not None
        or op.output_max_hops is not None
        or op.prune_to_endpoints
    )
    return name if needs else None


def _alias_hop_bounds(op: ASTEdge) -> Tuple[int, Optional[int]]:
    """pandas' (min_hop, max_hop) alias window for a node op preceded by edge `op` (chain.py:477-499)."""
    min_hop = (
        op.output_min_hops if op.output_min_hops is not None
        else (op.min_hops if op.min_hops is not None else (op.hops if op.hops is not None else 1))
    )
    max_hop = (
        op.output_max_hops if op.output_max_hops is not None
        else (op.max_hops if op.max_hops is not None else op.hops)
    )
    if op.to_fixed_point:
        max_hop = None
    return min_hop, max_hop


def _edge_alias_can_shadow_column(ops: Sequence[ASTObject], g: Plottable) -> bool:
    """Whether an edge alias could be stamped over a column it also filters on.

    The alias-shadow restore re-joins the WHOLE edge frame, which on a 34M-edge graph costs more
    than the hop it protects. Shadowing needs an alias NAMED like an edge column; otherwise the
    step's own edges already carry the graph's columns. Unprovable cases keep the restore.
    """
    edges = g._edges
    if edges is None:
        return True
    try:
        cols = set(edges.columns)
    except Exception:
        return True
    return any(isinstance(op, ASTEdge) and getattr(op, "_name", None) in cols for op in ops)


def _step_edges_with_source_columns(g: Plottable, g_step: Plottable, edge_id: str) -> "pl.DataFrame":
    """The step's edge rows with the graph's ORIGINAL columns: an alias marker that shares a
    name with a column the step filters on must not be re-filtered as that column."""
    import polars as pl
    edges = g._edges
    if edges is None or g_step._edges is None:  # pragma: no cover - chain steps always carry edges
        raise RuntimeError("chain step edge lookup requires edges on the graph and the step")
    from graphistry.compute.gfql.lazy import ExecutionTarget, active_target, collect

    edge_ids = g_step._edges.select(pl.col(edge_id))
    if isinstance(edges, pl.DataFrame) and active_target() == ExecutionTarget.GPU:
        return collect(edges.lazy().join(edge_ids.lazy(), on=edge_id, how="semi"))
    return edges.join(g_step._edges.select(pl.col(edge_id)), on=edge_id, how="semi")


def _with_source_column_instead_of_marker(frame: "PolarsT", g: Plottable, node_col: str, column: str) -> "PolarsT":
    """``frame`` with ``column`` re-read from the graph's node table: an alias marker stamped by
    an earlier pass must not be what the step's own filter on that column sees."""
    import polars as pl
    from graphistry.compute.gfql.lazy import ExecutionTarget, active_target, collect

    source_column = g._nodes.select(pl.col(node_col), pl.col(column))
    plan = frame.drop(column).lazy().join(source_column.lazy(), on=node_col, how="left")
    if isinstance(frame, pl.DataFrame) and active_target() == ExecutionTarget.GPU:
        return collect(plan)
    return plan if isinstance(frame, pl.LazyFrame) else frame.drop(column).join(
        g._nodes.select(pl.col(node_col), pl.col(column)), on=node_col, how="left"
    )


def _exec(op: ASTObject, g: Plottable, prev_wf: Optional[Any], target_wf: Optional[Any],
          intermediate_universe: Optional[Any] = None,
          auto_hop_col: str = _AUTO_NODE_HOP) -> Plottable:
    # prev_wf/target_wf/intermediate_universe are polars wavefront frames (DataFrame|LazyFrame)
    # or None; typed Optional[Any] to match this module's frame-annotation convention.
    import polars as pl

    node_col = g._node
    if node_col is None:  # pragma: no cover - chain_polars checks the node binding first
        raise RuntimeError("chain step requires a node binding")
    if isinstance(op, ASTNode):
        if op.query is not None:
            raise NotImplementedError("polars chain engine does not yet support node query=")
        base = prev_wf if prev_wf is not None else g._nodes
        if op._name is not None and op.filter_dict and op._name in op.filter_dict and op._name in base.columns:
            base = _with_source_column_instead_of_marker(base, g, node_col, op._name)
        nodes = filter_by_dict_polars(base, op.filter_dict)
        if target_wf is not None:
            nodes = _semi(nodes, target_wf, node_col, node_col)
        if op._name is not None:
            from graphistry.compute.gfql.lazy.engine.polars.pattern_apply import alias_node_id_with_property_polars
            nodes = alias_node_id_with_property_polars(nodes, op._name, node_col)
        return g.nodes(nodes, node_col).edges(g._edges.clear(), g._source, g._destination)

    if isinstance(op, ASTEdge):
        from graphistry.compute.gfql.lazy.engine.polars.hop import hop_lazy_or_eager
        g_step = hop_lazy_or_eager(
            g,
            nodes=prev_wf,
            hops=op.hops,
            min_hops=op.min_hops,
            max_hops=op.max_hops,
            to_fixed_point=op.to_fixed_point,
            direction=op.direction,
            edge_match=op.edge_match,
            source_node_match=op.source_node_match,
            destination_node_match=op.destination_node_match,
            source_node_query=op.source_node_query,
            destination_node_query=op.destination_node_query,
            edge_query=op.edge_query,
            label_node_hops=op.label_node_hops or _auto_node_hop_col(op, auto_hop_col),
            label_edge_hops=op.label_edge_hops,
            label_seeds=op.label_seeds,
            output_min_hops=op.output_min_hops,
            output_max_hops=op.output_max_hops,
            include_zero_hop_seed=op.include_zero_hop_seed,
            return_as_wave_front=True,
            target_wave_front=target_wf,
            intermediate_universe=intermediate_universe,
            # Chain wants pandas' LABELED min_hops node policy (null attrs on source-side
            # endpoints; mirrors ASTEdge.execute's auto hop-labels). Direct base.hop(
            # engine='polars', min_hops=...) leaves this False -> full attrs (pandas parity).
            min_hops_label_policy=True,
        )
        if op._name is not None:
            g_step = g_step.edges(
                g_step._edges.with_columns(pl.lit(True).alias(op._name)),
                g._source, g._destination,
            )
        return g_step

    raise NotImplementedError(f"polars chain engine does not support op {type(op).__name__}")


def _is_native_multihop(op: ASTObject) -> bool:
    """Multi-hop shapes the native combine supports: hops=N / max_hops (fwd/rev/undirected),
    to_fixed_point (fwd/rev), min_hops>1 (fwd/rev, finite max), optionally with match/name.
    Deferred combos (undirected to_fixed_point / undirected min_hops>1, output slicing, hop
    labels, *_query, include_zero_hop_seed, prune_to_endpoints) return False so the guard
    NIEs rather than risk silent divergence — inline comments give per-case reasons."""
    if not isinstance(op, ASTEdge):
        return False
    if op.is_simple_single_hop():
        return False
    if op.direction not in ("forward", "reverse", "undirected"):
        return False
    # to_fixed_point IS native fwd/rev: recompute re-runs the forward tfp hop over the
    # backward-pruned subgraph (hop's fixed-point detection guarantees termination), same
    # path-aware combine as hops=N. decline (NIE): UNDIRECTED tfp needs pandas' connected-
    # components + 2-core seed retention (hop.py:817-887), not reproducible in the polars hop.
    if op.direction == "undirected" and op.to_fixed_point:
        return False
    # min_hops>1 IS native fwd/rev with finite max_hops (NON-anti-joined BFS + layered
    # backward-tree walk). decline (NIE): undirected min_hops>1 and min_hops+to_fixed_point.
    if op.min_hops is not None and op.min_hops > 1 and (op.direction == "undirected" or op.to_fixed_point):
        return False
    if op.output_min_hops is not None or op.output_max_hops is not None:
        return False
    if op.label_node_hops is not None or op.label_edge_hops is not None or op.label_seeds:
        return False
    if op.source_node_query is not None or op.destination_node_query is not None or op.edge_query is not None:
        return False
    if op.include_zero_hop_seed or op.prune_to_endpoints:
        return False
    return True


class _LazyShim:
    """Track B collect-once shim: carries _nodes/_edges as LazyFrames (+ col names) so the eager
    combine helpers run lazily over already-materialized hop frames without Plottable rebinds.

    ``edges_empty`` records whether the step's edge frame was empty while it was still eager
    (tri-state: True/False, or None when unknown). ``.lazy()`` throws that fact away — a
    LazyFrame has no height without collecting — so the combine's cardinality shortcuts go dead
    without it; this is the only place in the lazy combine where the count is still available."""
    __slots__ = ("_nodes", "_edges", "_node", "_source", "_destination", "_edge", "edges_empty")

    # Bare annotations only — a class-level VALUE would collide with __slots__ at class
    # creation. These make the slots statically typed rather than inferred from __init__.
    # LazyFrame, not the PolarsFrame union: every construction site (`step` and the Track-B
    # entry) calls `.lazy()` first, which is the whole point of the shim, so the union would
    # be both less true and unusable — `pl.concat`'s TypeVar rejects a DataFrame|LazyFrame.
    _nodes: "Optional[pl.LazyFrame]"
    _edges: "Optional[pl.LazyFrame]"
    _node: Optional[str]
    _source: Optional[str]
    _destination: Optional[str]
    _edge: Optional[str]
    edges_empty: Optional[bool]

    def __init__(self, nodes_lf: "Optional[pl.LazyFrame]", edges_lf: "Optional[pl.LazyFrame]",
                 node: Optional[str], source: Optional[str], destination: Optional[str],
                 edge: Optional[str], edges_empty: Optional[bool] = None) -> None:
        self._nodes = nodes_lf
        self._edges = edges_lf
        self._node = node
        self._source = source
        self._destination = destination
        self._edge = edge
        self.edges_empty = edges_empty

    @staticmethod
    def step(p: Plottable) -> "_LazyShim":
        nd = p._nodes.lazy() if p._nodes is not None else None
        ed = p._edges.lazy() if p._edges is not None else None
        return _LazyShim(nd, ed, None, None, None, None, edges_empty=_known_empty(p._edges))


def _known_empty(frame: "Optional[PolarsFrame]") -> Optional[bool]:
    """Tri-state emptiness of an already-materialized frame: True/False, or None when unknown
    (frame absent, or already lazy so the height is not available without collecting)."""
    if frame is None or is_lazy(frame):
        return None
    # No cast: `is_lazy` is a TypeIs, so surviving this guard IS the proof that `frame` is the
    # eager member of the union and `.height` exists. A cast here would have asserted the same
    # fact the predicate already establishes, unchecked — and would have had to be repeated at
    # every other eager-side call site in the engine.
    return frame.height == 0


def _combine_edges(g: "_LazyShim",
                   steps: List[Tuple[ASTObject, "_LazyShim"]],
                   label_steps: List[Tuple[ASTObject, "_LazyShim"]],
                   has_multihop: bool = False) -> "pl.LazyFrame":
    """The output edge ROWS: the graph's edges restricted to the ids the traversal kept, plus a
    boolean flag column per named edge step.

    Takes the ``_LazyShim`` duck-type, NOT a ``Plottable``: the Track-B combine runs entirely on
    already-materialized-then-lazified hop frames, which is exactly what the shim carries (and
    why its frames are ``LazyFrame``, not the ``PolarsFrame`` union). ``steps`` are the edge
    steps (recomputed ones when ``has_multihop``); ``label_steps`` are forward-pass
    steps used for single-hop endpoint gates. Alias flags come from ``steps`` so an
    edge is tagged only when it survives path pruning."""
    import polars as pl
    src, dst, node_col, edge_id = g._source, g._destination, g._node, g._edge
    all_edges = g._edges
    if src is None or dst is None or node_col is None or edge_id is None or all_edges is None:  # pragma: no cover - the shim is built from a fully bound graph
        raise RuntimeError("edge combine requires edges plus node, source, destination and edge bindings")

    frames: List["pl.LazyFrame"] = []
    for idx, (op, g_step) in enumerate(steps):
        edges_df = g_step._edges
        if edges_df is None:
            continue
        # A step with no edges contributes no ids to the union below, so drop it BEFORE the
        # endpoint gates. Height is read from the pre-lazy fact recorded by _LazyShim.step
        # because `.lazy()` erases it; `not is_lazy(...)` keeps the direct-eager-frame case working.
        if g_step.edges_empty is True or (not is_lazy(edges_df) and edges_df.height == 0):
            continue
        if has_multihop or (isinstance(op, ASTEdge) and not op.is_simple_single_hop()):
            # has_multihop: every edge step was already recomputed path-valid (forward re-exec over
            # its backward-pruned subgraph), so append ALL ids and skip the prev/next endpoint
            # semijoin below — it would drop intermediate-hop edges (and diverged by an edge/node
            # vs pandas on mixed single+multi chains). Port of pandas combine_steps has_multihop
            # branch: recompute all steps, concat as-is, no semijoin.
            frames.append(edges_df.select(pl.col(edge_id)))
            continue
        prev_nodes = label_steps[idx - 1][1]._nodes if idx > 0 else g._nodes
        # An adjacent edge step's _nodes are its far endpoints, not this step's, so only node steps bound the next side
        next_nodes = (
            label_steps[idx + 1][1]._nodes
            if idx + 1 < len(label_steps) and isinstance(label_steps[idx + 1][0], ASTNode)
            else None
        )
        direction = op.direction if isinstance(op, ASTEdge) else "forward"

        if direction == "undirected" and prev_nodes is not None and next_nodes is not None:
            fwd = _semi(_semi(edges_df, prev_nodes, src, node_col), next_nodes, dst, node_col)
            rev = _semi(_semi(edges_df, prev_nodes, dst, node_col), next_nodes, src, node_col)
            edges_df = pl.concat([fwd, rev], how="vertical_relaxed").unique(subset=[edge_id])
        elif direction == "undirected" and prev_nodes is not None:
            fwd = _semi(edges_df, prev_nodes, src, node_col)
            rev = _semi(edges_df, prev_nodes, dst, node_col)
            edges_df = pl.concat([fwd, rev], how="vertical_relaxed").unique(subset=[edge_id])
        else:
            prev_col, next_col = (dst, src) if direction == "reverse" else (src, dst)
            if prev_nodes is not None:
                edges_df = _semi(edges_df, prev_nodes, prev_col, node_col)
            if next_nodes is not None:
                edges_df = _semi(edges_df, next_nodes, next_col, node_col)
        frames.append(edges_df.select(pl.col(edge_id)))

    if not frames:
        out_ids = all_edges.select(pl.col(edge_id)).limit(0)
    else:
        out_ids = pl.concat(frames, how="vertical_relaxed").unique(subset=[edge_id])

    out = all_edges.join(out_ids, on=edge_id, how="semi")

    for op, g_step in steps:
        if op._name is not None and isinstance(op, ASTEdge) and g_step._edges is not None:
            # The pruned edge-ID set is the alias membership. Alias-shadow restoration can
            # put the original payload column back on this frame, so filtering by op._name
            # would either read that payload or reintroduce forward-only dead-end edges.
            named = g_step._edges.select(pl.col(edge_id)).with_columns(pl.lit(True).alias(op._name))
            if op._name in colnames(out):  # the alias marker shadows the user column; only a Cypher pipeline keeps its values, under the restore name
                if shadow_restore_wanted():
                    restore = shadow_restore_column(op._name)
                    out = out.drop([c for c in (restore,) if c in colnames(out)]).rename({op._name: restore})
                else:
                    out = out.drop(op._name)
            out = out.join(named, on=edge_id, how="left").with_columns(pl.col(op._name).fill_null(False))
    return out


def _combine_node_ids(g: "_LazyShim",
                      steps: List[Tuple[ASTObject, "_LazyShim"]]) -> "pl.LazyFrame":
    """One-column frame of the node ids the traversal kept, unioned over the pruned steps.

    IDS ONLY, not the node rows: the caller still has to fold in the surviving edges' endpoints
    before materializing rows.

    Not deduplicated: the single consumer is a ``how="semi"`` key side, where duplicate keys can
    neither change which rows come back nor multiply them (see the module note on semi-join key
    frames). The caller's own ``.unique()`` on the materialized node rows is a DIFFERENT dedup
    (by node id, over rows) and is still required."""
    import polars as pl
    node_col = g._node
    all_nodes = g._nodes
    if node_col is None or all_nodes is None:  # pragma: no cover - the shim is built from a fully bound graph
        raise RuntimeError("node id combine requires nodes and a node binding")
    frames = [
        g_step._nodes.select(pl.col(node_col))
        for _, g_step in steps
        if g_step._nodes is not None and node_col in colnames(g_step._nodes)
    ]
    if not frames:
        return all_nodes.select(pl.col(node_col)).limit(0)
    if len(frames) == 1:
        return frames[0]
    return pl.concat(frames, how="vertical_relaxed")


def _materialize_node_rows(all_nodes: "pl.LazyFrame", step_ids: "pl.LazyFrame",
                           endpoint_ids_frame: "pl.LazyFrame", node_col: str) -> "pl.LazyFrame":
    """The output node ROWS: every node the steps kept, plus every endpoint of a surviving edge.

    Union the two ID sides FIRST, then read the node table ONCE. Row identity is unchanged:
    semi-joining the UNION of two key sets selects exactly the rows the two semi-joins selected
    between them.

    Neither id side is deduplicated — both feed a ``how="semi"`` key side, where duplicates
    cannot change or multiply the rows that come back. The trailing ``unique`` is a DIFFERENT
    dedup and is REQUIRED: it is over the node ROWS, and these rows go on to feed ``how="left"``
    alias joins where a node table carrying the same id twice would multiply every matching row.

    Row ORDER out of here is arbitrary — a polars semi-join does not preserve left-frame order —
    and the caller restores input-frame order with an explicit sort. WHICH duplicate row survives
    ``maintain_order`` is stable only under the default in-memory collect; under streaming collect
    it can differ, so anything needing a specific survivor must order explicitly."""
    import polars as pl
    ids = pl.concat([step_ids, endpoint_ids_frame], how="vertical_relaxed")
    return all_nodes.join(ids, on=node_col, how="semi").unique(
        subset=[node_col], maintain_order=True)


def _apply_node_names(out: "pl.LazyFrame", g: "_LazyShim",
                      steps: List[Tuple[ASTObject, "_LazyShim"]],
                      auto_hop_col: str = _AUTO_NODE_HOP) -> "pl.LazyFrame":
    """Tag node aliases on the FINAL node frame (after endpoint materialization). A node carries
    the alias iff it matched the named step in the backward-PRUNED frame (dead-end matches
    excluded) AND, when followed by an edge step, participates in that edge's PRUNED edges.
    Pruned ``steps`` (not forward frames) are essential — forward frames over-include and would
    tag nodes absent from the final graph."""
    import polars as pl
    node_col, src, dst = g._node, g._source, g._destination
    if node_col is None or src is None or dst is None:  # pragma: no cover - the shim is built from a fully bound graph
        raise RuntimeError("node alias tagging requires node, source and destination bindings")
    step_list: List[Tuple[ASTObject, "_LazyShim"]] = list(steps)
    for idx, (op, g_step) in enumerate(step_list):
        if op._name is None or not isinstance(op, ASTNode) or g_step._nodes is None:
            continue
        if op._name not in colnames(g_step._nodes):
            continue
        named = g_step._nodes.filter(pl.col(op._name)).select(pl.col(node_col)).unique()
        # #1741 hop-distance gate: a node named AFTER a variable-length edge carries the alias
        # only if its hop distance lands inside that edge's [min_hop, max_hop] window (pandas
        # chain.py:456-501). An unlabeled node (null distance) always fails — which is how the
        # seed of an undirected `*1..2` walk loses the alias when the walk backtracks into it.
        if idx > 0:
            prev_op, _prev_step = step_list[idx - 1]
            # The distance travels WITH the wavefront, so it lands on this node step's own frame.
            if isinstance(prev_op, ASTEdge) and auto_hop_col in colnames(g_step._nodes):
                min_hop, max_hop = _alias_hop_bounds(prev_op)
                hop = pl.col(auto_hop_col)
                in_window = hop.is_not_null() & (hop >= min_hop)
                if max_hop is not None:
                    in_window = in_window & (hop <= max_hop)
                named = named.join(
                    g_step._nodes.filter(in_window).select(pl.col(node_col)),
                    on=node_col, how="semi")
        if idx + 1 < len(step_list):
            next_op, next_step = step_list[idx + 1]
            # Empty next-edge steps must not filter node aliases.
            next_edges_empty = next_step.edges_empty
            if (isinstance(next_op, ASTEdge) and next_step._edges is not None
                    and next_edges_empty is not True):
                e = next_step._edges
                if next_op.direction == "forward":
                    part = e.select(pl.col(src).alias(node_col))
                elif next_op.direction == "reverse":
                    part = e.select(pl.col(dst).alias(node_col))
                else:
                    part = endpoint_ids(e, src, dst, node_col)
                # `part` is a semi-join key side (dupes cannot change it); `named` above keeps
                # its .unique() because it feeds a how="left" join, where they WOULD multiply.
                named = named.join(part, on=node_col, how="semi")
        flag = named.with_columns(pl.lit(True).alias(op._name))
        if op._name in colnames(out):
            out = out.drop(op._name)  # the marker replaces a colliding column, as pandas' combine does
        out = out.join(flag, on=node_col, how="left").with_columns(pl.col(op._name).fill_null(False))
    return out


def _call_native_on_polars(op) -> bool:
    """Whether a row-pipeline call has a native polars implementation (no bridge)."""
    from graphistry.compute.ast import ASTCall
    from graphistry.compute.gfql.row.pipeline import _POLARS_NATIVE_ROW_PIPELINE_CALLS
    if not isinstance(op, ASTCall):
        return False
    if op.function not in _POLARS_NATIVE_ROW_PIPELINE_CALLS:
        return False
    if op.function == "rows" and (
        op.params.get("binding_ops") is not None
        or op.params.get("alias_endpoints") is not None
    ):
        return False
    return True


_POLARS_NATIVE_ROW_OPS = frozenset({
    "rows", "semi_apply_mark", "anti_semi_apply", "search_any",
    "select", "return_", "with_", "where_rows", "order_by", "group_by",
    "unwind", "skip", "limit", "distinct", "fill_empty_row", "drop_cols",
    "count_table", "get_degrees", "get_indegrees", "get_outdegrees",
})


def _cypher_aggregate_edge_aliases(calls: Sequence[ASTObject]) -> Set[str]:
    aliases: Set[str] = set()
    for op in calls:
        if not isinstance(op, ASTCall) or op.function != "with_":
            continue
        for item in op.params.get("items", []):
            if (
                isinstance(item, (list, tuple))
                and len(item) == 2
                and isinstance(item[0], str)
                and item[0].startswith("__cypher_agg__")
                and isinstance(item[1], str)
            ):
                aliases.add(item[1])
    return aliases


def _validate_polars_post_match_calls(
    calls: Sequence[ASTObject], edge_aliases: Set[str]
) -> None:
    """Reject unsupported suffix calls and expressions before MATCH materializes bindings."""
    for op in calls:
        if not isinstance(op, ASTCall):
            continue
        if op.function == "rows" and op.params.get("binding_ops") is not None:
            continue
        from graphistry.compute.gfql.row.pipeline import is_row_pipeline_call
        if is_row_pipeline_call(op.function) and op.function not in _POLARS_NATIVE_ROW_OPS:
            raise NotImplementedError(
                f"polars engine does not yet natively support cypher row op "
                f"{op.function!r}; use engine='pandas' or engine='cudf' for this "
                f"query (no silent fallback; parity-or-error by design)"
            )
        if op.function != "with_":
            continue
        from .row_pipeline import preflight_polars_with_items
        items = op.params.get("items")
        if not isinstance(items, list):
            raise NotImplementedError(
                "polars engine does not yet natively support this cypher WITH expression"
            )
        has_ungrouped_relationship_count = (
            any(
                isinstance(item, (list, tuple)) and len(item) == 2
                and item[0] == "__cypher_group__" and item[1] == 1
                for item in items
            )
            and any(
                isinstance(item, (list, tuple)) and len(item) == 2
                and item[0] == "__cypher_agg__" and item[1] in edge_aliases
                for item in items
            )
        )
        if has_ungrouped_relationship_count:
            raise NotImplementedError(
                "polars engine does not yet natively support ungrouped relationship count; "
                "group by a bound node ID (for example, a.id) or use engine='pandas'/'cudf'"
            )
        if not preflight_polars_with_items(items):
            raise NotImplementedError(
                "polars engine does not yet natively support this cypher WITH expression"
            )


_ROW_TABLE_ONLY_CALLS = frozenset({
    "select", "return_", "with_", "where_rows", "order_by", "skip", "limit", "distinct",
    "unwind", "group_by", "fill_empty_row", "drop_cols", "search_any",
})


def _call_needs_edges(op: ASTCall) -> bool:
    if op.function == "rows":
        return (
            op.params.get("table") != "nodes"
            or op.params.get("binding_ops") is not None
            or op.params.get("alias_endpoints") is not None
        )
    if op.function == "count_table":
        return op.params.get("table") != "nodes"
    return op.function not in _ROW_TABLE_ONLY_CALLS


def _name_middle_rows(middle: List[ASTObject], calls: List[ASTObject], base_graph: Plottable) -> List[ASTObject]:
    """``rows()`` over a named middle reads that middle's bindings (the twin of ``_handle_boundary_calls``)."""
    from graphistry.compute.ast import rows as rows_fn
    from graphistry.compute.chain import serialize_binding_ops, select_attach_prop_columns
    from graphistry.compute.gfql.rows_skip_traversal import named_middle_rows_rewrite_applies
    if named_middle_rows_rewrite_applies(middle, calls):
        # See the twin in compute/chain.py: ADD binding_ops to the caller's call rather
        # than building a fresh one, so the params the rewrite has no opinion about
        # (`attach_prop_aliases`, `alias_prefilters`) reach the binding_ops builder.
        rows_call = calls[0]
        if not isinstance(rows_call, ASTCall):
            raise TypeError("the named-middle rewrite expects a rows() call first")
        prev_params = rows_call.params
        attach_prop_columns = prev_params.get("attach_prop_columns")
        node_attach_prop_columns = (
            select_attach_prop_columns(
                middle, calls, list(base_graph._nodes.columns), base_graph._node,
            )
            if base_graph._nodes is not None
            else None
        )
        if node_attach_prop_columns is not None:
            if attach_prop_columns is None:
                attach_prop_columns = node_attach_prop_columns
            else:
                edge_aliases = {
                    op._name
                    for op in middle
                    if isinstance(op, ASTEdge) and isinstance(op._name, str)
                }
                if not any(alias not in edge_aliases for alias in attach_prop_columns):
                    attach_prop_columns = {**attach_prop_columns, **node_attach_prop_columns}
        calls = [rows_fn(
            binding_ops=serialize_binding_ops(middle),
            alias_prefilters=prev_params.get("alias_prefilters"),
            attach_prop_aliases=prev_params.get("attach_prop_aliases"),
            attach_prop_columns=attach_prop_columns,
        )] + list(calls[1:])

    # Per-op NATIVE-OR-DEFER. Ops that don't lower:
    #  - non-native ROW op (correlated-subquery semi_apply/anti_semi_apply/join_apply):
    #    parity-or-NIE — it SHOULD be polars-native; a bridge would hide that.
    #  - ANALYTIC (compute_cugraph/compute_igraph/layout_*/collapse/get_topological_levels/...),
    #    no native impl by nature: route via execute_call, which applies the off-engine modality
    #    policy (call_mode='auto' bridges to pandas/cuDF + coerces back; 'strict' declines) — the
    #    SAME path as the DAG/let() surface, keeping surfaces consistent. Row-vs-analytic split
    #    is MECHANICAL (is_row_pipeline_call), not curated. (umap/hypergraph never reach here —
    #    the generic chain routes schema-changers straight to execute_call.)
    return calls


def _run_calls_polars(g_cur: Plottable, calls: Sequence[ASTObject], start_nodes: Optional["DataFrameT"],
                      base_graph: Plottable, middle: List[ASTObject]) -> Plottable:
    """Execute a boundary run of ASTCall ops on a polars graph.

    Mirrors ``chain._handle_boundary_calls``: threads the row-pipeline context attrs and applies
    the named-middle → ``rows(binding_ops=...)`` rewrite. Each call runs natively via
    ``_try_native_row_op``; a row op with no native impl raises NotImplementedError (no pandas
    fallback) rather than secretly running the pandas row pipeline.
    """
    from graphistry.compute.gfql.exec_context import attach_row_exec_context, clear_row_exec_context

    calls = list(calls)
    if not calls:
        return g_cur

    # per-execution state goes on an internal copy: `g_cur` is the caller's graph on the all-calls run
    g_cur = attach_row_exec_context(g_cur, start_nodes=start_nodes, rows_base_graph=base_graph)

    calls = _name_middle_rows(middle, calls, base_graph)

    from graphistry.compute.ast import ASTCall
    from graphistry.compute.gfql.row.pipeline import is_row_pipeline_call
    from graphistry.compute.exceptions import (
        ErrorCode, GFQLCallExecutionError, GFQLSchemaError, GFQLTypeError, GFQLUnsupportedError, GFQLValidationError,
    )
    from .row_pipeline import PropertyOfValueError
    from graphistry.compute.gfql.index.api import record_fast_path_decision
    edge_alias_markers = _cypher_aggregate_edge_aliases(calls)
    unobserved_until = -1
    skip_until = -1
    from graphistry.compute.gfql.call.executor import call_hooks_active, call_with_policy_hooks
    hooked = call_hooks_active()
    for index, op in enumerate(calls):
        if index <= skip_until:
            continue
        if not isinstance(op, ASTCall):
            raise NotImplementedError(
                f"polars engine does not yet natively support cypher row op "
                f"{op!r}; use engine='pandas' or engine='cudf' for this "
                f"query (no silent fallback; parity-or-error by design)"
            )
        try:
            next_op = calls[index + 1] if index + 1 < len(calls) else None
            maintain_order = True
            if (
                op.function == "group_by"
                and isinstance(next_op, ASTCall)
                and next_op.function == "order_by"
                and set((op.params or {}).get("keys") or [])
                and {str(key) for key, _ in next_op.params.get("keys", [])}
                >= set((op.params or {}).get("keys") or [])
            ):
                maintain_order = False
            elif op.function == "group_by" and index < unobserved_until:
                maintain_order = False
            rows_order_unobserved = False
            suffix: Optional[RowFinishAggregate] = None
            suffix_decline: Optional[str] = None
            gpu_target = False
            fusion_suffix: Optional[RowFinishAggregate] = None
            if op.function == "rows" and op.params.get("binding_ops") is not None:
                from graphistry.compute.gfql.lazy import ExecutionTarget, active_target
                gpu_target = active_target() == ExecutionTarget.GPU
                parsed = parse_row_finish_suffix(calls, index)
                if isinstance(parsed, RowFinishSuffixDecline):
                    suffix_decline = parsed.reason
                else:
                    suffix = parsed
                rows_order_unobserved = bool(_rows_order_unobserved(calls, index, parsed))
                if rows_order_unobserved and suffix is not None:
                    unobserved_until = suffix.end_index
                if suffix is not None and not gpu_target and not hooked:
                    fusion_suffix = _fused_row_finish_aggregate(calls, index, parsed)
            row_finish_shape = (
                _row_finish_shape_key(calls, index)
                if op.function == "rows" and op.params.get("binding_ops") is not None
                else None
            )
            pre_collect = None
            # the early filter would shrink what rows() hands a hook
            if not hooked and op.function == "rows" and op.params.get("pre_collect_predicates"):
                from graphistry.compute.gfql.cypher.row_pushdown import carried_pre_collect_predicates
                pre_collect = carried_pre_collect_predicates(calls, index)
                if pre_collect is None:
                    from graphistry.compute.gfql.index.api import record_fast_path_decision
                    record_fast_path_decision(
                        path="q2_scheduled_precollect", served=False,
                        reason="no following where_rows carries the hinted predicate", engine="polars",
                    )

            def native_op() -> "NativeRowOpOutcome":
                return _try_native_row_op(
                    g_cur, op, edge_alias_markers=edge_alias_markers, pre_collect_predicates=pre_collect,
                    group_maintain_order=maintain_order,
                    rows_order_unobserved=rows_order_unobserved,
                    fused_aggregate=fusion_suffix,
                    row_finish_shape=row_finish_shape,
                )

            # the rest fire their hooks in execute_call (through op.execute, or the generic call below)
            if hooked and op.function in _POLARS_NATIVE_ROW_OPS and not _call_native_on_polars(op):
                outcome = call_with_policy_hooks(g_cur, op.function, op.params or {}, native_op, lambda o: o.graph)
            else:
                outcome = native_op()
            native = outcome.graph
            if op.function == "rows" and op.params.get("binding_ops") is not None:
                fusion = outcome.fusion
                fused_applied = fusion is not None and fusion.applied
                if fusion is not None and fused_applied:
                    fused_reason = fusion.reason
                elif gpu_target:
                    fused_reason = "GPU target keeps per-op lowering"
                elif suffix is None:
                    fused_reason = f"suffix declined: {suffix_decline}"
                elif fusion_suffix is None:
                    fused_reason = "polars-row-finish-aggregate route disabled"
                elif fusion is not None:
                    fused_reason = fusion.reason
                else:
                    fused_reason = "rows op deferred before the fused frame"
                record_fast_path_decision(
                    path="row_finish_aggregate_fused",
                    served=fused_applied,
                    reason=fused_reason,
                    engine="polars",
                )
                if fused_applied and suffix is not None:
                    skip_until = suffix.end_index - 1
        except (GFQLTypeError, GFQLUnsupportedError):
            raise
        except GFQLValidationError as validation_error:
            if isinstance(validation_error, GFQLSchemaError) and validation_error.code == ErrorCode.E301:
                raise
            # Same wrapping `execute_call` applies (gfql/call/executor.py): a kernel that
            # raises a validation error surfaces as GFQLTypeError(E303) with this message
            # shape. The native attempt runs BEFORE execute_call, so without this the SAME
            # query carries a different class AND a different `.code` per engine — and this
            # repo's control flow keys on `.code`. Scoped to GFQLValidationError, the one
            # divergence actually observed (an E108 from the var-length cycle guard);
            # other exception classes are left alone rather than blanket-normalized.
            raise GFQLTypeError(
                ErrorCode.E303,
                f"Error executing '{op.function}': {validation_error}",
                field="function",
                value=op.function,
            ) from validation_error
        except PropertyOfValueError as value_error:
            from graphistry.Engine import Engine as _Engine
            from graphistry.compute.gfql.lazy import active_target, ExecutionTarget
            raise GFQLCallExecutionError(  # the E306 wrapping `execute_call` gives the pandas twin
                ErrorCode.E306,
                f"Call execution failed in '{op.function}': {value_error}",
                field="function",
                value=op.function,
                suggestion="The query passed validation; inspect the chained engine error and engine compatibility.",
                engine=(_Engine.POLARS_GPU if active_target() == ExecutionTarget.GPU else _Engine.POLARS).value,
                original_exception="ValueError",
            ) from value_error
        except _polars_error_types() as polars_error:
            # A THIRD-PARTY exception must never be the GFQL surface. On the pandas/cuDF side
            # `execute_call` already wraps any kernel exception as GFQLTypeError(E303) — the
            # native polars path runs BEFORE execute_call and so skipped that wrapper entirely,
            # letting e.g. `polars.exceptions.InvalidOperationError: \`sum\` operation not
            # supported for dtype \`str\`` reach the caller verbatim. Same code, same message
            # shape as the pandas surface; the polars text is preserved as the cause.
            raise GFQLTypeError(
                ErrorCode.E303,
                f"Error executing '{op.function}': {polars_error}",
                field="function",
                value=op.function,
            ) from polars_error
        if native is not None:
            g_cur = native
            continue
        if not is_row_pipeline_call(op.function):
            from graphistry.compute.gfql.call.executor import execute_call
            from graphistry.compute.gfql.lazy import active_target, ExecutionTarget
            from graphistry.Engine import Engine as _Engine
            _eng = _Engine.POLARS_GPU if active_target() == ExecutionTarget.GPU else _Engine.POLARS
            g_cur = execute_call(g_cur, op.function, op.params or {}, _eng)
            continue
        raise NotImplementedError(
            f"polars engine does not yet natively support cypher row op "
            f"{op.function!r}; use engine='pandas' or engine='cudf' for this "
            f"query (no silent fallback; parity-or-error by design)"
        )
    # Attach/detach pair: the boundary run is done, so the context is spent and must not
    # ride out on the result the caller sees (see the twin in compute/chain.py).
    from .row_pipeline import drop_rows_height_column

    return drop_rows_height_column(clear_row_exec_context(g_cur))



class _GroupByParams(TypedDict, total=False):
    """group_by's slice of ASTCall.params (wire JSON): keys + (out_col, agg, in_col)
    aggregation triples + optional per-key entity prefixes ("node." / edge alias dots)."""
    keys: List[str]
    aggregations: List[AggSpec]
    key_prefixes: Optional[List[str]]

def _row_finish_shape_key(calls: Sequence[ASTObject], index: int) -> "RowFinishShape":
    """Classify the calls after a binding-rows op for ROW_FINISH engine selection."""
    from graphistry.compute.ast import ASTCall
    from graphistry.compute.gfql.cypher.aggregate_bindings import aggregate_runtime_kind
    from graphistry.compute.gfql.lazy import (
        _ROW_FINISH_SHAPE_GROUP_COUNT,
        _ROW_FINISH_SHAPE_GROUP_COUNT_DISTINCT,
        _ROW_FINISH_SHAPE_KEYLESS,
        _ROW_FINISH_SHAPE_OTHER,
        _ROW_FINISH_SHAPE_PROJECTION,
    )

    suffix = calls[index + 1:]
    if not suffix:
        return _ROW_FINISH_SHAPE_OTHER
    if isinstance(parse_row_finish_suffix(calls, index), RowFinishAggregate):
        return _ROW_FINISH_SHAPE_GROUP_COUNT  # the shared descriptor decides the suffixes it covers
    passthrough = {
        "where_rows", "with_", "select", "return_", "order_by", "limit", "skip",
        "drop_cols", "distinct",
    }
    group_by = None
    for op in suffix:
        if not isinstance(op, ASTCall):
            return _ROW_FINISH_SHAPE_OTHER
        if op.function == "group_by":
            group_by = op
            break
        if op.function not in passthrough:
            return _ROW_FINISH_SHAPE_OTHER
    if group_by is None:
        return _ROW_FINISH_SHAPE_PROJECTION

    raw_aggregations = group_by.params.get("aggregations")
    if raw_aggregations is not None and not isinstance(raw_aggregations, (list, tuple)):
        return _ROW_FINISH_SHAPE_OTHER
    aggregations = raw_aggregations or []
    aggregate_kinds: Set[str] = set()
    for aggregation in aggregations:
        if not isinstance(aggregation, (list, tuple)) or len(aggregation) < 2:
            aggregate_kinds.add("other")
            continue
        func = aggregation[1]
        if not isinstance(func, str):
            aggregate_kinds.add("other")
            continue
        aggregate_kinds.add(aggregate_runtime_kind(func))
    if "distinct" in aggregate_kinds:
        return _ROW_FINISH_SHAPE_GROUP_COUNT_DISTINCT

    raw_keys = group_by.params.get("keys")
    if raw_keys is not None and not isinstance(raw_keys, (list, tuple)):
        return _ROW_FINISH_SHAPE_OTHER
    if raw_keys is None:
        return _ROW_FINISH_SHAPE_KEYLESS
    if any(not isinstance(key, str) for key in raw_keys):
        return _ROW_FINISH_SHAPE_OTHER
    keys = list(raw_keys)
    if not keys:
        return _ROW_FINISH_SHAPE_KEYLESS

    constant_columns: Set[str] = set()
    for op in suffix:
        if not isinstance(op, ASTCall):
            break
        if op.function == "group_by":
            break
        if op.function not in ("with_", "select", "return_"):
            continue
        params = op.params or {}
        items = params.get("items") or []
        if not isinstance(items, (list, tuple)):
            continue
        if op.function == "with_" and params.get("extend", False):
            for item in items:
                if isinstance(item, str):
                    continue
                if not isinstance(item, (list, tuple)) or len(item) != 2 or not isinstance(item[0], str):
                    continue
                alias, expr = item
                if not isinstance(expr, str) or expr in constant_columns:
                    constant_columns.add(alias)
                else:
                    constant_columns.discard(alias)
            continue
        next_constant: Set[str] = set()
        for item in items:
            if isinstance(item, str):
                if item in constant_columns:
                    next_constant.add(item)
                continue
            if not isinstance(item, (list, tuple)) or len(item) != 2 or not isinstance(item[0], str):
                continue
            alias, expr = item
            if not isinstance(expr, str) or expr in constant_columns:
                next_constant.add(alias)
        constant_columns = next_constant
    if all(key in constant_columns for key in keys):
        return _ROW_FINISH_SHAPE_KEYLESS
    if aggregate_kinds == {"count"}:
        return _ROW_FINISH_SHAPE_GROUP_COUNT
    return _ROW_FINISH_SHAPE_OTHER


def _rows_order_unobserved(
    calls: "Sequence[ASTObject]", index: int,
    parsed: "Optional[RowFinishSuffix]" = None,
) -> bool:
    """True when the ops after a ``rows(binding_ops=...)`` op consume its row order only
    through an order-insensitive single-key count with a covering final ORDER BY.

    Reads the shared count-by-key suffix descriptor -- the same parse the fused ROW_FINISH
    aggregate route consumes -- so the two routes cannot disagree about one suffix.
    """
    suffix = parse_row_finish_suffix(calls, index) if parsed is None else parsed
    return isinstance(suffix, RowFinishAggregate)


def _fused_row_finish_aggregate(
    calls: "Sequence[ASTObject]", index: int,
    parsed: "Optional[RowFinishSuffix]" = None,
) -> "Optional[RowFinishAggregate]":
    """Named seam for the fused ROW_FINISH aggregate route (polars-row-finish-aggregate).

    Returns the shared suffix descriptor when it qualifies; the route switch replaces this
    with a None-returning stub so the general per-op path replays the same query.
    """
    suffix = parse_row_finish_suffix(calls, index) if parsed is None else parsed
    return suffix if isinstance(suffix, RowFinishAggregate) else None


@dataclass(frozen=True)
class NativeRowOpOutcome:
    """One native row-op attempt: the graph (None = defer to the generic path) and, for
    binding-rows ops, the frozen ROW_FINISH fusion outcome returned alongside it."""
    graph: Optional[Plottable]
    fusion: Optional["RowFinishFusion"] = None


def _native_out(graph: Optional[Plottable]) -> "NativeRowOpOutcome":
    return NativeRowOpOutcome(graph=graph)


def _try_native_row_op(
    g_cur: Plottable, op: ASTCall, edge_alias_markers: Optional[Set[str]] = None,
    group_maintain_order: bool = True,
    rows_order_unobserved: bool = False,
    fused_aggregate: Optional[RowFinishAggregate] = None,
    row_finish_shape: "Optional[RowFinishShape]" = None,
    pre_collect_predicates: "Optional[PreCollectPredicates]" = None,
) -> "NativeRowOpOutcome":
    """Run a row-pipeline call natively on polars, or return graph=None to defer (NIE)."""
    from graphistry.Engine import Engine
    from .row_pipeline import (
        select_polars, with_columns_polars, order_by_polars, group_by_polars,
        unwind_polars, where_rows_polars, _binding_rows_polars_outcome, binding_rows_order_kept_reason,
    )
    from graphistry.compute.gfql.index.api import record_fast_path_decision
    from .pattern_apply import (
        rows_binding_ops_polars, semi_apply_mark_polars, anti_semi_apply_polars,
    )
    from .search import search_any_polars

    fn = op.function
    if fn not in _POLARS_NATIVE_ROW_OPS:
        return _native_out(None)
    if fn == "rows" and op.params.get("binding_ops") is not None:
        def _record_order(served: bool, reason: str) -> None:
            record_fast_path_decision(path="binding_order_insensitive", served=served, reason=reason, engine="polars")

        # #1731: single-entity boundary rows (MATCH (n) / EXISTS seeds) are handled by
        # the pattern-apply helper; try that narrow shape first. alias_prefilters
        # thread through — a helper that ignored them would silently drop the filter.
        if op.params.get("source") is None:
            out = rows_binding_ops_polars(
                g_cur, op.params["binding_ops"],
                alias_prefilters=op.params.get("alias_prefilters"),
            )
            if out is not None:
                _record_order(False, "single-entity rows keep order")
                return _native_out(out)
        # #1730 gate: only take the multi-alias bindings table when alias_endpoints is
        # absent (the alias-endpoints shape is handled elsewhere and must fall through).
        if op.params.get("alias_endpoints") is None:
            # Multi-alias table: a decline must fall through to the pattern handler below, not NIE.
            bindings = _binding_rows_polars_outcome(
                g_cur, op.params["binding_ops"], op.params.get("attach_prop_aliases"),
                alias_prefilters=op.params.get("alias_prefilters"),
                attach_prop_columns=op.params.get("attach_prop_columns"),
                edge_alias_markers=edge_alias_markers,
                edge_join_predicates=op.params.get("edge_join_predicates"),
                preserve_order=not rows_order_unobserved,
                fused_aggregate=fused_aggregate,
                row_finish_shape=row_finish_shape,
                pre_collect_predicates=pre_collect_predicates,
            )
            if bindings.graph is not None:
                if not rows_order_unobserved:
                    _record_order(False, "order observed or shape declined")
                else:
                    kept = binding_rows_order_kept_reason(
                        [ast_from_json(o, validate=False) for o in op.params["binding_ops"]],
                        has_start_nodes=g_cur._gfql_start_nodes is not None,
                    )
                    _record_order(kept is None, kept or "order-insensitive count suffix with covering ORDER BY")
                return NativeRowOpOutcome(graph=bindings.graph, fusion=bindings.fusion)
    if _call_native_on_polars(op):
        # frame ops (rows/limit/skip/distinct/drop_cols) — engine-polymorphic
        return _native_out(op.execute(g=g_cur, prev_node_wavefront=None, target_wave_front=None, engine=Engine.POLARS))
    if fn == "semi_apply_mark":
        # required params are safelist-validated — direct indexing (an or-default
        # here could only mask an unvalidated call); neq is the optional one.
        return _native_out(semi_apply_mark_polars(
            g_cur, op.params["binding_ops"], op.params["join_aliases"],
            op.params["out_col"], neq=op.params.get("neq"),
        ))
    if fn == "search_any":
        return _native_out(search_any_polars(
            g_cur, op.params["alias"], op.params["term"], op.params["out_col"],
            case_sensitive=op.params.get("case_sensitive", False),
            regex=op.params.get("regex", False),
            columns=op.params.get("columns"),
        ))
    if fn == "anti_semi_apply":
        return _native_out(anti_semi_apply_polars(
            g_cur, op.params["binding_ops"], op.params["join_aliases"],
            neq=op.params.get("neq"),
        ))
    if fn in ("select", "return_"):
        return _native_out(select_polars(g_cur, op.params.get("items", [])))
    if fn == "with_":
        # extend=True (WITH keeping existing columns) -> with_columns; extend=False (full
        # re-projection) -> select. Both decline (NIE) on an unlowerable item.
        if op.params.get("extend", False):
            return _native_out(with_columns_polars(g_cur, op.params.get("items", [])))
        return _native_out(select_polars(g_cur, op.params.get("items", [])))
    if fn == "where_rows":
        return _native_out(where_rows_polars(g_cur, op.params.get("filter_dict"), op.params.get("expr")))
    if fn == "fill_empty_row":
        from .row_pipeline import fill_empty_row_polars
        return _native_out(fill_empty_row_polars(g_cur, op.params["row"]))
    if fn == "order_by":
        return _native_out(order_by_polars(g_cur, op.params.get("keys", [])))
    if fn == "group_by":
        # ASTCall.params is a wire-format Dict[str, Any] whose schema is keyed by the
        # RUNTIME value of op.function, so precise typing lives in per-function
        # TypedDicts narrowed at dispatch (full tagged-union ASTCall is a larger AST
        # refactor). The cast is sound: validate() has already checked these shapes.
        gb = cast(_GroupByParams, op.params)
        return _native_out(group_by_polars(
            g_cur,
            gb.get("keys", []),
            gb.get("aggregations", []),
            key_prefixes=gb.get("key_prefixes"),
            maintain_order=group_maintain_order,
        ))
    if fn == "unwind":
        return _native_out(unwind_polars(g_cur, op.params.get("expr", ""), op.params.get("as_", "value")))
    if fn == "get_degrees":
        return _native_out(get_degrees_polars(
            g_cur,
            col=op.params.get("col", "degree"),
            degree_in=op.params.get("degree_in", "degree_in"),
            degree_out=op.params.get("degree_out", "degree_out"),
        ))
    if fn == "get_indegrees":
        return _native_out(get_indegrees_polars(g_cur, col=op.params.get("col", "degree_in")))
    if fn == "get_outdegrees":
        return _native_out(get_outdegrees_polars(g_cur, col=op.params.get("col", "degree_out")))
    return _native_out(None)


def _binding_edge_columns(
    graph: Plottable, ops: List[ASTObject], names: List[str], aliases: Set[str],
) -> Optional[List[str]]:
    """Return physical edge columns only for an explicit binding and simple property selection."""
    from graphistry.compute.chain import _get_boundary_calls
    from graphistry.compute.gfql.rows_skip_traversal import bindings_rows_call
    from graphistry.compute.gfql.call.executor import _attached_policy
    from graphistry.compute.gfql.identifiers import INTERNAL_COLUMN_PREFIX, is_walk_scratch_column

    # Preserve internal column handling and avoid treating literal names as Polars selectors.
    if any(
        name.startswith(INTERNAL_COLUMN_PREFIX) or is_walk_scratch_column(name)
        or name == "*" or (name.startswith("^") and name.endswith("$"))
        for name in names
    ):
        return None
    if _attached_policy():
        return None

    prefix, middle, suffix = _get_boundary_calls(ops)
    row = bindings_rows_call(middle, suffix)
    if prefix or row is None or not row.params.get("binding_ops") or len(suffix) < 2:
        return None
    if set(row.params) - {"binding_ops", "table", "attach_prop_columns"} or aliases.intersection(names):
        return None
    projection = suffix[1]
    if not isinstance(projection, ASTCall) or projection.function != "select":
        return None
    if any(not isinstance(op, ASTCall) or op.function not in ("order_by", "limit") for op in suffix[2:]):
        return None
    if graph._source is None or graph._destination is None:
        return None
    keys = {graph._source, graph._destination}
    if graph._edge is not None:
        keys.add(graph._edge)
    for step in middle:
        if isinstance(step, ASTEdge):
            keys.update(step.edge_match or {})
    props = row.params.get("attach_prop_columns", {})
    if not isinstance(props, dict):
        return None
    for alias in aliases:
        cols = props.get(alias, [])
        if not isinstance(cols, list) or not all(isinstance(key, str) for key in cols):
            return None
        keys.update(cols)
    items = projection.params.get("items")
    if not isinstance(items, list) or not items:
        return None
    for item in items:
        if not isinstance(item, (list, tuple)) or len(item) != 2 or not isinstance(item[1], str):
            return None
        parts = item[1].split(".")
        if len(parts) != 2 or not all(part.isidentifier() for part in parts):
            return None
        if parts[0] in aliases:
            keys.add(parts[1])
    # An absent key may resolve through a label column on the original schema.
    return [name for name in names if name in keys] if keys < set(names) else None


def chain_polars(self: Plottable, ops: "Union[List[ASTObject], Chain]", start_nodes: Optional["DataFrameT"] = None,
                 segment: Optional["_ChainHookSegment"] = None) -> Plottable:
    from graphistry.compute.ast import ASTCall
    from graphistry.compute.chain import Chain, _get_boundary_calls
    from graphistry.compute.gfql.lazy import (
        CpuCollectSite, ExecutionTarget, PolarsCollectEngine, active_target, collect, collect_cpu,
    )

    if isinstance(ops, Chain):
        ops = ops.chain
    ops = list(ops)

    if len(ops) == 0:
        return self

    has_call = any(isinstance(op, ASTCall) for op in ops)
    has_traversal = any(isinstance(op, (ASTNode, ASTEdge)) for op in ops)
    edge_aliases = {
        op._name for op in ops if isinstance(op, ASTEdge) and isinstance(op._name, str)
    }
    for row_op in ops:
        if not isinstance(row_op, ASTCall) or row_op.function != "rows":
            continue
        binding_ops = row_op.params.get("binding_ops")
        if not isinstance(binding_ops, list):
            continue
        for binding_op in binding_ops:
            if (
                isinstance(binding_op, dict)
                and binding_op.get("type") == "Edge"
                and isinstance(binding_op.get("name"), str)
            ):
                edge_aliases.add(binding_op["name"])
    if has_call and has_traversal:
        _, _, early_suffix = _get_boundary_calls(ops)
        _validate_polars_post_match_calls(early_suffix, edge_aliases)
    elif has_call:
        binding_rows_index = next(
            (index for index, op in enumerate(ops)
             if isinstance(op, ASTCall) and op.function == "rows"
             and op.params.get("binding_ops") is not None),
            None,
        )
        if binding_rows_index is not None:
            _validate_polars_post_match_calls(
                ops[binding_rows_index + 1:], edge_aliases
            )

    needs_edges = self._nodes is None or any(isinstance(op, ASTEdge) for op in ops) or any(
        isinstance(op, ASTCall) and _call_needs_edges(op)
        for op in ops
    )

    collect_engine: Optional[PolarsCollectEngine] = None if active_target() == ExecutionTarget.GPU else "streaming"

    if self._nodes is not None and is_lazy(self._nodes):
        self = self.nodes(
            collect(self._nodes, site=CpuCollectSite.CHAIN, engine=collect_engine),
            self._node,
        )
    if needs_edges and self._edges is not None and is_lazy(self._edges):
        source = self._edges
        columns = None
        if segment is None and has_call and has_traversal and active_target() != ExecutionTarget.GPU:
            columns = _binding_edge_columns(self, ops, source.collect_schema().names(), edge_aliases)
        material = source.select(columns) if columns is not None else source
        self = self.edges(
            collect(material, site=CpuCollectSite.CHAIN, engine=collect_engine),
            self._source,
            self._destination,
        )
        if columns is not None:
            import polars as pl

            answer = _chain_materialized(self, ops, start_nodes, segment)
            # Binding rows expose an empty edge table with the original schema and alias markers.
            if not isinstance(answer._edges, pl.DataFrame) or answer._edges.height:
                raise AssertionError("projected binding rows must have an empty edge table")
            restored = dict(source.collect_schema())
            restored.update(answer._edges.schema)
            answer._edges = pl.DataFrame(schema=restored)
            return answer
    return _chain_materialized(self, ops, start_nodes, segment)


def _chain_materialized(
    self: Plottable, ops: List[ASTObject], start_nodes: Optional["DataFrameT"], segment: Optional["_ChainHookSegment"],
) -> Plottable:
    from graphistry.compute.chain import _get_boundary_calls

    # Reject duplicate alias names (node/edge aliases scoped separately; mirrors the pandas
    # combine_steps E201 guard). A reused name like [n(name='a'), e(), n(name='a')] would
    # produce a malformed schema (colliding a/a_right join cols) — wrong where pandas declines.
    for _alias_type in (ASTNode, ASTEdge):
        _seen: dict = {}
        for _idx, _op in enumerate(ops):
            _name = _op._name
            if _name is not None and isinstance(_op, _alias_type):
                if _name in _seen:
                    from graphistry.compute.exceptions import GFQLValidationError, ErrorCode
                    raise GFQLValidationError(
                        code=ErrorCode.E201,
                        message=f"Duplicate alias name '{_name}' in chain (steps {_seen[_name]} and {_idx})",
                        suggestion="Use distinct alias names for each step in the chain",
                    )
                _seen[_name] = _idx

    if self._edges is None and self._nodes is not None and self._node is not None:
        if any(isinstance(op, ASTEdge) for op in ops):
            from graphistry.compute.exceptions import ErrorCode, GFQLSchemaError
            raise GFQLSchemaError(
                ErrorCode.E304,
                'Cannot traverse edges: graph has no edges bound',
                suggestion='Bind edges via g.edges(df, source, destination), or use a node-only pattern'
            )
        import polars as pl
        from graphistry.compute.util import generate_safe_column_name
        id_dtype = self._nodes.schema[self._node]
        synth_src = generate_safe_column_name('src', self._nodes, prefix='__gfql_', suffix='__')
        synth_dst = generate_safe_column_name('dst', self._nodes, prefix='__gfql_', suffix='__')
        empty_edges = pl.DataFrame(schema={synth_src: id_dtype, synth_dst: id_dtype})
        out = chain_polars(self.edges(empty_edges, synth_src, synth_dst), ops, start_nodes, segment)
        result = self.nodes(out._nodes)
        result._node = out._node
        return result

    _validate_rows_endpoint_dtypes(self, ops)

    # a policy segment takes no shortcut: each segment and call must reach its hooks
    point_rows = None if segment is not None else _try_point_rows_polars(self, ops, start_nodes)
    if point_rows is not None:
        return point_rows

    has_call = any(isinstance(op, ASTCall) for op in ops)
    has_traversal = any(isinstance(op, (ASTNode, ASTEdge)) for op in ops)

    if not has_call:
        return _chain_traversal_polars(self, ops, start_nodes)

    if not has_traversal:
        # Pure call chain (e.g. let() bodies): no traversal, just run the calls.
        return _run_calls_polars(self, ops, start_nodes, base_graph=self, middle=[])

    prefix, middle, suffix = _get_boundary_calls(ops)

    # has_traversal is True here, so middle is non-empty.
    has_call_in_middle = any(isinstance(op, ASTCall) for op in middle)
    has_traversal_in_middle = any(isinstance(op, (ASTNode, ASTEdge)) for op in middle)
    if has_call_in_middle and has_traversal_in_middle:
        from graphistry.compute.exceptions import GFQLValidationError, ErrorCode
        raise GFQLValidationError(
            code=ErrorCode.E201,
            message="Cannot mix call() operations with n()/e() traversals in interior of chain",
            suggestion="call() operations are only allowed at chain boundaries (start/end).",
        )

    if prefix:
        # decline (NIE): leading call() yields a row table the following traversal would have to
        # re-enter as a graph. pandas/cuDF cascade via _chain_impl, but it's not a cypher shape
        # (MATCH comes first) and the polars traversal doesn't yet consume a row-table input.
        raise NotImplementedError(
            "polars chain engine does not yet support call() before a traversal; "
            "use engine='pandas' or engine='cudf' for this chain."
        )

    from graphistry.compute.chain import serialize_binding_ops
    from graphistry.compute.gfql.rows_skip_traversal import (
        may_skip_unread_middle_traversal, run_without_traversal,
    )
    from graphistry.compute.gfql.index.handoff import (
        IndexedBindingsHandoff, attach_handoff,
    )
    if segment is not None:
        g_mid = _chain_traversal_polars(self, middle, start_nodes)
        segment.close(g_mid, None)
        suffix = _name_middle_rows(middle, suffix, self)
        segment.open(g_mid, suffix)
        return _run_calls_polars(g_mid, suffix, start_nodes, base_graph=self, middle=middle)

    projected = try_bindings_select_polars(self, middle, suffix, start_nodes)
    if projected is not None:
        from .chain_specializations.bindings_select import rewrap_projected_polars
        from graphistry.compute.gfql.exec_context import clear_row_exec_context
        projection = suffix[1]
        if not isinstance(projection, ASTCall):
            raise AssertionError("bindings-select specialization requires a projection call")
        items = projection.params.get("items")
        if not isinstance(items, list):
            raise AssertionError("bindings-select specialization requires projection items")
        g_cur = rewrap_projected_polars(self, middle, projected, items)
        rest = list(suffix[2:])
        if rest:
            return _run_calls_polars(g_cur, rest, start_nodes, base_graph=self, middle=middle)
        # The twin of `_run_calls_polars`' own tail: row plumbing never escapes a result.
        return clear_row_exec_context(g_cur)

    indexed_state, indexed_attempted = _try_indexed_middle_polars(self, middle, suffix, start_nodes)
    if indexed_state is not None:
        # Skip the canonical traversal: the compact indexed path bag already IS the
        # binding rows the suffix asks for. Hand it to the unchanged native rows
        # materializer through an internal graph copy.
        g_cur = attach_handoff(self, IndexedBindingsHandoff(
            binding_ops=serialize_binding_ops(middle),
            state=indexed_state,
            edge_aliases=tuple(
                op._name for op in middle
                if isinstance(op, ASTEdge) and isinstance(op._name, str)
            ),
        ))
    else:
        def with_declined_index(g_mid: Plottable) -> Plottable:
            # Record the exact declined plan so the rows materializer does not
            # re-attempt (and re-record) the same decision. Attach, never mutate:
            # the pandas twin does the same, so neither boundary can write onto a
            # graph it does not own.
            if not indexed_attempted:
                return g_mid
            return attach_handoff(g_mid, IndexedBindingsHandoff(binding_ops=serialize_binding_ops(middle)))

        engine = _active_polars_engine()
        if may_skip_unread_middle_traversal(self, middle, suffix, engine):
            twin_answer = run_without_traversal(
                self, middle, engine,
                traverse=lambda empty: _chain_traversal_polars(empty, middle, None),
                run_suffix=lambda twin: _run_calls_polars(
                    with_declined_index(twin), suffix, start_nodes, base_graph=self, middle=middle),
            )
            if twin_answer is not None:
                return twin_answer
        g_cur = with_declined_index(_chain_traversal_polars(self, middle, start_nodes))
    if suffix:
        g_cur = _run_calls_polars(g_cur, suffix, start_nodes, base_graph=self, middle=middle)
    return g_cur


def _try_indexed_middle_polars(
    g: Plottable,
    middle: List[ASTObject],
    suffix: List[ASTObject],
    start_nodes: Optional[Any],
) -> Tuple[Optional["IndexedBindingsState"], bool]:
    """Attempt the indexed fixed-hop path BEFORE the canonical polars traversal.

    Returns ``(state_or_None, attempted)``. The shape gate mirrors the pandas
    boundary gate and ``_run_calls_polars``' named-middle rewrite: the bypass is
    only sound when the leading rows call consumes exactly this middle as binding
    ops. Everything else (prefiltered/seeded/aliased-endpoint rows, unnamed middle
    without binding ops, non-traversal middle) keeps the canonical path.
    """
    from graphistry.compute.gfql.rows_skip_traversal import bindings_rows_call

    # Alias prefilters are not index-servable (twin gate: chain._plan_indexed_middle).
    call = bindings_rows_call(middle, suffix) if start_nodes is None else None
    if call is None or call.params.get("alias_prefilters"):
        return None, False

    from graphistry.compute.gfql.index.bindings import try_indexed_connected_bindings_state

    return try_indexed_connected_bindings_state(
        g,
        middle,
        engine=_active_polars_engine(),
        attach_prop_columns=call.params.get("attach_prop_columns"),
    ), True


def _active_polars_engine() -> "Engine":
    from graphistry.Engine import Engine
    from graphistry.compute.gfql.lazy import active_target, ExecutionTarget

    return Engine.POLARS_GPU if active_target() == ExecutionTarget.GPU else Engine.POLARS


def _bound_edge_endpoints(g: Plottable) -> Tuple[str, str]:
    """The graph's (source, destination) columns; a row-pipeline call() result leaves them unbound."""
    if g._source is None or g._destination is None:
        raise NotImplementedError(
            "polars chain engine does not yet support traversing a graph with unbound edge "
            "endpoints (e.g. a call() row-pipeline result); use engine='pandas' or "
            "engine='cudf' for this chain."
        )
    return g._source, g._destination


def _chain_traversal_polars(self: Plottable, ops, start_nodes: Optional[Any] = None) -> Plottable:
    import polars as pl
    from graphistry.compute.chain import Chain

    if isinstance(ops, Chain):
        ops = ops.chain
    ops = list(ops)

    if len(ops) == 0:
        return self

    edge_src, edge_dst = _bound_edge_endpoints(self)

    if polars_single_node_admits(ops, start_nodes):
        single = _single_node_polars(self, ops, start_nodes)
        if single is not None:
            return single

    if isinstance(ops[0], ASTEdge):
        ops = [ASTNode()] + ops
    if isinstance(ops[-1], ASTEdge):
        ops = ops + [ASTNode()]

    # Once per chain: the alias-shadow restore re-joins the whole edge frame per step.
    _alias_shadow_restore = _edge_alias_can_shadow_column(ops, self)

    if any(isinstance(op, ASTEdge) and op.prune_to_endpoints and op.is_simple_single_hop() for op in ops):
        raise NotImplementedError(
            "polars chain engine: prune_to_endpoints on a single-hop edge (arrival-side pruning "
            "by hop label) is not implemented; use engine='pandas' or engine='cudf'"
        )
    if any(
        isinstance(op, ASTEdge) and not op.is_simple_single_hop() and not _is_native_multihop(op)
        for op in ops
    ):
        raise NotImplementedError(
            "polars chain engine supports single-hop and multi-hop edges "
            "(hops=N / max_hops fwd/rev/undirected; to_fixed_point and min_hops>1 "
            "fwd/rev); deferred features (undirected to_fixed_point / undirected "
            "min_hops>1, output slicing, hop labels, *_query, "
            "include_zero_hop_seed, prune_to_endpoints) require engine='pandas'."
        )

    # issue #1748: forward/reverse min_hops>1 gets its node hop-labels from pandas' layered
    # backward walk, which is not ported — so a node named AFTER such an edge cannot be hop-gated
    # (_auto_node_hop_col returns None for min_hops>1), and its alias would include nodes OUTSIDE
    # the [min_hop, max_hop] window. The node/edge SETS stay correct; only the projected alias is
    # wrong. Decline that specific shape (honest NIE) instead of emitting silently-wrong rows —
    # min_hops>1 chains WITHOUT a following node alias keep running. Adapted from the retired
    # #1742 decline pattern (which did the same for undirected, now natively gated by #1741).
    for _i in range(1, len(ops)):
        _prev, _cur = ops[_i - 1], ops[_i]
        if (isinstance(_prev, ASTEdge) and _prev.direction in ("forward", "reverse")
                and _prev.min_hops is not None and _prev.min_hops > 1
                and isinstance(_cur, ASTNode) and _cur._name is not None):
            raise NotImplementedError(
                "polars chain engine: a node alias after a forward/reverse variable-length edge "
                "with min_hops>1 is not yet hop-gated (would tag nodes outside the hop window — "
                "issue #1748); use engine='pandas' or engine='cudf' for this query"
            )

    edge_ops = [op for op in ops if isinstance(op, ASTEdge)]
    # Undirected multi-edge chains decline (NIE) zero-hop seeds and *_query matchers: their combine semantics are unverified.
    if len(edge_ops) > 1:
        _undirected = [op for op in edge_ops if op.direction == "undirected"]
        _undirected_unsupported = any(
            op.include_zero_hop_seed
            or op.source_node_query is not None
            or op.destination_node_query is not None
            or op.edge_query is not None
            for op in _undirected
        )
        if _undirected and _undirected_unsupported:
            raise NotImplementedError(
                "polars chain engine supports single-hop and fixed-length multi-hop "
                "undirected edges in multi-edge chains; deferred undirected sub-cases — "
                "include_zero_hop_seed or *_query — require engine='pandas'."
            )
    plain_shape = polars_plain_single_hop_admits(ops, start_nodes)
    if plain_shape == "seeded-index":
        indexed = _plain_seeded_index_hop_polars(self, ops)
        if indexed is not None:
            return indexed
    if start_nodes is None:
        seeded = _try_seeded_chain_polars(self, ops)
        if seeded is not None:
            return seeded
    if plain_shape is not None:
        direct = _plain_single_hop_polars(self, ops)
        if direct is not None:
            return direct

    if start_nodes is not None:
        from graphistry.Engine import Engine, df_to_engine
        start_nodes = df_to_engine(start_nodes, Engine.POLARS)

    g = ensure_nodes_polars(self)
    if g._node is None or g._source is None or g._destination is None:
        raise ValueError("Must set node id, source and destination bindings; set via .bind(), .nodes() or .edges()")
    start_nodes = _align_seed_dtype(start_nodes, g._node, g._nodes)
    if len(ops) == 1 and isinstance(ops[0], ASTNode):
        # A node selection retains source rows, including duplicate and null IDs.
        # Traversal's endpoint combine applies set semantics only when edges exist.
        return _exec(ops[0], g, start_nodes, None)
    g, _endpoint_restore = _align_edge_endpoints(g, g._node, g._source, g._destination)
    if g._edge is None:
        EID = "__gfql_edge_index__"
        pre_index_edges = g._edges
        g = g.edges(g._edges.with_row_index(EID), g._source, g._destination, edge=EID)
        added_edge_index = True
        from graphistry.compute.gfql.index import get_registry, set_registry
        _reg = get_registry(g)
        if not _reg.is_empty():
            g = set_registry(g, _reg.rebind_edges(g._edges, pre_index_edges))
    else:
        EID = g._edge
        added_edge_index = False

    node_col, src, dst = g._node, g._source, g._destination
    if node_col is None or src is None or dst is None:  # pragma: no cover - checked above; rebinding keeps them
        raise RuntimeError("chain requires node, source and destination bindings")

    # Resolve the #1741 auto hop-label column against the user's node columns ONCE, so it can't
    # collide with a real column (a clash would clobber user data and crash the int/str gate).
    # Same helper the endpoint block below uses for NORD/EORD.
    from graphistry.compute.util import generate_safe_column_name as _gsafe
    auto_hop_col = _gsafe(_AUTO_NODE_HOP, g._nodes, prefix="__gfql_", suffix="__")

    # Forward pass.
    g_stack: List[Plottable] = []
    for i, op in enumerate(ops):
        prev = start_nodes if i == 0 else g_stack[-1]._nodes
        g_stack.append(_exec(op, g, prev, None, auto_hop_col=auto_hop_col))

    # Backward pass.
    g_rev: List[Plottable] = []
    for op, g_step in zip(reversed(ops), reversed(g_stack)):
        prev_loop = g_stack[-1] if len(g_rev) == 0 else g_rev[-1]
        if len(g_rev) == len(g_stack) - 1:
            prev_orig = None
        else:
            prev_orig = g_stack[-(len(g_rev) + 2)]
        prev_wf = prev_loop._nodes
        target_wf = prev_orig._nodes if prev_orig is not None else None
        # OUTPUT universe = FULL g._nodes (reverse hop output not truncated / keeps node columns);
        # the INTERMEDIATE-hop gate universe is decoupled. Multi-hop reverse: pass the forward
        # wavefront (g_step._nodes, pre-widening) so intermediate hops can't wander outside
        # forward-reached nodes (pandas chain.py:1104 feeds g_step as the multi-hop reverse node
        # table). Single-hop reverse: None -> gate = all_nodes (vacuous), matching pandas
        # use_fast_backward (full g._nodes).
        _iu = g_step._nodes if (isinstance(op, ASTEdge) and not op.is_simple_single_hop()) else None
        g_step_full = g_step.nodes(g._nodes, g._node)
        if _alias_shadow_restore:
            g_step_full = g_step_full.edges(
                _step_edges_with_source_columns(g, g_step, EID), src, dst, edge=EID)
        rev = _exec(op.reverse(), g_step_full, prev_wf, target_wf, intermediate_universe=_iu,
                    auto_hop_col=auto_hop_col)
        g_rev.append(rev)

    steps: List[Tuple[ASTObject, Plottable]] = list(zip(ops, list(reversed(g_rev))))
    label_steps: List[Tuple[ASTObject, Plottable]] = list(zip(ops, g_stack))

    # Native multi-hop: port of pandas combine_steps has_multihop branch (chain.py:201-209).
    # The per-step single-hop endpoint semijoin in _combine_edges would drop intermediate-hop
    # edges (observed e=3 vs pandas e=10). Instead RE-EXECUTE the FORWARD hop over each step's
    # backward-pruned edge subgraph, seeded from the forward-pass entry wavefront: backward
    # prune = "reaches a valid endpoint", forward re-exec = "reachable from seed", and their
    # composition along the BFS frontier is exactly the valid-path edges (NOT a flat
    # forward∩backward intersection — the reverted shortcut). Only the EDGE combine sees the recomputed
    # frames (pandas gates on kind=='edges'); node combine + name tagging keep the original
    # backward-pruned steps.
    edge_steps: List[Tuple[ASTObject, Plottable]] = steps
    has_multihop = any(isinstance(op, ASTEdge) and not op.is_simple_single_hop() for op, _ in steps)
    if has_multihop:
        # pandas recomputes EVERY step when any is multi-hop (chain.py:201-209), then concats
        # with NO per-step semijoin. Mirror exactly: recompute ALL ASTEdge steps and let
        # _combine_edges append-all (has_multihop=True). Recomputing only the multi-hop step +
        # semijoining the single-hop steps diverged by an edge/node on mixed chains
        # (fuzz seeds 24/48).
        edge_steps = []
        for idx, (op, g_step) in enumerate(steps):
            if isinstance(op, ASTEdge):
                prev_src = label_steps[idx - 1][1]._nodes if idx > 0 else g_step._nodes
                prev_wf = (
                    _semi(g._nodes, prev_src, node_col, node_col)
                    if prev_src is not None else None
                )
                g_sub = g.edges(
                    _step_edges_with_source_columns(g, g_step, EID) if _alias_shadow_restore
                    else g_step._edges, src, dst, edge=g._edge)
                edge_steps.append((op, _exec(op, g_sub, prev_wf, None, auto_hop_col=auto_hop_col)))
            else:
                edge_steps.append((op, g_step))

    # Track B: build the WHOLE combine (combine_nodes/edges + endpoint + names) as ONE deferred
    # plan over already-materialized hop frames and collect ONCE. NO recompute (inputs already
    # materialized). Stable order columns restore the eager g._nodes/g._edges order (lazy joins
    # don't preserve it) so a trailing row pipeline's LIMIT/SKIP is unaffected.
    from graphistry.compute.util import generate_safe_column_name
    from graphistry.compute.gfql.lazy import CpuCollectSite, collect_all
    NORD = generate_safe_column_name("__gfql_norder__", g._nodes, prefix="__gfql_", suffix="__")
    if added_edge_index:
        # EID was attached above as `with_row_index` over THIS frame in THIS order, so it
        # already IS the stable edge order; reuse it rather than adding a second 0..n-1 column.
        EORD = EID
        edges_lz = g._edges.lazy()
    else:
        EORD = generate_safe_column_name("__gfql_eorder__", g._edges, prefix="__gfql_", suffix="__")
        edges_lz = g._edges.with_row_index(EORD).lazy()
    g_lz = _LazyShim(g._nodes.with_row_index(NORD).lazy(), edges_lz,
                     node_col, src, dst, g._edge)
    steps_lz = [(op, _LazyShim.step(p)) for op, p in steps]
    edge_steps_lz = [(op, _LazyShim.step(p)) for op, p in edge_steps]
    label_lz = [(op, _LazyShim.step(p)) for op, p in label_steps]

    node_ids = _combine_node_ids(g_lz, steps_lz)
    final_edges = _combine_edges(g_lz, edge_steps_lz, label_lz, has_multihop)
    all_nodes_lz = g_lz._nodes
    if all_nodes_lz is None:  # pragma: no cover - constructed from g._nodes just above
        raise RuntimeError("lazy chain shim lost its node frame")
    final_nodes = _materialize_node_rows(
        all_nodes_lz, node_ids, endpoint_ids(final_edges, src, dst, node_col), node_col)
    final_nodes = _apply_node_names(final_nodes, g_lz, steps_lz, auto_hop_col=auto_hop_col)

    final_nodes = final_nodes.sort(NORD).drop(NORD)
    # EORD IS EID whenever we synthesized the id (that is the point of this change), so the
    # single drop above removes it. There is no `added_edge_index and EID != EORD` case left
    # to handle: the only branch that sets added_edge_index also sets EORD = EID.
    final_edges = final_edges.sort(EORD).drop(EORD)
    # Distinct names on the eager side: `final_nodes` is statically a LazyFrame all the way
    # down this block, and `collect_all` hands back DataFrames — rebinding would be a type
    # error, and silencing it would cost the lazy/eager distinction the shim exists to keep.
    final_edges_eager, final_nodes_eager = collect_all([final_edges, final_nodes], site=CpuCollectSite.CHAIN)
    final_edges_eager = _restore_edge_dtypes(final_edges_eager, src, dst, _endpoint_restore)
    seed_carry_cols = [
        col for col in (start_nodes.columns if start_nodes is not None else [])
        if isinstance(col, str) and col.startswith("__cypher_reentry_")
    ]
    if seed_carry_cols:
        from graphistry.compute.gfql.lazy import ExecutionTarget, active_target, collect

        carry_map = start_nodes.select([node_col, *seed_carry_cols])
        if active_target() == ExecutionTarget.GPU:
            carry_map = carry_map.lazy()
        from graphistry.compute.gfql.cypher.reentry.naming import (
            REENTRY_ROW_TOKEN_OUTPUT,
            _reentry_hidden_column_name,
        )
        occurrence_token_col = _reentry_hidden_column_name(REENTRY_ROW_TOKEN_OUTPUT)
        preserve_seed_occurrences = occurrence_token_col in seed_carry_cols
        # Tokenized WITH rows also represent a named source alias. Keep that seed
        # occurrence in the materialized graph while each edge step advances the
        # carry frontier to destination aliases for a later WITH/MATCH boundary.
        carry_maps = [carry_map] if preserve_seed_occurrences else []
        for edge_op, edge_step in edge_steps:
            if (
                not isinstance(edge_op, ASTEdge)
                or edge_step._edges is None
                or edge_step._source is None
                or edge_step._destination is None
            ):
                continue
            edge_src, edge_dst = edge_step._source, edge_step._destination
            edge_parts = []
            if edge_op.direction != "reverse":
                edge_parts.append((edge_src, edge_dst))
            if edge_op.direction != "forward":
                edge_parts.append((edge_dst, edge_src))
            edge_projection = edge_step._edges.lazy() if isinstance(carry_map, pl.LazyFrame) else edge_step._edges
            next_carry_frames = []
            for from_col, to_col in edge_parts:
                next_carry_frames.append(
                    carry_map.join(
                        edge_projection.select([from_col, to_col]),
                        left_on=node_col, right_on=from_col, how="inner")
                    .drop(node_col)
                    .rename({to_col: node_col})
                )
            carry_map = (
                pl.concat(next_carry_frames, how="vertical")
                if len(next_carry_frames) > 1 else next_carry_frames[0]
            )
            if preserve_seed_occurrences:
                carry_maps.append(carry_map.select([node_col, *seed_carry_cols]))
        carries_to_attach = (
            pl.concat(carry_maps, how="vertical")
            if preserve_seed_occurrences
            else carry_map
        )
        if preserve_seed_occurrences:
            # A token identifies one input WITH-row occurrence at an entity. A
            # cycle can reach the same (entity, token) at multiple depths; aliases
            # look up one row for that pair, while path multiplicity stays in edges.
            carries_to_attach = carries_to_attach.unique(
                subset=[node_col, occurrence_token_col],
                maintain_order=True,
            )
        if active_target() == ExecutionTarget.GPU:
            carries_to_attach = collect(carries_to_attach.lazy())
        final_nodes_eager = final_nodes_eager.drop(seed_carry_cols).join(
            carries_to_attach, on=node_col, how="left"
        )
    return self.nodes(final_nodes_eager, node_col).edges(final_edges_eager, src, dst)
