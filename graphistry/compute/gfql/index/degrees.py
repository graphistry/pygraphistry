"""Index-accelerated node degrees (#5 degree-cache / #3 membership).

Resident CSR adjacency indexes already carry per-node degree for free:
degree(key) = ``group_offsets[i+1] - group_offsets[i]``. This turns
``get_degrees`` from an O(E) ``group_by(endpoint)`` + join into an O(N)
``searchsorted`` gather. Bulk-over-all-nodes, so it always beats the scan when a
valid index is resident (no selectivity gate). Engine-polymorphic (numpy host for
pandas/polars, cupy device for cudf), fingerprint-validated like the hop fast path.
"""
from __future__ import annotations

from typing import Optional, Tuple

from graphistry.Engine import Engine
from graphistry.compute.typing import ArrayLike, ArrayNamespace, DataFrameT
from .engine_arrays import array_namespace, col_to_array
from .registry import AdjacencyIndex, EDGE_OUT_ADJ, EDGE_IN_ADJ, GfqlIndexRegistry
from .types import AdjacencyIndexKind, HopDirection


def _valid_adjacency(
    registry: GfqlIndexRegistry,
    kind: AdjacencyIndexKind,
    edges_df: DataFrameT,
    cols: Tuple[str, ...],
    engine: Engine,
) -> Optional[AdjacencyIndex]:
    idx = registry.get_valid(kind, edges_df, cols, engine)
    return idx if isinstance(idx, AdjacencyIndex) else None


def _degree_for_nodes(adj_index: AdjacencyIndex, node_ids: ArrayLike, xp: ArrayNamespace) -> ArrayLike:
    """Per-node degree via searchsorted into the CSR keys (0 for isolated nodes)."""
    keys = adj_index.keys_sorted
    offs = adj_index.group_offsets
    U = int(keys.shape[0])
    n = int(node_ids.shape[0])
    if U == 0:
        return xp.zeros(n, dtype=xp.int64)
    key_deg = (offs[1:] - offs[:-1]).astype(xp.int64)         # degree per unique key
    # dtype-safe searchsorted (promote, never narrow — mirrors lookup.py)
    f = node_ids
    if f.dtype != keys.dtype:
        common = xp.promote_types(f.dtype, keys.dtype)
        f = f.astype(common)
        keys = keys.astype(common)
    pos = xp.searchsorted(keys, f)
    pos_c = xp.where(pos < U, pos, U - 1)
    hit = keys[pos_c] == f
    return xp.where(hit, key_deg[pos_c], xp.zeros(n, dtype=xp.int64))


def degrees_from_index(
    registry: GfqlIndexRegistry, nodes_df: DataFrameT, node_col: str,
    edges_df: DataFrameT, cols: Tuple[str, ...], engine: Engine,
) -> Optional[Tuple[ArrayLike, ArrayLike]]:
    """Return (in_degree, out_degree) arrays aligned to ``nodes_df`` rows, or None
    to fall back to the group_by path (no valid resident adjacency index)."""
    oi = _valid_adjacency(registry, EDGE_OUT_ADJ, edges_df, cols, engine)
    ii = _valid_adjacency(registry, EDGE_IN_ADJ, edges_df, cols, engine)
    if oi is None or ii is None:
        return None
    if int(oi.row_positions.shape[0]) != oi.n_edges or int(ii.row_positions.shape[0]) != ii.n_edges:
        return None  # Endpoint groupby counts null links that traversal must omit.
    if engine in (Engine.POLARS, Engine.POLARS_GPU):
        if nodes_df.get_column(node_col).null_count():
            return None
    elif bool(nodes_df[node_col].isna().any()):
        return None
    xp, _ = array_namespace(engine)
    node_ids = col_to_array(nodes_df, node_col, engine)
    out_deg = _degree_for_nodes(oi, node_ids, xp)   # out = src-keyed adjacency
    in_deg = _degree_for_nodes(ii, node_ids, xp)    # in  = dst-keyed adjacency
    return in_deg, out_deg


def adjacency_membership_keys(
    registry: GfqlIndexRegistry, direction: HopDirection, edges_df: DataFrameT, cols: Tuple[str, ...], engine: Engine,
) -> Optional[ArrayLike]:
    """Backend array of node-ids with >=1 edge in ``direction``
    ('forward' = has out-edge, 'reverse' = has in-edge, 'undirected' = either).
    None if the needed valid index isn't resident. #3 membership (= degree>=1);
    powers EXISTS {(n)--()} prune-isolated without an O(E) traversal.

    NOTE: keys include nodes whose ONLY edge is a self-loop — correct for the bare
    pattern; the drop-self (neq) flavor must NOT use this path.
    """
    from .engine_arrays import union1d
    oi = None
    ii = None
    if direction in ("forward", "undirected"):
        oi = _valid_adjacency(registry, EDGE_OUT_ADJ, edges_df, cols, engine)
        if oi is None:
            return None
        if direction == "forward":
            return oi.keys_sorted
    if direction in ("reverse", "undirected"):
        ii = _valid_adjacency(registry, EDGE_IN_ADJ, edges_df, cols, engine)
        if ii is None:
            return None
        if direction == "reverse":
            return ii.keys_sorted
    if oi is None or ii is None:  # pragma: no cover - every direction above returned or bound both
        raise RuntimeError(f"degree keys: unsupported direction {direction!r}")
    xp, _ = array_namespace(engine)
    return union1d(oi.keys_sorted, ii.keys_sorted, xp)
