"""
Native graph-library backends for shortest-path distance computation.

Called from _gfql_multihop_binding_rows when in shortest_path_mode and a
native library is available. Falls back to BFS when not available.

Contract
--------
- step_pairs : DataFrame with columns __from__, __to__  (filtered edge set)
- sources    : 1-D array-like of source node IDs
- targets    : 1-D array-like of target node IDs  (one per source row)
- max_hops   : Optional[int] — cap on search depth; None means unbounded
- directed   : bool — whether to treat edges as directed

Returns a DataFrame with columns:
  __sp_source__  — source node ID
  __sp_target__  — target node ID
  __sp_hops__    — int hop distance, or None/NaN if unreachable

Backend selection (try_native_shortest_path):
  1. cugraph  — if engine == Engine.CUDF
  2. igraph   — if engine == Engine.PANDAS and igraph is importable
  3. None     — caller falls back to BFS
"""

import logging
from typing import TYPE_CHECKING, Any, Callable, Dict, Hashable, NamedTuple, Optional, Set, Tuple, Type, TypeVar, Union

from graphistry.Engine import ShortestPathBackend
import pandas as pd
from graphistry.compute.gfql.merge import gfql_merge_preserve_integer_payloads
from graphistry.compute.gfql.identifiers import WALK_FROM_COL, WALK_TO_COL
from graphistry.compute.typing import DataFrameT, SeriesT

if TYPE_CHECKING:
    import cugraph
    import igraph

logger = logging.getLogger(__name__)



class IgraphShortestPathState(NamedTuple):
    graph: "igraph.Graph"
    node_index: Dict[Hashable, int]
    self_loop_nodes: Set[Hashable]


class CugraphShortestPathState(NamedTuple):
    graph: "cugraph.Graph"
    vertices: SeriesT


class _CachedState(NamedTuple):
    pairs: DataFrameT  # the edge pairs the state was built from
    in_canonical_order: bool
    state: Union[IgraphShortestPathState, CugraphShortestPathState]


# the dict also holds the row pipeline's bookkeeping, so a value is narrowed when it is read
NativeShortestPathCache = Dict[Hashable, object]


class NativeGraphCache(NativeShortestPathCache):
    """The cache held on a graph. A pickle or deep copy of it is empty: a cuGraph graph cannot be pickled."""

    def __reduce__(self) -> Tuple[Type["NativeGraphCache"], Tuple[()]]:
        return (type(self), ())


NativeState = TypeVar('NativeState', IgraphShortestPathState, CugraphShortestPathState)


def _build_igraph_shortest_path_state(step_pairs: Any, *, directed: bool) -> IgraphShortestPathState:
    import igraph as ig

    sp_frm = list(step_pairs[WALK_FROM_COL])
    sp_to = list(step_pairs[WALK_TO_COL])
    all_nodes = list(dict.fromkeys(sp_frm + sp_to))
    node_index = {n: i for i, n in enumerate(all_nodes)}
    edges = [(node_index[f], node_index[t]) for f, t in zip(sp_frm, sp_to)]
    graph = ig.Graph(n=len(all_nodes), edges=edges, directed=directed)
    self_loop_nodes = {f for f, t in zip(sp_frm, sp_to) if f == t}
    return IgraphShortestPathState(graph, node_index, self_loop_nodes)


def _in_canonical_order(step_pairs: DataFrameT) -> DataFrameT:
    return step_pairs.sort_values(by=[WALK_FROM_COL, WALK_TO_COL]).reset_index(drop=True)


def _get_or_build_cached_state(
    cache: Optional[NativeShortestPathCache],
    key: Optional[Hashable],
    step_pairs: DataFrameT,
    state_type: Type[NativeState],
    build_fn: Callable[[], NativeState],
) -> NativeState:
    """The native state for ``key``, reused only while it was built from exactly these edge pairs, in any order."""
    if cache is None or key is None:
        return build_fn()
    entry = cache.get(key)
    if isinstance(entry, _CachedState) and isinstance(entry.state, state_type):
        kept, state = entry.pairs, entry.state
        if kept.equals(step_pairs):
            return state
        # a device engine may hand back the same pairs in another row order on every call
        if len(kept) == len(step_pairs):
            try:
                if not entry.in_canonical_order:
                    kept = _in_canonical_order(kept)
                    cache[key] = _CachedState(kept, True, state)
                if kept.equals(_in_canonical_order(step_pairs)):
                    return state
            except TypeError:  # ids of mixed types have no order: rebuild
                pass
    state = build_fn()
    # a deep copy: an edit of the bound edges must never reach the pairs we compare against
    cache[key] = _CachedState(step_pairs.copy(), False, state)
    return state


def igraph_shortest_path_distances(
    step_pairs: Any,
    sources: Any,
    targets: Any,
    *,
    min_hops: int = 1,
    max_hops: Optional[int],
    directed: bool,
    cache: Optional[NativeShortestPathCache] = None,
    cache_key: Optional[Hashable] = None,
) -> pd.DataFrame:
    """
    Compute pairwise shortest-path distances using igraph.distances().

    Batches all targets per unique source to avoid redundant BFS.
    Returns a pandas DataFrame with __sp_source__, __sp_target__, __sp_hops__.
    Unreachable, under-min-hops, or over-max-hops pairs get __sp_hops__ = None.
    """
    sources_list = list(sources)
    targets_list = list(targets)

    graph_key = ("igraph", cache_key, directed) if cache_key is not None else None
    g, node_index, self_loop_nodes = _get_or_build_cached_state(
        cache,
        graph_key,
        step_pairs,
        IgraphShortestPathState,
        lambda: _build_igraph_shortest_path_state(step_pairs, directed=directed),
    )
    mode = "out" if directed else "all"

    # Group targets per source to batch igraph.distances() calls
    source_to_targets: dict = {}
    for src, tgt in zip(sources_list, targets_list):
        source_to_targets.setdefault(src, []).append(tgt)

    rows: list = []
    for src, tgts in source_to_targets.items():
        if src not in node_index:
            for tgt in tgts:
                hops = 0 if src == tgt and min_hops == 0 and (max_hops is None or max_hops >= 0) else None
                rows.append((src, tgt, hops))
            continue

        src_idx = node_index[src]
        tgt_idxs = [node_index.get(t, -1) for t in tgts]
        valid_idxs = [i for i in tgt_idxs if i >= 0]

        if valid_idxs:
            # distances() returns [[d(src,t0), d(src,t1), ...]]
            dist_row = g.distances(source=src_idx, target=valid_idxs, mode=mode)[0]
        else:
            dist_row = []

        valid_iter = iter(dist_row)
        for tgt, tgt_idx in zip(tgts, tgt_idxs):
            if tgt_idx < 0:
                hops = 0 if src == tgt and min_hops == 0 and (max_hops is None or max_hops >= 0) else None
                rows.append((src, tgt, hops))
            else:
                d = next(valid_iter)
                # igraph returns float('inf') for unreachable
                if d == float("inf") or d >= 2**31:
                    hops = None
                elif d == 0 and min_hops >= 1 and src == tgt:
                    # igraph trivially returns 0 for src==target; when min_hops>=1
                    # the caller requires at least one edge traversal, so use the
                    # self-loop distance (1) if a self-loop exists, else unreachable.
                    if src in self_loop_nodes and (max_hops is None or max_hops >= 1):
                        hops = 1
                    else:
                        hops = None
                elif d < min_hops:
                    hops = None
                elif max_hops is not None and d > max_hops:
                    hops = None
                else:
                    hops = int(d)
                rows.append((src, tgt, hops))

    return pd.DataFrame(rows, columns=["__sp_source__", "__sp_target__", "__sp_hops__"])


def cugraph_shortest_path_distances(
    step_pairs: Any,
    sources: Any,
    targets: Any,
    *,
    min_hops: int = 1,
    max_hops: Optional[int],
    directed: bool,
    cache: Optional[NativeShortestPathCache] = None,
    cache_key: Optional[Hashable] = None,
) -> Any:
    """
    Compute pairwise shortest-path distances using cugraph.bfs().

    One BFS per unique source node; target lookup is a vectorized cuDF join.
    Returns a cuDF DataFrame with __sp_source__, __sp_target__, __sp_hops__.
    Unreachable, under-min-hops, or over-max-hops pairs get __sp_hops__ = None.
    """
    import cudf
    import cugraph

    def _build_graph() -> CugraphShortestPathState:
        edges_gdf = cudf.DataFrame({
            "src": step_pairs[WALK_FROM_COL],
            "dst": step_pairs[WALK_TO_COL],
        })
        # Cache external IDs so membership matches BFS inputs after graph renumbering.
        graph_vertices = cudf.concat(
            [edges_gdf["src"], edges_gdf["dst"]], ignore_index=True
        ).unique()
        graph = cugraph.Graph(directed=directed)
        graph.from_cudf_edgelist(edges_gdf, source="src", destination="dst")
        return CugraphShortestPathState(graph, graph_vertices)

    graph_key = ("cugraph", cache_key, directed) if cache_key is not None else None
    G, graph_vertices = _get_or_build_cached_state(cache, graph_key, step_pairs, CugraphShortestPathState, _build_graph)

    # Pair table: one row per (source, target) request - stays on GPU
    pair_df = cudf.DataFrame({"__sp_source__": sources, "__sp_target__": targets})

    # Collect unique request sources and their graph-membership mask in bulk.
    unique_sources = pair_df["__sp_source__"].unique()
    source_values = unique_sources.to_arrow().tolist()
    present_sources = set(
        unique_sources[unique_sources.isin(graph_vertices)].to_arrow().tolist()
    )

    # BFS once per present source; missing sources are unreachable, not BFS errors.
    slabs: list = []
    for src in source_values:
        if src not in present_sources:
            source_mask = pair_df["__sp_source__"] == src
            tgts = pair_df["__sp_target__"][source_mask]
            slabs.append(cudf.DataFrame({
                "__sp_source__": cudf.Series([src] * len(tgts), dtype=pair_df["__sp_source__"].dtype),
                "__sp_target__": tgts.reset_index(drop=True),
                "__sp_hops__": cudf.Series([None] * len(tgts), dtype="Int64"),
            }))
            continue

        # cugraph.bfs() does not accept 'directed' with a Graph object;
        # directionality is encoded in Graph(directed=...). Propagate real failures.
        bfs_result = cugraph.bfs(G, start=src)

        # bfs_result columns: vertex, distance, predecessor
        # Join to keep only the targets requested for this source
        tgts_for_src = pair_df.loc[pair_df["__sp_source__"] == src, ["__sp_target__"]]
        merged = gfql_merge_preserve_integer_payloads(tgts_for_src,
            bfs_result[["vertex", "distance"]].rename(columns={"vertex": "__sp_target__", "distance": "__sp_hops__"}),
            on="__sp_target__",
            how="left",
        )
        merged["__sp_source__"] = src
        slabs.append(merged[["__sp_source__", "__sp_target__", "__sp_hops__"]])

    if not slabs:
        return cudf.DataFrame({"__sp_source__": [], "__sp_target__": [], "__sp_hops__": []})

    result = cudf.concat(slabs, ignore_index=True)

    # Apply hop bounds: unreachable (sentinel 2**31-1 or NA), under min, over max → None
    sentinel = 2 ** 31
    hops = result["__sp_hops__"]
    out_of_range = hops.isna() | (hops >= sentinel)
    if min_hops > 0:
        out_of_range = out_of_range | (hops < min_hops)
    if max_hops is not None:
        out_of_range = out_of_range | (hops > max_hops)
    result["__sp_hops__"] = hops.where(~out_of_range, other=None)

    return result


def try_native_shortest_path(
    step_pairs: Any,
    sources: Any,
    targets: Any,
    *,
    min_hops: int = 1,
    max_hops: Optional[int],
    directed: bool,
    engine: Any,
    backend: ShortestPathBackend = "auto",
    cache: Optional[NativeShortestPathCache] = None,
    cache_key: Optional[Hashable] = None,
) -> Optional[Any]:
    """
    Compute shortest-path distances using a native graph library.

    backend controls selection:
    - "auto"    : try cugraph on CUDF engine, igraph on PANDAS engine, return
                  None on failure so caller can fall back to BFS
    - "igraph"  : require igraph; raise ImportError if not available
    - "cugraph" : require cugraph; raise ImportError if not available
    - "bfs"     : skip native backends; return None so caller uses BFS

    Always logs at DEBUG which backend ran (or why it was skipped).
    """
    from graphistry.Engine import Engine as _Engine

    if backend not in ("auto", "bfs", "cugraph", "igraph"):
        raise ValueError(f"unsupported shortest-path backend: {backend!r}")

    if backend == "bfs":
        logger.debug("shortestPath: backend=bfs, skipping native dispatch")
        return None

    if backend == "cugraph" or (backend == "auto" and engine == _Engine.CUDF):
        try:
            result = cugraph_shortest_path_distances(
                step_pairs, sources, targets,
                min_hops=min_hops, max_hops=max_hops, directed=directed,
                cache=cache, cache_key=cache_key,
            )
            logger.debug("shortestPath: backend=cugraph")
            return result
        except ImportError:
            if backend == "cugraph":
                raise
            logger.debug("shortestPath: cugraph not available, falling back to BFS")
            return None
        except Exception as e:
            if backend == "cugraph":
                raise
            logger.debug("shortestPath: cugraph failed (%s), falling back to BFS", e)
            return None

    if backend == "igraph" or backend == "auto":
        try:
            result = igraph_shortest_path_distances(
                step_pairs, sources, targets,
                min_hops=min_hops, max_hops=max_hops, directed=directed,
                cache=cache, cache_key=cache_key,
            )
            logger.debug("shortestPath: backend=igraph")
            return result
        except ImportError:
            if backend == "igraph":
                raise
            logger.debug("shortestPath: igraph not available, falling back to BFS")
            return None
        except Exception as e:
            if backend == "igraph":
                raise
            logger.debug("shortestPath: igraph failed (%s), falling back to BFS", e)
            return None

    return None
