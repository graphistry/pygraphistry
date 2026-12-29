"""Seed-resolution and resident-index helpers shared by the chain specializations
(``chain_specializations/``, ``gfql/lazy/engine/polars/chain_specializations/``) and the Cypher
lanes in ``gfql_fast_paths.py``. This module imports only leaf modules (no back-edge into
``chain.py`` or the specialization packages)."""
# ruff: noqa: E501

from numbers import Integral
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Tuple, TYPE_CHECKING, Union, cast

import pandas as pd

from graphistry.Plottable import Plottable
from graphistry.Engine import Engine, is_polars_series
from graphistry.compute.endpoint_utils import endpoint_isin, endpoint_membership_domain
from .ast import Direction
from .typing import ArrayLike, ArrayNamespace, DataFrameT, FilterDict, ScalarFilterDict, ScalarFilterValue, SeedFilterDict, SeedFilterValue, SeriesT

if TYPE_CHECKING:
    from graphistry.compute.gfql.index.registry import AdjacencyIndex, GfqlIndexRegistry, NodeIdIndex


def _tag_fast_path_aliases(
    res: Plottable,
    alias_n0: Optional[str], alias_e1: Optional[str], alias_n2: Optional[str],
    src: str, dst: str, node: str, direction: Direction,
) -> Plottable:
    """Tag nodes by surviving edge endpoints and mark matching edges."""
    if alias_n0 is None and alias_e1 is None and alias_n2 is None:
        return res
    nodes: Optional[DataFrameT] = res._nodes
    edges: Optional[DataFrameT] = res._edges
    if nodes is None or edges is None:
        return res
    nodes, edges = _tag_fast_path_alias_frames(
        nodes, edges, alias_n0, alias_e1, alias_n2, src, dst, node, direction)
    return res.nodes(nodes).edges(edges)


def _tag_fast_path_alias_frames(
    nodes: DataFrameT, edges: DataFrameT,
    alias_n0: Optional[str], alias_e1: Optional[str], alias_n2: Optional[str],
    src: str, dst: str, node: str, direction: Direction,
) -> Tuple[DataFrameT, DataFrameT]:
    from_col, to_col = (src, dst) if direction == "forward" else (dst, src)
    tagged = _tag_fast_path_aliases_eager(nodes, edges, alias_n0, alias_e1, alias_n2, from_col, to_col, node)
    if tagged is not None:
        return tagged
    from graphistry.Engine import resolve_engine
    engine = resolve_engine("auto", edges)
    node_flags: Dict[str, SeriesT] = {}
    if alias_n0 is not None:
        node_flags[alias_n0] = endpoint_isin(nodes[node], edges[from_col], engine)
    if alias_n2 is not None:
        node_flags[alias_n2] = endpoint_isin(nodes[node], edges[to_col], engine)
    if node_flags:
        colliding_node_flags = [name for name in node_flags if name in nodes.columns]
        new_node_flags = [name for name in node_flags if name not in nodes.columns]
        if colliding_node_flags:
            nodes = nodes.drop(columns=colliding_node_flags)
        nodes = nodes.assign(**node_flags)
        rest = [c for c in nodes.columns if c != node and c not in node_flags]
        nodes = nodes[[node, *new_node_flags, *rest, *colliding_node_flags]].reset_index(drop=True)
    if alias_e1 is not None:
        alias_was_column = alias_e1 in edges.columns
        if alias_was_column:
            edges = edges.drop(columns=[alias_e1])
        edges = edges.assign(**{alias_e1: True})
        if not alias_was_column:
            edges = edges[[alias_e1, *[c for c in edges.columns if c != alias_e1]]]
        edges = edges.reset_index(drop=True)

    return nodes, edges


def _tag_fast_path_aliases_eager(
    nodes: DataFrameT, edges: DataFrameT,
    alias_n0: Optional[str], alias_e1: Optional[str], alias_n2: Optional[str],
    from_col: str, to_col: str, node: str,
) -> Optional[Tuple[DataFrameT, DataFrameT]]:
    """Insert noncolliding alias columns without reordering the whole frame."""
    import numpy as np
    import pandas as pd
    pandas_frames = isinstance(nodes, pd.DataFrame) and isinstance(edges, pd.DataFrame)
    from graphistry.Engine import resolve_engine
    engine = resolve_engine("auto", nodes)
    if not pandas_frames:
        if engine != Engine.CUDF or resolve_engine("auto", edges) != Engine.CUDF:
            return None
    if alias_e1 is not None and alias_e1 in edges.columns:
        return None
    wanted = [a for a in (alias_n0, alias_n2) if a is not None]
    if wanted:
        if any(a in nodes.columns for a in wanted):
            return None
        if len(set(wanted)) != len(wanted):
            return None
        if pandas_frames:
            ids = nodes[node].to_numpy()
            ends = (edges[from_col].to_numpy(), edges[to_col].to_numpy())
            if any(a.dtype.kind not in "iub" or a.dtype != ids.dtype for a in (ids, *ends)):
                return None
        out_nodes = nodes.reset_index(drop=True)
        if out_nodes.columns[0] != node:
            if pandas_frames:
                out_nodes.insert(0, node, out_nodes.pop(node))
            else:
                out_nodes = out_nodes[[node, *[c for c in out_nodes.columns if c != node]]]
        pos = 1
        if alias_n0 is not None:
            seed_ids = endpoint_membership_domain(edges[from_col], engine)
            seed_flags = np.isin(ids, ends[0]) if pandas_frames else nodes[node].isin(seed_ids).reset_index(drop=True)
            out_nodes.insert(pos, alias_n0, seed_flags)
            pos += 1
        if alias_n2 is not None:
            tail_ids = endpoint_membership_domain(edges[to_col], engine)
            tail_flags = np.isin(ids, ends[1]) if pandas_frames else nodes[node].isin(tail_ids).reset_index(drop=True)
            out_nodes.insert(pos, alias_n2, tail_flags)
        nodes = out_nodes
    if alias_e1 is not None:
        out_edges = edges.reset_index(drop=True)
        out_edges.insert(0, alias_e1, True)
        edges = out_edges
    return nodes, edges


def _seeded_seed_filters(fd: Optional[FilterDict], df: DataFrameT, node_id: str) -> Optional[SeedFilterDict]:
    """The scalar gate below, plus membership sets of ids as sorted tuples: on the node-id key the node-id index serves them, on any other column a resident property index does."""
    from graphistry.compute.gfql.index.bindings import _membership_seed_ids
    if not fd:
        return {}
    members = {k: ids for k, v in fd.items() if (ids := _membership_seed_ids(v)) is not None}
    scalars = _seeded_scalar_filters({k: v for k, v in fd.items() if k not in members}, df)
    if scalars is None:
        return None
    cols = set(df.columns)
    if any(k not in cols for k in members):
        return None
    out: SeedFilterDict = dict(scalars)
    out.update({k: tuple(ids) for k, ids in members.items()})
    return out


def _seeded_scalar_filters(fd: Optional[FilterDict], df: DataFrameT) -> Optional[ScalarFilterDict]:
    """Resolve a filter dict to plain scalar column==value pairs, or None to bail
    to the general path. Mirrors filter_by_dict.resolve_filter_column exactly for
    the shapes it accepts: the cypher ``label__X: True`` form maps to ``type``
    equality ONLY when no list-valued ``labels`` column exists (labels-containment
    is not scalar equality) and the frame is not edge-shaped — same precedence as
    the live resolver. Anything else (predicates, non-scalar values, absent
    columns) bails, so the full path keeps its exact semantics incl. E301."""
    from graphistry.compute.filter_by_dict import _looks_like_edge_dataframe
    if not fd:
        return {}
    cols = set(df.columns)
    out: ScalarFilterDict = {}
    for k, v in fd.items():
        if not isinstance(v, (int, float, str, bool)):
            return None  # predicate / non-scalar -> bail to the general path
        if k in cols:
            out[k] = v
        elif (isinstance(k, str) and k.startswith("label__") and v is True
              and "labels" not in cols and "type" in cols
              and not _looks_like_edge_dataframe(df)):
            out["type"] = k[len("label__"):]
        else:
            return None  # labels-list / unknown column -> bail
    return out


def _resident_seed_indexes(
    g: Plottable, nodes_df: DataFrameT, edges_df: DataFrameT,
    node: str, src: str, dst: str, direction: Direction,
) -> Optional[Tuple["NodeIdIndex", "AdjacencyIndex", ArrayNamespace, "Engine"]]:
    """(node_id_index, adjacency_index, xp, engine) when BOTH resident indexes
    validly cover this directed seeded hop on these EXACT frames (fingerprint +
    identity via get_valid), else None — callers keep the scan path, so a stale
    or absent index can never change results, only speed."""
    from graphistry.Engine import Engine
    from graphistry.compute.gfql.index import get_index_policy, get_registry
    from graphistry.compute.gfql.index.registry import EDGE_OUT_ADJ, EDGE_IN_ADJ, NODE_ID
    from graphistry.compute.gfql.index.engine_arrays import array_namespace
    if get_index_policy(g) == "off":
        return None
    registry = get_registry(g)
    if registry.is_empty():
        return None
    engine = _frame_engine(nodes_df)
    if engine is None:
        return None
    kind = EDGE_OUT_ADJ if direction == "forward" else EDGE_IN_ADJ
    engines = [engine]
    if engine == Engine.POLARS:
        # an index built with explicit engine='polars-gpu' serves the same eager
        # polars frames (same numpy sidecars + polars row-gather)
        engines.append(Engine.POLARS_GPU)
    adj = nid = None
    for eng_try in engines:
        adj = registry.get_valid(kind, edges_df, (src, dst), eng_try)
        nid = registry.get_valid(NODE_ID, nodes_df, (node,), eng_try)
        if adj is not None and nid is not None:
            break
    if adj is None or nid is None:
        return None
    xp, _ = array_namespace(engine)
    # get_valid returns the union type; kind selection above guarantees the concrete classes
    return cast("NodeIdIndex", nid), cast("AdjacencyIndex", adj), xp, engine


def _seed_list_as_array(vals: Sequence[ScalarFilterValue], keys: ArrayLike, xp: ArrayNamespace) -> ArrayLike:
    """Convert a Python list once; keep integer ids exact when inference would widen them."""
    try:
        arr = xp.asarray(vals)
    except OverflowError as exc:
        exact = _in_range_integer_keys(vals, keys, xp)
        if exact is None:
            raise ValueError("seed list is not convertible to the index key dtype") from exc
        return exact
    if arr.dtype.kind in "iu":
        return arr
    # Inference turns a list spanning int64 and uint64 into float64 or object, which merges ids.
    exact = _in_range_integer_keys(vals, keys, xp)
    if exact is not None:
        return exact
    # A bool or a NumPy float in the list: the float array inference built has already merged large ids.
    if arr.dtype.kind == "f" and any(isinstance(val, Integral) and abs(int(val)) > 2**53 for val in vals):
        raise ValueError("seed list is not convertible to the index key dtype")
    return arr


def _in_range_integer_keys(vals: Sequence[ScalarFilterValue], keys: ArrayLike, xp: ArrayNamespace) -> Optional[ArrayLike]:
    import numpy as np

    if keys.dtype.kind not in "iu":
        return None
    ints: List[int] = []
    for val in vals:
        if isinstance(val, Integral) and not isinstance(val, bool):
            ints.append(int(val))
        elif isinstance(val, float):
            if val.is_integer():  # a fraction, inf or nan equals no integer key
                ints.append(int(val))
        else:
            return None
    bounds = np.iinfo(keys.dtype)
    return xp.asarray([val for val in ints if bounds.min <= val <= bounds.max], dtype=keys.dtype)


def _ids_to_key_array(
    vals: Union["SeriesT", Sequence[Any]], keys: ArrayLike, xp: ArrayNamespace,
) -> Optional[ArrayLike]:
    """Values (python list / Series / array) -> deduped backend array in the index
    key dtype, nulls dropped (null ids never link — matching the scan path's
    dropna semantics). None when the cast is not value-safe (mismatched families
    like str-vs-int decline to the scan path rather than risk false matches)."""
    try:
        cudf_series = 'cudf' in str(type(vals).__module__)
        if cudf_series:
            vals = vals.dropna() if vals.null_count else vals  # type: ignore[union-attr]  # cudf Series by module check
            raw = vals.values  # type: ignore[union-attr]  # device array; to_numpy() raises on nulls + round-trips host
        elif is_polars_series(vals):
            # Nullable integers become floats in NumPy unless nulls are removed first.
            raw = (vals.drop_nulls() if vals.null_count() else vals).to_numpy()
        elif isinstance(vals, pd.Series):
            vals = vals.dropna()
            dtype = vals.dtype
            raw = vals.to_numpy(dtype=f"{dtype.kind}{dtype.itemsize}") if dtype.kind in "iu" else vals.to_numpy()
        elif hasattr(vals, "to_numpy"):
            raw = vals.to_numpy()
        else:
            raw = _seed_list_as_array(vals, keys, xp)
        arr = xp.asarray(raw)
        if arr.dtype.kind == "f":
            arr = arr[~xp.isnan(arr)]
        if arr.dtype.kind not in "iuf" or keys.dtype.kind not in "iuf":
            return None  # numeric id families only: object/str ids keep the scan path (null-object semantics)
        if arr.dtype != keys.dtype:
            if arr.dtype.kind == "f" and keys.dtype.kind in "iu":
                # Never widen integer keys to float: it merges ids >= 2^53.
                bits = 8 * keys.dtype.itemsize
                low = float(-(1 << (bits - 1))) if keys.dtype.kind == "i" else 0.0
                high = float(1 << (bits - 1)) if keys.dtype.kind == "i" else float(1 << bits)
                bounded = ~(arr < low) & (arr < high)
                cast = xp.where(bounded, arr, arr.dtype.type(0)).astype(keys.dtype)
                arr = cast[bounded & (cast.astype(arr.dtype) == arr)]
            elif arr.dtype.kind in "iu" and keys.dtype.kind == "f":
                # Keep only integers exactly representable in the float key dtype.
                as_float = arr.astype(keys.dtype)
                bits = 8 * arr.dtype.itemsize
                low = float(-(1 << (bits - 1))) if arr.dtype.kind == "i" else 0.0
                high = float(1 << (bits - 1)) if arr.dtype.kind == "i" else float(1 << bits)
                bounded = ~(as_float < low) & (as_float < high)
                back = xp.where(bounded, as_float, keys.dtype.type(0)).astype(arr.dtype)
                arr = as_float[bounded & (back == arr)]
            else:
                common = xp.promote_types(arr.dtype, keys.dtype)
                if arr.dtype.kind in "iu" and keys.dtype.kind in "iu" and common.kind == "f":
                    # int64<->uint64 -> float64 collapses ids >= 2^53; scan compares exactly, so decline.
                    return None
                arr = arr.astype(common)
        if cudf_series and int(arr.shape[0]) <= 1:
            return arr.copy()
        from graphistry.compute.gfql.index.engine_arrays import sorted_unique
        return sorted_unique(xp, arr)
    except (TypeError, ValueError):
        return None


def _index_node_rows(
    nid: "NodeIdIndex", ids: Union["SeriesT", Sequence[Any]],
    xp: ArrayNamespace, engine: "Engine", nodes_df: DataFrameT,
    preserve_input_order: bool = False,
) -> Optional[DataFrameT]:
    """Node rows whose id is in ``ids`` via the resident node-id index (positional
    gather; row order is id-sorted, covered by the value-identical contract)."""
    from graphistry.compute.gfql.index.lookup import lookup_node_rows
    from graphistry.compute.gfql.index.engine_arrays import _take_index_rows
    arr = _ids_to_key_array(ids, nid.keys_sorted, xp)
    if arr is None:
        return None
    positions = lookup_node_rows(nid, arr, xp)
    return _take_index_rows(nodes_df, xp.sort(positions) if preserve_input_order else positions, engine, nid)


def _frame_engine(df: DataFrameT) -> Optional["Engine"]:
    """The engine whose frame type ``df`` is, or None for anything the indexes do not cover."""
    from graphistry.Engine import Engine, is_polars_df
    mod = str(type(df).__module__)
    if is_polars_df(df):
        return Engine.POLARS
    if 'cudf' in mod:
        return Engine.CUDF
    if mod.startswith('pandas'):
        return Engine.PANDAS
    return None


def _resident_node_id_index(
    g: Plottable, nodes_df: DataFrameT, node: str,
) -> Optional[Tuple["NodeIdIndex", ArrayNamespace, "Engine"]]:
    """(node_id_index, xp, engine) when a valid resident node-id index covers this exact
    node frame, else None (no adjacency index required: a node-only lookup needs none)."""
    from graphistry.Engine import Engine
    from graphistry.compute.gfql.index import get_index_policy, get_registry
    from graphistry.compute.gfql.index.registry import NODE_ID, NodeIdIndex
    from graphistry.compute.gfql.index.engine_arrays import array_namespace
    if get_index_policy(g) == "off":
        return None
    registry = get_registry(g)
    if registry.is_empty():
        return None
    engine = _frame_engine(nodes_df)
    if engine is None:
        return None
    engines = [engine, Engine.POLARS_GPU] if engine == Engine.POLARS else [engine]
    for eng_try in engines:
        nid = registry.get_valid(NODE_ID, nodes_df, (node,), eng_try)
        if isinstance(nid, NodeIdIndex):
            xp, _ = array_namespace(engine)
            return nid, xp, engine
    return None


def _take_cudf_property_seed_rows(
    registry: "GfqlIndexRegistry", nodes_df: DataFrameT,
    n0f: Mapping[str, SeedFilterValue], rows: ArrayLike, engine: "Engine",
) -> DataFrameT:
    """Use the trusted gather only when every covering index owns this frame."""
    from graphistry.compute.gfql.index.engine_arrays import _take_index_rows, take_rows

    relevant = [index for column, index in registry.property_indexes("nodes").items() if column in n0f]
    n_rows = len(nodes_df)
    if relevant and all(index.source_ref is nodes_df and index.fingerprint[0] == n_rows for index in relevant):
        return _take_index_rows(nodes_df, rows, engine, relevant[0])
    return take_rows(nodes_df, rows, engine)


def _seed_rows_via_prop_index_frame(
    g: Plottable, nodes_df: DataFrameT, n0f: Mapping[str, SeedFilterValue], engine: "Engine",
    *, record_property_decision: bool = False,
) -> Optional[DataFrameT]:
    """Candidate seed rows through a resident node PROPERTY index covering one of the
    scalar predicates, else None (the caller re-applies the whole filter either way)."""
    from graphistry.compute.gfql.index import get_index_policy, get_registry
    from graphistry.compute.gfql.index.bindings import (
        _seed_rows_via_property_index as _prop_rows,
    )
    from graphistry.compute.gfql.index.engine_arrays import array_namespace, take_rows
    policy = get_index_policy(g)
    if policy == "off":
        return None
    registry = get_registry(g)
    if registry.is_empty() or not registry.node_prop_cols():
        return None
    xp, _ = array_namespace(engine)
    rows = _prop_rows(registry, nodes_df, n0f, engine, xp, policy=policy, record_decision=record_property_decision)
    if rows is None:
        return None
    if engine == Engine.CUDF and int(rows.shape[0]) > 1:
        return _take_cudf_property_seed_rows(registry, nodes_df, n0f, rows, engine)
    return take_rows(nodes_df, rows, engine)


SeedRowsHow = Literal["node_id_index", "property_index", "scan"]
SeededReturn = Tuple[DataFrameT, DataFrameT, DataFrameT, bool]


def _seed_node_rows(
    g: Plottable, nodes_df: DataFrameT, n0f: Mapping[str, SeedFilterValue], node: str,
    nid_ctx: Optional[Tuple["NodeIdIndex", ArrayNamespace, "Engine"]],
    filter_dict: Optional[FilterDict] = None,
    *, record_property_decision: bool = False,
) -> Tuple[DataFrameT, SeedRowsHow]:
    """Rows matching the scalar seed filter: node-id index when the predicate is on the
    binding column, else a resident property index, else a scan. The canonical filter
    (``filter_dict`` as written, or the resolved scalars) is re-applied to the candidates,
    so every branch keeps the full path's typed-error and comparison semantics."""
    from graphistry.compute.gfql.index.bindings import _filter_frame
    indexed = _seed_node_rows_from_index(
        g, nodes_df, n0f, node, nid_ctx, filter_dict, record_property_decision=record_property_decision,
    )
    if indexed is not None:
        return indexed
    engine = _frame_engine(nodes_df)
    if engine is None:
        raise TypeError(f"unsupported node frame type {type(nodes_df).__name__}")
    return _filter_frame(nodes_df, filter_dict if filter_dict is not None else dict(n0f), engine), "scan"


def _index_answered_cudf_integral_membership(
    seed: DataFrameT, effective: FilterDict, n0f: Mapping[str, SeedFilterValue],
) -> bool:
    """Check the bounded integral membership shortcut without filtering rows."""
    from graphistry.compute.predicates.is_in import IsIn
    import numpy as np

    (column, value), = effective.items()
    if column in n0f and column in seed.columns and isinstance(n0f[column], tuple):
        dtype = seed[column].dtype
        if isinstance(dtype, np.dtype) and dtype.kind in "iu":
            members = value.options if type(value) is IsIn else value if type(value) in (list, tuple) else None
            if members is not None and 1 <= len(members) <= 1024:
                bounds = np.iinfo(dtype)
                ints = [member for member in members if type(member) is int and bounds.min <= member <= bounds.max]
                return len(ints) == len(members) and tuple(sorted(set(ints))) == n0f[column]
    return False


def _seed_node_rows_from_index(
    g: Plottable, nodes_df: DataFrameT, n0f: Mapping[str, SeedFilterValue], node: str,
    nid_ctx: Optional[Tuple["NodeIdIndex", ArrayNamespace, "Engine"]],
    filter_dict: Optional[FilterDict] = None,
    *, record_property_decision: bool = False,
) -> Optional[Tuple[DataFrameT, SeedRowsHow]]:
    from graphistry.compute.gfql.index.bindings import _filter_frame
    engine = _frame_engine(nodes_df)
    if engine is None:
        raise TypeError(f"unsupported node frame type {type(nodes_df).__name__}")
    seed: Optional[DataFrameT] = None
    how: SeedRowsHow = "scan"
    if nid_ctx is not None and node in n0f:
        nid, xp, idx_engine = nid_ctx
        seed_val = n0f[node]
        seed = _index_node_rows(nid, list(seed_val) if isinstance(seed_val, tuple) else [seed_val], xp, idx_engine, nodes_df)
        if seed is not None:
            how = "node_id_index"
    if seed is None:
        seed = _seed_rows_via_prop_index_frame(
            g, nodes_df, n0f, engine, record_property_decision=record_property_decision,
        )
        if seed is not None:
            how = "property_index"
    if seed is None:
        return None
    effective: FilterDict = filter_dict if filter_dict is not None else dict(n0f)
    if _index_answered_whole_filter(effective, n0f):
        return seed, how
    if (engine == Engine.CUDF and len(effective) == 1 and len(n0f) == 1
            and _index_answered_cudf_integral_membership(seed, effective, n0f)):
        return seed, how
    verified = _verify_scalar_filters_on_hit(seed, n0f, engine)
    if verified is not None:
        return verified, how
    return _filter_frame(seed, effective, engine), how


def _verify_scalar_filters_on_hit(
    seed: DataFrameT, n0f: Mapping[str, SeedFilterValue], engine: "Engine",
) -> Optional[DataFrameT]:
    """Check residual equalities on index hits, preserving typed filter errors."""
    from graphistry.Engine import Engine
    from graphistry.compute.exceptions import ErrorCode, GFQLSchemaError
    if engine == Engine.POLARS:
        from graphistry.compute.gfql.lazy.engine.polars.predicates import _filter_small_equalities
        return _filter_small_equalities(seed, n0f)
    from graphistry.compute.filter_by_dict import _is_numeric_dtype_safe, _is_string_dtype_safe, _pandas_eq_scalar
    if engine not in (Engine.PANDAS, Engine.CUDF) or len(seed) == 0 or not n0f:
        return seed if len(seed) == 0 else None
    import pandas as pd
    single_pandas = engine == Engine.PANDAS and len(seed) == 1
    scalar_match = True
    mask = None
    for col, val in n0f.items():
        if col not in seed.columns or isinstance(val, (list, tuple, set)):
            return None
        col_dtype = seed[col].dtype
        if _is_numeric_dtype_safe(col_dtype) and isinstance(val, str):
            raise GFQLSchemaError(
                ErrorCode.E302, f'Type mismatch: column "{col}" is numeric but filter value is string',
                field=col, value=val, column_type=str(col_dtype), suggestion=f'Use a numeric value like {col}=123')
        if _is_string_dtype_safe(col_dtype) and isinstance(val, (int, float)) and not isinstance(val, bool):
            raise GFQLSchemaError(
                ErrorCode.E302, f'Type mismatch: column "{col}" is string but filter value is numeric',
                field=col, value=val, column_type=str(col_dtype), suggestion=f'Use a string value like {col}="value"')
        if single_pandas and isinstance(val, (str, int, float, bool)):
            value = seed[col].array[0]
            if value is None or value is pd.NA:
                scalar_match = False
                continue
            if col_dtype.kind in "biuf" or isinstance(value, str):
                scalar_match = scalar_match and bool(value == val)
                continue
        hit = _pandas_eq_scalar(seed[col], val)
        mask = hit if mask is None else (mask & hit)
    if not scalar_match:
        return seed.iloc[:0]
    if mask is None:
        return seed
    if engine == Engine.CUDF and mask.null_count:
        mask = mask.fillna(False)
    all_match = mask.all(skipna=False)
    if all_match is not pd.NA and bool(all_match):
        return seed
    return seed[mask]


def _index_answered_whole_filter(effective: FilterDict, n0f: Mapping[str, SeedFilterValue]) -> bool:
    """Whether one unrewritten equality was fully answered by the index."""
    if len(effective) != 1 or len(n0f) != 1:
        return False
    (col, val), = effective.items()
    return col in n0f and n0f[col] is val


def _record_native_seed_lane(
    nodes_df: DataFrameT, *, seam: str, reason: str, hop_count: int, public_seed_scan: bool,
    served: bool = True, seed_graph: Optional[Plottable] = None,
    seed_filter: Optional[Mapping[str, object]] = None,
) -> None:
    """gfql_explain step for a native op-list lane: served from a resident index, or declined to the scan."""
    from graphistry.compute.gfql.index.api import _record_indexed_traversal
    engine = _frame_engine(nodes_df)
    if engine is None:
        return
    _record_indexed_traversal(
        seam=seam, engine=engine, served=served, reason=reason, hop_count=hop_count,
        public_seed_scan=public_seed_scan,
        hop_details=[{"hop": 1}] if hop_count else None,
        seed_graph=seed_graph, seed_filter=seed_filter)


def _index_edge_positions(
    adj: "AdjacencyIndex", ids: Union["SeriesT", Sequence[Any]],
    xp: ArrayNamespace, preserve_input_order: bool = False,
) -> Optional[ArrayLike]:
    """Edge ROW POSITIONS incident to ``ids``, before any frame is built."""
    from graphistry.compute.gfql.index.lookup import lookup_edge_rows
    arr = _ids_to_key_array(ids, adj.keys_sorted, xp)
    if arr is None:
        return None
    rows, _ = lookup_edge_rows(adj, arr, xp)
    return xp.sort(rows) if preserve_input_order else rows


def _index_edge_rows(
    adj: "AdjacencyIndex", ids: Union["SeriesT", Sequence[Any]],
    xp: ArrayNamespace, engine: "Engine", edges_df: DataFrameT,
    preserve_input_order: bool = False,
) -> Optional[DataFrameT]:
    """Edge rows incident to ``ids`` on the indexed side via the CSR adjacency
    (searchsorted gather; replaces the O(E) isin scan)."""
    from graphistry.compute.gfql.index.engine_arrays import _take_index_rows
    positions = _index_edge_positions(adj, ids, xp, preserve_input_order)
    if positions is None:
        return None
    return _take_index_rows(edges_df, positions, engine, adj)
