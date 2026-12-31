"""GFQL physical index registry — immutable, fingerprinted sidecars.

The registry holds typed indexes (adjacency CSR, node-id) keyed by ``kind``. It
is attached to a Plottable as a private attribute and travels with it. Because
PyGraphistry is pure-functional, an index is only valid for the exact frame it
was built over; a cheap structural fingerprint (object id + length + bindings +
engine) detects when ``.edges()``/``.nodes()`` rebinding has invalidated it, in
which case the planner treats the index as absent (a safe miss, never a wrong
answer).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Dict, Literal, Mapping, Optional, Tuple, Union, cast

from graphistry.Engine import Engine
from graphistry.compute.typing import DataFrameT, DType, IndexT, SeriesT
from .types import AdjacencyIndexKind, ArrayLike, IndexBackend, IndexKind

# Index kinds (v1). Property/label/type indexes share this registry shape later.
EDGE_OUT_ADJ: AdjacencyIndexKind = "edge_out_adj"
EDGE_IN_ADJ: AdjacencyIndexKind = "edge_in_adj"
NODE_ID: IndexKind = "node_id"
NODE_PROP: IndexKind = "node_prop"
EDGE_PROP: IndexKind = "edge_prop"
NODE_TYPE_SEGMENT: IndexKind = "node_type_segment"

ADJ_KINDS: Tuple[AdjacencyIndexKind, ...] = (EDGE_OUT_ADJ, EDGE_IN_ADJ)
ALL_KINDS: Tuple[IndexKind, ...] = (
    EDGE_OUT_ADJ, EDGE_IN_ADJ, NODE_ID, NODE_PROP, EDGE_PROP, NODE_TYPE_SEGMENT,
)

FrameFingerprint = Tuple[int, Tuple[str, ...], str]


def frame_fingerprint(df: DataFrameT, cols: Tuple[str, ...], engine: Engine) -> FrameFingerprint:
    """Cheap O(1) structural fingerprint of the frame an index is built over: length
    + bound columns + engine. This is a SECONDARY guard; the primary validity check
    is object IDENTITY (``source_ref is df``, see ``get_valid``). We deliberately do
    NOT use ``id(df)`` here — a GC'd frame's id can be recycled by a new same-shape
    frame, which `id`-equality would accept (stale index → wrong answer). Holding
    a strong ref + identity is recycle-proof. (Pure-functional rebind via
    ``.edges()``/``.nodes()`` yields a new object → identity miss → safe scan.)"""
    try:
        n = int(df.shape[0]) if df is not None else -1
    except Exception:
        n = -1
    return (n, tuple(cols), engine.value)


@dataclass(frozen=True)
class AdjacencyIndex:
    """CSR adjacency over edge **row positions**, keyed by one endpoint.

    Lookup of a frontier of ids is O(F log U + result) via searchsorted +
    vectorized range expansion — sublinear in E, never a full edge scan.
    """
    kind: AdjacencyIndexKind  # EDGE_OUT_ADJ | EDGE_IN_ADJ
    key_col: str              # endpoint we key on (src for out, dst for in)
    other_col: str            # opposite endpoint (the neighbor we emit)
    edge_id_col: Optional[str]  # edge-id binding if present (else row pos == id)
    keys_sorted: ArrayLike    # distinct key ids, ascending (len U)  [array]
    group_offsets: ArrayLike  # CSR offsets into row_positions (len U+1) [array]
    row_positions: ArrayLike  # non-null-link edge positions grouped by key (len <= E)
    other_values: ArrayLike   # original-row neighbors (len E); only row_positions are valid
    backend: IndexBackend     # 'numpy' | 'cupy'
    engine: Engine
    fingerprint: FrameFingerprint = field(compare=False, default=(-1, (), ""))
    source_ref: Optional[DataFrameT] = field(compare=False, default=None)  # the indexed frame (identity guard)
    n_edges: int = 0
    n_keys: int = 0
    name: Optional[str] = None


@dataclass(frozen=True)
class NodeIdIndex:
    """Sorted node-id -> node row position (find seed/endpoint rows fast)."""
    key_col: str
    keys_sorted: ArrayLike
    row_positions: ArrayLike
    backend: IndexBackend
    engine: Engine
    fingerprint: FrameFingerprint = field(compare=False, default=(-1, (), ""))
    source_ref: Optional[DataFrameT] = field(compare=False, default=None)  # the indexed frame (identity guard, I5)
    n_nodes: int = 0
    name: Optional[str] = None


@dataclass(frozen=True)
class NodePropIndex:
    """Sorted PROPERTY value -> frame row positions (CSR, duplicates allowed).

    The secondary index: a seed predicate on a non-key column (``{id: 42}`` where
    the graph's node id is some other column) otherwise costs a full node scan.
    Unlike :class:`NodeIdIndex` this keeps ALL rows per key in CSR form, so
    non-unique properties are indexable — the caller applies any residual
    predicates to the gathered candidates, so results are identical either way.
    """
    key_col: str
    keys_sorted: ArrayLike    # distinct values, ascending (len U)
    group_offsets: ArrayLike  # CSR offsets into row_positions (len U+1)
    row_positions: ArrayLike  # node row indices grouped by value (len N)
    backend: IndexBackend
    engine: Engine
    fingerprint: FrameFingerprint = field(compare=False, default=(-1, (), ""))
    source_ref: Optional[DataFrameT] = field(compare=False, default=None)
    string_keys: Optional[SeriesT] = field(compare=False, default=None)  # native sorted text dictionary
    category_keys: Optional[IndexT] = field(compare=False, default=None)  # native category code dictionary
    timestamp_dtype: Optional[DType] = field(compare=False, default=None)
    n_nodes: int = 0  # historical field name: row count of the node OR edge frame
    n_keys: int = 0
    name: Optional[str] = None
    min_group_count: int = 0  # smallest stored CSR bucket; zero for empty/legacy indexes
    string_key_positions: Optional[Mapping[str, int]] = field(compare=False, default=None)
    string_key_positions_bytes: int = 0


ColStatsRole = Literal["nodes", "edges"]
PROPERTY_ROLES: Tuple[Tuple[IndexKind, ColStatsRole], ...] = ((NODE_PROP, "nodes"), (EDGE_PROP, "edges"))


@dataclass(frozen=True)
class CategoryIndex:
    """Low-cardinality column -> per-row integer code, for scalar-equality predicates.

    A label or edge-type predicate (``{label__Person: True}``, ``{type: "KNOWS"}``)
    is answered on gathered candidate rows by comparing their codes to the code of
    the wanted value, which is one array gather instead of a frame filter. Built at
    the same load-time point as the other indexes, and reported the same way.

    ``codes`` is aligned with the frame's rows. ``value_codes`` maps each distinct
    non-null value to its code. Nulls ARE indexed, under a reserved code that is never
    handed out for a queried value, so a null row matches no scalar predicate -- which
    is what the canonical filter does. A value absent from the mapping matches no row,
    but only when it is the same Python type as the column's values; a cross-type
    scalar is the engine's coercion question and the lookup declines.
    """
    role: ColStatsRole
    column: str
    codes: ArrayLike
    value_codes: Mapping[object, int]
    backend: IndexBackend
    engine: Engine
    fingerprint: FrameFingerprint = field(compare=False, default=(-1, (), ""))
    source_ref: Optional[DataFrameT] = field(compare=False, default=None)
    n_rows: int = 0

#: The value side of a type partition: the groupby key that the single scalar
#: equality of a typed pattern names -- a relationship type or label name
#: (``str``), a numeric type code (``int``), or a ``label__X`` flag (``bool``).
#: ``bool`` needs no separate member: Python types it as a subtype of ``int``.
#: It is admitted DELIBERATELY, since ``(a:Person)`` lowers to
#: ``{"label__Person": True}``. One consequence is load-bearing: ``True == 1``
#: and they hash alike, so a bool-keyed and an int-keyed partition of the SAME
#: column are the same registry key. That is unreachable in practice (a column
#: is bool-dtyped or int-dtyped, not both) and harmless where it is reachable
#: (a query asking ``flag == 1`` of a bool column does select the True rows).
PartitionValue = Union[str, int, bool]


@dataclass(frozen=True)
class ColStatsFact:
    """VERIFIED per-column facts over the exact bound frame (min/max/null count,
    integer-dtype flag). Same identity+fingerprint validity contract as the
    indexes; consumers must use facts CONSERVATIVELY: a fact can prove a
    property of any row subset that upper-bounds it (subset bounds lie within
    full-frame bounds; zero nulls on the frame means zero nulls on any subset),
    and an insufficient fact means fall back to the scan -- never decline."""
    role: ColStatsRole
    column: str
    min_val: Optional[Union[int, float]]
    max_val: Optional[Union[int, float]]
    null_count: int
    is_integer: bool
    engine: Engine
    n_unique: Optional[int] = None  # computed for the nodes role only (interval proofs)
    # Per-type partition facts: (type_column, type_value) restricts the fact to the
    # rows where type_column == type_value; None/None = whole frame. A partition
    # fact upper-bounds any FURTHER-filtered subset of that partition, same
    # conservative direction as whole-frame facts.
    type_column: Optional[str] = None
    type_value: Optional[PartitionValue] = None
    fingerprint: FrameFingerprint = field(compare=False, default=(-1, (), ""))
    source_ref: Optional[DataFrameT] = field(compare=False, default=None)


@dataclass(frozen=True)
class DegreeFact:
    """Precomputed in/out degree over the exact bound edge frame, optionally
    restricted to one relationship type.

    Why this exists: the two-hop count kernel spends its time in an O(E)
    ``bincount`` + gather over every edge. With degrees precomputed the same
    answer is ``dot(indeg, outdeg)`` -- O(N). Measured at board scale (2.4M edges,
    107k nodes) that is 6.76ms of query work versus 0.046ms.

    STALENESS IS A WRONG ANSWER HERE, which is new. A stale min/max fact costs a
    scan; a stale DEGREE fact returns a confidently incorrect count. So the
    identity+fingerprint contract is not an optimization guard on this type -- it
    is the correctness guard, and ``get_degree_valid`` refuses on any mismatch.

    ``indeg``/``outdeg`` are indexed by node id MINUS ``lo``, so the arrays cover
    the dense interval [lo, hi] the kernel already proves; ids outside it cannot
    be represented, which is why a fact is only built for a dense domain.
    """
    src_col: str
    dst_col: str
    indeg: ArrayLike
    outdeg: ArrayLike
    lo: int
    hi: int
    backend: IndexBackend
    engine: Engine
    #: ``|{e : src(e) == dst(e)}|``; None = unknown, which consumers must not read as 0.
    self_loops: Optional[int] = None
    type_column: Optional[str] = None
    type_value: Optional[PartitionValue] = None
    fingerprint: FrameFingerprint = field(compare=False, default=(-1, (), ""))
    source_ref: Optional[DataFrameT] = field(compare=False, default=None)


@dataclass(frozen=True)
class EndpointRowsFact:
    """Node ROW POSITION of each edge's endpoints, aligned with the edge frame.

    A traversal reaches an endpoint as an id and then needs that node's row to read
    its properties, which is a search of the whole node key array once per hop.
    Resolving both endpoints once at build time turns every one of those into a
    gather. Declines to build when any endpoint id is missing from the node index,
    so a row here always denotes a real node.

    Validity spans BOTH frames: the rows are edge values resolved through the node
    index, so editing either frame invalidates the fact.
    """
    src_col: str
    dst_col: str
    node_col: str
    src_rows: ArrayLike
    dst_rows: ArrayLike
    backend: IndexBackend
    engine: Engine
    edges_fingerprint: FrameFingerprint = field(compare=False, default=(-1, (), ""))
    nodes_fingerprint: FrameFingerprint = field(compare=False, default=(-1, (), ""))
    edges_ref: Optional[DataFrameT] = field(compare=False, default=None)
    nodes_ref: Optional[DataFrameT] = field(compare=False, default=None)


@dataclass(frozen=True)
class TemporalTextFact:
    """Whether a String column holds Cypher temporal-constructor text, per column.

    The projection guard that asks this question scans the projected rows every time.
    A projection that copies a column verbatim inherits the column's own answer, so
    resolving it once at build time turns the guard into a lookup. Only ever used to
    DECLINE a fast path, so a missing fact costs a scan, never an answer.
    """
    role: ColStatsRole
    verdicts: Mapping[str, bool]
    engine: Engine
    fingerprint: FrameFingerprint = field(compare=False, default=(-1, (), ""))
    source_ref: Optional[DataFrameT] = field(compare=False, default=None)


@dataclass(frozen=True)
class GfqlIndexRegistry:
    """Immutable kind -> index map. ``with_index`` / ``without`` return copies."""
    indexes: Dict[IndexKind, Union[AdjacencyIndex, NodeIdIndex]] = field(default_factory=dict)
    typed_adjacencies: Dict[Tuple[str, PartitionValue, AdjacencyIndexKind], AdjacencyIndex] = field(default_factory=dict)
    # Unlike typed edge sidecars (per-value instances of adjacency kinds), these row-position facts keyed (column, value) need their own kind and selective drop.
    node_type_segments: Dict[Tuple[str, PartitionValue], NodePropIndex] = field(default_factory=dict)
    # Property indexes are keyed by COLUMN, not kind: a graph may carry several.
    node_props: Dict[str, NodePropIndex] = field(default_factory=dict)
    edge_props: Dict[str, NodePropIndex] = field(default_factory=dict)
    # Column-stat facts keyed by (role, column, type_column, type_value); the
    # whole-frame fact uses (role, column, None, None). See ColStatsFact.
    col_stats: Dict[Tuple[str, str, Optional[str], Optional[PartitionValue]], ColStatsFact] = field(default_factory=dict)
    # Degree facts keyed by (src, dst, type_column, type_value); see DegreeFact.
    degrees: Dict[Tuple[str, str, Optional[str], Optional[PartitionValue]], DegreeFact] = field(default_factory=dict)
    # Category indexes keyed by (role, column); see CategoryIndex.
    categories: Dict[Tuple[ColStatsRole, str], "CategoryIndex"] = field(default_factory=dict)
    # Endpoint row positions keyed by (src, dst, node id); see EndpointRowsFact.
    endpoint_rows: Dict[Tuple[str, str, str], "EndpointRowsFact"] = field(default_factory=dict)
    # Temporal-constructor-text verdicts keyed by role; see TemporalTextFact.
    temporal_text: Dict[ColStatsRole, "TemporalTextFact"] = field(default_factory=dict)

    def with_index(self, kind: IndexKind, index: Union[AdjacencyIndex, NodeIdIndex]) -> "GfqlIndexRegistry":
        new = dict(self.indexes)
        new[kind] = index
        return replace(self, indexes=new)

    def with_typed_adjacency(
        self, column: str, value: PartitionValue, index: AdjacencyIndex,
    ) -> "GfqlIndexRegistry":
        typed = dict(self.typed_adjacencies)
        typed[(column, value, index.kind)] = index
        return replace(self, typed_adjacencies=typed)

    def get_typed_adjacency_valid(
        self, column: str, value: PartitionValue, kind: AdjacencyIndexKind,
        edges: DataFrameT, src: str, dst: str, engine: Engine,
    ) -> Optional[AdjacencyIndex]:
        index = self.typed_adjacencies.get((column, value, kind))
        if index is None or index.engine != engine or index.source_ref is not edges:
            return None
        expected = (src, dst) if kind == EDGE_OUT_ADJ else (dst, src)
        if (index.key_col, index.other_col) != expected:
            return None
        cols = tuple(sorted({src, dst, column}))
        if index.fingerprint != frame_fingerprint(edges, cols, engine):
            return None
        return index

    def with_node_segment(
        self, column: str, value: PartitionValue, index: "NodePropIndex",
    ) -> "GfqlIndexRegistry":
        segments = dict(self.node_type_segments)
        segments[(column, value)] = index
        return replace(self, node_type_segments=segments)

    def get_node_segment_valid(
        self, column: str, value: PartitionValue,
        nodes: Optional[DataFrameT], engine: Engine,
    ) -> Optional["NodePropIndex"]:
        """Live node type segment for (column, value), or None.

        A miss (never built, stale frame, foreign engine) declines to the scan —
        never a wrong answer. Residency matters for parity: an EMPTY segment is a
        real zero-row answer, distinct from an absent one."""
        index = self.node_type_segments.get((column, value))
        if index is None or nodes is None or index.engine != engine:
            return None
        if index.source_ref is not None and index.source_ref is not nodes:
            return None
        if index.fingerprint != frame_fingerprint(nodes, (column,), engine):
            return None
        return index

    def with_node_prop(self, column: str, index: "NodePropIndex") -> "GfqlIndexRegistry":
        props = dict(self.node_props)
        props[column] = index
        return replace(self, node_props=props)

    def property_indexes(self, role: ColStatsRole) -> Mapping[str, NodePropIndex]:
        return self.node_props if role == "nodes" else self.edge_props

    def with_property(self, role: ColStatsRole, column: str, index: NodePropIndex) -> "GfqlIndexRegistry":
        props = dict(self.property_indexes(role))
        props[column] = index
        return replace(self, node_props=props) if role == "nodes" else replace(self, edge_props=props)

    def get_property_valid(
        self, role: ColStatsRole, column: str, df: Optional[DataFrameT], engine: Engine,
    ) -> Optional[NodePropIndex]:
        idx = self.property_indexes(role).get(column)
        if idx is None or df is None or idx.engine != engine:
            return None
        if idx.source_ref is not None and idx.source_ref is not df:
            return None
        if idx.fingerprint != frame_fingerprint(df, (column,), engine):
            return None
        return idx

    def without_property(self, role: ColStatsRole, column: Optional[str] = None) -> "GfqlIndexRegistry":
        props = dict(self.property_indexes(role)) if column is not None else {}
        if column is not None:
            props.pop(column, None)
        return replace(self, node_props=props) if role == "nodes" else replace(self, edge_props=props)

    def with_degrees(self, fact: DegreeFact) -> "GfqlIndexRegistry":
        d = dict(self.degrees)
        d[(fact.src_col, fact.dst_col, fact.type_column, fact.type_value)] = fact
        return replace(self, degrees=d)

    def get_degree_valid(
        self, src_col: str, dst_col: str, df: Optional[DataFrameT], engine: Engine,
        type_column: Optional[str] = None, type_value: Optional[PartitionValue] = None,
    ) -> Optional["DegreeFact"]:
        """The degree fact, only while it still matches the live frame + engine.

        Unlike the col-stat facts, a miss here is not merely a lost optimization
        and a stale hit is not merely slow -- it is a wrong count. Every guard is
        therefore refusal, never best-effort."""
        fact = self.degrees.get((src_col, dst_col, type_column, type_value))
        if fact is None or df is None or fact.engine != engine:
            return None
        if fact.source_ref is not None and fact.source_ref is not df:
            return None
        cols = tuple(sorted({src_col, dst_col} | ({type_column} if type_column else set())))
        if fact.fingerprint != frame_fingerprint(df, cols, engine):
            return None
        return fact

    def without_degrees(self) -> "GfqlIndexRegistry":
        return replace(self, degrees={})

    def with_col_stats(self, fact: ColStatsFact) -> "GfqlIndexRegistry":
        stats = dict(self.col_stats)
        stats[(fact.role, fact.column, fact.type_column, fact.type_value)] = fact
        return replace(self, col_stats=stats)

    def get_col_stats_valid(
        self, role: ColStatsRole, column: str, df: Optional[DataFrameT], engine: Engine,
        type_column: Optional[str] = None, type_value: Optional[PartitionValue] = None,
    ) -> Optional[ColStatsFact]:
        """The fact for (role, column[, type partition]), only while it still matches
        the live frame + engine (same identity/fingerprint contract as ``get_valid``).

        A partition fact's validity depends on the type column too -- editing it
        re-partitions the frame -- so its fingerprint spans both columns."""
        fact = self.col_stats.get((role, column, type_column, type_value))
        if fact is None or df is None or fact.engine != engine:
            return None
        if fact.source_ref is not None and fact.source_ref is not df:
            return None
        cols = (column,) if type_column is None else tuple(sorted({column, type_column}))
        if fact.fingerprint != frame_fingerprint(df, cols, engine):
            return None
        return fact

    def without_col_stats(self) -> "GfqlIndexRegistry":
        return replace(self, col_stats={})

    def with_category(self, index: "CategoryIndex") -> "GfqlIndexRegistry":
        categories = dict(self.categories)
        categories[(index.role, index.column)] = index
        return replace(self, categories=categories)

    def get_category_valid(
        self, role: ColStatsRole, column: str, df: Optional[DataFrameT], engine: Engine
    ) -> Optional["CategoryIndex"]:
        """The category index for (role, column) while it still matches the live frame.

        Same identity + fingerprint contract as the other indexes: a stale hit here
        would answer a predicate against codes for a frame that no longer exists.
        """
        index = self.categories.get((role, column))
        if index is None or df is None or index.engine != engine:
            return None
        if index.source_ref is not None and index.source_ref is not df:
            return None
        if index.fingerprint != frame_fingerprint(df, (column,), engine):
            return None
        return index

    def category_cols(self, role: ColStatsRole) -> Tuple[str, ...]:
        return tuple(sorted(column for indexed_role, column in self.categories if indexed_role == role))

    def without_categories(self) -> "GfqlIndexRegistry":
        return replace(self, categories={})

    def with_endpoint_rows(self, fact: "EndpointRowsFact") -> "GfqlIndexRegistry":
        facts = dict(self.endpoint_rows)
        facts[(fact.src_col, fact.dst_col, fact.node_col)] = fact
        return replace(self, endpoint_rows=facts)

    def get_endpoint_rows_valid(
        self, src_col: str, dst_col: str, node_col: str,
        edges: Optional[DataFrameT], nodes: Optional[DataFrameT], engine: Engine,
    ) -> Optional["EndpointRowsFact"]:
        """The endpoint-row fact while it still matches BOTH live frames.

        A stale hit would point at rows of a node frame that no longer exists, so
        both identities and both fingerprints are checked, never one.
        """
        fact = self.endpoint_rows.get((src_col, dst_col, node_col))
        if fact is None or edges is None or nodes is None or fact.engine != engine:
            return None
        if fact.edges_ref is not None and fact.edges_ref is not edges:
            return None
        if fact.nodes_ref is not None and fact.nodes_ref is not nodes:
            return None
        edge_cols = tuple(sorted({src_col, dst_col}))
        if fact.edges_fingerprint != frame_fingerprint(edges, edge_cols, engine):
            return None
        if fact.nodes_fingerprint != frame_fingerprint(nodes, (node_col,), engine):
            return None
        return fact

    def without_endpoint_rows(self) -> "GfqlIndexRegistry":
        return replace(self, endpoint_rows={})

    def with_temporal_text(self, fact: "TemporalTextFact") -> "GfqlIndexRegistry":
        facts = dict(self.temporal_text)
        facts[fact.role] = fact
        return replace(self, temporal_text=facts)

    def get_temporal_text_valid(
        self, role: ColStatsRole, df: Optional[DataFrameT], engine: Engine
    ) -> Optional["TemporalTextFact"]:
        fact = self.temporal_text.get(role)
        if fact is None or df is None or fact.engine != engine:
            return None
        if fact.source_ref is not None and fact.source_ref is not df:
            return None
        if fact.fingerprint != frame_fingerprint(df, tuple(sorted(fact.verdicts)), engine):
            return None
        return fact

    def without_node_segments(
        self, column: Optional[str] = None, value: Optional[PartitionValue] = None,
    ) -> "GfqlIndexRegistry":
        segments = dict(self.node_type_segments)
        if column is None:
            segments.clear()
        else:
            if value is None:
                segments = {key: idx for key, idx in segments.items() if key[0] != column}
            else:
                segments.pop((column, value), None)
        return replace(self, node_type_segments=segments)

    def without_temporal_text(self) -> "GfqlIndexRegistry":
        return replace(self, temporal_text={})

    def node_prop_cols(self) -> Tuple[str, ...]:
        return tuple(sorted(self.node_props.keys()))

    def get_node_prop_valid(
        self, column: str, df: Optional[DataFrameT], engine: Engine
    ) -> Optional["NodePropIndex"]:
        """The property index for ``column``, only while it still matches the live
        frame + engine (same identity/fingerprint contract as ``get_valid``)."""
        return self.get_property_valid("nodes", column, df, engine)

    def without(self, kind: IndexKind) -> "GfqlIndexRegistry":
        if kind in (NODE_PROP, EDGE_PROP):
            return self.without_property("nodes" if kind == NODE_PROP else "edges")
        if kind == NODE_TYPE_SEGMENT:
            return self.without_node_segments()
        new = dict(self.indexes)
        new.pop(kind, None)
        typed = (
            {key: index for key, index in self.typed_adjacencies.items() if key[2] != kind}
            if kind in ADJ_KINDS else self.typed_adjacencies
        )
        return replace(self, indexes=new, typed_adjacencies=typed)

    def without_node_prop(self, column: str) -> "GfqlIndexRegistry":
        props = dict(self.node_props)
        props.pop(column, None)
        return replace(self, node_props=props)

    def rebind_edges(self, new_edges: DataFrameT, old_edges: DataFrameT) -> "GfqlIndexRegistry":
        """Migrate the EDGE adjacency/property indexes' identity guard from ``old_edges`` to
        ``new_edges``.

        Caller contract: ``new_edges`` was derived FROM ``old_edges`` by a transform
        that preserves the indexed src/dst columns by value (same rows, same order) —
        e.g. a shallow copy that merely ADDS an unrelated column. The chain executor
        does exactly this when it attaches its synthetic per-edge id (chain.py), which
        otherwise breaks the ``source_ref is df`` identity guard and forces a full
        scan. The CSR arrays stay valid (row positions unchanged); we only swap the
        strong-ref so ``get_valid`` recognizes the live frame. NODE_ID is left
        untouched (node materialization may legitimately change node rows).

        ENFORCED engine-portably, and BOTH halves are required:

        1. LINEAGE — the index must still be VALID for ``old_edges``, the
           exact ``get_valid`` contract (identity + fingerprint + engine). Without
           this a caller launders a stale index onto a frame the index was never
           built over: after a user's ordinary ``g.edges(other_frame)`` the identity
           guard has already missed, yet a same-row-count frame re-passes the
           structural check below — silent wrong answers on both engines, including
           a plain ``df.sort_values`` permutation of the SAME edge set. An index that
           fails this is NOT ours to discard (it still describes its own frame — e.g.
           a foreign-engine index, or the user's pre-rebind frame): it is left in
           place, un-migrated, so ``get_valid`` misses it on the new frame (safe scan)
           while ``show_indexes``/``gfql_explain`` can still report it as resident and
           stale rather than absent.
        2. STRUCTURE — ``new_edges`` must still match the index's fingerprint (row
           count + bound cols + engine) and actually carry the indexed columns. Here
           the caller DID own the index and broke its own derivation contract, so the
           entry is DROPPED (safe miss -> scan) rather than re-pointed.

        Value-level preservation across the derivation remains the caller's promise —
        checking it would be the O(E) scan this path exists to avoid — but the caller
        can now only make that promise about a frame the index was demonstrably live
        for."""
        new = dict(self.indexes)
        for kind in (EDGE_OUT_ADJ, EDGE_IN_ADJ):
            idx = new.get(kind)
            if idx is None:
                continue
            if not isinstance(idx, AdjacencyIndex):  # defensive; also narrows for mypy
                new.pop(kind, None)
                continue
            cols = tuple(idx.fingerprint[1])
            # Only an index that is LIVE for the frame being augmented may migrate.
            if not (
                idx.source_ref is not None
                and idx.source_ref is old_edges
                and self.get_valid(kind, old_edges, cols, idx.engine) is idx
            ):
                continue  # someone else's lineage -> leave untouched (get_valid will miss)
            ok = idx.fingerprint == frame_fingerprint(new_edges, cols, idx.engine)
            if ok:
                try:
                    colnames = set(new_edges.columns)
                    ok = idx.key_col in colnames and idx.other_col in colnames
                except Exception:
                    ok = False
            if ok:
                new[kind] = replace(idx, source_ref=new_edges)
            else:
                new.pop(kind, None)
        props = dict(self.edge_props)
        for column, prop in self.edge_props.items():
            if prop.source_ref is not old_edges or self.get_property_valid("edges", column, old_edges, prop.engine) is not prop:
                continue
            if column in new_edges.columns and prop.fingerprint == frame_fingerprint(new_edges, (column,), prop.engine):
                props[column] = replace(prop, source_ref=new_edges)
            else:
                props.pop(column, None)
        typed = dict(self.typed_adjacencies)
        for (column, value, kind), index in self.typed_adjacencies.items():
            key = (column, value, kind)
            src, dst = (index.key_col, index.other_col) if kind == EDGE_OUT_ADJ else (index.other_col, index.key_col)
            if self.get_typed_adjacency_valid(
                column, value, kind, old_edges, src, dst, index.engine,
            ) is not index:
                continue
            cols = tuple(index.fingerprint[1])
            valid_structure = set(cols).issubset(set(new_edges.columns)) and (
                index.fingerprint == frame_fingerprint(new_edges, cols, index.engine)
            )
            if not valid_structure:
                typed.pop(key, None)
            else:
                typed[key] = replace(index, source_ref=new_edges)
        return replace(self, indexes=new, edge_props=props, typed_adjacencies=typed)

    def get(self, kind: IndexKind) -> Optional[Union[AdjacencyIndex, NodeIdIndex]]:
        return self.indexes.get(kind)

    def has(self, kind: IndexKind) -> bool:
        return kind in self.indexes

    def kinds(self) -> Tuple[IndexKind, ...]:
        return cast(Tuple[IndexKind, ...], tuple(sorted(self.indexes.keys())))

    def is_empty(self) -> bool:
        return (
            not self.indexes
            and not self.typed_adjacencies
            and not self.node_type_segments
            and not self.node_props
            and not self.edge_props
            and not self.col_stats
            and not self.degrees
            and not self.categories
            and not self.endpoint_rows
            and not self.temporal_text
        )

    def get_valid(self, kind: IndexKind, df: DataFrameT, cols: Tuple[str, ...], engine: Engine) -> Optional[Union[AdjacencyIndex, NodeIdIndex]]:
        """Return the index for ``kind`` only if its fingerprint still matches the
        live frame + engine; else None (treat as absent)."""
        idx = self.indexes.get(kind)
        if idx is None:
            return None
        if idx.engine != engine:
            return None
        # Primary: object IDENTITY — recycle-proof, since the index holds a strong
        # ref so the frame's id can't be reused while indexed. `is` on a rebound frame
        # is False → safe miss. (source_ref None only for legacy/hand-built indexes.)
        if idx.source_ref is not None and idx.source_ref is not df:
            return None
        if idx.fingerprint != frame_fingerprint(df, cols, engine):
            return None
        return idx


def index_nbytes(
    idx: Union[AdjacencyIndex, NodeIdIndex, "NodePropIndex", "CategoryIndex", "EndpointRowsFact"],
) -> int:
    """Approximate resident memory of an index's sidecar arrays (bytes).

    Every array-carrying structure must be listed here: what this misses is what the
    pay-as-you-go memory signal under-reports.
    """
    total = 0
    for attr in ("keys_sorted", "group_offsets", "row_positions", "other_values",
                 "codes", "src_rows", "dst_rows"):
        arr = getattr(idx, attr, None)
        if arr is not None:
            total += int(getattr(arr, "nbytes", 0))
    if isinstance(idx, NodePropIndex) and idx.string_keys is not None:
        if idx.engine in (Engine.POLARS, Engine.POLARS_GPU):
            import polars as pl
            native_keys = cast(  # hygiene-ok: explicit-cast -- index.engine proves this engine-polymorphic SeriesT is a Polars Series
                "pl.Series", idx.string_keys,
            )
            total += int(native_keys.estimated_size())
        else:
            total += int(idx.string_keys.memory_usage(index=False, deep=True))
    if isinstance(idx, NodePropIndex):
        total += idx.string_key_positions_bytes
    if isinstance(idx, NodePropIndex) and idx.category_keys is not None:
        total += int(idx.category_keys.memory_usage(deep=True))
    return total


EMPTY_REGISTRY = GfqlIndexRegistry()
