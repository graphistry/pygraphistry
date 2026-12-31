"""Shared internal types for GFQL physical indexes."""
from __future__ import annotations

from graphistry.Engine import Engine, EngineAbstract
from typing import TYPE_CHECKING, Any, Dict, FrozenSet, List, Literal, Mapping, Optional, Set, Tuple, TypedDict, Union

import numpy as np
import pandas as pd

from graphistry.compute.typing import ArrayLike, ArrayNamespace, DataFrameT

if TYPE_CHECKING:
    from graphistry.compute.predicates.ASTPredicate import ASTPredicate

IndexKind = Literal[
    "edge_out_adj", "edge_in_adj", "node_id", "node_prop", "edge_prop",
    "node_type_segment",
]
#: Build-time facts that `show_indexes` reports but that are not registry `indexes`.
SidecarFactKind = Literal["category", "endpoint_rows", "temporal_text"]
AdjacencyIndexKind = Literal["edge_out_adj", "edge_in_adj"]
IndexBackend = Literal["numpy", "cupy"]
HopDirection = Literal["forward", "reverse", "undirected"]
EdgeIndexDirection = Literal["forward", "reverse", "both"]

FrameLike = DataFrameT


#: The fast paths that report engagement. Closed by construction -- a new path
#: must be added here, which is what stops a typo silently recording a decision
#: nobody can assert on.
FastPathName = Literal[
    "single_hop_grouped_aggregate", "two_hop_count", "seeded_lazy_converging",
    "seeded_lazy_two_hop", "seeded_three_hop", "lazy_hop_rows",
    "seeded_typed_hop", "seeded_node_lookup",
    "single_node_grouped_aggregate",
    "rows_bindings_skip_traversal", "point_rows_scan", "edge_where_semijoin",
    "binding_order_insensitive",
    "row_finish_aggregate_fused",
    "q2_scheduled_precollect",
    "seed_first_edge_restriction",
    "destination_first_edge_restriction",
    "hop_open_endpoint",
    "hop_single_pass",
    "binding_open_node",
    "two_hop_ball",
]

#: What the executor holds at the fast-path seam: post-parse but NOT yet narrowed
#: to a Literal. Named so the widening is deliberate and in one place.
TraceEngine = Union[Engine, EngineAbstract, str]

#: Outcome of one column-stat fact consult; each needs a different fix.
ColStatsOutcomeName = Literal["served", "absent", "stale", "insufficient"]
IndexPath = Literal["scan", "index", "facts"]  # "facts": a column-stat fact answered it
CpuLookupPath = Literal["arrow", "pandas_fallback", "vids"]
MatrixBuildPath = Literal["ewise_add", "coo_2e", "coo_directed"]
IndexDecisionCode = Literal[
    "policy_off",
    "no_resident_index",
    "not_index_coverable",
    "missing_graph_columns",
    "index_build_declined",
    "scan_cost",
    "index_selected",
    "engine_mismatch",
    "index_path_unavailable",
    # column-stat fact consults (see record_col_stats_decision); the cases are
    # separated because their fixes differ -- build them / rebuild after a
    # rebind / the fact cannot prove what the plan needs / a scan was skipped.
    "col_stats_absent",
    "col_stats_stale",
    "col_stats_insufficient",
    "col_stats_served",
]


# One column's constraint in an ``edge_match``/filter dict — exactly the runtime shapes
# ``filter_by_dict`` accepts: a plain scalar equality (python or numpy scalar), an
# ASTPredicate, a membership collection (isin), or a nested dict. ``EdgeMatch`` is the
# full dict; ``SimpleEqualityEdgeMatch`` is the scalar-equalities-only subset that the
# index path accelerates (see ``is_simple_equality_edge_match``, a TypeGuard for it).
ScalarMatchValue = Union[str, int, float, bool, None, np.generic]
EdgeMatchValue = Union[
    ScalarMatchValue, "ASTPredicate",
    List[Any], Tuple[Any, ...], Set[Any], FrozenSet[Any], Dict[str, Any],
    "pd.Index", "pd.Series",
]
EdgeMatch = Mapping[str, EdgeMatchValue]
SimpleEqualityEdgeMatch = Mapping[str, ScalarMatchValue]


class IndexTraceStep(TypedDict, total=False):
    op: str
    operation: str
    seam: str
    direction: HopDirection
    hops: Optional[int]
    hop_count: int
    policy: str
    engine: str
    served: bool
    reason: str
    public_seed_scan: bool
    hop_details: List[Dict[str, Any]]
    frontier_n: int
    path: IndexPath
    decision_reason: str
    decision_code: IndexDecisionCode
    replayed_after: str
    index_kind: IndexKind
    n_keys: int
    seed_deg_sum: Optional[int]
    est_result_rows: Optional[int]
    threshold_frac: float
    node_segments: Dict[str, str]
    # column-stat fact consults
    role: str
    column: str
    type_column: Optional[str]
    type_value: Optional[object]
    # CPU graph-plugin conversion metadata (e.g. CALL graphistry.graphblas.*)
    plugin: str
    lookup_path: CpuLookupPath
    fallback_reason: Optional[str]
    node_dtype: str
    source_dtype: str
    destination_dtype: str
    matrix_build_path: MatrixBuildPath
    pairs_materialized: bool


IndexTrace = List[IndexTraceStep]
