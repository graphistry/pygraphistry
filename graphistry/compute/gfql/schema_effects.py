"""Internal schema-effect propagation for graph-growing GFQL calls.

This module is deliberately private while typed-schema inference, Arrow
boundaries, remote transport, and graph-value planning settle. It updates a
bound public ``GraphSchema`` after graph-growing calls succeed, so later local
validation sees properties written by earlier operations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, Iterable, Mapping, Optional, Sequence, Tuple, cast

from typing_extensions import Literal

from graphistry.utils._output_column import resolve_output_column
from graphistry.plugins.networkit import NETWORKIT_REGISTRY as _NETWORKIT_REGISTRY
from graphistry.Plottable import Plottable
from graphistry.compute.gfql.ir.types import LogicalType, ScalarType
from graphistry.plugins.scipy._registry import scipy_output_column_types, scipy_result_kind
from graphistry.schema import EdgeType, GraphSchema, NodeType
from graphistry.plugins.graphblas._registry import (
    SCALAR_BOOL_OUTPUTS as _GRAPHBLAS_SCALAR_BOOL_OUTPUTS,
    SCALAR_FLOAT_OUTPUTS as _GRAPHBLAS_SCALAR_FLOAT_OUTPUTS,
    SCALAR_INT_OUTPUTS as _GRAPHBLAS_SCALAR_INT_OUTPUTS,
    algorithm_column_types as _graphblas_column_types,
    algorithm_output_columns as _graphblas_output_columns,
    algorithm_result_kind as _graphblas_result_kind,
    algorithm_schema_columns as _graphblas_schema_columns,
)


SchemaEffectConfidence = Literal["declared", "inferred", "observed", "user_refined"]
SchemaEffectUpdateMap = Mapping[str, Mapping[str, LogicalType]]

_CONFIDENCE_VALUES: FrozenSet[str] = frozenset(
    ("declared", "inferred", "observed", "user_refined")
)


@dataclass(frozen=True)
class SchemaEffect:
    """Private graph-schema delta for graph-growing transforms.

    The shape mirrors the typed-schema research model but remains internal.
    Initial call integrations only use property additions; ``updates`` and
    ``drops`` are included now so effect records have stable internal semantics
    before public exposure is considered.
    """

    requires: Optional[GraphSchema] = None
    adds_node_properties: Mapping[str, LogicalType] = field(default_factory=dict)
    adds_edge_properties: Mapping[str, LogicalType] = field(default_factory=dict)
    updates: SchemaEffectUpdateMap = field(default_factory=dict)
    drops: Tuple[str, ...] = ()
    replace_node_properties: Optional[Mapping[str, LogicalType]] = None
    replace_edge_properties: Optional[Mapping[str, LogicalType]] = None
    clear_node_labels: bool = False
    replace_edge_types: bool = False
    node_id_column: Optional[str] = None
    confidence: SchemaEffectConfidence = "declared"

    def __post_init__(self) -> None:
        if self.confidence not in _CONFIDENCE_VALUES:
            raise ValueError(
                "SchemaEffect.confidence must be one of "
                f"{tuple(sorted(_CONFIDENCE_VALUES))}; got {self.confidence!r}"
            )


_INT32 = ScalarType("int32")
_INT64 = ScalarType("int64")
_FLOAT64 = ScalarType("float64")
_STRING = ScalarType("string")

_NODE_FLOAT_ALGS: FrozenSet[str] = frozenset(
    (
        "authority_score",
        "betweenness",
        "betweenness_centrality",
        "closeness",
        "closeness_centrality",
        "constraint",
        "degree_centrality",
        "eigenvector_centrality",
        "harmonic_centrality",
        "hub_score",
        "hits",
        "katz_centrality",
        "pagerank",
        "personalized_pagerank",
    )
)
_NODE_INT_ALGS: FrozenSet[str] = frozenset(
    (
        "articulation_points",
        "clusters",
        "community_edge_betweenness",
        "community_fastgreedy",
        "community_infomap",
        "community_label_propagation",
        "community_leading_eigenvector",
        "community_leiden",
        "community_multilevel",
        "community_optimal_modularity",
        "community_spinglass",
        "community_walktrap",
        "connected_components",
        "core_number",
        "coreness",
        "ecg",
        "leiden",
        "louvain",
        "spectralBalancedCutClustering",
        "spectralModularityMaximizationClustering",
        "strongly_connected_components",
        "triangles",
    )
)
_NODE_STRING_ALGS: FrozenSet[str] = frozenset(("bfs", "bfs_edges", "shortest_path", "sssp"))
_EDGE_FLOAT_ALGS: FrozenSet[str] = frozenset(
    (
        "edge_betweenness_centrality",
        "jaccard",
        "jaccard_w",
        "overlap",
        "overlap_coefficient",
        "overlap_w",
        "sorensen",
        "sorensen_coefficient",
        "sorensen_w",
    )
)
_CUGRAPH_EDGE_DEFAULT_COLUMNS: Mapping[str, str] = {
    "batched_ego_graphs": "unknown",
    "edge_betweenness_centrality": "betweenness_centrality",
    "jaccard": "jaccard_coeff",
    "jaccard_w": "jaccard_coeff",
    "overlap": "overlap_coeff",
    "overlap_coefficient": "overlap_coefficient",
    "overlap_w": "overlap_coeff",
    "sorensen": "sorensen_coeff",
    "sorensen_coefficient": "sorensen_coeff",
    "sorensen_w": "sorensen_coeff",
}


def _typed_properties(columns: Iterable[str], logical_type: LogicalType) -> Dict[str, LogicalType]:
    return {str(column): logical_type for column in columns if str(column)}


def _property_type_for_algorithm(algorithm: Optional[str], *, table: Literal["nodes", "edges"]) -> LogicalType:
    if algorithm is None:
        return _STRING
    if table == "edges":
        return _FLOAT64 if algorithm in _EDGE_FLOAT_ALGS else _STRING
    if algorithm in _NODE_FLOAT_ALGS:
        return _FLOAT64
    if algorithm in _NODE_INT_ALGS:
        return _INT64
    if algorithm in _NODE_STRING_ALGS:
        return _STRING
    return _STRING


def schema_effect_for_call(function: str, params: Mapping[str, Any]) -> Optional[SchemaEffect]:
    """Return an internal effect for a successful safelisted ``call(...)``."""
    if function == "get_degrees":
        return SchemaEffect(
            adds_node_properties={
                str(params.get("col", "degree")): _INT32,
                str(params.get("degree_in", "degree_in")): _INT32,
                str(params.get("degree_out", "degree_out")): _INT32,
            },
            confidence="declared",
        )
    if function == "get_indegrees":
        return SchemaEffect(
            adds_node_properties={str(params.get("col", "degree_in")): _INT32},
            confidence="declared",
        )
    if function == "get_outdegrees":
        return SchemaEffect(
            adds_node_properties={str(params.get("col", "degree_out")): _INT32},
            confidence="declared",
        )
    if function == "compute_cugraph":
        algorithm = params.get("alg")
        if not isinstance(algorithm, str):
            return None
        if algorithm in _CUGRAPH_EDGE_DEFAULT_COLUMNS:
            out_col = resolve_output_column(
                cast(Optional[str], params.get("out_col")),
                _CUGRAPH_EDGE_DEFAULT_COLUMNS[algorithm],
            )
            return SchemaEffect(
                adds_edge_properties={
                    str(out_col): _property_type_for_algorithm(algorithm, table="edges")
                },
                confidence="declared",
            )
        out_col = resolve_output_column(cast(Optional[str], params.get("out_col")), algorithm)
        properties = {str(out_col): _property_type_for_algorithm(algorithm, table="nodes")}
        if algorithm == "hits":
            properties["authorities"] = _FLOAT64
        return SchemaEffect(adds_node_properties=properties, confidence="declared")
    if function == "compute_igraph":
        algorithm = params.get("alg")
        if not isinstance(algorithm, str):
            return None
        out_col = resolve_output_column(cast(Optional[str], params.get("out_col")), algorithm)
        return SchemaEffect(
            adds_node_properties={
                str(out_col): _property_type_for_algorithm(algorithm, table="nodes")
            },
            confidence="declared",
        )
    if function == "compute_scipy":
        algorithm = params.get("alg", "pagerank")
        if not isinstance(algorithm, str):
            return None
        result_kind = scipy_result_kind(algorithm)
        if result_kind == "graph_only":
            return SchemaEffect(confidence="declared")
        out_col_param = params.get("out_col")
        if out_col_param is not None and not isinstance(out_col_param, str):
            return None
        type_map = {"int64": _INT64, "float64": _FLOAT64}
        output_types = {
            column: type_map[type_name]
            for column, type_name in scipy_output_column_types(algorithm, out_col_param).items()
        }
        if result_kind == "edge":
            return SchemaEffect(adds_edge_properties=output_types, confidence="declared")
        if result_kind == "node":
            return SchemaEffect(adds_node_properties=output_types, confidence="declared")
        return None
    if function == "compute_pagerank":
        out_col_param = params.get("out_col")
        if out_col_param is not None and not isinstance(out_col_param, str):
            return None
        out_col = resolve_output_column(out_col_param, "pagerank")
        return SchemaEffect(
            adds_node_properties={out_col: _FLOAT64},
            confidence="declared",
        )
    if function == "compute_graphblas":
        algorithm = params.get("alg")
        if not isinstance(algorithm, str):
            return None
        out_col_param = params.get("out_col")
        if out_col_param is not None and not isinstance(out_col_param, str):
            return None
        try:
            node_columns, edge_columns = _graphblas_schema_columns(algorithm, out_col_param)
            column_types = _graphblas_column_types(algorithm, out_col_param)
        except (KeyError, ValueError):
            return None
        type_map = {
            "bool": ScalarType("bool"),
            "float64": _FLOAT64,
            "int64": _INT64,
            "string": _STRING,
        }
        node_properties = {column: type_map[column_types[column]] for column in node_columns}
        edge_properties = {column: type_map[column_types[column]] for column in edge_columns}
        scalar = (
            algorithm in _GRAPHBLAS_SCALAR_BOOL_OUTPUTS
            or algorithm in _GRAPHBLAS_SCALAR_FLOAT_OUTPUTS
            or algorithm in _GRAPHBLAS_SCALAR_INT_OUTPUTS
        )
        if scalar:
            return SchemaEffect(
                adds_node_properties={
                    column: logical_type
                    for column, logical_type in node_properties.items()
                    if column != "__graph_metric__"
                },
                replace_node_properties=node_properties,
                replace_edge_properties={},
                clear_node_labels=True,
                replace_edge_types=True,
                node_id_column="__graph_metric__",
                confidence="declared",
            )
        return SchemaEffect(
            adds_node_properties=node_properties,
            adds_edge_properties=edge_properties,
            replace_edge_properties=edge_properties if edge_columns else None,
            replace_edge_types=bool(edge_columns),
            confidence="declared",
        )
    if function == "compute_networkit":
        algorithm = params.get("alg")
        if not isinstance(algorithm, str) or algorithm not in _NETWORKIT_REGISTRY:
            return None
        out_col_param = params.get("out_col")
        if out_col_param is not None and not isinstance(out_col_param, str):
            return None
        out_col = resolve_output_column(out_col_param, algorithm)
        if _NETWORKIT_REGISTRY[algorithm].row_kind == "edge":
            return SchemaEffect(
                adds_edge_properties={out_col: _FLOAT64},
                confidence="declared",
            )
        return SchemaEffect(
            adds_node_properties={
                out_col: _INT64
                if _NETWORKIT_REGISTRY[algorithm].value_type == "int64"
                else _FLOAT64
            },
            confidence="declared",
        )
    return None


def schema_effect_for_procedure_output(
    *,
    backend: str,
    algorithm: Optional[str],
    row_kind: str,
    value_columns: Sequence[str],
) -> Optional[SchemaEffect]:
    """Return an internal effect for a successful Cypher graph-write procedure."""
    if backend == "degree":
        return SchemaEffect(
            adds_node_properties={
                "degree": _INT32,
                "degree_in": _INT32,
                "degree_out": _INT32,
            },
            confidence="declared",
        )
    if backend == "scipy":
        if algorithm is None:
            return None
        result_kind = scipy_result_kind(algorithm)
        if result_kind == "graph_only":
            return SchemaEffect(confidence="declared")
        if not value_columns:
            return None
        type_names = tuple(scipy_output_column_types(algorithm).values())
        if len(type_names) != len(value_columns):
            return None
        type_map = {"int64": _INT64, "float64": _FLOAT64}
        output_types = {
            value_columns[index]: type_map[type_names[index]]
            for index in range(len(value_columns))
        }
        if row_kind == "edge":
            return SchemaEffect(
                adds_edge_properties=output_types,
                confidence="declared",
            )
        if row_kind in {"node", "node_or_graph"}:
            return SchemaEffect(
                adds_node_properties=output_types,
                confidence="declared",
            )
        return None
    if backend == "graphblas":
        if algorithm is None:
            return None
        try:
            graphblas_column_types = _graphblas_column_types(algorithm)
            kind = _graphblas_result_kind(algorithm)
        except (KeyError, ValueError):
            return None
        if kind == "graph_only":
            return SchemaEffect(
                replace_node_properties={},
                replace_edge_properties={},
                clear_node_labels=True,
                replace_edge_types=True,
                confidence="declared",
            )
        result_columns = _graphblas_output_columns(algorithm)
        if len(result_columns) != len(value_columns):
            return None
        output_types = {
            value_columns[index]: ScalarType(graphblas_column_types[result_columns[index]])
            for index in range(len(value_columns))
        }
        if (
            algorithm in _GRAPHBLAS_SCALAR_BOOL_OUTPUTS
            or algorithm in _GRAPHBLAS_SCALAR_FLOAT_OUTPUTS
            or algorithm in _GRAPHBLAS_SCALAR_INT_OUTPUTS
        ):
            return SchemaEffect(
                adds_node_properties=output_types,
                replace_node_properties={"__graph_metric__": _STRING, **output_types},
                replace_edge_properties={},
                clear_node_labels=True,
                replace_edge_types=True,
                node_id_column="__graph_metric__",
                confidence="declared",
            )
        return SchemaEffect(
            adds_edge_properties=output_types if row_kind == "edge" else {},
            replace_edge_properties=output_types if row_kind == "edge" else None,
            replace_edge_types=row_kind == "edge",
            adds_node_properties=output_types if row_kind in {"node", "node_or_graph"} else {},
            confidence="declared",
        )
    if not value_columns:
        return None
    if row_kind == "edge":
        return SchemaEffect(
            adds_edge_properties=_typed_properties(
                value_columns,
                _property_type_for_algorithm(algorithm, table="edges"),
            ),
            confidence="declared",
        )
    if row_kind in {"node", "node_or_graph"}:
        output_type = _property_type_for_algorithm(algorithm, table="nodes")
        return SchemaEffect(
            adds_node_properties=_typed_properties(value_columns, output_type),
            confidence="declared",
        )
    return None


def apply_schema_effect(schema: GraphSchema, effect: SchemaEffect) -> GraphSchema:
    """Apply an internal effect to a public ``GraphSchema`` snapshot."""
    node_types = tuple(
        _apply_node_properties(
            node_type,
            effect.adds_node_properties,
            replacement=effect.replace_node_properties,
            clear_labels=effect.clear_node_labels,
        )
        for node_type in schema.node_types
    )
    edge_types = tuple(
        _apply_edge_properties(
            edge_type,
            effect.adds_edge_properties,
            replacement=effect.replace_edge_properties,
        )
        for edge_type in schema.edge_types
    ) if not effect.replace_edge_types else ()
    return GraphSchema(
        node_types=node_types,
        edge_types=edge_types,
        strict=schema.strict,
        node_id_column=effect.node_id_column or schema.node_id_column,
        edge_source_column=schema.edge_source_column,
        edge_destination_column=schema.edge_destination_column,
    )


def apply_call_schema_effect(
    input_graph: Plottable,
    result_graph: Plottable,
    function: str,
    params: Mapping[str, Any],
) -> Plottable:
    return apply_graph_schema_effect(
        input_graph,
        result_graph,
        schema_effect_for_call(function, params),
    )


def apply_graph_schema_effect(
    input_graph: Plottable,
    result_graph: Plottable,
    effect: Optional[SchemaEffect],
) -> Plottable:
    if effect is None:
        return result_graph
    bound_schema = getattr(input_graph, "_gfql_schema", None)
    if not isinstance(bound_schema, GraphSchema):
        return result_graph

    filtered_effect = _filter_effect_to_result_columns(result_graph, effect)
    if (
        not filtered_effect.adds_node_properties
        and not filtered_effect.adds_edge_properties
        and filtered_effect.replace_node_properties is None
        and filtered_effect.replace_edge_properties is None
        and not filtered_effect.clear_node_labels
        and not filtered_effect.replace_edge_types
    ):
        return result_graph

    return result_graph.bind(schema=apply_schema_effect(bound_schema, filtered_effect))


def _apply_node_properties(
    node_type: NodeType,
    additions: Mapping[str, LogicalType],
    *,
    replacement: Optional[Mapping[str, LogicalType]] = None,
    clear_labels: bool = False,
) -> NodeType:
    if not additions and replacement is None and not clear_labels:
        return node_type
    properties = dict(node_type.properties) if replacement is None else dict(replacement)
    for name, logical_type in additions.items():
        properties.setdefault(str(name), logical_type)
    return NodeType(node_type.name, properties=properties, labels=() if clear_labels else node_type.labels)


def _apply_edge_properties(
    edge_type: EdgeType,
    additions: Mapping[str, LogicalType],
    *,
    replacement: Optional[Mapping[str, LogicalType]] = None,
) -> EdgeType:
    if not additions and replacement is None:
        return edge_type
    properties = dict(edge_type.properties) if replacement is None else dict(replacement)
    for name, logical_type in additions.items():
        properties.setdefault(str(name), logical_type)
    return EdgeType(edge_type.name, edge_type.source, edge_type.destination, properties=properties)


def _filter_effect_to_result_columns(result_graph: Plottable, effect: SchemaEffect) -> SchemaEffect:
    nodes_df = getattr(result_graph, "_nodes", None)
    edges_df = getattr(result_graph, "_edges", None)
    node_columns = set(nodes_df.columns) if nodes_df is not None else set()
    edge_columns = set(edges_df.columns) if edges_df is not None else set()
    return SchemaEffect(
        requires=effect.requires,
        adds_node_properties={
            name: logical_type
            for name, logical_type in effect.adds_node_properties.items()
            if name in node_columns
        },
        adds_edge_properties={
            name: logical_type
            for name, logical_type in effect.adds_edge_properties.items()
            if name in edge_columns
        },
        replace_node_properties=(
            {
                name: logical_type
                for name, logical_type in effect.replace_node_properties.items()
                if name in node_columns
            }
            if effect.replace_node_properties is not None
            else None
        ),
        replace_edge_properties=(
            {
                name: logical_type
                for name, logical_type in effect.replace_edge_properties.items()
                if name in edge_columns
            }
            if effect.replace_edge_properties is not None
            else None
        ),
        clear_node_labels=effect.clear_node_labels,
        replace_edge_types=effect.replace_edge_types,
        node_id_column=(
            effect.node_id_column if effect.node_id_column in node_columns else None
        ),
        updates=effect.updates,
        drops=effect.drops,
        confidence=effect.confidence,
    )
