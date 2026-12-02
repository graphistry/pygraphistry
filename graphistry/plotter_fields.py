"""Declarative roles for instance fields on PlotterBase and Plotter."""
from dataclasses import dataclass
from enum import Enum
from typing import Dict, Optional, Tuple


class PlotterFieldRole(Enum):
    CLIENT_SESSION = "client_session"
    CONNECTOR = "connector"
    DISPLAY_SETTING = "display_setting"
    QUERY_SETTING = "query_setting"
    ALGORITHM_PARAMETER = "algorithm_parameter"
    TOPOLOGY = "topology"
    NODE_BINDING = "node_binding"
    EDGE_BINDING = "edge_binding"
    ENCODINGS = "encodings"
    DERIVED = "derived"


@dataclass(frozen=True)
class PlotterField:
    role: PlotterFieldRole
    wire_name: Optional[str] = None
    constructor_kwarg: Optional[str] = None
    nested_roles: Tuple[Tuple[str, PlotterFieldRole], ...] = ()
    binding_role: Optional[PlotterFieldRole] = None
    frame_role: Optional[PlotterFieldRole] = None


# Registry order preserves metadata binding serialization order.
PLOTTER_FIELDS: Dict[str, PlotterField] = {
    "_pygraphistry": PlotterField(PlotterFieldRole.CLIENT_SESSION, constructor_kwarg="pygraphistry"),
    "session": PlotterField(PlotterFieldRole.CLIENT_SESSION),
    "_bolt_driver": PlotterField(PlotterFieldRole.CONNECTOR),
    "_tigergraph": PlotterField(PlotterFieldRole.CONNECTOR),
    "_height": PlotterField(PlotterFieldRole.DISPLAY_SETTING),
    "_render": PlotterField(PlotterFieldRole.DISPLAY_SETTING),
    "_url_params": PlotterField(PlotterFieldRole.DISPLAY_SETTING),
    "_privacy": PlotterField(PlotterFieldRole.DISPLAY_SETTING),
    "_name": PlotterField(PlotterFieldRole.DISPLAY_SETTING),
    "_description": PlotterField(PlotterFieldRole.DISPLAY_SETTING),
    "_style": PlotterField(PlotterFieldRole.DISPLAY_SETTING),
    "_gfql_schema": PlotterField(PlotterFieldRole.QUERY_SETTING),
    "_local_connectivity": PlotterField(PlotterFieldRole.ALGORITHM_PARAMETER),
    "_metric": PlotterField(PlotterFieldRole.ALGORITHM_PARAMETER),
    "_suffix": PlotterField(PlotterFieldRole.ALGORITHM_PARAMETER),
    "_n_components": PlotterField(PlotterFieldRole.ALGORITHM_PARAMETER),
    "_n_neighbors": PlotterField(PlotterFieldRole.ALGORITHM_PARAMETER),
    "_negative_sample_rate": PlotterField(PlotterFieldRole.ALGORITHM_PARAMETER),
    "_min_dist": PlotterField(PlotterFieldRole.ALGORITHM_PARAMETER),
    "_repulsion_strength": PlotterField(PlotterFieldRole.ALGORITHM_PARAMETER),
    "_spread": PlotterField(PlotterFieldRole.ALGORITHM_PARAMETER),
    "_dbscan_engine": PlotterField(PlotterFieldRole.ALGORITHM_PARAMETER),
    "_dbscan_params": PlotterField(PlotterFieldRole.ALGORITHM_PARAMETER),
    "_use_feat": PlotterField(PlotterFieldRole.ALGORITHM_PARAMETER),
    "_kg_embed_dim": PlotterField(PlotterFieldRole.ALGORITHM_PARAMETER),
    "_nodes": PlotterField(PlotterFieldRole.TOPOLOGY, frame_role=PlotterFieldRole.NODE_BINDING),
    "_edges": PlotterField(PlotterFieldRole.TOPOLOGY, frame_role=PlotterFieldRole.EDGE_BINDING),
    "_node": PlotterField(
        PlotterFieldRole.TOPOLOGY, "node", binding_role=PlotterFieldRole.NODE_BINDING
    ),
    "_point_color": PlotterField(PlotterFieldRole.NODE_BINDING, "node_color"),
    "_point_label": PlotterField(PlotterFieldRole.NODE_BINDING, "node_label"),
    "_point_opacity": PlotterField(PlotterFieldRole.NODE_BINDING, "node_opacity"),
    "_point_size": PlotterField(PlotterFieldRole.NODE_BINDING, "node_size"),
    "_point_title": PlotterField(PlotterFieldRole.NODE_BINDING, "node_title"),
    "_point_weight": PlotterField(PlotterFieldRole.NODE_BINDING, "node_weight"),
    "_point_icon": PlotterField(PlotterFieldRole.NODE_BINDING, "node_icon"),
    "_point_x": PlotterField(PlotterFieldRole.NODE_BINDING, "node_x"),
    "_point_y": PlotterField(PlotterFieldRole.NODE_BINDING, "node_y"),
    "_point_longitude": PlotterField(PlotterFieldRole.NODE_BINDING, "node_longitude"),
    "_point_latitude": PlotterField(PlotterFieldRole.NODE_BINDING, "node_latitude"),
    "_source": PlotterField(
        PlotterFieldRole.TOPOLOGY, "source", binding_role=PlotterFieldRole.EDGE_BINDING
    ),
    "_destination": PlotterField(
        PlotterFieldRole.TOPOLOGY, "destination", binding_role=PlotterFieldRole.EDGE_BINDING
    ),
    "_edge": PlotterField(PlotterFieldRole.EDGE_BINDING),
    "_edge_color": PlotterField(PlotterFieldRole.EDGE_BINDING, "edge_color"),
    "_edge_source_color": PlotterField(PlotterFieldRole.EDGE_BINDING, "edge_source_color"),
    "_edge_destination_color": PlotterField(PlotterFieldRole.EDGE_BINDING, "edge_destination_color"),
    "_edge_label": PlotterField(PlotterFieldRole.EDGE_BINDING, "edge_label"),
    "_edge_opacity": PlotterField(PlotterFieldRole.EDGE_BINDING, "edge_opacity"),
    "_edge_size": PlotterField(PlotterFieldRole.EDGE_BINDING, "edge_size"),
    "_edge_title": PlotterField(PlotterFieldRole.EDGE_BINDING, "edge_title"),
    "_edge_weight": PlotterField(PlotterFieldRole.EDGE_BINDING, "edge_weight"),
    "_edge_icon": PlotterField(PlotterFieldRole.EDGE_BINDING, "edge_icon"),
    "_complex_encodings": PlotterField(
        PlotterFieldRole.ENCODINGS,
        nested_roles=(
            ("node_encodings", PlotterFieldRole.NODE_BINDING),
            ("edge_encodings", PlotterFieldRole.EDGE_BINDING),
        ),
    ),
    "DGL_graph": PlotterField(PlotterFieldRole.DERIVED),
    "_adjacency": PlotterField(PlotterFieldRole.DERIVED),
    "_collapse_dst_col": PlotterField(PlotterFieldRole.DERIVED),
    "_collapse_node_col": PlotterField(PlotterFieldRole.DERIVED),
    "_collapse_src_col": PlotterField(PlotterFieldRole.DERIVED),
    "_cypher_entity_projection_kinds": PlotterField(PlotterFieldRole.DERIVED),
    "_cypher_entity_projection_meta": PlotterField(PlotterFieldRole.DERIVED),
    "_cypher_entity_projection_presence": PlotterField(PlotterFieldRole.DERIVED),
    "_dataset_id": PlotterField(PlotterFieldRole.DERIVED),
    "_dbscan_edges": PlotterField(PlotterFieldRole.DERIVED),
    "_dbscan_nodes": PlotterField(PlotterFieldRole.DERIVED),
    "_edge_embedding": PlotterField(PlotterFieldRole.DERIVED),
    "_edge_encoder": PlotterField(PlotterFieldRole.DERIVED),
    "_edge_features": PlotterField(PlotterFieldRole.DERIVED),
    "_edge_features_raw": PlotterField(PlotterFieldRole.DERIVED),
    "_edge_target": PlotterField(PlotterFieldRole.DERIVED),
    "_edge_target_raw": PlotterField(PlotterFieldRole.DERIVED),
    "_edges_file_id": PlotterField(PlotterFieldRole.DERIVED),
    "_entity_to_index": PlotterField(PlotterFieldRole.DERIVED),
    "_gfql_search_any_categorical_columns": PlotterField(PlotterFieldRole.DERIVED),
    "_index_to_entity": PlotterField(PlotterFieldRole.DERIVED),
    "_node_embedding": PlotterField(PlotterFieldRole.DERIVED),
    "_node_encoder": PlotterField(PlotterFieldRole.DERIVED),
    "_node_features": PlotterField(PlotterFieldRole.DERIVED),
    "_node_features_raw": PlotterField(PlotterFieldRole.DERIVED),
    "_node_target": PlotterField(PlotterFieldRole.DERIVED),
    "_node_target_encoder": PlotterField(PlotterFieldRole.DERIVED),
    "_node_target_raw": PlotterField(PlotterFieldRole.DERIVED),
    "_nodes_file_id": PlotterField(PlotterFieldRole.DERIVED),
    "_partition_offsets": PlotterField(PlotterFieldRole.DERIVED),
    "_relation": PlotterField(PlotterFieldRole.DERIVED),
    "_triplets": PlotterField(PlotterFieldRole.DERIVED),
    "_umap": PlotterField(PlotterFieldRole.DERIVED),
    "_umap_engine": PlotterField(PlotterFieldRole.DERIVED),
    "_umap_fit_kwargs": PlotterField(PlotterFieldRole.DERIVED),
    "_umap_params": PlotterField(PlotterFieldRole.DERIVED),
    "_umap_transform_kwargs": PlotterField(PlotterFieldRole.DERIVED),
    "_url": PlotterField(PlotterFieldRole.DERIVED),
    "_weighted_adjacency_edges": PlotterField(PlotterFieldRole.DERIVED),
    "_weighted_adjacency_nodes": PlotterField(PlotterFieldRole.DERIVED),
    "_weighted_edges_df": PlotterField(PlotterFieldRole.DERIVED),
    "_weighted_edges_df_from_edges": PlotterField(PlotterFieldRole.DERIVED),
    "_weighted_edges_df_from_nodes": PlotterField(PlotterFieldRole.DERIVED),
    "_xy": PlotterField(PlotterFieldRole.DERIVED),
    "_build_new_embedding_model": PlotterField(PlotterFieldRole.DERIVED),
    "_device": PlotterField(PlotterFieldRole.DERIVED),
    "_embed_model": PlotterField(PlotterFieldRole.DERIVED),
    "_eval_flag": PlotterField(PlotterFieldRole.DERIVED),
    "_id2node": PlotterField(PlotterFieldRole.DERIVED),
    "_id2relation": PlotterField(PlotterFieldRole.DERIVED),
    "_kg_embeddings": PlotterField(PlotterFieldRole.DERIVED),
    "_node2id": PlotterField(PlotterFieldRole.DERIVED),
    "_num_nodes": PlotterField(PlotterFieldRole.DERIVED),
    "_proto": PlotterField(PlotterFieldRole.DERIVED),
    "_protocol": PlotterField(PlotterFieldRole.DERIVED),
    "_relation2id": PlotterField(PlotterFieldRole.DERIVED),
    "_test_idx": PlotterField(PlotterFieldRole.DERIVED),
    "_train_idx": PlotterField(PlotterFieldRole.DERIVED),
    "_train_split": PlotterField(PlotterFieldRole.DERIVED),
    "dgl_initialized": PlotterField(PlotterFieldRole.DERIVED),
}


def fields_for_role(role: PlotterFieldRole) -> Tuple[Tuple[str, PlotterField], ...]:
    """Return registered fields for a role, preserving registry order."""
    return tuple((name, spec) for name, spec in PLOTTER_FIELDS.items() if spec.role is role)


def fields_for_binding_role(
    role: PlotterFieldRole,
) -> Tuple[Tuple[str, PlotterField], ...]:
    """Return fields represented in a node or edge binding table."""
    return tuple(
        (name, spec)
        for name, spec in PLOTTER_FIELDS.items()
        if spec.role is role or spec.binding_role is role
    )
