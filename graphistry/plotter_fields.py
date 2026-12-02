"""Declarative roles for PlotterBase and Plotter instance fields.

When adding an instance attribute, register it here with its lifecycle role and
entity when applicable. Hypergraph reset carries registered non-derived fields;
DERIVED fields reset to fresh defaults, and unregistered fields also reset.
"""
from dataclasses import dataclass
from enum import Enum
from typing import Dict, Optional, Tuple


class PlotterFieldRole(Enum):
    CLIENT_SESSION = "client_session"
    CONNECTOR = "connector"
    DISPLAY_SETTING = "display_setting"
    QUERY_SETTING = "query_setting"
    ALGORITHM_PARAMETER = "algorithm_parameter"
    FRAME = "frame"
    TOPOLOGY = "topology"
    BINDING = "binding"
    ENCODINGS = "encodings"
    UPLOAD_IDENTITY = "upload_identity"
    DERIVED = "derived"


class PlotterEntity(Enum):
    NODE = "node"
    EDGE = "edge"


PLOTTER_CLIENT_FIELD = "_pygraphistry"
PLOTTER_CLIENT_CONSTRUCTOR_KWARG = "pygraphistry"

@dataclass(frozen=True)
class PlotterField:
    role: PlotterFieldRole
    wire_name: Optional[str] = None
    entity: Optional[PlotterEntity] = None
    nested_entities: Tuple[Tuple[str, PlotterEntity], ...] = ()
    clear_guard: bool = False


# Registry order preserves metadata binding serialization order.
PLOTTER_FIELDS: Dict[str, PlotterField] = {
    PLOTTER_CLIENT_FIELD: PlotterField(PlotterFieldRole.CLIENT_SESSION),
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
    "_nodes": PlotterField(PlotterFieldRole.FRAME, entity=PlotterEntity.NODE),
    "_edges": PlotterField(PlotterFieldRole.FRAME, entity=PlotterEntity.EDGE),
    "_node": PlotterField(
        PlotterFieldRole.TOPOLOGY, "node", entity=PlotterEntity.NODE
    ),
    "_point_color": PlotterField(PlotterFieldRole.BINDING, "node_color", entity=PlotterEntity.NODE),
    "_point_label": PlotterField(PlotterFieldRole.BINDING, "node_label", entity=PlotterEntity.NODE),
    "_point_opacity": PlotterField(PlotterFieldRole.BINDING, "node_opacity", entity=PlotterEntity.NODE),
    "_point_size": PlotterField(PlotterFieldRole.BINDING, "node_size", entity=PlotterEntity.NODE),
    "_point_title": PlotterField(PlotterFieldRole.BINDING, "node_title", entity=PlotterEntity.NODE),
    "_point_weight": PlotterField(PlotterFieldRole.BINDING, "node_weight", entity=PlotterEntity.NODE),
    "_point_icon": PlotterField(PlotterFieldRole.BINDING, "node_icon", entity=PlotterEntity.NODE),
    "_point_x": PlotterField(PlotterFieldRole.BINDING, "node_x", entity=PlotterEntity.NODE),
    "_point_y": PlotterField(PlotterFieldRole.BINDING, "node_y", entity=PlotterEntity.NODE),
    "_point_longitude": PlotterField(PlotterFieldRole.BINDING, "node_longitude", entity=PlotterEntity.NODE),
    "_point_latitude": PlotterField(PlotterFieldRole.BINDING, "node_latitude", entity=PlotterEntity.NODE),
    "_source": PlotterField(
        PlotterFieldRole.TOPOLOGY, "source", entity=PlotterEntity.EDGE
    ),
    "_destination": PlotterField(
        PlotterFieldRole.TOPOLOGY, "destination", entity=PlotterEntity.EDGE
    ),
    "_edge": PlotterField(PlotterFieldRole.BINDING, entity=PlotterEntity.EDGE),
    "_edge_color": PlotterField(PlotterFieldRole.BINDING, "edge_color", entity=PlotterEntity.EDGE),
    "_edge_source_color": PlotterField(PlotterFieldRole.BINDING, "edge_source_color", entity=PlotterEntity.EDGE),
    "_edge_destination_color": PlotterField(PlotterFieldRole.BINDING, "edge_destination_color", entity=PlotterEntity.EDGE),
    "_edge_label": PlotterField(PlotterFieldRole.BINDING, "edge_label", entity=PlotterEntity.EDGE),
    "_edge_opacity": PlotterField(PlotterFieldRole.BINDING, "edge_opacity", entity=PlotterEntity.EDGE),
    "_edge_size": PlotterField(PlotterFieldRole.BINDING, "edge_size", entity=PlotterEntity.EDGE),
    "_edge_title": PlotterField(PlotterFieldRole.BINDING, "edge_title", entity=PlotterEntity.EDGE),
    "_edge_weight": PlotterField(PlotterFieldRole.BINDING, "edge_weight", entity=PlotterEntity.EDGE),
    "_edge_icon": PlotterField(PlotterFieldRole.BINDING, "edge_icon", entity=PlotterEntity.EDGE),
    "_complex_encodings": PlotterField(
        PlotterFieldRole.ENCODINGS,
        nested_entities=(
            ("node_encodings", PlotterEntity.NODE),
            ("edge_encodings", PlotterEntity.EDGE),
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
    "_dataset_id": PlotterField(PlotterFieldRole.UPLOAD_IDENTITY, clear_guard=True),
    "_dbscan_edges": PlotterField(PlotterFieldRole.DERIVED),
    "_dbscan_nodes": PlotterField(PlotterFieldRole.DERIVED),
    "_edge_embedding": PlotterField(PlotterFieldRole.DERIVED),
    "_edge_encoder": PlotterField(PlotterFieldRole.DERIVED),
    "_edge_features": PlotterField(PlotterFieldRole.DERIVED),
    "_edge_features_raw": PlotterField(PlotterFieldRole.DERIVED),
    "_edge_target": PlotterField(PlotterFieldRole.DERIVED),
    "_edge_target_raw": PlotterField(PlotterFieldRole.DERIVED),
    "_edges_file_id": PlotterField(PlotterFieldRole.UPLOAD_IDENTITY),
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
    "_nodes_file_id": PlotterField(PlotterFieldRole.UPLOAD_IDENTITY),
    "_partition_offsets": PlotterField(PlotterFieldRole.DERIVED),
    "_relation": PlotterField(PlotterFieldRole.DERIVED),
    "_triplets": PlotterField(PlotterFieldRole.DERIVED),
    "_umap": PlotterField(PlotterFieldRole.DERIVED),
    "_umap_engine": PlotterField(PlotterFieldRole.DERIVED),
    "_umap_fit_kwargs": PlotterField(PlotterFieldRole.DERIVED),
    "_umap_params": PlotterField(PlotterFieldRole.DERIVED),
    "_umap_transform_kwargs": PlotterField(PlotterFieldRole.DERIVED),
    "_url": PlotterField(PlotterFieldRole.UPLOAD_IDENTITY),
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


def fields_for_wire_entity(entity: PlotterEntity) -> Tuple[Tuple[str, PlotterField], ...]:
    """Return wire-serialized bindings for an entity, preserving registry order."""
    return tuple(
        (name, spec)
        for name, spec in PLOTTER_FIELDS.items()
        if spec.entity is entity and spec.wire_name is not None
    )
