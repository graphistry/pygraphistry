from graphistry.Plottable import Plottable, RenderModes, RenderModesConcrete
from typing import Any, Callable, Dict, FrozenSet, Iterable, List, Optional, Union, Tuple, cast, overload, TYPE_CHECKING, Hashable, Mapping

if TYPE_CHECKING:
    from graphistry.compute.typing import DataFrameT
    from graphistry.compute.gfql.index.handoff import IndexedBindingsHandoff
    from graphistry.compute.gfql.index.policy import IndexPolicy
    from graphistry.compute.gfql.index.registry import GfqlIndexRegistry
from typing_extensions import Literal
from graphistry.io.types import ComplexEncodingsDict
from graphistry.models.collections import CollectionsInput
from graphistry.models.types import SchemaValidationMode, SchemaValidationParam, ValidationMode, ValidationParam
from graphistry.models.surfaces.graphistry_frontend.react_settings import ApplyEncodingsReactSettingsDict
from graphistry.models.surfaces.graphistry_frontend.url_params import URLParamsDict
from graphistry.validate.validate_react_encodings import parse_apply_encodings_ops
from graphistry.plugins_types.hypergraph import HypergraphResult
from graphistry.render.resolve_render_mode import resolve_render_mode
from graphistry.Engine import Engine, EngineAbstractType, ShortestPathBackend, df_to_engine
from graphistry.graph_bridge import bridge_polars_graph
import copy, hashlib, inspect, numpy as np, pandas as pd, pyarrow as pa, requests, sys, uuid, warnings
from functools import lru_cache, partialmethod
from weakref import WeakValueDictionary

from graphistry.privacy import Privacy, Mode, ModeAction
from graphistry.client_session import (
    ClientSession,
    AuthManagerProtocol,
    DatasetInfo,
    require_supported_api_version,
)

from .constants import SRC, DST, NODE
from .plugins.igraph import to_igraph, from_igraph, compute_igraph, layout_igraph
from .plugins.scipy import to_scipy, compute_scipy
from .plugins.graphblas import to_graphblas, compute_graphblas
from .plugins.networkit import to_networkit, compute_networkit
from .plugins.dispatch import compute_pagerank
from .plugins.backends import available_backends
from .plugins.gexf import from_gexf, to_gexf
from .plugins.graphviz import layout_graphviz, render_graphviz
from .plugins.networkx import compute_networkx
from graphistry.plugins_types.graphviz_types import (
    Format,
    Prog,
    GraphAttr,
    NodeAttr,
    EdgeAttr,
    GraphvizAttrValue,
    PlotStaticResult,
)
from .plugins.cugraph import to_cugraph, from_cugraph, compute_cugraph, layout_cugraph
from .util import (
    error, hash_pdf_for_arrow, in_ipython, in_databricks, make_iframe, random_string, warn,
    cache_coercion, cache_coercion_helper, WeakValueWrapper
)
from graphistry.otel import otel_traced, otel_detail_enabled, inject_trace_headers

from .bolt_util import (
    bolt_graph_to_edges_dataframe,
    bolt_graph_to_nodes_dataframe,
    node_id_key,
    start_node_id_key,
    end_node_id_key,
    to_bolt_driver)

from .arrow_uploader import ArrowUploader
from .kepler import KeplerDataset, KeplerLayer, KeplerOptions, KeplerConfig, KeplerEncoding
from .nodexlistry import NodeXLGraphistry
from .tigeristry import Tigeristry
from .util import setup_logger
logger = setup_logger(__name__)

_MAPPED_PROPERTY_ENCODING_METHODS: Dict[str, Tuple[str, str, str]] = {
    "encode_edge_size": ("edge", "size", "edgeSizeEncoding"),
    "encode_edge_weight": ("edge", "weight", "edgeWeightEncoding"),
    "encode_point_opacity": ("point", "opacity", "pointOpacityEncoding"),
    "encode_edge_opacity": ("edge", "opacity", "edgeOpacityEncoding"),
}
_TEXT_BINDING_METHODS = {
    "encode_point_label": "point_label",
    "encode_edge_label": "edge_label",
    "encode_point_title": "point_title",
    "encode_edge_title": "edge_title",
}
_APPLY_MAPPED_PROPERTY_METHODS = {
    "encodePointSize": "encode_point_size",
    "encodeEdgeSize": "encode_edge_size",
    "encodeEdgeWeight": "encode_edge_weight",
    "encodePointOpacity": "encode_point_opacity",
    "encodeEdgeOpacity": "encode_edge_opacity",
}
_APPLY_TEXT_METHODS = {
    "encodePointLabel": "encode_point_label",
    "encodeEdgeLabel": "encode_edge_label",
    "encodePointTitle": "encode_point_title",
    "encodeEdgeTitle": "encode_edge_title",
}
_TEXT_MAPPING_ERROR = (
    "{method} supports raw column binding only; categorical_mapping/default_mapping would create "
    "label/title complex encodings that Graphistry upload rejects"
)


def _upload_otel_attrs(
    self: Plottable,
    memoize: bool = True,
    erase_files_on_fail: bool = True,
    validate: ValidationParam = "autofix",
    warn: bool = True,
    schema_validate: SchemaValidationParam = False,
) -> Dict[str, Any]:
    attrs: Dict[str, Any] = {"graphistry.memoize": memoize}
    if otel_detail_enabled():
        attrs["graphistry.validate"] = str(validate)
        attrs["graphistry.erase_files_on_fail"] = erase_files_on_fail
        attrs["graphistry.warn"] = warn
        attrs["graphistry.schema_validate"] = str(schema_validate)
    return attrs


def _plot_otel_attrs(
    self: Plottable,
    graph: Optional[Any] = None,
    nodes: Optional[Any] = None,
    name: Optional[str] = None,
    description: Optional[str] = None,
    render: Optional[Union[bool, RenderModes]] = "auto",
    skip_upload: bool = False,
    as_files: bool = False,
    memoize: bool = True,
    erase_files_on_fail: bool = True,
    extra_html: str = "",
    override_html_style: Optional[str] = None,
    validate: ValidationParam = "autofix",
    warn: bool = True,
    schema_validate: SchemaValidationParam = False,
) -> Dict[str, Any]:
    attrs: Dict[str, Any] = {
        "graphistry.render": str(render),
        "graphistry.skip_upload": skip_upload,
        "graphistry.as_files": as_files,
    }
    if otel_detail_enabled():
        attrs["graphistry.validate"] = str(validate)
        attrs["graphistry.memoize"] = memoize
        attrs["graphistry.erase_files_on_fail"] = erase_files_on_fail
        attrs["graphistry.warn"] = warn
        attrs["graphistry.schema_validate"] = str(schema_validate)
    return attrs


# #####################################
# Lazy imports as these get heavy
# #####################################

@lru_cache(maxsize=1)
def maybe_cudf():
    try:
        import cudf
        return cudf
    except ImportError:
        pass
    except RuntimeError:
        logger.warning('Runtime error import cudf: Available but failed to initialize', exc_info=True)
    return None

@lru_cache(maxsize=1)
def maybe_dask_cudf():
    try:
        import dask_cudf
        return dask_cudf
    except ImportError:
        pass
    except RuntimeError:
        logger.warning('Runtime error import dask_cudf: Available but failed to initialize', exc_info=True)
    return None

@lru_cache(maxsize=1)
def maybe_dask_dataframe():
    try:
        import dask.dataframe as dd
        return dd
    except ImportError:
        pass
    except RuntimeError:
        logger.warning('Runtime error import dask.dataframe: Available but failed to initialize', exc_info=True)
    return None

@lru_cache(maxsize=1)
def maybe_spark():
    try:
        import pyspark
        return pyspark
    except ImportError:
        pass
    except RuntimeError:
        logger.warning('Runtime error import pyspark: Available but failed to initialize', exc_info=True)
    return None

@lru_cache(maxsize=1)
def maybe_polars():
    try:
        import polars
        return polars
    except ImportError:
        pass
    except RuntimeError:
        logger.warning('Runtime error importing polars', exc_info=True)
    return None

# #####################################


def _warn_unused_nodes_edges_args(
    method: str, arg_name: str, args: Tuple[object, ...], kwargs: Dict[str, object]
) -> None:
    """Warn without rendering values when nodes()/edges() ignore extra arguments.

    Extra positional and keyword arguments are only forwarded when the data argument is a callable.
    """
    if not args and not kwargs:
        return
    problems: List[str] = []
    if args:
        problems.append(f"{len(args)} unexpected positional argument(s)")
    if kwargs:
        problems.append("unexpected keyword argument(s) " + ", ".join(f"'{k}'" for k in kwargs))
    msg = (
        f"{method}() got {' and '.join(problems)}. "
        f"Extra arguments are only forwarded when {arg_name} is a callable."
    )
    bindings = [k for k in kwargs if k in _BIND_PARAMS]
    if bindings:
        msg += " To set bindings, use .bind(" + ", ".join(f"{k}=..." for k in bindings) + ")."
    msg += " These arguments are currently ignored; passing them is deprecated and will raise TypeError in a future release. See https://github.com/graphistry/pygraphistry/issues/2280."
    warnings.warn(msg, FutureWarning, stacklevel=3)


def _same_id(value: Hashable, node_id: Hashable) -> bool:
    """True when an attribute repeats a node id; values with no plain True/False comparison, such as pd.NA, do not"""
    if value is node_id:
        return True
    equal = value == node_id
    return isinstance(equal, (bool, np.bool_)) and bool(equal)


def _property_names(columns: List[str], attributes: Iterable[str], reserved: List[str]) -> Dict[str, str]:
    """Pick an unused ``<column>_property`` name for each clashing column"""
    taken = set(attributes) | set(reserved)
    names: Dict[str, str] = {}
    for column in columns:
        name = f'{column}_property'
        while name in taken:
            name = f'{name}_'
        taken.add(name)
        names[column] = name
    return names


class PlotterBase(Plottable):
    """Graph plotting class.

    Created using ``Graphistry.bind()``.

    Chained calls successively add data and visual encodings, and end with a plot call.

    To streamline reuse and replayable notebooks, Plotter manipulations are immutable. Each chained call returns a new instance that derives from the previous one. The old plotter or the new one can then be used to create different graphs.

    When using memoization, for .register(api=3) sessions with .plot(memoize=True), Pandas/cudf arrow coercions are memoized, and file uploads are skipped on same-hash dataframes.

    The class supports convenience methods for mixing calls across Pandas, NetworkX, and IGraph.
    """

    # GFQL execution context defaults (fields declared on Plottable). Immutable
    # scalars / None only, so sharing the class attribute is safe; `bind()` is a
    # shallow copy, so a per-graph value set on an instance travels with it.
    _gfql_index_policy: "IndexPolicy" = "use"
    _gfql_index_registry: Optional["GfqlIndexRegistry"] = None
    _gfql_indexed_bindings_handoff: Optional["IndexedBindingsHandoff"] = None
    _gfql_rows_base_graph: Optional["Plottable"] = None
    _gfql_start_nodes: Optional["DataFrameT"] = None
    _gfql_preserve_start_node_multiplicity: bool = False
    _gfql_rows_edge_aliases: Optional[Iterable[str]] = None
    _gfql_rows_node_aliases: Optional[Iterable[str]] = None
    _gfql_search_any_categorical_columns: Dict[str, FrozenSet[str]] = {
        "nodes": frozenset(), "edges": frozenset(),
    }
    _gfql_shortest_path_backend: ShortestPathBackend = "auto"
    _g: Optional["Plottable"] = None  # set only on row-pipeline adapters

    _defaultNodeId = NODE
    _defaultEdgeSourceId = SRC
    _defaultEdgeDestinationId = DST
    
    _pd_hash_to_arrow : WeakValueDictionary = WeakValueDictionary()
    _cudf_hash_to_arrow : WeakValueDictionary = WeakValueDictionary()
    _polars_hash_to_arrow : WeakValueDictionary = WeakValueDictionary()
    _umap_param_to_g : WeakValueDictionary = WeakValueDictionary()
    _feat_param_to_g : WeakValueDictionary = WeakValueDictionary()

    def reset_caches(self):
        """Reset memoization caches"""
        self._pd_hash_to_arrow.clear()
        self._cudf_hash_to_arrow.clear()
        self._polars_hash_to_arrow.clear()
        self._umap_param_to_g.clear()
        self._feat_param_to_g.clear()
        cache_coercion_helper.cache_clear()


    _pygraphistry: AuthManagerProtocol
    session: ClientSession

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        # NOTE: See plotter initialization for session bindings & concurrency notes.
        super().__init__(*args, **kwargs)

        self._cypher_entity_projection_kinds = None
        self._cypher_entity_projection_presence = {}
        self._cypher_entity_projection_meta = {}
        self._gfql_search_any_categorical_columns = {
            "nodes": frozenset(), "edges": frozenset(),
        }

        # Bindings
        self._edges : Any = None
        self._nodes : Any = None
        self._source : Optional[str] = None
        self._destination : Optional[str] = None
        self._node : Optional[str] = None
        self._edge : Optional[str] = None
        self._edge_title : Optional[str] = None
        self._edge_label : Optional[str] = None
        self._edge_color : Optional[str] = None
        self._edge_source_color : Optional[str] = None
        self._edge_destination_color : Optional[str] = None
        self._edge_size : Optional[str] = None
        self._edge_weight : Optional[str] = None
        self._edge_icon : Optional[str] = None
        self._edge_opacity : Optional[str] = None
        self._point_title : Optional[str] = None
        self._point_label : Optional[str] = None
        self._point_color : Optional[str] = None
        self._point_size : Optional[str] = None
        self._point_weight : Optional[str] = None
        self._point_icon : Optional[str] = None
        self._point_opacity : Optional[str] = None
        self._point_x : Optional[str] = None
        self._point_y : Optional[str] = None
        self._point_longitude : Optional[str] = None
        self._point_latitude : Optional[str] = None
        self._gfql_schema : Any = None
        # Settings
        self._height : int = 500
        self._render : RenderModesConcrete = resolve_render_mode(self, True)
        self._url_params : URLParamsDict = {'info': 'true'}
        self._privacy : Optional[Privacy] = None
        # Metadata
        self._name : Optional[str] = None
        self._description : Optional[str] = None
        self._style : Optional[dict] = None
        self._complex_encodings : ComplexEncodingsDict = {
            'node_encodings': {'current': {}, 'default': {} },
            'edge_encodings': {'current': {}, 'default': {} }
        }

        # Upload
        self._dataset_id : Optional[str] = None
        self._url : Optional[str] = None
        self._nodes_file_id : Optional[str] = None
        self._edges_file_id : Optional[str] = None

        # Integrations
        self._bolt_driver : Any = None
        self._tigergraph : Any = None

        # feature engineering
        self._node_embedding = None
        self._node_encoder = None
        self._node_features = None
        self._node_features_raw = None
        self._node_target = None
        self._node_target_encoder = None
        self._node_target_raw: Optional[pd.DataFrame] = None

        self._edge_embedding = None
        self._edge_encoder: Optional[Any] = None
        self._edge_features = None
        self._edge_features_raw = None
        self._edge_target : Optional[pd.DataFrame] = None
        self._edge_target_raw = None

        self._weighted_adjacency_nodes = None
        self._weighted_adjacency_edges = None
        self._weighted_edges_df: Optional[pd.DataFrame] = None
        self._weighted_edges_df_from_nodes = None
        self._weighted_edges_df_from_edges = None
        self._xy = None

        # the fit umap instance
        self._umap = None
        self._umap_engine = None
        self._umap_params : Optional[Dict[str, Any]] = None
        self._umap_fit_kwargs : Optional[Dict[str, Any]] = None
        self._umap_transform_kwargs : Optional[Dict[str, Any]] = None
        
        self._local_connectivity: int = 1
        self._metric: str = "euclidean"
        self._suffix: str = ""
        self._n_components: int = 2
        self._n_neighbors: int = 12
        self._negative_sample_rate: int = 5
        self._min_dist: float = 0.1
        self._repulsion_strength: float = 1
        self._spread: float = 0.5

        self._dbscan_engine = None
        self._dbscan_params = None
        self._dbscan_nodes = None  # fit model
        self._dbscan_edges = None  # fit model

        # Collapse operation internal column names (generated dynamically)
        self._collapse_node_col: Optional[str] = None
        self._collapse_src_col: Optional[str] = None
        self._collapse_dst_col: Optional[str] = None

        self._adjacency = None
        self._entity_to_index: Optional[Dict] = None
        self._index_to_entity: Optional[Dict] = None
        
        # KG embeddings
        self._relation : Optional[str] = None
        self._use_feat = False
        self._triplets: Optional[List] = None 
        self._kg_embed_dim: int = 128

        # Layout
        self._partition_offsets: Optional[Dict[str, Dict[int, float]]] = None

        # DGL
        self.DGL_graph = None  # the DGL graph


    def __repr__(self):
        bindings = ['edges', 'nodes', 'source', 'destination', 'node', 
                    'edge_label', 'edge_color', 'edge_size', 'edge_weight', 'edge_title', 'edge_icon', 'edge_opacity',
                    'edge_source_color', 'edge_destination_color',
                    'point_label', 'point_color', 'point_size', 'point_weight', 'point_title', 'point_icon', 'point_opacity',
                    'point_x', 'point_y']
        settings = ['height', 'url_params']

        rep = {'bindings': dict([(f, getattr(self, '_' + f)) for f in bindings]),
               'settings': dict([(f, getattr(self, '_' + f)) for f in settings])}
        if in_ipython():
            from IPython.lib.pretty import pretty
            return pretty(rep)
        else:
            return str(rep)

    def addStyle(
        self,
        fg: Optional[Dict[str, Any]] = None,
        bg: Optional[Dict[str, Any]] = None,
        page: Optional[Dict[str, Any]] = None,
        logo: Optional[Dict[str, Any]] = None,
    ) -> 'Plottable':
        """Set general visual styles
        
        See .bind() and .settings(url_params={}) for additional styling options, and style() for another way to set the same attributes.

        To facilitate reuse and replayable notebooks, the addStyle() call is chainable. Invocation does not effect the old style: it instead returns a new Plotter instance with the new styles added to the existing ones. Both the old and new styles can then be used for different graphs.

        addStyle() will extend the existing style settings, while style() will replace any in the same group

        :param fg: Dictionary {'blendMode': str} of any valid CSS blend mode
        :type fg: dict

        :param bg: Nested dictionary of page background properties. {'color': str, 'gradient': {'kind': str, 'position': str, 'stops': list }, 'image': { 'url': str, 'width': int, 'height': int, 'blendMode': str }
        :type bg: dict

        :param logo: Nested dictionary of logo properties. { 'url': str, 'autoInvert': bool, 'position': str, 'dimensions': { 'maxWidth': int, 'maxHeight': int }, 'crop': { 'top': int, 'left': int, 'bottom': int, 'right': int }, 'padding': { 'top': int, 'left': int, 'bottom': int, 'right': int}, 'style': str}        
        :type logo: dict

        :param page: Dictionary of page metadata settings. { 'favicon': str, 'title': str } 
        :type page: dict

        :returns: Plotter
        :rtype: Plotter

        **Example: Chained merge - results in color, blendMode, and url being set**
            ::

                g2 =  g.addStyle(bg={'color': 'black'}, fg={'blendMode': 'screen'})
                g3 = g2.addStyle(bg={'image': {'url': 'http://site.com/watermark.png'}})
                
        **Example: Overwrite - results in blendMode multiply**
            ::

                g2 =  g.addStyle(fg={'blendMode': 'screen'})
                g3 = g2.addStyle(fg={'blendMode': 'multiply'})

        **Example: Gradient background**
            ::

              g.addStyle(bg={'gradient': {'kind': 'linear', 'position': 45, 'stops': [['rgb(0,0,0)', '0%'], ['rgb(255,255,255)', '100%']]}})
              
        **Example: Page settings**
            ::

              g.addStyle(page={'title': 'Site - {{ name }}', 'favicon': 'http://site.com/logo.ico'})

        """
        style = copy.deepcopy(self._style or {})
        o = {'fg': fg, 'bg': bg, 'page': page, 'logo': logo}
        for k, v in o.items():
            if not (v is None):
                if isinstance(v, dict):
                    if not (k in style) or (style[k] is None):
                        style[k] = {}
                    for k2, v2 in v.items():
                        style[k][k2] = v2
                else:
                    style[k] = v
        res = self.bind()
        res._style = style
        res._dataset_id = None  # Style changes affect visualization, invalidate dataset
        return res



    def style(
        self,
        fg: Optional[Dict[str, Any]] = None,
        bg: Optional[Dict[str, Any]] = None,
        page: Optional[Dict[str, Any]] = None,
        logo: Optional[Dict[str, Any]] = None,
    ) -> 'Plottable':
        """Set general visual styles
        
        See .bind() and .settings(url_params={}) for additional styling options, and addStyle() for another way to set the same attributes.

        To facilitate reuse and replayable notebooks, the style() call is chainable. Invocation does not effect the old style: it instead returns a new Plotter instance with the new styles added to the existing ones. Both the old and new styles can then be used for different graphs.

        style() will fully replace any defined parameter in the existing style settings, while addStyle() will merge over previous values

        :param fg: Dictionary {'blendMode': str} of any valid CSS blend mode
        :type fg: dict

        :param bg: Nested dictionary of page background properties. { 'color': str, 'gradient': {'kind': str, 'position': str, 'stops': list }, 'image': { 'url': str, 'width': int, 'height': int, 'blendMode': str }
        :type bg: dict

        :param logo: Nested dictionary of logo properties. { 'url': str, 'autoInvert': bool, 'position': str, 'dimensions': { 'maxWidth': int, 'maxHeight': int }, 'crop': { 'top': int, 'left': int, 'bottom': int, 'right': int }, 'padding': { 'top': int, 'left': int, 'bottom': int, 'right': int}, 'style': str}        
        :type logo: dict

        :param page: Dictionary of page metadata settings. { 'favicon': str, 'title': str } 
        :type page: dict

        :returns: Plotter
        :rtype: Plotter

        **Example: Chained merge - results in url and blendMode being set, while color is dropped**
            ::

                g2 =  g.style(bg={'color': 'black'}, fg={'blendMode': 'screen'})
                g3 = g2.style(bg={'image': {'url': 'http://site.com/watermark.png'}})
                
        **Example: Gradient background**
            ::

              g.style(bg={'gradient': {'kind': 'linear', 'position': 45, 'stops': [['rgb(0,0,0)', '0%'], ['rgb(255,255,255)', '100%']]}})
              
        **Example: Page settings**
            ::
            
              g.style(page={'title': 'Site - {{ name }}', 'favicon': 'http://site.com/logo.ico'})

        """        
        style = copy.deepcopy(self._style or {})
        o = {'fg': fg, 'bg': bg, 'page': page, 'logo': logo}
        for k, v in o.items():
            if not (v is None):
                style[k] = v
        res = self.bind()
        res._style = style
        res._dataset_id = None  # Style changes affect visualization, invalidate dataset
        return res


    def encode_axis(self, rows: List[Dict] = []) -> Plottable:
        """Render radial and linear axes with optional labels

        :param rows: List of rows - { label: Optional[str],?r: float, ?x: float, ?y: float, ?internal: true, ?external: true, ?space: true }

        :returns: Plotter
        
        :rtype: Plotter

        **Example: Several radial axes**
            ::

                g.encode_axis([
                  {'r': 14, 'external': True, 'label': 'outermost'},
                  {'r': 12, 'external': True},
                  {'r': 10, 'space': True},
                  {'r': 8, 'space': True},
                  {'r': 6, 'internal': True},
                  {'r': 4, 'space': True},
                  {'r': 2, 'space': True, 'label': 'innermost'}
                ])

        **Example: Several horizontal axes**
            ::

                g.encode_axis([
                  {"label": "a",  "y": 2, "internal": True },
                  {"label": "b",  "y": 40, "external": True, "width": 20, "bounds": {"min": 40, "max": 400}},
                ])

        """

        complex_encodings: ComplexEncodingsDict = {
            'node_encodings': {
                'current': {**self._complex_encodings['node_encodings']['current']},
                'default': {**self._complex_encodings['node_encodings']['default']}
            },
            'edge_encodings': {
                'current': {**self._complex_encodings['edge_encodings']['current']},
                'default': {**self._complex_encodings['edge_encodings']['default']}
            }
        }
        complex_encodings['node_encodings']['default']["pointAxisEncoding"] = {
            "graphType": "point",
            "encodingType": "axis",
            "variation": "categorical",
            "attribute": "degree",
            "rows": rows
        }

        out = self.bind()
        out._complex_encodings = complex_encodings
        out._dataset_id = None
        return out

    def apply_encodings(
        self,
        react_encodings: Optional[ApplyEncodingsReactSettingsDict],
        validate: ValidationParam = "strict",
        warn: bool = True,
    ) -> Plottable:
        """Apply React-style declarative encoding payloads.

        Supported keys:
        - ``encodePointColor`` / ``encodeEdgeColor``: ``[column, variation?, mapping_or_palette?]``
        - ``encodePointSize`` / ``encodeEdgeSize`` / ``encodeEdgeWeight`` /
          ``encodePointOpacity`` / ``encodeEdgeOpacity``:
          ``[column, categorical_mapping?, default_mapping?]``
        - ``encodePointLabel`` / ``encodeEdgeLabel`` / ``encodePointTitle`` /
          ``encodeEdgeTitle``: ``[column]``
        - ``encodePointIcons`` / ``encodeEdgeIcons``: ``[column, categorical_mapping_or_bins?, default_mapping?]``
        - ``encodeAxis``: ``rows`` list accepted by :meth:`encode_axis`
        """
        out: Plottable = self
        ops = parse_apply_encodings_ops(
            react_encodings=react_encodings,
            validate=validate,
            warn=warn,
        )
        for op in ops:
            if op["kind"] == "color":
                column = op["column"]
                color_method = out.encode_point_color if op["key"] == "encodePointColor" else out.encode_edge_color
                color_kwargs: Dict[str, Any] = {}
                if "categorical_mapping" in op:
                    color_kwargs["categorical_mapping"] = op["categorical_mapping"]
                if "palette" in op:
                    color_kwargs["palette"] = op["palette"]
                    if op.get("variation") == "continuous":
                        color_kwargs["as_continuous"] = True
                    else:
                        color_kwargs["as_categorical"] = True
                out = color_method(column, **color_kwargs)
                continue

            if op["kind"] == "mapped_property":
                mapping_op = cast(Dict[str, Any], op)
                encoding_kwargs: Dict[str, Any] = {}
                if "categorical_mapping" in mapping_op:
                    encoding_kwargs["categorical_mapping"] = mapping_op["categorical_mapping"]
                if "default_mapping" in mapping_op:
                    encoding_kwargs["default_mapping"] = mapping_op["default_mapping"]
                encoding_method = cast(
                    Callable[..., Plottable],
                    getattr(out, _APPLY_MAPPED_PROPERTY_METHODS[mapping_op["key"]]),
                )
                out = encoding_method(mapping_op["column"], **encoding_kwargs)
                continue

            if op["kind"] == "text":
                text_op = cast(Dict[str, Any], op)
                encoding_method = cast(Callable[..., Plottable], getattr(out, _APPLY_TEXT_METHODS[text_op["key"]]))
                out = encoding_method(text_op["column"])
                continue

            if op["kind"] == "icon":
                icon_method = out.encode_point_icon if op["key"] == "encodePointIcons" else out.encode_edge_icon
                icon_kwargs: Dict[str, Any] = {}
                if "categorical_mapping" in op:
                    icon_kwargs["categorical_mapping"] = op["categorical_mapping"]
                if "continuous_binning" in op:
                    icon_kwargs["continuous_binning"] = op["continuous_binning"]
                if "default_mapping" in op:
                    icon_kwargs["default_mapping"] = op["default_mapping"]
                out = icon_method(op["column"], **icon_kwargs)
                continue

            if op["kind"] == "axis":
                out = out.encode_axis(cast(List[Dict[Any, Any]], op["rows"]))
        return out


    def encode_point_color(
        self,
        column: str,
        palette: Optional[List[str]] = None,
        as_categorical: Optional[bool] = None,
        as_continuous: Optional[bool] = None,
        categorical_mapping: Optional[Dict[Any, Any]] = None,
        default_mapping: Optional[str] = None,
        for_default: bool = True,
        for_current: bool = False,
    ) -> Plottable:
        """Set point color with more control than bind()

        :param column: Data column name
        :type column: str

        :param palette: Optional list of color-like strings. Ex: ["black, "#FF0", "rgb(255,255,255)" ]. Used as a gradient for continuous and round-robin for categorical.
        :type palette: Optional[list]

        :param as_categorical: Interpret column values as categorical. Ex: Uses palette via round-robin when more values than palette entries.
        :type as_categorical: Optional[bool]

        :param as_continuous: Interpret column values as continuous. Ex: Uses palette for an interpolation gradient when more values than palette entries.
        :type as_continuous: Optional[bool]

        :param categorical_mapping: Mapping from column values to color-like strings. Ex: {"car": "red", "truck": #000"}
        :type categorical_mapping: Optional[dict]

        :param default_mapping: Augment categorical_mapping with mapping for values not in categorical_mapping. Ex: default_mapping="gray".
        :type default_mapping: Optional[str]

        :param for_default: Use encoding for when no user override is set. Default on.
        :type for_default: Optional[bool]

        :param for_current: Use encoding as currently active. Clearing the active encoding resets it to default, which may be different. Default off.
        :type for_current: Optional[bool]

        :returns: Plotter
        :rtype: Plotter

        **Example: Set a palette-valued column for the color, same as bind(point_color='my_column')**
            ::

                g2a = g.encode_point_color('my_int32_palette_column')
                g2b = g.encode_point_color('my_int64_rgb_column')

        **Example: Set a cold-to-hot gradient of along the spectrum blue, yellow, red**
            ::

                g2 = g.encode_point_color('my_numeric_col', palette=["blue", "yellow", "red"], as_continuous=True)

        **Example: Round-robin sample from 5 colors in hex format**
            ::

                g2 = g.encode_point_color('my_distinctly_valued_col', palette=["#000", "#00F", "#0F0", "#0FF", "#FFF"], as_categorical=True)

        **Example: Map specific values to specific colors, including with a default**
            ::

                g2a = g.encode_point_color('brands', categorical_mapping={'toyota': 'red', 'ford': 'blue'})
                g2a = g.encode_point_color('brands', categorical_mapping={'toyota': 'red', 'ford': 'blue'}, default_mapping='gray')

        """
        return self.__encode('point', 'color', 'pointColorEncoding',
            column=column, palette=palette, as_categorical=as_categorical, as_continuous=as_continuous,
            categorical_mapping=categorical_mapping, default_mapping=default_mapping,
            for_default=for_default, for_current=for_current)


    def encode_edge_color(
        self,
        column: str,
        palette: Optional[List[str]] = None,
        as_categorical: Optional[bool] = None,
        as_continuous: Optional[bool] = None,
        categorical_mapping: Optional[Dict[Any, Any]] = None,
        default_mapping: Optional[str] = None,
        for_default: bool = True,
        for_current: bool = False,
    ) -> Plottable:
        """Set edge color with more control than bind()

        :param column: Data column name
        :type column: str

        :param palette: Optional list of color-like strings. Ex: ["black, "#FF0", "rgb(255,255,255)" ]. Used as a gradient for continuous and round-robin for categorical.
        :type palette: Optional[list]

        :param as_categorical: Interpret column values as categorical. Ex: Uses palette via round-robin when more values than palette entries.
        :type as_categorical: Optional[bool]

        :param as_continuous: Interpret column values as continuous. Ex: Uses palette for an interpolation gradient when more values than palette entries.
        :type as_continuous: Optional[bool]

        :param categorical_mapping: Mapping from column values to color-like strings. Ex: {"car": "red", "truck": #000"}
        :type categorical_mapping: Optional[dict]

        :param default_mapping: Augment categorical_mapping with mapping for values not in categorical_mapping. Ex: default_mapping="gray".
        :type default_mapping: Optional[str]

        :param for_default: Use encoding for when no user override is set. Default on.
        :type for_default: Optional[bool]

        :param for_current: Use encoding as currently active. Clearing the active encoding resets it to default, which may be different. Default off.
        :type for_current: Optional[bool]

        :returns: Plotter
        :rtype: Plotter

        **Example: See encode_point_color**
        """

        return self.__encode('edge', 'color', 'edgeColorEncoding',
            column=column, palette=palette, as_categorical=as_categorical, as_continuous=as_continuous,
            categorical_mapping=categorical_mapping, default_mapping=default_mapping,
            for_default=for_default, for_current=for_current)

    def encode_point_size(
        self,
        column: str,
        categorical_mapping: Optional[Dict[Any, Union[int, float]]] = None,
        default_mapping: Optional[Union[int, float]] = None,
        for_default: bool = True,
        for_current: bool = False,
    ) -> Plottable:
        """Set point size with more control than bind()

        :param column: Data column name
        :type column: str

        :param categorical_mapping: Mapping from column values to numbers. Ex: {"car": 100, "truck": 200}
        :type categorical_mapping: Optional[dict]

        :param default_mapping: Augment categorical_mapping with mapping for values not in categorical_mapping. Ex: default_mapping=50.
        :type default_mapping: Optional[Union[int,float]]

        :param for_default: Use encoding for when no user override is set. Default on.
        :type for_default: Optional[bool]

        :param for_current: Use encoding as currently active. Clearing the active encoding resets it to default, which may be different. Default off.
        :type for_current: Optional[bool]

        :returns: Plotter
        :rtype: Plotter

        **Example: Set a numerically-valued column for the size, same as bind(point_size='my_column')**
            ::

                g2a = g.encode_point_size('my_numeric_column')

        **Example: Map specific values to specific colors, including with a default**
            ::

                g2a = g.encode_point_size('brands', categorical_mapping={'toyota': 100, 'ford': 200})
                g2b = g.encode_point_size('brands', categorical_mapping={'toyota': 100, 'ford': 200}, default_mapping=50)

        """
        return self.__encode('point', 'size', 'pointSizeEncoding', column=column,
            categorical_mapping=categorical_mapping, default_mapping=default_mapping,
            for_default=for_default, for_current=for_current)

    def _encode_mapped_property_method(
        self,
        method: str,
        column: str,
        categorical_mapping: Optional[Dict[Any, Union[int, float]]] = None,
        default_mapping: Optional[Union[int, float]] = None,
        for_default: bool = True,
        for_current: bool = False,
    ) -> Plottable:
        graph_type, encoding_type, encoding_key = _MAPPED_PROPERTY_ENCODING_METHODS[method]
        return self.__encode(graph_type, encoding_type, encoding_key, column=column,
            categorical_mapping=categorical_mapping, default_mapping=default_mapping,
            for_default=for_default, for_current=for_current)

    def _encode_text_binding_method(
        self,
        method: str,
        column: str,
        categorical_mapping: Optional[Dict[Any, str]] = None,
        default_mapping: Optional[str] = None,
        for_default: bool = True,
        for_current: bool = False,
    ) -> Plottable:
        if categorical_mapping is not None or default_mapping is not None:
            raise ValueError(_TEXT_MAPPING_ERROR.format(method=method))
        return self.bind(**{_TEXT_BINDING_METHODS[method]: column})

    encode_edge_size = partialmethod(_encode_mapped_property_method, "encode_edge_size")  # type: ignore[assignment, unused-ignore]
    encode_edge_weight = partialmethod(_encode_mapped_property_method, "encode_edge_weight")  # type: ignore[assignment, unused-ignore]
    encode_point_opacity = partialmethod(_encode_mapped_property_method, "encode_point_opacity")  # type: ignore[assignment, unused-ignore]
    encode_edge_opacity = partialmethod(_encode_mapped_property_method, "encode_edge_opacity")  # type: ignore[assignment, unused-ignore]
    encode_point_label = partialmethod(_encode_text_binding_method, "encode_point_label")  # type: ignore[assignment, unused-ignore]
    encode_edge_label = partialmethod(_encode_text_binding_method, "encode_edge_label")  # type: ignore[assignment, unused-ignore]
    encode_point_title = partialmethod(_encode_text_binding_method, "encode_point_title")  # type: ignore[assignment, unused-ignore]
    encode_edge_title = partialmethod(_encode_text_binding_method, "encode_edge_title")  # type: ignore[assignment, unused-ignore]


    def encode_point_icon(
        self,
        column: str,
        categorical_mapping: Optional[Dict[Any, str]] = None,
        continuous_binning: Optional[List[Any]] = None,
        default_mapping: Optional[str] = None,
        comparator: Optional[Callable[[Any, Any], int]] = None,
        for_default: bool = True,
        for_current: bool = False,
        as_text: bool = False,
        blend_mode: Optional[str] = None,
        style: Optional[Dict[str, Any]] = None,
        border: Optional[Dict[str, Any]] = None,
        shape: Optional[str] = None,
    ) -> Plottable:
        """Set node icon with more control than bind(). Values from Font Awesome 4 such as "laptop": https://fontawesome.com/v4.7.0/icons/ , image URLs (http://...), and data URIs (data:...). When as_text=True is enabled, values are instead interpreted as raw strings.

        :param column: Data column name
        :type column: str

        :param categorical_mapping: Mapping from column values to icon name strings. Ex: {"toyota": 'car', "ford": 'truck'}
        :type categorical_mapping: Optional[dict]

        :param default_mapping: Augment categorical_mapping with mapping for values not in categorical_mapping. Ex: default_mapping=50.
        :type default_mapping: Optional[Union[int,float]]

        :param for_default: Use encoding for when no user override is set. Default on.
        :type for_default: Optional[bool]

        :param for_current: Use encoding as currently active. Clearing the active encoding resets it to default, which may be different. Default off.
        :type for_current: Optional[bool]

        :param as_text: Values should instead be treated as raw strings, instead of icons and images. (Default False.)
        :type as_text: Optional[bool]

        :param blend_mode: CSS blend mode
        :type blend_mode: Optional[str]

        :param style: CSS filter properties - opacity, saturation, luminosity, grayscale, and more
        :type style: Optional[dict]

        :param border: Border properties - 'width', 'color', and 'storke'
        :type border: Optional[dict]

        :returns: Plotter
        :rtype: Plotter

        **Example: Set a string column of icons for the point icons, same as bind(point_icon='my_column')**
            ::

                g2a = g.encode_point_icon('my_icons_column')

        **Example: Map specific values to specific icons, including with a default**
            ::

                g2a = g.encode_point_icon('brands', categorical_mapping={'toyota': 'car', 'ford': 'truck'})
                g2b = g.encode_point_icon('brands', categorical_mapping={'toyota': 'car', 'ford': 'truck'}, default_mapping='question')

        **Example: Map countries to abbreviations**
            ::

                g2b = g.encode_point_icon('country_abbrev', as_text=True)
                g2b = g.encode_point_icon('country', as_text=True, categorical_mapping={'England': 'UK', 'America': 'US'}, default_mapping='')

        **Example: Border**
            ::

                g2b = g.encode_point_icon('country', border={'width': 3, color: 'black', 'stroke': 'dashed'}, 'categorical_mapping={'England': 'UK', 'America': 'US'})

        """

        return self.__encode('point', 'icon', 'pointIconEncoding', column=column,
            categorical_mapping=categorical_mapping, continuous_binning=continuous_binning, default_mapping=default_mapping,
            comparator=comparator,
            for_default=for_default, for_current=for_current,
            as_text=as_text, blend_mode=blend_mode, style=style, border=border, shape=shape)

    def encode_edge_icon(
        self,
        column: str,
        categorical_mapping: Optional[Dict[Any, str]] = None,
        continuous_binning: Optional[List[Any]] = None,
        default_mapping: Optional[str] = None,
        comparator: Optional[Callable[[Any, Any], int]] = None,
        for_default: bool = True,
        for_current: bool = False,
        as_text: bool = False,
        blend_mode: Optional[str] = None,
        style: Optional[Dict[str, Any]] = None,
        border: Optional[Dict[str, Any]] = None,
        shape: Optional[str] = None,
    ) -> Plottable:
        """Set edge icon with more control than bind() Values from Font Awesome 4 such as "laptop": https://fontawesome.com/v4.7.0/icons/ , image URLs (http://...), and data URIs (data:...). When as_text=True is enabled, values are instead interpreted as raw strings.

        :param column: Data column name
        :type column: str

        :param categorical_mapping: Mapping from column values to icon name strings. Ex: {"toyota": 'car', "ford": 'truck'}
        :type categorical_mapping: Optional[dict]

        :param default_mapping: Augment categorical_mapping with mapping for values not in categorical_mapping. Ex: default_mapping=50.
        :type default_mapping: Optional[Union[int,float]]

        :param for_default: Use encoding for when no user override is set. Default on.
        :type for_default: Optional[bool]

        :param for_current: Use encoding as currently active. Clearing the active encoding resets it to default, which may be different. Default off.
        :type for_current: Optional[bool]

        :param as_text: Values should instead be treated as raw strings, instead of icons and images. (Default False.)
        :type as_text: Optional[bool]

        :returns: Plotter
        :rtype: Plotter

        **Example: Set a string column of icons for the edge icons, same as bind(edge_icon='my_column')**
            ::

                g2a = g.encode_edge_icon('my_icons_column')

        **Example: Map specific values to specific icons, including with a default**
            ::

                g2a = g.encode_edge_icon('brands', categorical_mapping={'toyota': 'car', 'ford': 'truck'})
                g2b = g.encode_edge_icon('brands', categorical_mapping={'toyota': 'car', 'ford': 'truck'}, default_mapping='question')

        **Example: Map countries to abbreviations**
            ::

                g2a = g.encode_edge_icon('country_abbrev', as_text=True)
                g2b = g.encode_edge_icon('country', as_text=True, categorical_mapping={'England': 'UK', 'America': 'US'}, default_mapping='')

        **Example: Border**
            ::

                g2b = g.encode_edge_icon('country', border={'width': 3, color: 'black', 'stroke': 'dashed'}, 'categorical_mapping={'England': 'UK', 'America': 'US'})

        """
        return self.__encode('edge', 'icon', 'edgeIconEncoding', column=column,
            categorical_mapping=categorical_mapping, continuous_binning=continuous_binning, default_mapping=default_mapping,
            comparator=comparator,
            for_default=for_default, for_current=for_current,
            as_text=as_text, blend_mode=blend_mode, style=style, border=border, shape=shape)


    def encode_point_badge(
        self,
        column: str,
        position: str = 'TopRight',
        categorical_mapping: Optional[Dict[Any, Any]] = None,
        continuous_binning: Optional[List[Any]] = None,
        default_mapping: Optional[Any] = None,
        comparator: Optional[Callable[[Any, Any], int]] = None,
        color: Optional[str] = None,
        bg: Optional[str] = None,
        fg: Optional[str] = None,
        for_current: bool = False,
        for_default: bool = True,
        as_text: Optional[bool] = None,
        blend_mode: Optional[str] = None,
        style: Optional[Dict[str, Any]] = None,
        border: Optional[Dict[str, Any]] = None,
        shape: Optional[str] = None,
    ) -> Plottable:
        return self.__encode_badge('point', column, position,
            categorical_mapping=categorical_mapping, continuous_binning=continuous_binning, default_mapping=default_mapping, comparator=comparator,
            color=color, bg=bg, fg=fg,
            for_current=for_current, for_default=for_default,
            as_text=as_text, blend_mode=blend_mode, style=style, border=border, shape=shape)


    def encode_edge_badge(
        self,
        column: str,
        position: str = 'TopRight',
        categorical_mapping: Optional[Dict[Any, Any]] = None,
        continuous_binning: Optional[List[Any]] = None,
        default_mapping: Optional[Any] = None,
        comparator: Optional[Callable[[Any, Any], int]] = None,
        color: Optional[str] = None,
        bg: Optional[str] = None,
        fg: Optional[str] = None,
        for_current: bool = False,
        for_default: bool = True,
        as_text: Optional[bool] = None,
        blend_mode: Optional[str] = None,
        style: Optional[Dict[str, Any]] = None,
        border: Optional[Dict[str, Any]] = None,
        shape: Optional[str] = None,
    ) -> Plottable:

        return self.__encode_badge('edge', column, position,
            categorical_mapping=categorical_mapping, continuous_binning=continuous_binning, default_mapping=default_mapping, comparator=comparator,
            color=color, bg=bg, fg=fg,
            for_current=for_current, for_default=for_default,
            as_text=as_text, blend_mode=blend_mode, style=style, border=border, shape=shape)

    def __encode_kepler_item(self, item_type: Optional[str] = None, item_dict: Optional[dict] = None, replace_encoding: Optional[dict] = None) -> Plottable:
        """
        Internal helper to add or replace Kepler encoding.

        Args:
            item_type: 'datasets', 'layers', 'options', or 'config'
            item_dict: The dictionary representation of the item to append or replace
            replace_encoding: Complete encoding dict to replace existing (for encode_kepler)

        Returns:
            New Plotter instance with the encoding updated
        """
        # Deep copy complex encodings
        res = copy.copy(self)
        res._complex_encodings = copy.deepcopy(self._complex_encodings)

        if replace_encoding is not None:
            # Replace entire encoding (for encode_kepler)
            # Ensure encodingType is set to "kepler"
            replace_encoding['encodingType'] = 'kepler'
            replace_encoding['graphType'] = 'point'
            res._complex_encodings['node_encodings']['default']['pointKeplerEncoding'] = replace_encoding
        else:
            # Append or replace item
            kepler_encoding = res._complex_encodings['node_encodings']['default'].get('pointKeplerEncoding', {
                'encodingType': 'kepler',
                'graphType': 'point',
                'datasets': [],
                'layers': [],
                'options': {},
                'config': {}
            })

            # For datasets and layers, append to array
            # For options and config, replace the dict
            if item_type in ('datasets', 'layers'):
                kepler_encoding[item_type].append(item_dict)
            elif item_type in ('options', 'config'):
                kepler_encoding[item_type] = item_dict

            res._complex_encodings['node_encodings']['default']['pointKeplerEncoding'] = kepler_encoding

        res._dataset_id = None
        return res

    # Overload for raw_dict mode
    @overload
    def encode_kepler_dataset(
        self,
        raw_dict: Dict[str, Any]
    ) -> Plottable:
        ...

    # Overload for nodes dataset
    @overload
    def encode_kepler_dataset(
        self,
        raw_dict: None = None,
        *,
        id: Optional[str] = None,
        type: Literal["nodes"] = "nodes",
        label: Optional[str] = None,
        include: Optional[List[str]] = None,
        exclude: Optional[List[str]] = None,
        computed_columns: Optional[Dict[str, Any]] = None
    ) -> Plottable:
        ...

    # Overload for edges dataset
    @overload
    def encode_kepler_dataset(
        self,
        raw_dict: None = None,
        *,
        id: Optional[str] = None,
        type: Literal["edges"] = "edges",
        label: Optional[str] = None,
        include: Optional[List[str]] = None,
        exclude: Optional[List[str]] = None,
        map_node_coords: Optional[bool] = None,
        map_node_coords_mapping: Optional[Dict[str, str]] = None,
        computed_columns: Optional[Dict[str, Any]] = None
    ) -> Plottable:
        ...

    # Overload for countries/zeroOrderAdminRegions dataset
    @overload
    def encode_kepler_dataset(
        self,
        raw_dict: None = None,
        *,
        id: Optional[str] = None,
        type: Literal["countries", "zeroOrderAdminRegions"] = "countries",
        label: Optional[str] = None,
        include: Optional[List[str]] = None,
        exclude: Optional[List[str]] = None,
        resolution: Optional[Literal[10, 50, 110]] = None,
        boundary_lakes: Optional[bool] = None,
        filter_countries_by_col: Optional[str] = None,
        include_countries: Optional[List[str]] = None,
        exclude_countries: Optional[List[str]] = None,
        computed_columns: Optional[Dict[str, Any]] = None
    ) -> Plottable:
        ...

    # Overload for states/provinces/firstOrderAdminRegions dataset
    @overload
    def encode_kepler_dataset(
        self,
        raw_dict: None = None,
        *,
        id: Optional[str] = None,
        type: Literal["states", "provinces", "firstOrderAdminRegions"] = "states",
        label: Optional[str] = None,
        include: Optional[List[str]] = None,
        exclude: Optional[List[str]] = None,
        boundary_lakes: Optional[bool] = None,
        filter_states_by_col: Optional[str] = None,
        include_states: Optional[List[str]] = None,
        exclude_states: Optional[List[str]] = None,
        computed_columns: Optional[Dict[str, Any]] = None
    ) -> Plottable:
        ...

    def encode_kepler_dataset(
        self,
        *args: Any,
        **kwargs: Any
    ) -> Plottable:
        """Add a Kepler.gl dataset to the encoding.

        Accepts same parameters as :class:`graphistry.kepler.KeplerDataset`.
        Returns a new Plotter instance with the dataset appended (immutable pattern).

        :param raw_dict: Native Kepler.gl dataset dictionary (if provided, all other params ignored)
        :type raw_dict: Optional[Dict[str, Any]]
        :param id: Dataset identifier (auto-generated if None)
        :type id: Optional[str]
        :param type: Dataset type - 'nodes', 'edges', 'countries', 'states', etc.
        :type type: Optional[str]
        :param label: Display label (defaults to id)
        :type label: Optional[str]
        :param include: Columns to include (whitelist)
        :type include: Optional[List[str]]
        :param exclude: Columns to exclude (blacklist)
        :type exclude: Optional[List[str]]
        :param computed_columns: Computed/aggregated columns for data enrichment
        :type computed_columns: Optional[Dict[str, Any]]
        :param map_node_coords: Auto-map source/target node coordinates to edges (edges only)
        :type map_node_coords: Optional[bool]
        :param map_node_coords_mapping: Custom column names for mapped coordinates (edges only)
        :type map_node_coords_mapping: Optional[Dict[str, str]]
        :param resolution: Map resolution - 10 (high), 50 (medium), 110 (low) (geographic datasets only)
        :type resolution: Optional[Literal[10, 50, 110]]
        :param boundary_lakes: Include lake boundaries (geographic datasets only)
        :type boundary_lakes: Optional[bool]
        :return: New Plotter instance with the dataset added
        :rtype: Plottable

        **Example: Node dataset**
            ::

                g = g.encode_kepler_dataset(id="companies", type="nodes", label="Companies")

        **Example: Edge dataset with coordinate mapping**
            ::

                g = g.encode_kepler_dataset(
                    id="relationships",
                    type="edges",
                    map_node_coords=True
                )

        **Example: Countries dataset**
            ::

                g = g.encode_kepler_dataset(
                    id="countries",
                    type="countries",
                    resolution=50
                )

        See :class:`graphistry.kepler.KeplerDataset` for complete parameter documentation.
        """
        dataset = KeplerDataset(*args, **kwargs)

        # Use helper to add dataset
        return self.__encode_kepler_item('datasets', dataset.to_dict())

    def encode_kepler_layer(
        self,
        raw_dict: Dict[str, Any]
    ) -> Plottable:
        """Add a Kepler.gl layer to the encoding.

        Accepts native Kepler.gl layer dictionary (same as :class:`graphistry.kepler.KeplerLayer`).
        Returns a new Plotter instance with the layer appended (immutable pattern).

        :param raw_dict: Native Kepler.gl layer dictionary with structure: {'id': ..., 'type': ..., 'config': {...}}
        :type raw_dict: Dict[str, Any]
        :return: New Plotter instance with the layer added
        :rtype: Plottable

        **Example: Point layer**
            ::

                g = g.encode_kepler_layer({
                    "id": "my-layer",
                    "type": "point",
                    "config": {
                        "dataId": "my-dataset",
                        "columns": {"lat": "latitude", "lng": "longitude"},
                        "color": [255, 140, 0]
                    }
                })

        **Example: Arc layer**
            ::

                g = g.encode_kepler_layer({
                    "id": "connections",
                    "type": "arc",
                    "config": {
                        "dataId": "edges",
                        "columns": {
                            "lat0": "edgeSourceLatitude",
                            "lng0": "edgeSourceLongitude",
                            "lat1": "edgeTargetLatitude",
                            "lng1": "edgeTargetLongitude"
                        }
                    }
                })

        See :class:`graphistry.kepler.KeplerLayer` and :ref:`kepler-layer-format` for layer format details.
        """
        layer = KeplerLayer(raw_dict)

        # Use helper to add layer
        return self.__encode_kepler_item('layers', layer.to_dict())

    @overload
    def encode_kepler_options(
        self,
        raw_dict: Dict[str, Any]
    ) -> Plottable:
        ...

    @overload
    def encode_kepler_options(
        self,
        raw_dict: None = None,
        *,
        center_map: Optional[bool] = None,
        read_only: Optional[bool] = None,
    ) -> Plottable:
        ...

    def encode_kepler_options(self, *args: Any, **kwargs: Any) -> Plottable:
        """Apply Kepler.gl visualization options to the plotter.

        Accepts same parameters as :class:`graphistry.kepler.KeplerOptions`.
        Returns a new Plotter instance with the options applied (immutable pattern).

        :param raw_dict: Native Kepler.gl options dictionary (if provided, all other params ignored)
        :type raw_dict: Optional[Dict[str, Any]]
        :param center_map: Auto-center map on data (default: True)
        :type center_map: Optional[bool]
        :param read_only: Disable map interactions (default: False)
        :type read_only: Optional[bool]
        :return: New Plotter instance with the options applied
        :rtype: Plottable

        **Example: Structured params**
            ::

                g = g.encode_kepler_options(center_map=True, read_only=False)

        **Example: Native format**
            ::

                g = g.encode_kepler_options({"centerMap": True, "readOnly": False})

        See :class:`graphistry.kepler.KeplerOptions` for complete parameter documentation.
        """
        options = KeplerOptions(*args, **kwargs)

        # Use helper to set options
        return self.__encode_kepler_item('options', options.to_dict())

    @overload
    def encode_kepler_config(
        self,
        raw_dict: Dict[str, Any]
    ) -> Plottable:
        ...

    @overload
    def encode_kepler_config(
        self,
        raw_dict: None = None,
        *,
        cull_unused_columns: Optional[bool] = None,
        overlay_blending: Optional[Literal['normal', 'additive', 'subtractive']] = None,
        tile_style: Optional[Dict[str, Any]] = None
    ) -> Plottable:
        ...

    def encode_kepler_config(self, *args: Any, **kwargs: Any) -> Plottable:
        """Apply Kepler.gl configuration settings to the plotter.

        Accepts same parameters as :class:`graphistry.kepler.KeplerConfig`.
        Returns a new Plotter instance with the config applied (immutable pattern).

        :param raw_dict: Native Kepler.gl config dictionary (if provided, all other params ignored)
        :type raw_dict: Optional[Dict[str, Any]]
        :param cull_unused_columns: Remove columns not used by layers (default: True)
        :type cull_unused_columns: Optional[bool]
        :param overlay_blending: Blend mode - 'normal', 'additive', 'subtractive' (default: 'normal')
        :type overlay_blending: Optional[Literal['normal', 'additive', 'subtractive']]
        :param tile_style: Base map tile style configuration
        :type tile_style: Optional[Dict[str, Any]]
        :return: New Plotter instance with the config applied
        :rtype: Plottable

        **Example: Structured params**
            ::

                g = g.encode_kepler_config(
                    cull_unused_columns=True,
                    overlay_blending='additive'
                )

        **Example: Native format**
            ::

                g = g.encode_kepler_config({
                    "cullUnusedColumns": True,
                    "overlayBlending": "additive"
                })

        See :class:`graphistry.kepler.KeplerConfig` for complete parameter documentation.
        """
        config = KeplerConfig(*args, **kwargs)

        # Use helper to set config
        return self.__encode_kepler_item('config', config.to_dict())

    def encode_kepler(self, kepler_encoding: Union[Dict[str, Any], KeplerEncoding]) -> Plottable:
        """Apply a complete Kepler.gl encoding to the plotter.

        Accepts a :class:`graphistry.kepler.KeplerEncoding` object or plain dictionary.
        Returns a new Plotter instance with the encoding applied (immutable pattern).

        :param kepler_encoding: KeplerEncoding object or dict with structure: {'datasets': [...], 'layers': [...], 'options': {...}, 'config': {...}}
        :type kepler_encoding: Union[Dict[str, Any], KeplerEncoding]
        :return: New Plotter instance with the Kepler encoding applied
        :rtype: Plottable

        **Example: Using KeplerEncoding container**
            ::

                from graphistry import KeplerEncoding, KeplerDataset, KeplerLayer

                kepler = (KeplerEncoding()
                         .with_dataset(KeplerDataset(id="points", type="nodes"))
                         .with_layer(KeplerLayer({
                             "id": "point-layer",
                             "type": "point",
                             "config": {"dataId": "points", "columns": {"lat": "lat", "lng": "lng"}}
                         })))
                g = g.encode_kepler(kepler)

        **Example: Using plain dict**
            ::

                kepler_dict = {
                    'datasets': [{'info': {'id': 'points'}, 'type': 'nodes'}],
                    'layers': [{'id': 'point-layer', 'type': 'point', 'config': {'dataId': 'points'}}],
                    'options': {'centerMap': True},
                    'config': {'cullUnusedColumns': True}
                }
                g = g.encode_kepler(kepler_dict)

        See :class:`graphistry.kepler.KeplerEncoding` for complete documentation.
        """
        # Handle both KeplerEncoding instances and dict-like objects
        if isinstance(kepler_encoding, KeplerEncoding):
            kepler_dict = kepler_encoding.to_dict()
        else:
            kepler_dict = kepler_encoding.copy()

        # Use helper to replace entire encoding
        return self.__encode_kepler_item(replace_encoding=kepler_dict)

    def __encode_badge(
        self,
        graph_type: str,
        column: str,
        position: str = "TopRight",
        categorical_mapping: Optional[Dict[Any, Any]] = None,
        continuous_binning: Optional[List[Any]] = None,
        default_mapping: Optional[Any] = None,
        comparator: Optional[Callable[[Any, Any], int]] = None,
        color: Optional[str] = None,
        bg: Optional[str] = None,
        fg: Optional[str] = None,
        for_current: bool = False,
        for_default: bool = True,
        as_text: Optional[bool] = None,
        blend_mode: Optional[str] = None,
        style: Optional[Dict[str, Any]] = None,
        border: Optional[Dict[str, Any]] = None,
        shape: Optional[str] = None,
    ) -> Plottable:
        return self.__encode(graph_type, f'badge{position}', f'{graph_type}Badge{position}Encoding',
            column,
            as_categorical=not (categorical_mapping is None),
            as_continuous=not (continuous_binning is None),
            categorical_mapping=categorical_mapping,
            default_mapping=default_mapping,
            for_current=for_current, for_default=for_default,
            as_text=as_text, blend_mode=blend_mode, style=style, border=border,
            continuous_binning=continuous_binning,
            comparator=comparator,
            color=color, bg=bg, fg=fg, shape=shape)


    def __encode(
        self,
        graph_type: str,
        feature: str,
        feature_binding: str,
        column: str,
        palette: Optional[List[str]] = None,
        as_categorical: Optional[bool] = None,
        as_continuous: Optional[bool] = None,
        categorical_mapping: Optional[Dict[Any, Any]] = None,
        default_mapping: Optional[Any] = None,
        for_default: bool = True,
        for_current: bool = False,
        as_text: Optional[bool] = None,
        blend_mode: Optional[str] = None,
        style: Optional[Dict[str, Any]] = None,
        border: Optional[Dict[str, Any]] = None,
        continuous_binning: Optional[List[Any]] = None,
        comparator: Optional[Callable[[Any, Any], int]] = None,
        color: Optional[str] = None,
        bg: Optional[str] = None,
        fg: Optional[str] = None,
        shape: Optional[str] = None,
    ) -> Plottable:
        
        #TODO check set to api=3?

        if not (graph_type in ['point', 'edge']):
            raise ValueError({
                'message': 'graph_type must be "point" or "edge"',
                'data': {'graph_type': graph_type } })

        if (categorical_mapping is None) and (palette is None) and (continuous_binning is None) and not feature.startswith('badge'):
            return self.bind(**{f'{graph_type}_{feature}': column})

        transform = None
        if not (categorical_mapping is None):
            if not (isinstance(categorical_mapping, dict)):
                raise ValueError({
                    'message': 'categorical mapping should be a dict mapping column names to values',
                    'data': { 'categorical_mapping': categorical_mapping, 'type': str(type(categorical_mapping)) }})
            transform = {
                'variation': 'categorical',
                'mapping': {
                    'categorical': {
                        'fixed': categorical_mapping,
                        **({} if default_mapping is None else {'other': default_mapping})
                    }
                }
            }
        elif not (palette is None):

            #TODO ensure that it is a color? Unclear behavior for sizes, weights, etc.

            if not (isinstance(palette, list)) or not all([isinstance(x, str) for x in palette]):
                raise ValueError({
                    'message': 'palette should be a list of color-like strings: ["#FFFFFF", "white", ...]',
                    'data': { 'palette': palette, 'type': str(type(palette)) }})

            is_categorical = None
            if not (as_categorical is None):
                is_categorical = as_categorical
            elif not (as_continuous is None):
                is_categorical = not as_continuous
            else:
                raise ValueError({'message': 'Must pass in at least one of as_categorical, as_continuous, or categorical_mapping'})

            transform = {
                'variation': 'categorical' if is_categorical else 'continuous',
                'colors': palette
            }
        elif not (continuous_binning is None):
            if not (isinstance(continuous_binning, list)):
                raise ValueError({
                    'message': 'continous_binning should be a list of [comparable or None, mapped_value]',
                    'data': { 'continuous_binning': continuous_binning, 'type': str(type(continuous_binning)) }})

            if as_categorical:
                raise ValueError({'message': 'as_categorical cannot be True when continuous_binning is provided'})
            if as_continuous is False:
                raise ValueError({'message': 'as_continuous cannot be False when continuous_binning is set'})

            transform = {
                'variation': 'continuous',
                'mapping': {
                    'continuous': {
                        'bins': continuous_binning,
                        **({} if comparator is None else {'comparator': comparator}),
                        **({} if default_mapping is None else {'other': default_mapping})
                    }
                }
            }
        elif feature.startswith('badge'):
            transform = {'variation': 'categorical'}
        else:
            raise ValueError({'message': 'Must pass one of parameters palette or categorical_mapping'})

        encoding = {
            'graphType': graph_type,
            'encodingType': feature,
            'attribute': column,
            **transform,
            **({'bg':        bg} if not         (bg is None) else {}),  # noqa: E241,E271
            **({'color':     color} if not      (color is None) else {}),  # noqa: E241,E271
            **({'fg':        fg} if not         (fg is None) else {}),  # noqa: E241,E271
            **({'asText':    as_text} if not    (as_text is None) else {}),  # noqa: E241,E271
            **({'blendMode': blend_mode} if not (blend_mode is None) else {}),  # noqa: E241,E271
            **({'style':     style} if not      (style is None) else {}),  # noqa: E241,E271
            **({'border':    border} if not     (border is None) else {}),  # noqa: E241,E271
            **({'shape':     shape} if not      (shape is None) else {})  # noqa: E241,E271
        }

        complex_encodings = copy.deepcopy(self._complex_encodings)

        #point -> node
        graph_type_2 = 'node' if graph_type == 'point' else graph_type

        #NOTE: parameter feature_binding for cases like Legend
        if graph_type_2 == 'node':
            if for_current:
                complex_encodings['node_encodings']['current'][feature_binding] = encoding
            if for_default:
                complex_encodings['node_encodings']['default'][feature_binding] = encoding
        else:  # edge
            if for_current:
                complex_encodings['edge_encodings']['current'][feature_binding] = encoding
            if for_default:
                complex_encodings['edge_encodings']['default'][feature_binding] = encoding

        res = copy.copy(self)
        res._complex_encodings = complex_encodings
        res._dataset_id = None
        return res


    def bind(self,
            source: Optional[str] = None,
            destination: Optional[str] = None,
            node: Optional[str] = None,
            edge: Optional[str] = None,
            edge_title: Optional[str] = None,
            edge_label: Optional[str] = None,
            edge_color: Optional[str] = None,
            edge_weight: Optional[str] = None,
            edge_size: Optional[str] = None,
            edge_opacity: Optional[str] = None,
            edge_icon: Optional[str] = None,
            edge_source_color: Optional[str] = None,
            edge_destination_color: Optional[str] = None,
            point_title: Optional[str] = None,
            point_label: Optional[str] = None,
            point_color: Optional[str] = None,
            point_weight: Optional[str] = None,
            point_size: Optional[str] = None,
            point_opacity: Optional[str] = None,
            point_icon: Optional[str] = None,
            point_x: Optional[str] = None,
            point_y: Optional[str] = None,
            point_longitude: Optional[str] = None,
            point_latitude: Optional[str] = None,
            dataset_id: Optional[str] = None,
            url: Optional[str] = None,
            nodes_file_id: Optional[str] = None,
            edges_file_id: Optional[str] = None,
            schema: Optional[Any] = None,
        ) -> Plottable:
        """Relate data attributes to graph structure and visual representation. To facilitate reuse and replayable notebooks, the binding call is chainable. Invocation does not effect the old binding: it instead returns a new Plotter instance with the new bindings added to the existing ones. Both the old and new bindings can then be used for different graphs.

        :param source: Attribute containing an edge's source ID
        :type source: Optional[str]

        :param destination: Attribute containing an edge's destination ID
        :type destination: Optional[str]

        :param node: Attribute containing a node's ID
        :type node: Optional[str]

        :param edge: Attribute containing an edge's ID
        :type edge: Optional[str]

        :param edge_title: Attribute overriding edge's minimized label text. By default, the edge source and destination is used.
        :type edge_title: Optional[str]

        :param edge_label: Attribute overriding edge's expanded label text. By default, scrollable list of attribute/value mappings.
        :type edge_label: Optional[str]

        :param edge_color: Attribute overriding edge's color. rgba (int64) or int32 palette index, see `palette <https://graphistry.github.io/docs/legacy/api/0.9.2/api.html#extendedpalette>`_ definitions for values. Based on Color Brewer.
        :type edge_color: Optional[str]

        :param edge_source_color: Attribute overriding edge's source color if no edge_color, as an rgba int64 value.
        :type edge_source_color: Optional[str]

        :param edge_destination_color: Attribute overriding edge's destination color if no edge_color, as an rgba int64 value.
        :type edge_destination_color: Optional[str]

        :param edge_weight: Attribute overriding edge weight. Default is 1. Advanced layout controls will relayout edges based on this value.
        :type edge_weight: Optional[str]

        :param point_title: Attribute overriding node's minimized label text. By default, the node ID is used.
        :type point_title: Optional[str]

        :param point_label: Attribute overriding node's expanded label text. By default, scrollable list of attribute/value mappings.
        :type point_label: Optional[str]

        :param point_color: Attribute overriding node's color.rgba (int64) or int32 palette index, see `palette <https://graphistry.github.io/docs/legacy/api/0.9.2/api.html#extendedpalette>`_ definitions for values. Based on Color Brewer.
        :type point_color: Optional[str]

        :param point_size: Attribute overriding node's size. By default, uses the node degree. The visualization will normalize point sizes and adjust dynamically using semantic zoom.
        :type point_size: Optional[str]

        :param point_x: Attribute overriding node's initial x position. Combine with ".settings(url_params={'play': 0}))" to create a custom layout
        :type point_x: Optional[str]

        :param point_y: Attribute overriding node's initial y position. Combine with ".settings(url_params={'play': 0}))" to create a custom layout
        :type point_y: Optional[str]

        :param point_longitude: Attribute containing node's longitude coordinate for geographic visualization. Combine with ".settings(url_params={'play': 0}))" to create a custom layout
        :type point_longitude: Optional[str]

        :param point_latitude: Attribute containing node's latitude coordinate for geographic visualization. Combine with ".settings(url_params={'play': 0}))" to create a custom layout
        :type point_latitude: Optional[str]

        :param dataset_id: Remote dataset id
        :type dataset_id: Optional[str]

        :param url: Remote dataset URL
        :type url: Optional[str]

        :param nodes_file_id: Remote nodes file id
        :type nodes_file_id: Optional[str]

        :param edges_file_id: Remote edges file id
        :type edges_file_id: Optional[str]

        :param schema: Optional experimental public GFQL schema declaration from ``graphistry.schema``.
        :type schema: Optional[Any]

        :returns: Plotter
        :rtype: Plotter

        **Example: Minimal**

            ::

                import graphistry
                g = graphistry.bind()
                g = g.bind(source='src', destination='dst')

        **Example: Node colors**

            ::

                import graphistry
                g = graphistry.bind()
                g = g.bind(source='src', destination='dst',
                           node='id', point_color='color')

        **Example: Chaining**

            ::

                import graphistry
                g = graphistry.bind(source='src', destination='dst', node='id')

                g1 = g.bind(point_color='color1', point_size='size1')

                g.bind(point_color='color1b')

                g2a = g1.bind(point_color='color2a')
                g2b = g1.bind(point_color='color2b', point_size='size2b')

                g3a = g2a.bind(point_size='size3a')
                g3b = g2b.bind(point_size='size3b')

        In the above **Chaining** example, all bindings use src/dst/id. Colors and sizes bind to:

            ::

                g: default/default
                g1: color1/size1
                g2a: color2a/size1
                g2b: color2b/size2b
                g3a: color2a/size3a
                g3b: color2b/size3b
        """
        res = copy.copy(self)
        res._source = source or self._source
        res._destination = destination or self._destination
        res._node = node or self._node
        res._edge = edge or self._edge

        res._edge_title = edge_title or self._edge_title
        res._edge_label = edge_label or self._edge_label
        res._edge_color = edge_color or self._edge_color
        res._edge_source_color = edge_source_color or self._edge_source_color
        res._edge_destination_color = edge_destination_color or self._edge_destination_color
        res._edge_size = edge_size or self._edge_size
        res._edge_weight = edge_weight or self._edge_weight
        res._edge_icon = edge_icon or self._edge_icon
        res._edge_opacity = edge_opacity or self._edge_opacity

        res._point_title = point_title or self._point_title
        res._point_label = point_label or self._point_label
        res._point_color = point_color or self._point_color
        res._point_size = point_size or self._point_size
        res._point_weight = point_weight or self._point_weight
        res._point_opacity = point_opacity or self._point_opacity
        res._point_icon = point_icon or self._point_icon
        res._point_x = point_x or self._point_x
        res._point_y = point_y or self._point_y
        res._point_longitude = point_longitude or self._point_longitude
        res._point_latitude = point_latitude or self._point_latitude
        res._dataset_id = dataset_id or self._dataset_id
        res._url = url or self._url
        res._nodes_file_id = nodes_file_id or self._nodes_file_id
        res._edges_file_id = edges_file_id or self._edges_file_id
        res._gfql_schema = schema if schema is not None else self._gfql_schema

        # Invalidate dataset_id if we're changing encodings, not setting IDs
        encoding_params_changed = any([
            edge_title, edge_label, edge_color, edge_source_color,
            edge_destination_color, edge_size, edge_weight, edge_icon, edge_opacity,
            point_title, point_label, point_color, point_size, point_weight,
            point_opacity, point_icon, point_x, point_y, point_longitude, point_latitude
        ])
        id_params_set = any([dataset_id, url, nodes_file_id, edges_file_id])

        if encoding_params_changed and not id_params_set:
            res._dataset_id = None

        return res

    def copy(self) -> Plottable:
        return copy.copy(self)


    def nodes(self, nodes: Union[Callable, Any], node=None, *args, **kwargs) -> Plottable:
        """Specify the set of nodes and associated data.
        If a callable, will be called with current Plotter and whatever positional+named arguments

        Must include any nodes referenced in the edge list.

        :param nodes: Nodes and their attributes.
        :type nodes: Pandas dataframe or Callable

        :returns: Plotter
        :rtype: Plotter

        **Example**
        
        ::

                import graphistry

                es = pandas.DataFrame({'src': [0,1,2], 'dst': [1,2,0]})
                g = graphistry
                    .bind(source='src', destination='dst')
                    .edges(es)

                vs = pandas.DataFrame({'v': [0,1,2], 'lbl': ['a', 'b', 'c']})
                g = g.bind(node='v').nodes(vs)

                g.plot()

        **Example**
        
        ::

                import graphistry

                es = pandas.DataFrame({'src': [0,1,2], 'dst': [1,2,0]})
                g = graphistry.edges(es, 'src', 'dst')

                vs = pandas.DataFrame({'v': [0,1,2], 'lbl': ['a', 'b', 'c']})
                g = g.nodes(vs, 'v)

                g.plot()


        **Example**
        
        ::

                import graphistry

                def sample_nodes(g, n):
                    return g._nodes.sample(n)

                df = pandas.DataFrame({'id': [0,1,2], 'v': [1,2,0]})

                graphistry
                    .nodes(df, 'id')
                    ..nodes(sample_nodes, n=2)
                    ..nodes(sample_nodes, None, 2)  # equivalent
                    .plot()

        """

        base = self.bind(node=node) if node is not None else self
        if callable(nodes):
            nodes2 = nodes(base, *args, **kwargs)
            res = base.nodes(nodes2)
        else:
            _warn_unused_nodes_edges_args('nodes', 'nodes', args, kwargs)
            res = copy.copy(base)
            res._nodes = nodes
            res._gfql_search_any_categorical_columns = {
                **self._gfql_search_any_categorical_columns, "nodes": frozenset(),
            }
        # for use in text_utils.py search index
        if hasattr(res, 'search_index'):
            delattr(res, 'search_index')  # reset so that g.search will rebuild index

        if res._dataset_id is not None:
            res._dataset_id = None
            res._url = None
            res._nodes_file_id = None
            res._edges_file_id = None

        return res

    def name(self, name):
        """Upload name

        :param name: Upload name
        :type name: str"""

        res = copy.copy(self)
        res._name = name
        res._dataset_id = None
        return res

    def description(self, description):
        """Upload description

        :param description: Upload description
        :type description: str"""

        res = copy.copy(self)
        res._description = description
        res._dataset_id = None
        return res


    def edges(self: Plottable, edges: Union[Callable, Any], source=None, destination=None, edge=None, *args, **kwargs) -> Plottable:
        """Specify edge list data and associated edge attribute values.
        If a callable, will be called with current Plotter and whatever positional+named arguments

        :param edges: Edges and their attributes, or transform from Plotter to edges
        :type edges: Pandas dataframe, NetworkX graph, or IGraph graph

        :returns: Plotter
        :rtype: Plotter

        **Example**
        
        ::

                import graphistry
                df = pandas.DataFrame({'src': [0,1,2], 'dst': [1,2,0]})
                graphistry
                    .bind(source='src', destination='dst')
                    .edges(df)
                    .plot()

        **Example**
        
        ::

                import graphistry
                df = pandas.DataFrame({'src': [0,1,2], 'dst': [1,2,0], 'id': [0, 1, 2]})
                graphistry
                    .bind(source='src', destination='dst', edge='id')
                    .edges(df)
                    .plot()

        **Example**
        
        ::

                import graphistry
                df = pandas.DataFrame({'src': [0,1,2], 'dst': [1,2,0]})
                graphistry
                    .edges(df, 'src', 'dst')
                    .plot()

        **Example**
        
        ::

                import graphistry
                df = pandas.DataFrame({'src': [0,1,2], 'dst': [1,2,0], 'id': [0, 1, 2]})
                graphistry
                    .edges(df, 'src', 'dst', 'id')
                    .plot()

        **Example**
        
        ::

                import graphistry

                def sample_edges(g, n):
                    return g._edges.sample(n)

                df = pandas.DataFrame({'src': [0,1,2], 'dst': [1,2,0]})

                graphistry
                    .edges(df, 'src', 'dst')
                    .edges(sample_edges, n=2)
                    .edges(sample_edges, None, None, None, 2)  # equivalent
                    .plot()

        """

        base = self

        if not (source is None):
            base = base.bind(source=source)
        if not (destination is None):
            base = base.bind(destination=destination)
        if edge is not None:
            base = base.bind(edge=edge)

        if callable(edges):
            edges2 = edges(base, *args, **kwargs)
            res = base.edges(edges2)
        else:
            _warn_unused_nodes_edges_args('edges', 'edges', args, kwargs)
            res = copy.copy(base)
            res._edges = edges
            res._gfql_search_any_categorical_columns = {
                **self._gfql_search_any_categorical_columns, "edges": frozenset(),
            }

        if res._dataset_id is not None:
            res._dataset_id = None
            res._url = None
            res._nodes_file_id = None
            res._edges_file_id = None

        return res

    def pipe(self, graph_transform: Callable, *args, **kwargs) -> Plottable:
        """Create new Plotter derived from current

        :param graph_transform:
        :type graph_transform: Callable

        **Example: Simple**
            ::

                import graphistry

                def fill_missing_bindings(g, source='src', destination='dst):
                    return g.bind(source=source, destination=destination)

                graphistry
                    .edges(pandas.DataFrame({'src': [0,1,2], 'd': [1,2,0]}))
                    .pipe(fill_missing_bindings, destination='d')  # binds 'src'
                    .plot()
        """

        return graph_transform(self, *args, **kwargs)

    def graph(self, ig: Any) -> Plottable:
        """Specify the node and edge data.

        :param ig: NetworkX graph or an IGraph graph with node and edge attributes.
        :type ig: Any

        :returns: Plotter
        :rtype: Plotter
        """

        try:
            import igraph
            if isinstance(ig, igraph.Graph):
                logger.warning('.graph(ig) deprecated, use .from_igraph()')
                return self.from_igraph(ig)
        except ImportError:
            pass

        res = copy.copy(self)
        res._edges = ig
        res._nodes = None
        res._gfql_search_any_categorical_columns = {
            "nodes": frozenset(), "edges": frozenset(),
        }
        if res._dataset_id is not None:
            res._dataset_id = None
            res._url = None
            res._nodes_file_id = None
            res._edges_file_id = None
        return res


    def settings(
        self,
        height=None,
        url_params: Optional[URLParamsDict] = None,
        render=None,
        validate: ValidationParam = 'autofix',
        warn: bool = True
    ):
        """Specify iframe height and add URL parameter dictionary.

        Collections URL params are normalized and URL-encoded at plot time; other
        params should already be URL-safe.

        :param height: Height in pixels.
        :type height: int

        :param url_params: Dictionary of querystring parameters to append to the URL.
        :type url_params: dict

        :param render: Whether to render the visualization using the native notebook environment (default True), or return the visualization URL
        :type render: bool

        :param validate: Validation mode for url_params. 'autofix' (default) drops invalid keys/types with warnings; 'strict' raises.
        :type validate: ValidationParam

        :param warn: Whether to emit warnings in autofix mode.
        :type warn: bool

        """
        from graphistry.validate import normalize_url_params

        res = copy.copy(self)
        res._height = height or self._height
        normalized = normalize_url_params(url_params, validate=validate, warn=warn)
        res._url_params = dict(self._url_params, **normalized)
        res._render = self._render if render is None else resolve_render_mode(self, render)
        return res


    def collections(
        self,
        collections: Optional[CollectionsInput] = None,
        show_collections: Optional[bool] = None,
        collections_global_node_color: Optional[str] = None,
        collections_global_edge_color: Optional[str] = None,
        validate: ValidationParam = 'autofix',
        warn: bool = True
    ) -> 'Plottable':
        """Set collections URL parameters. Additive over previous settings.

        :param collections: List/dict of collections or JSON/URL-encoded JSON string (stored as URL-encoded JSON).
        :param show_collections: Toggle collections panel display.
        :param collections_global_node_color: Hex color for non-collection nodes (leading # stripped).
        :param collections_global_edge_color: Hex color for non-collection edges (leading # stripped).
        :param validate: Validation mode. 'autofix' (default) drops invalid collections and color fields with warnings, 'strict' raises on issues.
        :param warn: Whether to emit warnings when validate='autofix'. validate=False forces warn=False.
        """
        from graphistry.validate.validate_collections import (
            encode_collections,
            normalize_collections,
            normalize_collections_url_params,
        )

        settings: Dict[str, Any] = {}
        if collections is not None:
            normalized = normalize_collections(collections, validate=validate, warn=warn)
            settings['collections'] = encode_collections(normalized)
        extras: Dict[str, Any] = {}
        if show_collections is not None:
            extras['showCollections'] = show_collections
        if collections_global_node_color is not None:
            extras['collectionsGlobalNodeColor'] = collections_global_node_color
        if collections_global_edge_color is not None:
            extras['collectionsGlobalEdgeColor'] = collections_global_edge_color
        if extras:
            extras = normalize_collections_url_params(extras, validate=validate, warn=warn)
            settings.update(extras)

        if len(settings.keys()) > 0:
            return self.settings(url_params={**self._url_params, **settings})
        else:
            return self


    def privacy(
        self, 
        mode: Optional[Mode] = None, 
        notify: Optional[bool] = None, 
        invited_users: Optional[List[str]] = None, 
        message: Optional[str] = None,
        mode_action: Optional[ModeAction] = None
    ) -> Plottable:
        """Set local sharing mode

        :param mode: Either "private", "public", or inherit from global privacy()
        :type mode: Optional[Mode]
        :param notify: Whether to email the recipient(s) upon upload, defaults to global privacy()
        :type notify: Optional[bool]
        :param invited_users: List of recipients, where each is {"email": str, "action": str} and action is "10" (view) or "20" (edit), defaults to global privacy()
        :type invited_users: Optional[List]
        :param message: Email to send when notify=True
        :type message': Optioanl[str]
        :param mode_action: Action to take when mode is changed, defaults to global privacy()
        :type mode_action: Optional[ModeAction]

        Requires an account with sharing capabilities.

        Shared datasets will appear in recipients' galleries.

        If mode is set to "private", only accounts in invited_users list can access. Mode "public" permits viewing by any user with the URL.

        Action "10" (view) gives read access, while action "20" (edit) gives edit access, like changing the sharing mode.

        When notify is true, uploads will trigger notification emails to invitees. Email will use visualization's ".name()"

        When settings are not specified, they are inherited from the global graphistry.privacy() defaults

        **Example: Limit visualizations to current user**

            ::

                import graphistry
                graphistry.register(api=3, username='myuser', password='mypassword')
                
                #Subsequent uploads default to using .privacy() settings
                users_df = pd.DataFrame({'user': ['a','b','x'], 'boss': ['x', 'x', 'y']})
                h = graphistry.hypergraph(users_df, direct=True)
                g = h['graph']
                g = g.privacy()  # default uploads to mode="private"
                g.plot()


        **Example: Default to publicly viewable visualizations**

            ::

                import graphistry
                graphistry.register(api=3, username='myuser', password='mypassword')
                
                #Subsequent uploads default to using .privacy() settings
                users_df = pd.DataFrame({'user': ['a','b','x'], 'boss': ['x', 'x', 'y']})
                h = graphistry.hypergraph(users_df, direct=True)
                g = h['graph']
                #g = g.privacy(mode="public")  # can skip calling .privacy() for this default
                g.plot()


        **Example: Default to sharing with select teammates, and keep notifications opt-in**

            ::

                import graphistry
                graphistry.register(api=3, username='myuser', password='mypassword')
                
                #Subsequent uploads default to using .privacy() settings
                users_df = pd.DataFrame({'user': ['a','b','x'], 'boss': ['x', 'x', 'y']})
                h = graphistry.hypergraph(users_df, direct=True)
                g = h['graph']
                g = g.privacy(
                    mode="private",
                    invited_users=[
                        {"email": "friend1@acme.org", "action": "10"}, # view
                        {"email": "friend2@acme.org", "action": "20"}, # edit
                    ],
                    notify=False)
                g.plot()


        **Example: Keep visualizations public and email notifications upon upload**

            ::

                import graphistry
                graphistry.register(api=3, username='myuser', password='mypassword')
                
                #Subsequent uploads default to using .privacy() settings
                users_df = pd.DataFrame({'user': ['a','b','x'], 'boss': ['x', 'x', 'y']})
                h = graphistry.hypergraph(users_df, direct=True)
                g = h['graph']
                g = g.name('my cool viz')  # For friendlier invitations
                g = g.privacy(
                    mode="public",
                    invited_users=[
                        {"email": "friend1@acme.org", "action": "10"}, # view
                        {"email": "friend2@acme.org", "action": "20"}, # edit
                    ],
                    notify=True)
                g.plot()
        """

        res = copy.copy(self)
        res._privacy = copy.copy(self._privacy or {})
        if mode is not None:
            res._privacy['mode'] = mode
        if notify is not None:
            res._privacy['notify'] = notify
        if invited_users is not None:
            res._privacy['invited_users'] = invited_users
        if message is not None:
            res._privacy['message'] = message
        if mode_action is not None:
            res._privacy['mode_action'] = mode_action
        return res

    def server(self, v: Optional[str] = None) -> str:
        """
        Get or set the server basename, e.g., "hub.graphistry.com"

        Note that sets are global as PyGraphistry._config entries, so be careful in multi-user environments.
        """
        if v is not None:
            self.session.hostname = v
        return self.session.hostname
    
    def protocol(self, v: Optional[str] = None) -> str:
        """
        Get or set the server protocol, e.g., "https"

        Note that sets are global as PyGraphistry._config entries, so be careful in multi-user environments.
        """
        if v is not None:
            self.session.protocol = v
        return self.session.protocol
    
    def client_protocol_hostname(self, v: Optional[str] = None) -> str:
        """
        Get or set the client protocol and hostname, e.g., "https://hub.graphistry.com" .

        By default, uses {protocol()}://{server()}. Typically used when public browser routes are different from backend server routes, e.g., enterprise WAF routes for browser use and internal firewalls routes for server use.

        Note that sets are global as PyGraphistry._config entries, so be careful in multi-user environments.        
        """
        if v is not None:
            self.session.client_protocol_hostname = v
        return self.session.client_protocol_hostname or f"{self.protocol()}://{self.server()}"
    
    def base_url_server(self, v: Optional[str] = None) -> str:
        return "%s://%s" % (self.protocol(), self.server())
    
    def base_url_client(self, v: Optional[str] = None) -> str:
        return self.client_protocol_hostname()

    @property
    def url(self) -> Optional[str]:
        """Get visualization URL if available.

        :returns: Visualization URL if set by plot() or remote persistence
        :rtype: Optional[str]
        """
        return self._url

    @otel_traced("graphistry.upload", attrs_fn=_upload_otel_attrs)
    def upload(
        self,
        memoize: bool = True,
        erase_files_on_fail: bool = True,
        validate: ValidationParam = 'autofix',
        warn: bool = True,
        schema_validate: SchemaValidationParam = False
    ) -> Plottable:
        """Upload data to the Graphistry server and return as a Plottable. Headless-centric variant of plot().

        Uses the currently bound schema structure and visual encodings.
        Optional parameters override the current bindings.

        Upon successful upload, returned `Plottable` will have set the fields `dataset_id`, `url`, `edges_file_id`, and if applicable, `nodes_file_id`.

        :param memoize: Tries to memoize pandas/cudf->arrow conversion, including skipping upload. Default true.
        :type memoize: bool

        :param erase_files_on_fail: Removes uploaded files if an error is encountered during parse. Only applicable when upload as files enabled. Default on.
        :type erase_files_on_fail: bool

        :param validate: Data validation mode. 'autofix' (default) auto-coerces mixed-type columns to string. 'strict' or 'strict-fast' raises ArrowConversionError on mixed types. For backward compatibility: True maps to 'strict', False maps to 'autofix'.
        :type validate: ValidationParam

        :param warn: Whether to emit warnings when auto-fixing data issues (only applies when validate='autofix'). validate=False forces warn=False. Default True.
        :type warn: bool

        :param schema_validate: Opt-in bound ``GraphSchema`` validation at the Arrow upload boundary.
                                False disables schema enforcement. True/'strict' rejects missing or incompatible
                                declared columns. 'autofix' casts compatible columns to declared Arrow types.
        :type schema_validate: SchemaValidationParam

        **Example: Simple**
            ::

                import graphistry
                es = pandas.DataFrame({'src': [0,1,2], 'dst': [1,2,0]})
                g1 = graphistry
                    .bind(source='src', destination='dst')
                    .edges(es)
                g2 = g1.upload()
                print(f'dataset id: {g2._dataset_id}, url: {g2._url}')
        """
        return self.plot(
            render='g',
            as_files=True,
            memoize=memoize,
            erase_files_on_fail=erase_files_on_fail,
            validate=validate,
            warn=warn,
            schema_validate=schema_validate
        )

    @otel_traced("graphistry.plot", attrs_fn=_plot_otel_attrs)
    def plot(
        self,
        graph: Optional[Any] = None,
        nodes: Optional[Any] = None,
        name: Optional[str] = None,
        description: Optional[str] = None,
        render: Optional[Union[bool, RenderModes]] = "auto",
        skip_upload: bool = False,
        as_files: bool = False,
        memoize: bool = True,
        erase_files_on_fail: bool = True,
        extra_html: str = "",
        override_html_style: Optional[str] = None,
        validate: ValidationParam = 'autofix',
        warn: bool = True,
        schema_validate: SchemaValidationParam = False
    ) -> Any:
        """Upload data to the Graphistry server and show as an iframe of it.

        Uses the currently bound schema structure and visual encodings.
        Optional parameters override the current bindings.

        When used in a notebook environment, will also show an iframe of the visualization.

        :param graph: Edge table (pandas, arrow, cudf) or graph (NetworkX, IGraph).
        :type graph: Any

        :param nodes: Nodes table (pandas, arrow, cudf)
        :type nodes: Any

        :param name: Upload name.
        :type name: str

        :param description: Upload description.
        :type description: str

        :param render: Whether to render the visualization using the native environment (default "auto", True), a URL ("url", False, None), a PyGraphistry Plottable ("g"), thon object ("ipython"), interactive Databricks object ("databricks"), or open a local web browser ("browser"). If _render is set via .settings(), and set to None, use _render.
        :type render: Optional[Union[bool, RenderModes]] = "auto"

        :param skip_upload: Return node/edge/bindings that would have been uploaded. By default, upload happens.
        :type skip_upload: bool

        :param as_files: Upload distinct node/edge files under the managed Files PI. Default off, will switch to default-on when stable.
        :type as_files: bool

        :param memoize: Tries to memoize pandas/cudf->arrow conversion, including skipping upload. Default on.
        :type memoize: bool

        :param erase_files_on_fail: Removes uploaded files if an error is encountered during parse. Only applicable when upload as files enabled. Default on.
        :type erase_files_on_fail: bool

        :param extra_html: Allow injecting arbitrary HTML into the visualization iframe.
        :type extra_html: Optional[str]

        :param override_html_style: Set fully custom style tag.
        :type override_html_style: Optional[str]

        :param validate: Data validation mode. 'autofix' (default) auto-coerces mixed-type columns to string. 'strict' or 'strict-fast' raises ArrowConversionError on mixed types. For backward compatibility: True maps to 'strict', False maps to 'autofix'.
        :type validate: ValidationParam

        :param warn: Whether to emit warnings when auto-fixing data issues (only applies when validate='autofix'). validate=False forces warn=False. Default True.
        :type warn: bool

        :param schema_validate: Opt-in bound ``GraphSchema`` validation at the Arrow upload boundary.
                                False disables schema enforcement. True/'strict' rejects missing or incompatible
                                declared columns. 'autofix' casts compatible columns to declared Arrow types.
        :type schema_validate: SchemaValidationParam

        **Example: Simple**
            ::

                import graphistry
                es = pandas.DataFrame({'src': [0,1,2], 'dst': [1,2,0]})
                graphistry
                    .bind(source='src', destination='dst')
                    .edges(es)
                    .plot()

        **Example: Shorthand**
            ::

                import graphistry
                es = pandas.DataFrame({'src': [0,1,2], 'dst': [1,2,0]})
                graphistry
                    .bind(source='src', destination='dst')
                    .plot(es)

        """
        logger.debug("1. @PloatterBase plot: _pygraphistry.org_name: {}".format(self.session.org_name))
        require_supported_api_version(self.session.api_version)

        # Normalize validate param for backward compatibility
        validate_mode: ValidationMode
        if validate is True:
            validate_mode = 'strict'
        elif validate is False:
            validate_mode = 'autofix'
            warn = False  # validate=False means "don't bother me"
        else:
            validate_mode = validate

        if graph is None:
            if self._edges is None:
                error('Graph/edges must be specified.')
            g = self._edges
        else:
            g = graph
        n = self._nodes if nodes is None else nodes
        name = name or self._name or ("Untitled " + random_string(10))
        description = description or self._description or ("")

        self._check_mandatory_bindings(not isinstance(n, type(None)))

        logger.debug("2. @PloatterBase plot: self._pygraphistry.org_name: {}".format(self.session.org_name))
        uploader = None

        logger.debug("3. @PloatterBase plot: self._pygraphistry.org_name: {}".format(self.session.org_name))
        self._pygraphistry.refresh()
        logger.debug("4. @PloatterBase plot: self._pygraphistry.org_name: {}".format(self.session.org_name))

        uploader = self._plot_dispatch(
            g,
            n,
            name,
            description,
            self._style,
            memoize,
            validate_mode,
            warn,
            schema_validate,
        )
        assert uploader is not None
        if skip_upload:
            return uploader
        uploader.token = self.session.api_token  # type: ignore[assignment, unused-ignore]
        uploader.post(
            as_files=as_files,
            memoize=memoize,
            validate=validate_mode,
            warn=warn,
            erase_files_on_fail=erase_files_on_fail
        )
        uploader.maybe_post_share_link(self)
        info: DatasetInfo = {
            'name': uploader.dataset_id,
            'type': 'arrow',
            'viztoken': str(uuid.uuid4())
        }
        # Validate collections in url_params (catches bypass of .collections() method)
        from graphistry.validate.validate_collections import normalize_collections_url_params
        url_params = normalize_collections_url_params(self._url_params, validate=validate_mode, warn=warn)

        token = self.session.api_token
        if token:
            resp = None
            try:
                server_base = '%s://%s' % (self.session.protocol, self.session.hostname)
                resp = requests.post(
                    '%s/api/v1/auth/jwt/ott/' % server_base,
                    headers=inject_trace_headers({'Authorization': 'Bearer %s' % token}),
                    verify=self.session.certificate_validation,
                    timeout=30,
                )
                resp.raise_for_status()
                content_type = resp.headers.get('content-type', '')
                if 'application/json' not in content_type:
                    raise ValueError(
                        'OTT endpoint returned non-JSON (content-type: %s) — '
                        'server may not have the OTT endpoint deployed yet. '
                        'Body: %.200s' % (content_type, resp.text))
                url_params['token'] = resp.json()['ott']
            except requests.HTTPError as e:
                assert resp is not None
                logger.warning(
                    "OTT exchange failed — cross-origin iframe embedding will require "
                    "re-login (SameSite cookies blocked). "
                    "Ensure OTT_EXCHANGE_SECRET is set on the server. "
                    "Error: %s (status=%s, body=%.200s)",
                    e, resp.status_code, resp.text)
            except Exception as e:
                logger.warning(
                    "OTT exchange failed — cross-origin iframe embedding will require "
                    "re-login (SameSite cookies blocked). "
                    "Error: %s (body=%.200s)",
                    e, resp.text if resp is not None else '<no response>')

        viz_url = self._pygraphistry._viz_url(info, url_params)
        cfg_client_protocol_hostname = self.session.client_protocol_hostname
        full_url = ('%s:%s' % (self.session.protocol, viz_url)) if cfg_client_protocol_hostname is None else viz_url

        render_mode = resolve_render_mode(self, render)
        if render_mode == "url":
            return full_url
        elif render_mode == "ipython":
            from IPython.core.display import HTML
            return HTML(make_iframe(full_url, self._height, extra_html=extra_html, override_html_style=override_html_style))
        elif render_mode == "databricks":
            return make_iframe(full_url, self._height, extra_html=extra_html, override_html_style=override_html_style)
        elif render_mode == "browser":
            import webbrowser
            webbrowser.open(full_url)
            return full_url
        elif render_mode == "g":
            g = self.bind()
            g._name = name
            g._description = description
            if uploader is not None:
                g._dataset_id = uploader.dataset_id
                if as_files:
                    assert isinstance(uploader, ArrowUploader)
                    try:
                        g._nodes_file_id = uploader.nodes_file_id
                    except:
                        # tolerate undefined
                        g._nodes_file_id = None
                    g._edges_file_id = uploader.edges_file_id
                g._url = full_url
            return g
        else:
            raise ValueError(f"Unexpected render mode resolution: {render_mode}")

    from_igraph = from_igraph
    from_gexf = from_gexf
    to_gexf = to_gexf
    to_igraph = to_igraph
    compute_igraph = bridge_polars_graph(Engine.PANDAS, native_polars=True)(compute_igraph)
    layout_igraph = bridge_polars_graph(Engine.PANDAS, native_polars=True)(layout_igraph)
    to_scipy = to_scipy
    compute_scipy = bridge_polars_graph(Engine.PANDAS, native_polars=True)(compute_scipy)
    to_graphblas = to_graphblas
    compute_graphblas = bridge_polars_graph(Engine.PANDAS, native_polars=True)(compute_graphblas)
    to_networkit = to_networkit
    compute_networkit = bridge_polars_graph(Engine.PANDAS, native_polars=True)(compute_networkit)
    compute_pagerank = bridge_polars_graph(Engine.PANDAS, native_polars=True)(compute_pagerank)
    available_backends = staticmethod(available_backends)  # type: ignore[assignment, unused-ignore]


    def pandas2igraph(self, edges: pd.DataFrame, directed: bool = True) -> Any:
        """Convert a pandas edge dataframe to an IGraph graph.

        Uses current bindings. Defaults to treating edges as directed.

        **Example**
        
        ::

                import graphistry
                g = graphistry.bind()

                es = pandas.DataFrame({'src': [0,1,2], 'dst': [1,2,0]})
                g = g.bind(source='src', destination='dst')

                ig = g.pandas2igraph(es)
                ig.vs['community'] = ig.community_infomap().membership
                g.bind(point_color='community').plot(ig)
        """

        import warnings
        warnings.warn("pandas2igraph deprecated; switch to to_igraph", DeprecationWarning, stacklevel=2)

        import igraph
        self._check_mandatory_bindings(False)
        self._check_bound_attribs(edges, ['source', 'destination'], 'Edge')
        
        self._node = self._node or PlotterBase._defaultNodeId
        eattribs = edges.columns.values.tolist()
        eattribs.remove(self._source)
        eattribs.remove(self._destination)
        cols = [self._source, self._destination] + eattribs
        etuples = [tuple(x) for x in edges[cols].values]
        return igraph.Graph.TupleList(etuples, directed=directed, edge_attrs=eattribs,
                                      vertex_name_attr=self._node)


    def igraph2pandas(self, ig: Any) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Under current bindings, transform an IGraph into a pandas edges dataframe and a nodes dataframe.

        Deprecated in favor of `.from_igraph()`

        **Example**
        
        ::

                import graphistry
                g = graphistry.bind()

                es = pandas.DataFrame({'src': [0,1,2], 'dst': [1,2,0]})
                g = g.bind(source='src', destination='dst').edges(es)

                ig = g.pandas2igraph(es)
                ig.vs['community'] = ig.community_infomap().membership

                (es2, vs2) = g.igraph2pandas(ig)
                g.nodes(vs2).bind(point_color='community').plot()
        """

        import warnings
        warnings.warn("igraph2pandas deprecated; switch to from_igraph", DeprecationWarning, stacklevel=2)

        def get_edgelist(ig):
            idmap = dict(enumerate(ig.vs[self._node]))
            for e in ig.es:
                t = e.tuple
                yield dict(
                    {self._source: idmap[t[0]], self._destination: idmap[t[1]]},
                    **e.attributes())

        self._check_mandatory_bindings(False)
        if self._node is None:
            ig.vs[PlotterBase._defaultNodeId] = [v.index for v in ig.vs]
            self._node = PlotterBase._defaultNodeId
        elif self._node not in ig.vs.attributes():
            error('Vertex attribute "%s" bound to "node" does not exist.' % self._node)

        edata = get_edgelist(ig)
        ndata = [v.attributes() for v in ig.vs]
        nodes = pd.DataFrame(ndata, columns=ig.vs.attributes())
        cols = [self._source, self._destination] + ig.es.attributes()
        edges = pd.DataFrame(edata, columns=cols)
        return (edges, nodes)


    def networkx_checkoverlap(self, g: Any) -> None:
        """
        Raise an error if a node or edge attribute differs from the node id or edge endpoint of the same name

        Attributes under a bound column name are allowed when they repeat the value they replace.
        Converting with :meth:`from_networkx` does not call this: it keeps such attributes under another name.
        """

        for node, data in g.nodes(data=True):
            if self._networkx_node_clashes(node, data):
                error(
                    'Vertex attribute "%s" differs from the id of node %r. '
                    'Bind another name first, such as g.bind(node="node_id").' % (self._node, node)
                )
        directed = g.is_directed()
        for u, v, data in g.edges(data=True):
            if self._networkx_edge_clashes(u, v, data, directed):
                error(
                    'Edge attribute "%s" or "%s" differs from the endpoints of edge %r. '
                    'Bind other names first, such as g.bind(source="from_id", destination="to_id").'
                    % (self._source, self._destination, (u, v))
                )

    def _networkx_node_clashes(self, node: Hashable, data: Mapping[str, Hashable]) -> bool:
        return self._node is not None and self._node in data and not _same_id(data[self._node], node)

    def _networkx_edge_clashes(self, u: Hashable, v: Hashable, data: Mapping[str, Hashable], directed: bool) -> bool:
        src, dst = self._source, self._destination
        if src is None or dst is None:
            return False
        a, b = data.get(src, u), data.get(dst, v)
        if _same_id(a, u) and _same_id(b, v):
            return False
        return directed or not (_same_id(a, v) and _same_id(b, u))

    def networkx2pandas(self, G: Any) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Convert a NetworkX graph to edge and node DataFrames

        A node attribute named like the node column, or an edge attribute named like the source or
        destination column, is returned as ``<name>_property`` when it differs from the id it is named after.
        """

        src, dst = self._source, self._destination
        node_clash = edge_clash = False
        node_stash: Optional[List[object]] = None
        src_stash: Optional[List[object]] = None
        src_orig: List[Tuple[int, object]] = []
        dst_stash: Optional[List[object]] = None
        dst_orig: List[Tuple[int, object]] = []

        def get_nodelist() -> Iterable[Dict[Hashable, object]]:
            nonlocal node_clash, node_stash
            node_col = self._node
            for row_idx, (n, data) in enumerate(G.nodes(data=True)):
                if node_col in data:
                    if not node_clash and self._networkx_node_clashes(n, data):
                        node_clash = True
                    if node_stash is None:
                        node_stash = [np.nan] * row_idx
                    node_stash.append(data[node_col])
                    # Restore the graph key before pandas infers the column dtype.
                    row: Dict[Hashable, object] = {node_col: n, **data}
                    row[node_col] = n
                    yield row
                    continue
                elif node_stash is not None:
                    node_stash.append(np.nan)
                yield {node_col: n, **data}

        def get_edgelist() -> Iterable[Dict[Hashable, object]]:
            nonlocal edge_clash, src_stash, dst_stash
            directed = G.is_directed()
            for row_idx, (u, v, data) in enumerate(G.edges(data=True)):
                has_src = src in data
                has_dst = dst != src and dst in data
                if has_src or has_dst:
                    if not edge_clash and self._networkx_edge_clashes(u, v, data, directed):
                        edge_clash = True
                    if has_src:
                        if src_stash is None:
                            src_stash = [np.nan] * row_idx
                        src_stash.append(data[src])
                        src_orig.append((row_idx, u))
                    elif src_stash is not None:
                        src_stash.append(np.nan)
                    if has_dst:
                        if dst_stash is None:
                            dst_stash = [np.nan] * row_idx
                        dst_stash.append(data[dst])
                        dst_orig.append((row_idx, v))
                    elif dst_stash is not None:
                        dst_stash.append(np.nan)
                else:
                    if src_stash is not None:
                        src_stash.append(np.nan)
                    if dst_stash is not None:
                        dst_stash.append(np.nan)
                yield dict({src: u, dst: v}, **data)

        self._check_mandatory_bindings(False)

        self._node = self._node or PlotterBase._defaultNodeId
        nodes = pd.DataFrame(get_nodelist())
        edges = pd.DataFrame(get_edgelist())
        # pandas makes a table without columns from no rows at all
        if len(nodes) == 0:
            nodes = pd.DataFrame({self._node: []}, dtype='object')

        if node_clash and node_stash is not None:
            prop_name = _property_names([self._node], [str(c) for c in nodes.columns], [])[self._node]
            nodes[prop_name] = pd.Series(node_stash, index=nodes.index)
        if len(edges) == 0:
            edges = pd.DataFrame({src: nodes[self._node].iloc[:0], dst: nodes[self._node].iloc[:0]})
        if edge_clash and src is not None and dst is not None:
            clash_cols = [c for c, stash in ((src, src_stash), (dst, dst_stash)) if stash is not None]
            renames = _property_names(clash_cols, [str(c) for c in edges.columns], [src, dst])
            if src_stash is not None:
                restored_src = edges[src].tolist()
                for row_idx, val in src_orig:
                    restored_src[row_idx] = val
                edges[src] = pd.Series(restored_src, index=edges.index)
                edges[renames[src]] = pd.Series(src_stash, index=edges.index)
            if dst_stash is not None:
                restored_dst = edges[dst].tolist()
                for row_idx, val in dst_orig:
                    restored_dst[row_idx] = val
                edges[dst] = pd.Series(restored_dst, index=edges.index)
                edges[renames[dst]] = pd.Series(dst_stash, index=edges.index)
        return (edges, nodes)

    def from_networkx(self, G) -> Plottable:
        """
        Convert a NetworkX graph to a PyGraphistry graph.

        This method takes a NetworkX graph and converts it into a format that PyGraphistry can use for visualization. It extracts the node and edge data from the NetworkX graph and binds them to the graph object for further manipulation or visualization using PyGraphistry's API.

        The node, source and destination columns (by default ``n``, ``src``, ``dst``) hold the node ids. An attribute with one of these names
        and a different value is kept as ``<name>_property``, with ``_`` appended if that name is taken.

        :param G: The NetworkX graph to convert.
        :type G: networkx.Graph or networkx.DiGraph

        :return: A PyGraphistry Plottable object with the node and edge data from the NetworkX graph.
        :rtype: Plottable

        **Example: Basic NetworkX Conversion**
            ::

                import graphistry
                import networkx as nx

                # Create a NetworkX graph
                G = nx.Graph()
                G.add_nodes_from([
                    (1, {"v": "one"}), 
                    (2, {"v": "two"}), 
                    (3, {"v": "three"}), 
                    (4, {"v": "four"}), 
                    (7, {"v": "seven"}), 
                    (8, {"v": "eight"})
                ])
                G.add_edges_from([
                    [2, 3], 
                    [3, 4], 
                    [7, 8]
                ])

                # Convert the NetworkX graph to PyGraphistry format
                g = from_networkx(G)
                
                g.plot()

        This example creates a simple NetworkX graph with nodes and edges, converts it using `from_networkx()`, and then plots it with the PyGraphistry API.

        **Example: Using Custom Node and Edge Bindings**
            ::

                import graphistry
                import networkx as nx

                # Create a NetworkX graph with attributes
                G = nx.Graph()
                G.add_nodes_from([
                    (1, {"v": "one"}), 
                    (2, {"v": "two"}), 
                    (3, {"v": "three"}), 
                    (4, {"v": "four"}), 
                    (7, {"v": "seven"}), 
                    (8, {"v": "eight"})
                ])
                G.add_edges_from([
                    [2, 3], 
                    [3, 4], 
                    [7, 8]
                ])

                # Bind custom node and edge names when converting from NetworkX to PyGraphistry
                g = graphistry.bind(source='src', destination='dst').from_networkx(G)
                
                g.plot()
        """

        g = (self
            .nodes(None, 'n' if self._node is None else self._node)
            .edges(
                None,
                'src' if self._source is None else self._source,
                'dst' if self._destination is None else self._destination
            )
        )
        
        e_df, n_df = g.networkx2pandas(G)
        return g.edges(e_df).nodes(n_df)


    compute_networkx = compute_networkx

    from_cugraph = from_cugraph
    to_cugraph = to_cugraph
    compute_cugraph = bridge_polars_graph(Engine.CUDF)(compute_cugraph)
    layout_cugraph = bridge_polars_graph(Engine.CUDF)(layout_cugraph)

    layout_graphviz = layout_graphviz
    render_graphviz = render_graphviz

    def plot_static(
        self,
        format: Format = 'svg',
        path: Optional[str] = None,
        engine: str = 'graphviz-svg',
        prog: Prog = 'dot',
        args: Optional[str] = None,
        reuse_layout: bool = True,
        directed: bool = True,
        strict: bool = False,
        graph_attr: Optional[Dict[GraphAttr, GraphvizAttrValue]] = None,
        node_attr: Optional[Dict[NodeAttr, GraphvizAttrValue]] = None,
        edge_attr: Optional[Dict[EdgeAttr, GraphvizAttrValue]] = None,
        drop_unsanitary: bool = False,
        max_nodes: Optional[int] = None,
        max_edges: Optional[int] = None,
    ) -> PlotStaticResult:
        """
        Render a static image of the current graph (e.g., for notebooks/docs).

        Returns an IPython display object (SVG or Image) that auto-displays in notebooks.
        Use ``.data`` to access raw bytes for programmatic use.

        Engines:
        - graphviz-svg (default) / graphviz-png: render image (optionally write to path)
        - graphviz: render to any Graphviz format (see Format), e.g., pdf
        - graphviz-dot: return DOT string (optionally write to path)
        - mermaid-code: return Mermaid DSL string (optionally write to path)

        If point x/y encodings are bound (or columns named x/y exist), reuse them for rendering.
        Otherwise, Graphviz lays out the graph. When positions are reused, Graphviz is invoked
        with ``neato -n2`` to respect them.

        :param format: Output format, e.g., 'svg', 'png', 'pdf' (graphviz engines)
        :param path: Optional path to also write the image/text
        :param engine: Rendering engine; supports graphviz, graphviz-svg/png, graphviz-dot, mermaid-code
        :param prog: Graphviz layout program when computing layout
        :param args: Optional args passed to graphviz (e.g., '-n2' when reusing positions)
        :param reuse_layout: If True and positions are bound/available, reuse them; else layout
        :param directed: Graphviz directed flag
        :param strict: Graphviz strict flag
        :param graph_attr: Graphviz graph attributes
        :param node_attr: Graphviz node attributes
        :param edge_attr: Graphviz edge attributes
        :param drop_unsanitary: Reject unsanitary attributes
        :param max_nodes: Optional cap on node count
        :param max_edges: Optional cap on edge count
        :return: SVG or Image display object (use .data for bytes), or DOT/Mermaid string

        **Example: Basic usage**
            ::

                g.plot_static()  # Returns SVG, auto-displays in notebook

        **Example: Save to file**
            ::

                g.plot_static(path='graph.svg')  # Writes file AND returns SVG

        **Example: Get raw bytes**
            ::

                svg_bytes = g.plot_static().data
        """

        if engine not in ('graphviz', 'graphviz-svg', 'graphviz-png', 'graphviz-dot', 'mermaid-code'):
            raise ValueError(f"Unsupported static engine {engine}")

        g: Plottable = self
        if g._edges is None:
            raise ValueError("plot_static requires edges to be set")
        from graphistry.Engine import is_polars_df
        from graphistry.compute.engine_coercion import ensure_pandas
        from graphistry.compute.lazy_frames import check_size_limits
        if g._nodes is None:
            check_size_limits(g, None, max_edges)
            g = g.materialize_nodes()
            assert g._nodes is not None
        check_size_limits(g, max_nodes, max_edges)
        if is_polars_df(g._nodes) or is_polars_df(g._edges):
            nodes, edges = g._nodes, g._edges
            g = g.bind()
            g._nodes, g._edges = ensure_pandas(nodes), ensure_pandas(edges)

        x_col: Optional[str] = g._point_x
        y_col: Optional[str] = g._point_y

        if reuse_layout and (x_col is None or y_col is None):
            if 'x' in g._nodes.columns and 'y' in g._nodes.columns:
                x_col, y_col = 'x', 'y'

        use_positions = reuse_layout and x_col is not None and y_col is not None


        g_render = g
        render_prog = prog
        render_args = args

        if use_positions:
            if x_col not in g._nodes or y_col not in g._nodes:
                raise ValueError(f"Did not find position columns {x_col}/{y_col} in nodes")
            pos_col = g._nodes[x_col].astype(str) + ',' + g._nodes[y_col].astype(str)
            g_render = g_render.nodes(lambda gtmp: gtmp._nodes.assign(pos=pos_col))
            render_prog = 'neato'
            if render_args is None:
                render_args = '-n2'

        # Engine routing
        if engine in ('graphviz', 'graphviz-svg', 'graphviz-png'):
            fmt: Format
            if engine == 'graphviz-png':
                fmt = 'png'
            elif engine == 'graphviz-svg':
                fmt = format if format != 'svg' else 'svg'
            else:
                fmt = format
            result = render_graphviz(
                g_render,
                prog=render_prog,
                args=render_args,
                format=fmt,
                directed=directed,
                strict=strict,
                graph_attr=graph_attr,
                node_attr=node_attr,
                edge_attr=edge_attr,
                drop_unsanitary=drop_unsanitary,
                max_nodes=max_nodes,
                max_edges=max_edges,
                path=path
            )
            # Return IPython display objects for auto-display in notebooks
            # Falls back to raw bytes if IPython not available
            try:
                from IPython.display import SVG, Image
            except Exception:  # IPython missing, broken or mismatched: the raw bytes still work
                return result
            if fmt == 'svg':
                return SVG(result)
            if fmt == 'png':
                return Image(result)
            return result

        if engine == 'graphviz-dot':
            from graphistry.plugins.graphviz import layout_graphviz_core
            graph = layout_graphviz_core(
                g_render,
                prog=render_prog,
                args=render_args,
                directed=directed,
                strict=strict,
                graph_attr=graph_attr,
                node_attr=node_attr,
                edge_attr=edge_attr,
                drop_unsanitary=drop_unsanitary,
                include_positions=use_positions
            )
            dot = graph.to_string()
            if path is not None:
                with open(path, 'w', encoding='utf-8') as f:
                    f.write(dot)
            return dot

        if engine == 'mermaid-code':
            # Minimal Mermaid formatter: graph LR with edges; optional positions as comments
            # Only supports directed graphs for now (Graphviz prog covers hierarchy)
            lines = ["graph LR"]
            nodes_df = g_render._nodes
            edges_df = g_render._edges
            # Add edges
            for row in edges_df.to_dict("records"):
                lines.append(f"    {row[g_render._source]} --> {row[g_render._destination]}")
            if use_positions and x_col and y_col:
                for row in nodes_df.to_dict("records"):
                    lines.append(f"    %% pos {row[g_render._node]}: {row[x_col]},{row[y_col]}")
            mermaid_text = "\n".join(lines)
            if path is not None:
                with open(path, 'w', encoding='utf-8') as f:
                    f.write(mermaid_text)
            return mermaid_text

        raise ValueError(f"Unexpected engine {engine}")

    def _check_mandatory_bindings(self, node_required):
        if self._source is None or self._destination is None:
            error('Both "source" and "destination" must be bound before plotting.')
        if node_required and self._node is None:
            error('Node identifier must be bound when using node dataframe.')


    def _check_bound_attribs(self, df, attribs, typ):
        cols = df.columns.values.tolist()
        for a in attribs:
            b = getattr(self, '_' + a)
            if b not in cols:
                error('%s attribute "%s" bound to "%s" does not exist.' % (typ, a, b))

    def _plot_dispatch_arrow(
        self,
        graph,
        nodes,
        name,
        description,
        metadata=None,
        memoize=True,
        validate_mode: ValidationMode = 'autofix',
        emit_warnings=True,
        schema_validate: SchemaValidationParam = False,
    ) -> ArrowUploader:
        warnings.warn(
            "_plot_dispatch_arrow() is deprecated; use _plot_dispatch(), which now always builds Arrow uploaders.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self._plot_dispatch(
            graph,
            nodes,
            name,
            description,
            metadata,
            memoize,
            validate_mode,
            emit_warnings,
            schema_validate,
        )

    def _plot_dispatch(
        self,
        graph,
        nodes,
        name,
        description,
        metadata=None,
        memoize=True,
        validate_mode: ValidationMode = 'autofix',
        emit_warnings=True,
        schema_validate: SchemaValidationParam = False,
    ) -> ArrowUploader:

        g: "PlotterBase" = self
        if self._point_title is None and self._point_label is None and g._nodes is not None:
            try:
                g = cast(PlotterBase, self.infer_labels())
            except:
                pass

        def make_arrow_upload(edges: Any, upload_nodes: Any) -> ArrowUploader:
            edges_arr = g._table_to_arrow(
                edges,
                memoize,
                validate_mode,
                emit_warnings,
                schema_validate=schema_validate,
                schema_table="edges",
            )
            nodes_arr = g._table_to_arrow(
                upload_nodes,
                memoize,
                validate_mode,
                emit_warnings,
                schema_validate=schema_validate,
                schema_table="nodes",
            )
            return g._make_arrow_dataset(edges=edges_arr, nodes=nodes_arr, name=name, description=description, metadata=metadata)

        if isinstance(graph, pd.DataFrame) \
                or isinstance(graph, pa.Table) \
                or ( not (maybe_cudf() is None) and isinstance(graph, maybe_cudf().DataFrame) ) \
                or ( not (maybe_dask_cudf() is None) and isinstance(graph, maybe_dask_cudf().DataFrame) ) \
                or ( not (maybe_dask_dataframe() is None) and isinstance(graph, maybe_dask_dataframe().DataFrame) ) \
                or ( not (maybe_spark() is None) and isinstance(graph, maybe_spark().sql.dataframe.DataFrame) ) \
                or ( not (maybe_polars() is None) and isinstance(graph, (maybe_polars().DataFrame, maybe_polars().LazyFrame)) ):
            return make_arrow_upload(graph, nodes)

        try:
            import igraph
            if isinstance(graph, igraph.Graph):
                g2 = g.from_igraph(graph)
                return make_arrow_upload(g2._nodes, g2._edges)
        except ImportError:
            pass

        try:
            import networkx
            if isinstance(graph, networkx.classes.graph.Graph) or \
               isinstance(graph, networkx.classes.digraph.DiGraph) or \
               isinstance(graph, networkx.classes.multigraph.MultiGraph) or \
               isinstance(graph, networkx.classes.multidigraph.MultiDiGraph):
                (e, n) = g.networkx2pandas(graph)
                return make_arrow_upload(e, n)
        except ImportError:
            pass

        raise ValueError('Expected Pandas/Arrow/cuDF/Spark dataframe(s) or igraph/NetworkX graph.')


    def _table_to_pandas(self, table: Any) -> Optional[pd.DataFrame]:
        """Deprecated compatibility wrapper for dataframe-like inputs to pandas."""
        warnings.warn(
            "_table_to_pandas() is deprecated; use graphistry.Engine.df_to_engine(..., Engine.PANDAS) "
            "for dataframe engine coercion.",
            DeprecationWarning,
            stacklevel=2,
        )

        if table is None:
            return None

        return df_to_engine(table, Engine.PANDAS)


    def _find_bad_arrow_columns(self, df: Any, is_cudf: bool = False) -> List[str]:
        """Find columns that fail Arrow conversion due to mixed types."""
        bad_cols: List[str] = []
        for col in df.columns:
            if df[col].dtype == object or isinstance(df[col].dtype, pd.CategoricalDtype):
                try:
                    if is_cudf:
                        df[[col]].to_arrow()
                    else:
                        pa.array(df[col], from_pandas=True)
                except (pa.lib.ArrowTypeError, pa.lib.ArrowInvalid):
                    bad_cols.append(str(col))
        return bad_cols

    @staticmethod
    def _mixed_type_string_dtype(is_cudf: bool = False) -> Any:
        """Best-effort string dtype for mixed-type Arrow autofix."""
        if is_cudf:
            return str
        if hasattr(pd, "StringDtype"):
            return "string"
        return str

    def _coerce_mixed_type_columns(self, df: Any, is_cudf: bool = False, emit_warning: bool = True) -> Any:
        """Coerce mixed-type columns to string for Arrow conversion."""
        coerced_cols: List[str] = []
        coerce_cols: List[Any] = []
        for col in df.columns:
            if df[col].dtype == object or isinstance(df[col].dtype, pd.CategoricalDtype):
                try:
                    if is_cudf:
                        df[[col]].to_arrow()
                    else:
                        pa.array(df[col], from_pandas=True)
                except (pa.lib.ArrowTypeError, pa.lib.ArrowInvalid):
                    coerce_cols.append(col)
                    coerced_cols.append(str(col))
        if coerce_cols:
            string_dtype = self._mixed_type_string_dtype(is_cudf=is_cudf)
            try:
                df_fixed = df.astype({col: string_dtype for col in coerce_cols})
            except (TypeError, ValueError, AttributeError):
                if is_cudf or string_dtype is str:
                    raise
                df_fixed = df.astype({col: str for col in coerce_cols})
        else:
            df_fixed = df
        if coerced_cols and emit_warning:
            warn(f'Coerced mixed-type columns to string for Arrow conversion: {coerced_cols}. '
                 f'Convert explicitly before plot() for better control.')
        return df_fixed

    @staticmethod
    def _normalize_schema_validate(schema_validate: SchemaValidationParam) -> Optional[SchemaValidationMode]:
        if schema_validate is False:
            return None
        if schema_validate is True:
            return "strict"
        if schema_validate in ("strict", "autofix"):
            return schema_validate
        raise ValueError(
            "schema_validate must be False, True, 'strict', or 'autofix'; "
            f"got {schema_validate!r}"
        )

    @staticmethod
    def _merge_declared_arrow_schemas(schemas: List[pa.Schema]) -> pa.Schema:
        fields: Dict[str, pa.Field] = {}
        for schema in schemas:
            for field in schema:
                existing = fields.get(field.name)
                if existing is not None and existing != field:
                    raise ValueError(
                        f"Conflicting declared Arrow field for {field.name!r}: "
                        f"{existing!r} vs {field!r}"
                    )
                fields[field.name] = field
        return pa.schema(list(fields.values()))

    @staticmethod
    def _relax_arrow_schema_nullability(schema: pa.Schema) -> pa.Schema:
        return pa.schema(
            [
                pa.field(arrow_field.name, arrow_field.type, nullable=True, metadata=arrow_field.metadata)
                for arrow_field in schema
            ],
            metadata=schema.metadata,
        )

    @staticmethod
    def _arrow_marker_has_true(table: pa.Table, column_name: str) -> bool:
        if column_name not in table.schema.names:
            return False
        try:
            import pyarrow.compute as pc

            return bool(pc.any(pc.fill_null(table.column(column_name), False)).as_py())
        except (pa.lib.ArrowInvalid, pa.lib.ArrowTypeError, TypeError, ValueError):
            return True

    @staticmethod
    def _arrow_types_schema_compatible(actual: pa.DataType, expected: pa.DataType) -> bool:
        if actual == expected:
            return True
        types = pa.types
        if (types.is_string(actual) or types.is_large_string(actual)) and (
            types.is_string(expected) or types.is_large_string(expected)
        ):
            return True
        if (types.is_binary(actual) or types.is_large_binary(actual)) and (
            types.is_binary(expected) or types.is_large_binary(expected)
        ):
            return True
        return False

    def _schema_arrow_for_table(self, schema_table: str, table: Optional[pa.Table] = None) -> Optional[pa.Schema]:
        schema = self._gfql_schema
        if schema is None:
            return None
        if schema_table == "nodes":
            if table is not None:
                available = set(table.schema.names)
                marker_present = any(
                    str(name).startswith("label__") and len(str(name)) > len("label__")
                    for name in available
                )
                active_labels = {
                    str(name)[len("label__"):]
                    for name in available
                    if str(name).startswith("label__")
                    and len(str(name)) > len("label__")
                    and self._arrow_marker_has_true(table, str(name))
                }
                active_node_types = [
                    node_type
                    for node_type in schema.node_types
                    if node_type.labels & active_labels
                ]
                if active_node_types:
                    active_schema = self._merge_declared_arrow_schemas(
                        [node_type.to_arrow() for node_type in active_node_types]
                    )
                    if len(active_node_types) > 1:
                        return self._relax_arrow_schema_nullability(active_schema)
                    return active_schema
                if marker_present:
                    return pa.schema([])
            return schema.node_arrow()
        if schema_table == "edges":
            if table is not None:
                marker_present = any(f"label__{edge_type.name}" in table.schema.names for edge_type in schema.edge_types)
                active_edge_types = [
                    edge_type
                    for edge_type in schema.edge_types
                    if self._arrow_marker_has_true(table, f"label__{edge_type.name}")
                ]
                if active_edge_types:
                    active_schema = self._merge_declared_arrow_schemas(
                        [edge_type.to_arrow() for edge_type in active_edge_types]
                    )
                    if len(active_edge_types) > 1:
                        return self._relax_arrow_schema_nullability(active_schema)
                    return active_schema
                if marker_present:
                    return pa.schema([])
            return schema.edge_arrow()
        raise ValueError("schema_table must be 'nodes' or 'edges'")

    def _schema_required_columns(self, schema_table: str) -> List[str]:
        schema = self._gfql_schema
        if schema is None:
            return []
        columns: List[str] = []
        if schema_table == "nodes":
            if self._node is not None:
                columns.append(self._node)
            elif schema.node_id_column is not None:
                columns.append(schema.node_id_column)
        elif schema_table == "edges":
            if self._source is not None:
                columns.append(self._source)
            elif schema.edge_source_column is not None:
                columns.append(schema.edge_source_column)
            if self._destination is not None:
                columns.append(self._destination)
            elif schema.edge_destination_column is not None:
                columns.append(schema.edge_destination_column)
        else:
            raise ValueError("schema_table must be 'nodes' or 'edges'")
        return columns

    def _enforce_bound_schema_arrow(
        self,
        table: Optional[pa.Table],
        *,
        schema_table: str,
        schema_validate: SchemaValidationParam,
    ) -> Optional[pa.Table]:
        mode = self._normalize_schema_validate(schema_validate)
        if table is None or mode is None:
            return table

        available = set(table.schema.names)
        expected_schema = self._schema_arrow_for_table(schema_table, table=table)
        if expected_schema is None:
            raise ValueError("schema_validate requires a bound graphistry.schema.GraphSchema")

        from graphistry.exceptions import SchemaValidationError

        for column in self._schema_required_columns(schema_table):
            if column not in available:
                raise SchemaValidationError(
                    table=schema_table,
                    column=column,
                    reason="missing required binding column",
                )

        out = table
        for expected_field in expected_schema:
            if expected_field.name not in available:
                raise SchemaValidationError(
                    table=schema_table,
                    column=expected_field.name,
                    reason="missing declared schema column",
                    expected=expected_field.type,
                )

            current_field = out.schema.field(expected_field.name)
            arrow_column = cast(Any, out.column(expected_field.name))
            if not expected_field.nullable and arrow_column.null_count:
                raise SchemaValidationError(
                    table=schema_table,
                    column=expected_field.name,
                    reason="declared non-nullable column contains nulls",
                    expected="non-null",
                    actual=f"{arrow_column.null_count} nulls",
                )

            if current_field.type == expected_field.type:
                continue

            if mode == "strict":
                if self._arrow_types_schema_compatible(current_field.type, expected_field.type):
                    continue
                raise SchemaValidationError(
                    table=schema_table,
                    column=expected_field.name,
                    reason="Arrow type mismatch",
                    expected=expected_field.type,
                    actual=current_field.type,
                )

            try:
                casted = arrow_column.cast(expected_field.type)
            except (pa.lib.ArrowTypeError, pa.lib.ArrowInvalid, ValueError, TypeError) as exc:
                raise SchemaValidationError(
                    table=schema_table,
                    column=expected_field.name,
                    reason="could not coerce Arrow column to declared type",
                    expected=expected_field.type,
                    actual=current_field.type,
                ) from exc

            index = out.schema.get_field_index(expected_field.name)
            out = out.set_column(index, expected_field, casted)

        return out

    def _table_to_arrow(
        self,
        table: Any,
        memoize: bool = True,
        validate_mode: ValidationMode = 'autofix',
        emit_warnings: bool = True,
        schema_validate: SchemaValidationParam = False,
        schema_table: str = "edges",
    ) -> Optional[pa.Table]:  # noqa: C901
        """
            pandas | arrow | dask | cudf | dask_cudf | polars | spark => arrow

            dask/dask_cudf convert to pandas/cudf

            :param validate_mode: 'autofix' (default) coerces mixed-type columns to string with warning,
                                  'strict' or 'strict-fast' raises ArrowConversionError on mixed types
            :param warn: Whether to emit warnings when auto-coercing (only applies to autofix mode)
            :param schema_validate: False disables bound schema enforcement; True/'strict' rejects
                                    mismatches; 'autofix' casts compatible Arrow columns to declared types
            :param schema_table: 'edges' or 'nodes' when schema_validate is enabled
        """

        logger.debug('_table_to_arrow of %s (memoize: %s, validate_mode: %s)', type(table), memoize, validate_mode)

        if table is None:
            return None

        if isinstance(table, pa.Table):
            #TODO: should we hash just in case there's an older-identity hash match?
            return self._enforce_bound_schema_arrow(
                table,
                schema_table=schema_table,
                schema_validate=schema_validate,
            )
        
        if isinstance(table, pd.DataFrame):
            hashed = None
            if memoize:
                
                try:
                    hashed = f"{validate_mode}:{hash_pdf_for_arrow(table)}"
                except TypeError:
                    logger.warning('Failed memoization speedup attempt due to Pandas internal hash function failing. Continuing without memoization speedups.'
                                'This is fine, but for speedups around skipping re-uploads of previously seen tables, '
                                'try identifying which columns have types that Pandas cannot hash, and convert them '
                                'to hashable types like strings.')

                try:
                    if hashed in PlotterBase._pd_hash_to_arrow:
                        logger.debug('pd->arrow memoization hit: %s', hashed)
                        return self._enforce_bound_schema_arrow(
                            PlotterBase._pd_hash_to_arrow[hashed].v,
                            schema_table=schema_table,
                            schema_validate=schema_validate,
                        )
                    else:
                        logger.debug('pd->arrow memoization miss for id (of %s): %s', len(PlotterBase._pd_hash_to_arrow), hashed)
                except:
                    logger.debug('Failed to hash pdf', exc_info=True)

            try:
                out = pa.Table.from_pandas(table, preserve_index=False).replace_schema_metadata({})
            except (pa.lib.ArrowTypeError, pa.lib.ArrowInvalid) as e:
                if validate_mode in ('strict', 'strict-fast'):
                    bad_cols = self._find_bad_arrow_columns(table, is_cudf=False)
                    from graphistry.exceptions import ArrowConversionError
                    raise ArrowConversionError(columns=bad_cols, original_error=e)
                logger.debug('Arrow conversion failed, auto-coercing: %s', e)
                table_fixed = self._coerce_mixed_type_columns(table, is_cudf=False, emit_warning=emit_warnings)
                out = pa.Table.from_pandas(table_fixed, preserve_index=False).replace_schema_metadata({})

            if memoize and (hashed is not None):
                w = WeakValueWrapper(out)
                cache_coercion(hashed, w)
                PlotterBase._pd_hash_to_arrow[hashed] = w

            return self._enforce_bound_schema_arrow(
                out,
                schema_table=schema_table,
                schema_validate=schema_validate,
            )

        if not (maybe_cudf() is None) and isinstance(table, maybe_cudf().DataFrame):
            hashed = None
            if memoize:
                hashed = (
                    hashlib.sha256(table.hash_values().to_numpy().tobytes()).hexdigest()
                    + hashlib.sha256(str(table.columns).encode('utf-8')).hexdigest()
                )
                try:
                    if hashed in PlotterBase._cudf_hash_to_arrow:
                        logger.debug('cudf->arrow memoization hit: %s', hashed)
                        return self._enforce_bound_schema_arrow(
                            PlotterBase._cudf_hash_to_arrow[hashed].v,
                            schema_table=schema_table,
                            schema_validate=schema_validate,
                        )
                    else:
                        logger.debug('cudf->arrow memoization miss for id (of %s): %s', len(PlotterBase._cudf_hash_to_arrow), hashed)
                except:
                    logger.debug('Failed to hash cudf', exc_info=True)

            try:
                out = table.to_arrow()
            except (pa.lib.ArrowTypeError, pa.lib.ArrowInvalid) as e:
                if validate_mode in ('strict', 'strict-fast'):
                    bad_cols = self._find_bad_arrow_columns(table, is_cudf=True)
                    from graphistry.exceptions import ArrowConversionError
                    raise ArrowConversionError(columns=bad_cols, original_error=e)
                logger.debug('cuDF Arrow conversion failed, auto-coercing: %s', e)
                table_fixed = self._coerce_mixed_type_columns(table, is_cudf=True, emit_warning=emit_warnings)
                out = table_fixed.to_arrow()

            if memoize:
                w = WeakValueWrapper(out)
                cache_coercion(hashed, w)
                PlotterBase._cudf_hash_to_arrow[hashed] = w

            return self._enforce_bound_schema_arrow(
                out,
                schema_table=schema_table,
                schema_validate=schema_validate,
            )

        # TODO: per-gdf hashing?
        if not (maybe_dask_cudf() is None) and isinstance(table, maybe_dask_cudf().DataFrame):
            logger.debug('dgdf->arrow via gdf hash check')
            dgdf = table.persist()
            gdf = dgdf.compute()
            return self._table_to_arrow(
                gdf,
                memoize,
                validate_mode,
                emit_warnings,
                schema_validate=schema_validate,
                schema_table=schema_table,
            )

        if not (maybe_dask_dataframe() is None) and isinstance(table, maybe_dask_dataframe().DataFrame):
            logger.debug('ddf->arrow via df hash check')
            ddf = table.persist()
            df = ddf.compute()
            return self._table_to_arrow(
                df,
                memoize,
                validate_mode,
                emit_warnings,
                schema_validate=schema_validate,
                schema_table=schema_table,
            )

        if not (maybe_spark() is None) and isinstance(table, maybe_spark().sql.dataframe.DataFrame):
            logger.debug('spark->arrow via df')
            df = table.toPandas()
            #TODO push the hash check to Spark
            return self._table_to_arrow(
                df,
                memoize,
                validate_mode,
                emit_warnings,
                schema_validate=schema_validate,
                schema_table=schema_table,
            )

        if not (maybe_polars() is None) and isinstance(table, (maybe_polars().DataFrame, maybe_polars().LazyFrame)):
            # validate_mode and emit_warnings are not applied for polars input: polars frames are
            # strictly typed so mixed-type columns cannot exist, making validation a no-op here.
            if isinstance(table, maybe_polars().LazyFrame):
                table = table.collect()
            hashed = None
            if memoize:
                try:
                    hashed = (
                        hashlib.sha256(table.hash_rows().to_numpy().tobytes()).hexdigest()
                        + hashlib.sha256(str(table.columns).encode('utf-8')).hexdigest()
                    )
                    if hashed in PlotterBase._polars_hash_to_arrow:
                        return PlotterBase._polars_hash_to_arrow[hashed].v
                except Exception:
                    logger.debug('Failed to hash polars frame', exc_info=True)
            out = table.to_arrow().replace_schema_metadata({})
            if memoize and hashed is not None:
                w = WeakValueWrapper(out)
                cache_coercion(hashed, w)
                PlotterBase._polars_hash_to_arrow[hashed] = w
            return self._enforce_bound_schema_arrow(
                out,
                schema_table=schema_table,
                schema_validate=schema_validate,
            )

        raise Exception('Unknown type %s: Could not convert data to Arrow' % str(type(table)))

    def to_arrow(
        self,
        table: Optional[Any] = None,
        validate: ValidationParam = 'autofix',
        warn: bool = True,
        schema_validate: SchemaValidationParam = False,
        schema_table: str = "edges",
    ) -> Optional[pa.Table]:
        """
        Convert a DataFrame to Arrow format.

        This method is useful for debugging Arrow conversion issues.
        If the DataFrame contains mixed-type columns that would cause Arrow
        conversion to fail, they will be automatically coerced to strings
        with a warning in autofix mode.

        :param validate: Data validation mode. 'autofix' (default) auto-coerces mixed-type columns to string.
                         'strict' or 'strict-fast' raises ArrowConversionError on mixed types.
                         For backward compatibility: True maps to 'strict', False maps to 'autofix'.
        :type validate: ValidationParam

        :param warn: Whether to emit warnings when auto-fixing data issues (only applies when validate='autofix').
                     validate=False forces warn=False. Default True.
        :type warn: bool

        :param schema_validate: Opt-in bound ``GraphSchema`` validation. False disables schema enforcement.
                                True/'strict' rejects missing or incompatible declared columns.
                                'autofix' casts compatible Arrow columns to declared types.
        :type schema_validate: SchemaValidationParam

        :param schema_table: Which bound schema table to validate against: 'edges' or 'nodes'.
        :type schema_table: str

        :param table: DataFrame to convert. If None, converts the bound edges.
        :type table: Optional[pandas.DataFrame, cudf.DataFrame, pyarrow.Table]

        :returns: PyArrow Table, or None if table is None
        :rtype: Optional[pyarrow.Table]

        **Example: Debug Arrow conversion**
            ::

                import graphistry
                import pandas as pd

                df = pd.DataFrame({
                    'src': [1, 2, 3],
                    'dst': [2, 3, 1],
                    'mixed': [b'bytes', 1.5, 'string']  # Mixed types
                })
                g = graphistry.edges(df, 'src', 'dst')

                # Debug: see what Arrow conversion produces
                arr = g.to_arrow(df, validate='autofix', warn=True)
                print(arr.schema)

                # Or convert bound edges
                arr2 = g.to_arrow(validate='strict')
        """
        if table is None:
            table = self._edges
        validate_mode: ValidationMode
        if validate is True:
            validate_mode = 'strict'
        elif validate is False:
            validate_mode = 'autofix'
            warn = False
        else:
            validate_mode = validate
        return self._table_to_arrow(
            table,
            memoize=False,
            validate_mode=validate_mode,
            emit_warnings=warn,
            schema_validate=schema_validate,
            schema_table=schema_table,
        )

    def validate_arrow_schema(
        self,
        table: str = "edges",
        *,
        validate: SchemaValidationParam = "strict",
        warn: bool = True,
    ) -> Optional[pa.Table]:
        """Validate or coerce a bound table against the bound experimental ``GraphSchema``.

        ``validate='strict'`` rejects missing columns, Arrow type mismatches, and
        non-nullability violations. ``validate='autofix'`` casts compatible
        columns to declared Arrow types after normal Arrow conversion.
        """
        if table == "edges":
            data = self._edges
        elif table == "nodes":
            data = self._nodes
        else:
            raise ValueError("table must be 'edges' or 'nodes'")
        return self.to_arrow(
            data,
            validate="autofix" if validate == "autofix" else "strict",
            warn=warn,
            schema_validate=validate,
            schema_table=table,
        )

    def _make_arrow_dataset(self, edges: Optional[pa.Table], nodes: Optional[pa.Table], name: str, description: str, metadata: Optional[Dict[str, Any]]) -> ArrowUploader:
        try:
            if edges is not None and len(edges) == 0:
                warn('Graph has no edges, may have rendering issues')
        except:
            pass

        au : ArrowUploader = ArrowUploader(
            client_session=self.session,
            server_base_path=self.session.protocol + '://' + self.session.hostname,
            edges=edges, nodes=nodes,
            name=name, description=description,
            metadata={
                'usertag': self.session._tag,
                'agent': 'pygraphistry',
                'apiversion' : '3',
                'agentversion': sys.modules['graphistry'].__version__,
                **(metadata or {})
            },
            certificate_validation=self._pygraphistry.certificate_validation())

        au.edge_encodings = au.g_to_edge_encodings(self)
        au.node_encodings = au.g_to_node_encodings(self)
        return au

    def bolt(self, driver):
        res = copy.copy(self)
        res._bolt_driver = to_bolt_driver(driver)
        return res


    def infer_labels(self):
        """

        :return: Plotter w/neo4j

        * Prefers point_title/point_label if available
        * Fallback to node id
        * Raises exception if no nodes available, no likely candidates, and no matching node id fallback

        **Example**

                ::

                    import graphistry
                    g = graphistry.nodes(pd.read_csv('nodes.csv'), 'id_col').infer_labels()
                    g.plot()

        """

        if self._point_title is not None or self._point_label is not None:
            return self

        nodes_df = self._nodes
        if nodes_df is None:
            raise ValueError('node label inference requires ._nodes to be set')

        # full term (case insensitive)
        opts = ['nodetitle', 'nodelabel', 'label', 'title', 'name']
        if nodes_df is not None:
            for c in opts:
                for c2 in nodes_df:
                    if c == c2.lower():
                        return self.bind(point_title=c2)

        # substring
        for opt in ['title', 'label', 'name']:
            for c in nodes_df:
                if opt in c.lower():
                    return self.bind(point_title=c)

        # fallback
        if self._node is not None:
            return self.bind(point_title=self._node)

        raise ValueError('Could not find a label-like node column and no g._node id fallback set')


    def cypher(self, query: str, params: Dict[str, Any] = {}) -> Plottable:
        """
        Execute a Cypher query against a Neo4j, Memgraph, or Amazon Neptune database and retrieve the results.

        This method runs a Cypher query on a Neo4j, Memgraph, or Amazon Neptune graph database using a BOLT driver. 
        The query results are transformed into DataFrames for nodes and edges, which are then bound to the current 
        graph visualization context. You can also pass parameters to the Cypher query via the `params` argument.

        The column `type` holds the node labels or the relationship type. A property named `type` is returned as `type_property`.

        :param query: The Cypher query string to execute.
        :type query: str

        :param params: Optional dictionary of parameters to pass to the Cypher query.
        :type params: dict, optional

        :returns: Plotter with updated nodes and edges based on the query result.
        :rtype: PlotterBase

        :raises ValueError: If no BOLT driver connection is available.

        **Example (Simple Neo4j Query)**

        ::

            import graphistry
            from neo4j import GraphDatabase
            
            # Register with Neo4j connection details
            uri = "bolt://localhost:7687"
            driver = GraphDatabase.driver(uri, auth=("neo4j", "password"))

            graphistry.register(bolt=driver)

            # Run a basic Cypher query
            g = graphistry.cypher('''
                MATCH (node1)-[connection]-(node2)
                RETURN node1, connection, node2;
            ''')

            # Visualize the results
            g.plot()

        **Example (Simple Amazon Neptune Query)**

        ::

            from neo4j import GraphDatabase

            # Register with Amazon Neptune connection details
            uri = f"bolt://{url}:8182"
            driver = GraphDatabase.driver(uri, auth=("ignored", "ignored"), encrypted=True)

            graphistry.register(bolt=driver)

            # Run a simple Cypher query
            g = graphistry.cypher('''
                MATCH (node1)-[connection]-(node2)
                RETURN node1, connection, node2;
            ''')

            # Visualize the results
            g.plot()

        **Example (Simple Memgraph Query)**

        ::

            import graphistry
            from neo4j import GraphDatabase

            # Register with Memgraph connection details
            MEMGRAPH = {
                'uri': "bolt://localhost:7687", 
                'auth': (" ", " ")
            }

            graphistry.register(api=3, username="X", password="Y", bolt=MEMGRAPH)

            # Run a simple Cypher query on Memgraph
            g = graphistry.cypher('''
                MATCH (node1)-[connection]-(node2)
                RETURN node1, connection, node2;
            ''')

            # Visualize the results
            g.plot()

        **Example (Parameterized Query with Node and Edge Inspection)**

        ::

            import graphistry
            from neo4j import GraphDatabase

            # Register with Neo4j connection details
            uri = "bolt://localhost:7687"
            driver = GraphDatabase.driver(uri, auth=("neo4j", "password"))

            graphistry.register(bolt=driver)

            # Run a parameterized Cypher query
            query = '''
                MATCH (node1)-[connection]-(node2)
                WHERE node1.name = $name
                RETURN node1, connection, node2;
            '''
            params = {"name": "Alice"}

            g = graphistry.cypher(query, params)
            
            # Inspect the resulting nodes and edges DataFrames
            print(g._nodes)  # DataFrame with node information
            print(g._edges)  # DataFrame with edge information

            # Visualize the results
            g.plot()

        This demonstrates how to connect to Neo4j, Memgraph, or Amazon Neptune, run a simple or parameterized Cypher query, 
        inspect query results (nodes and edges), and visualize the graph.
        
        """

        res = copy.copy(self)
        driver = self._bolt_driver or self.session._bolt_driver
        if driver is None:
            raise ValueError("BOLT connection information not provided. Must first call graphistry.register(bolt=...) or g.bolt(...).")
        with driver.session() as session:
            bolt_statement = session.run(query, **params)
            graph = bolt_statement.graph()
            edges = bolt_graph_to_edges_dataframe(graph)
            nodes = bolt_graph_to_nodes_dataframe(graph)
        return res.bind(
            node=node_id_key,
            source=start_node_id_key,
            destination=end_node_id_key
        )\
            .nodes(nodes)\
            .edges(edges)


    def nodexl(self, xls_or_url, source='default', engine=None, verbose=False):
        
        if not (engine is None):
            logger.warning('Engine currently ignored, please contact if critical')
        
        return NodeXLGraphistry(self, engine).xls(xls_or_url, source, verbose)


    def tigergraph(self,
            protocol: str = 'http',
            server: str = 'localhost',
            web_port: int = 14240,
            api_port: int = 9000,
            db: Optional[str] = None,
            user: str = 'tigergraph',
            pwd: str = 'tigergraph',
            verbose: bool = False) -> 'Plottable':
        """Register Tigergraph connection setting defaults
    
        :param protocol: Protocol used to contact the database.
        :type protocol: Optional[str]
        :param server: Domain of the database
        :type server: Optional[str]
        :param web_port: 
        :type web_port: Optional[int]
        :param api_port: 
        :type api_port: Optional[int]
        :param db: Name of the database
        :type db: Optional[str]    
        :param user:
        :type user: Optional[str]    
        :param pwd: 
        :type pwd: Optional[str]
        :param verbose: Whether to print operations
        :type verbose: Optional[bool]         
        :returns: Plotter
        :rtype: Plotter


        **Example: Standard**
                ::

                    import graphistry
                    tg = graphistry.tigergraph(protocol='https', server='acme.com', db='my_db', user='alice', pwd='tigergraph2')                    

        """
        res = copy.copy(self)
        res._tigergraph = Tigeristry(self, protocol, server, web_port, api_port, db, user, pwd, verbose)
        return res


    def gsql_endpoint(self, method_name, args = {}, bindings = {}, db = None, dry_run = False):
        """Invoke Tigergraph stored procedure at a user-definend endpoint and return transformed Plottable
    
        :param method_name: Stored procedure name
        :type method_name: str
        :param args: Named endpoint arguments
        :type args: Optional[dict]
        :param bindings: Mapping defining names of returned 'edges' and/or 'nodes', defaults to @@nodeList and @@edgeList
        :type bindings: Optional[dict]
        :param db: Name of the database, defaults to value set in .tigergraph(...)
        :type db: Optional[str]
        :param dry_run: Return target URL without running
        :type dry_run: bool
        :returns: Plotter
        :rtype: Plotter

        **Example: Minimal**
                ::

                    import graphistry
                    tg = graphistry.tigergraph(db='my_db')
                    tg.gsql_endpoint('neighbors').plot()

        **Example: Full**
                ::

                    import graphistry
                    tg = graphistry.tigergraph()
                    tg.gsql_endpoint('neighbors', {'k': 2}, {'edges': 'my_edge_list'}, 'my_db').plot()

        **Example: Read data**
                ::

                    import graphistry
                    tg = graphistry.tigergraph()
                    out = tg.gsql_endpoint('neighbors')
                    (nodes_df, edges_df) = (out._nodes, out._edges)

        """
        return self._tigergraph.gsql_endpoint(self, method_name, args, bindings, db, dry_run)

    def gsql(self, query, bindings = {}, dry_run = False):
        """Run Tigergraph query in interpreted mode and return transformed Plottable
    
        :param query: Code to run
        :type query: str
        :param bindings: Mapping defining names of returned 'edges' and/or 'nodes', defaults to @@nodeList and @@edgeList
        :type bindings: Optional[dict]
        :param dry_run: Return target URL without running
        :type dry_run: bool
        :returns: Plotter
        :rtype: Plotter

        **Example: Minimal**
                ::

                    import graphistry
                    tg = graphistry.tigergraph()
                    tg.gsql(\"\"\"
                    INTERPRET QUERY () FOR GRAPH Storage { 
                        
                        OrAccum<BOOL> @@stop;
                        ListAccum<EDGE> @@edgeList;
                        SetAccum<vertex> @@set;
                        
                        @@set += to_vertex("61921", "Pool");

                        Start = @@set;

                        while Start.size() > 0 and @@stop == false do

                        Start = select t from Start:s-(:e)-:t
                        where e.goUpper == TRUE
                        accum @@edgeList += e
                        having t.type != "Service";
                        end;

                        print @@edgeList;
                    }
                    \"\"\").plot()

       **Example: Full**
                ::

                    import graphistry
                    tg = graphistry.tigergraph()
                    tg.gsql(\"\"\"
                    INTERPRET QUERY () FOR GRAPH Storage { 
                        
                        OrAccum<BOOL> @@stop;
                        ListAccum<EDGE> @@edgeList;
                        SetAccum<vertex> @@set;
                        
                        @@set += to_vertex("61921", "Pool");

                        Start = @@set;

                        while Start.size() > 0 and @@stop == false do

                        Start = select t from Start:s-(:e)-:t
                        where e.goUpper == TRUE
                        accum @@edgeList += e
                        having t.type != "Service";
                        end;

                        print @@my_edge_list;
                    }
                    \"\"\", {'edges': 'my_edge_list'}).plot()
        """        
        return self._tigergraph.gsql(self, query, bindings, dry_run)

    @overload
    def hypergraph(
        self,
        raw_events: Optional[Any] = None,
        *,
        entity_types: Optional[List[str]] = None, opts: dict = {},
        drop_na: bool = True, drop_edge_attrs: bool = False, verbose: bool = True, direct: bool = False,
        engine: EngineAbstractType = 'auto', npartitions: Optional[int] = None, chunksize: Optional[int] = None,
        from_edges: bool = False,
        return_as: Literal['graph'] = 'graph'
    ) -> 'Plottable':
        ...

    @overload
    def hypergraph(
        self,
        raw_events: Optional[Any] = None,
        *,
        entity_types: Optional[List[str]] = None, opts: dict = {},
        drop_na: bool = True, drop_edge_attrs: bool = False, verbose: bool = True, direct: bool = False,
        engine: EngineAbstractType = 'auto', npartitions: Optional[int] = None, chunksize: Optional[int] = None,
        from_edges: bool = False,
        return_as: Literal['all']
    ) -> HypergraphResult:
        ...

    @overload
    def hypergraph(
        self,
        raw_events: Optional[Any] = None,
        *,
        entity_types: Optional[List[str]] = None, opts: dict = {},
        drop_na: bool = True, drop_edge_attrs: bool = False, verbose: bool = True, direct: bool = False,
        engine: EngineAbstractType = 'auto', npartitions: Optional[int] = None, chunksize: Optional[int] = None,
        from_edges: bool = False,
        return_as: Literal['entities', 'events', 'edges', 'nodes'] = ...
    ) -> Any:
        ...

    def hypergraph(
        self,
        raw_events: Optional[Any] = None,
        *,
        entity_types: Optional[List[str]] = None, opts: dict = {},
        drop_na: bool = True, drop_edge_attrs: bool = False, verbose: bool = True, direct: bool = False,
        engine: EngineAbstractType = 'auto', npartitions: Optional[int] = None, chunksize: Optional[int] = None,
        from_edges: bool = False,
        return_as: Literal['graph', 'all', 'entities', 'events', 'edges', 'nodes'] = 'graph'
    ) -> Union['Plottable', HypergraphResult, Any]:
        """Transform a dataframe into a hypergraph.

        :param raw_events: Dataframe to transform (pandas or cudf). 
        :type raw_events: pandas.DataFrame
        :param Optional[list] entity_types: Columns (strings) to turn into nodes, None signifies all
        :param dict opts: See below
        :param bool drop_edge_attrs: Whether to include each row's attributes on its edges, defaults to False (include)
        :param bool verbose: Whether to print size information
        :param bool direct: Omit hypernode and instead strongly connect nodes in an event
        :param bool engine: String (pandas, cudf, ...) for engine to use
        :param Optional[int] npartitions: For distributed engines, how many coarse-grained pieces to split events into
        :param Optional[int] chunksize: For distributed engines, split events after chunksize rows

        Create a graph out of the dataframe, and return the graph components as dataframes, 
        and the renderable result Plotter. Hypergraphs reveal relationships between rows and between column values.
        This transform is useful for lists of events, samples, relationships, and other structured high-dimensional data.

        Specify local compute engine by passing `engine='pandas'`, 'cudf', 'dask', 'dask_cudf' (default: 'auto', which selects the engine from the input dataframe type).
        If events are not in that engine's format, they will be converted into it.

        The transform creates a node for every unique value in the entity_types columns (default: all columns). 
        If direct=False (default), every row is also turned into a node. 
        Edges are added to connect every table cell to its originating row's node, or if direct=True, to the other nodes from the same row.
        Nodes are given the attribute 'type' corresponding to the originating column name, or in the case of a row, 'EventID'.
        Options further control the transform, such column category definitions for controlling whether values
        reocurring in different columns should be treated as one node,
        or whether to only draw edges between certain column type pairs. 

        Consider a list of events. Each row represents a distinct event, and each column some metadata about an event. 
        If multiple events have common metadata, they will be transitively connected through those metadata values. 
        The layout algorithm will try to cluster the events together. 
        Conversely, if an event has unique metadata, the unique metadata will turn into nodes that only have connections to the event node, and the clustering algorithm will cause them to form a ring around the event node.

        Best practice is to set EVENTID to a row's unique ID,
        SKIP to all non-categorical columns (or entity_types to all categorical columns),
        and CATEGORY to group columns with the same kinds of values.

        To prevent creating nodes for null values, set drop_na=True.
        Some dataframe engines may have undesirable null handling,
        and recommend replacing None values with np.nan .

        The optional ``opts={...}`` configuration options are:

        * 'EVENTID': Column name to inspect for event IDs. If omitted, the default 'EventID' column is used when present; otherwise row numbers are used. Omitted implicit selection emits a warning.
        * 'CATEGORIES': Dictionary mapping a category name to inhabiting columns. E.g., {'IP': ['srcAddress', 'dstAddress']}.  If the same IP appears in both columns, this makes the transform generate one node for it, instead of one for each column.
        * 'DELIM': When creating node IDs, defines the separator used between the column name and node value
        * 'SKIP': List of column names to not turn into nodes. For example, dates and numbers are often skipped.
        * 'EDGES': For direct=True, instead of making all edges, pick column pairs. E.g., {'a': ['b', 'd'], 'd': ['d']} creates edges between columns a->b and a->d, and self-edges d->d.


        :returns: {'entities': DF, 'events': DF, 'edges': DF, 'nodes': DF, 'graph': Plotter}
        :rtype: dict

        **Example: Connect user<-row->boss**

            ::

                import graphistry
                users_df = pd.DataFrame({'user': ['a','b','x'], 'boss': ['x', 'x', 'y']})
                h = graphistry.hypergraph(users_df)
                g = h['graph'].plot()

        **Example: Connect user->boss**

            ::

                import graphistry
                users_df = pd.DataFrame({'user': ['a','b','x'], 'boss': ['x', 'x', 'y']})
                h = graphistry.hypergraph(users_df, direct=True)
                g = h['graph'].plot()

        **Example: Connect user<->boss**

            ::

                import graphistry
                users_df = pd.DataFrame({'user': ['a','b','x'], 'boss': ['x', 'x', 'y']})
                h = graphistry.hypergraph(users_df, direct=True, opts={'EDGES': {'user': ['boss'], 'boss': ['user']}})
                g = h['graph'].plot()

        **Example: Only consider some columns for nodes**

            ::

                import graphistry
                users_df = pd.DataFrame({'user': ['a','b','x'], 'boss': ['x', 'x', 'y']})
                h = graphistry.hypergraph(users_df, entity_types=['boss'])
                g = h['graph'].plot()

        **Example: Collapse matching user::<id> and boss::<id> nodes into one person::<id> node**

            ::

                import graphistry
                users_df = pd.DataFrame({'user': ['a','b','x'], 'boss': ['x', 'x', 'y']})
                h = graphistry.hypergraph(users_df, opts={'CATEGORIES': {'person': ['user', 'boss']}})
                g = h['graph'].plot()

        **Example: Use cudf engine instead of pandas**

            ::

                import cudf, graphistry
                users_gdf = cudf.DataFrame({'user': ['a','b','x'], 'boss': ['x', 'x', 'y']})
                h = graphistry.hypergraph(users_gdf, engine='cudf')
                g = h['graph'].plot()

        """
        from . import hyper
        return hyper.Hypergraph().hypergraph(
            self, raw_events,
            entity_types=entity_types, opts=opts, drop_na=drop_na, drop_edge_attrs=drop_edge_attrs,
            verbose=verbose, direct=direct,
            engine=engine, npartitions=npartitions, chunksize=chunksize,
            from_edges=from_edges, return_as=return_as)


    def layout_settings(
        self,

        play: Optional[int] = None,

        locked_x: Optional[bool] = None,
        locked_y: Optional[bool] = None,
        locked_r: Optional[bool] = None,

        left: Optional[float] = None,
        top: Optional[float] = None,
        right: Optional[float] = None,
        bottom: Optional[float] = None,

        lin_log: Optional[bool] = None,
        strong_gravity: Optional[bool] = None,
        dissuade_hubs: Optional[bool] = None,

        edge_influence: Optional[float] = None,
        precision_vs_speed: Optional[float] = None,
        gravity: Optional[float] = None,
        scaling_ratio: Optional[float] = None
    ):
        """Set layout options. Additive over previous settings.

        Corresponds to options at https://hub.graphistry.com/docs/api/1/rest/url/#urloptions

        **Example: Animated radial layout**

            ::

                import graphistry, pandas as pd
                edges = pd.DataFrame({'s': ['a','b','c','d'], 'boss': ['c','c','e','e']})
                nodes = pd.DataFrame({
                    'n': ['a', 'b', 'c', 'd', 'e'],
                    'y': [1,   1,   2,   3,   4],
                    'x': [1,   1,   0,   0,   0],
                })
                g = (graphistry
                    .edges(edges, 's', 'd')
                    .nodes(nodes, 'n')
                    .layout_settings(locked_r=True, play=2000)
                g.plot()
        """

        settings : dict = {
            **({} if play is None else {'play': play}),
            **({} if locked_x is None else {'lockedX': locked_x}),
            **({} if locked_y is None else {'lockedY': locked_y}),
            **({} if locked_r is None else {'lockedR': locked_r}),

            **({} if left is None else {'left': left}),
            **({} if top is None else {'top': top}),
            **({} if right is None else {'right': right}),
            **({} if bottom is None else {'bottom': bottom}),

            **({} if lin_log is None else {'linLog': lin_log}),
            **({} if strong_gravity is None else {'strongGravity': strong_gravity}),
            **({} if dissuade_hubs is None else {'dissuadeHubs': dissuade_hubs}),

            **({} if edge_influence is None else {'edgeInfluence': edge_influence}),
            **({} if precision_vs_speed is None else {'precisionVsSpeed': precision_vs_speed}),
            **({} if gravity is None else {'gravity': gravity}),
            **({} if scaling_ratio is None else {'scalingRatio': scaling_ratio}),
        }

        if len(settings.keys()) > 0:
            return self.settings(url_params={**self._url_params, **settings})
        else:
            return self


    def scene_settings(
        self,
        menu: Optional[bool] = None,
        info: Optional[bool] = None,
        show_arrows: Optional[bool] = None,
        point_size: Optional[float] = None,
        edge_curvature: Optional[float] = None,
        edge_opacity: Optional[float] = None,
        point_opacity: Optional[float] = None
    ):
        """Set scene options. Additive over previous settings.

        Corresponds to options at https://hub.graphistry.com/docs/api/1/rest/url/#urloptions

        **Example: Hide arrows and straighten edges**

            ::

                import graphistry, pandas as pd
                edges = pd.DataFrame({'s': ['a','b','c','d'], 'boss': ['c','c','e','e']})
                nodes = pd.DataFrame({
                    'n': ['a', 'b', 'c', 'd', 'e'],
                    'y': [1,   1,   2,   3,   4],
                    'x': [1,   1,   0,   0,   0],
                })
                g = (graphistry
                    .edges(edges, 's', 'd')
                    .nodes(nodes, 'n')
                    .scene_settings(show_arrows=False, edge_curvature=0.0)
                g.plot()
        """

        settings : dict = {
            **({} if menu is None else {'menu': menu}),
            **({} if info is None else {'info': info}),
            **({} if show_arrows is None else {'showArrows': show_arrows}),

            **({} if point_size is None else {'pointSize': point_size}),
            **({} if edge_curvature is None else {'edgeCurvature': edge_curvature}),
            **({} if edge_opacity is None else {'edgeOpacity': edge_opacity}),
            **({} if point_opacity is None else {'pointOpacity': point_opacity})
        }

        if len(settings.keys()) > 0:
            return self.settings(url_params={**self._url_params, **settings})
        else:
            return self


# Binding names accepted by PlotterBase.bind(), used to hint at bind() in nodes()/edges() errors
_BIND_PARAMS = frozenset(inspect.signature(PlotterBase.bind).parameters) - {'self'}
