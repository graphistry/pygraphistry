import numpy as np
import pandas as pd
from typing import TYPE_CHECKING, Any, Dict, FrozenSet, Iterable, List, Optional, Sequence, Union
from typing_extensions import Literal
from graphistry.Engine import Engine, EngineAbstract, EngineAbstractType, POLARS_ENGINES, is_cudf_series, is_polars_df, resolve_input_engine, df_to_engine, df_concat, safe_merge
from graphistry.compute.dataframe_utils import comparable_endpoints
from graphistry.compute.device_order import (
    attach_ordered_node_columns,
    device_ordered_output,
    ordered_vertex_ids,
)
from graphistry.compute.lazy_frames import collect_columns, frame_row_count, is_lazy
from graphistry.constants import DEFAULT_NODE_ID_COLUMN
from graphistry.Plottable import Plottable
from graphistry.util import setup_logger
from graphistry.utils.json import JSONVal
from .ast import ASTLet, ASTObject
from .chain import Chain, chain as chain_base
from .chain_let import chain_let as chain_let_base
from .gfql_unified import gfql as gfql_base
from .gfql_validate import gfql_validate as gfql_validate_base
from .gfql.strictness import StrictInput
from .gfql.wysiwyg import DEFAULT_FLOAT_PRECISION, DEFAULT_TEMPORAL_TZ
from .chain_remote import (
    chain_remote as chain_remote_base,
    chain_remote_shape as chain_remote_shape_base
)
from .python_remote import (
    python_remote_g as python_remote_g_base,
    python_remote_table as python_remote_table_base,
    python_remote_json as python_remote_json_base
)
from graphistry.models.compute.chain_remote import DFImportArgs, OutputTypeGraph, FormatType
from .collapse import collapse_by
from .hop import hop as hop_base
from .filter_by_dict import (
    filter_edges_by_dict as filter_edges_by_dict_base,
    filter_nodes_by_dict as filter_nodes_by_dict_base
)

if TYPE_CHECKING:
    import polars as pl
    from graphistry.compute.gfql.index.types import IndexKind
    from graphistry.compute.gfql.index.registry import PartitionValue
    from graphistry.compute.gfql.index.explain import GfqlExplainReport
    from graphistry.compute.gfql.index.policy import IndexPolicy
    from graphistry.compute.gfql.query_types import GFQLQuery


logger = setup_logger(__name__)


def _polars_endpoint_supertype(src_dt: "pl.DataType", dst_dt: "pl.DataType") -> Optional["pl.DataType"]:
    import polars as pl

    if src_dt == dst_dt:
        return src_dt
    if src_dt == pl.Null:
        return dst_dt
    if dst_dt == pl.Null:
        return src_dt
    src_is_str = src_dt == pl.String or isinstance(src_dt, (pl.Categorical, pl.Enum))
    dst_is_str = dst_dt == pl.String or isinstance(dst_dt, (pl.Categorical, pl.Enum))
    if src_is_str and dst_is_str:
        return pl.String()
    unit_rank = {"ms": 0, "us": 1, "ns": 2}
    if isinstance(src_dt, pl.Datetime) and isinstance(dst_dt, pl.Datetime):
        if src_dt.time_zone != dst_dt.time_zone:
            return None
        finer = src_dt.time_unit if unit_rank[src_dt.time_unit] >= unit_rank[dst_dt.time_unit] else dst_dt.time_unit
        return pl.Datetime(finer, src_dt.time_zone)
    if isinstance(src_dt, pl.Duration) and isinstance(dst_dt, pl.Duration):
        finer = src_dt.time_unit if unit_rank[src_dt.time_unit] >= unit_rank[dst_dt.time_unit] else dst_dt.time_unit
        return pl.Duration(finer)
    if isinstance(src_dt, pl.Decimal) and isinstance(dst_dt, pl.Decimal):
        p1 = src_dt.precision if src_dt.precision is not None else 38
        p2 = dst_dt.precision if dst_dt.precision is not None else 38
        scale = max(src_dt.scale, dst_dt.scale)
        precision = max(p1 - src_dt.scale, p2 - dst_dt.scale) + scale
        return pl.Decimal(precision=precision, scale=scale) if precision <= 38 else None
    if (src_dt.is_integer() or src_dt.is_float()) and (dst_dt.is_integer() or dst_dt.is_float()):
        return pl.concat(
            [
                pl.DataFrame({"_": pl.Series([], dtype=src_dt)}),
                pl.DataFrame({"_": pl.Series([], dtype=dst_dt)}),
            ],
            how="vertical_relaxed",
        ).dtypes[0]
    return None


def _safe_len(df: Any) -> int:
    """
    Safely get length of DataFrame, handling dask_cudf specially to avoid groupby aggregation issues.

    For dask_cudf DataFrames with lazy operations (concat + drop_duplicates), calling len() triggers
    a compute that can fail with "All requested aggregations are unsupported" error. This function
    uses an alternative method for dask_cudf.

    WORKAROUND: This is a workaround for dask_cudf limitations with groupby on empty DataFrames.
    TODO: Remove this function when dask_cudf properly supports len() on DataFrames with lazy operations,
    or when we materialize all dask_cudf DataFrames eagerly (which may have performance implications).
    Monitor: https://github.com/rapidsai/dask-cuda/issues and https://github.com/rapidsai/cudf/issues
    for fixes to groupby aggregation errors on empty DataFrames.
    """
    if is_lazy(df):
        return frame_row_count(df)
    type_module = type(df).__module__
    if 'dask_cudf' in type_module:
        try:
            import dask_cudf
            if isinstance(df, dask_cudf.DataFrame):
                try:
                    partition_lengths = df.map_partitions(len, meta=pd.Series([], dtype='int64'))
                    total_length = partition_lengths.sum().compute()
                    return int(total_length)
                except Exception as e:
                    logger.warning("Could not compute length for dask_cudf DataFrame via map_partitions: %s", e)
                    return len(df.compute())
        except ImportError as e:
            logger.error("DataFrame type from dask_cudf module but import failed: %s", e)
            raise
        except AttributeError as e:
            logger.error("Imported dask_cudf but attribute error occurred: %s", e)
            raise

    return len(df)


def _coerce_input_formats(g: "Plottable", engine: Engine) -> "Plottable":
    """Coerce input-format types (Arrow, Spark, dask, Polars) to the target engine.

    Engine.PANDAS: polars/arrow/spark/dask → pandas; cuDF and dask_cudf preserved as GPU compute engines.
    Engine.CUDF:   polars/arrow/spark/dask/pandas → cuDF; dask_cudf preserved.

    The 'cudf' substring check catches both cudf.core.dataframe and dask_cudf.core —
    both are GPU compute engines that must not be silently downgraded to pandas.
    """
    def _is_already_correct(df: Any) -> bool:
        type_mod = str(type(df).__module__)
        if engine == Engine.PANDAS:
            return isinstance(df, pd.DataFrame) or 'cudf' in type_mod
        elif engine == Engine.CUDF:
            from graphistry.utils.lazy_import import lazy_cudf_import
            has_cudf, _, _ = lazy_cudf_import()
            if not has_cudf:
                return True  # cudf unavailable — skip coercion; downstream handles gracefully
            return 'cudf' in type_mod
        elif engine in POLARS_ENGINES:
            return 'polars' in type_mod
        return True

    source_categorical_columns: Optional[Dict[str, FrozenSet[str]]] = None
    if engine in POLARS_ENGINES:
        from graphistry.compute.gfql.lazy.engine.polars.search import pandas_categorical_columns

        source_categorical_columns = {
            "nodes": g._gfql_search_any_categorical_columns["nodes"]
            | pandas_categorical_columns(g._nodes),
            "edges": g._gfql_search_any_categorical_columns["edges"]
            | pandas_categorical_columns(g._edges),
        }

    if g._edges is not None and not _is_already_correct(g._edges):
        g = g.edges(df_to_engine(g._edges, engine), g._source, g._destination)
    if g._nodes is not None and not _is_already_correct(g._nodes):
        g = g.nodes(df_to_engine(g._nodes, engine), g._node)
    # A NATIVE-polars input is "already correct" and skips df_to_engine above, so it never
    # gets the NaN->null normalization the pandas->polars path does (pl.from_pandas nan_to_null).
    # Without it, engine='polars' on a frame carrying real NaN keeps rows a filter/aggregation
    # should drop (silent divergence from the pandas oracle, which treats NaN as missing).
    # _pl_nan_to_null is idempotent, so re-running it on a just-converted frame is a no-op.
    if engine in POLARS_ENGINES:
        from graphistry.Engine import is_polars_df
        from graphistry.compute.gfql.lazy.engine.polars.nan_clean import _pl_nan_to_null
        if g._edges is not None and is_polars_df(g._edges):
            g = g.edges(_pl_nan_to_null(g._edges), g._source, g._destination)
        if g._nodes is not None and is_polars_df(g._nodes):
            g = g.nodes(_pl_nan_to_null(g._nodes), g._node)
        # Restore source category names cleared by table rebinding.
        if source_categorical_columns is not None:
            result = g.bind()
            result._gfql_search_any_categorical_columns = source_categorical_columns
            return result
    return g


def _coerce_to_pandas(g: "Plottable") -> "Plottable":
    """Coerce input formats to pandas. Thin wrapper around _coerce_input_formats(g, PANDAS)."""
    return _coerce_input_formats(g, Engine.PANDAS)


def _degree_agg(edges: Any, key_col: str, out_name: str, node_id: str) -> Any:
    """Groupby edges on key_col, return small (node_id, out_name) frame. Caller handles empty edges."""
    return (
        edges[key_col].value_counts(sort=False)
        .reset_index(name=out_name)
        .rename(columns={key_col: node_id})
    )


def _drop_nodes_polars(g: "Plottable", nodes: "Union[Iterable[object], Dict[str, object]]") -> "Plottable":
    """``drop_nodes`` for Polars graphs, which have no ``Series.isin``."""
    import polars as pl

    if isinstance(nodes, dict):
        raise ValueError("drop_nodes() does not take a dictionary on Polars graphs")
    if isinstance(nodes, pl.Series):
        ids = nodes.to_list()
    elif isinstance(nodes, (pd.Series, pd.Index, np.ndarray)):
        ids = nodes.tolist()
    else:
        ids = list(nodes)

    def kept(column: str) -> "pl.Expr":
        # a null id matches nothing, so its row stays, as with pandas
        return ~pl.col(column).is_in(ids).fill_null(False)

    if g._nodes is not None:
        assert g._node is not None
        g = g.nodes(g._nodes.filter(kept(g._node)))
    assert g._source is not None and g._destination is not None
    return g.edges(g._edges.filter(kept(g._source) & kept(g._destination)))


class ComputeMixin(Plottable):
    
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
    
    def to_cudf(self) -> 'Plottable':
        """
        Convert to GPU mode by converting any defined nodes and edges to cudf dataframes

        When nodes or edges are already cudf dataframes, they are left as is

        :param g: Graphistry object
        :type g: Plottable

        :return: Graphistry object

        """

        import cudf

        g = self.bind()
        if g._edges is not None:
            if not isinstance(g._edges, cudf.DataFrame):
                if isinstance(g._edges, pd.DataFrame):
                    g = g.edges(cudf.from_pandas(g._edges))
                else:
                    raise ValueError('Expected edges to be pandas, got: {}'.format(type(g._edges)))
                
        if g._nodes is not None:
            if not isinstance(g._nodes, cudf.DataFrame):
                if isinstance(g._nodes, pd.DataFrame):
                    g = g.nodes(cudf.from_pandas(g._nodes))
                else:
                    raise ValueError('Expected nodes to be pandas, got: {}'.format(type(g._nodes)))
        
        return g
                
    def to_pandas(self) -> 'Plottable':
        """Convert nodes and edges to pandas DataFrames.

        Supports all input types: cuDF, Arrow, Polars, Spark, dask, and pandas (identity).
        """
        g = self.bind()
        if g._edges is not None and not isinstance(g._edges, pd.DataFrame):
            g = g.edges(df_to_engine(g._edges, Engine.PANDAS), g._source, g._destination)
        if g._nodes is not None and not isinstance(g._nodes, pd.DataFrame):
            g = g.nodes(df_to_engine(g._nodes, Engine.PANDAS), g._node)
        return g

    def materialize_nodes(
        self,
        reuse: bool = True,
        engine: Union[EngineAbstract, str] = EngineAbstract.AUTO
    ) -> "Plottable":
        """
        Generate g._nodes based on g._edges

        Uses g._node for node id if exists, else 'id'

        Edges must be dataframe-like: cudf, pandas, ...

        When reuse=True and g._nodes is not None, use it

        **Example: Generate nodes**

            ::

                edges = pd.DataFrame({'s': ['a','b','c','d'], 'd': ['c','c','e','e']})
                g = graphistry.edges(edges, 's', 'd')
                print(g._nodes)  # None
                g2 = g.materialize_nodes()
                print(g2._nodes)  # pd.DataFrame

        """

        if isinstance(engine, str):
            engine = EngineAbstract(engine)

        g: Plottable = self

        # Resolve target engine from ORIGINAL data BEFORE coercion, then coerce input formats
        # to that engine. This ensures GPU mode is preserved: polars/arrow/spark/dask are
        # converted to cuDF (not pandas) when engine='cudf'. The old pattern
        # (ensure_local_engine_match then _coerce_to_pandas) was wrong for cross-engine scenarios.
        engine_concrete = resolve_input_engine(engine, g)
        g = _coerce_input_formats(g, engine_concrete)

        if reuse:
            if g._nodes is not None:
                if g._node is None:
                    logger.warning(
                        "Must set node id binding, not just nodes; set via .bind() or .nodes()"
                    )
                else:
                    return g

        if g._edges is None:
            if reuse and g._nodes is not None and _safe_len(g._nodes) > 0:
                return g
            raise ValueError("Missing edges")
        if g._source is None or g._destination is None:
            raise ValueError(
                "Missing source/destination bindings; set via .bind() or .edges()"
            )
        node_id = g._node if g._node is not None else DEFAULT_NODE_ID_COLUMN
        edges = g._edges
        if is_lazy(edges):
            edges = collect_columns(edges, [g._source, g._destination])
        if _safe_len(edges) == 0:
            if engine_concrete in POLARS_ENGINES:
                import polars as pl

                empty_nodes_df = edges.select(g._source).rename({g._source: node_id})
                if isinstance(edges, pl.DataFrame):
                    target_dt = _polars_endpoint_supertype(edges.schema[g._source], edges.schema[g._destination])
                    if target_dt is not None and target_dt != edges.schema[g._source]:
                        empty_nodes_df = empty_nodes_df.cast({node_id: target_dt})
            else:
                empty_nodes_df = (
                    edges[[g._source]]
                    .rename(columns={g._source: node_id})
                    .reset_index(drop=True)
                )
            return g.nodes(empty_nodes_df, node_id)

        concat_fn = df_concat(engine_concrete)
        edges = comparable_endpoints(edges, g._source, g._destination)
        if engine_concrete in POLARS_ENGINES:
            # polars Series has no row index and uses .unique() (== pandas drop_duplicates
            # keep-first with maintain_order) + .to_frame(); .drop_duplicates()/.reset_index
            # are pandas-only and raise on a polars Series (edges-only graph under engine='polars').
            import polars as pl

            if isinstance(edges, pl.DataFrame):
                src_series, dst_series = edges[g._source], edges[g._destination]
                if src_series.dtype != dst_series.dtype:
                    target_dt = _polars_endpoint_supertype(src_series.dtype, dst_series.dtype)
                    if target_dt is None:
                        raise pl.exceptions.SchemaError(
                            f"Cannot materialize Polars nodes from incompatible endpoint dtypes: {src_series.dtype} and {dst_series.dtype}"
                        )
                    if src_series.dtype != target_dt:
                        src_series = src_series.cast(target_dt, strict=True)
                    if dst_series.dtype != target_dt:
                        dst_series = dst_series.cast(target_dt, strict=True)
                nodes_df = pl.concat([src_series, dst_series]).rename(node_id).unique(maintain_order=True).to_frame()
            else:
                concat_df = concat_fn([edges[g._source], edges[g._destination]])
                nodes_df = concat_df.rename(node_id).unique(maintain_order=True).to_frame()
        else:
            concat_df = concat_fn([edges[g._source], edges[g._destination]])
            nodes_df = concat_df.rename(node_id).drop_duplicates().to_frame().reset_index(drop=True)
        return g.nodes(nodes_df, node_id)

    def _single_direction_degree(self, key_col: str, col: str) -> "Plottable":
        """Shared body for get_indegrees / get_outdegrees: groupby one direction, merge into nodes."""
        engine_concrete = resolve_input_engine(EngineAbstract.AUTO, self)
        g = _coerce_input_formats(self, engine_concrete)
        g_nodes = g.materialize_nodes(engine=engine_concrete.value)
        node_id = g_nodes._node
        assert node_id is not None  # materialize_nodes raises otherwise

        if _safe_len(g._edges) == 0:
            if col in g_nodes._nodes.columns:
                return g.nodes(g_nodes._nodes.copy(), node_id)
            nodes_df = g_nodes._nodes.assign(**{col: 0}).astype({col: "int32"})
            return g.nodes(nodes_df, node_id)

        agg = _degree_agg(g._edges, key_col, col, node_id)
        nodes_subset = g_nodes._nodes[[c for c in g_nodes._nodes.columns if c != col]]
        nodes_df = safe_merge(nodes_subset, agg, on=node_id, how='left')
        nodes_df = nodes_df.assign(**{col: nodes_df[col].fillna(0).astype("int32")})
        return g.nodes(nodes_df, node_id)

    def get_indegrees(self, col: str = "degree_in"):
        """See get_degrees"""
        assert self._destination is not None, "Missing destination binding; set via .bind() or .edges()"
        return self._single_direction_degree(self._destination, col)

    def get_outdegrees(self, col: str = "degree_out"):
        """See get_degrees"""
        assert self._source is not None, "Missing source binding; set via .bind() or .edges()"
        return self._single_direction_degree(self._source, col)

    def get_degrees(
        self,
        col: str = "degree",
        degree_in: str = "degree_in",
        degree_out: str = "degree_out",
    ):
        """Decorate nodes table with degree info

        Edges must be dataframe-like: pandas, cudf, ...

        Parameters determine generated column names

        Warning: Self-cycles are currently double-counted. This may change.

        **Example: Generate degree columns**

            ::

                edges = pd.DataFrame({'s': ['a','b','c','d'], 'd': ['c','c','e','e']})
                g = graphistry.edges(edges, 's', 'd')
                print(g._nodes)  # None
                g2 = g.get_degrees()
                print(g2._nodes)  # pd.DataFrame with 'id', 'degree', 'degree_in', 'degree_out'
        """
        engine_concrete = resolve_input_engine(EngineAbstract.AUTO, self)
        g = _coerce_input_formats(self, engine_concrete)
        g_nodes = g.materialize_nodes(engine=engine_concrete.value)
        node_id = g_nodes._node
        assert node_id is not None  # materialize_nodes raises otherwise
        assert g._source is not None and g._destination is not None  # likewise

        if _safe_len(g._edges) == 0:
            cols = (degree_in, degree_out, col)
            nodes_df = g_nodes._nodes.assign(**{c: 0 for c in cols}).astype({c: "int32" for c in cols})
            return g.nodes(nodes_df, node_id)

        # GFQL #1658 index fast path (#5 degree-cache / #3 membership): read degrees
        # straight from a resident CSR adjacency index (O(N) searchsorted gather)
        # instead of the O(E) group_by below. Bulk over all nodes, so always
        # profitable when a valid index is resident; `index_policy='off'` skips.
        # try/except -> any index issue falls through to the scan path (never wrong).
        from graphistry.compute.gfql.index import get_index_policy
        if get_index_policy(g) != "off":
            try:
                from graphistry.compute.gfql.index import get_registry
                from graphistry.compute.gfql.index.degrees import degrees_from_index
                _reg = get_registry(g)
                if not _reg.is_empty():
                    _d = degrees_from_index(
                        _reg, g_nodes._nodes, node_id, g._edges,
                        (g._source, g._destination), engine_concrete,
                    )
                    if _d is not None:
                        _in, _out = _d
                        _keep = [c for c in g_nodes._nodes.columns if c not in (degree_in, degree_out, col)]
                        _nf = g_nodes._nodes[_keep].assign(**{degree_in: _in, degree_out: _out})
                        _nf = _nf.assign(**{
                            degree_in: _nf[degree_in].astype("int32"),
                            degree_out: _nf[degree_out].astype("int32"),
                            col: (_nf[degree_in] + _nf[degree_out]).astype("int32"),
                        })
                        return g.nodes(_nf, node_id)
            except (AttributeError, ImportError, NotImplementedError, TypeError, ValueError):
                pass

        ends = comparable_endpoints(g._edges, g._source, g._destination)
        in_df = _degree_agg(ends, g._destination, degree_in, node_id)
        out_df = _degree_agg(ends, g._source, degree_out, node_id)
        deg = safe_merge(in_df, out_df, on=node_id, how="outer")
        deg = deg.assign(**{
            degree_in: deg[degree_in].fillna(0).astype("int32"),
            degree_out: deg[degree_out].fillna(0).astype("int32"),
        })
        deg = deg.assign(**{col: (deg[degree_in] + deg[degree_out]).astype("int32")})

        keep = [c for c in g_nodes._nodes.columns if c not in (degree_in, degree_out, col)]
        nodes_base = g_nodes._nodes[keep]
        nodes_df = None
        if (
            is_cudf_series(nodes_base[node_id])
            and len(deg) == len(nodes_base)
            and ordered_vertex_ids(nodes_base[node_id])
        ):
            ordered = device_ordered_output(deg, node_id)
            if ordered is not None:
                nodes_df = attach_ordered_node_columns(nodes_base, ordered, node_id)
        if nodes_df is None:
            nodes_df = safe_merge(nodes_base, deg, on=node_id, how="left")
        nodes_df = nodes_df.assign(**{
            degree_in: nodes_df[degree_in].fillna(0).astype("int32"),
            degree_out: nodes_df[degree_out].fillna(0).astype("int32"),
            col: nodes_df[col].fillna(0).astype("int32"),
        })
        return g.nodes(nodes_df, node_id)

    def drop_nodes(self, nodes):
        """
        return g with any nodes/edges involving the node id series removed
        """

        g = self

        if len(nodes) == 0:
            return g

        if is_polars_df(g._edges) or is_polars_df(g._nodes):
            return _drop_nodes_polars(g, nodes)

        g2 = g

        if g2._nodes is not None:
            node_hits = g2._nodes[g2._node].isin(nodes)
            if node_hits.any():
                g2 = g2.nodes(g2._nodes[~node_hits])

        src_hits = g2._edges[g2._source].isin(nodes)
        if src_hits.any():
            g2 = g2.edges(g2._edges[~src_hits])

        dst_hits = g2._edges[g2._destination].isin(nodes)
        if dst_hits.any():
            g2 = g2.edges(g2._edges[~dst_hits])

        return g2

    def keep_nodes(self, nodes):
        """
        Limit nodes and edges to those selected by parameter nodes
        For edges, both source and destination must be in nodes
        Nodes can be a list, set, tuple, index or series of node IDs, or a dictionary
        When a dictionary, each key corresponds to a node column, and nodes will be included when all match
        """
        g = self.materialize_nodes()

        if isinstance(nodes, dict):
            pass
        elif isinstance(nodes, np.ndarray) or isinstance(nodes, list):
            nodes = {g._node: nodes}
        elif isinstance(nodes, (set, frozenset, tuple)):
            nodes = {g._node: list(nodes)}
        elif isinstance(nodes, (pd.Series, pd.Index)):
            nodes = {g._node: nodes.to_numpy()}
        else:
            try:
                import cudf
                is_cudf_values = isinstance(nodes, (cudf.Series, cudf.Index))
            except ImportError:
                is_cudf_values = False
            if not is_cudf_values:
                raise ValueError('Unexpected nodes type: {}'.format(type(nodes)))
            nodes = {g._node: nodes.to_numpy()}
        nodes = {
            k: v if isinstance(v, np.ndarray) or isinstance(v, list) else v.to_numpy()
            for k, v in nodes.items()
        }

        hits = g._nodes[list(nodes.keys())].isin(nodes)
        hits_s = hits[hits.columns[0]]
        for c in hits.columns[1:]:
            hits_s = hits_s & hits[c]
        new_nodes = g._nodes[hits_s]
        new_node_ids = new_nodes[g._node].to_numpy()
        new_edges_hits_df = (
            g._edges[[g._source, g._destination]]
            .isin({
                g._source: new_node_ids,
                g._destination: new_node_ids
            })
        )
        new_edges = g._edges[
            new_edges_hits_df[g._source] & new_edges_hits_df[g._destination]
        ]
        return g.nodes(new_nodes).edges(new_edges)

    def get_topological_levels(
        self,
        level_col: str = "level",
        allow_cycles: bool = True,
        warn_cycles: bool = True,
        remove_self_loops: bool = True,
    ) -> Plottable:
        """
        Label nodes on column level_col based on topological sort depth
        Supports pandas + cudf, using parallelism within each level computation
        Options:
        * allow_cycles: if False and detects a cycle, throw ValueException, else break cycle by picking a lowest-in-degree node
        * warn_cycles: if True and detects a cycle, proceed with a warning
        * remove_self_loops: preprocess by removing self-cycles. Avoids allow_cycles=False, warn_cycles=True messages.

        Example:

        edges_df = gpd.DataFrame({'s': ['a', 'b', 'c', 'd'],'d': ['b', 'c', 'e', 'e']})
        g = graphistry.edges(edges_df, 's', 'd')
        g2 = g.get_topological_levels()
        g2._nodes.info()  # pd.DataFrame with | 'id' , 'level' |

        """
        g2_base = self.materialize_nodes()

        g2 = g2_base
        if (g2._nodes is None) or (_safe_len(g2._nodes) == 0):
            return g2

        g2 = g2.edges(g2._edges.drop_duplicates([g2._source, g2._destination]))
        if remove_self_loops:
            assert g2._source is not None and g2._destination is not None  # drop_duplicates raises otherwise
            ends = comparable_endpoints(g2._edges, g2._source, g2._destination)
            non_self_loops = ends[g2._source] != ends[g2._destination]
            g2 = g2.edges(g2._edges[non_self_loops])

        nodes_with_levels: List[Any] = []
        while True:
            if _safe_len(g2._nodes) == 0:
                break
            g2 = g2.get_degrees()

            roots = g2._nodes[g2._nodes["degree_in"] == 0]
            if len(roots) == 0:
                if not allow_cycles:
                    raise ValueError(
                        "Cyclic graph in get_topological_levels(); remove cycles or set allow_cycles=True"
                    )
                max_degree = g2._nodes["degree"].max()
                roots = g2._nodes[g2._nodes["degree"] == max_degree][:1]
                if warn_cycles:
                    logger.warning(
                        "Cycle on computing level %s", len(nodes_with_levels)
                    )

            nodes_with_levels.append(
                (
                    roots[
                        [
                            c
                            for c in roots
                            if c not in ["degree_in", "degree_out", "degree"]
                        ]
                    ].assign(**{level_col: len(nodes_with_levels)})
                )
            )

            g2 = g2.drop_nodes(roots[g2._node])
        nodes_df0 = nodes_with_levels[0]
        if len(nodes_with_levels) > 1:
            engine = resolve_input_engine(EngineAbstract.AUTO, nodes_df0)
            concat_fn = df_concat(engine)
            nodes_df = concat_fn([nodes_df0] + nodes_with_levels[1:])
        else:
            nodes_df = nodes_df0

        if self._nodes is None:
            return self.nodes(nodes_df)
        else:
            levels_df = nodes_df[[g2_base._node, level_col]]
            out_df = safe_merge(g2_base._nodes, levels_df, on=g2_base._node, how='left')
            return self.nodes(out_df)

    def search_nodes(self, term, columns=None, case_sensitive=False, regex=False,
                     float_precision: int = DEFAULT_FLOAT_PRECISION,
                     temporal_tz: str = DEFAULT_TEMPORAL_TZ):
        """Keep nodes where ANY column matches ``term`` (viz-filter L2 inspector
        semantics: OR across columns; case-insensitive substring default; regex
        opt-in; string columns always, integer AND FLOAT columns iff the term is a
        numeric literal; DATE columns too, rendered as the inspector displays them in
        ``temporal_tz``).

        Floats match what the viz inspector DISPLAYS, not ``repr``: fractional values
        render to ``float_precision`` decimals (so ``0.1+0.2`` is found by ``"0.3"``,
        never by ``"0.30000000000000004"``), whole values render without a trailing
        ``.0``, and NaN plus the Int32 sentinel 2147483647 render nothing and never
        match. A value whose ``float_precision+1``-th decimal is exactly 5 renders one
        unit lower on cuDF than on pandas -- only pandas can reproduce the inspector's
        half-away rounding; see ``gfql/wysiwyg.py`` and the pin in
        ``test_known_cross_engine_divergences.py``.

        pandas/cuDF native; polars frames raise NotImplementedError (use the cypher
        ``search_any`` op).
        """
        from graphistry.compute.gfql.search_any import search_any_mask
        from graphistry.compute.exceptions import ErrorCode, GFQLValidationError
        df = self._nodes
        if df is None:
            return self
        if "polars" in type(df).__module__:
            raise NotImplementedError(
                "search_nodes is not yet native on polars frames; use the cypher "
                "search_any op or engine='pandas'")
        mask = search_any_mask(
            df, term, case_sensitive=case_sensitive, regex=regex, columns=columns,
            float_precision=float_precision, temporal_tz=temporal_tz)
        if mask is None:
            raise GFQLValidationError(
                ErrorCode.E108,
                "search_nodes columns= includes a column absent from the nodes table",
                field="columns", value=columns,
                suggestion="List only columns present on the nodes table.")
        return self.nodes(df[mask])

    def search_edges(self, term, columns=None, case_sensitive=False, regex=False,
                     float_precision: int = DEFAULT_FLOAT_PRECISION,
                     temporal_tz: str = DEFAULT_TEMPORAL_TZ):
        """Keep edges where ANY column matches ``term`` — see :meth:`search_nodes`."""
        from graphistry.compute.gfql.search_any import search_any_mask
        from graphistry.compute.exceptions import ErrorCode, GFQLValidationError
        df = self._edges
        if df is None:
            return self
        if "polars" in type(df).__module__:
            raise NotImplementedError(
                "search_edges is not yet native on polars frames; use the cypher "
                "search_any op or engine='pandas'")
        mask = search_any_mask(
            df, term, case_sensitive=case_sensitive, regex=regex, columns=columns,
            float_precision=float_precision, temporal_tz=temporal_tz)
        if mask is None:
            raise GFQLValidationError(
                ErrorCode.E108,
                "search_edges columns= includes a column absent from the edges table",
                field="columns", value=columns,
                suggestion="List only columns present on the edges table.")
        return self.edges(df[mask])

    def prune_self_edges(self):
        edges = self._edges
        if "polars" in type(edges).__module__:
            # polars boolean __getitem__ selects COLUMNS; fill_null(True) keeps null endpoints like pandas NaN != x
            import polars as pl
            return self.edges(edges.filter(
                (pl.col(self._source) != pl.col(self._destination)).fill_null(True)))  # #1913 finding-4
        try:
            keep = edges[self._source] != edges[self._destination]
        except TypeError:
            ends = comparable_endpoints(edges, self._source, self._destination)
            if ends is edges:
                raise
            keep = ends[self._source] != ends[self._destination]
        return self.edges(edges[keep])

    def collapse(
        self,
        node: Union[str, int],
        attribute: Union[str, int],
        column: Union[str, int],
        self_edges: bool = False,
        unwrap: bool = False,
        verbose: bool = False
    ):
        """
        Topology-aware collapse by given column attribute starting at `node`

        Traverses directed graph from start node `node` and collapses clusters of nodes that share
        the same property so that topology is preserved.

        :param node: start `node` to begin traversal
        :param attribute: the given `attribute` to collapse over within `column`
        :param column: the `column` of nodes DataFrame that contains `attribute` to collapse over
        :param self_edges: whether to include self edges in the collapsed graph
        :param unwrap: whether to unwrap the collapsed graph into a single node
        :param verbose: whether to print out collapse summary information

        :returns:A new Graphistry instance with nodes and edges DataFrame containing collapsed nodes and edges given by column attribute -- nodes and edges DataFrames contain six new columns `collapse_{node | edges}` and `final_{node | edges}`, while original (node, src, dst) columns are left untouched
        :rtype: Plottable
        """
        return collapse_by(
            self,
            start_node=node,
            parent=node,
            attribute=attribute,
            column=column,
            seen={},
            self_edges=self_edges,
            unwrap=unwrap,
            verbose=verbose
        )


    def hop(self, *args, **kwargs):
        return hop_base(self, *args, **kwargs)
    hop.__doc__ = hop_base.__doc__

    # ---- GFQL physical indexes (pay-as-you-go seeded-traversal acceleration) ----
    def create_index(self, kind, *, column=None, name=None, engine='auto'):
        """Build a GFQL physical index for O(degree) seeded traversal.

        :param kind: 'edge_out_adj' (forward), 'edge_in_adj' (reverse), 'node_id', 'node_prop', or 'edge_prop'
        :param column: column to index (defaults to the binding for the kind, e.g. the edge source column)
        :param name: optional custom index name (defaults to 'kind:column')
        :param engine: 'auto' | 'pandas' | 'cudf' | 'polars' — array backend for the index
        :returns: new Plottable with the index resident (original is untouched)

        **Example**
            ::

                g2 = g.create_index('edge_out_adj')
                g2.gfql([n({'id': 0}), e_forward(hops=2)], index_policy='use')

        See :doc:`gfql/index_adjacency` for policies, cost gating, and benchmarks.
        """
        from graphistry.compute.gfql.index import create_index as _ci
        return _ci(self, kind, column=column, name=name, engine=engine)

    def drop_index(
        self, kind: Optional['IndexKind'] = None, *,
        column: Optional[str] = None, value: Optional['PartitionValue'] = None,
    ) -> 'Plottable':
        """Drop one resident GFQL index (by kind, or one property index by column) or all (kind=None). Idempotent; returns a new Plottable."""
        from graphistry.compute.gfql.index import drop_index as _di
        return _di(self, kind, column=column, value=value)

    def show_indexes(self, engine: EngineAbstractType = 'auto'):
        """Return a pandas DataFrame describing resident GFQL indexes (name, kind, column, valid, usable). Empty if none.

        ``valid=False`` marks a stale index after a frame rebind. ``usable`` further
        reports whether the index can serve a query under the resolved engine —
        indexes are engine-specific, so a fresh index built for another engine
        declines to a scan; ``reason`` explains any decline. Pass ``engine=`` to
        preview an explicit engine choice (default ``'auto'`` mirrors query resolution)."""
        from graphistry.compute.gfql.index import show_indexes as _si
        return _si(self, engine=engine)

    def gfql_index_edges(self, direction='both', engine='auto', *,
                         type_column: Optional[str] = None,
                         type_values: Optional[Sequence[Union[str, int]]] = None) -> 'Plottable':
        """Build the edge adjacency index(es) — 'forward', 'reverse', or 'both'.

        With ``type_column`` and ``type_values``, also build typed sidecars for
        those scalar relationship types in the requested direction(s). Returns a new Plottable.
        """
        from graphistry.compute.gfql.index import gfql_index_edges as _gie
        return _gie(self, direction, type_column=type_column, type_values=type_values, engine=engine)

    def gfql_index_node_types(self, engine: EngineAbstractType = 'auto', *,
                              type_column: Optional[str] = None,
                              type_values: Optional[Sequence[Union[str, int, bool]]] = None) -> 'Plottable':
        """Build node type/label segments — the dual of ``gfql_index_edges``'s
        typed sidecars. With ``type_column`` and ``type_values``, registers
        per-value node row-position segments (scalar columns partition; Boolean
        ``label__<Label>`` columns give multi-label membership). Returns a new Plottable.
        """
        from graphistry.compute.gfql.index import gfql_index_node_types as _gint
        return _gint(self, type_column=type_column, type_values=type_values, engine=engine)

    def gfql_index_all(self, col_stats_by_type: bool = False, engine='auto'):
        """Convenience: build all GFQL physical indexes (both edge adjacencies + node_id). Returns a new Plottable.

        ``col_stats_by_type=True`` also builds per-type column-stat facts for the
        types a bound schema declares. Off by default: it costs a grouped pass per
        type column and only typed count shapes can spend it."""
        from graphistry.compute.gfql.index import gfql_index_all as _gia
        return _gia(self, col_stats_by_type=col_stats_by_type, engine=engine)

    def gfql_index_col_stats(self, node_columns: Optional[Sequence[str]] = None,
                             edge_columns: Optional[Sequence[str]] = None,
                             node_type_column: Optional[str] = None,
                             edge_type_column: Optional[str] = None,
                             col_stats_by_type: bool = False,
                             engine: EngineAbstractType = 'auto') -> 'Plottable':
        """Convenience: build verified column-stat facts — the bound id columns by
        default, plus any explicitly named columns (which raise if unfactable).
        Naming a type column additionally builds PER-TYPE facts over the bindings,
        which is what lets a typed pattern reach the bound proofs at all;
        ``col_stats_by_type=True`` does the same from a bound schema (opt-in: it
        costs a grouped pass per type column, so it suits typed query workloads).
        Consumed as under-approximations by count fast paths. Returns a new Plottable."""
        from graphistry.compute.gfql.index import gfql_index_col_stats as _gics
        return _gics(self, node_columns=node_columns, edge_columns=edge_columns,
                     node_type_column=node_type_column, edge_type_column=edge_type_column,
                     col_stats_by_type=col_stats_by_type, engine=engine)

    def gfql_index_node_props(self, columns: Sequence[str], engine: EngineAbstractType = 'auto') -> 'Plottable':
        """Convenience: build node PROPERTY indexes for ``columns`` (secondary indexes).

        A seed predicate on a non-key column (``{id: 42}`` when the graph's node id
        is some other column) otherwise costs a full node scan. Unindexable columns
        are skipped, keeping the correct scan path. Returns a new Plottable."""
        from graphistry.compute.gfql.index import gfql_index_node_props as _ginp
        return _ginp(self, columns, engine=engine)

    def filter_nodes_by_dict(self, *args, **kwargs):
        return filter_nodes_by_dict_base(self, *args, **kwargs)
    filter_nodes_by_dict.__doc__ = filter_nodes_by_dict_base.__doc__

    def filter_edges_by_dict(self, *args, **kwargs):
        return filter_edges_by_dict_base(self, *args, **kwargs)
    filter_edges_by_dict.__doc__ = filter_edges_by_dict_base.__doc__

    def chain(self, *args, **kwargs):
        """
        .. deprecated:: 2.XX.X
           Use :meth:`gfql` instead for a unified API that supports both chains and DAGs.
        """
        import warnings
        warnings.warn(
            "chain() is deprecated. Use gfql() instead for a unified API.",
            DeprecationWarning,
            stacklevel=2
        )
        return chain_base(self, *args, **kwargs)
    chain.__doc__ = (chain.__doc__ or "") + "\n\n" + (chain_base.__doc__ or "")
    
    def gfql(self, *args, **kwargs):
        policy = kwargs.pop('index_policy', None)
        # Route GFQL index DDL (Python wire op, JSON dict, or Cypher string) to the
        # registry without touching the traversal executor.
        query = args[0] if args else kwargs.get('query')
        from graphistry.compute.gfql.index.wire import (
            is_index_op, is_index_op_json, index_op_from_json, apply_index_op,
        )
        from graphistry.compute.gfql.index.cypher_ddl import looks_like_index_ddl, parse_index_ddl, split_leading_index_ddl
        op = None
        if is_index_op(query):
            op = query
        elif is_index_op_json(query):
            op = index_op_from_json(query)
        g = self
        if isinstance(query, str) and looks_like_index_ddl(query):
            # leading DDL statements build first and the rest runs on the result; one statement keeps the one-op path
            from graphistry.compute.gfql.index.wire import ShowIndexes
            ops, rest = split_leading_index_ddl(query)
            if ops and (rest or len(ops) > 1):
                for ddl in ops:
                    if isinstance(ddl, ShowIndexes):
                        raise ValueError("SHOW GFQL INDEXES answers a table and cannot be combined with other statements")
                    g = apply_index_op(g, ddl, engine=kwargs.get('engine', 'auto'))
                if not rest:
                    return g
                query = rest
                if args:
                    args = (rest, *args[1:])
                else:
                    kwargs = {**kwargs, 'query': rest}
            else:
                op = parse_index_ddl(query)
        if op is not None:
            return apply_index_op(self, op, engine=kwargs.get('engine', 'auto'))

        if policy is not None:
            from graphistry.compute.gfql.index.policy import validate_index_policy
            import copy as _copy
            g = _copy.copy(g)  # keep the registry a leading DDL statement just attached
            g._gfql_index_policy = validate_index_policy(policy)
        return gfql_base(g, *args, **kwargs)
    gfql.__doc__ = (gfql_base.__doc__ or "") + """

        **GFQL physical indexes**

        :param index_policy: 'off' (never use indexes), 'use' (use resident,
            cost-gated; default planner behavior), 'auto' (build on demand), or
            'force' (always probe the index). Also accepts index DDL strings
            (``CREATE GFQL INDEX ...``) / wire ops as the query — routed to the
            index registry. See :meth:`create_index` and :doc:`gfql/index_adjacency`.
    

        Bound frames are treated as IMMUTABLE (like any engine with indexes):
        mutating a bound frame in place is undefined behavior for caches,
        indexes, and results. To recover, rebind a FRESH frame object
        (``g.edges(df.copy(), ...)`` / ``g.nodes(...)``) or drop the resident
        indexes (:meth:`drop_index`); either re-establishes a sound binding, and a
        brand-new ``nodes()/edges()`` graph always starts clean. Note
        ``gfql_clear_caches()`` is NOT a recovery here: it empties the
        process-lifetime memos (compiled plans, parse caches) and deliberately
        leaves graph-keyed state — the #1658 index registry included — on the
        ``Plottable`` that owns it.
        """

    def gfql_explain(
        self,
        query: 'GFQLQuery',
        *,
        index_policy: 'IndexPolicy' = 'use',
        engine: EngineAbstractType = 'auto',
        include_engine_plans: bool = False,
    ) -> 'GfqlExplainReport':
        """Explain how the GFQL planner runs ``query``: per-hop index-vs-scan choice, cost-gate numbers, resident-index validity, and optionally Polars / polars-gpu operator plans and collect timings when ``include_engine_plans=True``.

        This executes the query locally. Remote graph and shape endpoints do not
        return diagnostic reports. Plan text may expose paths and filter values.
        """
        from graphistry.compute.gfql.index.explain import gfql_explain as _ge
        return _ge(
            self,
            query,
            index_policy=index_policy,
            engine=engine,
            include_engine_plans=include_engine_plans,
        )

    def gfql_validate(self, *args, **kwargs):
        return gfql_validate_base(self, *args, **kwargs)
    gfql_validate.__doc__ = gfql_validate_base.__doc__

    def chain_remote(self, *args, **kwargs) -> Plottable:
        """
        .. deprecated:: 2.XX.X
           Use :meth:`gfql_remote` instead for a unified API that supports both chains and DAGs.
        """
        import warnings
        warnings.warn(
            "chain_remote() is deprecated. Use gfql_remote() instead for a unified API.",
            DeprecationWarning,
            stacklevel=2
        )
        return chain_remote_base(self, *args, **kwargs)
    chain_remote.__doc__ = (chain_remote.__doc__ or "") + "\n\n" + (chain_remote_base.__doc__ or "")

    def chain_remote_shape(self, *args, **kwargs) -> pd.DataFrame:
        """
        .. deprecated:: 2.XX.X
           Use :meth:`gfql_remote_shape` instead for a unified API that supports both chains and DAGs.
        """
        import warnings
        warnings.warn(
            "chain_remote_shape() is deprecated. Use gfql_remote_shape() instead for a unified API.",
            DeprecationWarning,
            stacklevel=2
        )
        return chain_remote_shape_base(self, *args, **kwargs)
    chain_remote_shape.__doc__ = (chain_remote_shape.__doc__ or "") + "\n\n" + (chain_remote_shape_base.__doc__ or "")

    def gfql_remote(
        self,
        chain: Union[Chain, List[ASTObject], ASTLet, Dict[str, JSONVal], str],
        api_token: Optional[str] = None,
        dataset_id: Optional[str] = None,
        output_type: OutputTypeGraph = "all",
        format: Optional[FormatType] = None,
        df_export_args: Optional[Dict[str, Any]] = None,
        node_col_subset: Optional[List[str]] = None,
        edge_col_subset: Optional[List[str]] = None,
        engine: EngineAbstractType = 'auto',
        validate: bool = True,
        persist: bool = False,
        df_import_args: Optional[DFImportArgs] = None,
        params: Optional[Dict[str, Any]] = None,  # hygiene-ok: explicit-any -- Cypher params are heterogeneous JSON scalars, matching gfql_remote()
        output: Optional[str] = None,
        strict: StrictInput = None,
    ) -> Plottable:
        """Run GFQL query remotely.

        This is the remote execution version of :meth:`gfql`. It supports chains,
        Let/DAG patterns, and Cypher strings.

        The query is compiled locally and sent to the server as wire-protocol
        JSON. A ``gfql_query`` field carries the full typed envelope (including
        WHERE clauses); ``gfql_operations`` carries a flat array for backward
        compatibility with older servers.

        :param chain: GFQL query — Chain, List[ASTObject], ASTLet, Dict, or
            Cypher string (compiled locally before sending).
        :param params: Optional parameter dict for Cypher string queries
            (e.g., ``params={"val": 10}`` for ``$val`` references).
        :param strict: Absent-label/property strictness for the local preflight, also sent
            to the server as the ``strictness`` request field; see :meth:`gfql`.

        Example::

            # Chain (existing)
            g.gfql_remote([n(), e(), n()])

            # Cypher string with params
            g.gfql_remote(
                "MATCH (n) WHERE n.score > $cutoff RETURN n",
                params={"cutoff": 10},
            )

            # GRAPH constructor
            g.gfql_remote("GRAPH { MATCH (a)-[r]->(b) WHERE a.score > 5 }")

        See :meth:`chain_remote` for additional parameter documentation.
        """
        return chain_remote_base(
            self, chain, api_token, dataset_id, output_type, format,
            df_export_args, node_col_subset, edge_col_subset, engine, validate, persist,
            params=params, output=output, df_import_args=df_import_args, strict=strict,
        )
    
    def gfql_remote_shape(
        self,
        chain: Union[Chain, List[ASTObject], ASTLet, Dict[str, JSONVal], str],
        api_token: Optional[str] = None,
        dataset_id: Optional[str] = None,
        format: Optional[FormatType] = None,
        df_export_args: Optional[Dict[str, Any]] = None,
        node_col_subset: Optional[List[str]] = None,
        edge_col_subset: Optional[List[str]] = None,
        engine: EngineAbstractType = 'auto',
        validate: bool = True,
        persist: bool = False,
        df_import_args: Optional[DFImportArgs] = None,
        params: Optional[Dict[str, Any]] = None,  # hygiene-ok: explicit-any -- Cypher params are heterogeneous JSON scalars, matching gfql_remote()
        output: Optional[str] = None,
        strict: StrictInput = None,
    ) -> pd.DataFrame:
        """Get shape metadata for remote GFQL query execution.

        This is the remote shape version of :meth:`gfql`. Returns metadata about the
        resulting graph without downloading the full data.

        :param params: Optional parameter dict for Cypher string queries
            (e.g., ``params={"cutoff": 10}`` for ``$cutoff`` references).
        :param output: Optional Let/DAG binding name to return; requires a Let/DAG query.
        :param strict: Absent-name strictness sent to the server as ``strictness``;
            see :meth:`gfql`.

        See :meth:`chain_remote_shape` for detailed documentation (chain_remote_shape is deprecated).
        """
        return chain_remote_shape_base(
            self, chain, api_token, dataset_id, format, df_export_args,
            node_col_subset, edge_col_subset, engine, validate, persist,
            df_import_args=df_import_args, params=params, output=output, strict=strict,
        )

    def python_remote_g(self, *args, **kwargs) -> Any:
        return python_remote_g_base(self, *args, **kwargs)
    python_remote_g.__doc__ = python_remote_g_base.__doc__

    def python_remote_table(self, *args, **kwargs) -> Any:
        return python_remote_table_base(self, *args, **kwargs)
    python_remote_table.__doc__ = python_remote_table_base.__doc__

    def python_remote_json(self, *args, **kwargs) -> Any:
        return python_remote_json_base(self, *args, **kwargs)
    python_remote_json.__doc__ = python_remote_json_base.__doc__
