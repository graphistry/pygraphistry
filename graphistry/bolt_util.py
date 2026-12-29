import pandas as pd
from datetime import datetime
from .pygraphistry import util
from .util import setup_logger
logger = setup_logger(__name__)

node_id_key = u'_bolt_node_id_key'
node_type_key = u'type'
node_label_prefix_key = u'_lbl_'
start_node_id_key = u'_bolt_start_node_id_key'
end_node_id_key = u'_bolt_end_node_id_key'
relationship_id_key = u'_bolt_relationship_id'
relationship_type_key = u'type'

t0 = datetime.min.time()


def to_bolt_driver(driver=None):
    if driver is None:
        return None
    try:
        from neo4j import GraphDatabase, Driver
        if isinstance(driver, Driver):
            return driver
        return GraphDatabase.driver(**driver)
    except ImportError:
        raise BoltSupportModuleNotFound()

def _keep_clashing_properties(properties: pd.DataFrame, reserved: pd.Index) -> pd.DataFrame:
    """Rename properties that share a name with a column this module adds.

    A Neo4j property called ``type`` keeps its values as ``type_property``, so ``type``
    still holds the node labels or relationship type.
    """
    taken = set(properties.columns) | set(reserved)
    renames = {}
    for col in properties.columns:
        if col in reserved:
            name = f'{col}_property'
            while name in taken:
                name = f'{name}_'
            taken.add(name)
            renames[col] = name
    return properties.rename(columns=renames) if renames else properties


#TODO catch additional encodings
def bolt_graph_to_edges_dataframe(graph):

    is_neptune = False

    for relationship in graph.relationships:
        # neptune results not returing element_id, so use id instead
        is_neptune = not hasattr(relationship, 'element_id')
        break

    if is_neptune:
        map_dict_df = pd.DataFrame([
            {
                relationship_id_key:   relationship.id,  # noqa: E241
                relationship_type_key: relationship.type,  # noqa: E241
                start_node_id_key:     relationship.start_node.id,  # noqa: E241
                end_node_id_key:       relationship.end_node.id,  # noqa: E241
            }
            for relationship in graph.relationships])
    else:
        map_dict_df = pd.DataFrame([
            {
                relationship_id_key:   relationship.element_id,  # noqa: E241
                relationship_type_key: relationship.type,  # noqa: E241
                start_node_id_key:     relationship.start_node.element_id,  # noqa: E241
                end_node_id_key:       relationship.end_node.element_id,  # noqa: E241
            }
            for relationship in graph.relationships])

    df = pd.DataFrame([
        { 
            key: value for (key, value) in relationship.items() 
        }
        for relationship in graph.relationships
    ])

    joined_df = map_dict_df.join(_keep_clashing_properties(df, map_dict_df.columns))

    if len(joined_df) == 0:
        util.warn('Query returned no edges; may have surprising visual results or need to add missing columns for encodings')
        return pd.DataFrame({
            relationship_id_key: pd.Series([], dtype='int32'),
            relationship_type_key: pd.Series([], dtype='int32'),
            start_node_id_key: pd.Series([], dtype='int32'),
            end_node_id_key: pd.Series([], dtype='int32')
        })
    return neo_df_to_pd_df(joined_df)


def bolt_graph_to_nodes_dataframe(graph) -> pd.DataFrame:

    is_neptune = False

    for node in graph.nodes:
        # neptune results not returing element_id, so use id instead
        is_neptune = not hasattr(node, 'element_id')
        break

    if is_neptune:
        map_dict_df = pd.DataFrame([
            {
                node_id_key: node.id,
                node_type_key: ",".join(sorted([str(label) for label in node.labels]))
            }
            for node in graph.nodes
        ])
    else:
        map_dict_df = pd.DataFrame([
            {
                node_id_key: node.element_id,
                node_type_key: ",".join(sorted([str(label) for label in node.labels]))
            }
            for node in graph.nodes
        ])

    df = pd.DataFrame([
        util.merge_two_dicts(
            { key: value for (key, value) in node.items() },
            { node_label_prefix_key + str(label): True for label in node.labels })
        for node in graph.nodes
    ])

    joined_df = map_dict_df.merge(
        _keep_clashing_properties(df, map_dict_df.columns),
        how='outer', left_index=True, right_index=True)

    if len(joined_df) == 0:
        util.warn('Query returned no nodes')
        return pd.DataFrame({
            node_id_key: pd.Series([], dtype='int32'),
            node_type_key: pd.Series([], dtype='object')
        })
    return neo_df_to_pd_df(joined_df)



# Knowing a col is all-spatial, flatten into primitive cols
def flatten_spatial_col(df : pd.DataFrame, col : str) -> pd.DataFrame:  # noqa: C901
    """Expand a spatial column into primitive ``<col>_<prop>`` columns.

    Collision rule: an input property always keeps its name, so a generated
    field whose name is already taken moves to the first unoccupied name
    formed by appending underscores (``loc_latitude``, then
    ``loc_latitude_``, then ``loc_latitude__``).
    """

    out_df : pd.DataFrame = df.copy(deep=False)

    ####

    taken = set(out_df.columns)
    for prop in ['x', 'y', 'z', 'srid', 'longtitude', 'latitude', 'height']:
        try:
            # v4.x + v5.x
            s = df[col].apply(lambda v: getattr(v, prop, None))
            if len(s.dropna()) > 0:
                name = f'{col}_{prop}'
                while name in taken:
                    name = f'{name}_'
                taken.add(name)
                out_df[name] = s
        except:
            continue

    ###

    out_df[col] = df[col].apply(stringify_spatial)

    return out_df


#dtype='obj' -> 'a
def neo_val_to_pd_val(v):
    import neo4j

    if v is None:
        return v

    try:
        v_mod = v.__module__
    except:
        return v

    #neo4j 3
    if v_mod == 'neotime':
        return str(v)

    #neo4j 4, 5
    if v_mod == 'neo4j.time':
        if v.__class__ == neo4j.time.DateTime:
            return v.to_native()  # datetime.datetime
        elif v.__class__ == neo4j.time.Date:
            return datetime.combine(v.to_native(), t0)  # datatime.datatime
        elif v.__class__ == neo4j.time.Time:
            return pd.to_timedelta(v.iso_format())  # timedelta
        elif v.__class__ == neo4j.time.Duration:
            #TODO expand out?
            return v.iso_format()  # str
        else:
            return str(v)

    #handle neo4j.spatial.* later

    return v


def stringify_spatial(v):
    import re
    if v is None:
        return None
    try:
        import neo4j
    except (ImportError, ModuleNotFoundError):
        return v
    if isinstance(v, neo4j.spatial.Point):
        str_repr = str(v)
        # Handle both old and new Neo4j driver formats:
        # OLD: "POINT(1.0 2.0 3.0)"
        # NEW: "WGS84Point(1.0, 2.0, 3.0)" or "CartesianPoint(1.0, 2.0)" or "Point(1.0, 2.0, 3.0)"

        # If already in old POINT(...) format, return as-is
        if str_repr.startswith('POINT('):
            return str_repr

        # Convert new format to old format
        # Extract coordinates from "TypeName(x, y, z)" -> "POINT(x y z)"
        match = re.match(r'[A-Za-z0-9]*Point\((.*)\)', str_repr)
        if match:
            coords_str = match.group(1)
            # Replace commas with spaces: "1.0, 2.0, 3.0" -> "1.0 2.0 3.0"
            coords_normalized = coords_str.replace(', ', ' ')
            return f'POINT({coords_normalized})'

        # Fallback to original behavior if format doesn't match expected patterns
        return str_repr
    return v


def get_mod(v):
    try:
        return v.__module__
    except:
        return None


# if a col has spatials:
#   - all: flatten into new primitive cols
#   - some: stringify
def flatten_spatial(df : pd.DataFrame, col) -> pd.DataFrame:

    #4.x
    any_spatial4 = (df[col].apply(get_mod) == 'neo4j.spatial').any()

    #5.x
    any_spatial5 = (df[col].apply(get_mod) == 'neo4j._spatial').any()
    if not any_spatial4 and not any_spatial5:
        return df

    with_vals : pd.Series = df[col].dropna()
    if len(with_vals) == 0:
        return df

    out_df : pd.DataFrame = df.copy(deep=False)

    t0 = with_vals.iloc[0]
    try:
        all_t0 = (with_vals.apply(lambda s: s.__class__) == t0.__class__).all()
    except:
        all_t0 = False

    if all_t0:
        out_df = flatten_spatial_col(df, col)
    else:
        out_df[col] = df[col].apply(stringify_spatial)

    return out_df


def neo_df_to_pd_df(df: pd.DataFrame) -> pd.DataFrame:
    out_df : pd.DataFrame = df.copy(deep=False)
    for col in df.columns:
        if df[col].dtype.name == 'object':
            out_df[col] = df[col].apply(neo_val_to_pd_val)
            out_df = flatten_spatial(out_df, col)
    return out_df


class BoltSupportModuleNotFound(Exception):
    def __init__(self):
        super(BoltSupportModuleNotFound, self).__init__(
            "The neo4j module was not found but is required for pygraphistry bolt support. Try running `!pip install --user graphistry[bolt]`."
        )
