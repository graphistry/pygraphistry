"""PyGraphistry: A visual graph analytics library for big graphs."""

from graphistry.pygraphistry import (  # noqa: E402, F401
    client_protocol_hostname,
    protocol,
    server,
    api_version,
    register,
    sso_get_token,
    privacy,
    otel,
    login,
    refresh,
    api_token,
    verify_token,
    store_token_creds_in_memory,
    name,
    description,
    bind,
    from_dataset_id,
    client,
    set_client_for,
    style,
    addStyle,
    edges,
    nodes,
    graph,
    settings,
    collections,
    encode_point_color,
    encode_point_size,
    encode_edge_size,
    encode_edge_weight,
    encode_point_opacity,
    encode_edge_opacity,
    encode_point_label,
    encode_edge_label,
    encode_point_title,
    encode_edge_title,
    encode_point_icon,
    encode_edge_color,
    encode_edge_icon,
    encode_point_badge,
    encode_edge_badge,
    apply_encodings,
    hypergraph,
    bolt,
    cypher,
    tigergraph,
    configure_spanner,
    spanner_from_client,
    spanner_gql,
    spanner_gql_to_df,
    configure_kusto,
    kusto_from_client,
    kql,
    kusto_graph,
    gsql,
    gsql_endpoint,
    cosmos,
    neptune,
    gremlin,
    gremlin_client,
    drop_graph,
    layout_settings,
    org_name,
    scene_settings,
    nodexl,
    gexf,
    to_gexf,
    ArrowUploader,
    ArrowFileUploader,
    PyGraphistry,
    GraphistryClient,
    from_igraph,
    from_gexf,
    from_cugraph
)

from graphistry.plugins.cugraph_reuse import cugraph_reuse

from graphistry.collections import (
    collection_set,
    collection_intersection,
    CollectionSet,
    CollectionIntersection,
)

from graphistry.compute import (
    n, e, e_forward, e_reverse, e_undirected,
    let, ref,
    Chain,
    call, CallMethodName,

    is_in, IsIn, is_not_in, IsNotIn,

    duplicated, Duplicated,

    is_month_start, IsMonthStart,
    is_month_end, IsMonthEnd,
    is_quarter_start, IsQuarterStart,
    is_quarter_end, IsQuarterEnd,
    is_year_start, IsYearStart,
    is_year_end, IsYearEnd,
    is_leap_year, IsLeapYear,

    gt, GT,
    lt, LT,
    ge, GE,
    le, LE,
    eq, EQ,
    ne, NE,
    between, Between,
    isna, IsNA,
    notna, NotNA,

    col, compare,

    contains, Contains,
    startswith, Startswith,
    endswith, Endswith,
    match, Match,
    fullmatch, Fullmatch,
    isnumeric, IsNumeric,
    isalpha, IsAlpha,
    isdigit, IsDigit,
    islower, IsLower,
    isupper, IsUpper,
    isspace, IsSpace,
    isalnum, IsAlnum,
    isdecimal, IsDecimal,
    istitle, IsTitle,
    isnull, IsNull,
    notnull, NotNull,
)

from graphistry.Engine import Engine
from graphistry.plugins.backends import available_backends as backends

from graphistry.schema import (
    EdgeTopology,
    EdgeType,
    GraphSchema,
    NodeType,
)

from graphistry.privacy import (
    Mode, Privacy
)

from . import compute as compute  # noqa: F401
from . import pygraphistry as pygraphistry  # noqa: F401
from . import render as render  # noqa: F401
from . import arrow_uploader as arrow_uploader  # noqa: F401
from . import viz_settings as viz_settings  # noqa: F401

from ._version import get_versions

__version__ = get_versions()["version"]
del get_versions

from graphistry.kepler import (  # noqa: E402,F401
    KeplerConfig,
    KeplerDataset,
    KeplerEncoding,
    KeplerLayer,
    KeplerOptions,
)
