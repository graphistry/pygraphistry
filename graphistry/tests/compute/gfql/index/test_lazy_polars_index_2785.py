"""create_index on LazyFrame inputs fails early with an actionable error (#2785)."""
import pandas as pd
import pytest

pl = pytest.importorskip("polars")

import graphistry
from graphistry.Engine import Engine
from graphistry.compute.gfql.index import (
    EDGE_IN_ADJ, EDGE_OUT_ADJ, EDGE_PROP, NODE_ID, NODE_PROP,
    GfqlIndexNotImplementedError, create_index, get_registry,
)
from graphistry.compute.gfql.index.property_lookup import property_candidate_positions_from_registry

_NODES = pl.DataFrame({"id": [1, 2, 3], "v": ["red", "blue", "red"]})
_EDGES = pl.DataFrame({"s": [1, 2], "d": [2, 3], "v": ["red", "blue"]})


def _graph(lazy_nodes: bool, lazy_edges: bool):
    n = _NODES.lazy() if lazy_nodes else _NODES
    e = _EDGES.lazy() if lazy_edges else _EDGES
    return graphistry.nodes(n, "id").edges(e, "s", "d")


def _assert_red_rows(g, kind):
    """The property index exists and resolves v == "red" to the expected rows."""
    role, frame, key, expected = (
        ("nodes", g._nodes, "id", [1, 3]) if kind == NODE_PROP else ("edges", g._edges, "s", [1])
    )
    registry = get_registry(g)
    assert "v" in registry.property_indexes(role)
    # "force" skips the cost gate, which would prefer a scan on a tiny frame
    rows = property_candidate_positions_from_registry(
        registry, role, frame, {"v": "red"}, Engine.POLARS, "force"
    )
    assert rows is not None
    assert [frame[key].to_list()[int(i)] for i in rows] == expected


@pytest.mark.parametrize("kind,column", [(NODE_PROP, "v"), (EDGE_PROP, "v")])
@pytest.mark.parametrize("engine", ["polars", "auto"])
def test_lazy_property_index_rejected(kind, column, engine):
    g = _graph(True, True)
    if engine == "auto":
        # auto routing downgrades lazy frames to pandas and builds the index
        out = create_index(g, kind, column=column, engine=engine)
        assert not get_registry(out).is_empty()
        return
    with pytest.raises(GfqlIndexNotImplementedError, match="LazyFrame.*collect"):
        create_index(g, kind, column=column, engine=engine)


@pytest.mark.parametrize("kind", [EDGE_OUT_ADJ, EDGE_IN_ADJ])
def test_lazy_edges_adjacency_rejected(kind):
    with pytest.raises(GfqlIndexNotImplementedError, match="LazyFrame.*collect"):
        create_index(_graph(True, True), kind, engine="polars")


def test_lazy_nodes_node_id_rejected():
    with pytest.raises(GfqlIndexNotImplementedError, match="LazyFrame.*collect"):
        create_index(_graph(True, True), NODE_ID, engine="polars")


def test_lazy_only_indexed_frame_matters():
    # lazy edges do not block a node property index over eager nodes
    g = create_index(_graph(False, True), NODE_PROP, column="v", engine="polars")
    _assert_red_rows(g, NODE_PROP)


@pytest.mark.parametrize("kind,column", [(NODE_PROP, "v"), (EDGE_PROP, "v")])
def test_eager_controls_build(kind, column):
    g = create_index(_graph(False, False), kind, column=column, engine="polars")
    _assert_red_rows(g, kind)


def test_missing_column_still_value_error_eager():
    with pytest.raises(ValueError, match="not found"):
        create_index(_graph(False, False), NODE_PROP, column="nope", engine="polars")


def test_unbound_nodes_over_lazy_edges_rejected():
    g = graphistry.edges(_EDGES.lazy(), "s", "d")
    with pytest.raises(GfqlIndexNotImplementedError, match="LazyFrame.*collect"):
        create_index(g, NODE_ID, engine="polars")


@pytest.mark.parametrize("engine", ["polars", "polars-gpu"])
def test_node_props_helper_does_not_silently_skip_lazy_nodes(engine):
    with pytest.raises(GfqlIndexNotImplementedError, match="LazyFrame.*collect"):
        _graph(True, False).gfql_index_node_props(["v"], engine=engine)


@pytest.mark.parametrize("engine", ["polars", "polars-gpu"])
@pytest.mark.parametrize("lazy_nodes,lazy_edges", [(True, True), (True, False), (False, True)])
def test_index_all_rejects_lazy_frames(lazy_nodes, lazy_edges, engine):
    with pytest.raises(GfqlIndexNotImplementedError, match="LazyFrame.*collect"):
        _graph(lazy_nodes, lazy_edges).gfql_index_all(engine=engine)


@pytest.mark.parametrize("engine", ["polars", "polars-gpu"])
def test_lazy_index_rejected_before_schema_resolution(engine):
    g = _graph(True, False).nodes(_NODES.lazy().select("missing"), "id")
    with pytest.raises(GfqlIndexNotImplementedError, match="LazyFrame"):
        create_index(g, NODE_ID, engine=engine)


@pytest.mark.parametrize("engine", ["pandas", "polars", "auto"])
def test_node_props_accepts_index_as_column_sequence(engine):
    g = _graph(False, False)
    assert g.gfql_index_node_props(pd.Index([]), engine=engine) is g
    out = g.gfql_index_node_props(pd.Index(["v"]), engine=engine)
    assert "v" in get_registry(out).property_indexes("nodes")
