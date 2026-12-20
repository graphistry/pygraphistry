"""create_index on LazyFrame inputs fails early with an actionable error (#2785)."""
import pytest

pl = pytest.importorskip("polars")

import graphistry
from graphistry.compute.gfql.index import (
    EDGE_IN_ADJ, EDGE_OUT_ADJ, EDGE_PROP, NODE_ID, NODE_PROP,
    GfqlIndexNotImplementedError, create_index, get_registry,
)

_NODES = pl.DataFrame({"id": [1, 2, 3], "v": ["red", "blue", "red"]})
_EDGES = pl.DataFrame({"s": [1, 2], "d": [2, 3], "v": ["red", "blue"]})


def _graph(lazy_nodes: bool, lazy_edges: bool):
    n = _NODES.lazy() if lazy_nodes else _NODES
    e = _EDGES.lazy() if lazy_edges else _EDGES
    return graphistry.nodes(n, "id").edges(e, "s", "d")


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
    assert get_registry(g) is not None


@pytest.mark.parametrize("kind,column", [(NODE_PROP, "v"), (EDGE_PROP, "v")])
def test_eager_controls_build(kind, column):
    g = create_index(_graph(False, False), kind, column=column, engine="polars")
    assert get_registry(g) is not None


def test_missing_column_still_value_error_eager():
    with pytest.raises(ValueError, match="not found"):
        create_index(_graph(False, False), NODE_PROP, column="nope", engine="polars")


def test_unbound_nodes_over_lazy_edges_rejected():
    g = graphistry.edges(_EDGES.lazy(), "s", "d")
    with pytest.raises(GfqlIndexNotImplementedError, match="LazyFrame.*collect"):
        create_index(g, NODE_ID, engine="polars")


def test_node_props_helper_does_not_silently_skip_lazy_nodes():
    with pytest.raises(GfqlIndexNotImplementedError, match="LazyFrame.*collect"):
        _graph(True, False).gfql_index_node_props(["v"], engine="polars")


def test_index_all_rejects_lazy_edges():
    with pytest.raises(GfqlIndexNotImplementedError, match="LazyFrame.*collect"):
        _graph(True, True).gfql_index_all(engine="polars")


def test_index_all_rejects_lazy_nodes():
    with pytest.raises(GfqlIndexNotImplementedError, match="LazyFrame.*collect"):
        _graph(True, False).gfql_index_all(engine="polars")
