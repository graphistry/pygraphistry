"""Reachable index guards raise explicit errors, also under ``python -O`` (#2527)."""
import pandas as pd
import pytest

import graphistry
from graphistry.Engine import Engine
from graphistry.compute.ast import rows
from graphistry.compute.gfql.index.property_keys import (
    bool_property_keys, categorical_property_keys, float_property_keys, string_property_keys, timestamp_property_keys,
)

EDGES = pd.DataFrame({"s": [1, 2], "d": [2, 3]})


def _indexed_edges(engine):
    edges = pytest.importorskip("polars").from_pandas(EDGES) if engine == "polars" else EDGES
    return graphistry.edges(edges, "s", "d").gfql_index_edges(engine=engine)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_show_indexes_fresh_adjacency_is_usable(engine):
    report = _indexed_edges(engine).show_indexes(engine=engine)
    assert sorted(report["kind"]) == ["edge_in_adj", "edge_out_adj"]
    assert report["valid"].all() and report["usable"].all()


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_show_indexes_reports_adjacency_without_endpoint_bindings(engine):
    g = _indexed_edges(engine).gfql([rows(table="edges")], engine=engine)
    report = g.show_indexes(engine=engine)
    assert sorted(report["kind"]) == ["edge_in_adj", "edge_out_adj"]
    assert not report["valid"].any() and not report["usable"].any()
    assert report["reason"].str.contains("stale").all()


def test_create_node_id_index_without_node_binding_raises():
    with pytest.raises(ValueError, match="no node id binding"):
        graphistry.nodes(pd.DataFrame({"id": [1, 2]})).create_index("node_id")


def test_create_node_id_index_on_edges_only_graph_materializes_nodes():
    report = graphistry.edges(EDGES, "s", "d").create_index("node_id").show_indexes()
    assert list(report["kind"]) == ["node_id"]
    assert report["valid"].all() and report["usable"].all()


@pytest.mark.parametrize("extract", [
    bool_property_keys, categorical_property_keys, float_property_keys, string_property_keys, timestamp_property_keys,
])
def test_polars_property_keys_reject_lazy_frames(extract):
    pl = pytest.importorskip("polars")
    with pytest.raises(TypeError, match="eager polars DataFrame"):
        extract(pl.LazyFrame({"v": [1]}), "v", Engine.POLARS)
