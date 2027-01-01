"""Adding a local index to unchanged frames keeps the upload identity (#3283)."""
import pandas as pd
import pytest

pl = pytest.importorskip("polars")

import graphistry
from graphistry.compute.gfql.index import EDGE_OUT_ADJ, create_index, get_registry

FRAMES = {"pandas": pd.DataFrame, "polars": pl.DataFrame}
IDENTITY = {
    "_dataset_id": "synthetic", "_url": "https://example.test/g",
    "_nodes_file_id": "nodes-file", "_edges_file_id": "edges-file",
}
CLEARED = {name: None for name in IDENTITY}
BUILDERS = {
    "all": lambda g, engine: g.gfql_index_all(engine=engine),
    "edges": lambda g, engine: g.gfql_index_edges(engine=engine),
    "typed_edges": lambda g, engine: g.gfql_index_edges(
        engine=engine, type_column="kind", type_values=["x"]),
    "node_types": lambda g, engine: g.gfql_index_node_types(engine=engine, type_column="label", type_values=["p"]),
    "node_props": lambda g, engine: g.gfql_index_node_props(["label"], engine=engine),
    "col_stats": lambda g, engine: g.gfql_index_col_stats(engine=engine),
}


def _graph(frame, score=(1.0, 2.0, 3.0), weight=(0.5, 1.5)):
    nodes = frame({"id": [1, 2, 3], "label": ["p", "q", "p"], "score": list(score)})
    edges = frame({"s": [1, 2], "d": [2, 3], "kind": ["x", "y"], "weight": list(weight)})
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d").bind(
        dataset_id=IDENTITY["_dataset_id"], url=IDENTITY["_url"],
        nodes_file_id=IDENTITY["_nodes_file_id"], edges_file_id=IDENTITY["_edges_file_id"],
    )


def _identity(g):
    return {name: getattr(g, name) for name in IDENTITY}


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("build", BUILDERS.values(), ids=BUILDERS.keys())
def test_index_on_unchanged_frames_keeps_identity(engine, build):
    g = _graph(FRAMES[engine])
    out = build(g, engine)
    assert out is not g
    assert out._nodes is g._nodes and out._edges is g._edges
    assert _identity(out) == IDENTITY
    assert _identity(g) == IDENTITY
    assert get_registry(out) != get_registry(g)


@pytest.mark.parametrize("nan_side", ["nodes", "edges"])
def test_polars_nan_conversion_still_clears_identity(nan_side):
    nan = float("nan")
    g = (_graph(pl.DataFrame, score=(1.0, nan, 3.0)) if nan_side == "nodes"
         else _graph(pl.DataFrame, weight=(0.5, nan)))
    out = g.gfql_index_all(engine="polars")
    converted = out._nodes["score"] if nan_side == "nodes" else out._edges["weight"]
    assert converted.null_count() == 1
    assert _identity(out) == CLEARED
    assert _identity(g) == IDENTITY


def test_engine_conversion_still_clears_identity():
    g = _graph(pd.DataFrame)
    out = g.gfql_index_all(engine="polars")
    assert isinstance(out._edges, pl.DataFrame)
    assert _identity(out) == CLEARED
    assert _identity(g) == IDENTITY


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_replacing_frames_after_indexing_clears_identity(engine):
    g = _graph(FRAMES[engine])
    out = create_index(g, EDGE_OUT_ADJ, engine=engine)
    assert _identity(out) == IDENTITY
    replaced = out.edges(FRAMES[engine]({"s": [3], "d": [1]}), "s", "d")
    assert _identity(replaced) == CLEARED


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_indexed_query_matches_scan(engine):
    g = _graph(FRAMES[engine])
    query = "MATCH (a)-[r]->(b) WHERE a.id = 1 RETURN a.id AS a, b.id AS b, r.kind AS kind"
    scan = g.gfql(query, engine=engine)._nodes
    indexed = g.gfql_index_all(engine=engine).gfql(query, engine=engine)._nodes
    assert indexed.equals(scan)
    assert len(scan) == 1
