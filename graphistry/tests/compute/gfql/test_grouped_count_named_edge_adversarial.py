"""Named-relationship grouped counts on awkward graphs: the route and the general path must agree."""
import pandas as pd
import pytest

import graphistry
from graphistry.tests.compute.gfql.routes.switch import routes_off

ENGINES = ["pandas", "cudf", "polars"]
KEYED = {
    "source_node": "MATCH (a)-[e]->(b) RETURN a.{id} AS key, count(e) AS n ORDER BY n DESC, key",
    "destination_node": "MATCH (a)-[e]->(b) RETURN b.{id} AS key, count(e) AS n ORDER BY n DESC, key",
    "source_endpoint": "MATCH (a)-[e]->(b) RETURN e.s AS key, count(e) AS n ORDER BY n DESC, key",
    "destination_endpoint": "MATCH (a)-[e]->(b) RETURN e.d AS key, count(e) AS n ORDER BY n DESC, key",
    "counted_node": "MATCH (a)-[e]->(b) RETURN b.{id} AS key, count(a) AS n ORDER BY n DESC, key",
    "source_node_filtered": (
        "MATCH (a)-[e]->(b) WHERE a.kind <> 'zz' RETURN a.{id} AS key, count(e) AS n ORDER BY n DESC, key"),
}


def _frames(case):
    """(nodes, edges, node id column)."""
    nodes = pd.DataFrame({"id": [1, 2, 3], "kind": ["p", "q", "r"]})
    edges = pd.DataFrame({"s": [1, 1, 2, 3, 3], "d": [2, 3, 3, 1, 9]})
    if case == "duplicate_node_ids":
        nodes = pd.DataFrame({"id": [1, 2, 3, 2], "kind": ["p", "q", "r", "q2"]})
    elif case == "null_ids_and_endpoints":
        nodes = pd.DataFrame({"id": [1.0, 2.0, 3.0, None], "kind": ["p", "q", "r", "none"]})
        edges = pd.DataFrame({"s": [1.0, None, 2.0, 3.0, 1.0], "d": [2.0, 3.0, None, 1.0, 3.0]})
    elif case == "id_column_has_another_name":
        nodes = nodes.rename(columns={"id": "node_id"})
    elif case == "endpoint_dtype_differs":
        edges = edges.astype({"s": "int32", "d": "int32"})
    elif case == "edge_columns_named_like_outputs":
        edges = edges.assign(n=7, key=8, id=9)
    elif case == "categorical_ids":
        ids = pd.CategoricalDtype(["a", "b", "c", "z"])
        nodes = pd.DataFrame({"id": pd.Series(["a", "b", "c"], dtype=ids), "kind": ["p", "q", "r"]})
        edges = pd.DataFrame({"s": pd.Series(["a", "a", "b", "c", "c"], dtype=ids),
                              "d": pd.Series(["b", "c", "c", "a", "z"], dtype=ids)})
    node_id = "node_id" if "node_id" in nodes.columns else "id"
    return nodes, edges, node_id


CASES = ["plain", "duplicate_node_ids", "null_ids_and_endpoints", "id_column_has_another_name",
         "endpoint_dtype_differs", "edge_columns_named_like_outputs", "categorical_ids"]


def _to_engine(frame, engine):
    if engine == "polars":
        return pytest.importorskip("polars").from_pandas(frame)
    if engine == "cudf":
        return pytest.importorskip("cudf").from_pandas(frame)
    return frame


def _rows(g, query, engine):
    out = g.gfql(query, engine=engine)._nodes
    if engine == "polars":
        pl = pytest.importorskip("polars")
        out = (out.collect() if isinstance(out, pl.LazyFrame) else out).to_pandas()
    elif engine == "cudf":
        out = out.to_pandas()
    return [tuple(None if pd.isna(v) else str(v) for v in row) for row in out.itertuples(index=False, name=None)]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("shape", sorted(KEYED))
@pytest.mark.parametrize("case", CASES)
def test_named_edge_counts_agree_with_the_general_path(case, shape, engine):
    nodes, edges, node_id = _frames(case)
    g = graphistry.nodes(_to_engine(nodes, engine), node_id).edges(_to_engine(edges, engine), "s", "d")
    query = KEYED[shape].format(id=node_id)
    with routes_off(["cypher-fast"]):
        general = _rows(g, query, engine)
    assert _rows(g, query, engine) == general


@pytest.mark.route_engaged("cypher-fast")
@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
def test_named_has_label_edge_with_colliding_destination_ids(lazy):
    pl = pytest.importorskip("polars")
    nodes = pl.DataFrame({
        "id": [600, 400, 400], "label__Post": [True, False, False], "label__Tag": [False, True, False],
        "label__Forum": [False, False, True], "title": [None, "tag", "forum"]})
    edges = pl.DataFrame({"src": [600], "dst": [400], "type": ["HAS_TAG"]})
    if lazy:
        nodes, edges = nodes.lazy(), edges.lazy()
    g = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    query = ("MATCH (post:Post {id: 600})-[h:HAS_TAG]->(tag) "
             "RETURN tag.title AS title, count(post) AS c ORDER BY title")
    out = g.gfql(query, engine="polars")._nodes
    out = out.collect() if isinstance(out, pl.LazyFrame) else out
    assert out.rows() == [("tag", 1)]
