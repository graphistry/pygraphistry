"""A null endpoint does not match a null node id in a two-hop count."""
import pandas as pd
import pytest

import graphistry
from graphistry.tests.compute.gfql.engagement import fast_path_decisions

# non-null edges 1->2, 3->1, 1->3: three two-hop paths. The null id passes every node filter below.
NODES = pd.DataFrame({"id": [1.0, 2.0, 3.0, None], "kind": ["p", "p", "p", "p"], "flag": [1, 1, 1, 1]})
EDGES = pd.DataFrame({"s": [1.0, None, 2.0, 3.0, 1.0], "d": [2.0, 3.0, None, 1.0, 3.0], "type": ["R"] * 5})
QUERIES = {
    "unnamed": "MATCH (a)-[]->(b)-[]->(c) RETURN count(*) AS n",
    "named": "MATCH (a)-[e1]->(b)-[e2]->(c) RETURN count(*) AS n",
    "typed": "MATCH (a)-[:R]->(b)-[:R]->(c) RETURN count(*) AS n",
    "typed_first_leg": "MATCH (a)-[:R]->(b)-[]->(c) RETURN count(*) AS n",
    "same_node_filters": "MATCH (a {kind: 'p'})-[]->(b {kind: 'p'})-[]->(c {kind: 'p'}) RETURN count(*) AS n",
    "different_node_filters": "MATCH (a {kind: 'p'})-[]->(b)-[]->(c {flag: 1}) RETURN count(*) AS n",
}


def _graph(engine, ids):
    nodes, edges = NODES, EDGES
    if ids == "nullable_int":
        nodes = nodes.astype({"id": "Int64"})
        edges = edges.astype({"s": "Int64", "d": "Int64"})
    if engine != "pandas":
        frames = pytest.importorskip(engine)
        nodes, edges = frames.from_pandas(nodes), frames.from_pandas(edges)
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


@pytest.mark.parametrize("ids", ["float", "nullable_int"])
@pytest.mark.parametrize("engine", ["pandas", "cudf", "polars"])
@pytest.mark.parametrize("name", sorted(QUERIES))
def test_two_hop_counts_skip_null_endpoints(name, engine, ids):
    out = _graph(engine, ids).gfql(QUERIES[name], engine=engine)._nodes
    out = out if isinstance(out, pd.DataFrame) else out.to_pandas()
    assert out["n"].tolist() == [3]


@pytest.mark.route_engaged("cypher-fast")
def test_the_two_hop_count_route_answers_these():
    decisions = fast_path_decisions(_graph("pandas", "float"), QUERIES["unnamed"], engine="pandas")
    assert decisions.get("two_hop_count") is True
