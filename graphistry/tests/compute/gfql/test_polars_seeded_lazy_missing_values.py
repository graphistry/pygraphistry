"""NaN is missing: it never passes a comparison in a seeded one-hop query, and comes back as null."""
import pytest

import graphistry
from graphistry.compute.gfql.index import index_trace

pl = pytest.importorskip("polars")

NAN = float("nan")
DTYPES = {"Float32": pl.Float32, "Float64": pl.Float64}
NODES = {"id": [0, 1, 2, 3], "score": [1.0, NAN, 5.0, None]}
EDGES = {"src": [0, 0, 0], "dst": [1, 2, 3], "w": [1.0, NAN, 2.0], "rel": ["F"] * 3}
SEEDED = "MATCH (a {id: 0})-[e {rel: 'F'}]->(b) "
CASES = {
    "node_greater": (SEEDED + "WHERE b.score > 0 RETURN b.id AS i ORDER BY i", [(2,)]),
    "node_different": (SEEDED + "WHERE b.score <> 5 RETURN b.id AS i ORDER BY i", []),
    "edge_greater": (SEEDED + "WHERE e.w > 0 RETURN b.id AS i ORDER BY i", [(1,), (3,)]),
    "returned": (SEEDED + "RETURN b.id AS i, b.score AS v ORDER BY i, v", [(1, None), (2, 5.0), (3, None)]),
}


@pytest.mark.route_engaged("cypher-fast")
@pytest.mark.parametrize("dtype", sorted(DTYPES))
@pytest.mark.parametrize("case", sorted(CASES))
def test_nan_is_missing_in_a_seeded_lazy_hop(case, dtype):
    nodes = pl.DataFrame(NODES).with_columns(pl.col("score").cast(DTYPES[dtype]))
    edges = pl.DataFrame(EDGES).with_columns(pl.col("w").cast(DTYPES[dtype]))
    query, want = CASES[case]
    with index_trace() as trace:
        out = graphistry.nodes(nodes.lazy(), "id").edges(edges.lazy(), "src", "dst").gfql(query, engine="polars")._nodes
    assert out.lazy().collect().rows() == want
    assert any(step.get("seam") == "seeded_typed_hop" and step.get("served") for step in map(dict, trace))
