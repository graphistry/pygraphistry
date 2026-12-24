"""Counting nodes per group reads NaN as missing, like every other GFQL path."""
import pytest

import graphistry
from graphistry.compute.gfql.index import index_trace

pl = pytest.importorskip("polars")

NAN = float("nan")
NODES = {"id": [1, 2, 3, 4, 5], "v": [NAN, None, 1.0, 1.0, -1.0], "k": ["p", "p", "p", "q", "q"]}
CASES = {
    "group_key": ("MATCH (n) RETURN n.v AS v, count(n) AS c ORDER BY c DESC, v", [(1.0, 2), (None, 2), (-1.0, 1)]),
    "counted_value": ("MATCH (n) RETURN n.k AS k, count(n.v) AS c ORDER BY k", [("p", 1), ("q", 2)]),
    "filter": ("MATCH (n) WHERE n.v > 0 RETURN n.k AS k, count(n) AS c ORDER BY k", [("p", 1), ("q", 1)]),
}


@pytest.mark.route_engaged("polars-single-node", "cypher-fast")
@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
@pytest.mark.parametrize("case", sorted(CASES))
def test_nan_counts_as_missing(case, lazy):
    nodes, edges = pl.DataFrame(NODES), pl.DataFrame({"s": [1], "d": [2]})
    if lazy:
        nodes, edges = nodes.lazy(), edges.lazy()
    query, want = CASES[case]
    with index_trace() as trace:
        out = graphistry.nodes(nodes, "id").edges(edges, "s", "d").gfql(query, engine="polars")._nodes
    assert out.lazy().collect().rows() == want
    assert any(step.get("seam") == "single_node_grouped_aggregate" and step.get("served") for step in map(dict, trace))


@pytest.mark.route_engaged("polars-single-node", "cypher-fast")
@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
@pytest.mark.parametrize("case", sorted(CASES))
def test_nan_in_a_float32_column_counts_as_missing(case, lazy):
    nodes = pl.DataFrame(NODES, schema={"id": pl.Int64, "v": pl.Float32, "k": pl.String})
    edges = pl.DataFrame({"s": [1], "d": [2]})
    if lazy:
        nodes, edges = nodes.lazy(), edges.lazy()
    query, want = CASES[case]
    with index_trace() as trace:
        out = graphistry.nodes(nodes, "id").edges(edges, "s", "d").gfql(query, engine="polars")._nodes
    assert out.lazy().collect().rows() == want
    assert any(step.get("seam") == "single_node_grouped_aggregate" and step.get("served") for step in map(dict, trace))
