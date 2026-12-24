"""NaN is missing on the eager Polars point-lookup and typed one-hop routes: a returned NaN comes back as null."""
import pytest

import graphistry
from graphistry.compute.gfql.index import index_trace

pl = pytest.importorskip("polars")

NAN = float("nan")
NODES = {"id": [0, 1, 2], "v": [1.0, NAN, None]}
EDGES = {"s": [0, 0], "d": [1, 2], "type": ["T", "T"]}
CASES = {
    "node_lookup": ("MATCH (p {id: 1}) RETURN p.v AS v", "seeded_node_lookup", [(None,)]),
    "typed_hop": ("MATCH (a {id: 0})-[:T]->(p) RETURN p.v AS v", "seeded_typed_hop", [(None,), (None,)]),
    "typed_hop_whole_row": ("MATCH (a {id: 0})-[:T]->(p {id: 1}) RETURN p", "seeded_typed_hop", [(1, None)]),
    "typed_hop_order_by_value": ("MATCH (a {id: 0})-[:T]->(p) RETURN p.v AS v ORDER BY v", "seeded_typed_hop", [(None,), (None,)]),
    "typed_hop_distinct": ("MATCH (a {id: 0})-[:T]->(p) RETURN DISTINCT p.v AS v", "seeded_typed_hop", [(None,)]),
}


def _graph(dtype):
    nodes = pl.DataFrame(NODES).with_columns(pl.col("v").cast(dtype))
    return graphistry.nodes(nodes, "id").edges(pl.DataFrame(EDGES), "s", "d")


@pytest.mark.route_engaged("cypher-fast")
@pytest.mark.parametrize("dtype", [pl.Float32, pl.Float64], ids=["Float32", "Float64"])
@pytest.mark.parametrize("case", sorted(CASES))
def test_a_returned_nan_is_null_on_the_eager_point_routes(case, dtype):
    query, seam, want = CASES[case]
    with index_trace() as trace:
        out = _graph(dtype).gfql(query, engine="polars")._nodes
    assert out.rows() == want
    assert any(step.get("seam") == seam and step.get("served") for step in map(dict, trace))


@pytest.mark.parametrize("case", sorted(CASES))
def test_the_eager_point_routes_match_the_general_path(case, monkeypatch):
    query, _, _ = CASES[case]
    served = _graph(pl.Float64).gfql(query, engine="polars")._nodes.rows()
    monkeypatch.setenv("GFQL_ROUTES_OFF", "cypher-fast")
    assert served == _graph(pl.Float64).gfql(query, engine="polars")._nodes.rows()


def test_a_frame_without_nan_is_returned_without_a_copy():
    from graphistry.compute.gfql.lazy.engine.polars.nan_clean import _pl_nan_to_null

    rows = pl.DataFrame({"id": [1], "v": [1.0]})
    assert _pl_nan_to_null(rows) is rows
