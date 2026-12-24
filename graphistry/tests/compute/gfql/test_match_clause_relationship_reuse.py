"""One relationship may fill two roles when the roles sit in different ``MATCH`` clauses, but not within one."""
import pandas as pd
import pytest

import graphistry

NODES = pd.DataFrame({"id": [1, 2, 3]})
EDGES = pd.DataFrame({"src": [1, 1, 2], "dst": [1, 2, 3]})  # 1 -> 1 is a loop; 3 has one incoming edge
CASES = {
    "two_hop_count_separate": ("MATCH (a)-[]->(b) MATCH (b)-[]->(c) RETURN count(*) AS n", [(3,)]),
    "two_hop_count_together": ("MATCH (a)-[]->(b)-[]->(c) RETURN count(*) AS n", [(2,)]),
    "converging_separate": (
        "MATCH (a)-[e1]->(x) MATCH (b)-[e2]->(x) WHERE a.id IN [2] RETURN DISTINCT x.id AS n ORDER BY n", [(3,)]),
    "converging_together": (
        "MATCH (a)-[e1]->(x)<-[e2]-(b) WHERE a.id IN [2] RETURN DISTINCT x.id AS n ORDER BY n", []),
}


@pytest.mark.parametrize("engine", ["pandas", "cudf", "polars"])
@pytest.mark.parametrize("case", sorted(CASES))
def test_a_relationship_may_repeat_only_across_match_clauses(case, engine):
    nodes, edges = NODES, EDGES
    if engine != "pandas":
        frames = pytest.importorskip(engine)
        nodes, edges = frames.from_pandas(nodes), frames.from_pandas(edges)
    query, want = CASES[case]
    out = graphistry.nodes(nodes, "id").edges(edges, "src", "dst").gfql(query, engine=engine)._nodes
    out = out if isinstance(out, pd.DataFrame) else out.to_pandas()
    assert [tuple(row) for row in out.itertuples(index=False, name=None)] == want
