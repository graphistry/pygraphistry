"""A null endpoint does not match a null node id in a grouped count, with or without a relationship name."""
import pandas as pd
import pytest

import graphistry

NODES = pd.DataFrame({"id": [1.0, 2.0, 3.0, None], "kind": ["p", "p", "q", "q"], "age": [10, 20, 30, 40]})
EDGES = pd.DataFrame({"s": [1.0, None, 2.0, 3.0, 1.0], "d": [2.0, 3.0, None, 1.0, 3.0]})
CASES = {
    "source": ("a.id AS k, count(*) AS n", [(1, 2), (3, 1)]),
    "destination": ("b.id AS k, count(a) AS n", [(1, 1), (2, 1), (3, 1)]),
    "property": ("b.kind AS k, sum(b.age) AS n", [("p", 30), ("q", 30)]),
}


@pytest.mark.parametrize("engine", ["pandas", "cudf", "polars"])
@pytest.mark.parametrize("name", ["", "e"], ids=["unnamed", "named"])
@pytest.mark.parametrize("case", sorted(CASES))
def test_null_endpoints_do_not_match_a_null_node_id(case, name, engine):
    nodes, edges = NODES, EDGES
    if engine != "pandas":
        frames = pytest.importorskip(engine)
        nodes, edges = frames.from_pandas(nodes), frames.from_pandas(edges)
    returns, want = CASES[case]
    out = graphistry.nodes(nodes, "id").edges(edges, "s", "d").gfql(
        f"MATCH (a)-[{name}]->(b) RETURN {returns} ORDER BY k", engine=engine)._nodes
    out = out if isinstance(out, pd.DataFrame) else out.to_pandas()
    assert [tuple(row) for row in out.itertuples(index=False, name=None)] == want
