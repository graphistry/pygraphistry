"""Issue #3461: a seeded one-hop RETURN keeps parallel-edge bag multiplicity."""
import pandas as pd
import pytest

import graphistry


def _graph(engine):
    nodes = pd.DataFrame({"id": [1, 2], "name": ["Ann", "Bob"]})
    edges = pd.DataFrame({"s": [1, 1], "d": [2, 2]})
    if engine == "polars":
        pl = pytest.importorskip("polars")
        nodes, edges = pl.from_pandas(nodes), pl.from_pandas(edges)
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_seeded_one_hop_parallel_edges_return_each_destination_again(engine):
    out = _graph(engine).gfql(
        "MATCH (a {name: 'Ann'})-[e]->(b) RETURN b.id", engine=engine
    )._nodes
    if engine == "polars":
        values = out.get_column("b.id").to_list()
    else:
        values = out["b.id"].tolist()
    assert values == [2, 2]
