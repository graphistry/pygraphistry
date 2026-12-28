import pandas as pd
import pytest

import graphistry

pl = pytest.importorskip("polars")


@pytest.mark.parametrize("as_values", [list, set, tuple, pd.Series, pd.Index, pl.Series])
def test_drop_nodes_polars(as_values):
    nodes = pl.DataFrame({"id": ["a", "b", "c", None]})
    edges = pl.DataFrame({"s": ["a", "b", "c", None], "d": ["b", "c", "c", "c"]})

    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d").drop_nodes(as_values(["a"]))

    assert g._nodes["id"].to_list() == ["b", "c", None]
    assert g._edges.rows() == [("b", "c"), ("c", "c"), (None, "c")]


def test_drop_nodes_polars_edges_only_and_dictionary():
    g = graphistry.edges(pl.DataFrame({"s": [1, 2], "d": [2, 3]}), "s", "d")

    assert g.drop_nodes([1])._edges.rows() == [(2, 3)]
    with pytest.raises(ValueError, match="dictionary"):
        g.drop_nodes({"id": [1]})

