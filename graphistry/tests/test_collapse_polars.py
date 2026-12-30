import pandas as pd
import pytest

import graphistry

pl = pytest.importorskip("polars")

EDGES = pd.DataFrame({"s": ["a", "b", "c"], "d": ["b", "c", "d"]})
NODES = pd.DataFrame({"id": ["a", "b", "c", "d"], "kind": ["x", "x", "y", "y"]})


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("unwrap", [False, True])
def test_collapse_polars_matches_pandas(lazy: bool, unwrap: bool) -> None:
    def frame(df: pd.DataFrame):
        out = pl.from_pandas(df)
        return out.lazy() if lazy else out

    expected = graphistry.edges(EDGES, "s", "d").nodes(NODES, "id").collapse(
        node="a", attribute="x", column="kind", unwrap=unwrap)
    g = graphistry.edges(frame(EDGES), "s", "d").nodes(frame(NODES), "id")
    out = g.collapse(node="a", attribute="x", column="kind", unwrap=unwrap)

    assert isinstance(out._nodes, pl.DataFrame)
    assert isinstance(out._edges, pl.DataFrame)
    assert (out._node, out._source, out._destination) == (
        expected._node, expected._source, expected._destination)
    for got, want in ((out._nodes, expected._nodes), (out._edges, expected._edges)):
        assert got.columns == list(want.columns)
        pd.testing.assert_frame_equal(got.to_pandas(), want.reset_index(drop=True), check_dtype=False)
