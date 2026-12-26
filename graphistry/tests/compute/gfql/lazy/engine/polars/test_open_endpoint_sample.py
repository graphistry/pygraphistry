"""The early, sampled decision of the one-open-endpoint lane: the same rows whichever way it decides."""
import pytest

pl = pytest.importorskip("polars")
pd = pytest.importorskip("pandas")
graphistry = pytest.importorskip("graphistry")

from graphistry.compute import e_forward, n  # noqa: E402
from graphistry.compute.gfql.lazy.engine.polars.chain_specializations import hotpaths  # noqa: E402

EDGES = 4 * hotpaths.OPEN_ENDPOINT_SAMPLE_ROWS + 3  # just large enough to be sampled: every 5th row is read


def _frames(every):
    """Edge i starts at the seed, node 0, when i % every == 0. Ids 100 to 102 are no nodes."""
    nodes = pd.DataFrame({"id": range(100), "seed": [1] + [0] * 99})
    src = [0 if i % every == 0 else 1 + i % 99 for i in range(EDGES)]
    edges = pd.DataFrame({"s": src, "d": [i % 103 for i in range(EDGES)], "w": range(EDGES)})
    return nodes, edges


@pytest.mark.route_engaged("polars-plain", "polars-open-endpoint")
@pytest.mark.parametrize("every, wide", [(2, True), (7, True), (41, False), (1001, False)])
def test_same_rows_either_way(every, wide, monkeypatch):
    nodes, edges = _frames(every)
    said, original = [], hotpaths._sample_is_crowded

    def spy(*args):
        said.append(original(*args))
        return said[-1]

    monkeypatch.setattr(hotpaths, "_sample_is_crowded", spy)
    ops = [n({"seed": 1}), e_forward(), n()]
    graph = graphistry.nodes(pl.from_pandas(nodes), "id").edges(pl.from_pandas(edges), "s", "d")
    got = graph.gfql(ops, engine="polars")
    assert said == [wide]
    want = graphistry.nodes(nodes, "id").edges(edges, "s", "d").gfql(ops, engine="pandas")
    assert sorted(got._edges["w"].to_list()) == sorted(want._edges["w"].tolist())
    assert sorted(got._nodes["id"].to_list()) == sorted(want._nodes["id"].tolist())


def test_a_small_table_is_not_sampled():
    size = 4 * hotpaths.OPEN_ENDPOINT_SAMPLE_ROWS
    for rows, wide in ((size - 1, False), (size, True)):
        assert hotpaths._sample_is_crowded(pl.zeros(rows, pl.Int64, eager=True), pl.Series([0])) is wide
