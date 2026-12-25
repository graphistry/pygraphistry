"""Small eager inputs skip the streaming engine on the shared-count route; answers do not change."""
import pytest

import graphistry
from graphistry.compute.gfql.polars_compat import named_collect_engines_supported_here
from graphistry.compute.gfql.lazy.engine.polars.chain_specializations import seeded_converging

pl = pytest.importorskip("polars")

QUERY = (
    "MATCH (p1)-[e1 {t: 'T'}]->(u)<-[e2 {t: 'T'}]-(p2) WHERE p1.id IN [1, 2] "
    "RETURN u.id AS key, count(p2) AS n ORDER BY n DESC, key"
)


def _graph(lazy=False):
    nodes = pl.DataFrame({"id": [1, 2, 3, 4, 5]})
    edges = pl.DataFrame({"s": [1, 2, 3, 4, 1], "d": [5, 5, 5, 5, 4], "t": ["T"] * 5})
    if lazy:
        nodes, edges = nodes.lazy(), edges.lazy()
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


def _run(monkeypatch, g):
    engines = []
    original = pl.LazyFrame.collect

    def spy(frame, *args, **kwargs):
        engines.append(kwargs.get("engine"))
        return original(frame, *args, **kwargs)

    monkeypatch.setattr(pl.LazyFrame, "collect", spy)
    out = g.gfql(QUERY, engine="polars")._nodes
    monkeypatch.undo()
    return out.rows(), engines


@pytest.mark.route_engaged("cypher-fast")
def test_small_eager_inputs_do_not_start_the_streaming_engine(monkeypatch):
    rows, engines = _run(monkeypatch, _graph())
    assert rows == [(5, 6)]
    assert engines and "streaming" not in engines


@pytest.mark.parametrize("lazy, limit", [(False, 0), (True, 100_000)], ids=["large_eager", "lazy"])
@pytest.mark.route_engaged("cypher-fast")
def test_other_inputs_stream_as_before_with_the_same_answer(monkeypatch, lazy, limit):
    monkeypatch.setattr(seeded_converging, "_SMALL_FRAME_ROWS", limit)
    rows, engines = _run(monkeypatch, _graph(lazy))
    assert rows == [(5, 6)]
    if not lazy:
        assert ("streaming" in engines) == named_collect_engines_supported_here()
