"""A Polars scan fallback must not rebuild the same temporary indexes."""

import pytest

import graphistry
from graphistry.tests.gpu_lanes import POLARS_GPU_LANE
from graphistry.compute.gfql.index import build, index_trace, with_index_policy


@pytest.fixture(params=[False, pytest.param(True, marks=pytest.mark.route_engaged("index-hop"))])
def check_decision(request):
    return request.param


@pytest.mark.parametrize("engine", [
    "polars", pytest.param("polars-gpu", marks=pytest.mark.skipif(not POLARS_GPU_LANE, reason="GPU lane")),
])
@pytest.mark.parametrize("direction", ["forward", "reverse", "undirected"])
@pytest.mark.parametrize("resident", [False, True])
def test_one_auto_decision_per_polars_hop(direction, resident, engine, monkeypatch, check_decision):
    pl = pytest.importorskip("polars")
    monkeypatch.setenv("GFQL_INDEX_COST_GATE_FRAC_POLARS", "0.02")
    monkeypatch.setenv("GFQL_INDEX_COST_GATE_FRAC_POLARS_GPU", "0.02")
    nodes = pl.DataFrame({"id": range(101)})
    edges = pl.DataFrame({"s": range(100), "d": range(1, 101), "eid": range(100)})
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d", edge="eid")
    if resident:
        g = g.gfql_index_edges("both" if direction == "undirected" else direction, engine)
    seeds = pl.DataFrame({"id": [2, 3, 4]})

    def query(policy):
        return with_index_policy(g, policy).hop(nodes=seeds, direction=direction, engine=engine)

    expected = query("off")
    calls = []
    original = build._csr_from_keys

    def spy(keys, *args, **kwargs):
        calls.append(len(keys))
        return original(keys, *args, **kwargs)

    if check_decision:
        monkeypatch.setattr(build, "_csr_from_keys", spy)
    with index_trace() as trace:
        result = query("auto")
    if check_decision:
        assert [s["decision_code"] for s in trace if s["op"] == "hop"] == ["scan_cost"]
        assert calls.count(101) <= 1
        assert calls.count(100) == (0 if resident else 2 if direction == "undirected" else 1)
    assert result._edges.sort("eid").equals(expected._edges.sort("eid"))
    assert result._nodes.sort("id").equals(expected._nodes.sort("id"))


@pytest.mark.parametrize("lazy_input", ["none", "seed", "edges"])
def test_direct_or_recollected_polars_inputs_get_a_decision(lazy_input, check_decision):
    pl = pytest.importorskip("polars")
    from graphistry.compute.gfql.lazy.engine.polars.hop import hop_lazy_or_eager

    nodes = pl.DataFrame({"id": range(101)})
    edges = pl.DataFrame({"s": range(100), "d": range(1, 101)})
    seeds = nodes.head(1)
    g = graphistry.nodes(nodes, "id").edges(edges.lazy() if lazy_input == "edges" else edges, "s", "d")
    with index_trace() as trace:
        result = hop_lazy_or_eager(
            with_index_policy(g, "force"), seeds.lazy() if lazy_input == "seed" else seeds,
            _index_checked=lazy_input != "none",
        )
    if check_decision:
        assert [s["path"] for s in trace if s["op"] == "hop"] == ["index"]
    assert result._edges["d"].to_list() == [1]
