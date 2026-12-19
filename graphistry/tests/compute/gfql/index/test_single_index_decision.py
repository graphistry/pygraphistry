"""A Polars scan fallback must not rebuild the same temporary indexes."""

import pytest

import graphistry
from graphistry.tests.gpu_lanes import POLARS_GPU_LANE
from graphistry.compute.gfql.index import api, build, index_trace, with_index_policy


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
        assert calls.count(101) == 0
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


@pytest.mark.route_engaged("index-hop")
@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("policy,count,decision,builds", [
    ("auto", 1, "index_selected", 1),
    ("auto", 2, "scan_cost", 0),
    ("force", 2, "index_selected", 1),
    ("use", 1, "index_selected", 0),
])
def test_node_build_after_cost_gate(engine, policy, count, decision, builds, monkeypatch):
    frame = pytest.importorskip(engine).DataFrame
    # Two seeds land exactly at the configured gate for 100 distinct sources.
    monkeypatch.setenv(f"GFQL_INDEX_COST_GATE_FRAC_{engine.upper()}", "0.02")
    edges = frame({"s": range(100), "d": range(100, 200), "eid": range(100)})
    graph = graphistry.nodes(frame({"id": range(200)}), "id").edges(edges, "s", "d", edge="eid")
    graph = graph.gfql_index_edges("forward", engine)
    calls = []
    original = api.build_node_id_index

    def spy(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(api, "build_node_id_index", spy)
    with index_trace() as trace:
        result = with_index_policy(graph, policy).hop(nodes=frame({"id": range(count)}), engine=engine)
    assert sorted(result._edges["eid"]) == list(range(count))
    assert sorted(result._nodes["id"]) == list(range(count)) + list(range(100, 100 + count))
    assert [step["decision_code"] for step in trace if step["op"] == "hop"] == [decision]
    assert len(calls) == builds
