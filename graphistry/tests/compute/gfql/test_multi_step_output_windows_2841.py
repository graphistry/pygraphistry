"""Each hop step's output window applies to that step's own distances (#2841)."""
from graphistry.tests.gpu_lanes import CUDF_LANE

import pandas as pd
import pytest

import graphistry
from graphistry.compute.ast import e_forward, e_reverse, n


_PATH = [(1, 2), (2, 3), (3, 4), (4, 5)]
_CYCLE = [(1, 2), (2, 1)]


def _run(pairs, ops, engine):
    ids = sorted({i for pair in pairs for i in pair})
    nodes = pd.DataFrame({"id": ids})
    edges = pd.DataFrame(pairs, columns=["s", "d"]).assign(eid=[f"{s}-{d}" for s, d in pairs])
    if engine == "cudf":
        if not CUDF_LANE:
            pytest.skip("cudf tests need TEST_CUDF=1")
        import cudf
        nodes, edges = cudf.from_pandas(nodes), cudf.from_pandas(edges)
    out = graphistry.nodes(nodes, "id").edges(edges, "s", "d").gfql(ops, engine=engine)
    out_nodes, out_edges = out._nodes, out._edges
    if engine == "cudf":
        out_nodes, out_edges = out_nodes.to_pandas(), out_edges.to_pandas()
    return sorted(out_nodes["id"]), sorted(out_edges["eid"])


def _labels(step, explicit):
    return {"label_node_hops": f"n{step}", "label_edge_hops": f"e{step}"} if explicit else {}


@pytest.mark.parametrize("engine", ["pandas", "cudf"])
@pytest.mark.parametrize("explicit", [False, True], ids=["internal labels", "explicit labels"])
def test_each_step_uses_its_own_window(engine, explicit):
    out = _run(_PATH, [
        n({"id": 1}),
        e_forward(hops=1, output_min_hops=1, output_max_hops=1, **_labels(1, explicit)),
        e_forward(hops=2, output_min_hops=2, output_max_hops=2, **_labels(2, explicit)),
        n(),
    ], engine)
    assert out == ([1, 2, 3, 4], ["1-2", "3-4"])


@pytest.mark.parametrize("engine", ["pandas", "cudf"])
def test_reverse_steps_use_their_own_window(engine):
    out = _run(_PATH, [
        n({"id": 5}),
        e_reverse(hops=1, output_min_hops=1, output_max_hops=1),
        n(),
        e_reverse(hops=2, output_min_hops=2, output_max_hops=2),
        n(),
    ], engine)
    assert out == ([2, 3, 4, 5], ["2-3", "4-5"])


@pytest.mark.parametrize("engine", ["pandas", "cudf"])
@pytest.mark.parametrize("explicit", [False, True], ids=["internal labels", "explicit labels"])
def test_edge_kept_by_one_step_survives_the_window_of_another(engine, explicit):
    # Step 2 walks 2 -> 1 -> 2, so it labels 1-2 as hop 2, outside its window; step 1 still keeps it.
    out = _run(_CYCLE, [
        n({"id": 1}),
        e_forward(hops=1, output_min_hops=1, output_max_hops=1, **_labels(1, explicit)),
        e_forward(hops=2, output_min_hops=1, output_max_hops=1, **_labels(2, explicit)),
        n(),
    ], engine)
    assert out == ([1, 2], ["1-2", "2-1"])


@pytest.mark.parametrize("engine", ["pandas", "cudf"])
def test_seed_reached_again_outside_the_window_is_not_added(engine):
    # The cycle labels seed 1 as hop 2. Only 3-1 is in the window, which needs 3 and 1; 2 stays out.
    out = _run([(1, 3), (3, 1), (1, 2)], [
        n({"id": 1}), e_forward(hops=2, output_min_hops=2, output_max_hops=2), n(),
    ], engine)
    assert out == ([1, 3], ["3-1"])


@pytest.mark.parametrize("engine", ["pandas", "cudf"])
def test_label_from_a_dead_end_does_not_keep_a_node(engine):
    # 0 -> 1 -> 2: step 1 labels 2 as hop 2, inside its window, but step 2 cannot continue from 2.
    # Step 2 then only reaches 1 and 2 at hop 1, outside its own window.
    out = _run([(0, 1), (1, 2)], [
        n({"id": 0}),
        e_forward(hops=2, output_min_hops=2),
        e_forward(hops=2, output_min_hops=2, output_max_hops=2),
        n(),
    ], engine)
    assert out == ([], [])


@pytest.mark.parametrize("engine", ["pandas", "cudf"])
def test_a_named_node_reached_inside_the_first_window_keeps_its_marker(engine):
    # 1 -> 2 -> 3 -> 2: step 2 meets node 2 again outside its own window
    nodes, edges = pd.DataFrame({"id": [1, 2, 3]}), pd.DataFrame({"s": [1, 2, 3], "d": [2, 3, 2]})
    if engine == "cudf":
        if not CUDF_LANE:
            pytest.skip("cudf tests need TEST_CUDF=1")
        import cudf
        nodes, edges = cudf.from_pandas(nodes), cudf.from_pandas(edges)
    out = graphistry.nodes(nodes, "id").edges(edges, "s", "d").gfql([
        n({"id": 1}),
        e_forward(hops=1, output_min_hops=1, output_max_hops=1),
        n(name="m"),
        e_forward(hops=2, output_min_hops=1, output_max_hops=1),
        n(),
    ], engine=engine)._nodes
    out = out.to_pandas() if engine == "cudf" else out
    assert set(out.loc[out["m"].fillna(False).astype(bool), "id"]) == {2}
