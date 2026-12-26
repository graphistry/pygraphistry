"""Graphs on which NetworKit itself crashes, never returns, or raises a bare RuntimeError.

Crashes and hangs are exercised in a child process so a regression fails one test instead of taking pytest down.
"""
import os
import subprocess
import sys

import pandas as pd
import pytest

import graphistry

pytest.importorskip("networkit")

CHILD = """
import pandas as pd
import graphistry
edges = pd.DataFrame(%r, columns=["s", "d"])
graph = graphistry.nodes(pd.DataFrame({"id": range(%d)}), "id").edges(edges, "s", "d")
try:
    out = graph.compute_networkit(%r)
    print("RESULT", [round(float(v), 6) for v in out._nodes[%r]])
except ValueError as exc:
    print("VALUEERROR", exc)
"""


def run_child(alg: str, edges: list, nodes: int) -> str:
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    done = subprocess.run([sys.executable, "-c", CHILD % (edges, nodes, alg, alg)], env=env, capture_output=True, text=True,
                          timeout=60)
    assert done.returncode == 0, f"child exited {done.returncode}: {done.stderr[-300:]}"
    return done.stdout


TRIANGLE = [(0, 1), (1, 2), (2, 0)]


@pytest.mark.parametrize("edges,nodes", [(TRIANGLE, 4), ([(0, 1), (1, 2), (3, 4)], 5), ([(0, 0)], 1), ([(0, 0)], 3)],
                         ids=["isolate", "two-components", "one-node", "loop-and-isolates"])
def test_electrical_closeness_refuses_a_disconnected_or_trivial_graph(edges: list, nodes: int) -> None:
    assert "VALUEERROR" in run_child("approx_electrical_closeness", edges, nodes)


@pytest.mark.parametrize("edges,nodes", [
    (TRIANGLE, 4), ([(0, 1)], 4), (TRIANGLE + [(3, 4), (4, 5), (5, 3)], 6), (TRIANGLE + [(0, 0), (1, 0)], 5),
], ids=["triangle-and-isolate", "edge-and-isolates", "two-triangles", "loops-and-repeats"])
def test_kadabra_returns_zero_betweenness_on_cliques_instead_of_hanging(edges: list, nodes: int) -> None:
    assert run_child("kadabra_betweenness", edges, nodes).strip() == "RESULT " + str([0.0] * nodes)


def test_kadabra_still_samples_when_some_node_lies_between_others() -> None:
    out = run_child("kadabra_betweenness", [(0, 1), (1, 2), (2, 3)], 5)

    values = [float(v) for v in out.split("[")[1].rstrip("]\n").split(",")]
    assert values[1] > 0 and values[2] > 0 and values[0] == values[3] == values[4] == 0


def test_weak_components_refuse_an_undirected_graph() -> None:
    graph = graphistry.edges(pd.DataFrame(TRIANGLE, columns=["s", "d"]), "s", "d").materialize_nodes()

    with pytest.raises(ValueError, match="requires directed=True"):
        graph.compute_networkit("weakly_connected_components", directed=False)
    assert graph.compute_networkit("weakly_connected_components")._nodes["weakly_connected_components"].nunique() == 1


@pytest.mark.parametrize("alg,edges,nodes", [
    ("approx_spanning_edge_centrality", [(0, 0)], 1), ("approx_spanning_edge_centrality", [(0, 0)], 3), ("gedwalk", [(0, 0)], 1),
])
def test_graphs_without_a_real_edge_are_refused_by_name(alg: str, edges: list, nodes: int) -> None:
    graph = graphistry.nodes(pd.DataFrame({"id": range(nodes)}), "id").edges(pd.DataFrame(edges, columns=["s", "d"]), "s", "d")

    with pytest.raises(ValueError, match=f"NetworKit {alg} needs"):
        graph.compute_networkit(alg)
