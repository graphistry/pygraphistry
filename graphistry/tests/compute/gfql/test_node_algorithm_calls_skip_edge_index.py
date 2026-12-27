"""A chain made only of cuGraph node algorithms does not add the internal edge id column.

The column is one int64 per edge, held through the whole solve. The algorithm is replaced by a recorder, so these
pin what the chain hands to it and what it hands back, not cuGraph.
"""
from typing import Any, List, Tuple

import numpy as np
import pandas as pd
import pytest

import graphistry
from graphistry.compute import chain as chain_module
from graphistry.compute.ast import call

ENGINES = ["pandas", "cudf"]
EDGE_COUNT = 10_000


def _frames(engine: str) -> Tuple[Any, Any]:
    ids = np.arange(EDGE_COUNT, dtype=np.int32)
    nodes = pd.DataFrame({"id": ids})
    edges = pd.DataFrame({"s": ids, "d": (ids + 1) % EDGE_COUNT})
    if engine == "cudf":
        cudf = pytest.importorskip("cudf")
        return cudf.from_pandas(nodes), cudf.from_pandas(edges)
    return nodes, edges


def _pd(df: Any) -> pd.DataFrame:
    return df.to_pandas() if hasattr(df, "to_pandas") else df


def _edge_bytes(df: Any) -> int:
    return int(df.memory_usage(index=True).sum())


@pytest.fixture
def received(monkeypatch: pytest.MonkeyPatch) -> List[Tuple[List[str], int]]:
    """Replace compute_cugraph; one entry per call: the edge columns it was given and their bytes."""
    seen: List[Tuple[List[str], int]] = []

    def record(self: Any, alg: str, out_col: Any = None, **kwargs: Any) -> Any:
        seen.append((list(self._edges.columns), _edge_bytes(self._edges)))
        return self.nodes(self._nodes.assign(**{out_col or alg: 0}))

    monkeypatch.setattr(type(graphistry.bind()), "compute_cugraph", record)
    return seen


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("algs", [["leiden"], ["louvain"], ["pagerank", "leiden"]])
def test_node_algorithms_are_given_only_the_callers_edges(
    received: List[Tuple[List[str], int]], engine: str, algs: List[str]
) -> None:
    nodes, edges = _frames(engine)
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")

    out = g.gfql([call("compute_cugraph", {"alg": alg}) for alg in algs], engine=engine)

    assert received == [(["s", "d"], _edge_bytes(edges))] * len(algs)
    assert list(out._edges.columns) == ["s", "d"]
    assert set(algs) <= set(out._nodes.columns)
    assert (out._node, out._source, out._destination, out._edge) == ("id", "s", "d", None)


@pytest.mark.parametrize("engine", ENGINES)
def test_the_answer_matches_the_path_that_adds_the_column(
    received: List[Tuple[List[str], int]], monkeypatch: pytest.MonkeyPatch, engine: str
) -> None:
    nodes, edges = _frames(engine)
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    ops = [call("compute_cugraph", {"alg": "leiden", "out_col": "community"})]

    skipped = g.gfql(ops, engine=engine)
    monkeypatch.setattr(chain_module, "_calls_only_compute_node_columns", lambda ops: False)
    added = g.gfql(ops, engine=engine)

    assert received[1][1] - received[0][1] == 8 * EDGE_COUNT  # the column the skip saves
    pd.testing.assert_frame_equal(_pd(skipped._nodes), _pd(added._nodes))
    pd.testing.assert_frame_equal(_pd(skipped._edges), _pd(added._edges))
    assert (skipped._node, skipped._edge) == (added._node, added._edge)


def test_an_edges_only_graph_comes_back_with_its_node_binding(received: List[Tuple[List[str], int]]) -> None:
    _, edges = _frames("pandas")

    out = graphistry.edges(edges, "s", "d").gfql([call("compute_cugraph", {"alg": "leiden"})], engine="pandas")

    assert out._node is not None and out._node in out._nodes.columns


def test_a_callers_edge_binding_is_left_alone(received: List[Tuple[List[str], int]]) -> None:
    nodes, edges = _frames("pandas")
    g = graphistry.nodes(nodes, "id").edges(edges.assign(e=np.arange(EDGE_COUNT)), "s", "d", edge="e")

    out = g.gfql([call("compute_cugraph", {"alg": "leiden"})], engine="pandas")

    assert received[0][0] == ["s", "d", "e"]
    assert out._edge == "e"


@pytest.mark.parametrize("ops, skips", [
    ([call("compute_cugraph", {"alg": "leiden"})], True),
    ([call("compute_cugraph", {"alg": "pagerank"}), call("compute_cugraph", {"alg": "bfs"})], True),
    ([call("compute_cugraph", {"alg": "jaccard"})], False),  # returns edges
    ([call("compute_cugraph", {"alg": "k_core"})], False),  # returns a graph
    ([call("compute_cugraph", {"alg": "leiden"}), call("get_degrees", {})], False),
    ([call("compute_cugraph", {"alg": "leiden"}), call("compute_cugraph", {"alg": "jaccard"})], False),
    ([call("compute_igraph", {"alg": "pagerank"})], False),  # reads the edge binding
    ([call("compute_cugraph", {"alg": ["leiden"]})], False),  # refused later, not here
    ([], False),
])
def test_which_calls_skip_the_column(ops: List[Any], skips: bool) -> None:
    assert chain_module._calls_only_compute_node_columns(ops) is skips
