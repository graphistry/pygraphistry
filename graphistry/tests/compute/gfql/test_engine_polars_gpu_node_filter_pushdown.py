"""polars-gpu: a node filter on a lazy node table runs inside the one node collect.

Hosted CI has no GPU, so ``gpu_target`` stands in for the GPU engine: GPU-target collects run on the CPU, and
``lazy.collect`` is spied for the rows each one returns. The same cases run on a real GPU in the polars-gpu lane.
"""
import importlib.util
from typing import Any, List

import pytest

pl = pytest.importorskip("polars")

import graphistry  # noqa: E402
from graphistry.compute.exceptions import GFQLSchemaError  # noqa: E402
from graphistry.compute.gfql import lazy  # noqa: E402
from graphistry.tests.gpu_lanes import POLARS_GPU_LANE  # noqa: E402

N_NODES, N_EDGES = 1000, 7
PUSHED = [
    ("MATCH (n {id: 1}) RETURN n.id AS id", [1]),
    ("MATCH (n {kind: 'a'}) RETURN n.id AS id", [100]),
    ("MATCH (n {kind: 'a', flag: true}) RETURN n.id AS id", [50]),
    ("MATCH (n) WHERE n.id = 1 RETURN n.id AS id", [1]),
    ("MATCH (n {kind: 'a'}) RETURN n.id AS id ORDER BY id DESC LIMIT 3", [100]),
    ("MATCH (n {kind: 'nobody'}) RETURN n.id AS id", [0]),
]
NOT_PUSHED = [
    "MATCH (n) WHERE n.id < 5 RETURN n.id AS id",  # not an exact scalar
    "MATCH (n {id: 1}) WHERE (n)-->() RETURN n.id AS id",  # reads the unfiltered graph
    "MATCH (n {kind: 'a'})-[r]->(m) RETURN m.id AS id",  # traversal
]


@pytest.fixture
def graph(tmp_path: Any) -> Any:
    ids = range(N_NODES)
    pl.DataFrame({"id": list(ids), "kind": ["a" if i % 10 == 0 else "b" for i in ids],
                  "flag": [i % 20 == 0 for i in ids]}).write_parquet(tmp_path / "nodes.parquet")
    pl.DataFrame({"s": [0, 1, 1, 2, 10, 20, 30], "d": [1, 2, 3, 4, 11, 21, 31]}).write_parquet(tmp_path / "edges.parquet")
    return graphistry.nodes(pl.scan_parquet(tmp_path / "nodes.parquet"), "id").edges(
        pl.scan_parquet(tmp_path / "edges.parquet"), "s", "d")


@pytest.fixture
def gpu_target(monkeypatch: Any) -> None:
    device = object()
    collect = pl.LazyFrame.collect
    find_spec = importlib.util.find_spec

    def on_cpu(self: Any, *args: Any, **kwargs: Any) -> Any:
        if kwargs.get("engine") is device:
            kwargs.pop("engine")
        return collect(self, *args, **kwargs)

    monkeypatch.setattr(pl.LazyFrame, "collect", on_cpu)
    monkeypatch.setattr(lazy, "_engine_for", lambda target: device if target == lazy.ExecutionTarget.GPU else None)
    monkeypatch.setattr(lazy, "polars_gpu_available", lambda: True)
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda name, *a, **k: object() if name == "cudf_polars" else find_spec(name, *a, **k))


def _heights(monkeypatch: Any) -> List[int]:
    heights: List[int] = []
    collect = lazy.collect

    def counting(frame: Any, **kwargs: Any) -> Any:
        out = collect(frame, **kwargs)
        heights.append(out.height)
        return out

    monkeypatch.setattr(lazy, "collect", counting)
    return heights


def _rows(graph: Any, query: str, engine: str) -> List[Any]:
    out = graph.gfql(query, engine=engine)._nodes
    return out.to_dicts() if engine.startswith("polars") else out.to_dict("records")


def _oracle(graph: Any, query: str) -> List[Any]:
    eager = graphistry.nodes(graph._nodes.collect().to_pandas(), "id").edges(graph._edges.collect().to_pandas(), "s", "d")
    return _rows(eager, query, "pandas")


@pytest.mark.parametrize("query,expected_heights", PUSHED)
def test_node_filter_is_inside_the_one_node_collect(gpu_target: None, monkeypatch: Any, graph: Any, query: str,
                                                    expected_heights: List[int]) -> None:
    heights = _heights(monkeypatch)
    rows = _rows(graph, query, "polars-gpu")
    assert heights == expected_heights
    assert rows == _oracle(graph, query)


@pytest.mark.parametrize("query", NOT_PUSHED)
def test_other_shapes_still_collect_the_whole_node_table(gpu_target: None, monkeypatch: Any, graph: Any,
                                                         query: str) -> None:
    heights = _heights(monkeypatch)
    rows = _rows(graph, query, "polars-gpu")
    assert N_NODES in heights
    assert sorted(rows, key=str) == sorted(_oracle(graph, query), key=str)


def test_cpu_polars_keeps_its_collects(monkeypatch: Any, graph: Any) -> None:
    heights = _heights(monkeypatch)
    _rows(graph, "MATCH (n {kind: 'a'}) RETURN n.id AS id", "polars")
    assert heights[0] == N_NODES


def test_mismatched_filter_type_is_left_to_the_previous_path(gpu_target: None, monkeypatch: Any, graph: Any) -> None:
    heights = _heights(monkeypatch)
    with pytest.raises(GFQLSchemaError, match="filter value is numeric"):
        graph.gfql("MATCH (n {kind: 1}) RETURN n.id AS id", engine="polars-gpu")
    assert heights == [N_NODES]


@pytest.mark.skipif(not POLARS_GPU_LANE, reason="polars-gpu lane off: set TEST_POLARS_GPU=1")
@pytest.mark.parametrize("query,expected_heights", PUSHED)
def test_node_filter_pushdown_on_a_real_gpu(monkeypatch: Any, graph: Any, query: str,
                                            expected_heights: List[int]) -> None:
    heights = _heights(monkeypatch)
    rows = _rows(graph, query, "polars-gpu")
    assert heights == expected_heights
    assert rows == _oracle(graph, query)
