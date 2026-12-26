"""Degree columns at billion-edge width, simulated: the width rule is forced and endpoint counts are patched."""
import importlib
from typing import Any, List

import pandas as pd
import pytest

import graphistry
from graphistry.compute.ast import call

compute_mixin = importlib.import_module("graphistry.compute.ComputeMixin")

EDGES = pd.DataFrame({"s": ["a", "a", "b", "b"], "d": ["b", "b", "c", "b"]})
NODES = pd.DataFrame({"id": ["c", "isolate", "b", "a"]})


@pytest.mark.parametrize("method, column", [("get_indegrees", "degree_in"), ("get_outdegrees", "degree_out")])
def test_single_direction_degrees_use_the_same_width_as_get_degrees(monkeypatch: Any, method: str, column: str) -> None:
    graph = graphistry.nodes(NODES, "id").edges(EDGES, "s", "d")
    assert str(getattr(graph, method)()._nodes[column].dtype) == "int32"

    monkeypatch.setattr(compute_mixin, "_degree_output_dtype", lambda edge_count: "int64")

    assert str(getattr(graph, method)()._nodes[column].dtype) == "int64"
    assert str(graph.get_degrees()._nodes[column].dtype) == "int64"


def test_materialize_nodes_concatenates_distinct_ids_not_edge_rows(monkeypatch: Any) -> None:
    original = compute_mixin.df_concat
    lengths: List[int] = []

    def concat(engine: Any) -> Any:
        def run(frames: Any, **kwargs: Any) -> Any:
            lengths.extend(len(frame) for frame in frames)
            return original(engine)(frames, **kwargs)
        return run

    monkeypatch.setattr(compute_mixin, "df_concat", concat)

    nodes = graphistry.edges(EDGES, "s", "d").materialize_nodes()._nodes

    assert lengths == [2, 2]
    assert list(nodes["id"]) == ["a", "b", "c"]


def _polars_graph(lazy: bool) -> Any:
    pl = pytest.importorskip("polars")
    nodes, edges = pl.from_pandas(NODES), pl.from_pandas(EDGES)
    if lazy:
        nodes, edges = nodes.lazy(), edges.lazy()
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


def _huge_counts(monkeypatch: Any) -> None:
    pl = pytest.importorskip("polars")
    degrees = importlib.import_module("graphistry.compute.gfql.lazy.engine.polars.degrees")

    def counts(edges: Any, key_col: str, node_dt: Any, node_col: str, alias: str) -> Any:
        frame = pl.DataFrame({node_col: ["b"], alias: [2**30]})
        return frame.lazy() if isinstance(edges, pl.LazyFrame) else frame

    monkeypatch.setattr(degrees, "_endpoint_counts", counts)
    monkeypatch.setattr(compute_mixin, "_degree_output_dtype", lambda edge_count: "int64")


def test_native_polars_degrees_widen_instead_of_wrapping(monkeypatch: Any) -> None:
    degrees = importlib.import_module("graphistry.compute.gfql.lazy.engine.polars.degrees")
    _huge_counts(monkeypatch)

    nodes = degrees.get_degrees_polars(_polars_graph(False))._nodes

    row = dict(zip(nodes["id"].to_list(), nodes["degree"].to_list()))
    assert row["b"] == 2**31
    assert [str(nodes.schema[c]) for c in ("degree_in", "degree_out", "degree")] == ["Int64"] * 3


def test_native_polars_lazy_degrees_raise_instead_of_wrapping(monkeypatch: Any) -> None:
    pl = pytest.importorskip("polars")
    degrees = importlib.import_module("graphistry.compute.gfql.lazy.engine.polars.degrees")
    _huge_counts(monkeypatch)

    with pytest.raises(pl.exceptions.PolarsError):
        out = degrees.get_degrees_polars(_polars_graph(True))._nodes
        out.collect() if isinstance(out, pl.LazyFrame) else out


@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
def test_gfql_polars_degree_calls_keep_int32_and_values_on_small_graphs(lazy: bool) -> None:
    graph = _polars_graph(lazy)

    out = graph.gfql([call("get_degrees", {})], engine="polars")._nodes

    assert str(out.schema["degree"]) == "Int32"
    assert dict(zip(out["id"].to_list(), out["degree"].to_list())) == {"a": 2, "b": 5, "c": 1, "isolate": 0}
