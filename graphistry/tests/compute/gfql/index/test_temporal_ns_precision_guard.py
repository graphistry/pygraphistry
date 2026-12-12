"""Polars must decline ns string comparisons when us coercion would lose rows."""

from __future__ import annotations

import importlib.util

import pytest

import graphistry
from graphistry.compute.gfql.index import with_index_policy


ROUTES = ("canonical", "use", "force")
ENGINES = ("polars", "polars-gpu")


def _graph(ticks: list[int | None], engine: str, kind: str):
    pl = pytest.importorskip("polars")
    if engine == "polars-gpu":
        pytest.importorskip("cudf", reason="polars-gpu coverage requires the GPU image")
        if importlib.util.find_spec("cudf_polars") is None:
            pytest.skip("polars-gpu coverage requires cudf_polars")
    timestamps = pl.Series("ticks", ticks, dtype=pl.Int64).cast(pl.Datetime("ns"))
    frame = pl.DataFrame(
        {
            "id": range(len(ticks)),
            "s": range(len(ticks)),
            "d": range(len(ticks)),
            "ts": timestamps,
        }
    )
    return graphistry.nodes(frame, "id") if kind == "nodes" else graphistry.edges(frame, "s", "d")


def _filter_ids(graph, kind: str, route: str, literal: str, engine: str) -> list[int]:
    if route == "canonical":
        selected = graph
    else:
        index_type = "node_prop" if kind == "nodes" else "edge_prop"
        selected = graph.create_index(index_type, column="ts", engine=engine)
        selected = with_index_policy(selected, route)
    if kind == "nodes":
        result = selected.filter_nodes_by_dict({"ts": literal}, engine=engine)._nodes
    else:
        result = selected.filter_edges_by_dict({"ts": literal}, engine=engine)._edges
    return [int(value) for value in result.get_column("id").to_list()]


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("kind", ["nodes", "edges"])
def test_ns_precision_loss_declines_instead_of_false_matching(route, engine, kind):
    graph = _graph([0, 1] * 200, engine, kind)
    with pytest.raises(NotImplementedError, match="nanosecond"):
        _filter_ids(graph, kind, route, "1970-01-01T00:00:00", engine)


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("kind", ["nodes", "edges"])
def test_microsecond_aligned_ns_values_remain_supported(route, engine, kind):
    ticks = [0, 1000] * 200
    graph = _graph(ticks, engine, kind)
    assert _filter_ids(graph, kind, route, "1970-01-01T00:00:00", engine) == list(range(0, 400, 2))


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("kind", ["nodes", "edges"])
def test_unaligned_ns_values_outside_literal_bucket_remain_supported(route, engine, kind):
    ticks = [0, 2001] * 200
    graph = _graph(ticks, engine, kind)
    assert _filter_ids(graph, kind, route, "1970-01-01T00:00:00", engine) == list(range(0, 400, 2))


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("kind", ["nodes", "edges"])
def test_null_ns_values_remain_nonmatches_when_other_values_are_aligned(route, engine, kind):
    ticks = [0, None, 1000, None] * 100
    graph = _graph(ticks, engine, kind)
    assert _filter_ids(graph, kind, route, "1970-01-01T00:00:00", engine) == list(range(0, 400, 4))


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("kind", ["nodes", "edges"])
def test_negative_epoch_microsecond_aligned_ns_values_remain_supported(route, engine, kind):
    ticks = [-1000, -2000] * 200
    graph = _graph(ticks, engine, kind)
    assert _filter_ids(graph, kind, route, "1969-12-31T23:59:59.999999", engine) == list(range(0, 400, 2))
