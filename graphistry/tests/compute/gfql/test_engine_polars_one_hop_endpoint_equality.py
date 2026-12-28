"""A one-hop chain filtered to one node id compares the edge endpoint to a scalar; other id sets keep membership."""
from typing import Any, List, Set, Tuple
from unittest.mock import patch

import pytest

pl = pytest.importorskip("polars")
import graphistry  # noqa: E402
from graphistry.compute.ast import e_forward, e_reverse, n  # noqa: E402
from graphistry.compute.gfql.index import index_trace  # noqa: E402
from graphistry.compute.gfql.lazy import ExecutionTarget, target_mode  # noqa: E402
from graphistry.compute.gfql.lazy.engine.polars import membership  # noqa: E402
from graphistry.compute.gfql.lazy.engine.polars.chain_specializations import hotpaths  # noqa: E402
from graphistry.compute.predicates.is_in import is_in  # noqa: E402
from graphistry.tests.compute.gfql.routes.switch import routes_off  # noqa: E402

ROUTES = ["polars-plain", "polars-open-endpoint"]
VALUES = {pl.Int32: 7, pl.Int64: 2**53 + 1, pl.UInt32: 7, pl.UInt64: 2**64 - 1, pl.String: "λ-7"}


def _expression(ids: Any) -> Tuple[Any, int]:
    with patch.object(membership, "is_in_ids", wraps=membership.is_in_ids) as used:
        expr = membership.one_id_filter(pl.col("v"), ids)
    return expr, used.call_count


@pytest.mark.parametrize("dtype", list(VALUES), ids=str)
def test_one_typed_id_compares_to_a_scalar_and_keeps_the_membership_rows(dtype: Any) -> None:
    value = VALUES[dtype]
    other = "x" if dtype == pl.String else value - 1
    frame = pl.Series("v", [value, None, other, value], dtype=dtype).to_frame().with_row_index("row")
    ids = pl.Series("id", [value], dtype=dtype)
    expr, membership_calls = _expression(ids)
    assert membership_calls == 0
    assert frame.filter(expr)["row"].to_list() == [0, 3] == frame.filter(membership.is_in_ids(pl.col("v"), ids))["row"].to_list()


@pytest.mark.parametrize("dtype, values", [
    (pl.Int64, [1, 2]), (pl.Int64, []), (pl.Int64, [None]), (pl.Int16, [1]), (pl.Float64, [1.0]), (pl.Boolean, [True]),
], ids=["two ids", "no id", "null id", "int16", "float", "boolean"])
def test_every_other_id_set_keeps_membership(dtype: Any, values: List[Any]) -> None:
    _, membership_calls = _expression(pl.Series("id", values, dtype=dtype))
    assert membership_calls == 1


def test_the_gpu_target_keeps_membership() -> None:
    with target_mode(ExecutionTarget.GPU):
        _, membership_calls = _expression(pl.Series("id", [1], dtype=pl.Int64))
    assert membership_calls == 1


# node 1 has three edges out (t 0..2) and two in (t 3..4), among 60 edges that do not touch it
PAIRS = [(1, 2), (1, 3), (1, 3), (2, 1), (3, 1)] + [(4, 5), (5, 6), (6, 4)] * 20


def _graph(dtype: Any, engine: str = "polars") -> Any:
    edges = pl.DataFrame({"s": [s for s, _ in PAIRS], "d": [d for _, d in PAIRS], "t": list(range(len(PAIRS)))})
    edges = edges.with_columns(pl.col("s", "d").cast(dtype))
    nodes = pl.DataFrame({"id": list(range(1, 7))}).with_columns(pl.col("id").cast(dtype))
    if engine == "pandas":
        nodes, edges = nodes.to_pandas(), edges.to_pandas()
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


def _id(dtype: Any, value: int) -> Any:
    return str(value) if dtype == pl.String else value


# (ops, the endpoint column the one id is matched on, the edges that match)
SHAPES = {
    "forward from": (lambda x: [n({"id": x}), e_forward(), n()], "s", [0, 1, 2]),
    "forward to": (lambda x: [n(), e_forward(), n({"id": x})], "d", [3, 4]),
    "reverse from": (lambda x: [n({"id": x}), e_reverse(), n()], "d", [3, 4]),
    "reverse to": (lambda x: [n(), e_reverse(), n({"id": x})], "s", [0, 1, 2]),
}


def _rows(out: Any) -> Tuple[List[int], List[str]]:
    return sorted(out._edges["t"].to_list()), sorted(str(v) for v in out._nodes["id"].to_list())


def _membership_calls(graph: Any, ops: List[Any]) -> Tuple[Set[Tuple[str, int]], List[Any]]:
    """``({(column, id count)} tested by membership, "served" of the open-endpoint lane)``."""
    calls: Set[Tuple[str, int]] = set()
    original = membership.is_in_ids

    def spy(expr: Any, ids: Any, *args: Any, **kwargs: Any) -> Any:
        calls.add((expr.meta.output_name(), len(ids)))
        return original(expr, ids, *args, **kwargs)

    with patch.object(hotpaths, "is_in_ids", spy), patch.object(membership, "is_in_ids", spy), index_trace() as steps:
        graph.chain(ops, engine="polars")
    return calls, [s.get("served") for s in steps if s.get("seam") == "hop_open_endpoint"]


@pytest.mark.route_engaged(*ROUTES)
@pytest.mark.parametrize("shape", list(SHAPES))
@pytest.mark.parametrize("dtype", [pl.Int64, pl.String], ids=str)
def test_one_id_is_not_tested_by_membership(dtype: Any, shape: str) -> None:
    ops, column, _ = SHAPES[shape]
    calls, served = _membership_calls(_graph(dtype), ops(_id(dtype, 1)))
    assert served == [True]
    assert calls and (column, 1) not in calls, calls


@pytest.mark.route_engaged(*ROUTES)
def test_a_crowded_sample_does_not_test_one_id_by_membership(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hotpaths, "OPEN_ENDPOINT_SAMPLE_ROWS", 4)  # 65 edges are then sampled, and edge 0 matches
    calls, served = _membership_calls(_graph(pl.Int64), SHAPES["forward from"][0](1))
    assert served == [False]
    assert calls and ("s", 1) not in calls, calls


@pytest.mark.route_engaged(*ROUTES)
def test_two_ids_keep_membership_on_the_bound_column() -> None:
    calls, served = _membership_calls(_graph(pl.Int64), [n({"id": is_in([1, 4])}), e_forward(), n()])
    assert served and ("s", 2) in calls, calls


@pytest.mark.parametrize("shape", list(SHAPES))
@pytest.mark.parametrize("dtype", [pl.Int64, pl.String], ids=str)
def test_rows_match_the_general_path_and_pandas(dtype: Any, shape: str) -> None:
    ops, _, edges = SHAPES[shape]
    query = ops(_id(dtype, 1))
    got = _rows(_graph(dtype).chain(query, engine="polars"))
    with routes_off(ROUTES):
        general = _rows(_graph(dtype).chain(query, engine="polars"))
    assert got == general == _rows(_graph(dtype, "pandas").chain(query, engine="pandas"))
    assert got == (edges, ["1", "2", "3"])


@pytest.mark.route_engaged(*ROUTES)
@pytest.mark.parametrize("shape", list(SHAPES))
def test_endpoints_of_another_width_than_the_node_ids_are_aligned_before_the_comparison(shape: str) -> None:
    ops, column, edges = SHAPES[shape]
    graph = _graph(pl.Int64)
    narrow = graph.edges(graph._edges.with_columns(pl.col("s", "d").cast(pl.Int32)), "s", "d")
    calls, served = _membership_calls(narrow, ops(1))
    assert served == [True] and calls and (column, 1) not in calls, calls
    out = narrow.chain(ops(1), engine="polars")
    assert _rows(out) == (edges, ["1", "2", "3"])
    assert out._edges.schema["s"] == out._edges.schema["d"] == pl.Int32


@pytest.mark.route_engaged(*ROUTES)
def test_an_absent_id_reaches_the_lane_and_returns_nothing() -> None:
    query = SHAPES["forward from"][0](99)
    calls, served = _membership_calls(_graph(pl.Int64), query)
    assert served == [True] and ("s", 0) in calls, calls
    assert _rows(_graph(pl.Int64).chain(query, engine="polars")) == ([], [])


@pytest.mark.route_engaged(*ROUTES)
def test_a_crowded_full_count_does_not_test_one_id_by_membership(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hotpaths, "OPEN_ENDPOINT_MIN_EDGES_PER_MATCH", 40)  # 3 matches of 65 edges are then too many
    calls, served = _membership_calls(_graph(pl.Int64), SHAPES["forward from"][0](1))
    assert served == [False]
    assert calls and ("s", 1) not in calls, calls
