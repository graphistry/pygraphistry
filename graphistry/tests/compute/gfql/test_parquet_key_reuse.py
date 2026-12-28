"""The final expansion can supply complete, ordered rows on three-key scans."""
from __future__ import annotations

from concurrent.futures import CancelledError
from pathlib import Path
from threading import Event
from typing import TYPE_CHECKING, Optional
from unittest.mock import patch

import pytest

import graphistry
from graphistry.Plottable import Plottable
from graphistry.compute.gfql.hop_limits import HopLimitError, HopLimits
from graphistry.compute.gfql.lazy.engine.polars import hop_parquet as hp

if TYPE_CHECKING:
    import polars as pl
else:
    pl = pytest.importorskip("polars", minversion="1.29")


def _graph(
    root: Path, extra: Optional[tuple[int, Optional[int], Optional[int]]] = None, *,
    width: int = 0, payload: bool = False,
) -> tuple[Plottable, "pl.DataFrame", "pl.DataFrame"]:
    nodes = pl.DataFrame({"id": [3, 1, 2, 4], "name": ["β", None, "a" * width, "D"]})
    nodes.write_parquet(root / "nodes")
    rows: list[tuple[int, Optional[int], Optional[int]]] = [
        (2, 3, 17), (1, 2, 20), (4, 3, 80), (1, 1, 41), (1, 2, 10),
    ]
    if extra:
        rows.append(extra)
    ids = [None if k is None else 2**64 - k for _, _, k in rows]
    edges = pl.DataFrame({
        "id": pl.Series(ids, dtype=pl.UInt64),
        "src": [s for s, _, _ in rows], "dst": [t for _, t, _ in rows],
    })
    if payload:
        edges = edges.with_columns(pl.lit("β").alias("name"))
    paths = [root / "z", root / "a"]
    for path, part in zip(paths, (edges[:2], edges[2:])):
        part.write_parquet(path, row_group_size=1, statistics=False)
    graph = graphistry.nodes(pl.scan_parquet(root / "nodes"), "id").edges(pl.scan_parquet(paths), "src", "dst", "id")
    return graph, nodes, edges


def _run(g: Plottable, hops: int = 2, limits: HopLimits = HopLimits()) -> Plottable:
    return g.hop(pl.DataFrame({"id": [1, 1, None]}), hops=hops, limits=limits)


@pytest.mark.parametrize("hops,indices", [(1, [1, 3, 4]), (2, [0, 1, 3, 4])])
def test_final_expansion_supplies_complete_edges(tmp_path: Path, hops: int, indices: list[int]) -> None:
    from polars.testing import assert_frame_equal

    # The ID repeated outside the expanded sources must remain invisible.
    graph, nodes, edges = _graph(tmp_path, (4, 2, 17))
    with patch.object(hp, "_rehydrate", wraps=hp._rehydrate) as calls:
        result = _run(graph, hops)
    assert calls.call_count == 1 and calls.call_args.args[0] is graph._nodes
    assert_frame_equal(result._edges, edges[indices])
    assert_frame_equal(result._nodes, nodes[[1, 2] if hops == 1 else [0, 1, 2]])


@pytest.mark.parametrize("row,exc", [
    ((1, 2, 20), ValueError), ((1, 2, None), ValueError), ((1, None, 17), HopLimitError),
    ((2, 98, 10), HopLimitError), ((2, None, 10), HopLimitError),
])
def test_duplicate_or_null_identity(
    tmp_path: Path, row: tuple[int, Optional[int], Optional[int]], exc: type[Exception],
) -> None:
    graph, _, _ = _graph(tmp_path, row)
    with pytest.raises(exc) as actual:
        _run(graph)
    with patch.object(hp, "_last_key_rows", return_value=None), pytest.raises(exc) as ordinary:
        _run(graph)
    assert str(ordinary.value) == str(actual.value)


@pytest.mark.parametrize("row", [(1, None, 9), (1, 99, 75)])
def test_unmatched_rows_obey_frontier_and_return_limits(
    tmp_path: Path, row: tuple[int, Optional[int], int],
) -> None:
    from polars.testing import assert_frame_equal

    graph, _, edges = _graph(tmp_path, row)
    for maximum in (5, 4):
        with patch.object(hp, "_rehydrate", wraps=hp._rehydrate) as reads:
            result = _run(graph, limits=HopLimits(max_edges=maximum))
        assert reads.call_count == 2
        assert_frame_equal(result._edges, edges[[0, 1, 3, 4]])
    with pytest.raises(HopLimitError, match="max_edges"):
        _run(graph, limits=HopLimits(max_edges=3))


def test_payload_and_short_budget_keep_original_path(tmp_path: Path) -> None:
    from polars.testing import assert_frame_equal

    for payload, budget in [(True, 65536), (False, 160)]:
        graph, _, edges = _graph(tmp_path, payload=payload)
        with patch.object(hp, "_last_key_rows", side_effect=AssertionError):
            result = _run(graph, limits=HopLimits(max_result_bytes=budget))
        assert_frame_equal(result._edges, edges[[0, 1, 3, 4]])


def test_exact_byte_boundary_with_variable_node_values(tmp_path: Path) -> None:
    from polars.testing import assert_frame_equal

    graph, _, _ = _graph(tmp_path, width=65536)
    with patch.object(hp, "_last_key_rows", return_value=None):
        reference = _run(graph)
    size = reference._edges.estimated_size() + reference._nodes.estimated_size()
    with patch.object(hp, "_rehydrate", wraps=hp._rehydrate) as reads:
        actual = _run(graph, limits=HopLimits(max_result_bytes=size))
    assert reads.call_count == 2
    assert_frame_equal(actual._edges, reference._edges)
    assert_frame_equal(actual._nodes, reference._nodes)
    with pytest.raises(HopLimitError, match="max_result_bytes"):
        _run(graph, limits=HopLimits(max_result_bytes=size - 1))


@pytest.mark.parametrize("cancel", [True, False])
def test_stop_after_key_scan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cancel: bool) -> None:
    from graphistry.compute.gfql import lazy

    graph, _, _ = _graph(tmp_path)
    event = Event()
    original = lazy.collect_cpu
    clock = [0.]

    def collect(frame: "pl.LazyFrame") -> "pl.DataFrame":
        result = original(frame)
        if "src" in result.columns:
            if cancel:
                event.set()
            else:
                clock[0] = 60.
        return result

    monkeypatch.setattr(lazy, "collect_cpu", collect)
    monkeypatch.setattr(hp, "monotonic", lambda: clock[0])
    with pytest.raises(CancelledError if cancel else HopLimitError):
        _run(graph, hops=1, limits=HopLimits(cancel_event=event))


@pytest.mark.parametrize("binding", ["dst", "id"])
def test_selectors_take_the_original_plan(tmp_path: Path, binding: str) -> None:
    nodes, edges = tmp_path / "vertices", tmp_path / "rows"
    pl.DataFrame({"id": [1, 2]}).write_parquet(nodes)
    pl.DataFrame({"id": [9], "src": [1], "dst": [2]}).rename({binding: "*"}).write_parquet(edges)
    g = graphistry.nodes(pl.scan_parquet(nodes), "id").edges(
        pl.scan_parquet(edges), "src", "*" if binding == "dst" else "dst", "*" if binding == "id" else "id",
    )
    with patch.object(hp, "_last_key_rows", side_effect=AssertionError), pytest.raises(pl.exceptions.PolarsError):
        _run(g, hops=1)


@pytest.mark.parametrize("bits,edge_bits,width", [(32, 32, 15), (32, 64, 19), (64, 32, 23), (64, 64, 27)])
@pytest.mark.parametrize("delta,returns", [(-1, 2), (0, 1), (1, 1)])
def test_key_workspace_boundary(
    tmp_path: Path, bits: int, edge_bits: int, width: int, delta: int, returns: int,
) -> None:
    from polars.testing import assert_frame_equal

    dtype = pl.Int32 if bits == 32 else pl.UInt64
    edge_type = pl.UInt32 if edge_bits == 32 else pl.Int64
    nodes = pl.DataFrame({"id": pl.Series([1, 2], dtype=dtype)})
    edges = pl.DataFrame({
        "s": pl.Series([1] * 20, dtype=dtype), "t": pl.Series([2] * 20, dtype=dtype),
        "rid": pl.Series(range(20, 0, -1), dtype=edge_type),
    })
    n, e = tmp_path / "n", tmp_path / "e"
    nodes.write_parquet(n)
    edges.write_parquet(e, row_group_size=4)
    g = graphistry.nodes(pl.scan_parquet(n), "id").edges(pl.scan_parquet(e), "s", "t", "rid")
    # Twenty rows plus the overflow probe. Reserve two row sets including validity.
    limits = HopLimits(max_edges=20, max_result_bytes=2 * 21 * width + delta)
    with patch.object(hp, "_rehydrate", wraps=hp._rehydrate) as reads:
        out = g.hop(nodes.head(1), hops=1, limits=limits)
    assert_frame_equal(out._edges, edges)
    assert_frame_equal(out._nodes, nodes)
    assert reads.call_count == returns


def test_known_dangling_row_skips_later_speculation(tmp_path: Path) -> None:
    n, e = tmp_path / "n", tmp_path / "e"
    nodes = pl.DataFrame({"id": [1, 2, 3]})
    nodes.write_parquet(n)
    pl.DataFrame({"s": [2, 1, 1], "t": [3, 9, 2], "rid": [7, 8, 9]}).write_parquet(e)
    g = graphistry.nodes(pl.scan_parquet(n), "id").edges(pl.scan_parquet(e), "s", "t", "rid")
    with patch.object(hp, "_last_key_rows", side_effect=AssertionError("ineligible")):
        out = g.hop(nodes.head(1), hops=2, limits=HopLimits())
    assert out._edges["rid"].to_list() == [7, 9]


@pytest.mark.parametrize("budget,size,rehydrations", [
    (323, 6, 2), (324, 6, 1), (324, 7, 2), (324, 8, 2), (377, 7, 2), (378, 7, 1),
])
def test_last_frontier_uses_only_its_share_of_key_workspace(
    tmp_path: Path, budget: int, size: int, rehydrations: int,
) -> None:
    from polars.testing import assert_frame_equal

    # Three earlier matches leave one extra probe slot. At 324 bytes, only <7 rows prove completeness.
    nodes = pl.DataFrame({"id": [5, 3, 1, 2, 4]})
    edges = pl.DataFrame({
        "s": [2, 1, 2, 1, 1, 3, 3, 2], "d": [4, 2, 4, 2, 3, 5, 4, 5], "eid": list(range(11, 19)),
    }).head(size)
    nodes.write_parquet(tmp_path / "n")
    edges.write_parquet(tmp_path / "e", row_group_size=2)
    graph = graphistry.nodes(pl.scan_parquet(tmp_path / "n"), "id").edges(
        pl.scan_parquet(tmp_path / "e"), "s", "d", "eid",
    )
    with patch.object(hp, "_rehydrate", wraps=hp._rehydrate) as reads:
        result = _run(graph, limits=HopLimits(max_edges=8, max_result_bytes=budget))
    assert_frame_equal(result._nodes, nodes)
    assert_frame_equal(result._edges, edges)
    assert reads.call_count == rehydrations


@pytest.mark.parametrize("last", [None, 99])
def test_full_key_prefix_can_hide_a_duplicate_on_an_unmatched_row(
    tmp_path: Path, last: Optional[int],
) -> None:
    pl.DataFrame({"id": [1, 2, 3, 4, 5]}).write_parquet(tmp_path / "n")
    # The seventh row fills the enlarged prefix. Only the eighth repeats a selected ID.
    pl.DataFrame({
        "s": [2, 1, 2, 1, 1, 3, 3, 2], "d": [4, 2, 4, 2, 3, 5, 4, last],
        "eid": [11, 12, 13, 14, 15, 16, 17, 12],
    }).write_parquet(tmp_path / "e", row_group_size=1)
    graph = graphistry.nodes(pl.scan_parquet(tmp_path / "n"), "id").edges(
        pl.scan_parquet(tmp_path / "e"), "s", "d", "eid",
    )
    with pytest.raises(HopLimitError, match="rehydration rows"):
        _run(graph, limits=HopLimits(max_edges=7, max_result_bytes=324))
