"""A prepared reader owns the snapshot, restores scan order and gathers typed properties."""

from concurrent.futures import CancelledError
from dataclasses import replace
from threading import Event
from time import monotonic
from unittest.mock import patch

import numpy as np
import pytest

import graphistry
from graphistry.Engine import Engine
from graphistry.compute.gfql.hop_limits import HopLimitError, HopLimits
from graphistry.compute.gfql.index import get_registry
from graphistry.compute.gfql.index.engine_arrays import take_rows
from graphistry.compute.gfql.index.registry import AdjacencyIndex, EDGE_OUT_ADJ
from graphistry.compute.gfql.lazy.engine.polars.hop_parquet import _check_running

pl = pytest.importorskip("polars")


def _build(table):
    g = graphistry.edges(table, "s", "d", "e").gfql_index_edges("forward", engine="polars")
    index = get_registry(g).get_valid(EDGE_OUT_ADJ, table, ("s", "d"), Engine.POLARS)
    assert isinstance(index, AdjacencyIndex) and index.source_ref is table
    return g, index


def _rows(index, frontier, cap=100, budget=4096, check=lambda: None):
    from graphistry.compute.gfql.index.bounded import _try_bounded_forward_rows

    return _try_bounded_forward_rows(
        index,
        frontier,
        max_edges=cap,
        workspace_bytes=budget,
        check_running=check,
    )


@pytest.mark.parametrize("clustered", [False, True])
def test_parallel_links_match_scan_across_files(tmp_path, clustered):
    table = pl.DataFrame(
        {
            "s": [8, 2, 8],
            "d": [5, 2, 5],
            "e": pl.Series([91, 2**63 + 1, 17], dtype=pl.UInt64),
            "label": ["first", "loop", None],
        }
    )
    if clustered:
        table = table[[1, 0, 2]]
    files = [tmp_path / "z.parquet", tmp_path / "a.parquet"]
    for part, path in zip((table.head(2), table.tail(1)), files):
        part.write_parquet(path, row_group_size=1)
    edges = pl.read_parquet(files)
    graph, index = _build(edges)
    assert index.keys_sorted.tolist() == [2, 8]
    assert index.group_offsets.tolist() == [0, 1, 3]
    assert _rows(index, np.array([7], dtype=np.int64), cap=0).size == 0
    rows = _rows(index, np.array([8, 7, 8], dtype=np.int64), cap=2)
    rows.sort()
    assert rows.tolist() == ([1, 2] if clustered else [0, 2])
    actual = take_rows(edges, rows, Engine.POLARS)
    scan = pl.scan_parquet(files).filter(pl.col("s") == 8).collect()
    assert actual.schema == scan.schema and actual.equals(scan)
    assert actual["e"].to_list() == [91, 17] and actual["label"].to_list() == ["first", None]
    registry = get_registry(graph)
    assert registry.get_valid(EDGE_OUT_ADJ, pl.read_parquet(files[::-1]), ("s", "d"), Engine.POLARS) is None
    assert registry.get_valid(EDGE_OUT_ADJ, edges, ("d", "s"), Engine.POLARS) is None
    edges.vstack(edges.head(1), in_place=True)
    assert _rows(index, np.array([8], dtype=np.int64)) is None


@pytest.mark.parametrize("dtype", [np.int32, np.uint32, np.int64, np.uint64])
def test_exact_candidates_precede_target_and_identity_checks(dtype):
    lo, hi = int(np.iinfo(dtype).min), int(np.iinfo(dtype).max)
    keys = pl.Series(np.array([hi, lo, 4, hi, lo, 7, hi, 1], dtype=dtype))
    table = pl.DataFrame(
        {
            "s": keys.scatter([7], None),
            "d": pl.Series([hi, 77, 1, 4, None, 4, 4, lo], dtype=keys.dtype),
            "e": pl.Series([2**64 - 1, 9, 4, None, 9, 3, 9, 0], dtype=pl.UInt64),
        }
    )
    _, index = _build(table)
    probes = np.array([hi, lo, hi, 5], dtype=dtype)
    expected = [i for i, (s, d, _) in enumerate(table.rows()) if s in probes.tolist() and d is not None]
    rows = _rows(index, probes, cap=4)
    assert rows.dtype == np.int64 and sorted(rows.tolist()) == expected == [0, 1, 3, 6]
    assert probes.tolist() == [hi, lo, hi, 5]


@pytest.fixture
def sample():
    return _build(
        pl.DataFrame({"s": [4, 1, 4, 3, 8], "d": [2, 1, 2, 5, 2], "e": [8, 3, 7, 9, 1], "t": ["a", "b", "b", "b", "a"]})
    )


def test_reader_can_sort_without_mutating_index(sample):
    _, index = sample
    positions = index.row_positions.copy()
    positions[2:4] = [2, 0]
    original = positions.copy()
    index = replace(index, row_positions=positions)
    for seeds, want in [([4], [2, 0]), ([3, 4], [3, 2, 0]), ([1, 4], [1, 2, 0])]:
        rows = _rows(index, np.array(seeds, dtype=np.int64))
        assert rows.flags.owndata and rows.flags.writeable
        assert rows.tolist() == want
        rows.sort()
        assert not np.shares_memory(rows, positions)
        np.testing.assert_array_equal(positions, original)


def test_probe_budget_covers_misses(sample):
    _, index = sample
    _, empty = _build(index.source_ref.clear())
    assert _rows(empty, np.array([1], dtype=np.int64), budget=0).size == 0
    assert _rows(index, np.empty(0, dtype=np.int64), budget=0).size == 0
    probes = np.arange(1000, 5000, dtype=np.int64)
    assert _rows(index, probes, budget=-1) is None
    with pytest.raises(ValueError, match="max_edges"):
        _rows(index, probes, cap=-1)
    with patch("graphistry.compute.gfql.index.bounded._csr_hit_positions", side_effect=AssertionError):
        assert _rows(index, probes, budget=32 * probes.size - 1) is None
    assert _rows(index, probes, budget=32 * probes.size).size == 0


def test_hub_declines_before_allocation():
    n = 131_072
    _, index = _build(
        pl.DataFrame({"s": np.zeros(n, dtype=np.int64), "d": np.arange(n, dtype=np.int64), "e": np.arange(n, dtype=np.int64)})
    )
    frontier = np.array([0], dtype=np.int64)
    needed = 32 + 8 * n
    with patch("graphistry.compute.gfql.index.bounded._expand", side_effect=AssertionError):
        assert _rows(index, frontier, cap=n, budget=needed - 1) is None
        with pytest.raises(HopLimitError, match="max_edges in frontier scan"):
            _rows(index, frontier, cap=n - 1, budget=32)
    np.testing.assert_array_equal(_rows(index, frontier, cap=n, budget=needed), np.arange(n, dtype=np.int64))


def test_disjoint_range_budget_and_failure(sample):
    _, index = sample
    probes = np.array([4, 1], dtype=np.int64)
    needed = 48 * 2 + 16 * 3
    with patch("graphistry.compute.gfql.index.bounded._expand", side_effect=AssertionError):
        assert _rows(index, probes, budget=needed - 1) is None
    assert sorted(_rows(index, probes, budget=needed)) == [0, 1, 2]
    with patch("graphistry.compute.gfql.index.bounded._expand", side_effect=MemoryError):
        with pytest.raises(MemoryError):
            _rows(index, probes)


def test_ineligible_and_malformed_indexes(sample):
    g, index = sample
    typed = g.gfql_index_edges("forward", type_column="t", type_values=["a"], engine="polars")
    subset = get_registry(typed).typed_adjacencies[("t", "a", EDGE_OUT_ADJ)]
    assert _rows(subset, np.array([4], dtype=np.int64)) is None
    f = np.array([1], dtype=np.int64)
    for change in (
        dict(kind="edge_in_adj"),
        dict(backend="cupy"),
        dict(engine=Engine.POLARS_GPU),
        dict(group_offsets=index.group_offsets.astype(np.uint32)),
        dict(source_ref=None),
        dict(keys_sorted=index.keys_sorted[::-1]),
    ):
        assert _rows(replace(index, **change), f) is None
    for invalid in (
        f.astype(np.int32),
        f.astype(np.uint64),
        np.arange(4, dtype=np.int64)[::2],
        f.astype(float),
        f[:, None],
        np.ma.array(f, mask=True),
    ):
        assert _rows(index, invalid) is None
    for change in (
        dict(group_offsets=np.array([0, 1, 1, 4, 5], dtype=np.int64)),
        dict(n_keys=5),
        dict(row_positions=np.array([1, 3, 2, 0, 5], dtype=np.int64)),
    ):
        with pytest.raises(ValueError, match="adjacency"):
            _rows(replace(index, **change), np.array([1, 3, 4, 8], dtype=np.int64))


def test_timeout_and_mid_step_cancellation(sample):
    _, index = sample
    event = Event()
    limits = HopLimits(cancel_event=event)
    probes = np.array([4, 8], dtype=np.int64)
    with pytest.raises(HopLimitError, match="timeout_seconds"):
        _rows(index, probes, check=lambda: _check_running(limits, monotonic() - 1))
    deadline = monotonic() + 60
    checks = []

    def check():
        checks.append(True)
        if len(checks) == 2:
            event.set()
        _check_running(limits, deadline)

    with patch("graphistry.compute.gfql.index.bounded._expand", side_effect=AssertionError):
        with pytest.raises(CancelledError):
            _rows(index, probes, check=check)
