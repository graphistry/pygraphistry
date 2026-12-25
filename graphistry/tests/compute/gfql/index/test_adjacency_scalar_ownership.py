"""Adjacency probes preserve promoted identifiers and independent CSR outputs."""
import numpy as np
import pytest

from graphistry.Engine import Engine
from graphistry.compute.gfql.index.lookup import lookup_degree, lookup_edge_rows, lookup_node_rows
from graphistry.compute.gfql.index.registry import AdjacencyIndex, NodeIdIndex


@pytest.mark.parametrize("backend", ["numpy", "cupy"])
@pytest.mark.parametrize("key_dtype", ["int32", "uint32", "int64"])
@pytest.mark.parametrize("frontier", [[1], [8], [9], [2**32 + 1], [], [1, 8]])
def test_adjacency_probe_rows_promoted_ids_and_owned_outputs(backend, key_dtype, frontier):
    xp = np if backend == "numpy" else pytest.importorskip("cupy")
    keys = xp.asarray([0, 1, 8], dtype=key_dtype)
    positions = xp.asarray([2, 0, 3, 1], dtype=xp.int64)
    seeds = xp.asarray(frontier, dtype=xp.int64)
    index = AdjacencyIndex(
        kind="edge_out_adj", key_col="src", other_col="dst", edge_id_col=None,
        keys_sorted=keys, group_offsets=xp.asarray([0, 1, 3, 4], dtype=xp.int64),
        row_positions=positions, other_values=xp.asarray([5, 6, 7, 8]),
        backend=backend, engine=Engine.PANDAS if backend == "numpy" else Engine.CUDF,
    )
    rows, matched = lookup_edge_rows(index, seeds, xp)
    host = np.asarray if backend == "numpy" else xp.asnumpy
    expected_ids = [value for value in frontier if value in [0, 1, 8]]
    expected_rows = [row for value in expected_ids for row in {0: [2], 1: [0, 3], 8: [1]}[value]]
    np.testing.assert_array_equal(host(rows), expected_rows)
    np.testing.assert_array_equal(host(matched), expected_ids)
    assert matched.dtype == xp.promote_types(seeds.dtype, keys.dtype)
    if rows.size:
        rows[0] = 99
    if matched.size:
        matched[0] = 99
    np.testing.assert_array_equal(host(positions), [2, 0, 3, 1])
    np.testing.assert_array_equal(host(seeds), frontier)


_B = 2**53
_CASES = {  # name: (key dtype, keys, edges per key, query dtype, frontier)
    "real_wrong_rows_int64_keys": ("int64", [_B, _B + 1], [3, 1], "uint64", [_B + 1]),
    "real_wrong_rows_uint64_keys": ("uint64", [_B, _B + 1], [3, 1], "int64", [_B + 1]),
    "true_zero_hits": ("int64", [0, _B], [2, 1], "uint64", [0]),
    "masked_miss_uint64_query": ("int64", [0, _B], [2, 1], "uint64", [2**63]),
    "masked_miss_int64_query": ("uint64", [0, _B], [2, 1], "int64", [-1]),
    "narrow_signed_keys": ("int8", [-128, 0, 127], [1, 2, 1], "uint64", [128, 127, 255, 0]),
    "mixed_frontier_uint64_query": (
        "int64", [0, 5, 2**63 - 1], [2, 1, 3], "uint64", [5, 2**63, 0, 2**63 - 1, 7, 5],
    ),
    "mixed_frontier_int64_query": (
        "uint64", [0, 5, 2**63], [2, 1, 3], "int64", [5, -1, 0, 2**63 - 1, 7, 5],
    ),
    "lossless_widening": ("int64", [0, 5, 9], [2, 1, 3], "int32", [5, 0, 7, 5]),
    "lossless_widening_singleton": ("int64", [0, 5, 9], [2, 1, 3], "int32", [5]),
    "same_dtype": ("uint64", [0, _B + 1, 2**64 - 1], [2, 1, 3], "uint64", [2**64 - 1, _B, _B + 1]),
}


@pytest.mark.parametrize("backend", ["numpy", "cupy"])
@pytest.mark.parametrize("case", _CASES)
def test_lookups_keep_python_integer_ids_across_integer_dtypes(backend, case):
    xp = np if backend == "numpy" else pytest.importorskip("cupy")
    host = np.asarray if backend == "numpy" else xp.asnumpy
    engine = Engine.PANDAS if backend == "numpy" else Engine.CUDF
    key_dtype, keys, sizes, query_dtype, frontier = _CASES[case]
    offsets = [sum(sizes[:i]) for i in range(len(keys) + 1)]
    edges = AdjacencyIndex(
        kind="edge_out_adj", key_col="src", other_col="dst", edge_id_col=None,
        keys_sorted=xp.asarray(keys, dtype=key_dtype), group_offsets=xp.asarray(offsets),
        row_positions=xp.arange(offsets[-1]), other_values=xp.arange(offsets[-1]),
        backend=backend, engine=engine,
    )
    nodes = NodeIdIndex(
        key_col="id", keys_sorted=xp.asarray(keys, dtype=key_dtype),
        row_positions=xp.arange(len(keys) - 1, -1, -1), backend=backend, engine=engine,
        n_nodes=len(keys),
    )
    probe = xp.asarray(frontier, dtype=query_dtype)
    rows, matched = lookup_edge_rows(edges, probe, xp)
    want = []
    for q in frontier:
        want += [r for i, k in enumerate(keys) if k == q for r in range(*offsets[i : i + 2])]
    assert lookup_degree(edges, probe, xp) == len(want), case
    assert host(rows).tolist() == want, f"edge rows: {case}"
    assert host(matched).tolist() == [q for q in frontier if q in keys], f"ids: {case}"
    promoted = np.promote_types(key_dtype, query_dtype)
    assert matched.dtype == (np.dtype(query_dtype) if promoted.kind == "f" else promoted), case
    node_rows = host(lookup_node_rows(nodes, probe, xp)).tolist()
    assert node_rows == [len(keys) - 1 - keys.index(q) for q in frontier if q in keys], case
