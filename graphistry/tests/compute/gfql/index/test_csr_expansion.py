"""CSR expansion follows the requested order even for backward jumps."""
from unittest.mock import patch

import numpy as np
import pytest

from graphistry.compute.gfql.index import lookup
from graphistry.compute.gfql.index.lookup import csr_gather_rows, lookup_edge_rows
from graphistry.compute.gfql.index.registry import AdjacencyIndex
from graphistry.Engine import Engine


@pytest.fixture(params=["numpy", "cupy"])
def xp(request):
    return np if request.param == "numpy" else pytest.importorskip("cupy")


@pytest.mark.parametrize("dtype", ["int64", "narrow"])
@pytest.mark.parametrize("starts,counts", [
    ([], []), ([9], [4]), ([9, 0, 9, 2], [4, 2, 4, 7]),
    ([8, 7, 6, 5], [1, 1, 1, 1]), ([2**31 - 3, 0], [3, 1]),
])
def test_exact_positions(xp, dtype, starts, counts):
    if dtype == "narrow":
        dtype = "int32" if xp is np else "uint32"
    first = xp.asarray(starts, dtype=dtype)
    sizes = xp.asarray(counts, dtype=dtype)
    with patch.object(lookup, "_expand_ranges_cupy", wraps=lookup._expand_ranges_cupy) as gpu:
        actual = lookup._expand_ranges(first, sizes, sum(counts), xp)
    assert gpu.call_count == int(xp is not np)
    assert isinstance(actual, xp.ndarray) and actual.dtype == xp.int64
    assert actual.tolist() == [i for a, n in zip(starts, counts) for i in range(a, a + n)]
    assert first.tolist() == starts and sizes.tolist() == counts


def test_large_offsets_keep_low_bits(xp):
    starts = xp.asarray([2**63 - 4, 1, 2**53 + 1], dtype=xp.int64)
    counts = xp.asarray([2, 1, 1], dtype=xp.int64)
    assert lookup._expand_ranges(starts, counts, 4, xp).tolist() == [
        2**63 - 4, 2**63 - 3, 1, 2**53 + 1,
    ]


def test_both_lookup_callers(xp):
    index = AdjacencyIndex(
        kind="edge_out_adj", key_col="src", other_col="dst", edge_id_col=None,
        keys_sorted=xp.asarray([0, 1, 8]), group_offsets=xp.asarray([0, 1, 3, 4]),
        row_positions=xp.asarray([2, 0, 3, 1]), other_values=xp.asarray([5, 6, 7, 8]),
        backend=xp.__name__, engine=Engine.PANDAS if xp is np else Engine.CUDF,
    )
    probes = xp.asarray([8, 5, 0, 1, 0])
    rows, matched = lookup_edge_rows(index, probes, xp)
    assert matched.tolist() == [8, 0, 1, 0]
    assert rows.tolist() == [1, 2, 0, 3, 2]
    assert csr_gather_rows(index, probes, xp).tolist() == [1, 2, 0, 3, 2]


@pytest.mark.parametrize("widths", [[], [1], [4, 1, 3], [1, 2, 1, 5]])
def test_jump_arithmetic_against_group_slices(widths):
    """Exercise the GPU algorithm on CPU CI using unsigned CSR offsets."""
    groups = []
    for width in widths:
        start = sum(map(len, groups))
        groups.append(list(range(start, start + width)))
    # Probe every group backwards, then repeat the first group.
    probes = list(reversed(groups)) + groups[:1]
    starts = np.array([group[0] for group in probes], dtype=np.uint32)
    counts = np.array(list(map(len, probes)), dtype=np.uint32)
    expected = [row for group in probes for row in group]
    positions = lookup._expand_ranges_cupy(starts, counts, len(expected), np)
    assert positions.dtype == np.int64
    assert positions.tolist() == expected
