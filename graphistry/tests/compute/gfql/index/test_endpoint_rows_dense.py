"""Dense lookup table and search build the same endpoint rows and decline the same graphs (#2906)."""
import numpy as np
import pytest

from graphistry.Engine import Engine
from graphistry.compute.gfql.index import build
from graphistry.tests.gpu_lanes import CUDF_LANE

pl = pytest.importorskip("polars")

HIGH = 2 ** 63
# name -> (node ids, src, dst, node dtype, edge dtype, dense)
CASES = {
    "contiguous": ([12, 10, 11, 13], [10, 13, 11], [11, 10, 10], "Int64", "Int64", True),
    "gaps": ([0, 1, 3, 4], [0, 4, 3], [1, 1, 0], "Int64", "Int64", True),
    "sparse": ([0, 1000, 10 ** 9], [10 ** 9, 0], [1000, 1000], "Int64", "Int64", False),
    "negative": ([-3, -5, -4], [-5, -3], [-4, -4], "Int64", "Int64", True),
    "uint64_above_2_63": ([HIGH + 7, HIGH + 5, HIGH + 6], [HIGH + 5, HIGH + 7], [HIGH + 6, HIGH + 6],
                          "UInt64", "UInt64", True),
    "uint_nodes_int_edges": ([0, 1, 2], [2, 0], [1, 1], "UInt64", "Int64", True),
    "large_int_nodes_uint_edges": ([2 ** 60, 2 ** 60 + 1, 2 ** 60 + 2, 2 ** 60 + 900], [2 ** 60 + 2, 2 ** 60 + 1],
                                   [2 ** 60 + 1, 2 ** 60 + 900], "Int64", "UInt64", False),
    "large_uint_nodes_int_edges": ([2 ** 60, 2 ** 60 + 1, 2 ** 60 + 2, 2 ** 60 + 900], [2 ** 60 + 2, 2 ** 60 + 1],
                                   [2 ** 60 + 1, 2 ** 60 + 900], "UInt64", "Int64", False),
    "one_node": ([7], [7, 7], [7, 7], "Int32", "Int64", True),
    "no_edges": ([1, 2], [], [], "Int64", "Int64", True),
}
MISSING = {
    "below": ([10, 11, 12], [9], "Int64", "Int64"),
    "above": ([10, 11, 12], [13], "Int64", "Int64"),
    "inside_a_gap": ([0, 1, 3], [2], "Int64", "Int64"),
    "beside_a_large_id": ([2 ** 60, 2 ** 60 + 2, 2 ** 60 + 900], [2 ** 60 + 1], "Int64", "UInt64"),
    "negative_against_unsigned": ([0, 1], [-1], "UInt64", "Int64"),
    "below_high_unsigned": ([HIGH + 5], [5], "UInt64", "Int64"),
}


def _fact(ids, src, dst, node_dtype, edge_dtype):
    nodes = pl.DataFrame({"id": pl.Series(ids, dtype=getattr(pl, node_dtype))})
    edges = pl.DataFrame({
        "s": pl.Series(src, dtype=getattr(pl, edge_dtype)),
        "d": pl.Series(dst, dtype=getattr(pl, edge_dtype)),
    })
    index = build.build_node_id_index(nodes, "id", Engine.POLARS)
    assert index is not None
    return build.build_endpoint_rows_fact(edges, nodes, "s", "d", index, Engine.POLARS)


@pytest.mark.parametrize("factor", [4, 0], ids=["table_allowed", "search_only"])
@pytest.mark.parametrize("name", sorted(CASES))
def test_endpoint_rows_name_the_node_row_of_every_endpoint(monkeypatch, name, factor):
    ids, src, dst, node_dtype, edge_dtype, dense = CASES[name]
    monkeypatch.setattr(build, "_DENSE_KEY_SPAN_FACTOR", factor)
    fact = _fact(ids, src, dst, node_dtype, edge_dtype)
    assert fact is not None
    row_of = {value: row for row, value in enumerate(ids)}
    assert fact.src_rows.tolist() == [row_of[value] for value in src]
    assert fact.dst_rows.tolist() == [row_of[value] for value in dst]
    assert fact.src_rows.dtype == (np.int32 if dense and factor else np.int64)


@pytest.mark.parametrize("factor", [4, 0], ids=["table_allowed", "search_only"])
@pytest.mark.parametrize("name", sorted(MISSING))
def test_endpoint_rows_decline_an_endpoint_with_no_node(monkeypatch, name, factor):
    ids, endpoint, node_dtype, edge_dtype = MISSING[name]
    monkeypatch.setattr(build, "_DENSE_KEY_SPAN_FACTOR", factor)
    assert _fact(ids, endpoint, endpoint, node_dtype, edge_dtype) is None


def test_endpoint_rows_decline_a_non_integer_endpoint():
    assert _fact([1, 2], [1.0], [2.0], "Int64", "Float64") is None


@pytest.mark.skipif(not CUDF_LANE, reason="cuDF lane off: set TEST_CUDF=1")
def test_dense_row_table_helpers_on_cupy():
    cp = pytest.importorskip("cupy")
    keys = cp.asarray([HIGH + 5, HIGH + 7], dtype=cp.uint64)
    first, last, has_gaps, table = build._dense_row_table(keys, cp.asarray([1, 0]), 2, cp)
    assert (first, last, has_gaps) == (HIGH + 5, HIGH + 7, True)
    assert table.tolist() == [1, -1, 0]
    assert build._key_offsets(keys, first, cp).tolist() == [0, 2]
