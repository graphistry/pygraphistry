"""get_topological_levels() finishes on null node ids. A drop_nodes call limit stops a regression from looping forever."""
import pandas as pd
import pytest

import graphistry
from graphistry.compute.ast import call
from graphistry.compute.ComputeMixin import ComputeMixin
from graphistry.tests.gpu_lanes import CUDF_LANE

DTYPES = ["Int64", "UInt64", "Int32", "float64", "int64[pyarrow]"]
# name: (node ids or None for no node table, edge sources, edge destinations, expected levels of the non-null ids)
CHAIN = {10: 0, 11: 1, 12: 2}
SHAPES = {
    "no null": ([10, 11, 12], [10, 11], [11, 12], CHAIN),
    "one null node": ([10, 11, 12, None], [10, 11], [11, 12], CHAIN),
    "two null nodes": ([10, 11, 12, None, None], [10, 11], [11, 12], CHAIN),
    "only null nodes": ([None, None], [], [], {}),
    "null node, null endpoints": ([10, 11, None], [10, None], [11, None], {10: 0, 11: 1}),
    "no node table, null destination": (None, [10, 11], [11, None], {10: 0, 11: 1}),
}


class Looping(BaseException):
    pass


@pytest.fixture
def passes(monkeypatch):
    real, seen = ComputeMixin.drop_nodes, []

    def drop_nodes(self, nodes):
        seen.append(len(nodes))
        if len(seen) > 10:
            raise Looping(seen)
        return real(self, nodes)

    monkeypatch.setattr(ComputeMixin, "drop_nodes", drop_nodes)
    return seen


def graph(ids, src, dst, dtype):
    if "pyarrow" in dtype:
        pytest.importorskip("pyarrow")

    def column(values):
        return pd.Series(pd.array(values, dtype=dtype))

    g = graphistry.edges(pd.DataFrame({"s": column(src), "d": column(dst)}), "s", "d")
    return g if ids is None else g.nodes(pd.DataFrame({"id": column(ids)}), "id")


def split_levels(nodes):
    rows = [(i, int(level)) for i, level in zip(nodes["id"], nodes["level"])]
    return {int(i): level for i, level in rows if not pd.isna(i)}, [level for i, level in rows if pd.isna(i)]


@pytest.mark.parametrize("allow_cycles", [True, False])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("name", SHAPES)
def test_finishes_with_null_ids(passes, name, dtype, allow_cycles):
    ids, src, dst, want = SHAPES[name]
    out = graph(ids, src, dst, dtype).get_topological_levels(allow_cycles=allow_cycles)._nodes
    levels, null_levels = split_levels(out)
    assert levels == want
    assert set(null_levels) <= {0}


@pytest.mark.parametrize("remove_self_loops", [True, False])
@pytest.mark.parametrize("dtype", DTYPES)
def test_cycle_with_a_null_node(passes, dtype, remove_self_loops):
    g = graph([10, 11, 12, None], [10, 11, 12], [11, 12, 10], dtype)
    out = g.get_topological_levels(warn_cycles=False, remove_self_loops=remove_self_loops)._nodes
    levels, null_levels = split_levels(out)
    assert sorted(levels) == [10, 11, 12] and null_levels == [0]
    with pytest.raises(ValueError, match="Cyclic graph"):
        g.get_topological_levels(allow_cycles=False, remove_self_loops=remove_self_loops)


def test_gfql_call_finishes(passes):
    g = graph([10, 11, 12, None], [10, 11], [11, 12], "Int64")
    levels, null_levels = split_levels(g.gfql([call("get_topological_levels")], engine="pandas")._nodes)
    assert levels == CHAIN and null_levels == [0]


def test_a_pass_that_removes_nothing_is_an_error(monkeypatch):
    seen = []

    def drop_nothing(self, nodes):
        seen.append(len(nodes))
        if len(seen) > 1:
            raise Looping(seen)
        return self

    monkeypatch.setattr(ComputeMixin, "drop_nodes", drop_nothing)
    with pytest.raises(ValueError, match="removed no node"):
        graph([10, 11], [10], [11], "Int64").get_topological_levels()


@pytest.mark.skipif(not CUDF_LANE, reason="cudf tests need TEST_CUDF=1")
def test_cudf_finishes_with_a_null_node(passes):
    cudf = pytest.importorskip("cudf")
    nodes = cudf.DataFrame({"id": cudf.Series([10, 11, 12, None], dtype="int64")})
    edges = cudf.DataFrame({"s": [10, 11], "d": [11, 12]})
    out = graphistry.nodes(nodes, "id").edges(edges, "s", "d").get_topological_levels()._nodes
    levels, null_levels = split_levels(out.to_arrow().to_pandas())
    assert levels == CHAIN and null_levels == [0]


NULL_SHAPES = {
    "interleaved": [None, 1, None, 2, 3, None],
    "all": [None, None, None, None],
    "mixed": [None, 1, float("nan"), 2, 3, pd.NA],
}


@pytest.mark.parametrize("name,dtype", [(n, t) for n in ("interleaved", "all") for t in DTYPES + ["object"]] + [("mixed", "object")])
def test_null_rows_keep_their_count_order_and_payload(passes, name, dtype):
    """A custom id column, a repeated frame index and, for ``object``, several spellings of null."""
    if "pyarrow" in dtype:
        pytest.importorskip("pyarrow")
    ids = NULL_SHAPES[name]
    links = [] if name == "all" else [1, 2]
    nodes = pd.DataFrame({"k": pd.Series(ids, dtype=dtype), "seq": range(len(ids))})
    nodes.index = [7] * len(ids)
    edges = pd.DataFrame({"s": pd.Series(links, dtype=dtype), "d": pd.Series([x + 1 for x in links], dtype=dtype)})
    out = graphistry.nodes(nodes, "k").edges(edges, "s", "d").get_topological_levels(level_col="depth")._nodes
    assert out["seq"].tolist() == list(range(len(ids)))
    assert out["depth"].tolist() == [0 if pd.isna(x) else x - 1 for x in ids]


def test_repeated_non_null_ids_are_left_as_before(passes):
    """Each row of a repeated id still comes back once per row of that id; only null rows changed."""
    out = graph([10, 10, None, None, 11], [10], [11], "Int64")
    levels = out.nodes(out._nodes.assign(seq=range(5)), "id").get_topological_levels()._nodes
    assert levels["seq"].tolist() == [0, 0, 1, 1, 2, 3, 4]
