"""Indexed degrees compare Int64 and UInt64 ids exactly above 2**53."""
import numpy as np
import pandas as pd
import pytest

import graphistry
from graphistry.Engine import Engine
from graphistry.compute.gfql.index import get_registry
from graphistry.compute.gfql.index.degrees import degrees_from_index
from graphistry.tests.gpu_lanes import CUDF_LANE

BIG = 2 ** 53  # BIG and BIG + 1 are one float64
NODES = [BIG, BIG + 1, 7]
SRC, DST = [BIG, BIG, 7], [7, 7, BIG + 1]
IN_DEGREE, OUT_DEGREE = [0, 1, 2], [2, 0, 1]
DTYPES = [("int64", "uint64"), ("uint64", "int64"), ("int64", "int64")]


def _graph(engine, node_dtype, edge_dtype):
    nodes = pd.DataFrame({"id": np.array(NODES, dtype=node_dtype)})
    edges = pd.DataFrame({"s": np.array(SRC, dtype=edge_dtype), "d": np.array(DST, dtype=edge_dtype)})
    if engine == "polars":
        pl = pytest.importorskip("polars")
        nodes, edges = pl.from_pandas(nodes), pl.from_pandas(edges)
    elif engine == "cudf":
        if not CUDF_LANE:
            pytest.skip("cudf tests need TEST_CUDF=1")
        import cudf
        nodes, edges = cudf.from_pandas(nodes), cudf.from_pandas(edges)
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


@pytest.mark.parametrize("node_dtype, edge_dtype", DTYPES)
@pytest.mark.parametrize("engine", ["pandas", "polars", "cudf"])
def test_degrees_from_index_keep_big_ids_apart(engine, node_dtype, edge_dtype):
    g = _graph(engine, node_dtype, edge_dtype).gfql_index_edges(engine=engine)
    out = degrees_from_index(get_registry(g), g._nodes, "id", g._edges, ("s", "d"), Engine(engine))
    assert out is not None, "the index path must serve, or this proves nothing"
    in_degree, out_degree = out
    assert in_degree.tolist() == IN_DEGREE
    assert out_degree.tolist() == OUT_DEGREE


@pytest.mark.parametrize("node_dtype, edge_dtype", DTYPES)
def test_get_degrees_with_an_index_keeps_big_ids_apart(node_dtype, edge_dtype):
    out = _graph("pandas", node_dtype, edge_dtype).gfql_index_edges(engine="pandas").get_degrees()._nodes
    assert out["degree_in"].tolist() == IN_DEGREE
    assert out["degree_out"].tolist() == OUT_DEGREE
