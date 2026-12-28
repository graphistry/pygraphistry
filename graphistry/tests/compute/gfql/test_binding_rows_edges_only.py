"""engine='polars' on a graph with no node table: binding rows stay in Polars and match the same graph with its node table bound."""
import importlib

import pytest

import graphistry

pl = pytest.importorskip("polars")
engine_module = importlib.import_module("graphistry.Engine")

BIG = 2**60
SRC, DST = [8, 3, 8, 7, 5, 1], [5, 9, 6, 4, 0, 8]
CASES = {
    "int64": (SRC, DST, pl.Int64, pl.Int64),
    "int64 above 2**53": ([BIG + v for v in SRC], [BIG + v for v in DST], pl.Int64, pl.Int64),
    "uint64 above 2**63": ([2**63 + v for v in SRC], [2**63 + v for v in DST], pl.UInt64, pl.UInt64),
    "int32 and int64": (SRC, DST, pl.Int32, pl.Int64),
    "string": (["n%d" % v for v in SRC], ["n%d" % v for v in DST], pl.String, pl.String),
    "categorical": (["n%d" % v for v in SRC], ["n%d" % v for v in DST], pl.Categorical, pl.Categorical),
    "null endpoints": ([8, None, 8, 7, 5, 1], [5, 9, None, 4, 0, 8], pl.Int64, pl.Int64),
}
QUERIES = [
    "MATCH (a)-[e]->(b) RETURN a.id, b.id",
    "MATCH (a)-[e]->(b)-[f]->(c) RETURN a.id, c.id",
    "MATCH (a)-[*0..2]->(b) RETURN a.id, b.id",
    "MATCH (a)-[*1..2]->(b) RETURN DISTINCT b.id",
    "MATCH (a)-[e]->(b) WITH a, count(b) AS c RETURN a.id, c",
    "MATCH (a)-[e]->(b) WHERE NOT (b)-->() RETURN a.id",
]


def table(result):
    nodes = result._nodes.collect() if isinstance(result._nodes, pl.LazyFrame) else result._nodes
    return nodes.schema, nodes.rows()


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("query", QUERIES)
@pytest.mark.parametrize("case", list(CASES))
def test_edges_only_binding_rows_stay_in_polars(monkeypatch, case, query, lazy):
    src, dst, src_type, dst_type = CASES[case]
    edges = pl.DataFrame({"s": pl.Series(src, dtype=src_type), "d": pl.Series(dst, dtype=dst_type)})
    frame = edges.lazy() if lazy else edges
    ids = pl.Series("id", list(dict.fromkeys(src + dst)), dtype=dst_type)
    expected = table(graphistry.nodes(ids.to_frame(), "id").edges(frame, "s", "d").gfql(query, engine="polars"))

    conversions = []

    def counted(real):
        def call(*args, **kwargs):
            conversions.append(real.__name__)
            return real(*args, **kwargs)

        return call

    # counted, not refused: the binding builder turns an exception into "not supported", which would hide the reason
    monkeypatch.setattr(engine_module, "_polars_to_pandas_exact", counted(engine_module._polars_to_pandas_exact))
    monkeypatch.setattr(pl.DataFrame, "to_pandas", counted(pl.DataFrame.to_pandas))
    try:
        got = table(graphistry.edges(frame, "s", "d").gfql(query, engine="polars"))
    except NotImplementedError as error:
        got = error
    assert conversions == [], "a Polars frame was converted to pandas"
    assert got == expected
