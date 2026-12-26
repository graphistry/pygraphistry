"""Explicit engine='pandas' serves same-path WHERE on Polars input like AUTO does (#2758).

Compared integers beyond +/-2**53 are declined: the same-path executor compares them as
float64, where neighbours merge and a valid match would be dropped silently.
"""
import pandas as pd
import pytest

import graphistry
from graphistry import e_forward, n
from graphistry.compute.gfql.same_path_types import col, compare

pl = pytest.importorskip("polars")

BIG = 2 ** 53
CYPHER = "MATCH (a)-[r]->(b) WHERE a.v < b.v RETURN a.id AS a, b.id AS b"
NATIVE_WHERE = [compare(col("a", "v"), "<", col("b", "v"))]


def _graph(ids, values, id_dtype=pl.Int64, lazy=False):
    # path ids[0] -> ids[1] -> ids[2]
    nodes = pl.DataFrame({"id": ids, "v": values}, schema={"id": id_dtype, "v": pl.Int64})
    edges = pl.DataFrame({"src": ids[:2], "dst": ids[1:]}, schema={"src": id_dtype, "dst": id_dtype})
    if lazy:
        nodes, edges = nodes.lazy(), edges.lazy()
    return graphistry.nodes(nodes, "id").edges(edges, "src", "dst")


def _cypher_pairs(g, engine="pandas"):
    rows = g.gfql(CYPHER, engine=engine)._nodes
    return sorted((int(x), int(y)) for x, y in zip(rows["a"], rows["b"]))


def _native_pairs(g):
    out = g.gfql([n(name="a"), e_forward(name="r"), n(name="b")], engine="pandas", where=NATIVE_WHERE)
    assert isinstance(out._edges, pd.DataFrame)
    return sorted((int(x), int(y)) for x, y in zip(out._edges["src"], out._edges["dst"]))


IDS = [BIG + 1, BIG + 2, BIG + 3]  # ids above 2**53 are join keys, not compared, and stay exact
CASES = [
    # values, expected pairs
    pytest.param([1, 2, 1], [(IDS[0], IDS[1])], id="match"),
    pytest.param([2, 1, 1], [], id="no-match"),
    pytest.param([1, 2, None], [(IDS[0], IDS[1])], id="nullable-match"),
    pytest.param([None, 2, 1], [], id="nullable-no-match"),
    pytest.param([BIG - 1, BIG, BIG - 1], [(IDS[0], IDS[1])], id="at-2**53"),
    pytest.param([-BIG, 1 - BIG, -BIG], [(IDS[0], IDS[1])], id="at-minus-2**53"),
]


@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
@pytest.mark.parametrize("id_dtype", [pl.Int64, pl.UInt64])
@pytest.mark.parametrize("values,expected", CASES)
def test_explicit_pandas_gives_exact_pairs_on_polars_input(values, expected, id_dtype, lazy):
    g = _graph(IDS, values, id_dtype, lazy)
    assert _cypher_pairs(g) == expected
    assert _native_pairs(g) == expected


@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
@pytest.mark.parametrize(
    "values",
    [
        pytest.param([BIG, BIG + 1, BIG], id="above-2**53"),
        pytest.param([BIG, BIG + 2, BIG], id="above-2**53-representable"),
        pytest.param([-BIG - 1, -BIG, -BIG - 1], id="below-minus-2**53"),
        pytest.param([BIG, BIG + 1, None], id="nullable-above-2**53"),
    ],
)
def test_explicit_pandas_declines_compared_integers_beyond_2_53(values, lazy):
    g = _graph([1, 2, 3], values, lazy=lazy)
    with pytest.raises(NotImplementedError, match=r"column 'v' with integers beyond \+/-2\*\*53"):
        g.gfql(CYPHER, engine="pandas")
    with pytest.raises(NotImplementedError, match=r"column 'v' with integers beyond \+/-2\*\*53"):
        _native_pairs(g)


def test_edge_column_beyond_2_53_is_declined():
    g = graphistry.nodes(pl.DataFrame({"id": [1, 2], "v": [1, 2]}), "id").edges(
        pl.DataFrame({"src": [1], "dst": [2], "w": [BIG + 1]}), "src", "dst"
    )
    with pytest.raises(NotImplementedError, match=r"edges column 'w'"):
        g.gfql("MATCH (a)-[r]->(b) WHERE r.w > a.v RETURN a.id AS a", engine="pandas")


def test_auto_still_matches_explicit_pandas():
    g = _graph(IDS, [1, 2, 1])
    assert _cypher_pairs(g, engine="auto") == _cypher_pairs(g) == [(IDS[0], IDS[1])]


def test_explicit_polars_still_declines_same_path_where():
    with pytest.raises(NotImplementedError, match="same-path"):
        _graph(IDS, [1, 2, 1]).gfql(CYPHER, engine="polars")


def _counted_lazy(frame):
    plugins = pytest.importorskip("polars.io.plugins")
    count = {"reads": 0}

    def source(with_columns, predicate, n_rows, batch_size):
        count["reads"] += 1
        out = frame if with_columns is None else frame.select(with_columns)
        out = out if predicate is None else out.filter(predicate)
        yield out if n_rows is None else out.head(n_rows)

    return plugins.register_io_source(source, schema=frame.schema), count


@pytest.mark.parametrize("v_dtype", [pl.Int64, pl.Int32, pl.Float64])
def test_the_integer_guard_adds_no_read_of_lazy_input(v_dtype):
    nodes = pl.DataFrame({"id": [1, 2, 3], "v": [1, 2, 3]}, schema={"id": pl.Int64, "v": v_dtype})
    edges = pl.DataFrame({"src": [1, 2], "dst": [2, 3]})
    lazy_nodes, node_reads = _counted_lazy(nodes)
    lazy_edges, edge_reads = _counted_lazy(edges)
    g = graphistry.nodes(lazy_nodes, "id").edges(lazy_edges, "src", "dst")
    assert _cypher_pairs(g) == [(1, 2), (2, 3)]
    # same reads as an uncompared float column: one read for the conversion beside the
    # node dtype read Cypher compile already makes; the bounds check reads nothing more
    assert (node_reads["reads"], edge_reads["reads"]) == (2, 1)

