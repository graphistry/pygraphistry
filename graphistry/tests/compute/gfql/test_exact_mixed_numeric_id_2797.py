"""#2797: exact mixed numeric ID equality across GFQL scans and indexes.

Int64 ids above 2**53 must not be widened to float64 by a float predicate
(scan returned every neighbour, the node-id index returned the wrong row),
and float ids must not match a non-representable integer predicate.
Expected tags are the Python scalar-equality oracle, written as literals.
"""

import warnings

import pandas as pd
import pytest

import graphistry
from graphistry.compute.ast import e_forward, n

pl = pytest.importorskip("polars")

IDS = [9007199254740995, 9007199254740996, 9007199254740997]
EXACT_FLOAT = 9007199254740996.0  # the middle id, exactly representable


def _graph(engine, float_ids=False):
    if float_ids:
        ids = [float(i) for i in IDS]  # all collapse to EXACT_FLOAT
        nodes = pd.DataFrame({"id": pd.Series(ids, dtype="float64"), "tag": [1, 2, 3]})
        edges = pd.DataFrame({"s": ids, "d": ids[1:] + ids[:1]})
    else:
        nodes = pd.DataFrame({"id": pd.Series(IDS, dtype="int64"), "tag": [1, 2, 3]})
        edges = pd.DataFrame({
            "s": pd.Series(IDS, dtype="int64"),
            "d": pd.Series(IDS[1:] + IDS[:1], dtype="int64"),
        })
    if engine == "polars":
        nodes, edges = pl.from_pandas(nodes), pl.from_pandas(edges)
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


def _tags(out, engine):
    nodes = out._nodes
    values = nodes["tag"].to_list() if engine == "polars" else nodes["tag"].tolist()
    return sorted(values)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("indexed", [False, True])
@pytest.mark.parametrize(("predicate", "expected"), [
    (EXACT_FLOAT, [2]),
    (9007199254740996, [2]),
    (9007199254740995.0, [2]),  # rounds to EXACT_FLOAT as a float literal
    (9007199254740996.5, [2]),  # float literal itself rounds to EXACT_FLOAT
    (1.5, []),  # fractional control: no integer equals it
    ([EXACT_FLOAT], [2]),
    ([9007199254740995, EXACT_FLOAT], [1, 2]),
    ([1.5, 9007199254740997], [3]),
])
def test_int_ids_float_predicate_exact(engine, indexed, predicate, expected):
    g = _graph(engine)
    if indexed:
        g = g.gfql_index_all(engine=engine)
    assert _tags(g.gfql([n({"id": predicate})], engine=engine), engine) == expected


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("indexed", [False, True])
def test_int_ids_float_predicate_one_hop(engine, indexed):
    g = _graph(engine)
    if indexed:
        g = g.gfql_index_all(engine=engine)
    out = g.gfql([n({"id": EXACT_FLOAT}), e_forward(), n()], engine=engine)
    assert _tags(out, engine) == [2, 3]


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("indexed", [False, True])
@pytest.mark.parametrize(("predicate", "expected"), [
    (9007199254740996, [1, 2, 3]),  # every float id IS this value
    (9007199254740997, []),  # not representable; must not round to a match
    (9007199254740995, []),
    ([9007199254740997], []),
    ([9007199254740996, 9007199254740997], [1, 2, 3]),
])
def test_float_ids_int_predicate_exact(engine, indexed, predicate, expected):
    g = _graph(engine, float_ids=True)
    if indexed:
        g = g.gfql_index_all(engine=engine)
    assert _tags(g.gfql([n({"id": predicate})], engine=engine), engine) == expected


def test_align_query_mixed_numeric_masks_inexact():
    import numpy as np

    from graphistry.compute.gfql.index.lookup import _align_query

    keys = np.array(IDS, dtype="int64")
    values, _, in_range = _align_query(
        np.array([EXACT_FLOAT, 1.5, float("inf")]), keys, np
    )
    assert values.tolist() == [9007199254740996, 1, 0]  # 1.5 cast, masked by in_range
    assert in_range.tolist() == [True, False, False]

    float_keys = np.array([EXACT_FLOAT], dtype="float64")
    values, _, in_range = _align_query(
        np.array([9007199254740996, 9007199254740997], dtype="int64"), float_keys, np
    )
    assert values.tolist() == [EXACT_FLOAT, 0.0]
    assert in_range.tolist() == [True, False]


def test_ids_to_key_array_mixed_numeric_drops_inexact():
    import numpy as np

    from graphistry.compute.chain_fast_paths import _ids_to_key_array

    keys = np.array(IDS, dtype="int64")
    out = _ids_to_key_array([EXACT_FLOAT, 1.5], keys, np)
    assert out.tolist() == [9007199254740996]

    float_keys = np.array([EXACT_FLOAT], dtype="float64")
    out = _ids_to_key_array(
        np.array([9007199254740996, 9007199254740997], dtype="int64"), float_keys, np
    )
    assert out.tolist() == [EXACT_FLOAT]


def test_exact_mixed_numeric_overflow_and_float32():
    from graphistry.compute.filter_by_dict import _exact_mixed_numeric_eq

    floats = pd.Series([1.0, 2.0], dtype="float64")
    assert _exact_mixed_numeric_eq(floats, 10**400).tolist() == [False, False]
    float32 = pd.Series([16777216.0, 16777218.0], dtype="float32")
    assert _exact_mixed_numeric_eq(float32, 16777217).tolist() == [False, False]
    assert _exact_mixed_numeric_eq(float32, 16777216).tolist() == [True, False]


def _tags_for(nodes, predicate, engine):
    frame = pd.DataFrame(nodes)
    if engine == "polars":
        frame = pl.from_pandas(frame)
    return _tags(graphistry.nodes(frame, "k").gfql([n(predicate)], engine=engine), engine)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("members, expected", [([16777217.0], []), ([1e39], []), ([16777216.0], [0]), ([16777217], [])])
def test_float32_list_members_are_dropped_not_rounded(engine, members, expected):
    nodes = {"k": [0, 1], "x": pd.Series([16777216.0, float("inf")], dtype="float32"), "tag": [0, 1]}
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert _tags_for(nodes, {"x": members}, engine) == expected


@pytest.mark.parametrize(
    "query_dtype, query, key_dtype, key",
    [("int64", 2**63 - 1, "float64", 2.0**63), ("uint64", 2**64 - 1, "float64", 2.0**64), ("int32", 2**31 - 1, "float32", 2.0**31)],
)
def test_integer_query_that_rounds_out_of_range_matches_no_float_key(query_dtype, query, key_dtype, key):
    import numpy as np

    from graphistry.compute.chain_fast_paths import _ids_to_key_array
    from graphistry.compute.gfql.index.lookup import _align_query

    values, keys = np.array([query], dtype=query_dtype), np.array([key], dtype=key_dtype)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        _, _, in_range = _align_query(values, keys, np)
        assert in_range.tolist() == [False]
        assert _ids_to_key_array(values, keys, np).tolist() == []


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_numpy_scalar_predicates_are_exact(engine):
    import numpy as np

    ints = {"k": IDS, "tag": [1, 2, 3]}
    assert _tags_for(ints, {"k": np.float64(EXACT_FLOAT)}, engine) == [2]
    assert _tags_for(ints, {"k": np.float64(1.5)}, engine) == []
    assert _tags_for(ints, {"k": np.float64(float(2**63))}, engine) == []


@pytest.mark.parametrize(
    "values, predicate",
    [([1, 0], 1.0), ([1, 0], [1.0]), ([1.0, 0.0], 1), ([1.0, 0.0], [1])],
    ids=["int-scalar", "int-list", "float-scalar", "float-list"],
)
def test_sparse_columns_keep_native_comparison(values, predicate):
    nodes = {"k": [0, 1], "x": pd.arrays.SparseArray(values), "tag": [0, 1]}
    assert _tags_for(nodes, {"x": predicate}, "pandas") == [0]



# #3209: an edges-only graph with an int64 source and a uint64 destination built its node ids
# through float64, so ids past 2**53 merged and joins missed. Path B+1 -> B+3 -> TOP.
B = 2**53
UINT64_ONLY = 2**63 + 5  # needs uint64; no signed id is negative, so uint64 holds them all

MIXED_SIGN_RUNS = {
    "match pairs": (lambda g: g.gfql("MATCH (a)-[]->(b) RETURN a.id AS a, b.id AS b"), lambda top: [(B + 1, B + 3), (B + 3, top)]),
    "match two hops": (lambda g: g.gfql("MATCH (a)-[]->(b)-[]->(c) RETURN a.id AS a, c.id AS c"), lambda top: [(B + 1, top)]),
    "match nodes": (lambda g: g.gfql("MATCH (n) RETURN n.id AS id"), lambda top: [(B + 1,), (B + 3,), (top,)]),
    "count by id": (lambda g: g.gfql("MATCH (a)-[]->(b) RETURN b.id AS b, count(*) AS c"), lambda top: [(B + 3, 1), (top, 1)]),
    "call degree": (
        lambda g: g.gfql("CALL graphistry.degree() YIELD nodeId, degree RETURN nodeId, degree"),
        lambda top: [(B + 1, 1), (B + 3, 2), (top, 1)],
    ),
    "chain": (lambda g: g.gfql([n(), e_forward(), n()]), lambda top: [(B + 1,), (B + 3,), (top,)]),
    "hop": (lambda g: g.hop(), lambda top: [(B + 1,), (B + 3,), (top,)]),
    "materialize_nodes": (lambda g: g.materialize_nodes(), lambda top: [(B + 1,), (B + 3,), (top,)]),
}


def _mixed_sign_graph(engine, top):
    edges = pd.DataFrame({"s": pd.Series([B + 1, B + 3], dtype="int64"), "d": pd.Series([B + 3, top], dtype="uint64")})
    return graphistry.edges(pl.from_pandas(edges) if engine == "polars" else edges, "s", "d")


def _int_rows(out):
    frame = out if isinstance(out, (pd.DataFrame, pl.DataFrame)) else out._nodes
    if isinstance(frame, pl.DataFrame):
        frame = frame.to_pandas()
    assert not any(pd.api.types.is_float_dtype(dtype) for dtype in frame.dtypes)
    return sorted(tuple(int(value) for value in row) for row in frame.itertuples(index=False))


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("top", [B + 5, UINT64_ONLY], ids=["fits-int64", "fits-uint64"])
@pytest.mark.parametrize("name", list(MIXED_SIGN_RUNS))
def test_mixed_sign_endpoints_keep_exact_ids(engine, top, name):
    run, expected = MIXED_SIGN_RUNS[name]
    assert _int_rows(run(_mixed_sign_graph(engine, top))) == expected(top)


@pytest.mark.parametrize(("signed", "unsigned", "expected"), [
    ([B + 1], [B + 3], "int64"),
    ([B + 1], [UINT64_ONLY], "uint64"),
    ([-1], [UINT64_ONLY], None),  # no 64-bit type holds both: left as it was
])
@pytest.mark.parametrize("nullable", [False, True])
def test_exact_endpoint_dtypes_picks_a_type_holding_every_id(signed, unsigned, expected, nullable):
    from graphistry.compute.dataframe_utils import exact_endpoint_dtypes

    dtypes = ("Int64", "UInt64") if nullable else ("int64", "uint64")
    edges = pd.DataFrame({"s": pd.Series(signed, dtype=dtypes[0]), "d": pd.Series(unsigned, dtype=dtypes[1])})
    out = exact_endpoint_dtypes(edges, "s", "d")
    if expected is None:
        assert out is edges
        return
    want = expected.replace("int", "Int").replace("uInt", "UInt") if nullable else expected
    assert [str(dtype) for dtype in out.dtypes] == [want, want]
    assert out["s"].tolist() == signed and out["d"].tolist() == unsigned

    polars_out = exact_endpoint_dtypes(pl.from_pandas(edges), "s", "d")
    assert polars_out.schema["s"] == polars_out.schema["d"] == (pl.Int64 if expected == "int64" else pl.UInt64)


def test_exact_endpoint_dtypes_leaves_other_pairs_alone():
    from graphistry.compute.dataframe_utils import exact_endpoint_dtypes

    for dtypes in [("int64", "int64"), ("int64", "uint32"), ("uint64", "uint64"), ("int64", "float64")]:
        edges = pd.DataFrame({"s": pd.Series([1], dtype=dtypes[0]), "d": pd.Series([2], dtype=dtypes[1])})
        assert exact_endpoint_dtypes(edges, "s", "d") is edges
    lazy = pl.DataFrame({"s": pl.Series([1], dtype=pl.Int64), "d": pl.Series([2], dtype=pl.UInt64)}).lazy()
    assert exact_endpoint_dtypes(lazy, "s", "d") is lazy
