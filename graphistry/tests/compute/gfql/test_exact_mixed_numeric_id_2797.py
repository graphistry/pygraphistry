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

