"""``is_in`` / ``IN`` match Python integer membership when options fall outside the column's dtype (#2762)."""
from graphistry.tests.gpu_lanes import CUDF_LANE

import numpy as np
import pandas as pd
import pytest

import graphistry
from graphistry.compute import e_forward, is_in, n
from graphistry.compute.predicates.is_in import IsIn


_B = 2 ** 63
_ENGINES = ["pandas", "cudf"]

_COLUMNS = {
    "int64": [_B - 2, _B - 1, -_B, 1, 2],
    "uint64": [_B, _B + 1, 2 ** 64 - 1, 1, 2],
    "int32": [2 ** 31 - 1, -(2 ** 31), 1, 2, 3],
    "uint8": [0, 255, 1, 2, 3],
}
_OPTIONS = [
    [],
    [_B],
    [_B - 1],
    [_B - 1, _B],
    [_B, _B + 1],
    [2 ** 64 - 1, 2 ** 64],
    [-_B, -_B - 1],
    [-1, 1],
    [256, 255, -1, 0],
    [2 ** 31, 2 ** 31 - 1],
    [1.0, _B],
    [float(_B), 2],
    [1.5, _B - 1],
]


def _to_engine(frame, engine):
    if engine == "cudf":
        if not CUDF_LANE:
            pytest.skip("cudf tests need TEST_CUDF=1")
        import cudf
        return cudf.from_pandas(frame)
    return frame


def _ids(frame, column="id"):
    return [int(v) for v in (frame[column].to_arrow().to_pylist() if hasattr(frame, "to_arrow") else frame[column])]


@pytest.mark.parametrize("engine", _ENGINES)
@pytest.mark.parametrize("dtype", sorted(_COLUMNS))
@pytest.mark.parametrize("options", _OPTIONS, ids=str)
def test_membership_matches_python_integers(engine, dtype, options):
    values = _COLUMNS[dtype]
    series = _to_engine(pd.DataFrame({"id": np.array(values, dtype=dtype)}), engine)["id"]
    hit = IsIn(options)(series)
    hit = hit.to_pandas() if engine == "cudf" else hit
    assert hit.tolist() == [v in options for v in values]


@pytest.mark.parametrize("engine", _ENGINES)
@pytest.mark.parametrize("options", [[_B], [_B - 1, _B], [_B - 2, _B - 1], [-1, _B]], ids=str)
@pytest.mark.parametrize("dtype, low", [("int64", _B - 2), ("uint64", _B)])
@pytest.mark.parametrize("as_filter", [is_in, list], ids=["is_in", "plain list"])
@pytest.mark.parametrize("indexed", [False, True], ids=["scan", "indexed"])
def test_seed_and_traversal_match_python_integers(engine, indexed, as_filter, dtype, low, options):
    seeds, targets = [low, low + 1], [1, 2]
    nodes = _to_engine(pd.DataFrame({"id": np.array(seeds + targets, dtype=dtype)}), engine)
    edges = _to_engine(
        pd.DataFrame({"s": np.array(seeds, dtype=dtype), "d": np.array(targets, dtype=dtype)}), engine
    )
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    if indexed:
        g = g.gfql_index_all(engine=engine)
    seed = n({"id": as_filter(options)})
    matched = [v for v in seeds if v in options]
    reached = [t for v, t in zip(seeds, targets) if v in options]
    assert sorted(_ids(g.gfql([seed], engine=engine)._nodes)) == matched
    assert sorted(_ids(g.gfql([seed, e_forward(), n()], engine=engine)._nodes)) == sorted(matched + reached)


@pytest.mark.parametrize("engine", _ENGINES)
def test_nullable_column_keeps_nulls_unmatched(engine):
    column = pd.array([_B - 1, None, 1], dtype="Int64")
    series = _to_engine(pd.DataFrame({"id": column}), engine)["id"]
    hit = IsIn([_B - 1, _B])(series)
    hit = hit.to_pandas() if engine == "cudf" else hit
    assert hit.fillna(False).astype(bool).tolist() == [True, False, False]


@pytest.mark.parametrize("engine", _ENGINES)
@pytest.mark.parametrize("negate", [False, True])
def test_cypher_in_and_not_in(engine, negate):
    values = _COLUMNS["int64"]
    nodes = _to_engine(pd.DataFrame({"id": np.arange(len(values)), "v": np.array(values, dtype="int64")}), engine)
    edges = _to_engine(pd.DataFrame({"s": [0], "d": [1]}), engine)
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    where = f"{'NOT ' if negate else ''}n.v IN [{_B - 1}, {_B - 2}]"
    out = g.gfql(f"MATCH (n) WHERE {where} RETURN n.v AS v", engine=engine)._nodes
    assert sorted(_ids(out, "v")) == sorted(v for v in values if (v in (_B - 1, _B - 2)) != negate)


@pytest.mark.parametrize(
    "options, expected",
    [([2**64 - 1], [True, False]), ([5], [False, True]), ([-1], [False, False]), ([2**64], [False, False]), ([2**64 - 1, 5.0], [True, True])],
)
def test_arrow_backed_uint64_membership_is_exact_at_the_top_of_the_range(options, expected):
    pytest.importorskip("pyarrow")
    column = pd.Series([2**64 - 1, 5], dtype="uint64[pyarrow]")
    assert IsIn(options)(column).tolist() == expected


@pytest.mark.parametrize("values, options", [([1, 0], [1.0]), ([1, 0], [1]), ([1.0, 0.0], [1])])
def test_sparse_columns_keep_native_membership(values, options):
    column = pd.Series(pd.arrays.SparseArray(values))
    assert IsIn(options)(column).tolist() == [True, False]


@pytest.mark.parametrize(
    "options, expected",
    [
        ([np.uint64(2**53 + 1)], [False, True, False]),
        ([np.uint64(2**53 + 1), -1], [False, True, True]),
        ([np.int64(2**53)], [True, False, False]),
        ([np.uint64(2**63)], [False, False, False]),
    ],
)
def test_numpy_integer_options_compare_by_value(options, expected):
    column = pd.Series([2**53, 2**53 + 1, -1], dtype="int64")
    assert IsIn(options)(column).tolist() == expected


def test_numpy_unsigned_option_just_above_the_signed_range_matches_nothing():
    column = pd.Series([2**63 - 1, 2**63 - 2], dtype="int64")
    assert IsIn([np.uint64(2**63)])(column).tolist() == [False, False]
    assert IsIn([np.uint64(2**63), np.uint64(2**63 - 1)])(column).tolist() == [True, False]


def test_arrow_backed_uint64_membership_accepts_a_boolean_beside_integers():
    pytest.importorskip("pyarrow")
    column = pd.Series([1, 5], dtype="uint64[pyarrow]")
    assert IsIn([True, 5])(column).tolist() == [True, True]
    assert IsIn([True])(column).tolist() == [True, False]


@pytest.mark.parametrize(
    "seeds, key_dtype, keys, expected",
    [
        ([-1, 2**63 + 1], "uint64", [2**63, 2**63 + 1], [2**63 + 1]),
        ([-1, 2**53 + 1, 2**63], "int64", [2**53, 2**53 + 1], [-1, 2**53 + 1]),
        ([1, 2], "int64", [1, 2], [1, 2]),
        ([], "int64", [1, 2], []),
    ],
)
def test_seed_list_spanning_signed_and_unsigned_keeps_exact_keys(seeds, key_dtype, keys, expected):
    from graphistry.compute.chain_fast_paths import _ids_to_key_array

    out = _ids_to_key_array(seeds, np.array(keys, dtype=key_dtype), np)
    assert out is not None and str(out.dtype) == key_dtype
    assert sorted(out.tolist()) == expected

