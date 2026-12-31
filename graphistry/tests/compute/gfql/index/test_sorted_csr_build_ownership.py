"""CSR buckets preserve rows and independent sidecars across sorted and general inputs."""
import numpy as np
import pytest

from graphistry.compute.gfql.index.build import _csr_from_keys
from graphistry.Engine import Engine


@pytest.fixture(params=["numpy", "cupy"])
def backend(request):
    return np if request.param == "numpy" else pytest.importorskip("cupy")


def host(values, backend):
    return np.asarray(values) if backend is np else backend.asnumpy(values)


@pytest.mark.parametrize("dtype", ["int32", "int64", "uint64", "float64"])
@pytest.mark.parametrize("values", [[], [1], [0, 1, 2], [2, 1, 0], [1, 1, 2], [2, 1, 2, 1], [0, 0, 0]])
def test_csr_buckets_preserve_every_original_row(values, dtype, backend):
    keys = backend.asarray(values, dtype=dtype)
    source = host(keys, backend).copy()
    if backend is np:
        keys.flags.writeable = False
    unique, offsets, positions = _csr_from_keys(keys, backend)
    unique, offsets, positions = (host(array, backend) for array in (unique, offsets, positions))
    np.testing.assert_array_equal(unique, np.unique(source))
    assert offsets.dtype == positions.dtype == np.dtype("int64")
    assert unique.dtype == source.dtype
    assert len(offsets) == len(unique) + 1
    assert offsets[0] == 0 and offsets[-1] == len(source)
    np.testing.assert_array_equal(np.sort(positions), np.arange(len(source)))
    for group, value in enumerate(unique):
        rows = positions[offsets[group]:offsets[group + 1]]
        np.testing.assert_array_equal(np.sort(rows), np.flatnonzero(source == value))
    np.testing.assert_array_equal(host(keys, backend), source)


@pytest.mark.parametrize("values", [[], [1], [0, 1, 2], [2, 1, 2, 1]])
@pytest.mark.parametrize("mutated", [0, 1, 2])
def test_csr_arrays_have_independent_buffers(values, mutated, backend):
    keys = backend.asarray(values, dtype=backend.int64)
    before = host(keys, backend).copy()
    arrays = _csr_from_keys(keys, backend)
    saved = [host(array, backend).copy() for array in arrays]
    if arrays[mutated].size:
        arrays[mutated][0] = -999
    np.testing.assert_array_equal(host(keys, backend), before)
    for number, array in enumerate(arrays):
        if number != mutated:
            np.testing.assert_array_equal(host(array, backend), saved[number])


@pytest.mark.parametrize("dtype,values", [
    ("int64", [-(2**63), 0, 2**63 - 1]),
    ("uint64", [0, 2**63, 2**64 - 1]),
    ("float64", [float("-inf"), -0.0, float("inf")]),
])
def test_csr_extreme_keys_keep_native_order_and_values(dtype, values, backend):
    keys = backend.asarray(values, dtype=dtype)
    unique, offsets, positions = _csr_from_keys(keys, backend)
    np.testing.assert_array_equal(host(unique, backend), np.asarray(values, dtype=dtype))
    np.testing.assert_array_equal(host(offsets, backend), np.arange(len(values) + 1))
    np.testing.assert_array_equal(host(positions, backend), np.arange(len(values)))


def test_custom_numpy_comparisons_keep_sort_semantics():
    class AlwaysGreater(np.ndarray):
        def __gt__(self, other):
            return np.ones(self.shape, dtype=bool)

    keys = np.asarray([2, 0, 1]).view(AlwaysGreater)
    unique, offsets, positions = _csr_from_keys(keys, np)
    np.testing.assert_array_equal(unique, [0, 1, 2])
    np.testing.assert_array_equal(offsets, [0, 1, 2, 3])
    np.testing.assert_array_equal(positions, [1, 2, 0])


def test_object_keys_keep_original_comparison_contract():
    class ComparisonError(Exception):
        pass

    class OrderedKey:
        def __init__(self, value):
            self.value = value

        def __lt__(self, other):
            return self.value < other.value

        def __gt__(self, other):
            raise ComparisonError

    values = [OrderedKey(2), OrderedKey(0), OrderedKey(1)]
    keys = np.asarray(values, dtype=object)
    try:
        order = np.argsort(keys)
    except ComparisonError:
        with pytest.raises(ComparisonError):
            _csr_from_keys(keys, np)
    else:
        unique, offsets, positions = _csr_from_keys(keys, np)
        assert offsets.dtype == positions.dtype == np.dtype("int64")
        np.testing.assert_array_equal(positions, order)
        np.testing.assert_array_equal(unique, keys[order])
        np.testing.assert_array_equal(offsets, np.arange(len(keys) + 1))
    assert list(keys) == values


@pytest.mark.parametrize("polars_engine", ["polars", "polars-gpu"])
@pytest.mark.parametrize("columns", [("a",), ("a", "b")])
@pytest.mark.parametrize("data", [
    {"a": [], "b": []},
    {"a": [0., 1., 2.], "b": [2., 1., 0.]},
    {"a": [0., None, 2.], "b": [None, 1., 0.]},
    {"a": [0., 1., 2.], "b": [None, 1., 0.]},
    {"a": [None, None], "b": [None, None]},
    {"a": [0., float("nan"), 2.], "b": [2., 1., 0.]},
])
def test_polars_non_null_build_keeps_rows_and_original_positions(data, columns, polars_engine):
    pl = pytest.importorskip("polars")
    from graphistry.compute.gfql.index.build import _non_null_id_rows

    frame = pl.DataFrame(data, schema={"a": pl.Float64, "b": pl.Float64})
    before = frame.clone()
    expected = frame.drop_nulls(subset=columns)
    valid, positions = _non_null_id_rows(frame, columns, Engine(polars_engine), np)
    assert valid.equals(expected)
    assert frame.equals(before)
    if len(expected) == len(frame):
        assert valid is frame and positions is None
    else:
        expected_positions = frame.with_row_index("row").drop_nulls(subset=columns).get_column("row").to_numpy()
        np.testing.assert_array_equal(positions, expected_positions)
        assert positions.dtype == np.dtype("int64")


@pytest.mark.parametrize("polars_engine", ["polars", "polars-gpu"])
def test_polars_non_null_build_preserves_missing_column_error(polars_engine):
    pl = pytest.importorskip("polars")
    from graphistry.compute.gfql.index.build import _non_null_id_rows

    with pytest.raises(pl.exceptions.ColumnNotFoundError):
        _non_null_id_rows(pl.DataFrame({"a": [1]}), ("missing",), Engine(polars_engine), np)


@pytest.mark.parametrize("polars_engine", ["polars", "polars-gpu"])
@pytest.mark.parametrize("name,decoy", [("^ts$", "ts"), ("^.*$", "ts")])
def test_polars_non_null_build_uses_exact_regex_like_column_name(polars_engine, name, decoy):
    pl = pytest.importorskip("polars")
    from graphistry.compute.gfql.index.build import _non_null_id_rows

    frame = pl.DataFrame({"id": [0, 1, 2, 3], decoy: [None, 0, 0, 0], name: [0, None, 1, 0]})
    valid, positions = _non_null_id_rows(frame, (name,), Engine(polars_engine), np)
    assert valid.get_column("id").to_list() == [0, 2, 3]
    np.testing.assert_array_equal(positions, [0, 2, 3])


@pytest.mark.parametrize("dtype", ["int32", "int64", "uint64"])
@pytest.mark.parametrize("values", [[0, 1, 2, 3], [0, 0, 1, 2, 2], [3, 1, 2, 1, 0], [5, 5, 5]])
def test_polars_csr_fast_path_matches_numpy_reference(monkeypatch, values, dtype):
    pytest.importorskip("polars")
    from graphistry.compute.gfql.index import build as idx_build

    keys = np.asarray(values, dtype=dtype)
    keys.flags.writeable = False
    monkeypatch.setattr(idx_build, "_POLARS_CSR_MIN_ROWS", 1)
    u_pl, off_pl, pos_pl = idx_build._csr_from_keys(keys, np, engine=Engine.POLARS)

    monkeypatch.setattr(idx_build, "_POLARS_CSR_MIN_ROWS", 10**9)
    u_np, off_np, pos_np = idx_build._csr_from_keys(keys, np, engine=Engine.POLARS)

    np.testing.assert_array_equal(u_pl, u_np)
    np.testing.assert_array_equal(off_pl, off_np)
    assert u_pl.dtype == u_np.dtype
    assert off_pl.dtype == pos_pl.dtype == np.dtype("int64")
    for group in range(len(u_np)):
        np.testing.assert_array_equal(
            np.sort(pos_pl[off_pl[group]:off_pl[group + 1]]),
            np.sort(pos_np[off_np[group]:off_np[group + 1]]),
        )


@pytest.mark.parametrize("size", [99_999, 100_000, 100_001])
def test_sorted_unique_numpy_skips_polars_dispatch(monkeypatch, size):
    from graphistry.compute.gfql.index import build

    def unexpected_dispatch(keys):
        pytest.fail("Strictly ordered NumPy keys need no grouping")

    monkeypatch.setattr(build, "_csr_from_keys_polars", unexpected_dispatch)
    keys = np.arange(size, dtype=np.int64)
    unique, offsets, positions = build._csr_from_keys(keys, np, engine=Engine.POLARS)
    np.testing.assert_array_equal(unique, keys)
    np.testing.assert_array_equal(positions, keys)
    np.testing.assert_array_equal(offsets, np.arange(size + 1))
    assert not np.shares_memory(unique, keys)


@pytest.mark.parametrize("engine", [Engine.POLARS, Engine.POLARS_GPU])
def test_grouped_keys_preserve_row_order_without_sorting(monkeypatch, engine):
    from graphistry.compute.gfql.index import build

    def unexpected_dispatch(keys):
        pytest.fail("Grouped keys need no sort")

    monkeypatch.setattr(build, "_csr_from_keys_polars", unexpected_dispatch)
    keys = np.arange(100_000, dtype=np.int64) // 8
    unique, offsets, positions = build._csr_from_keys(keys, np, engine=engine)
    np.testing.assert_array_equal(unique, np.arange(12_500))
    np.testing.assert_array_equal(offsets, np.arange(0, 100_001, 8))
    np.testing.assert_array_equal(positions, np.arange(100_000))
