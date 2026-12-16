"""CSR buckets preserve rows and independent sidecars across sorted and general inputs."""
import numpy as np
import pytest

from graphistry.compute.gfql.index.build import _csr_from_keys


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
    class OrderedKey:
        def __init__(self, value):
            self.value = value

        def __lt__(self, other):
            return self.value < other.value

        def __gt__(self, other):
            raise AssertionError("Object keys must retain the original sort comparator")

    values = [OrderedKey(2), OrderedKey(0), OrderedKey(1)]
    keys = np.asarray(values, dtype=object)
    # NumPy sorting also invokes __gt__; preserve its existing error behavior.
    with pytest.raises(AssertionError):
        _csr_from_keys(keys, np)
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
    from graphistry.Engine import Engine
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
    from graphistry.Engine import Engine
    from graphistry.compute.gfql.index.build import _non_null_id_rows

    with pytest.raises(pl.exceptions.ColumnNotFoundError):
        _non_null_id_rows(pl.DataFrame({"a": [1]}), ("missing",), Engine(polars_engine), np)


@pytest.mark.parametrize("polars_engine", ["polars", "polars-gpu"])
@pytest.mark.parametrize("name,decoy", [("^ts$", "ts"), ("^.*$", "ts")])
def test_polars_non_null_build_uses_exact_regex_like_column_name(polars_engine, name, decoy):
    pl = pytest.importorskip("polars")
    from graphistry.Engine import Engine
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
    u_pl, off_pl, pos_pl = idx_build._csr_from_keys(keys, np)

    monkeypatch.setattr(idx_build, "_POLARS_CSR_MIN_ROWS", 10**9)
    u_np, off_np, pos_np = idx_build._csr_from_keys(keys, np)

    np.testing.assert_array_equal(u_pl, u_np)
    np.testing.assert_array_equal(off_pl, off_np)
    assert u_pl.dtype == u_np.dtype
    assert off_pl.dtype == pos_pl.dtype == np.dtype("int64")
    for group in range(len(u_np)):
        np.testing.assert_array_equal(
            np.sort(pos_pl[off_pl[group]:off_pl[group + 1]]),
            np.sort(pos_np[off_np[group]:off_np[group + 1]]),
        )


def test_policy_force_does_not_ephemerally_build_node_id_index(monkeypatch):
    pl = pytest.importorskip("polars")
    import graphistry
    from graphistry.compute.gfql.index import api as idx_api

    nodes = pl.DataFrame({"id": [0, 1, 2, 3]})
    edges = pl.DataFrame({"src": [0, 0, 1, 2], "dst": [1, 2, 3, 3]})
    g = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    gi = g.gfql_index_edges(direction="forward", engine="polars")
    gi._gfql_index_policy = "force"

    def _forbid_node_id(*args, **kwargs):
        raise AssertionError("ephemeral build_node_id_index must not run under policy=force (#2719)")

    monkeypatch.setattr(idx_api, "build_node_id_index", _forbid_node_id)
    seeds = pl.DataFrame({"id": [0]})
    out = gi.hop(nodes=seeds, hops=1, direction="forward", engine="polars")
    expected = g.hop(nodes=seeds, hops=1, direction="forward", engine="polars")
    assert sorted(out._nodes.get_column("id").to_list()) == sorted(expected._nodes.get_column("id").to_list())
    assert len(out._edges) == len(expected._edges)


def test_polars_node_id_lookup_cost_gate_parity(monkeypatch):
    pl = pytest.importorskip("polars")
    import graphistry
    from graphistry.compute.gfql.index import traverse as idx_traverse

    nodes = pl.DataFrame({"id": list(range(10)), "v": list(range(10))})
    edges = pl.DataFrame({"src": [0, 0, 0, 1, 2], "dst": [1, 2, 3, 4, 5]})
    g = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    gi = g.gfql_index_edges(direction="forward", engine="polars").create_index("node_id", engine="polars")
    seeds = pl.DataFrame({"id": [0]})

    monkeypatch.setattr(idx_traverse, "_POLARS_NODE_ID_LOOKUP_MAX", 2)

    def _forbid_lookup(*args, **kwargs):
        raise AssertionError("lookup_node_rows should be bypassed above _POLARS_NODE_ID_LOOKUP_MAX")

    monkeypatch.setattr(idx_traverse, "lookup_node_rows", _forbid_lookup)
    out = gi.hop(nodes=seeds, hops=2, direction="forward", engine="polars")
    expected = g.hop(nodes=seeds, hops=2, direction="forward", engine="polars")
    assert sorted(out._nodes.get_column("id").to_list()) == sorted(expected._nodes.get_column("id").to_list())
    assert len(out._edges) == len(expected._edges)
