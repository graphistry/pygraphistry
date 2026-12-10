"""Same-engine repeatability probes for GFQL row-producing operations."""
from graphistry.tests.gpu_lanes import CUDF_LANE

import hashlib
import os

import numpy as np
import pandas as pd
import pytest

import graphistry
QUERY_SITES = {
    "connected-merge": "MATCH (a)-[e]->(b) RETURN a.id AS a, e.seq AS e, b.id AS b",
    "cartesian-merge": (
        "MATCH (a {active: true}), (b {active: true}) "
        "RETURN a.id AS a, b.id AS b"
    ),
    "distinct": "MATCH (a)-[e]->(b) RETURN DISTINCT b.kind AS kind",
    "exists-multikey": (
        "MATCH (a)-[e]->(b) WHERE EXISTS { (a)-[r]->(b) } "
        "RETURN a.id AS a, b.id AS b"
    ),
    "anti-exists-multikey": (
        "MATCH (a)-[e]->(b) WHERE NOT (b)-[]->(a) "
        "RETURN a.id AS a, e.seq AS e, b.id AS b"
    ),
    "optional-multikey": (
        "MATCH (a)-[e]->(b) OPTIONAL MATCH (a)-[r]->(b) "
        "RETURN a.id AS a, b.id AS b"
    ),
    "unwind-literal": "MATCH (n) UNWIND [1, 2, 3] AS x RETURN n.id AS id, x",
    "unwind-list": (
        "UNWIND [1, 2, 3] AS x WITH collect(x) AS xs "
        "UNWIND xs AS y RETURN y"
    ),
    "group-order": "MATCH (n) RETURN n.kind AS kind, count(*) AS count",
}
ENGINES = ("pandas", "polars", "polars-gpu", "cudf")
EXPECTED_DECLINES = {
}
DECLINE_OR_REPEAT = {
    ("polars", "unwind-list"),  # support depends on collected list-column shape
}


def _graph(engine):
    nodes = pd.DataFrame(
        {
            "id": [0, 1, 2, 3, 4, 5],
            "active": [True, False, True, True, False, True],
            "kind": ["x", "y", "x", "z", "y", "x"],
            "items": [[2, 1], [3], [], [1, 1], [2, 3], [3, 2]],
        }
    )
    edges = pd.DataFrame(
        {
            "src": [0, 0, 1, 1, 2, 2, 3, 4, 5, 5],
            "dst": [1, 2, 2, 3, 3, 4, 4, 5, 0, 1],
            "seq": np.arange(10, dtype=np.int64),
        }
    )
    if engine == "cudf":
        cudf = pytest.importorskip("cudf")
        nodes = cudf.from_pandas(nodes)
        edges = cudf.from_pandas(edges)
    return graphistry.nodes(nodes, "id").edges(edges, "src", "dst")


def _digest(frame, *, pandas_frame):
    rows = frame if pandas_frame else frame.to_pandas()
    hashes = pd.util.hash_pandas_object(rows, index=False).to_numpy(dtype=np.uint64)
    return (
        hashlib.sha256(hashes.tobytes()).hexdigest(),
        hashlib.sha256(np.sort(hashes).tobytes()).hexdigest(),
        len(rows),
    )


def _engine_available(engine):
    if engine == "pandas":
        return True
    if engine == "cudf":
        return CUDF_LANE
    if engine in ("polars", "polars-gpu"):
        pytest.importorskip("polars")
        if engine == "polars":
            return True
        if os.environ.get("TEST_POLARS_GPU") != "1":
            return False
        import polars as pl

        try:
            pl.DataFrame({"v": [1]}).lazy().collect(
                engine=pl.GPUEngine(executor="in-memory", raise_on_fail=True)
            )
            return True
        except Exception:
            # The capability probe intentionally converts backend/executor setup
            # failures into one engine-wide skip; query-site failures are asserted.
            return False
    return False


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("site", sorted(QUERY_SITES))
def test_row_order_repeats_on_same_engine(engine, site):
    if not _engine_available(engine):
        pytest.skip(f"{engine} engine unavailable in this lane")
    if engine == "cudf":
        pytest.importorskip("cudf")
    graph = _graph(engine)
    query = QUERY_SITES[site]
    key = (engine, site)
    if key in EXPECTED_DECLINES:
        with pytest.raises(NotImplementedError):
            graph.gfql(query, engine=engine)._nodes
        pytest.skip(f"known {engine} order-pipeline gap for {site}")
    samples = []
    for _ in range(8):
        try:
            frame = graph.gfql(query, engine=engine)._nodes
        except NotImplementedError:
            if key in DECLINE_OR_REPEAT and not samples:
                return
            raise
        samples.append(_digest(frame, pandas_frame=engine == "pandas"))
    assert len(set(samples)) == 1, f"{engine} changed {site} row order or row set"


def test_polars_two_alias_exists_order_or_decline_is_unchanged():
    """Issue #2578 tracks adding this currently unsupported query shape."""
    if not _engine_available("polars"):
        pytest.skip("Polars CPU engine unavailable in this lane")
    graph = _graph("polars")
    query = QUERY_SITES["exists-multikey"]
    if ("polars", "exists-multikey") in EXPECTED_DECLINES:
        with pytest.raises(NotImplementedError):
            graph.gfql(query, engine="polars")._nodes
        return
    first = graph.gfql(query, engine="polars")._nodes
    samples = [_digest(first, pandas_frame=False)]
    for _ in range(7):
        samples.append(_digest(graph.gfql(query, engine="polars")._nodes, pandas_frame=False))
    assert len(set(samples)) == 1


def test_cpu_order_helpers_cover_shared_cudf_ordering_primitives():
    """The dataframe-neutral product and ordinal operations are exercised on pandas."""
    from graphistry.compute.gfql.row.pipeline import (
        _gfql_anti_semi_rows,
        _gfql_add_order_column,
        _gfql_cudf_positions,
        _gfql_order_spec,
        _gfql_positional_cartesian_parts,
        _gfql_restore_order,
        _gfql_semi_apply_rows,
    )

    left = pd.DataFrame({"id": [10, 20], "label": ["a", "b"]})
    right = pd.DataFrame({"id": [1, 2], "value": ["x", "y"]})
    left_part, right_part = _gfql_positional_cartesian_parts(
        left,
        right,
        [0, 0, 1, 1],
        [0, 1, 0, 1],
    )
    product = pd.concat([left_part, right_part], axis=1)
    assert list(product.itertuples(index=False, name=None)) == [
        (10, "a", 1, "x"),
        (10, "a", 2, "y"),
        (20, "b", 1, "x"),
        (20, "b", 2, "y"),
    ]
    cartesian_digests = []
    for _ in range(8):
        repeated_left, repeated_right = _gfql_positional_cartesian_parts(
            left, right, [0, 0, 1, 1], [0, 1, 0, 1]
        )
        cartesian_digests.append(
            _digest(pd.concat([repeated_left, repeated_right], axis=1), pandas_frame=True)[0]
        )
    assert len(set(cartesian_digests)) == 1

    frame = pd.DataFrame({"row": [2, 0, 1], "value": ["c", "a", "b"]})
    ordered = _gfql_restore_order(
        _gfql_add_order_column(frame, "__ordinal", [2, 0, 1]),
        "__ordinal",
    )
    assert ordered["row"].tolist() == [0, 1, 2]
    assert "__ordinal" not in ordered.columns

    order_column, positions = _gfql_order_spec(
        pd.DataFrame({"__ordinal": [0]}), "__ordinal", [0, 1]
    )
    assert order_column == "__ordinal_"
    assert positions == [0, 1]
    assert _gfql_order_spec(frame, "__ordinal", None) == (None, None)
    from graphistry.Engine import Engine

    assert _gfql_cudf_positions(frame, Engine.PANDAS) is None

    left = pd.DataFrame({"key": [3, 1, 2], "value": [30, 10, 20]})
    right_keys = pd.DataFrame({"key": [2, 3], "hit": [True, True]})
    anti = _gfql_anti_semi_rows(
        left, right_keys, ["key"], "hit", "__order", [0, 1, 2]
    )
    assert anti["key"].tolist() == [1]
    anti_digests = [
        _digest(
            _gfql_anti_semi_rows(
                left, right_keys, ["key"], "hit", "__order", [0, 1, 2]
            ),
            pandas_frame=True,
        )[0]
        for _ in range(8)
    ]
    assert len(set(anti_digests)) == 1
    semi = _gfql_semi_apply_rows(
        left, right_keys, ["key"], "hit", "matched", "__order", [0, 1, 2]
    )
    assert semi["key"].tolist() == [3, 1, 2]
    assert semi["matched"].tolist() == [True, False, True]
    semi_digests = [
        _digest(
            _gfql_semi_apply_rows(
                left, right_keys, ["key"], "hit", "matched", "__order", [0, 1, 2]
            ),
            pandas_frame=True,
        )[0]
        for _ in range(8)
    ]
    assert len(set(semi_digests)) == 1


def test_cpu_position_join_helpers_order_mask_and_null_extend():
    """Position-map helpers preserve ordering, nullable dtypes and reserved names."""
    import graphistry.compute.gfql.cudf_compat as cudf_compat
    from graphistry.compute.gfql.row.order_helpers import (
        assemble_optional_gather,
        join_key_columns,
        match_mask_from_positions,
        order_join_positions,
        safe_optional_gather_positions,
    )
    from graphistry.compute.gfql.row.pipeline import (
        _gfql_assign_match_mask,
        _gfql_filter_rows_by_match_mask,
    )

    assert cudf_compat.__name__ == "graphistry.compute.gfql.cudf_compat"
    left_positions, right_positions = order_join_positions(
        np.asarray([2, 0, 1]), np.asarray([1, -1, 0])
    )
    assert left_positions.tolist() == [0, 1, 2]
    assert right_positions.tolist() == [-1, 0, 1]
    safe_positions, unmatched = safe_optional_gather_positions(
        right_positions, 2, where=np.where, logical_or=np.logical_or
    )
    assert safe_positions.tolist() == [2, 0, 1]
    assert unmatched.tolist() == [True, False, False]

    matched = match_mask_from_positions(
        4,
        np.asarray([0, 2]),
        zeros=np.zeros,
        put=np.put,
        bool_dtype=np.bool_,
    )
    assert matched.tolist() == [True, False, True, False]
    mask_frame = pd.DataFrame({"value": [10, 20, 30, 40]})
    assert _gfql_filter_rows_by_match_mask(mask_frame, matched)["value"].tolist() == [20, 40]
    assert _gfql_assign_match_mask(mask_frame, "matched", matched)["matched"].tolist() == [
        True,
        False,
        True,
        False,
    ]

    key = "__gfql_optional_left_order__"
    left = pd.DataFrame({key: [1, 2, 3], "left_value": ["a", "b", "c"]})
    optional = pd.DataFrame(
        {
            key: [1, 3],
            "score": pd.Series([11, 33], dtype="Int64"),
            "__gfql_optional_right_order__": ["first", "third"],
        }
    )
    left_keys, right_keys = join_key_columns(left, optional, [key])
    assert left_keys[key].tolist() == [1, 2, 3]
    assert right_keys[key].tolist() == [1, 3]
    result = assemble_optional_gather(
        left,
        optional,
        list(optional.columns),
        [key],
        np.asarray([0, 1, 2]),
        np.asarray([0, -1, 1]),
        where=np.where,
        logical_or=np.logical_or,
        concat=pd.concat,
    )
    assert result[key].tolist() == [1, 2, 3]
    assert result["left_value"].tolist() == ["a", "b", "c"]
    assert str(result["score"].dtype) == "Int64"
    assert result["score"].isna().sum() == 1
    assert result["score"].fillna(-1).tolist() == [11, -1, 33]
    reserved_values = result["__gfql_optional_right_order__"].tolist()
    assert reserved_values[0] == "first"
    assert pd.isna(reserved_values[1])
    assert reserved_values[2] == "third"
    no_payload = assemble_optional_gather(
        left,
        optional[[key]],
        [key],
        [key],
        np.asarray([0, 1, 2]),
        np.asarray([0, -1, 1]),
        where=np.where,
        logical_or=np.logical_or,
        concat=pd.concat,
    )
    pd.testing.assert_frame_equal(no_payload, left)


def test_pandas_optional_match_order_keeps_duplicate_rows_and_reserved_names():
    """CPU OPTIONAL MATCH keeps left/right row order without clobbering payload names."""
    nodes = pd.DataFrame(
        {
            "id": [10, 20, 30],
            "__gfql_optional_left_order__": [-1, -1, -1],
            "__gfql_optional_right_order__": [-1, -1, -1],
        }
    )
    edges = pd.DataFrame(
        {
            "src": [10, 10],
            "dst": [30, 20],
            "seq": [2, 1],
            "__gfql_optional_right_order__": [-1, -1],
        }
    )
    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    query = (
        "MATCH (a) OPTIONAL MATCH (a)-[r]->(b) "
        "RETURN a.id AS a, a.__gfql_optional_left_order__ AS left_order, "
        "r.__gfql_optional_right_order__ AS right_order, r.seq AS seq, b.id AS b"
    )
    expected = pd.DataFrame(
        {
            "a": [10, 10, 20, 30],
            "left_order": [-1, -1, -1, -1],
            "right_order": [-1, -1, None, None],
            "seq": [2, 1, None, None],
            "b": [30, 20, None, None],
        }
    )

    results = [graph.gfql(query, engine="pandas")._nodes for _ in range(8)]
    assert all(_digest(result, pandas_frame=True) == _digest(results[0], pandas_frame=True) for result in results)
    pd.testing.assert_frame_equal(
        results[0].reset_index(drop=True), expected, check_dtype=False
    )


@pytest.mark.parametrize(
    ("version", "expected"),
    [((25, 11), False), ((25, 12), True), ((26, 10), True)],
)
def test_native_cross_join_version_gate(version, expected, monkeypatch):
    """The cuDF compatibility threshold is a pure, CPU-testable version predicate."""
    from graphistry.compute.gfql import cudf_compat

    monkeypatch.setattr(cudf_compat, "cudf_version", lambda: version)
    cudf_compat.uses_cudf_native_cross_join.cache_clear()
    try:
        assert cudf_compat.uses_cudf_native_cross_join() is expected
    finally:
        cudf_compat.uses_cudf_native_cross_join.cache_clear()
