"""Same-engine repeatability probes for GFQL row-producing operations."""

import hashlib
import os

import numpy as np
import pandas as pd
import pytest

import graphistry
from graphistry.compute.exceptions import GFQLUnsupportedError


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
        return os.environ.get("TEST_CUDF") == "1"
    if engine in ("polars", "polars-gpu"):
        pytest.importorskip("polars")
        if engine == "polars":
            return True
        if os.environ.get("TEST_POLARS_GPU") != "1":
            return False
        import polars as pl

        try:
            pl.DataFrame({"v": [1]}).lazy().collect(
                engine=pl.GPUEngine(raise_on_fail=True)
            )
            return True
        except Exception:
            return False
    return False


def _is_in_memory_executor_mismatch(error):
    current = error
    while current is not None:
        if "Unknown executor 'in-memory'" in str(current):
            return True
        current = current.__cause__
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
    samples = []
    for _ in range(8):
        try:
            frame = graph.gfql(query, engine=engine)._nodes
        except Exception as error:
            if engine == "polars" and site == "anti-exists-multikey":
                assert "does not yet natively support cypher row op 'anti_semi_apply'" in str(error)
                pytest.skip("Polars currently declines anti-semi apply")
            if engine == "polars" and site == "exists-multikey" and "semi_apply_mark" in str(error):
                pytest.skip("this Polars version declines two-alias EXISTS; see #2578")
            if (
                engine == "polars"
                and site == "unwind-list"
                and "does not yet natively support cypher row op 'unwind'" in str(error)
            ):
                pytest.skip("this Polars version declines property-list UNWIND")
            if engine == "polars-gpu" and (
                isinstance(error, (NotImplementedError, GFQLUnsupportedError))
                or _is_in_memory_executor_mismatch(error)
            ):
                pytest.skip("installed cudf-polars cannot execute this query plan")
            raise
        samples.append(_digest(frame, pandas_frame=engine == "pandas"))
    assert len(set(samples)) == 1, f"{engine} changed {site} row order or row set"


def test_polars_two_alias_exists_order_or_decline_is_unchanged():
    """Issue #2578 tracks adding this currently unsupported query shape."""
    if not _engine_available("polars"):
        pytest.skip("Polars CPU engine unavailable in this lane")
    graph = _graph("polars")
    query = QUERY_SITES["exists-multikey"]
    try:
        first = graph.gfql(query, engine="polars")._nodes
    except NotImplementedError as error:
        assert "semi_apply_mark" in str(error)
        return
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


def test_cpu_optional_match_order_helpers_handle_collisions_and_take_order():
    """Optional-match scratch ordinals share their dataframe operations with CPU frames."""
    from graphistry.compute.gfql_unified import (
        _gfql_add_optional_order_columns,
        _gfql_optional_match_merge,
        _gfql_take_optional_match_order,
    )

    left = pd.DataFrame(
        {
            "__gfql_optional_left_order__": [-1, -1],
            "__gfql_optional_right_order__": [-1, -1],
            "left": [10, 20],
        }
    )
    right = pd.DataFrame({"right": ["a", "b"]})
    left, right, left_order, right_order = _gfql_add_optional_order_columns(
        left, right, [0, 1], [0, 1]
    )
    assert left_order == "__gfql_optional_left_order___"
    assert right_order == "__gfql_optional_right_order___"
    assert left[left_order].tolist() == [0, 1]
    assert right[right_order].tolist() == [0, 1]

    joined = pd.DataFrame({left_order: [1, 0], "key": [2, 1]})
    optional_rows = pd.DataFrame(
        {right_order: [1, 0, 0], "key": [2, 1, 2], "value": ["y", "z", "x"]}
    )
    digests = []
    ordered = None
    for _ in range(8):
        merged = _gfql_optional_match_merge(
            joined,
            optional_rows,
            ["key", right_order, "value"],
            ["key"],
            right_order,
        )
        ordered = _gfql_take_optional_match_order(
            merged, left_order, right_order, [2, 0, 1]
        )
        digests.append(_digest(ordered, pandas_frame=True)[0])
    assert len(set(digests)) == 1
    assert ordered is not None
    assert ordered["value"].tolist() == ["z", "x", "y"]
    assert list(ordered.columns) == ["key", "value"]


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
