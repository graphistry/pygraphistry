"""Edges-only graph with int64 and uint64 endpoints: MATCH refuses ids that float64 would round, as 0.62.2 raised."""
from typing import Any, List

import numpy as np
import pandas as pd
import pytest

import graphistry

B = 2 ** 53
MATCHES = ["MATCH (a)-[]->(b) RETURN a.id AS a, b.id AS b", "MATCH (a)-[]->(b) WHERE a.id > 0 RETURN a.id AS a, b.id AS b"]
ROUNDED = {"signed above 2**53": ([B + 1], [B + 3]), "unsigned above 2**63": ([3], [2 ** 63 + 1]), "uint64 top": ([3], [2 ** 64 - 1])}
EXACT = {"small": ([1, 2], [2, 3]), "large but exact in float64": ([2 ** 54], [2 ** 54 + 4])}
ENGINES = ["pandas", "cudf", "polars"]


def graph(engine: str, src: List[int], dst: List[int], dst_dtype: str = "uint64") -> Any:
    edges = pd.DataFrame({"s": np.array(src, "int64"), "d": np.array(dst, dst_dtype)})
    if engine == "cudf":
        cudf = pytest.importorskip("cudf")
        return graphistry.edges(cudf.from_pandas(edges), "s", "d")
    if engine == "polars":
        pl = pytest.importorskip("polars")
        return graphistry.edges(pl.from_pandas(edges), "s", "d")
    return graphistry.edges(edges, "s", "d")


def pairs(result: Any) -> List[tuple]:
    frame = result._nodes
    frame = frame.to_pandas() if hasattr(frame, "to_pandas") else frame
    return sorted((int(a), int(b)) for a, b in frame.itertuples(index=False, name=None))


@pytest.mark.parametrize("query", MATCHES, ids=["return", "where"])
@pytest.mark.parametrize("name", list(ROUNDED))
@pytest.mark.parametrize("engine", ENGINES)
def test_match_refuses_ids_float64_would_round(engine: str, name: str, query: str) -> None:
    g = graph(engine, *ROUNDED[name])
    with pytest.raises(Exception, match="cannot be held exactly"):
        g.gfql(query, engine=engine)


@pytest.mark.parametrize("name", list(EXACT))
@pytest.mark.parametrize("engine", ENGINES)
def test_ids_that_stay_exact_still_match(engine: str, name: str) -> None:
    src, dst = EXACT[name]
    assert pairs(graph(engine, src, dst).gfql(MATCHES[0], engine=engine)) == sorted(zip(src, dst))


@pytest.mark.parametrize("engine", ENGINES)
def test_one_integer_type_keeps_large_ids(engine: str) -> None:
    g = graph(engine, [B + 1], [B + 3], "int64")
    assert pairs(g.gfql(MATCHES[0], engine=engine)) == [(B + 1, B + 3)]


#: Pairs with an exact common integer type: no float64 is involved, so large ids must be answered.
EXACT_PAIRS = [("int64", "uint32"), ("int64", "uint16"), ("int64", "uint8"), ("uint32", "int64"), ("uint8", "int64"), ("Int64", "UInt16")]


@pytest.mark.parametrize("src_dtype, dst_dtype", EXACT_PAIRS, ids=["-".join(p) for p in EXACT_PAIRS])
def test_narrower_unsigned_columns_keep_large_ids(src_dtype: str, dst_dtype: str) -> None:
    large, small = B + 1, 7
    src, dst = (small, large) if src_dtype.lower().startswith("uint") else (large, small)
    edges = pd.DataFrame({"s": pd.Series([src], dtype=src_dtype), "d": pd.Series([dst], dtype=dst_dtype)})
    assert pairs(graphistry.edges(edges, "s", "d").gfql(MATCHES[0], engine="pandas")) == [(src, dst)]


def count_value_checks(monkeypatch: Any) -> List[int]:
    from graphistry.compute import endpoint_utils

    seen: List[int] = []
    real = endpoint_utils._float64_rounds_some

    def counted(values: Any) -> bool:
        seen.append(len(values))
        return real(values)

    monkeypatch.setattr(endpoint_utils, "_float64_rounds_some", counted)
    return seen


@pytest.mark.parametrize("engine", ENGINES)
def test_bounds_within_2_53_never_look_at_each_value(monkeypatch: Any, engine: str) -> None:
    g = graph(engine, [1, B], [2, 3])
    seen = count_value_checks(monkeypatch)
    assert pairs(g.gfql(MATCHES[0], engine=engine)) == [(1, 2), (B, 3)] and seen == []


@pytest.mark.parametrize("engine", ENGINES)
def test_a_bound_past_2_53_checks_the_values(monkeypatch: Any, engine: str) -> None:
    g = graph(engine, [2 ** 54], [2 ** 54 + 4])
    seen = count_value_checks(monkeypatch)
    assert pairs(g.gfql(MATCHES[0], engine=engine)) == [(2 ** 54, 2 ** 54 + 4)]
    assert set(seen) == {1} and len(seen) >= 2  # the Polars chain and rows paths each check


@pytest.mark.parametrize("engine", ENGINES)
def test_stored_column_facts_are_used_instead_of_a_reduction(monkeypatch: Any, engine: str) -> None:
    from graphistry.compute import endpoint_utils

    g = graph(engine, [1, 2], [2, 3]).gfql_index_col_stats(edge_columns=["s", "d"], engine=engine)
    used: List[bool] = []
    real = endpoint_utils._within_float64_exact

    def counted(end: Any, fact: Any) -> bool:
        used.append(fact is not None)
        return real(end, fact)

    monkeypatch.setattr(endpoint_utils, "_within_float64_exact", counted)
    if engine == "polars":  # the Polars check takes its bounds from the facts, so it selects nothing
        from graphistry.compute.gfql import lazy

        monkeypatch.setattr(lazy, "collect_cpu", never)
        endpoint_utils.check_mixed_sign_ids_exact_polars(g)
        return
    assert pairs(g.gfql(MATCHES[0], engine=engine)) == [(1, 2), (2, 3)] and used == [True, True]


@pytest.mark.parametrize("low, high, expected", [(0, B, True), (-B, 5, True), (0, B + 1, False), (-B - 1, 0, False)])
def test_a_fact_answers_without_touching_the_column(low: int, high: int, expected: bool) -> None:
    from graphistry.compute import endpoint_utils

    class Untouchable:
        def min(self) -> int:
            raise AssertionError("the column was read")

        max = min

    fact: Any = type("Fact", (), {"null_count": 0, "min_val": low, "max_val": high})()
    assert endpoint_utils._within_float64_exact(Untouchable(), fact) is expected


@pytest.mark.parametrize("engine", ENGINES)
def test_the_refusal_does_not_suggest_a_node_table(engine: str) -> None:
    with pytest.raises(Exception) as raised:
        graph(engine, [B + 1], [B + 3]).gfql(MATCHES[0], engine=engine)
    assert "cast both columns to one integer type" in str(raised.value) and "node table" not in str(raised.value)


@pytest.mark.parametrize("src_dtype, dst_dtype", [("Int64", "UInt64"), ("int64[pyarrow]", "uint64[pyarrow]"), ("int8", "uint64")])
def test_other_spellings_of_the_lossy_pair_are_refused(src_dtype: str, dst_dtype: str) -> None:
    """Called directly: on Arrow-backed columns a query is refused earlier, by pyarrow's own conversion."""
    from graphistry.compute.endpoint_utils import check_mixed_sign_ids_exact

    if "pyarrow" in src_dtype:
        pytest.importorskip("pyarrow")
    small = 5 if src_dtype == "int8" else B + 1
    edges = pd.DataFrame({"s": pd.Series([small], dtype=src_dtype), "d": pd.Series([B + 3], dtype=dst_dtype)})
    with pytest.raises(ValueError, match="cannot be held exactly"):
        check_mixed_sign_ids_exact(edges, "s", "d")


def never(*args: Any) -> Any:
    raise AssertionError("column facts were asked for")


@pytest.mark.parametrize("src_dtype, dst_dtype", [("int64", "int64"), ("uint64", "uint64"), ("int64", "uint32"), ("uint8", "int64"), ("Int64", "UInt16"), ("object", "object")])
def test_facts_are_not_asked_for_pairs_with_an_exact_common_type(src_dtype: str, dst_dtype: str) -> None:
    from graphistry.compute.endpoint_utils import check_mixed_sign_ids_exact

    edges = pd.DataFrame({"s": pd.Series([1], dtype=src_dtype), "d": pd.Series([2], dtype=dst_dtype)})
    check_mixed_sign_ids_exact(edges, "s", "d", never)


@pytest.mark.parametrize("dst_dtype", ["int64", "uint32"])
@pytest.mark.parametrize("engine", ENGINES)
def test_a_match_on_an_exact_pair_never_consults_the_registry(monkeypatch: Any, engine: str, dst_dtype: str) -> None:
    from graphistry.compute.gfql.index.registry import GfqlIndexRegistry

    g = graph(engine, [1, 2], [2, 3], dst_dtype)
    monkeypatch.setattr(GfqlIndexRegistry, "get_col_stats_valid", never)
    assert pairs(g.gfql(MATCHES[0], engine=engine)) == [(1, 2), (2, 3)]


@pytest.mark.parametrize("dtype, expected", [("uint64", True), ("UInt64", True), ("uint64[pyarrow]", True), ("uint32", False), ("UInt32", False),
                                             ("uint32[pyarrow]", False), ("int64", False), ("Sparse[uint64, 0]", False)])
def test_the_uint64_test_reads_the_dtype(dtype: str, expected: bool) -> None:
    from graphistry.compute.endpoint_utils import _is_uint64

    if "pyarrow" in dtype:
        pytest.importorskip("pyarrow")
    assert _is_uint64(pd.Series([1], dtype=dtype).dtype) is expected


@pytest.mark.parametrize("dtype, expected", [("uint64", True), ("uint32", False), ("int64", False)])
def test_the_uint64_test_on_cudf_dtypes(dtype: str, expected: bool) -> None:
    from graphistry.compute.endpoint_utils import _is_uint64

    cudf = pytest.importorskip("cudf")
    assert _is_uint64(cudf.Series([1], dtype=dtype).dtype) is expected


def test_a_fact_from_another_frame_object_is_not_used() -> None:
    from graphistry.compute.gfql.index.api import get_registry
    from graphistry.Engine import Engine

    g = graph("pandas", [1], [2]).gfql_index_col_stats(edge_columns=["s", "d"], engine="pandas")
    assert get_registry(g).get_col_stats_valid("edges", "s", g._edges, Engine.PANDAS) is not None
    assert get_registry(g).get_col_stats_valid("edges", "s", g._edges.copy(), Engine.PANDAS) is None


SHAPES = {
    "group-by-id": "MATCH (a)-[]->(b) RETURN a.id AS k, count(b) AS c ORDER BY k",
    "or-ids": "MATCH (a)-[]->(b) WHERE a.id IN [1, 2] OR b.g = 'a' RETURN a.id AS p",
    "or-props": "MATCH (a)-[r]->(b) WHERE a.g = 'a' OR r.t = 'B' RETURN a.id AS p",
    "two-hop-group": "MATCH (a)-[]->(m)-[]->() WITH m.s AS k, count(a.id) AS c RETURN k, c ORDER BY k",
    "node-only": "MATCH (n) RETURN n.id AS p",
}


def polars_graph(src: int, dst: int) -> Any:
    pl = pytest.importorskip("polars")
    return graphistry.edges(pl.DataFrame({"s": pl.Series([src], dtype=pl.Int64), "d": pl.Series([dst], dtype=pl.UInt64), "t": ["B"]}), "s", "d")


@pytest.mark.parametrize("ids", [(B + 1, B + 3), (3, 2 ** 64 - 1)], ids=["past-2**53", "uint64-top"])
@pytest.mark.parametrize("name", list(SHAPES))
def test_polars_refuses_cypher_shapes(name: str, ids: tuple) -> None:
    with pytest.raises(Exception, match="cannot be held exactly"):
        polars_graph(*ids).gfql(SHAPES[name], engine="polars")


@pytest.mark.parametrize("route", ["chain", "chain-two-hops", "hop", "call-degree"])
def test_polars_refuses_native_traversals(route: str) -> None:
    from graphistry.compute import e_forward, e_undirected, n

    g = polars_graph(B + 1, B + 3)
    run = {
        "chain": lambda: g.gfql([n(), e_forward(), n()], engine="polars"),
        "chain-two-hops": lambda: g.gfql([n(), e_undirected(), n(), e_forward(), n()], engine="polars"),
        "hop": lambda: g.hop(engine="polars", hops=1),
        "call-degree": lambda: g.gfql("CALL graphistry.degree()", engine="polars"),
    }[route]
    with pytest.raises(Exception, match="cannot be held exactly"):
        run()


@pytest.mark.parametrize("src_dtype, dst_dtype", [("Int64", "Int64"), ("UInt64", "UInt64"), ("Int64", "UInt32"), ("Utf8", "Utf8")])
def test_polars_pairs_with_an_exact_common_type_are_not_read(monkeypatch: Any, src_dtype: str, dst_dtype: str) -> None:
    pl = pytest.importorskip("polars")
    from graphistry.compute import endpoint_utils
    from graphistry.compute.gfql import lazy

    monkeypatch.setattr(lazy, "collect_cpu", never)
    edges = pl.LazyFrame(schema={"s": getattr(pl, src_dtype), "d": getattr(pl, dst_dtype)})
    endpoint_utils.check_mixed_sign_ids_exact_polars(graphistry.edges(edges, "s", "d"))


@pytest.mark.parametrize("dst_dtype", ["Int64", "UInt32"])
def test_polars_match_on_an_exact_pair_never_consults_the_registry(monkeypatch: Any, dst_dtype: str) -> None:
    pl = pytest.importorskip("polars")
    from graphistry.compute.gfql.index.registry import GfqlIndexRegistry

    g = graphistry.edges(pl.DataFrame({"s": pl.Series([1, 2], dtype=pl.Int64), "d": pl.Series([2, 3], dtype=getattr(pl, dst_dtype))}), "s", "d")
    monkeypatch.setattr(GfqlIndexRegistry, "get_col_stats_valid", never)
    assert pairs(g.gfql(MATCHES[0], engine="polars")) == [(1, 2), (2, 3)]
