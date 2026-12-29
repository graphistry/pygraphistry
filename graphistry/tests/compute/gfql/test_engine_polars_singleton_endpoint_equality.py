"""One typed endpoint id in the Polars seed-first and destination-first restrictions is a scalar comparison;
every other id set keeps the membership filter."""
from contextlib import contextmanager
from datetime import date, datetime, timedelta
from decimal import Decimal
from typing import Any, Dict, Iterator, List, Optional, Tuple
from unittest.mock import patch

import pytest

pl = pytest.importorskip("polars")
import graphistry  # noqa: E402
from graphistry.compute.gfql.index.api import index_trace  # noqa: E402
from graphistry.compute.gfql.lazy import ExecutionTarget, target_mode  # noqa: E402
from graphistry.compute.gfql.lazy.engine.polars import row_pipeline  # noqa: E402
from graphistry.tests.compute.gfql.routes.switch import routes_off  # noqa: E402
from graphistry.tests.gpu_lanes import POLARS_GPU_LANE  # noqa: E402

SAMPLES: Dict[Any, List[Any]] = {
    pl.Int32: [-2**31, 0, 7, 2**31 - 1],
    pl.Int64: [-2**63, 0, 7, 2**53 + 1, 2**63 - 1],
    pl.UInt32: [0, 7, 2**32 - 1],
    pl.UInt64: [0, 7, 2**63, 2**64 - 1],
    pl.String: ["", "7", "07", "λ-7"],
    pl.Int8: [-128, 7, 127],
    pl.Int16: [-2**15, 7, 2**15 - 1],
    pl.UInt8: [0, 7, 255],
    pl.UInt16: [0, 7, 2**16 - 1],
    pl.Float32: [0.0, 7.0, 7.5],
    pl.Float64: [0.0, 7.0, 7.5],
    pl.Date: [date(2020, 1, 1), date(2020, 1, 2)],
    pl.Boolean: [True, False],
}
EQUALITY = [pl.Int32, pl.Int64, pl.UInt32, pl.UInt64, pl.String]
MEMBERSHIP_ONLY = [dtype for dtype in SAMPLES if dtype not in EQUALITY]
ROUTES = ["polars-seed-first", "polars-destination-first"]
SEAMS = {"seed_first_edge_restriction", "destination_first_edge_restriction"}


def _column(dtype: Any) -> Any:
    """Every sample, a null and a repeat of the first sample."""
    return pl.Series("v", SAMPLES[dtype] + [None, SAMPLES[dtype][0]], dtype=dtype)


def _endpoint_filter(ids: Any) -> Tuple[Any, int]:
    """``(expression, membership calls)`` for the endpoint filter over ``ids``."""
    with patch.object(row_pipeline, "is_in_ids", wraps=row_pipeline.is_in_ids) as membership:
        expr = row_pipeline._endpoint_ids(pl.col("v"), ids)
    return expr, membership.call_count


@pytest.mark.parametrize("dtype", EQUALITY, ids=str)
def test_one_typed_id_compares_to_a_scalar_and_keeps_the_membership_rows(dtype: Any) -> None:
    frame = _column(dtype).to_frame()
    for value in SAMPLES[dtype]:
        ids = pl.Series("id", [value], dtype=dtype)
        expr, membership_calls = _endpoint_filter(ids)
        assert membership_calls == 0
        assert expr.meta.eq(pl.col("v") == pl.lit(value, dtype=dtype))
        kept = frame.filter(expr)
        assert kept.equals(frame.filter(row_pipeline.is_in_ids(pl.col("v"), ids)))
        assert kept["v"].to_list() == [value] * (2 if value == SAMPLES[dtype][0] else 1)


MEMBERSHIP_CASES = (
    [(dtype, SAMPLES[dtype][:1], "one id") for dtype in MEMBERSHIP_ONLY]
    + [(dtype, [None], "null id") for dtype in EQUALITY]
    + [(dtype, [], "no id") for dtype in EQUALITY]
    + [(dtype, SAMPLES[dtype][:2], "two ids") for dtype in EQUALITY]
    + [(dtype, [SAMPLES[dtype][0], None], "id and null") for dtype in EQUALITY]
)


@pytest.mark.parametrize("dtype, values", [case[:2] for case in MEMBERSHIP_CASES],
                         ids=[f"{case[0]} {case[2]}" for case in MEMBERSHIP_CASES])
def test_other_id_sets_keep_the_membership_filter(dtype: Any, values: List[Any]) -> None:
    frame, ids = _column(dtype).to_frame(), pl.Series("id", values, dtype=dtype)
    expr, membership_calls = _endpoint_filter(ids)
    assert membership_calls == 1
    assert frame.filter(expr).equals(frame.filter(row_pipeline.is_in_ids(pl.col("v"), ids)))


@pytest.mark.parametrize("dtype", [pl.Categorical, pl.Enum(["7", "a"])], ids=["categorical", "enum"])
def test_dictionary_ids_keep_the_membership_filter(dtype: Any) -> None:
    frame = pl.Series("v", ["7", "a", None, "7"], dtype=dtype).to_frame()
    expr, membership_calls = _endpoint_filter(pl.Series("id", ["7"], dtype=dtype))
    assert membership_calls == 1
    assert frame.filter(expr)["v"].to_list() == ["7", "7"]


#: More types a node id can have that are outside the equality list; adding any of them to the list fails here.
MORE_MEMBERSHIP_ONLY: Dict[Any, List[Any]] = {
    pl.Datetime: [datetime(2020, 1, 1), datetime(2020, 1, 2)],
    pl.Duration: [timedelta(days=1), timedelta(days=2)],
    pl.Decimal(10, 2): [Decimal("7.00"), Decimal("7.50")],
    pl.Binary: [b"7", b"x"],
}


@pytest.mark.parametrize("dtype", list(MORE_MEMBERSHIP_ONLY), ids=str)
def test_more_id_types_keep_the_membership_filter(dtype: Any) -> None:
    values = MORE_MEMBERSHIP_ONLY[dtype]
    frame = pl.Series("v", values + [None, values[0]], dtype=dtype).to_frame()
    ids = pl.Series("id", values[:1], dtype=dtype)
    expr, membership_calls = _endpoint_filter(ids)
    assert membership_calls == 1
    assert frame.filter(expr).equals(frame.filter(row_pipeline.is_in_ids(pl.col("v"), ids)))
    assert frame.filter(expr)["v"].to_list() == [values[0]] * 2


@pytest.mark.parametrize("dtype, value, neighbours", [
    (pl.Int64, 2**53 + 1, [2**53, 2**53 + 2]), (pl.UInt64, 2**64 - 1, [2**64 - 2]), (pl.Int64, -2**63, [-2**63 + 1]),
], ids=["above 2**53", "uint64 top", "int64 bottom"])
def test_a_scalar_comparison_does_not_match_a_neighbour(dtype: Any, value: int, neighbours: List[int]) -> None:
    column = pl.Series("v", neighbours + [value, None, value], dtype=dtype)
    frame = column.to_frame().with_columns(pl.Series("row", list(range(len(column)))))
    expr, membership_calls = _endpoint_filter(pl.Series("id", [value], dtype=dtype))
    assert membership_calls == 0
    assert frame.filter(expr)["row"].to_list() == [len(neighbours), len(neighbours) + 2]


@pytest.mark.parametrize("dtype", EQUALITY, ids=str)
def test_the_gpu_target_keeps_the_membership_filter(dtype: Any) -> None:
    with target_mode(ExecutionTarget.GPU):
        _, membership_calls = _endpoint_filter(pl.Series("id", SAMPLES[dtype][:1], dtype=dtype))
    assert membership_calls == 1


def _seed_cut(id_dtype: Any, ids: List[Any], endpoint_dtype: Any) -> Optional[Any]:
    state = pl.LazyFrame({row_pipeline.WALK_CURRENT_COL: pl.Series(ids, dtype=id_dtype)})
    edges = pl.LazyFrame({"end": _column(endpoint_dtype).alias("end")})
    return row_pipeline._seed_first_restrict(edges, state, state, "end", 100, 10**9, False)


def _destination_cut(id_dtype: Any, ids: List[Any], endpoint_dtype: Any) -> Optional[Any]:
    nodes = pl.LazyFrame({"id": pl.Series(ids, dtype=id_dtype)})
    oriented = pl.LazyFrame({row_pipeline.WALK_TO_COL: _column(endpoint_dtype).alias(row_pipeline.WALK_TO_COL)})
    return row_pipeline._destination_first_restrict(oriented, nodes, "id", 10**9)


CUTS = [
    pytest.param(_seed_cut, id="seed-first", marks=pytest.mark.route_engaged("polars-seed-first")),
    pytest.param(_destination_cut, id="destination-first", marks=pytest.mark.route_engaged("polars-destination-first")),
]


@pytest.mark.parametrize("cut", CUTS)
@pytest.mark.parametrize("dtype", EQUALITY, ids=str)
def test_both_restrictions_filter_one_typed_id_without_membership(cut: Any, dtype: Any) -> None:
    value = SAMPLES[dtype][-1]
    restricted = cut(dtype, [value], dtype)
    assert restricted is not None and "is_in" not in restricted.explain(optimized=False)
    assert restricted.collect().to_series().to_list() == [value]


@pytest.mark.parametrize("cut", CUTS)
@pytest.mark.parametrize("dtype, ids, kept", (
    [(dtype, SAMPLES[dtype][:2], 3) for dtype in EQUALITY]
    + [(dtype, SAMPLES[dtype][:1], 2) for dtype in (pl.Int8, pl.Int16, pl.UInt8, pl.UInt16)]
    + [(dtype, [None], 0) for dtype in EQUALITY]
    + [(dtype, [], 0) for dtype in EQUALITY]
), ids=str)
def test_both_restrictions_keep_membership_for_other_id_sets(cut: Any, dtype: Any, ids: List[Any], kept: int) -> None:
    restricted = cut(dtype, ids, dtype)
    assert restricted is not None and "is_in" in restricted.explain(optimized=False)
    assert restricted.collect().height == kept


@pytest.mark.parametrize("cut", CUTS)
@pytest.mark.parametrize("id_dtype, endpoint_dtype", [
    (pl.Int64, pl.Int32), (pl.Int32, pl.Int64), (pl.UInt32, pl.Int32), (pl.UInt64, pl.Int64), (pl.Int64, pl.String),
], ids=str)
def test_both_restrictions_decline_an_endpoint_of_another_dtype(cut: Any, id_dtype: Any, endpoint_dtype: Any) -> None:
    assert cut(id_dtype, SAMPLES[id_dtype][:1], endpoint_dtype) is None


@pytest.mark.parametrize("cut", CUTS)
@pytest.mark.parametrize("id_dtype, endpoint_dtype", [(pl.String, pl.Categorical), (pl.Categorical, pl.String)], ids=str)
def test_both_restrictions_decline_text_against_categorical(cut: Any, id_dtype: Any, endpoint_dtype: Any) -> None:
    ids = pl.Series(["7"], dtype=id_dtype)
    frame = pl.Series(["7", "x", None], dtype=endpoint_dtype)
    if cut is _seed_cut:
        state = pl.LazyFrame({row_pipeline.WALK_CURRENT_COL: ids})
        assert row_pipeline._seed_first_restrict(frame.alias("end").to_frame().lazy(), state, state, "end", 100, 10**9, False) is None
    else:
        oriented = frame.alias(row_pipeline.WALK_TO_COL).to_frame().lazy()
        assert row_pipeline._destination_first_restrict(oriented, pl.LazyFrame({"id": ids}), "id", 10**9) is None


EDGE_ROWS = {
    "s": [1, 1, 2, 2, 3, 3, 4, 5, 5, 6, None, 7, 1, 3], "d": [2, 3, 3, 4, 4, 5, 5, 6, 1, 7, 1, None, 3, 4],
    "month": [1, 1, 1, 2, 2, 1, 2, 1, 1, 2, 1, 1, 2, 2], "t": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14],
}
TWO_HOP = (
    "MATCH (a)-[r1]->(b)-[r2]->(c) WHERE {seed} AND {end} AND r1.t < r2.t "
    "RETURN r1.month AS month, count(*) AS n ORDER BY month"
)


def _graph(dtype: Any, lazy: bool = False) -> Any:
    edges = pl.DataFrame(EDGE_ROWS).with_columns(pl.col("s").cast(dtype), pl.col("d").cast(dtype))
    nodes = pl.DataFrame({"id": list(range(1, 8))}).with_columns(pl.col("id").cast(dtype))
    return graphistry.nodes(nodes.lazy() if lazy else nodes, "id").edges(edges.lazy() if lazy else edges, "s", "d")


def _text(dtype: Any, seed: str = "a.id = {}", end: str = "c.id = {}") -> str:
    quote = "'{}'" if dtype == pl.String else "{}"
    return TWO_HOP.format(seed=seed.format(quote.format(1)), end=end.format(quote.format(4)))


@contextmanager
def _small_tables_admitted() -> Iterator[None]:
    saved = dict(row_pipeline._seed_first_min_edge_rows_override)
    row_pipeline._seed_first_min_edge_rows_override.update({"no_prefilter": 0, "with_prefilter": 0})
    try:
        with patch.object(row_pipeline, "CPU_DESTINATION_FIRST_EDGES_PER_ID", 1), \
                patch.object(row_pipeline, "CPU_SEED_FIRST_MAX_SEED_SHARE", 1.0):
            yield
    finally:
        row_pipeline._seed_first_min_edge_rows_override.clear()
        row_pipeline._seed_first_min_edge_rows_override.update(saved)


def _run(graph: Any, text: str, engine: str = "polars") -> Tuple[List[Tuple[Any, ...]], List[str]]:
    """``(rows, optimized plans)`` of one query with small tables admitted."""
    plans: List[str] = []
    collect = pl.LazyFrame.collect

    def plan_spy(self: Any, *args: Any, **kwargs: Any) -> Any:
        plans.append(self.explain(optimized=True))
        return collect(self, *args, **kwargs)

    with _small_tables_admitted(), patch.object(pl.LazyFrame, "collect", plan_spy):
        rows = [tuple(r) for r in graph.gfql(text, engine=engine)._nodes.rows()]
    return rows, plans


def _restrictions(graph: Any, text: str, engine: str = "polars") -> List[Tuple[List[Any], bool]]:
    """``(ids, used membership)`` per endpoint restriction the query took."""
    taken: List[Tuple[List[Any], bool]] = []
    endpoint_ids = row_pipeline._endpoint_ids

    def spy(expr: Any, ids: Any) -> Any:
        with patch.object(row_pipeline, "is_in_ids", wraps=row_pipeline.is_in_ids) as membership:
            out = endpoint_ids(expr, ids)
        taken.append((sorted(ids.to_list()), membership.called))
        return out

    with _small_tables_admitted(), patch.object(row_pipeline, "_endpoint_ids", spy):
        graph.gfql(text, engine=engine)
    return taken


def _general_rows(graph: Any, text: str) -> List[Tuple[Any, ...]]:
    with _small_tables_admitted(), routes_off(ROUTES):
        return [tuple(r) for r in graph.gfql(text, engine="polars")._nodes.rows()]


def _pandas_rows(dtype: Any, text: str) -> List[Tuple[Any, ...]]:
    graph = _graph(dtype)
    frames = graphistry.nodes(graph._nodes.to_pandas(), "id").edges(graph._edges.to_pandas(), "s", "d")
    return [tuple(r) for r in frames.gfql(text, engine="pandas")._nodes.itertuples(index=False, name=None)]


@pytest.mark.route_engaged(*ROUTES)
@pytest.mark.parametrize("dtype", [pl.String, pl.Int64, pl.Int32], ids=str)
def test_a_two_hop_between_one_seed_and_one_destination_has_no_membership_filter(dtype: Any) -> None:
    graph, text = _graph(dtype), _text(dtype)
    with _small_tables_admitted(), index_trace() as steps:
        graph.gfql(text, engine="polars")
    assert SEAMS <= {step["seam"] for step in steps if step.get("served")}
    rows, plans = _run(graph, text)
    assert not any("is_in" in plan for plan in plans)
    assert rows == [(1, 3), (2, 1)] == _general_rows(graph, text) == _pandas_rows(dtype, text)
    one, four = ("1", "4") if dtype == pl.String else (1, 4)
    assert _restrictions(graph, text) == [([one], False), ([four], False)]


@pytest.mark.route_engaged(*ROUTES)
@pytest.mark.parametrize("dtype, seed, end, taken", [
    (pl.Int64, "a.id IN [{}, 3]", "c.id = {}", [([1, 3], True), ([4], False)]),
    (pl.Int64, "a.id = {}", "c.id IN [{}, 5]", [([1], False), ([4, 5], True)]),
    (pl.String, "a.id IN [{}, '3']", "c.id IN [{}, '5']", [(["1", "3"], True), (["4", "5"], True)]),
    (pl.Int16, "a.id = {}", "c.id = {}", [([1], True), ([4], True)]),
], ids=["two seeds", "two destinations", "two text ids each side", "int16 ids"])
def test_other_two_hops_keep_the_membership_filter(dtype: Any, seed: str, end: str, taken: List[Tuple[List[Any], bool]]) -> None:
    graph, text = _graph(dtype), _text(dtype, seed, end)
    assert _restrictions(graph, text) == taken
    assert _run(graph, text)[0] == _general_rows(graph, text) == _pandas_rows(dtype, text) != []


@pytest.mark.parametrize("dtype, seed, end", [
    (pl.Int32, "a.id = {}", "c.id = {}"), (pl.Int16, "a.id = {}", "c.id = {}"),
    (pl.Int64, "a.id IN [{}, 3]", "c.id = {}"), (pl.Int64, "a.id = {}", "c.id IN [{}, 5]"),
    (pl.String, "a.id IN [{}, '3']", "c.id IN [{}, '5']"),
], ids=["int32", "int16", "two seeds", "two destinations", "two text ids each side"])
def test_two_hop_rows_match_the_general_path_and_pandas(dtype: Any, seed: str, end: str) -> None:
    graph, text = _graph(dtype), _text(dtype, seed, end)
    assert _run(graph, text)[0] == _general_rows(graph, text) == _pandas_rows(dtype, text) != []


@pytest.mark.route_engaged(*ROUTES)
def test_a_two_hop_over_categorical_ids_keeps_the_membership_filter_and_the_rows() -> None:
    edges = pl.DataFrame(EDGE_ROWS).with_columns(pl.col("s").cast(pl.String).cast(pl.Categorical), pl.col("d").cast(pl.String).cast(pl.Categorical))
    nodes = pl.DataFrame({"id": [str(i) for i in range(1, 8)]}).with_columns(pl.col("id").cast(pl.Categorical))
    graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    text = _text(pl.String)
    taken = _restrictions(graph, text)
    assert taken != [] and all(used_membership for _, used_membership in taken)
    assert _run(graph, text)[0] == _general_rows(graph, text) == [(1, 3), (2, 1)]


def _endpoint(dtype: Any, alias: str, value: Optional[int]) -> str:
    if value is None:
        return f"{alias}.id IS NULL"
    return f"{alias}.id = '{value}'" if dtype == pl.String else f"{alias}.id = {value}"


@pytest.mark.parametrize("dtype", [pl.String, pl.Int64], ids=str)
@pytest.mark.parametrize("seed, end", [(1, None), (None, 4), (1, 99), (99, 4)],
                         ids=["null destination", "null seed", "absent destination", "absent seed"])
def test_null_and_absent_endpoints_give_the_rows_of_the_general_path(dtype: Any, seed: Optional[int], end: Optional[int]) -> None:
    graph = _graph(dtype)
    text = TWO_HOP.format(seed=_endpoint(dtype, "a", seed), end=_endpoint(dtype, "c", end))
    assert _run(graph, text)[0] == _general_rows(graph, text) == _pandas_rows(dtype, text) == []


@pytest.mark.route_engaged(*ROUTES)
@pytest.mark.parametrize("dtype", [pl.String, pl.Int64], ids=str)
@pytest.mark.parametrize("seed, end", [(1, 99), (99, 4)], ids=["absent destination", "absent seed"])
def test_an_absent_endpoint_reaches_its_restriction_with_no_id(dtype: Any, seed: int, end: int) -> None:
    graph = _graph(dtype)
    text = TWO_HOP.format(seed=_endpoint(dtype, "a", seed), end=_endpoint(dtype, "c", end))
    taken = _restrictions(graph, text)
    assert len(taken) == 2 and ([], True) in taken


@pytest.mark.parametrize("text", [
    "MATCH ()-[r1]->(n)-[r2]->() WHERE r1.month = 1 AND r1.t < r2.t "
    "WITH n.id AS node, count(DISTINCT r1.t) AS cnt RETURN node, cnt ORDER BY cnt DESC, node ASC LIMIT 10",
    "MATCH ()-[r1]->()-[r2]->()-[r3]->() WHERE r1.month = 1 AND r1.t < r2.t AND r2.t < r3.t RETURN count(DISTINCT r1.t) AS cnt",
], ids=["two hops", "three hops"])
def test_unconstrained_endpoints_take_no_endpoint_restriction(text: str) -> None:
    graph = _graph(pl.String)
    assert _restrictions(graph, text) == []
    assert _run(graph, text)[0] == _general_rows(graph, text) == _pandas_rows(pl.String, text) != []


@pytest.mark.parametrize("dtype", [pl.String, pl.Int64], ids=str)
def test_lazy_frames_give_the_same_rows(dtype: Any) -> None:
    text = _text(dtype)
    assert _run(_graph(dtype, lazy=True), text)[0] == _run(_graph(dtype), text)[0] == [(1, 3), (2, 1)]


@pytest.mark.route_engaged(*ROUTES)
@pytest.mark.parametrize("dtype", [pl.String, pl.Int64], ids=str)
def test_lazy_frames_take_the_same_restrictions(dtype: Any) -> None:
    text = _text(dtype)
    assert _restrictions(_graph(dtype, lazy=True), text) == _restrictions(_graph(dtype), text) != []


@pytest.mark.route_engaged(*ROUTES)
def test_the_gpu_target_attempts_neither_restriction(monkeypatch: pytest.MonkeyPatch) -> None:
    from graphistry.compute.ast import e_forward, n, serialize_binding_ops
    from graphistry.compute.gfql import lazy

    calls: List[str] = []
    for name in ("_seed_first_restrict", "_destination_first_restrict"):
        monkeypatch.setattr(row_pipeline, name, lambda *args, _name=name: calls.append(_name))
    monkeypatch.setattr(lazy, "collect", lambda lf, **kw: pl.DataFrame())
    ops = serialize_binding_ops([n({"id": 1}, name="a"), e_forward(), n({"id": 4}, name="c")])
    graph = _graph(pl.Int64)
    with _small_tables_admitted():
        with target_mode(ExecutionTarget.GPU):
            assert row_pipeline.binding_rows_polars(graph, ops) is not None
        assert calls == []
        with target_mode(ExecutionTarget.CPU):
            row_pipeline.binding_rows_polars(graph, ops)
    assert sorted(calls) == ["_destination_first_restrict", "_seed_first_restrict"]


@pytest.mark.skipif(not POLARS_GPU_LANE, reason="requires actual polars-gpu")
@pytest.mark.parametrize("dtype", [pl.String, pl.Int64], ids=str)
def test_polars_gpu_takes_no_endpoint_restriction_and_gives_the_same_rows(dtype: Any) -> None:
    graph, text = _graph(dtype), _text(dtype)
    assert _restrictions(graph, text, engine="polars-gpu") == []
    assert _run(graph, text, engine="polars-gpu")[0] == [(1, 3), (2, 1)]
