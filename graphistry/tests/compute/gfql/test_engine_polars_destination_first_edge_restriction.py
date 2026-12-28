"""Destination-first restriction in the Polars binding builder: a membership filter in place of the semi join
when the filtered destination keeps few nodes; route ``polars-destination-first`` is the off switch."""
from contextlib import contextmanager
from typing import Any, Iterator, List, Tuple
from unittest.mock import patch

import pytest

pl = pytest.importorskip("polars")
import graphistry  # noqa: E402
from graphistry.compute.gfql.index.api import index_trace  # noqa: E402
from graphistry.compute.gfql.lazy.engine.polars import row_pipeline  # noqa: E402
from graphistry.tests.compute.gfql.engagement import assert_fast_path  # noqa: E402
from graphistry.tests.compute.gfql.routes.switch import routes_off  # noqa: E402
from graphistry.tests.gpu_lanes import POLARS_GPU_LANE  # noqa: E402

SEAM = "destination_first_edge_restriction"

EDGES = pl.DataFrame({
    "s": [1, 1, 2, 2, 3, 3, 4, 5, 5, 6, None, 7], "d": [2, 3, 3, 4, 4, 5, 5, 6, 1, 7, 1, None],
    "t": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
})
QUERY = "MATCH (a)-[r1]->(b)-[r2]->(c) WHERE a.id = {a} AND c.k = {k} AND r1.t < r2.t RETURN a.id AS a, b.id AS b, c.id AS c, r1.t AS t1, r2.t AS t2 ORDER BY t1, t2"
UNFILTERED = "MATCH (a)-[r1]->(b)-[r2]->(c) WHERE a.id = 1 AND r1.t < r2.t RETURN a.id AS a, c.id AS c, r1.t AS t1, r2.t AS t2 ORDER BY t1, t2"


def _graph(text_ids: bool = False) -> Any:
    edges = EDGES.with_columns(pl.col("s").cast(pl.String), pl.col("d").cast(pl.String)) if text_ids else EDGES
    ids = sorted({v for v in EDGES["s"].to_list() + EDGES["d"].to_list() if v is not None})
    nodes = pl.DataFrame({"id": [str(i) for i in ids] if text_ids else ids, "k": [i % 3 for i in ids]})
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


@contextmanager
def _small_tables_admitted() -> Iterator[None]:
    saved = dict(row_pipeline._seed_first_min_edge_rows_override)
    row_pipeline._seed_first_min_edge_rows_override.update({"no_prefilter": 0, "with_prefilter": 0})
    try:
        with patch.object(row_pipeline, "CPU_DESTINATION_FIRST_EDGES_PER_ID", 1):
            yield
    finally:
        row_pipeline._seed_first_min_edge_rows_override.clear()
        row_pipeline._seed_first_min_edge_rows_override.update(saved)


def _rows(graph: Any, text: str, off: bool = False) -> List[Tuple[Any, ...]]:
    if off:
        with routes_off(["polars-destination-first"]):
            return _rows(graph, text)
    return [tuple(r) for r in graph.gfql(text, engine="polars")._nodes.rows()]


def _pandas_rows(graph: Any, text: str) -> List[Tuple[Any, ...]]:
    frames = graphistry.nodes(graph._nodes.to_pandas(), "id").edges(graph._edges.to_pandas(), "s", "d")
    return [tuple(r) for r in frames.gfql(text, engine="pandas")._nodes.itertuples(index=False, name=None)]


@pytest.mark.parametrize("a, k", [(1, 0), (1, 1), (2, 2), (5, 0), (7, 1), (1, 9)])
def test_same_rows_with_the_cut_the_semi_join_and_pandas(a: int, k: int) -> None:
    graph, text = _graph(), QUERY.format(a=a, k=k)
    with _small_tables_admitted():
        cut = _rows(graph, text)
        joined = _rows(graph, text, off=True)
    assert cut == joined == _pandas_rows(graph, text)


@pytest.mark.route_engaged("polars-destination-first", "polars-bindings-select")
def test_a_filtered_destination_is_cut_by_membership() -> None:
    with _small_tables_admitted():
        assert_fast_path(_graph(), QUERY.format(a=1, k=0), SEAM, served=True, engine="polars")


@pytest.mark.route_engaged("polars-destination-first", "polars-bindings-select")
def test_a_small_edge_table_keeps_the_semi_join() -> None:
    assert_fast_path(_graph(), QUERY.format(a=1, k=0), SEAM, served=False, engine="polars")


@pytest.mark.route_engaged("polars-destination-first", "polars-bindings-select")
def test_a_broad_destination_filter_keeps_the_semi_join() -> None:
    with _small_tables_admitted(), patch.object(row_pipeline, "CPU_DESTINATION_FIRST_MAX_IDS", 1):
        assert_fast_path(_graph(), QUERY.format(a=1, k=0), SEAM, served=False, engine="polars")


def test_an_unfiltered_destination_is_not_touched() -> None:
    with _small_tables_admitted(), patch.object(row_pipeline, "_destination_first_restrict") as cut:
        assert _rows(_graph(), UNFILTERED) == _pandas_rows(_graph(), UNFILTERED)
    cut.assert_not_called()


def test_string_ids_give_the_same_rows() -> None:
    graph = _graph(text_ids=True)
    text = QUERY.format(a="'1'", k=0)
    with _small_tables_admitted():
        assert _rows(graph, text) == _rows(graph, text, off=True) == _pandas_rows(graph, text)


@pytest.mark.route_engaged("polars-destination-first")
@pytest.mark.parametrize("edge_rows, ids, served", [
    (100_000, 1, False), (999_999, 1, False),
    (1_000_000, 10_000, True), (1_000_000, 10_001, False),
    (3_000_000, 30_000, True), (3_000_000, 30_001, False),
    (12_000_000, 50_000, True), (12_000_000, 50_001, False),
])
def test_the_cut_takes_one_id_per_hundred_edges_up_to_fifty_thousand(edge_rows: int, ids: int, served: bool) -> None:
    nodes = pl.LazyFrame({"id": list(range(ids))})
    oriented = pl.LazyFrame({row_pipeline.WALK_TO_COL: [0, ids]})
    cut = row_pipeline._destination_first_restrict(oriented, nodes, "id", edge_rows)
    assert (cut is not None) == served
    if cut is not None:
        assert cut.collect().to_series().to_list() == [0]


@pytest.mark.route_engaged("polars-destination-first", "polars-bindings-select")
def test_edge_ends_of_another_dtype_than_the_node_ids_keep_the_semi_join() -> None:
    graph = _graph()
    narrow = graph.edges(graph._edges.with_columns(pl.col("s").cast(pl.Int32), pl.col("d").cast(pl.Int32)), "s", "d")
    with _small_tables_admitted():
        assert_fast_path(narrow, QUERY.format(a=1, k=0), SEAM, served=False, engine="polars")
        assert _rows(narrow, QUERY.format(a=1, k=0)) == _pandas_rows(_graph(), QUERY.format(a=1, k=0))


@pytest.mark.parametrize("extra", ["null id", "repeated id"])
def test_null_and_repeated_destination_ids_give_the_rows_of_the_semi_join(extra: str) -> None:
    graph = _graph()
    repeated = graph._nodes.filter(pl.col("id") == 3)
    added = repeated if extra == "repeated id" else repeated.with_columns(pl.lit(None, dtype=pl.Int64).alias("id"))
    other = graph.nodes(pl.concat([graph._nodes, added]), "id")
    with _small_tables_admitted():
        for k in (0, 1, 2):
            text = QUERY.format(a=1, k=k)
            assert _rows(other, text) == _rows(other, text, off=True)


def test_lazy_frames_are_collected_before_the_builder_and_give_the_same_rows() -> None:
    graph = _graph()
    lazy = graph.nodes(graph._nodes.lazy(), "id").edges(graph._edges.lazy(), "s", "d")
    with _small_tables_admitted():
        assert _rows(lazy, QUERY.format(a=1, k=0)) == _rows(graph, QUERY.format(a=1, k=0))


@pytest.mark.skipif(not POLARS_GPU_LANE, reason="requires actual polars-gpu")
def test_a_gpu_target_never_tries_the_cut_and_records_no_decision() -> None:
    with _small_tables_admitted(), patch.object(row_pipeline, "_destination_first_restrict") as cut, index_trace() as steps:
        _graph().gfql(QUERY.format(a=1, k=0), engine="polars-gpu")
    cut.assert_not_called()
    assert [s for s in steps if s.get("seam") == SEAM] == []

