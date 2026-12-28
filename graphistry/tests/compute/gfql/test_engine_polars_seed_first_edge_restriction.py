"""Seed-first restriction of the first relationship step in the Polars binding builder.

Default on for eligible Polars CPU shapes when resident edge rows justify it (B r2: edge-row
thresholds, no seed-count cap); route ``polars-seed-first`` is the off switch.
"""
import re
from contextlib import nullcontext, contextmanager
from typing import Any, ContextManager, Iterator, List, Tuple
from unittest.mock import patch

import pytest

pl = pytest.importorskip("polars")
import graphistry  # noqa: E402
from graphistry.compute.gfql.lazy.engine.polars import row_pipeline  # noqa: E402
from graphistry.tests.compute.gfql.engagement import assert_fast_path  # noqa: E402
from graphistry.tests.compute.gfql.routes.switch import routes_off  # noqa: E402

SEAM = "seed_first_edge_restriction"

EDGES = pl.DataFrame({
    "s": [1, 1, 2, 2, 3, 3, 4, 5, 5, 6, None, 7], "d": [2, 3, 3, 4, 4, 5, 5, 6, 1, 7, 1, None],
    "year": [2020, 2020, 2021, 2020, 2020, 2020, 2021, 2020, 2020, 2020, 2020, 2020],
    "t": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
})


def _graph(id_dtype: str = "int64") -> Any:
    edges = EDGES if id_dtype == "int64" else EDGES.with_columns(pl.col("s").cast(pl.String), pl.col("d").cast(pl.String))
    ids = sorted({v for v in EDGES["s"].to_list() + EDGES["d"].to_list() if v is not None})
    nodes = pl.DataFrame({"id": ids if id_dtype == "int64" else [str(i) for i in ids], "k": [i % 3 for i in ids]})
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


@contextmanager
def _thresholds(no_prefilter: int, with_prefilter: int, max_share: float = 1.0) -> Iterator[None]:
    """Row thresholds for the tiny fixtures; ``max_share`` lifts the seed-share limit they would all exceed."""
    saved = dict(row_pipeline._seed_first_min_edge_rows_override)
    row_pipeline._seed_first_min_edge_rows_override.clear()
    row_pipeline._seed_first_min_edge_rows_override.update(
        {"no_prefilter": no_prefilter, "with_prefilter": with_prefilter})
    try:
        with patch.object(row_pipeline, "CPU_SEED_FIRST_MAX_SEED_SHARE", max_share):
            yield
    finally:
        row_pipeline._seed_first_min_edge_rows_override.clear()
        row_pipeline._seed_first_min_edge_rows_override.update(saved)


def _scope(enabled: bool) -> ContextManager[None]:
    return nullcontext() if enabled else routes_off(["polars-seed-first"])


def _rows(graph: Any, text: str, scope: bool = True) -> List[Tuple[Any, ...]]:
    with _scope(scope):
        return sorted(tuple(r) for r in graph.gfql(text, engine="polars")._nodes.rows())


def _plans(graph: Any, text: str, scope: bool = True) -> List[str]:
    plans: List[str] = []
    original = pl.LazyFrame.collect

    def spy(self: Any, *args: Any, **kwargs: Any) -> Any:
        plans.append(self.explain(optimized=True))
        return original(self, *args, **kwargs)

    with patch.object(pl.LazyFrame, "collect", spy):
        with _scope(scope):
            graph.gfql(text, engine="polars")
    return plans


ONE_SEED_CUT = r'col\("(?:[sd]|__to__)"\)\)? == (?!\(?col\()'


def _seed_cuts(plans: List[str]) -> int:
    """Seed restrictions in the plans: one seed compares the first-step endpoint to a scalar, several test membership."""
    return len(re.findall(ONE_SEED_CUT + "|is_in", "\n".join(plans)))


FORWARD = "MATCH (a)-[r1]->(b)-[r2]->(c) WHERE a.id = {a} AND r1.year = 2020 AND r1.t < r2.t RETURN a.id AS a, b.id AS b, c.id AS c, r1.t AS t1, r2.t AS t2 ORDER BY t1, t2"
REVERSE = "MATCH (a)<-[r1]-(b)<-[r2]-(c) WHERE a.id = {a} AND r1.year = 2020 AND r1.t < r2.t RETURN a.id AS a, b.id AS b, c.id AS c, r1.t AS t1, r2.t AS t2 ORDER BY t1, t2"
NO_EDGE_PREFILTER = "MATCH (a)-[r1]->(b)-[r2]->(c) WHERE a.id = {a} AND r1.t < r2.t RETURN a.id AS a, b.id AS b, c.id AS c, r1.t AS t1, r2.t AS t2 ORDER BY t1, t2"
ENGAGE = (0, 0)
NEVER = (10**12, 10**12)


def test_seed_first_row_thresholds_unit():
    assert row_pipeline._seed_first_admits(999_999, False) is False
    assert row_pipeline._seed_first_admits(1_000_000, False) is True
    assert row_pipeline._seed_first_admits(1_000_000, True) is False
    assert row_pipeline._seed_first_admits(9_999_999, True) is False
    assert row_pipeline._seed_first_admits(10_000_000, True) is True
    assert row_pipeline.cpu_seed_first_min_edge_rows("no_prefilter") == 1_000_000
    assert row_pipeline.cpu_seed_first_min_edge_rows("with_prefilter") == 10_000_000


def test_seed_first_typed_overrides():
    assert row_pipeline.cpu_seed_first_min_edge_rows("no_prefilter") == 1_000_000
    row_pipeline.set_cpu_seed_first_min_edge_rows("no_prefilter", 5)
    try:
        assert row_pipeline.cpu_seed_first_min_edge_rows("no_prefilter") == 5
        assert row_pipeline._seed_first_admits(4, False) is False
        assert row_pipeline._seed_first_admits(5, False) is True
    finally:
        row_pipeline.set_cpu_seed_first_min_edge_rows("no_prefilter", None)
    assert row_pipeline.cpu_seed_first_min_edge_rows("no_prefilter") == 1_000_000
    with pytest.raises(ValueError):
        row_pipeline.set_cpu_seed_first_min_edge_rows("no_prefilter", -1)
    with pytest.raises(ValueError):
        row_pipeline.set_cpu_seed_first_min_edge_rows("no_prefilter", True)
    with pytest.raises(ValueError):
        row_pipeline.set_cpu_seed_first_min_edge_rows("bogus", 1)


@pytest.mark.route_engaged("polars-seed-first")
def test_route_engagement_is_pinned_by_gfql_explain():
    g = _graph()
    with _thresholds(*ENGAGE):
        assert_fast_path(g, FORWARD.format(a=1), SEAM, served=True, engine="polars")
    with _thresholds(*NEVER):
        assert_fast_path(g, FORWARD.format(a=1), SEAM, served=False, engine="polars")


@pytest.mark.parametrize("threshold, served", [(13, False), (12, True), (11, True)],
                         ids=["below", "at", "above"])
@pytest.mark.route_engaged("polars-seed-first")
def test_edge_row_threshold_with_prefilter_below_at_above(threshold, served):
    """FORWARD carries an edge-alias prefilter (r1.year = 2020) -> the with_prefilter threshold."""
    g, text = _graph(), FORWARD.format(a=1)
    with _thresholds(0, threshold):
        assert_fast_path(g, text, SEAM, served=served, engine="polars")
    with _thresholds(0, threshold):
        on = _rows(g, text)
    with routes_off(["polars-seed-first"]):
        off = _rows(g, text)
    assert on == off


@pytest.mark.parametrize("threshold, served", [(13, False), (12, True), (11, True)],
                         ids=["below", "at", "above"])
@pytest.mark.route_engaged("polars-seed-first")
def test_edge_row_threshold_no_prefilter_below_at_above(threshold, served):
    """NO_EDGE_PREFILTER has no edge-alias prefilter -> the no_prefilter threshold (1M default)."""
    g, text = _graph(), NO_EDGE_PREFILTER.format(a=1)
    with _thresholds(threshold, 0):
        assert_fast_path(g, text, SEAM, served=served, engine="polars")


@pytest.mark.parametrize("id_dtype", ["int64", "string"])
@pytest.mark.parametrize("template", [FORWARD, REVERSE], ids=["forward", "reverse"])
@pytest.mark.parametrize("seed", [1, 2, 5, 7, 99])
def test_restricted_plan_equals_unrestricted(id_dtype, template, seed):
    graph, value = _graph(id_dtype), (seed if id_dtype == "int64" else '"%d"' % seed)
    text = template.format(a=value)
    with _thresholds(*ENGAGE):
        restricted = _rows(graph, text)
    with _thresholds(*NEVER):
        unrestricted = _rows(graph, text)
    assert restricted == unrestricted


@pytest.mark.route_engaged("polars-seed-first")
@pytest.mark.parametrize("seeds, cut", [("a.id = 1", ONE_SEED_CUT), ("a.id IN [1, 2]", "is_in")], ids=["one seed", "two seeds"])
def test_the_seed_restriction_joins_the_prefilter_pass_in_one_filter_node(seeds, cut):
    text = FORWARD.format(a=1).replace("a.id = 1", seeds)
    with _thresholds(*ENGAGE):
        plan = "\n".join(_plans(_graph(), text))
    assert re.search(f'FILTER .*year.*&.*{cut}', plan) or re.search(f'FILTER .*{cut}.*&.*year', plan), plan[:2000]
    assert ("is_in" in plan) == (cut == "is_in")


def test_negative_route_the_restriction_is_off_when_disabled_or_over_threshold():
    text = FORWARD.format(a=1)
    with _thresholds(*ENGAGE):
        assert _seed_cuts(_plans(_graph(), text, scope=False)) == 0
    with _thresholds(*NEVER):
        assert _seed_cuts(_plans(_graph(), text)) == 0


@pytest.mark.parametrize("text", [
    "MATCH (a)-[r1]-(b)-[r2]->(c) WHERE a.id = 1 AND r1.year = 2020 RETURN count(*) AS n",
], ids=["undirected"])
def test_negative_route_other_shapes_never_take_the_restriction(text):
    with _thresholds(*ENGAGE):
        assert _seed_cuts(_plans(_graph(), text)) == 0


def test_variable_length_first_step_never_takes_the_restriction(monkeypatch):
    calls: List[int] = []
    real = row_pipeline._seed_first_restrict
    monkeypatch.setattr(row_pipeline, "_seed_first_restrict", lambda *a, **k: calls.append(1) or real(*a, **k))
    text = "MATCH (a)-[r1*1..2]->(c) WHERE a.id = 1 AND r1.year = 2020 RETURN c.id AS c ORDER BY c"
    with _thresholds(*ENGAGE):
        assert _rows(_graph(), text, scope=False) == _rows(_graph(), text)
    assert not calls


@pytest.mark.route_engaged("polars-seed-first")
def test_only_the_first_relationship_step_is_restricted():
    with _thresholds(*ENGAGE):
        plans = _plans(_graph(), FORWARD.format(a=1))
    assert _seed_cuts(plans) == 1, "\n".join(plans)[:2000]


def test_seeds_empty_duplicate_null_and_unknown_return_the_same_rows():
    graph = _graph()
    for seeds in ("a.id IN [1, 1, 2]", "a.id = 99", "a.id IS NULL", "a.k = 1"):
        text = f"MATCH (a)-[r1]->(b)-[r2]->(c) WHERE {seeds} AND r1.year = 2020 AND r1.t < r2.t RETURN a.id AS a, c.id AS c, r1.t AS t1, r2.t AS t2 ORDER BY t1, t2"
        with _thresholds(*ENGAGE):
            restricted = _rows(graph, text)
        with _thresholds(*NEVER):
            unrestricted = _rows(graph, text)
        assert restricted == unrestricted, seeds


def test_mismatched_endpoint_and_node_id_dtypes_keep_the_honest_decline():
    """String edge endpoints over integer node ids: the binding join declines on its own SchemaError, the restriction must not turn that into a new error."""
    from graphistry.compute.ast import e_forward, n, serialize_binding_ops
    from graphistry.compute.gfql.lazy.engine.polars.row_pipeline import binding_rows_polars

    bad = graphistry.nodes(pl.DataFrame({"id": [0, 1]}), "id").edges(pl.DataFrame({"s": ["0"], "d": ["1"]}), "s", "d")
    with _thresholds(*ENGAGE):
        assert binding_rows_polars(bad, serialize_binding_ops([n(name="a"), e_forward(), n(name="b")])) is None


def test_an_unfiltered_first_node_covers_every_node_and_takes_no_restriction():
    """Q3/Q4 shape: the first node is unconstrained, so the seed set is every node and a membership filter could only add work."""
    text = "MATCH ()-[r1]->(b)-[r2]->() WHERE r1.year = 2020 AND r1.t < r2.t RETURN count(*) AS n"
    with _thresholds(*ENGAGE):
        assert _seed_cuts(_plans(_graph(), text)) == 0
        assert _rows(_graph(), text, scope=False) == _rows(_graph(), text)


def test_route_off_takes_the_general_path_and_returns_identical_rows():
    """named route polars-seed-first: with the route switched off the helper declines and the join alone answers, with the same rows"""
    graph, text = _graph(), FORWARD.format(a=1)
    with _thresholds(*ENGAGE):
        on = _rows(graph, text)
        with routes_off(["polars-seed-first"]):
            assert _seed_cuts(_plans(graph, text)) == 0
            off = _rows(graph, text)
    assert on == off


def _skewed_graph(seed: int = 5) -> Any:
    """one hub origin owning 60% of the year's edges, the rest spread over many origins; seeds below are chosen from the DATA (degree quantiles), not from a list"""
    import numpy as np

    rng = np.random.default_rng(seed)
    n, rows = 40, 3000
    src = np.where(rng.random(rows) < 0.6, 0, rng.integers(1, n, rows))
    dst = rng.integers(0, n, rows)
    edges = pl.DataFrame({"s": src, "d": dst, "year": [2020] * rows, "t": list(range(rows))})
    return graphistry.nodes(pl.DataFrame({"id": list(range(n)), "k": [i % 5 for i in range(n)]}), "id").edges(edges, "s", "d")


@pytest.mark.route_engaged("polars-seed-first")
def test_matched_selective_and_hub_seeds_both_engage_and_both_match_the_general_path(monkeypatch):
    """wins and the counterexample side by side: a selective seed (retained share <= 5% of the year's edges) and the hub seed (>= 50%) take the same route and return the same rows as the general path; the hub case is the documented no-win class (the restriction cannot reduce rows below half there)"""
    graph = _skewed_graph()
    out_deg = graph._edges.group_by("s").len().sort(["len", "s"])
    hub = int(out_deg["s"][-1])
    selective = int(out_deg["s"][max(0, out_deg.height // 10)])      # 10th percentile of out-degree among origins that have edges
    total = graph._edges.height
    share = {seed: int(out_deg.filter(pl.col("s") == seed)["len"][0]) / total for seed in (hub, selective)}
    assert share[hub] >= 0.5 and share[selective] <= 0.05, share
    engaged: List[bool] = []
    real = row_pipeline._seed_first_restrict
    monkeypatch.setattr(row_pipeline, "_seed_first_restrict", lambda *a, **k: engaged.append(True) or real(*a, **k))
    with _thresholds(*ENGAGE):
        for seed in (hub, selective):
            text = FORWARD.format(a=seed)
            on = _rows(graph, text)
            with routes_off(["polars-seed-first"]):
                off = _rows(graph, text)
            assert on == off, seed
    assert len(engaged) >= 2   # both seeds reached the restriction helper


@pytest.mark.route_engaged("polars-seed-first")
def test_default_on_engages_and_route_off_takes_the_general_path_and_matches_rows(monkeypatch):
    graph, text = _graph(), FORWARD.format(a=1)
    calls = []
    real = row_pipeline._seed_first_restrict
    monkeypatch.setattr(row_pipeline, "_seed_first_restrict", lambda *a, **k: calls.append(1) or real(*a, **k))
    with _thresholds(*ENGAGE):
        assert _seed_cuts(_plans(graph, text)) == 1
        assert calls
        calls.clear()
        assert _seed_cuts(_plans(graph, text, scope=False)) == 0
        off_rows = _rows(graph, text, scope=False)
        assert not calls
        with routes_off(["polars-seed-first"]):
            assert _rows(graph, text) == off_rows


@pytest.mark.route_engaged("polars-seed-first")
def test_route_switch_restores_after_nested_use():
    text = FORWARD.format(a=1)
    with _thresholds(*ENGAGE):
        assert _seed_cuts(_plans(_graph(), text)) == 1
        with routes_off(["polars-seed-first"]):
            assert _seed_cuts(_plans(_graph(), text)) == 0
        assert _seed_cuts(_plans(_graph(), text)) == 1


def test_gpu_target_never_takes_the_cpu_seed_first_restriction(monkeypatch):
    """The seed-first edge restriction is a CPU route: on the GPU target the general binding join runs."""
    from graphistry.compute.ast import e_forward, n, serialize_binding_ops
    from graphistry.compute.gfql import lazy
    from graphistry.compute.gfql.lazy import ExecutionTarget, target_mode
    from graphistry.compute.gfql.lazy.engine.polars.row_pipeline import binding_rows_polars

    graph = _graph()
    ops = serialize_binding_ops([n(name="a", filter_dict={"id": 1}), e_forward(), n(name="b")])
    calls: List[int] = []
    real = row_pipeline._seed_first_restrict
    monkeypatch.setattr(row_pipeline, "_seed_first_restrict", lambda *a, **k: calls.append(1) or real(*a, **k))
    monkeypatch.setattr(lazy, "collect", lambda lf, **kw: pl.DataFrame())
    with _thresholds(*ENGAGE):
        with target_mode(ExecutionTarget.GPU):
            assert binding_rows_polars(graph, ops) is not None
        assert not calls
        with target_mode(ExecutionTarget.CPU):
            assert binding_rows_polars(graph, ops) is not None
        assert calls


def test_pandas_engine_is_unaffected_by_the_route():
    """Sibling engine: the pandas GFQL path does not use the Polars binding builder; the typed scope changes nothing."""
    import pandas as pd

    edges = pd.DataFrame(EDGES.to_dicts())
    ids = sorted({v for v in EDGES["s"].to_list() + EDGES["d"].to_list() if v is not None})
    nodes = pd.DataFrame({"id": ids, "k": [i % 3 for i in ids]})
    graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    text = FORWARD.format(a=1)
    on = sorted(tuple(r) for r in graph.gfql(text, engine="pandas")._nodes.itertuples(index=False, name=None))
    with routes_off(["polars-seed-first"]):
        off = sorted(tuple(r) for r in graph.gfql(text, engine="pandas")._nodes.itertuples(index=False, name=None))
    assert [[str(v) for v in row] for row in on] == [[str(v) for v in row] for row in off]
    with _thresholds(*ENGAGE):
        assert [[str(v) for v in row] for row in on] == [[str(v) for v in row] for row in _rows(_graph(), text)]


@pytest.mark.parametrize("lazy_nodes,lazy_edges", [(False, True), (True, False), (True, True)],
                         ids=["edges", "nodes", "both"])
def test_lazy_frames_given_to_the_builder_decline_the_restriction(lazy_nodes: bool, lazy_edges: bool) -> None:
    """The restriction reads row counts, which a lazy frame does not have: it must decline, not fail."""
    from graphistry.compute.ast import e_forward, n, serialize_binding_ops
    from graphistry.compute.gfql.index import index_trace

    graph = _graph()
    lazy = graph.nodes(graph._nodes.lazy() if lazy_nodes else graph._nodes, "id").edges(
        graph._edges.lazy() if lazy_edges else graph._edges, "s", "d")
    ops = serialize_binding_ops([n({"id": 1}, name="a"), e_forward(name="r1"), n(name="b"), e_forward(name="r2"), n(name="c")])
    with _thresholds(*ENGAGE):
        eager = row_pipeline.binding_rows_polars(graph, ops)
        with index_trace() as steps:
            out = row_pipeline.binding_rows_polars(lazy, ops)
    assert eager is not None and out is not None and eager._nodes.height > 0
    assert sorted(out._nodes.rows()) == sorted(eager._nodes.rows())
    assert [s.get("served") for s in steps if s.get("seam") == SEAM] == [False]


@pytest.mark.route_engaged("polars-seed-first")
@pytest.mark.parametrize("kept,served", [(2, True), (5, True), (6, False), (45, False)])
def test_restriction_is_capped_by_the_share_of_nodes_the_first_filter_keeps(kept: int, served: bool) -> None:
    """A weak first-node filter keeps the plain join: cutting the edges would cost a pass and remove little."""
    from graphistry.compute.gfql.index import index_trace

    nodes = pl.DataFrame({"id": list(range(50)), "rank": list(range(50))})
    edges = pl.DataFrame({"s": [i % 50 for i in range(400)], "d": [(i * 7 + 1) % 50 for i in range(400)]})
    graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    query = f"MATCH (a)-[r1]->(b) WHERE a.rank < {kept} WITH b.id AS bid, count(*) AS n RETURN bid, n ORDER BY bid"
    with _thresholds(*ENGAGE, max_share=row_pipeline.CPU_SEED_FIRST_MAX_SEED_SHARE):
        with index_trace() as steps:
            got = graph.gfql(query, engine="polars")._nodes.rows()
        with routes_off(["polars-seed-first"]):
            plain = graph.gfql(query, engine="polars")._nodes.rows()
    assert got == plain and got
    assert [s.get("served") for s in steps if s.get("seam") == SEAM] == [served]
