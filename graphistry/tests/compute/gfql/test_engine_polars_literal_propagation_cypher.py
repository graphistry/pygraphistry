"""Public Cypher shapes of the Airlines Q3/Q4 patterns on tiny hand graphs: the equality literal reaches the later relationship aliases (derived alias prefilter), results equal an
independent plain-Python oracle, a non-simple spelling keeps the original plan with equal results, and a GPU-conditional strict-collect probe pins the strict-GPU execution path.
No flight dataset: the graphs are a dozen edges, the oracle enumerates edge rows directly (relationship uniqueness: a path may not reuse an edge row)."""
import datetime as dt
import itertools
from typing import Any, Dict, List, Optional, Tuple

import pytest

pl = pytest.importorskip("polars")
import graphistry  # noqa: E402
from graphistry.tests.gpu_lanes import POLARS_GPU_LANE  # noqa: E402

DAY = dt.date(2020, 1, 2)
OTHER = dt.date(2020, 1, 3)
# (src, dst, day, tail, dep, arr); airports 0..4, three tails, two days; deterministic, with null and empty tails and a same-tail overlapping time pair
ROWS: List[Tuple[int, int, dt.date, Optional[str], int, int]] = [
    (0, 1, DAY, "T1", 100, 200), (1, 2, DAY, "T1", 300, 400), (2, 3, DAY, "T1", 500, 600), (3, 4, DAY, "T1", 700, 800),
    (0, 1, DAY, "T2", 110, 210), (1, 3, DAY, "T2", 150, 250), (1, 2, DAY, "T2", 330, 430), (2, 4, DAY, "T2", 150, 250),
    (1, 2, OTHER, "T1", 300, 400), (2, 3, OTHER, "T1", 500, 600), (0, 1, OTHER, "T3", 100, 200), (1, 2, OTHER, "T3", 300, 400),
    (1, 2, DAY, None, 300, 400), (0, 1, DAY, None, 100, 200), (1, 2, DAY, "", 300, 400), (0, 1, DAY, "", 100, 200),
]


def _graph(rows: Any = ROWS, day_col: str = "day", tail_col: str = "tail") -> Any:
    edges = pl.DataFrame(
        {"src": [r[0] for r in rows], "dst": [r[1] for r in rows], day_col: [r[2] for r in rows], tail_col: pl.Series([r[3] for r in rows], dtype=pl.String),
         "dep": [r[4] for r in rows], "arr": [r[5] for r in rows], "eid": list(range(len(rows)))}
    )
    return graphistry.nodes(pl.DataFrame({"id": [0, 1, 2, 3, 4]}), "id").edges(edges, "src", "dst", edge="eid")


def _q3(day_col: str = "day", tail_col: str = "tail", r1: str = "r1", r2: str = "r2") -> str:
    d, t = f"{r1}.{day_col}", f"{r1}.{tail_col}"
    return (
        f'MATCH ()-[{r1}]->(n)-[{r2}]->() WHERE ({d} = date("2020-01-02")) AND ({d} = {r2}.{day_col}) AND ({t} = {r2}.{tail_col}) AND ({t} IS NOT NULL) AND ({t} <> "") '
        f"AND ({r1}.arr < {r2}.dep) WITH n.id AS airport, count(DISTINCT {t}) AS cnt RETURN airport, cnt ORDER BY cnt DESC, airport ASC LIMIT 10"
    )


def _q4() -> str:
    return (
        'MATCH ()-[r1]->()-[r2]->()-[r3]->() WHERE (r1.day = date("2020-01-02")) AND (r1.day = r2.day) AND (r1.day = r3.day) AND (r1.tail = r2.tail) AND (r1.tail = r3.tail) '
        'AND (r1.tail IS NOT NULL) AND (r1.tail <> "") AND (r1.arr < r2.dep) AND (r2.arr < r3.dep) WITH count(DISTINCT r1.tail) AS cnt RETURN cnt'
    )


def _oracle_q3(rows: Any = ROWS) -> List[Tuple[int, int]]:
    """Distinct tails per middle airport over ordered pairs of DIFFERENT edge rows on the day, sorted like the query (count desc, airport asc, limit 10)."""
    tails: Dict[int, set] = {}
    for a, b in itertools.permutations(rows, 2):
        if a[1] == b[0] and a[2] == DAY and a[2] == b[2] and a[3] is not None and a[3] != "" and a[3] == b[3] and a[5] < b[4]:
            tails.setdefault(a[1], set()).add(a[3])
    return sorted(((airport, len(t)) for airport, t in tails.items()), key=lambda x: (-x[1], x[0]))[:10]


def _oracle_q4(rows: Any = ROWS) -> int:
    tails = set()
    for a, b, c in itertools.permutations(rows, 3):
        if a[1] == b[0] and b[1] == c[0] and a[2] == DAY and a[2] == b[2] == c[2] and a[3] not in (None, "") and a[3] == b[3] == c[3] and a[5] < b[4] and b[5] < c[4]:
            tails.add(a[3])
    return len(tails)


def _run(graph: Any, query: str, derive: bool, monkeypatch: Any, engine: str = "polars") -> Tuple[List[Tuple[Any, ...]], Dict[str, List[str]], Dict[str, List[int]]]:
    """(result rows, derived prefilter texts per alias, rows kept per alias after its prefilters) for one execution."""
    from graphistry.compute.gfql.lazy.engine.polars import row_pipeline

    derived: Dict[str, List[str]] = {}
    kept: Dict[str, List[int]] = {}
    calls: Dict[str, int] = {}
    original = row_pipeline._apply_alias_prefilters_polars

    def spy(frame: Any, alias: Any, alias_prefilters: Any, **kwargs: Any) -> Any:
        out = original(frame, alias, alias_prefilters, **kwargs)
        if isinstance(alias, str):
            calls[alias] = calls.get(alias, 0) + 1
            if calls[alias] > 1 and alias_prefilters and alias in alias_prefilters:  # the first call per alias applies the query's own prefilters; later calls are derived
                derived.setdefault(alias, []).extend(spec.get("text", "") for spec in alias_prefilters[alias])
            kept.setdefault(alias, []).append(int((out if isinstance(out, pl.LazyFrame) else out.lazy()).select(pl.len()).collect().item()))
        return out

    with monkeypatch.context() as scoped:
        scoped.setattr(row_pipeline, "_apply_alias_prefilters_polars", spy)
        if not derive:
            scoped.setattr(row_pipeline, "_derive_equality_prefilters", lambda *args, **kwargs: [])
        frame = graph.gfql(query, engine=engine)._nodes
    rows = [tuple(r) for r in (frame.rows() if hasattr(frame, "rows") else frame.itertuples(index=False, name=None))]
    return rows, derived, kept


@pytest.mark.route_engaged("edge-where-pushdown")
def test_q3_shape_derives_the_date_literal_onto_r2_and_matches_the_oracle(monkeypatch):
    graph = _graph()
    on_rows, on_derived, on_kept = _run(graph, _q3(), True, monkeypatch)
    off_rows, off_derived, off_kept = _run(graph, _q3(), False, monkeypatch)
    assert on_rows == off_rows == _oracle_q3() and on_rows
    assert any("r2.day = " in text and "2020" in text for text in on_derived.get("r2", [])), on_derived
    assert off_derived.get("r2", []) == []
    assert min(on_kept["r2"]) < min(off_kept["r2"]) == len(ROWS), (on_kept, off_kept)  # r2 starts from fewer rows only with the propagation


@pytest.mark.route_engaged("edge-where-pushdown")
def test_q4_shape_derives_the_date_literal_onto_r2_and_r3_and_matches_the_oracle(monkeypatch):
    graph = _graph()
    on_rows, on_derived, on_kept = _run(graph, _q4(), True, monkeypatch)
    off_rows, _, off_kept = _run(graph, _q4(), False, monkeypatch)
    assert on_rows == off_rows == [(_oracle_q4(),)]
    assert on_derived.get("r2") and on_derived.get("r3"), on_derived
    assert min(on_kept["r2"]) < len(ROWS) and min(on_kept["r3"]) < len(ROWS) and min(off_kept["r3"]) == len(ROWS), (on_kept, off_kept)


@pytest.mark.parametrize("variant", [{"day_col": "flight date"}, {"r1": "`r 1`"}, {"r2": "`r 2`"}], ids=["spaced-date-property", "spaced-source-alias", "spaced-target-alias"])
def test_non_simple_spellings_keep_the_original_plan_and_equal_results(variant, monkeypatch):
    """Negative control: a property or alias that is not a simple identifier is excluded from the propagation (nothing derived) but the answer is unchanged."""
    props = {k: v for k, v in variant.items() if k.endswith("_col")}
    query = _q3(day_col=props.get("day_col", "day"), tail_col=props.get("tail_col", "tail"), r1=variant.get("r1", "r1"), r2=variant.get("r2", "r2"))
    query = query.replace("flight date", "`flight date`").replace("tail no", "`tail no`") if props else query
    graph = _graph(day_col=props.get("day_col", "day"), tail_col=props.get("tail_col", "tail"))
    on_rows, on_derived, on_kept = _run(graph, query, True, monkeypatch)
    off_rows, _, off_kept = _run(graph, query, False, monkeypatch)
    assert on_rows == off_rows == _oracle_q3() and on_rows
    assert not any(on_derived.values()), on_derived
    assert [min(v) for v in on_kept.values()] == [min(v) for v in off_kept.values()]


@pytest.mark.route_engaged("edge-where-pushdown")
def test_a_non_simple_property_only_disables_its_own_link(monkeypatch):
    """Per-link eligibility: a spaced TAIL property cannot carry a literal, but the simple date link still derives onto r2 and the answer equals the oracle."""
    query = _q3(tail_col="tail no").replace("tail no", "`tail no`")
    graph = _graph(tail_col="tail no")
    on_rows, on_derived, _ = _run(graph, query, True, monkeypatch)
    off_rows, _, _ = _run(graph, query, False, monkeypatch)
    assert on_rows == off_rows == _oracle_q3() and on_rows
    assert any("r2.day = " in text for text in on_derived.get("r2", [])), on_derived


def test_other_day_literal_and_empty_day_keep_oracle_equality(monkeypatch):
    """A literal day with no matching edges derives a filter that empties r2 and the answer stays empty (oracle agreement, no error)."""
    graph = _graph([r for r in ROWS if r[2] != DAY])
    on_rows, _, _ = _run(graph, _q3(), True, monkeypatch)
    off_rows, _, _ = _run(graph, _q3(), False, monkeypatch)
    assert on_rows == off_rows == []


def _classify_collect_engine(engine: Any) -> str:
    """strict = GPUEngine with raise_on_fail True (the repo's no-fallback contract); permissive = GPUEngine that may fall back to CPU; cpu = anything else (None, 'streaming', 'in-memory')."""
    if isinstance(engine, pl.GPUEngine):
        return "strict" if engine.config.get("raise_on_fail") is True else "permissive"
    return "cpu"


def _count_collect_engines(monkeypatch: Any) -> Dict[str, int]:
    """Spy every ``LazyFrame.collect`` and ``collect_all``; the returned dict fills with the engine class of each call (route substitution and forced CPU show up as 'cpu')."""
    counts: Dict[str, int] = {"strict": 0, "permissive": 0, "cpu": 0}
    original_collect, original_collect_all = pl.LazyFrame.collect, pl.collect_all

    def collect(self: Any, *args: Any, **kwargs: Any) -> Any:
        counts[_classify_collect_engine(kwargs.get("engine"))] += 1
        return original_collect(self, *args, **kwargs)

    def collect_all(frames: Any, *args: Any, **kwargs: Any) -> Any:
        counts[_classify_collect_engine(kwargs.get("engine"))] += 1
        return original_collect_all(frames, *args, **kwargs)

    monkeypatch.setattr(pl.LazyFrame, "collect", collect)
    monkeypatch.setattr(pl, "collect_all", collect_all)
    return counts


def test_collect_engine_classifier_separates_strict_permissive_and_cpu():
    assert _classify_collect_engine(pl.GPUEngine(raise_on_fail=True)) == "strict"
    assert _classify_collect_engine(pl.GPUEngine(raise_on_fail=False)) == "permissive"
    assert _classify_collect_engine(pl.GPUEngine()) == "permissive"
    assert [_classify_collect_engine(e) for e in (None, "cpu", "streaming", "in-memory")] == ["cpu"] * 4


def test_forced_cpu_engine_is_detected_as_cpu_collections_and_no_strict_gpu(monkeypatch):
    """Detector control that runs everywhere: the same Q3 shape on engine='polars' issues collections, none of them strict GPU, and equals the oracle."""
    counts = _count_collect_engines(monkeypatch)
    rows, _, _ = _run(_graph(), _q3(), True, monkeypatch, engine="polars")
    assert rows == _oracle_q3() and counts["strict"] == 0 and counts["permissive"] == 0


@pytest.mark.skipif(not POLARS_GPU_LANE, reason="requires TEST_POLARS_GPU=1 and cudf-polars")
@pytest.mark.parametrize("query_name", ["q3", "q4"])
def test_strict_gpu_executes_the_derived_filter_with_strict_engine_collections_and_equal_results(query_name, monkeypatch):
    """GPU lane: under the GPU target the same tiny Cypher issues strict GPUEngine(raise_on_fail=True) collections, no permissive GPU collection, derives the alias filter and equals the oracle.

    A route substituted to CPU Polars would show zero strict collections; a permissive engine would show up as 'permissive'."""
    from graphistry.compute.gfql.lazy import ExecutionTarget, target_mode

    counts = _count_collect_engines(monkeypatch)
    graph = _graph()
    query = _q3() if query_name == "q3" else _q4()
    with target_mode(ExecutionTarget.GPU):
        rows, derived, _ = _run(graph, query, True, monkeypatch, engine="polars-gpu")
    assert counts["strict"] >= 1 and counts["permissive"] == 0, counts
    assert rows == (_oracle_q3() if query_name == "q3" else [(_oracle_q4(),)])
    assert derived.get("r2") and (query_name == "q3" or derived.get("r3")), derived
