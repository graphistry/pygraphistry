"""Equality-literal propagation across relationship aliases (Polars CPU binding rows).

``r1.d = <literal> AND r1.d = r2.d`` (mandatory, same scope) implies ``r2.d = <literal>``. Whether that is
SAFE depends on runtime column dtypes, so the engagement pins measure the edge frame each alias carries into
the binding join, and every case is checked against an oracle enumerated in plain Python.
"""
import datetime as dt
import itertools
from typing import Any, Dict, List, Tuple

import pytest

pl = pytest.importorskip("polars")
import graphistry  # noqa: E402

D1, D2, D3 = dt.date(2020, 3, 12), dt.date(2020, 3, 13), dt.date(2021, 1, 1)


def _edges() -> Any:
    rows = []
    eid = 0
    # Three same-day 3-hop paths per date, plus cross-date near misses and null dates.
    for day, base in ((D1, 0), (D2, 100), (D3, 200)):
        for hop in range(3):
            rows.append((eid, base + hop, base + hop + 1, day, "T", 200 + 300 * hop, 300 + 300 * hop))
            eid += 1
            rows.append((eid, base + hop, base + hop + 1, day, "U", 200 + 300 * hop, 300 + 300 * hop))
            eid += 1
    rows.append((eid, 1, 2, None, "T", 500, 600))  # null date joined to the D1 path
    eid += 1
    rows.append((eid, 2, 3, D2, "T", 800, 900))  # wrong date on the D1 path
    cols = list(zip(*rows))
    names = ["edge_id", "src", "dst", "FlightDate", "Tail", "Dep", "Arr"]
    frame = pl.DataFrame({n: list(c) for n, c in zip(names, cols)}, schema_overrides={"FlightDate": pl.Date})
    return frame


def _graph() -> Any:
    edges = _edges()
    ids = sorted(set(edges["src"].to_list()) | set(edges["dst"].to_list()))
    return graphistry.nodes(pl.DataFrame({"id": ids}), "id").edges(edges, "src", "dst", edge="edge_id")


def _oracle(date: Any, hops: int = 3, same_tail: bool = False) -> List[Tuple[int, ...]]:
    rows = _edges().to_dicts()
    paths: List[Tuple[Dict[str, Any], ...]] = [(r,) for r in rows if r["FlightDate"] == date]
    for _ in range(hops - 1):
        paths = [
            p + (r,) for p in paths for r in rows
            if r["src"] == p[-1]["dst"] and r["edge_id"] not in {q["edge_id"] for q in p}
            and r["FlightDate"] is not None and r["FlightDate"] == p[0]["FlightDate"]
            and (not same_tail or r["Tail"] == p[0]["Tail"])
        ]
    return sorted(tuple(r["edge_id"] for r in p) for p in paths)


def _query(date: str, explicit: bool, same_tail: bool = False) -> str:
    extra = f' AND r2.FlightDate = date("{date}") AND r3.FlightDate = date("{date}")' if explicit else ""
    tail = " AND r1.Tail = r2.Tail AND r1.Tail = r3.Tail" if same_tail else ""
    return (
        "MATCH (a)-[r1]->(b)-[r2]->(c)-[r3]->(d) "
        f'WHERE r1.FlightDate = date("{date}") AND r1.FlightDate = r2.FlightDate AND r1.FlightDate = r3.FlightDate'
        f"{extra}{tail} "
        "RETURN r1.edge_id AS e1, r2.edge_id AS e2, r3.edge_id AS e3 ORDER BY e1, e2, e3"
    )


def _run(query: str, monkeypatch: Any) -> Tuple[List[Tuple[int, ...]], Dict[str, List[int]]]:
    """Execute and record, per edge alias, the height of the edge frame after alias prefilters."""
    from graphistry.compute.gfql.lazy.engine.polars import row_pipeline

    heights: Dict[str, List[int]] = {}
    original = row_pipeline._apply_alias_prefilters_polars

    def spy(frame: Any, alias: Any, alias_prefilters: Any, **kwargs: Any) -> Any:
        out = original(frame, alias, alias_prefilters, **kwargs)
        if isinstance(alias, str) and alias.startswith("r"):
            lazy = out if isinstance(out, pl.LazyFrame) else out.lazy()
            heights.setdefault(alias, []).append(int(lazy.select(pl.len()).collect().item()))
        return out

    monkeypatch.setattr(row_pipeline, "_apply_alias_prefilters_polars", spy)
    result = _graph().gfql(query, engine="polars")._nodes
    return [tuple(r) for r in result.rows()], heights


def test_explicit_redundant_literals_are_the_engaged_baseline(monkeypatch):
    rows, heights = _run(_query("2020-03-12", explicit=True), monkeypatch)
    assert rows == _oracle(D1)
    total = _edges().height
    assert [heights[a][-1] for a in ("r1", "r2", "r3")] == [_edges().filter(pl.col("FlightDate") == D1).height] * 3
    assert heights["r1"][-1] < total


@pytest.mark.route_engaged("edge-where-pushdown")
def test_original_query_derives_the_same_per_alias_filters(monkeypatch):
    """RED on 6597ea7f4: r2/r3 enter the join unfiltered even though r1.d = lit AND r1.d = r2.d = r3.d."""
    rows, heights = _run(_query("2020-03-12", explicit=False), monkeypatch)
    assert rows == _oracle(D1)
    expected = _edges().filter(pl.col("FlightDate") == D1).height
    assert [heights[a][-1] for a in ("r1", "r2", "r3")] == [expected] * 3, heights


@pytest.mark.parametrize("date, day", [("2020-03-12", D1), ("2020-03-13", D2), ("2021-01-01", D3)])
@pytest.mark.parametrize("same_tail", [False, True])
def test_original_equals_explicit_equals_oracle(date, day, same_tail, monkeypatch):
    original, _ = _run(_query(date, explicit=False, same_tail=same_tail), monkeypatch)
    explicit, _ = _run(_query(date, explicit=True, same_tail=same_tail), monkeypatch)
    assert original == explicit == _oracle(day, same_tail=same_tail)


def test_contradictory_literals_stay_empty(monkeypatch):
    query = (
        "MATCH (a)-[r1]->(b)-[r2]->(c) "
        'WHERE r1.FlightDate = date("2020-03-12") AND r2.FlightDate = date("2020-03-13") AND r1.FlightDate = r2.FlightDate '
        "RETURN r1.edge_id AS e1, r2.edge_id AS e2"
    )
    rows, _ = _run(query, monkeypatch)
    assert rows == []


@pytest.mark.parametrize("where", [
    # OR / NOT / non-equi never become mandatory join hints, so nothing may be derived.
    '(r1.FlightDate = date("2020-03-12") OR r1.FlightDate = r2.FlightDate)',
    'NOT (r1.FlightDate = r2.FlightDate) AND r1.FlightDate = date("2020-03-12")',
    'r1.FlightDate = date("2020-03-12") AND r1.FlightDate <> r2.FlightDate',
])
def test_non_mandatory_equalities_do_not_filter_other_aliases(where, monkeypatch):
    query = f"MATCH (a)-[r1]->(b)-[r2]->(c) WHERE {where} RETURN r1.edge_id AS e1, r2.edge_id AS e2 ORDER BY e1, e2"
    rows, heights = _run(query, monkeypatch)
    edges = _edges().to_dicts()
    expected = sorted(
        (x["edge_id"], y["edge_id"]) for x, y in itertools.product(edges, edges)
        if x["dst"] == y["src"] and x["edge_id"] != y["edge_id"] and _where_holds(where, x, y)
    )
    assert rows == expected
    assert heights.get("r2", [_edges().height])[-1] == _edges().height


def _where_holds(where: str, x: Dict[str, Any], y: Dict[str, Any]) -> bool:
    eq = x["FlightDate"] is not None and y["FlightDate"] is not None and x["FlightDate"] == y["FlightDate"]
    ne = x["FlightDate"] is not None and y["FlightDate"] is not None and x["FlightDate"] != y["FlightDate"]
    lit = x["FlightDate"] == D1
    if where.startswith("(r1.FlightDate = date"):
        return lit or eq
    if where.startswith("NOT"):
        # NOT over a null comparison is null, which WHERE rejects.
        return lit and x["FlightDate"] is not None and y["FlightDate"] is not None and not eq
    return lit and ne


# --- differential cases: the derivation on vs the same query with derivation switched off -------------------


def _wide_graph() -> Any:
    """Edges carrying several equal-looking columns of different dtypes, so only dtype-safe ones may propagate."""
    d = [D1, D1, D1, D2, D1, None]
    frame = pl.DataFrame({
        "edge_id": list(range(6)), "src": [0, 1, 2, 0, 1, 1], "dst": [1, 2, 3, 1, 2, 2],
        "d": pl.Series(d, dtype=pl.Date),
        "d_other": pl.Series(d, dtype=pl.Date),
        "dt": pl.Series([None if x is None else dt.datetime(x.year, x.month, x.day) for x in d], dtype=pl.Datetime("us")),
        "dt_ms": pl.Series([None if x is None else dt.datetime(x.year, x.month, x.day) for x in d], dtype=pl.Datetime("ms")),
        "d_str": ["2020-03-12", "2020-03-12", "2020-03-12", "2020-03-13", "2020-3-12", None],
        "t_utc": pl.Series([dt.datetime(2020, 3, 12, 8)] * 6, dtype=pl.Datetime("us", "UTC")),
        "t_la": pl.Series([dt.datetime(2020, 3, 12, 1)] * 6, dtype=pl.Datetime("us", "America/Los_Angeles")),
        "f": pl.Series([1.0, 1.0, -0.0, 0.0, float("nan"), None], dtype=pl.Float64),
        "n": [1, 1, 1, 2, 1, None],
        "s": ["T", "T", "U", "T", "T", None],
    })
    return graphistry.nodes(pl.DataFrame({"id": [0, 1, 2, 3]}), "id").edges(frame, "src", "dst", edge="edge_id")


def _outcome(call: Any) -> Any:
    try:
        return [tuple(r) for r in call().rows()]
    except Exception as exc:  # existing declines must be identical with and without derivation
        return ("raises", type(exc).__name__)


def _both(query: str, monkeypatch: Any, graph: Any = None) -> Tuple[Any, Any, Dict[str, List[int]]]:
    from graphistry.compute.gfql.lazy.engine.polars import row_pipeline

    heights: Dict[str, List[int]] = {}
    original = row_pipeline._apply_alias_prefilters_polars

    def spy(frame: Any, alias: Any, alias_prefilters: Any, **kwargs: Any) -> Any:
        out = original(frame, alias, alias_prefilters, **kwargs)
        if isinstance(alias, str) and alias.startswith("r"):
            lazy = out if isinstance(out, pl.LazyFrame) else out.lazy()
            heights.setdefault(alias, []).append(int(lazy.select(pl.len()).collect().item()))
        return out

    with monkeypatch.context() as scoped:
        scoped.setattr(row_pipeline, "_apply_alias_prefilters_polars", spy)
        on = _outcome(lambda: (graph or _wide_graph()).gfql(query, engine="polars")._nodes)
    with monkeypatch.context() as scoped:
        scoped.setattr(row_pipeline, "_derive_equality_prefilters", lambda *a, **k: [])
        off = _outcome(lambda: (graph or _wide_graph()).gfql(query, engine="polars")._nodes)
    return on, off, heights


def _run_on(graph: Any, query: str, monkeypatch: Any) -> Tuple[List[Any], Dict[str, List[int]]]:
    from graphistry.compute.gfql.lazy.engine.polars import row_pipeline

    heights: Dict[str, List[int]] = {}
    original = row_pipeline._apply_alias_prefilters_polars

    def spy(frame: Any, alias: Any, alias_prefilters: Any, **kwargs: Any) -> Any:
        out = original(frame, alias, alias_prefilters, **kwargs)
        if isinstance(alias, str) and alias.startswith("r"):
            lazy = out if isinstance(out, pl.LazyFrame) else out.lazy()
            heights.setdefault(alias, []).append(int(lazy.select(pl.len()).collect().item()))
        return out

    with monkeypatch.context() as scoped:
        scoped.setattr(row_pipeline, "_apply_alias_prefilters_polars", spy)
        return [tuple(r) for r in graph.gfql(query, engine="polars")._nodes.rows()], heights


def _q(where: str, optional: bool = False) -> str:
    head = "OPTIONAL MATCH" if optional else "MATCH"
    return f"{head} (a)-[r1]->(b)-[r2]->(c) WHERE {where} RETURN r1.edge_id AS e1, r2.edge_id AS e2 ORDER BY e1, e2"


# (where, engages): engages=True means r2 must enter the join prefiltered, False means it must stay untouched.
CASES = [
    ('r1.d = date("2020-03-12") AND r1.d = r2.d', True),
    ('r1.d = date("2020-03-12") AND r2.d = r1.d', True),                       # reversed operand
    ('r2.d = r1.d AND date("2020-03-12") = r1.d', True),                       # literal on the left
    ('r1.d = date("2020-03-12") AND r1.d = r2.d_other', True),                 # different column, same dtype
    ('r1.dt = date("2020-03-12") AND r1.dt = r2.dt', True),                    # naive Datetime(us) vs date literal (Airlines)
    # datetime() literal: the native binding path declines before any prefilter runs, so there is nothing to engage.
    ('r1.dt = datetime("2020-03-12T00:00:00") AND r1.dt = r2.dt', None),
    ('r1.dt = date("2020-03-12") AND r1.dt = r2.dt_ms', False),                # time-unit mismatch: dtype differs
    ('r1.s = "T" AND r1.s = r2.s', True),                                      # string
    ('r1.n = 1 AND r1.n = r2.n', True),                                        # integer
    ('r1.d = date("2020-03-12") AND r1.d = r2.d_str', False),                  # Date vs String: dtype mismatch
    ('r1.t_utc = datetime("2020-03-12T08:00:00Z") AND r1.t_utc = r2.t_la', False),  # tz mismatch
    ('r1.f = 1.0 AND r1.f = r2.f', False),                                     # floats never propagate
    ('toString(r1.d) = "2020-03-12" AND r1.d = r2.d', False),                  # cast is not property = literal
    ('r1.d = date("2020-03-12") OR r1.d = r2.d', False),                       # OR is not mandatory
    ('NOT (r1.d <> date("2020-03-12")) AND r1.d = r2.d', False),               # NOT is not recognised
    ('r1.d = date("2020-03-12") AND r1.d <> r2.d', False),                     # non-equality
    ('r1.d = date("2020-03-12") AND r2.d = date("2020-03-13") AND r1.d = r2.d', True),  # contradictory literals
    ('r1.d = null AND r1.d = r2.d', None),                                     # null literal never matches; derive or not
]


@pytest.mark.parametrize("where, engages", CASES)
def test_result_parity(where, engages, monkeypatch):
    on, off, _ = _both(_q(where), monkeypatch)
    assert on == off, (where, on, off)


@pytest.mark.parametrize("where, engages", [c for c in CASES if c[1] is not None])
@pytest.mark.route_engaged("edge-where-pushdown")
def test_engagement(where, engages, monkeypatch):
    _, _, heights = _both(_q(where), monkeypatch)
    total = _wide_graph()._edges.height
    r2_height = heights["r2"][-1] if "r2" in heights else total
    if engages:
        assert r2_height < total, (where, heights)
    else:
        assert r2_height == total, (where, heights)


def test_optional_match_keeps_null_extended_rows(monkeypatch):
    # Independent expectations, never exception tuples: both outcomes must be row lists equal to the enumerated oracle.
    no_match, no_match_off, _ = _both(_q('r1.d = date("2020-03-13") AND r1.d = r2.d', optional=True), monkeypatch)
    matched, matched_off, _ = _both(_q('r1.d = date("2020-03-12") AND r1.d = r2.d', optional=True), monkeypatch)
    assert isinstance(no_match, list) and isinstance(matched, list), (no_match, matched)
    d1 = [(r["edge_id"], r2["edge_id"]) for r in _wide_graph()._edges.to_dicts() for r2 in _wide_graph()._edges.to_dicts()
          if r["d"] == D1 and r2["d"] == D1 and r["dst"] == r2["src"] and r["edge_id"] != r2["edge_id"]]
    assert sorted(matched) == sorted(d1) and matched == matched_off
    # r1.d = 2020-03-13 matches one edge whose r2 candidates have another date; the engine returns no row on every route.
    assert no_match == [] and no_match_off == []


_TRANSITIVE = (
    "MATCH (a)-[r1]->(b)-[r2]->(c)-[r3]->(d) "
    'WHERE r1.d = date("2020-03-12") AND r2.d = r1.d AND r3.d = r2.d '
    "RETURN r1.edge_id AS e1, r2.edge_id AS e2, r3.edge_id AS e3 ORDER BY e1, e2, e3"
)


def test_transitive_chain_result_parity(monkeypatch):
    on, off, _ = _both(_TRANSITIVE, monkeypatch)
    assert on == off and isinstance(on, list)


@pytest.mark.route_engaged("edge-where-pushdown")
def test_transitive_chain_reaches_the_third_alias(monkeypatch):
    _, _, heights = _both(_TRANSITIVE, monkeypatch)
    total = _wide_graph()._edges.height
    assert heights["r2"][-1] < total and heights["r3"][-1] < total


def test_routes_off_disables_the_derivation_and_keeps_the_answer(monkeypatch):
    """The derivation consumes the edge-where-pushdown join hints, so switching that route off must switch it off."""
    from graphistry.compute.gfql.cypher.api import cypher_to_gfql
    from graphistry.tests.compute.gfql.routes.switch import routes_off

    with routes_off(["edge-where-pushdown"]):
        disabled = cypher_to_gfql(_query("2020-03-12", explicit=False))
    from graphistry.compute.gfql.lazy.engine.polars import row_pipeline

    heights: Dict[str, List[int]] = {}
    original = row_pipeline._apply_alias_prefilters_polars

    def spy(frame: Any, alias: Any, alias_prefilters: Any, **kwargs: Any) -> Any:
        out = original(frame, alias, alias_prefilters, **kwargs)
        if isinstance(alias, str) and alias.startswith("r"):
            lazy = out if isinstance(out, pl.LazyFrame) else out.lazy()
            heights.setdefault(alias, []).append(int(lazy.select(pl.len()).collect().item()))
        return out

    monkeypatch.setattr(row_pipeline, "_apply_alias_prefilters_polars", spy)
    rows = [tuple(r) for r in _graph().gfql(disabled, engine="polars")._nodes.rows()]
    assert rows == _oracle(D1)
    assert heights["r1"][-1] < _edges().height
    assert heights["r2"][-1] == heights["r3"][-1] == _edges().height, heights


def _awkward(column):
    quoted = "`" + column.replace("`", "``") + "`"
    frame = pl.DataFrame({
        "edge_id": list(range(6)), "src": [0, 1, 2, 0, 1, 1], "dst": [1, 2, 3, 1, 2, 2],
        column: pl.Series([D1, D1, D1, D2, D1, None], dtype=pl.Date),
    })
    graph = graphistry.nodes(pl.DataFrame({"id": [0, 1, 2, 3]}), "id").edges(frame, "src", "dst", edge="edge_id")
    query = (
        f'MATCH (a)-[r1]->(b)-[r2]->(c) WHERE r1.{quoted} = date("2020-03-12") AND r1.{quoted} = r2.{quoted} '
        "RETURN r1.edge_id AS e1, r2.edge_id AS e2 ORDER BY e1, e2"
    )
    return graph, query, frame.height


@pytest.mark.parametrize("column", ["Flight Date", "a.b", "select", "weird`tick"])
def test_awkward_column_names_result_parity(column, monkeypatch):
    graph, query, _ = _awkward(column)
    on, off, _ = _both(query, monkeypatch, graph)
    assert on == off and isinstance(on, list) and on, (column, on, off)


@pytest.mark.parametrize("column", ["select", "Flight_Date2"])
@pytest.mark.route_engaged("edge-where-pushdown")
def test_simple_identifier_column_names_still_derive(column, monkeypatch):
    """A reserved-looking but simple identifier is still eligible."""
    graph, query, height = _awkward(column)
    _, _, heights = _both(query, monkeypatch, graph)
    assert heights["r2"][-1] < height, (column, heights)


@pytest.mark.parametrize("column", ["Flight Date", "a.b", "weird`tick"])
def test_non_simple_column_names_keep_the_original_plan(column, monkeypatch):
    """Spaces, dots and backticks are not simple property identifiers: the link declines (negative engagement) and the answer is unchanged."""
    graph, query, height = _awkward(column)
    on, off, heights = _both(query, monkeypatch, graph)
    assert on == off and on and heights["r2"][-1] == height, (column, heights)


# --- review wave 1: B1 (HAS_<Label> collision domain), B2 (verbatim-column ambiguity), I1 (independent OPTIONAL rows) --------------------------


def _hand_graph(extra_cols: Any = None, dup_node: bool = True, foo_on_two: bool = False) -> Any:
    """Edges 0->1 (n=1), 1->2 (n=1), 1->3 (n=2), all typed HAS_FOO; node 3 optionally exists twice (Foo and not Foo)."""
    edges = {"src": [0, 1, 1], "dst": [1, 2, 3], "n": [1, 1, 2], "type": ["START", "HAS_FOO", "HAS_FOO"], "edge_id": [0, 1, 2]}
    edges.update(extra_cols or {})
    ids = [0, 1, 2, 3, 3] if dup_node else [0, 1, 2, 3]
    foo = [False, False, foo_on_two, True, False] if dup_node else [False, False, foo_on_two, True]
    nodes = pl.DataFrame({"id": ids, "label__Foo": foo})
    return graphistry.nodes(nodes, "id").edges(pl.DataFrame(edges), "src", "dst", edge="edge_id")


def _rows(graph: Any, query: str, monkeypatch: Any, derive: bool = True) -> List[Tuple[Any, ...]]:
    from graphistry.compute.gfql.lazy.engine.polars import row_pipeline

    with monkeypatch.context() as scoped:
        if not derive:
            scoped.setattr(row_pipeline, "_derive_equality_prefilters", lambda *a, **k: [])  # undone when the context exits
        return [tuple(r) for r in graph.gfql(query, engine="polars")._nodes.rows()]


def _hq(rel2: str = ":HAS_FOO", dst: str = "c", eq: str = "r1.n = r2.n", direction: str = "forward") -> str:
    r2 = f"-[r2{rel2}]->" if direction == "forward" else f"<-[r2{rel2}]-"
    return f"MATCH (a)-[r1]->(b){r2}({dst}) WHERE r1.n = 1 AND {eq} RETURN r1.edge_id AS e1, r2.edge_id AS e2 ORDER BY e1, e2"


def _ref(graph: Any, query: str) -> List[Tuple[Any, ...]]:
    """Independent reference: the PANDAS engine (separate implementation, no derivation)."""
    g = graphistry.nodes(graph._nodes.to_pandas(), "id").edges(graph._edges.to_pandas(), "src", "dst", edge="edge_id")
    return [tuple(r) for r in g.gfql(query, engine="pandas")._nodes.itertuples(index=False, name=None)]


@pytest.mark.parametrize("label", ["dup_declined", "unique", "explicit_label", "eq_declaration_order"])
def test_has_label_collision_domain_is_unchanged_by_the_derivation(label, monkeypatch):
    """B1: a forward HAS_<Label> hop disambiguates destinations by the endpoints its edges REACH; deriving r2.n = 1 first must not change that."""
    graph = _hand_graph(dup_node=label != "unique", foo_on_two=label == "explicit_label")
    query = {"dup_declined": _hq(), "unique": _hq(), "explicit_label": _hq(dst="c:Foo"), "eq_declaration_order": _hq(eq="r2.n = r1.n")}[label]
    expected = _ref(graph, query)
    assert _rows(graph, query, monkeypatch, derive=False) == expected
    assert _rows(graph, query, monkeypatch, derive=True) == expected
    if label == "dup_declined":
        assert expected == []  # the colliding reached node 3 narrows the unlabeled destination 2 away on every route


def test_reverse_has_label_hop_keeps_the_derivation_engaged_and_correct(monkeypatch):
    graph = _hand_graph()
    query = ("MATCH (a)-[r1]->(b)<-[r2:HAS_FOO]-(c) WHERE r1.n = 1 AND r1.n = r2.n RETURN r1.edge_id AS e1, r2.edge_id AS e2 ORDER BY e1, e2")
    expected = _ref(graph, query)
    assert _rows(graph, query, monkeypatch, derive=True) == expected


@pytest.mark.parametrize("raw_column, values", [("n = 1", [False, False, False]), ("n = 1", [1, 0, 0]), ("n = 1", ["x", "y", "z"])])
def test_a_raw_column_named_like_the_generated_comparison_is_not_read_as_that_comparison(raw_column, values, monkeypatch):
    """B2: with a verbatim column called 'n = 1' (boolean, numeric and string flavors) the derived text must decline, not read the column."""
    graph = _hand_graph(extra_cols={raw_column: values}, dup_node=False)
    query = _hq(rel2="")
    expected = _ref(graph, query)
    assert expected == [(0, 1)]
    assert _rows(graph, query, monkeypatch, derive=False) == expected
    assert _rows(graph, query, monkeypatch, derive=True) == expected


def test_source_alias_raw_column_collision_also_declines(monkeypatch):
    graph = _hand_graph(extra_cols={"n = 1": [True, False, False]}, dup_node=False)
    query = ("MATCH (a)-[r1]->(b)-[r2]->(c) WHERE r1.n = 1 AND r2.n = r1.n RETURN r1.edge_id AS e1, r2.edge_id AS e2 ORDER BY e1, e2")
    assert _rows(graph, query, monkeypatch, derive=True) == _ref(graph, query)


def test_escaped_column_names_with_the_generated_text_shape_decline(monkeypatch):
    graph = _hand_graph(extra_cols={"`n` = 1": [False, False, False]}, dup_node=False)
    query = _hq(rel2="")
    assert _rows(graph, query, monkeypatch, derive=True) == _ref(graph, query)


@pytest.mark.route_engaged("edge-where-pushdown")
def test_transitive_chain_still_derives_when_nothing_is_ambiguous(monkeypatch):
    """Sibling: the guards must not switch the derivation off for ordinary shapes (it still shrinks r2 and r3)."""
    _, _, heights = _both(_TRANSITIVE, monkeypatch)
    total = _wide_graph()._edges.height
    assert heights["r2"][-1] < total and heights["r3"][-1] < total


def test_transitive_chain_with_an_ambiguous_middle_alias_keeps_the_answer(monkeypatch):
    extra = {"n = 1": [False, False, False, False]}
    edges = pl.DataFrame({"src": [0, 1, 2, 2], "dst": [1, 2, 3, 4], "n": [1, 1, 1, 2], "edge_id": [0, 1, 2, 3], **extra})
    graph = graphistry.nodes(pl.DataFrame({"id": [0, 1, 2, 3, 4]}), "id").edges(edges, "src", "dst", edge="edge_id")
    query = ("MATCH (a)-[r1]->(b)-[r2]->(c)-[r3]->(d) WHERE r1.n = 1 AND r2.n = r1.n AND r3.n = r2.n "
             "RETURN r1.edge_id AS e1, r2.edge_id AS e2, r3.edge_id AS e3 ORDER BY e1, e2, e3")
    assert _rows(graph, query, monkeypatch, derive=True) == _ref(graph, query) == [(0, 1, 2)]


# --- review wave 2: B2 source side - the ORIGINAL spec text read as a verbatim qualified column --------------------------------------------------


def _call_graph(columns: Dict[str, Any], n_values: Any = (2, 2), chain: int = 2) -> Any:
    count = chain
    edges: Dict[str, Any] = {"src": list(range(count)), "dst": list(range(1, count + 1)), "n": list(n_values) + [2] * (count - len(n_values)),
                             "edge_id": list(range(count))}
    edges.update({name: values[:count] for name, values in columns.items()})
    return graphistry.nodes(pl.DataFrame({"id": list(range(count + 1))}), "id").edges(pl.DataFrame(edges), "src", "dst", edge="edge_id")


def _call_rows(graph: Any, source_text: str, derive: bool, monkeypatch: Any, chain: int = 2, column: str = "n", attach: Any = None) -> Tuple[int, Dict[str, List[int]]]:
    """The public rows(binding_ops=...) interface with an explicit equi hint, exactly as the review counterexample builds it."""
    from graphistry.compute.ast import ASTCall, e_forward, n, rows, serialize_binding_ops
    from graphistry.compute.gfql.lazy.engine.polars import row_pipeline

    ops = [n(name="a")]
    for i in range(1, chain + 1):
        ops += [e_forward(name=f"r{i}"), n(name=f"v{i}")]
    hints: Dict[str, Any] = {}
    for i in range(2, chain + 1):
        key = f"r{i - 1}|r{i}"
        hints[key] = [dict(kind="equi", text=f"r{i - 1}.{column} = r{i}.{column}", left_alias=f"r{i - 1}", right_alias=f"r{i}",
                           left_column=column, right_column=column)]
    kw = dict(binding_ops=serialize_binding_ops(ops), alias_prefilters={"r1": [dict(kind="expr", text=source_text)]}, edge_join_predicates=hints)
    if attach is not None:
        kw["attach_prop_columns"] = attach  # the state keeps only these columns, so a pruned column must still be seen at the source
    heights: Dict[str, List[int]] = {}
    original = row_pipeline._apply_alias_prefilters_polars

    def spy(frame: Any, alias: Any, alias_prefilters: Any, **kwargs: Any) -> Any:
        out = original(frame, alias, alias_prefilters, **kwargs)
        if isinstance(alias, str) and alias.startswith("r"):
            lazy = out if isinstance(out, pl.LazyFrame) else out.lazy()
            heights.setdefault(alias, []).append(int(lazy.select(pl.len()).collect().item()))
        return out

    with monkeypatch.context() as scoped:
        scoped.setattr(row_pipeline, "_apply_alias_prefilters_polars", spy)
        if not derive:
            scoped.setattr(row_pipeline, "_derive_equality_prefilters", lambda *a, **k: [])
        result = graph.gfql([ASTCall("rows", params=dict(table="nodes", **kw))], engine="polars")._nodes
    return result.height, heights


def test_review_counterexample_original_source_text_naming_a_boolean_column(monkeypatch):
    """Exact public counterexample: r1.n=1 spelled WITHOUT spaces equals the qualified column 'r1.n=1', so it is that boolean column (both edges kept)."""
    graph = _call_graph({"n=1": [True, True]})
    off, _ = _call_rows(graph, "r1.n=1", False, monkeypatch)
    on, _ = _call_rows(graph, "r1.n=1", True, monkeypatch)
    assert off == 1 and on == off


@pytest.mark.parametrize("source_text, column, expected", [
    ("r1.n=1", "n=1", 1), ("r1.n = 1", "n = 1", 1), ("r1.n =1", "n =1", 1), ("r1.n= 1", "n= 1", 1),
    ("r1.`n`=1", "`n`=1", 1),            # genuine column whose NAME contains backticks
    ("r1.n=1", "n = 1", 0), ("r1.n = 1", "n=1", 0),   # normalized / whitespace variants: not verbatim for the lowering, declined conservatively
])
def test_source_text_variants_never_change_the_answer(source_text, column, expected, monkeypatch):
    graph = _call_graph({column: [True, True]})
    off, _ = _call_rows(graph, source_text, False, monkeypatch)
    on, _ = _call_rows(graph, source_text, True, monkeypatch)
    assert off == expected and on == off


def test_transitive_chain_with_an_ambiguous_source_declines_every_derivation(monkeypatch):
    graph = _call_graph({"n=1": [True, True, True]}, n_values=(2, 2, 2), chain=3)
    off, _ = _call_rows(graph, "r1.n=1", False, monkeypatch, chain=3)
    on, heights = _call_rows(graph, "r1.n=1", True, monkeypatch, chain=3)
    assert off == 1 and on == off
    assert all(h == 3 for h in heights.get("r2", [3])) and all(h == 3 for h in heights.get("r3", [3]))  # nothing was filtered early


@pytest.mark.parametrize("column, source_text, engaged", [("n", "r1.n = 2", True), ("n x", "r1.`n x` = 2", False)], ids=["simple-property", "escaped-property-declines"])
@pytest.mark.route_engaged("edge-where-pushdown")
def test_simple_properties_engage_and_an_escaped_property_keeps_the_original_plan(column, source_text, engaged, monkeypatch):
    graph = _call_graph({"m=1": [True, True, True]}, n_values=(2, 1, 2), chain=3) if column == "n" else \
        graphistry.nodes(pl.DataFrame({"id": [0, 1, 2, 3]}), "id").edges(
            pl.DataFrame({"src": [0, 1, 2], "dst": [1, 2, 3], "n x": [2, 1, 2], "edge_id": [0, 1, 2]}), "src", "dst", edge="edge_id")
    off, _ = _call_rows(graph, source_text, False, monkeypatch, chain=3, column=column)
    on, heights = _call_rows(graph, source_text, True, monkeypatch, chain=3, column=column)
    assert on == off
    assert (heights["r2"][-1] < 3 and heights["r3"][-1] < 3) == engaged, heights  # engaged: later aliases filtered before the join; declined: untouched plan


# --- review wave 4: the ambiguity is ruled out at the SOURCE, against the unpruned edge schema, whatever the state later keeps ---------------------


def _endpoint_graph(src_name: str, chain: int = 2, extra: Any = None) -> Any:
    """Boolean node ids and an endpoint column named ``src_name`` (the public projected counterexample, generalized to a longer chain)."""
    ids = [not i % 2 for i in range(chain + 1)]
    edges: Dict[str, Any] = {src_name: ids[:chain], "dst": ids[1:], "n": [2] * chain, "m": [2] * chain, "edge_id": list(range(chain))}
    edges.update(extra or {})
    return graphistry.nodes(pl.DataFrame({"id": ids[: min(2, chain + 1)] if chain < 2 else [True, False]}), "id").edges(pl.DataFrame(edges), src_name, "dst", edge="edge_id")


def _projected_rows(graph: Any, source_text: str, derive: bool, monkeypatch: Any, attach: Any, chain: int = 2, target_column: str = "m", source_column: str = "n", heights: Any = None, hints: Any = None, node_names: Any = None) -> int:
    from graphistry.compute.ast import ASTCall, e_forward, n, serialize_binding_ops
    from graphistry.compute.gfql.lazy.engine.polars import row_pipeline

    ops = [n(name="a")]
    for i in range(1, chain + 1):
        ops += [e_forward(name=f"r{i}"), n(name=(node_names or {}).get(i, f"v{i}"))]
    hints = hints if hints is not None else {f"r{i - 1}|r{i}": [dict(kind="equi", text=f"r{i - 1}.{source_column} = r{i}.{target_column}", left_alias=f"r{i - 1}", right_alias=f"r{i}", left_column=source_column, right_column=target_column)] for i in range(2, chain + 1)}
    kw = dict(binding_ops=serialize_binding_ops(ops), alias_prefilters={"r1": [dict(kind="expr", text=source_text)]}, edge_join_predicates=hints)
    if attach is not None:
        kw["attach_prop_columns"] = attach
    original = row_pipeline._apply_alias_prefilters_polars

    def spy(frame: Any, alias: Any, alias_prefilters: Any, **kwargs: Any) -> Any:
        out = original(frame, alias, alias_prefilters, **kwargs)
        if heights is not None and isinstance(alias, str) and alias.startswith("r"):
            heights.setdefault(alias, []).append(int((out if isinstance(out, pl.LazyFrame) else out.lazy()).select(pl.len()).collect().item()))
        return out

    with monkeypatch.context() as scoped:
        scoped.setattr(row_pipeline, "_apply_alias_prefilters_polars", spy)
        if not derive:
            scoped.setattr(row_pipeline, "_derive_equality_prefilters", lambda *a, **k: [])
        direct = row_pipeline.binding_rows_polars(graph, **kw)._nodes.height
        public = graph.gfql([_rows_call(kw)], engine="polars")._nodes.height
    assert direct == public
    return direct


def _rows_call(kw: Dict[str, Any]) -> Any:
    from graphistry.compute.ast import ASTCall

    return ASTCall("rows", params=dict(table="nodes", **kw))


@pytest.mark.parametrize("source_text, endpoint", [
    ("r1.n=1", "n=1"),                  # the exact public witness: the endpoint column IS the qualified name of the spec
    ("r1.n = 1", "n = 1"), ("r1.n =1", "n =1"), ("r1.n= 1", "n= 1"),
    ("r1.`n`=1", "`n`=1"),              # a genuinely escaped column NAME (backticks are part of it)
])
@pytest.mark.parametrize("attach", [{"r1": ["n"]}, {}, None], ids=["projected", "pruned-all", "unprojected"])
def test_endpoint_column_spelled_like_the_source_spec_is_seen_at_the_source_whatever_the_state_keeps(source_text, endpoint, attach, monkeypatch):
    graph = _endpoint_graph(endpoint)
    off = _projected_rows(graph, source_text, False, monkeypatch, attach)
    on = _projected_rows(graph, source_text, True, monkeypatch, attach)
    assert off == 1 and on == off


@pytest.mark.parametrize("attach", [{"r1": ["n"]}, {"r1": ["n"], "r2": []}, None], ids=["projected", "pruned-target", "unprojected"])
def test_payload_column_spelled_like_the_source_spec_is_seen_when_pruned_from_the_state(attach, monkeypatch):
    graph = _endpoint_graph("s", extra={"n=1": [True, False]})
    off = _projected_rows(graph, "r1.n=1", False, monkeypatch, attach)
    on = _projected_rows(graph, "r1.n=1", True, monkeypatch, attach)
    assert off == 1 and on == off


@pytest.mark.parametrize("attach", [{"r1": ["n"], "r2": ["n"]}, None], ids=["projected", "unprojected"])
def test_target_payload_column_spelled_like_the_generated_text_is_seen_when_pruned(attach, monkeypatch):
    graph = _endpoint_graph("s", extra={"n = 2": [True, False]})
    off = _projected_rows(graph, "r1.n = 2", False, monkeypatch, attach)
    on = _projected_rows(graph, "r1.n = 2", True, monkeypatch, attach)
    assert on == off


def test_transitive_chain_declines_every_later_alias_when_the_source_endpoint_is_ambiguous(monkeypatch):
    graph = _endpoint_graph("n=1", chain=3)
    for attach in ({"r1": ["n"]}, None):
        off = _projected_rows(graph, "r1.n=1", False, monkeypatch, attach, chain=3)
        on = _projected_rows(graph, "r1.n=1", True, monkeypatch, attach, chain=3)
        assert off > 0 and on == off


@pytest.mark.route_engaged("edge-where-pushdown")
@pytest.mark.parametrize("attach", [{"r1": ["n"], "r2": ["n"], "r3": ["n"]}, {"r1": ["n"]}, None], ids=["projected", "partly-projected", "unprojected"])
def test_projection_does_not_cost_the_positive_derivation(attach, monkeypatch):
    """Nothing is ambiguous: the date-style literal still reaches r2 and r3 before the join even when the state keeps almost no columns."""
    graph = _call_graph({"m=1": [True, True, True]}, n_values=(2, 1, 2), chain=3)
    from graphistry.compute.gfql.lazy.engine.polars import row_pipeline

    heights: Dict[str, List[int]] = {}
    original = row_pipeline._apply_alias_prefilters_polars

    def spy(frame: Any, alias: Any, alias_prefilters: Any, **kwargs: Any) -> Any:
        out = original(frame, alias, alias_prefilters, **kwargs)
        if isinstance(alias, str) and alias.startswith("r"):
            heights.setdefault(alias, []).append(int((out if isinstance(out, pl.LazyFrame) else out.lazy()).select(pl.len()).collect().item()))
        return out

    with monkeypatch.context() as scoped:
        scoped.setattr(row_pipeline, "_apply_alias_prefilters_polars", spy)
        on = _projected_rows(graph, "r1.n = 2", True, monkeypatch, attach, chain=3, target_column="n")
    off = _projected_rows(graph, "r1.n = 2", False, monkeypatch, attach, chain=3, target_column="n")
    assert on == off
    assert min(heights["r2"]) < 3 and min(heights["r3"]) < 3, heights


# --- review wave 5: a derivation needs a hint the join really ENFORCES (admitted key in the projected state and the oriented target) ------------


def _key_graph(extra: Any = None, chain: int = 2) -> Any:
    """Integer ids; src = 1..chain, dst = 2..chain+1, payload n = m = 2 (the public key.py witness shape)."""
    edges: Dict[str, Any] = {"src": list(range(1, chain + 1)), "dst": list(range(2, chain + 2)), "n": [2] * chain, "m": [2] * chain, "edge_id": list(range(chain))}
    edges.update(extra or {})
    return graphistry.nodes(pl.DataFrame({"id": list(range(1, chain + 2))}), "id").edges(pl.DataFrame(edges), "src", "dst", edge="edge_id")


@pytest.mark.parametrize("extra", [{}, {"src = r2.n": [True, True]}], ids=["plain", "residual-text-shadow-column"])
@pytest.mark.parametrize("attach", [{"r1": []}, {}, None], ids=["source-projected-out", "nothing-kept", "unprojected"])
def test_hint_on_a_projected_out_source_endpoint_is_not_an_enforced_key_so_nothing_is_derived(extra, attach, monkeypatch):
    """The exact public key.py witness: r1.src is not in the projected state, the hint is only a residual, the join never enforces it."""
    graph = _key_graph(extra)
    off = _projected_rows(graph, "r1.src = 1", False, monkeypatch, attach, target_column="n", source_column="src")
    on = _projected_rows(graph, "r1.src = 1", True, monkeypatch, attach, target_column="n", source_column="src")
    assert on == off


@pytest.mark.route_engaged("edge-where-pushdown")
def test_projected_source_key_that_the_join_admits_still_derives(monkeypatch):
    """Keeping r1.src in the state makes the hint an enforced key, so the literal reaches r2 before the join."""
    graph = _key_graph()
    heights: Dict[str, List[int]] = {}
    on = _projected_rows(graph, "r1.src = 1", True, monkeypatch, {"r1": ["src"]}, target_column="n", source_column="src", heights=heights)
    off = _projected_rows(graph, "r1.src = 1", False, monkeypatch, {"r1": ["src"]}, target_column="n", source_column="src")
    assert on == off and min(heights["r2"]) < 2, heights


@pytest.mark.route_engaged("edge-where-pushdown")
@pytest.mark.parametrize("attach, engaged", [({"r1": ["n"], "r2": ["src"]}, True), ({"r1": ["n"], "r2": []}, False), ({"r1": ["n"]}, True)], ids=["target-endpoint-kept", "target-endpoint-pruned", "target-unlisted-copies-all-endpoints"])
def test_oriented_target_endpoint_key_derives_only_when_the_oriented_frame_carries_it(attach, engaged, monkeypatch):
    """Hint r1.n = r2.src: the target key exists only if r2.src survives into the oriented edge frame."""
    graph = _key_graph(chain=2)
    heights: Dict[str, List[int]] = {}
    on = _projected_rows(graph, "r1.n = 2", True, monkeypatch, attach, target_column="src", source_column="n", heights=heights)
    off = _projected_rows(graph, "r1.n = 2", False, monkeypatch, attach, target_column="src", source_column="n")
    assert on == off
    assert (min(heights["r2"]) < 2) == engaged, (attach, heights)


def test_target_payload_collision_with_the_right_column_name_declines(monkeypatch):
    """Corrected target fixture: the hint targets m and the colliding payload column is named 'm = 2' (the generated r2.m = 2 text)."""
    graph = _endpoint_graph("src", extra={"m = 2": [False, False]})
    off = _projected_rows(graph, "r1.n = 2", False, monkeypatch, {"r1": ["n"]})
    on = _projected_rows(graph, "r1.n = 2", True, monkeypatch, {"r1": ["n"]})
    assert off == 2 and on == off


@pytest.mark.parametrize("source_col, target_col, reaches_r3", [("n", "n", True), ("n", "m", False)], ids=["same-column", "renamed-stops-after-one-hop"])
@pytest.mark.route_engaged("edge-where-pushdown")
def test_same_column_and_renamed_admitted_keys_still_derive(source_col, target_col, reaches_r3, monkeypatch):
    graph = _call_graph({"m": [2, 1, 2]}, n_values=(2, 1, 2), chain=3)
    heights: Dict[str, List[int]] = {}
    on = _projected_rows(graph, "r1.n = 2", True, monkeypatch, {"r1": ["n"], "r2": ["n", "m"], "r3": ["n", "m"]}, chain=3, target_column=target_col, source_column=source_col, heights=heights)
    off = _projected_rows(graph, "r1.n = 2", False, monkeypatch, {"r1": ["n"], "r2": ["n", "m"], "r3": ["n", "m"]}, chain=3, target_column=target_col, source_column=source_col)
    assert on == off and min(heights["r2"]) < 3 and (min(heights["r3"]) < 3) == reaches_r3, heights


def test_transitive_chain_stops_at_the_first_unadmitted_hint(monkeypatch):
    """r1.n = r2.n is admitted, r2.n = r3.src is not (r2.n pruned from the state), so r3 must not be filtered even though r2 is."""
    graph = _key_graph(chain=3)
    heights: Dict[str, List[int]] = {}
    attach = {"r1": ["n"], "r2": []}
    on = _projected_rows(graph, "r1.n = 2", True, monkeypatch, attach, chain=3, target_column="n", source_column="n", heights=heights)
    off = _projected_rows(graph, "r1.n = 2", False, monkeypatch, attach, chain=3, target_column="n", source_column="n")
    assert on == off and min(heights["r3"]) == 3, heights


# --- pure helper branches: every decline path of the sibling module is pinned by behavior, not by the engine path that happens to reach it ------


def _equi(left: str, lc: str, right: str, rc: str) -> Dict[str, Any]:
    return dict(kind="equi", text=f"{left}.{lc} = {right}.{rc}", left_alias=left, right_alias=right, left_column=lc, right_column=rc)


def test_literal_sources_ignore_non_expr_unparseable_and_non_equality_prefilters():
    from graphistry.compute.gfql.lazy.engine.polars.literal_inference import equality_literal_prefilters

    sources: Dict[Any, str] = {}
    specs = {"r1": [dict(kind="search_any", term="x"), dict(kind="expr", text=7), dict(kind="expr", text="r1.n = ("), dict(kind="expr", text="r1.n > 1"), dict(kind="expr", text="r1.n = 1")]}
    literals = equality_literal_prefilters(specs, sources)
    assert literals == {("r1", "n"): "1"} and sources == {("r1", "n"): "r1.n = 1"}


def test_edge_match_literals_skip_absent_columns_and_dtype_mismatches():
    from graphistry.compute.gfql.lazy.engine.polars.literal_inference import edge_match_equality_literals

    schema = {"n": pl.Int64, "s": pl.String, "b": pl.Boolean, "f": pl.Float64}
    got = edge_match_equality_literals("r", {"n": 1, "s": "x", "b": True, "f": 1, "missing": 1, "n2": 2, "b2": 1}, lambda: schema)
    assert got == {("r", "n"): "1", ("r", "s"): "'x'", ("r", "b"): "true"}
    assert edge_match_equality_literals("r", None, lambda: schema) == {} and edge_match_equality_literals("r", {"n": "1"}, lambda: schema) == {}


def test_admission_rule_declines_residuals_other_pairs_unkeyable_dtypes_and_duplicate_keys():
    from graphistry.compute.gfql.lazy.engine.polars.literal_inference import admit_equi_keys

    state = {"r1.n": pl.Int64, "r1.m": pl.Int64, "r1.f": pl.Float64, "r1.l": pl.List(pl.Int64), "r1.s": pl.String}
    oriented = {"r2.n": pl.Int64, "r2.m": pl.Int64, "r2.l": pl.List(pl.Int64), "r2.s": pl.Int32, "r2.f": pl.Float64}
    residual_only = dict(kind="residual", text="r1.n <> r2.n")
    specs = [
        residual_only, _equi("r1", "n", "r2", "n"), _equi("r9", "n", "r8", "n"), _equi("r1", "l", "r2", "l"), _equi("r1", "n", "r2", "m"),
        _equi("r1", "m", "r2", "n"), _equi("r1", "s", "r2", "s"), _equi("r1", "ghost", "r2", "n"), _equi("r2", "f", "r1", "f"),
    ]
    admitted, residual = admit_equi_keys(specs, "r2", ["r1"], state, oriented, ("cur",), ("from",))
    assert admitted == [("r1.n", "r2.n"), ("r1.f", "r2.f")]
    assert residual == ["r1.n <> r2.n", "r1.l = r2.l", "r1.n = r2.m", "r1.m = r2.n", "r1.s = r2.s", "r1.ghost = r2.n"]


def test_derivation_declines_non_equi_other_pair_and_unsupported_literal_dtypes():
    from graphistry.compute.gfql.lazy.engine.polars.literal_inference import derive_equality_prefilters, lazy_schema

    raw = {"r1": lambda: {"n": pl.Float64, "k": pl.Int64, "z": pl.Int64}, "r2": lambda: {"n": pl.Float64, "k": pl.Int64, "z": pl.Int32}}
    hints = {"r1|r2": [dict(kind="residual", text="r1.k <> r2.k"), _equi("r3", "k", "r4", "k"), _equi("r1", "n", "r2", "n"), _equi("r1", "z", "r2", "z"), _equi("r1", "k", "r2", "k")]}
    admitted = frozenset({("r1.n", "r2.n"), ("r1.z", "r2.z"), ("r1.k", "r2.k")})
    literals = {("r1", "n"): "1", ("r1", "z"): "1", ("r1", "k"): "1"}
    origins = {alias: (lambda alias=alias: {f"{alias}.{col}": col for col in raw[alias]()}) for alias in raw}
    assert derive_equality_prefilters("r2", ["r1"], hints, literals, raw, lambda: admitted, origins, frozenset(), {}) == [("k", "1")]  # float and mismatched-int dtypes decline, the int pair derives
    assert derive_equality_prefilters("r2", ["r1"], None, {("r1", "k"): "1"}, raw, lambda: admitted, origins, frozenset(), {}) == []
    assert derive_equality_prefilters("r2", ["r1"], hints, {("r1", "k"): "1"}, raw, lambda: admitted, origins, frozenset({"r1.k"}), {}) == []  # a pattern alias reusing the name
    wrong_origin = {**origins, "r1": lambda: {"r1.k": "other"}}
    assert derive_equality_prefilters("r2", ["r1"], hints, {("r1", "k"): "1"}, raw, lambda: admitted, wrong_origin, frozenset(), {}) == []  # name not backed by the raw column
    assert lazy_schema(pl.DataFrame({"a": [1]}))() == {"a": pl.Int64} and lazy_schema(pl.LazyFrame({"a": ["x"]}))() == {"a": pl.String}


# --- review wave 5 (B4): the qualified name a literal travels through must be the physical column the prefilter read, whatever renames or overwrites follow ---


def _hint(left: str, lc: str, right: str, rc: str) -> Dict[str, List[Dict[str, Any]]]:
    return {f"{left}|{right}": [_equi(left, lc, right, rc)]}


def _shadow_graph(alias: str, chain: int = 2) -> Any:
    """The alias marker overwrote the user's column named like the alias: the raw frame holds the marker column and the user's values in the shadow-restore column."""
    from graphistry.compute.gfql.identifiers import shadow_restore_column

    return _key_graph({alias: [1] * chain, shadow_restore_column(alias): [2] * chain}, chain=chain)


@pytest.mark.parametrize("side", ["source", "target"])
@pytest.mark.parametrize("attach", [None, {}], ids=["unprojected", "projected"])
def test_shadow_restored_alias_column_is_not_the_physical_column_the_prefilter_read(side, attach, monkeypatch):
    """Public shadow.py witness, both sides: the prefilter reads the raw column, the join reads the restored one, so no literal may cross."""
    if side == "source":
        graph, text, kw = _shadow_graph("r1"), "r1.r1 = 1", dict(source_column="r1", target_column="n")
    else:
        graph, text, kw = _shadow_graph("r2"), "r1.n = 2", dict(source_column="n", target_column="r2")
    off = _projected_rows(graph, text, False, monkeypatch, attach, **kw)
    on = _projected_rows(graph, text, True, monkeypatch, attach, **kw)
    assert off == 1 and on == off


def test_shadow_restore_on_an_unrelated_column_keeps_the_positive_derivation(monkeypatch):
    """The restore column makes only alias.alias unsafe: a hint on an ordinary column of the same alias still derives."""
    graph = _shadow_graph("r1", chain=3)
    heights: Dict[str, List[int]] = {}
    on = _projected_rows(graph, "r1.n = 2", True, monkeypatch, None, chain=3, target_column="n", source_column="n", heights=heights)
    off = _projected_rows(graph, "r1.n = 2", False, monkeypatch, None, chain=3, target_column="n", source_column="n")
    assert on == off and min(heights["r2"]) <= 3 and heights["r2"], heights


@pytest.mark.parametrize("raw_only", [True, False], ids=["raw-column-no-restore", "raw-column-with-restore-elsewhere"])
def test_raw_alias_named_column_without_a_restore_still_derives(raw_only, monkeypatch):
    """A user column named like the alias but never overwritten (no restore column) keeps its raw origin, so the literal may travel."""
    extra = {"r1": [1, 1]} if raw_only else {"r1": [1, 1], "__gfql_shadow_restore__r9__": [2, 2]}
    graph = _key_graph(extra)
    heights: Dict[str, List[int]] = {}
    on = _projected_rows(graph, "r1.r1 = 1", True, monkeypatch, None, target_column="n", source_column="r1", heights=heights)
    off = _projected_rows(graph, "r1.r1 = 1", False, monkeypatch, None, target_column="n", source_column="r1")
    assert on == off and min(heights["r2"]) < 2, heights


def test_shadow_restore_in_the_middle_of_a_chain_blocks_the_links_it_touches(monkeypatch):
    """r2 is shadow-restored: r1 -> r2.r2 must not derive, and nothing may then flow r2 -> r3 from a literal that was never recorded."""
    graph = _key_graph({"r2": [1, 1, 1], "__gfql_shadow_restore__r2__": [2, 2, 2]}, chain=3)
    hints = {**_hint("r1", "n", "r2", "r2"), **_hint("r2", "r2", "r3", "n")}
    heights: Dict[str, List[int]] = {}
    off = _projected_rows(graph, "r1.n = 2", False, monkeypatch, None, chain=3, hints=hints)
    on = _projected_rows(graph, "r1.n = 2", True, monkeypatch, None, chain=3, hints=hints, heights=heights)
    assert on == off and min(heights["r2"]) == 3 and min(heights["r3"]) == 3, heights


@pytest.mark.parametrize("alias_column", ["r1.n", "r1.src"])
@pytest.mark.parametrize("position", [1, 2, 3], ids=["adjacent", "non-adjacent", "last"])
def test_ordinary_node_alias_named_like_a_qualified_payload_never_lets_a_literal_cross(alias_column, position, monkeypatch):
    """Public dotted.py witness: a node alias such as r1.n overwrites the qualified state column the join reads; pinned at adjacent, later and last positions."""
    column = alias_column.split(".")[1]
    graph = _key_graph({"n": [1, 1, 1], "m": [2, 2, 2]}, chain=3)
    hints = _hint("r1", column, "r2", "m")
    names = {position: alias_column}
    text = f"{alias_column} = 1"
    off = _projected_rows(graph, text, False, monkeypatch, None, chain=3, hints=hints, node_names=names)
    on = _projected_rows(graph, text, True, monkeypatch, None, chain=3, hints=hints, node_names=names)
    assert on == off


def test_node_alias_named_like_the_target_qualified_name_blocks_the_transitive_link(monkeypatch):
    """A later alias reusing r2.m would overwrite the value a third relationship joins on, so r2 -> r3 must not derive from it."""
    graph = _key_graph({"m": [1, 1, 1]}, chain=3)
    hints = {**_hint("r1", "n", "r2", "m"), **_hint("r2", "m", "r3", "n")}
    heights: Dict[str, List[int]] = {}
    off = _projected_rows(graph, "r1.n = 2", False, monkeypatch, None, chain=3, hints=hints, node_names={2: "r2.m"})
    on = _projected_rows(graph, "r1.n = 2", True, monkeypatch, None, chain=3, hints=hints, node_names={2: "r2.m"}, heights=heights)
    assert on == off and min(heights["r3"]) == 3, heights


@pytest.mark.route_engaged("edge-where-pushdown")
def test_alias_names_that_do_not_collide_keep_the_chain_derivation(monkeypatch):
    graph = _call_graph({"m": [2, 1, 2]}, n_values=(2, 1, 2), chain=3)
    heights: Dict[str, List[int]] = {}
    names = {1: "r1x", 2: "r2x"}
    on = _projected_rows(graph, "r1.n = 2", True, monkeypatch, None, chain=3, target_column="n", source_column="n", heights=heights, node_names=names)
    off = _projected_rows(graph, "r1.n = 2", False, monkeypatch, None, chain=3, target_column="n", source_column="n", node_names=names)
    assert on == off and min(heights["r2"]) < 3 and min(heights["r3"]) < 3, heights


@pytest.mark.parametrize("position", [1, 2], ids=["alias-after-r1", "alias-after-r2"])
def test_non_adjacent_hint_is_blocked_when_any_alias_in_between_overwrites_the_source_name(position, monkeypatch):
    """The hint joins r1 to r3, two hops apart: a node alias named r1.n bound at either earlier node position overwrites the state column r3 joins against."""
    graph = _key_graph({"n": [1, 1, 1], "m": [2, 2, 2]}, chain=3)
    hints = _hint("r1", "n", "r3", "m")
    off = _projected_rows(graph, "r1.n = 1", False, monkeypatch, None, chain=3, hints=hints, node_names={position: "r1.n"})
    on = _projected_rows(graph, "r1.n = 1", True, monkeypatch, None, chain=3, hints=hints, node_names={position: "r1.n"})
    assert on == off


@pytest.mark.route_engaged("edge-where-pushdown")
def test_non_adjacent_hint_without_a_colliding_alias_still_derives(monkeypatch):
    graph = _key_graph({"n": [1, 2, 2], "m": [2, 2, 1]}, chain=3)
    hints = _hint("r1", "n", "r3", "m")
    heights: Dict[str, List[int]] = {}
    on = _projected_rows(graph, "r1.n = 1", True, monkeypatch, None, chain=3, hints=hints, heights=heights)
    off = _projected_rows(graph, "r1.n = 1", False, monkeypatch, None, chain=3, hints=hints)
    assert on == off and min(heights["r3"]) < 3, heights


# --- L1-64: one positive eligibility rule (simple, unique pattern names and simple property identifiers); everything else keeps the original plan ----------


def _names_case(names: Dict[int, str], monkeypatch: Any, alias_text: str = "r1.n = 2") -> Tuple[int, int, Dict[str, List[int]]]:
    graph = _call_graph({"m": [2, 1, 2]}, n_values=(2, 1, 2), chain=3)
    heights: Dict[str, List[int]] = {}
    on = _projected_rows(graph, alias_text, True, monkeypatch, None, chain=3, target_column="n", source_column="n", heights=heights, node_names=names)
    off = _projected_rows(graph, alias_text, False, monkeypatch, None, chain=3, target_column="n", source_column="n", node_names=names)
    return on, off, heights


@pytest.mark.parametrize("bad", ["__gfql_hidden_edge_r1", "__cypher_x", "r1.n", "has space", "with`tick", "_lead", "9lead", ""], ids=lambda v: repr(v))
def test_internal_dotted_and_non_simple_node_names_decline_the_whole_pattern(bad, monkeypatch):
    on, off, heights = _names_case({1: bad}, monkeypatch)
    assert on == off and min(heights["r2"]) == 3 and min(heights["r3"]) == 3, heights


@pytest.mark.parametrize("names", [{1: "same", 2: "same"}, {1: "r2"}], ids=["two-nodes", "node-equals-relationship"])
def test_duplicate_binding_names_never_reach_the_propagation(names, monkeypatch):
    """The row-binding validator already rejects duplicate aliases with a typed error (nothing runs); the helper's own duplicate decline is pinned in the pure helper test below."""
    from graphistry.compute.exceptions import GFQLValidationError

    with pytest.raises(GFQLValidationError):
        _names_case(names, monkeypatch)


@pytest.mark.route_engaged("edge-where-pushdown")
@pytest.mark.parametrize("names", [{}, {1: "mid"}, {1: "x1", 2: "x2"}, {2: "Mixed_Case9"}], ids=["anonymous-style-defaults", "one-named", "two-named", "mixed-case"])
def test_simple_unique_names_keep_the_chain_derivation(names, monkeypatch):
    on, off, heights = _names_case(names, monkeypatch)
    assert on == off and min(heights["r2"]) < 3 and min(heights["r3"]) < 3, heights


def test_marker_collision_witness_returns_the_original_rows(monkeypatch):
    """Public marker.py: an edge alias spelled like the generated presence column plus a dotted edge alias; the plan stays untouched and the rows equal the OFF rows."""
    from graphistry.compute.ast import ASTCall, e_forward, n, serialize_binding_ops
    from graphistry.compute.gfql.lazy.engine.polars import row_pipeline

    a, b, c = "__gfql_hidden_edge_r1", "r1.n", "r3"
    graph = graphistry.nodes(pl.DataFrame({"id": [1, 2, 3, 4], "n": [11, 12, 13, 14]}), "id").edges(
        pl.DataFrame({"src": [1, 2, 3], "dst": [2, 3, 4], "n": pl.Series([2] * 3, dtype=pl.UInt32), "m": pl.Series([1] * 3, dtype=pl.UInt32)}), "src", "dst")
    ops = [n(name="r1"), e_forward(name=a), n(name="v1"), e_forward(name=b), n(name="v2"), e_forward(name=c), n(name="v3")]
    params = dict(table="nodes", binding_ops=serialize_binding_ops(ops), alias_prefilters={a: [dict(kind="expr", text=f"{a}.n = 2")]},
                  edge_join_predicates={f"{a}|{c}": [dict(kind="equi", text=f"{a}.n = r3.m", left_alias=a, left_column="n", right_alias=c, right_column="m")]})
    results = []
    for derive in (False, True):
        with monkeypatch.context() as scoped:
            if not derive:
                scoped.setattr(row_pipeline, "_derive_equality_prefilters", lambda *args, **kwargs: [])
            frame = graph.gfql([ASTCall("rows", params=params), ASTCall("with_", params=dict(items=[("__cypher_agg__x", "r1.n")]))], engine="polars")._nodes
            results.append(frame.to_dict(as_series=False))
    assert results[0] == results[1] == {"__cypher_agg__x": [11]}


def test_eligibility_helpers_are_pure_and_total():
    from graphistry.compute.gfql.lazy.engine.polars.literal_inference import is_simple_name, simple_unique_binding_names

    assert [is_simple_name(x) for x in ("a", "Z9_", "r1", "a.b", "_a", "__a", "1a", "a b", "")] == [True, True, True, False, False, False, False, False, False]
    assert simple_unique_binding_names([None, "r1", None, "n", "r2"]) and simple_unique_binding_names([])
    assert not simple_unique_binding_names(["a", "a"]) and not simple_unique_binding_names(["a", "b.c"]) and not simple_unique_binding_names([None, "__x"])
