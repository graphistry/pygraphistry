"""Scheduled-residual pre-collect seam (default on; route q2-scheduled-precollect)."""
from __future__ import annotations

import datetime as _dt
import inspect

import pytest

pl = pytest.importorskip("polars")
import graphistry  # noqa: E402
from graphistry.compute.ast import ASTCall, ASTEdge, ASTNode  # noqa: E402
from graphistry.compute.chain import Chain  # noqa: E402
from graphistry.compute.exceptions import ErrorCode, GFQLTypeError  # noqa: E402
from graphistry.compute.gfql.call import validation  # noqa: E402
from graphistry.compute.gfql.cypher import row_pushdown as RPD  # noqa: E402
from graphistry.compute.gfql.cypher.api import cypher_to_gfql  # noqa: E402
from graphistry.tests.compute.gfql.routes.switch import routes_off  # noqa: E402
from graphistry.compute.gfql_unified import gfql_clear_caches  # noqa: E402
import graphistry.compute.gfql.lazy as LZ  # noqa: E402


def _dt_at(s):
    return _dt.datetime.strptime(s, "%Y-%m-%d")


def _edges():
    rows = [
        ("12892", "M1", "2020-03-12", 2020, 3, "T1", 800, 810, 900, 1050),
        ("M1", "12953", "2020-03-12", 2020, 3, "T2", 1000, 1010, 1200, 1210),
        ("M1", "12953", "2020-03-12", 2020, 3, "T3", 999, 1010, 1200, 1210),
        ("M1", "12953", "2020-03-12", 2020, 3, "T4", 1000, 1200, 1200, 1210),
        ("12892", "M1", "2020-04-01", 2020, 4, "D1", 700, 710, 800, 950),
        ("12892", "M1", "2020-04-01", 2020, 4, "D1", 700, 710, 800, 950),
        ("M1", "12953", "2020-04-01", 2020, 4, "D2", 900, 910, 1100, 1110),
        ("12892", "M1", "2020-05-01", 2020, None, "N1", 700, 710, 800, 950),
        ("M1", "12953", "2020-05-01", 2020, None, "N2", 900, 910, 1100, 1110),
        ("12892", "M1", "2020-06-01", 2020, 6, "Z1", 700, 710, None, 950),
        ("12892", "M1", "2020-06-01", 2020, 6, "Z3", 700, 710, 800, None),
        ("M1", "12953", "2020-06-01", 2020, 6, "Z2", 900, 910, 1100, 1110),
        ("12892", "M1", "2020-07-01", 2020, 7, "V1", 700, 710, 800, 950),
        ("M1", "12953", "2020-07-01", 2020, 7, "V2", 900, 910, 1100, 1110),
        ("12892", "M1", "2020-08-01", 2020, 8, "X1", 700, 710, 800, 950),
        ("M1", "12953", "2020-08-02", 2020, 8, "X2", 900, 910, 1100, 1110),
    ]
    rows = [(r[0], r[1], _dt_at(r[2]), *r[3:]) for r in rows]
    schema = {
        "OriginAirportID": pl.String, "DestAirportID": pl.String, "FlightDate": pl.Datetime("us"),
        "Year": pl.Int64, "Month": pl.Int64, "Tail_Number": pl.String, "CRSDepTime": pl.Int64,
        "DepTime": pl.Int64, "CRSArrTime": pl.Int64, "ArrTime": pl.Int64,
    }
    return pl.DataFrame(rows, schema=schema, orient="row")


def _graph():
    nodes = pl.DataFrame({"id": ["12892", "M1", "12953"], "airportId": ["12892", "M1", "12953"]},
                         schema={"id": pl.String, "airportId": pl.String})
    return graphistry.nodes(nodes, "id").edges(_edges(), "OriginAirportID", "DestAirportID")


def _q(where_extra=(("r1.CRSArrTime + 100 <= r2.CRSDepTime",), ("r1.ArrTime >= r2.DepTime",))):
    preds = ["(r1.FlightDate = r2.FlightDate)"] + [f"({w})" for (w,) in where_extra]
    preds += ['(a.airportId = "12892")', '(c.airportId = "12953")', "(r1.Year = 2020)"]
    return ("MATCH (a)-[r1]->(b)-[r2]->(c) WHERE " + " AND ".join(preds) +
            " WITH r1.Month AS month, count(*) AS path_count RETURN month, path_count ORDER BY month")


def _oracle(scheduled=True, actual=True, add=100):
    import datetime as dt
    rows = _edges().to_dicts()
    out = {}
    for r1 in rows:
        if r1["OriginAirportID"] != "12892" or r1["Year"] != 2020:
            continue
        for r2 in rows:
            if r1["DestAirportID"] != r2["OriginAirportID"] or r2["DestAirportID"] != "12953":
                continue
            if r1["FlightDate"] != r2["FlightDate"]:
                continue
            if scheduled:
                a, b = r1["CRSArrTime"], r2["CRSDepTime"]
                if a is None or b is None or not (a + add <= b):
                    continue
            if actual:
                a, b = r1["ArrTime"], r2["DepTime"]
                if a is None or b is None or not (a >= b):
                    continue
            out[r1["Month"]] = out.get(r1["Month"], 0) + 1
    ordered = sorted(out.items(), key=lambda kv: (kv[0] is None, kv[0] if kv[0] is not None else 0))
    return [[m, c] for m, c in ordered]


def _run(scope, query):
    gfql_clear_caches()
    g = _graph()
    if scope:
        out = g.gfql(query, engine="polars")._nodes
    else:
        with routes_off(["q2-scheduled-precollect"]):
            out = g.gfql(query, engine="polars")._nodes
    assert isinstance(out, pl.DataFrame)
    return [[None if r["month"] is None else int(r["month"]), int(r["path_count"])] for r in out.to_dicts()]


def _graph_pandas():
    import pandas as pd

    edges = _edges().to_pandas()
    nodes = pd.DataFrame({"id": ["12892", "M1", "12953"], "airportId": ["12892", "M1", "12953"]})
    return graphistry.nodes(nodes, "id").edges(edges, "OriginAirportID", "DestAirportID")


def _rows(scope, query, engine="polars"):
    gfql_clear_caches()
    g = _graph_pandas() if engine == "pandas" else _graph()
    if scope:
        out = g.gfql(query, engine=engine)._nodes
    else:
        with routes_off(["q2-scheduled-precollect"]):
            out = g.gfql(query, engine=engine)._nodes
    if engine == "pandas":
        return out.to_dict("records")
    return out.to_dicts()


def _row_finish_heights(query, scope, clear=True):
    if clear:
        gfql_clear_caches()
    orig = LZ.collect
    seen = []

    def spy(lf, *a, **k):
        cols = set(lf.collect_schema().names())
        out = orig(lf, *a, **k)
        if {"r1.CRSArrTime", "r2.CRSDepTime"} <= cols:
            seen.append(out.height)
        return out

    LZ.collect = spy
    try:
        g = _graph()
        # The seam is measured on the ROW_FINISH join state; the fused late-aggregate
        # route groups before that collect, so switch it off for these probes.
        with routes_off(["polars-row-finish-aggregate"]):
            if scope:
                g.gfql(query, engine="polars")
            else:
                with routes_off(["q2-scheduled-precollect"]):
                    g.gfql(query, engine="polars")
    finally:
        LZ.collect = orig
    return seen


def _attached(query):
    gfql_clear_caches()
    seen = []
    orig = RPD.apply_row_prefilter_pushdown

    def spy(chain):
        out = orig(chain)
        for op in out.chain:
            if isinstance(op, ASTCall) and op.function == "rows" and isinstance(op.params, dict):
                if "pre_collect_predicates" in op.params:
                    seen.append(op.params["pre_collect_predicates"])
        return out

    RPD.apply_row_prefilter_pushdown = spy
    try:
        _graph().gfql(query, engine="polars")
    finally:
        RPD.apply_row_prefilter_pushdown = orig
    return seen


@pytest.mark.route_engaged("q2-scheduled-precollect", "edge-where-pushdown")
def test_metadata_attached_and_default_on_engages():
    q = _q()
    assert _attached(q) == [[{"kind": "expr", "text": "(r1.CRSArrTime + 100) <= r2.CRSDepTime",
                              "left_column": "r1.CRSArrTime", "right_column": "r2.CRSDepTime"}]]
    assert _run(False, q) == _run(True, q) == _oracle()
    assert _row_finish_heights(q, True) == [5]
    assert _row_finish_heights(q, False) == [7]


def test_q2_scope_answers_match_baseline_and_oracle():
    q = _q()
    assert _run(False, q) == _run(True, q) == _oracle()


def test_scheduled_only_q1_shape_and_actual_only_control():
    q1 = _q(where_extra=(("r1.CRSArrTime + 100 <= r2.CRSDepTime",),))
    assert _run(False, q1) == _run(True, q1) == _oracle(scheduled=True, actual=False)
    q2 = _q(where_extra=(("r1.ArrTime >= r2.DepTime",),))
    assert _attached(q2) == []
    assert _run(False, q2) == _run(True, q2) == _oracle(scheduled=False, actual=True)


@pytest.mark.route_engaged("q2-scheduled-precollect")
def test_reversed_form_is_attached():
    q = _q(where_extra=(("r2.CRSDepTime >= r1.CRSArrTime + 100",), ("r1.ArrTime >= r2.DepTime",)))
    specs = _attached(q)
    assert len(specs) == 1 and specs[0][0]["left_column"] == "r1.CRSArrTime"
    assert _run(False, q) == _run(True, q) == _oracle()


def test_ties_nulls_and_duplicate_multiplicity():
    rows = _run(True, _q())
    assert [3, 1] in rows and [4, 2] in rows and [7, 1] in rows
    assert [6, 0] not in rows and [8, 0] not in rows
    assert rows[-1][0] is None
    assert rows == _oracle()


@pytest.mark.route_engaged("q2-scheduled-precollect", "edge-where-pushdown")
def test_scope_shrinks_row_finish_collect():
    q = _q()
    off, on = _row_finish_heights(q, False), _row_finish_heights(q, True)
    assert off == [7] and on == [5]


def test_cached_chain_applies_by_default_and_opt_out_declines():
    q = _q()
    gfql_clear_caches()
    g = _graph()
    base = g.gfql(q, engine="polars")._nodes.to_dicts()
    with routes_off(["q2-scheduled-precollect"]):
        opted_out = g.gfql(q, engine="polars")._nodes.to_dicts()
    after = g.gfql(q, engine="polars")._nodes.to_dicts()
    assert base == opted_out == after


def test_missing_and_bad_type_columns_answer_alike_with_the_route_off():
    head = "MATCH (a)-[r1]->(b)-[r2]->(c) WHERE (r1.%s + 100 <= r2.CRSDepTime) "
    tail = "AND (a.airportId = '12892') AND (c.airportId = '12953') AND (r1.Year = %d) RETURN count(*) AS n"
    cases = [("NoSuchCol", 2020, [{"n": 0}]), ("OriginAirportID", 2019, "NotImplementedError")]
    for column, year, expected in cases:
        query = head % column + tail % year
        for off in ([], ["q2-scheduled-precollect"]):
            gfql_clear_caches()
            graph = _graph()
            with routes_off(off):
                try:
                    answer = graph.gfql(query, engine="polars")._nodes.to_dicts()
                except NotImplementedError as exc:
                    answer = type(exc).__name__
            assert answer == expected, (column, off)


def test_non_eligible_predicates_are_not_attached():
    cases = [
        "r1.CRSArrTime + 100000000000 <= r2.CRSDepTime",
        "r1.CRSArrTime <= r2.CRSDepTime",
        "r1.CRSArrTime + 100 = r2.CRSDepTime",
    ]
    for pred in cases:
        q = _q(where_extra=((pred,), ("r1.ArrTime >= r2.DepTime",)))
        assert _attached(q) == [], pred
        assert _run(False, q) == _run(True, q)


def test_unit_analyzer_rejects_varlen_internal_alias_and_non_edges():
    from graphistry.compute.gfql.cypher.row_pushdown import prepare_pre_collect_predicates

    steps = [
        ASTNode(name="a"), ASTEdge(name="r1"), ASTNode(name="b"), ASTEdge(name="r2", hops=2),
        ASTNode(name="c"), ASTCall("rows", {"binding_ops": [], "table": "nodes"}),
        ASTCall("where_rows", {"expr": "(r1.CRSArrTime + 100) <= r2.CRSDepTime"}),
    ]
    targets = {
        "a": ASTNode(name="a"), "r1": ASTEdge(name="r1"), "b": ASTNode(name="b"),
        "r2": ASTEdge(name="r2", hops=2), "c": ASTNode(name="c"),
    }
    eligible_all = {"a", "b", "c", "r1", "r2"}
    assert prepare_pre_collect_predicates(steps, 5, targets, eligible_all) is None
    steps[6] = ASTCall("where_rows", {"expr": "(__gfql_trail_0__.x + 100) <= r2.CRSDepTime"})
    targets["__gfql_trail_0__"] = ASTEdge(name="__gfql_trail_0__")
    assert prepare_pre_collect_predicates(
        steps, 5, targets, eligible_all | {"__gfql_trail_0__"}
    ) is None
    steps[6] = ASTCall("where_rows", {"expr": "(a.id + 100) <= r2.CRSDepTime"})
    assert prepare_pre_collect_predicates(steps, 5, targets, eligible_all) is None


REENTRY = (
    "MATCH (a) WITH a MATCH (a)-[r1]->(b)-[r2]->(c) "
    "WHERE (r1.FlightDate = r2.FlightDate) AND (r1.CRSArrTime + 100 <= r2.CRSDepTime) "
    "AND (a.airportId = '12892') AND (c.airportId = '12953') AND (r1.Year = 2020) "
    "RETURN count(*) AS n"
)
OPTIONAL_SHAPE = (
    "MATCH (a)-[r1]->(b) OPTIONAL MATCH (b)-[r2]->(c) "
    "RETURN a.id AS a, b.id AS b, c.id AS c ORDER BY a, b, c"
)


def test_pandas_engine_accepts_and_ignores_the_hint():
    """Blocker A regression: pandas rows() accepts the row-op metadata and answers exactly like baseline."""
    q = _q()
    off, on = _rows(False, q, engine="pandas"), _rows(True, q, engine="pandas")

    def norm(rows):
        out = []
        for row in rows:
            month = row["month"]
            out.append([None if month is None or month != month else int(month), int(row["path_count"])])
        return out

    assert norm(off) == norm(on) == _oracle()


def test_frame_ops_rows_signature_accepts_the_hint_for_pandas_and_cudf():
    """pandas and cuDF share frame_ops.rows; the row-op metadata must be an accepted no-op there."""
    from graphistry.compute.gfql.row import frame_ops

    param = inspect.signature(frame_ops.rows).parameters["pre_collect_predicates"]
    assert param.default is None


@pytest.mark.skipif(not __import__("graphistry.tests.gpu_lanes", fromlist=["CUDF_LANE"]).CUDF_LANE,
                    reason="cuDF lane off: set TEST_CUDF=1")
def test_cudf_engine_accepts_and_ignores_the_hint():
    pytest.importorskip("cudf")
    import cudf

    # Typed cuDF fixtures (Arrow), not cudf.from_pandas on an object column: a mixed
    # object column (int + None) raises cudf MixedTypeError before the query even runs.
    g_pl = _graph()
    edges = cudf.DataFrame.from_arrow(g_pl._edges.to_arrow())
    nodes = cudf.DataFrame.from_arrow(g_pl._nodes.to_arrow())
    g = graphistry.nodes(nodes, "id").edges(edges, "OriginAirportID", "DestAirportID")
    q = _q()

    def _null_aware(rows):
        import pandas as pd

        return [
            {k: ("<null>" if v is None or (not isinstance(v, (list, tuple)) and pd.isna(v)) else v)
             for k, v in row.items()}
            for row in rows
        ]

    on = _null_aware(g.gfql(q, engine="cudf")._nodes.to_pandas().to_dict("records"))
    with routes_off(["q2-scheduled-precollect"]):
        off = _null_aware(g.gfql(q, engine="cudf")._nodes.to_pandas().to_dict("records"))
    assert off == on


@pytest.mark.route_engaged("q2-scheduled-precollect", "edge-where-pushdown")
def test_cache_crossing_contract_compile_once_scope_per_run():
    """Contract: the compiled chain carries the advisory spec regardless of scope; engagement is decided
    per execution by the scope active when the engine applies it (no cache clear needed between runs)."""
    q = _q()
    gfql_clear_caches()
    off1 = _row_finish_heights(q, False, clear=False)
    on = _row_finish_heights(q, True, clear=False)
    off2 = _row_finish_heights(q, False, clear=False)
    assert off1 == [7] and on == [5] and off2 == [7]


@pytest.mark.route_engaged("q2-scheduled-precollect")
def test_with_then_match_reentry_attaches_engages_and_matches_rows():
    """A served WITH-then-MATCH reentry shape attaches and engages; rows are identical with the scope on."""
    assert len(_attached(REENTRY)) == 1
    off = _row_finish_heights(REENTRY, False)
    on = _row_finish_heights(REENTRY, True)
    assert off != on
    assert _rows(False, REENTRY) == _rows(True, REENTRY) == [{"n": 7}]


def test_optional_match_shape_is_not_attached_and_matches_rows():
    """OPTIONAL MATCH keeps its null-extended rows: the seam is not attached and the answers match."""
    assert _attached(OPTIONAL_SHAPE) == []
    off = _rows(False, OPTIONAL_SHAPE)
    on = _rows(True, OPTIONAL_SHAPE)
    assert off == on
    assert any(r["c"] is None for r in off)


@pytest.mark.route_engaged("q2-scheduled-precollect")
def test_seam_only_too_strict_mutant_is_killed_by_the_tie_cases(monkeypatch):
    """Seam-only mutant: tightening the lowered predicate (`<=` -> `<`) drops the equality-tie rows; the tie cases catch it."""
    real = RPD.prepare_pre_collect_predicates

    def strict(steps, rows_idx, alias_targets, eligible):
        specs = real(steps, rows_idx, alias_targets, eligible)
        if specs is not None:
            for spec in specs:
                spec["text"] = spec["text"].replace("<=", "<")
        return specs

    monkeypatch.setattr(RPD, "prepare_pre_collect_predicates", strict)
    gfql_clear_caches()
    mutant = _run(True, _q())
    assert mutant != _oracle()
    assert mutant != _run(False, _q())
    monkeypatch.undo()
    gfql_clear_caches()
    assert _run(True, _q()) == _oracle()


def test_helper_column_name_collisions_match_rows():
    """Edge/node columns named like walk helper columns and an edge property named like a node alias."""
    edges = _edges().with_columns(pl.lit(9).alias("__current__"), pl.lit(1).alias("r2"))
    nodes = pl.DataFrame({
        "id": ["12892", "M1", "12953"], "airportId": ["12892", "M1", "12953"], "__current__": [1, 2, 3],
    })
    out = []
    for scope in (False, True):
        gfql_clear_caches()
        g = graphistry.nodes(nodes, "id").edges(edges, "OriginAirportID", "DestAirportID")
        if scope:
            res = g.gfql(_q(), engine="polars")._nodes
        else:
            with routes_off(["q2-scheduled-precollect"]):
                res = g.gfql(_q(), engine="polars")._nodes
        out.append(res.to_dicts())
    assert out[0] == out[1]


@pytest.mark.route_engaged("q2-scheduled-precollect")
def test_gpu_target_declines_the_cpu_seam():
    from graphistry.compute.gfql.lazy import ExecutionTarget, target_mode
    from graphistry.compute.gfql.lazy.engine.polars import row_pipeline as RP

    frame = pl.LazyFrame({
        "r1.CRSArrTime": [800, 1000], "r2.CRSDepTime": [900, 1000],
    })
    specs = [{"kind": "expr", "text": "(r1.CRSArrTime + 100) <= r2.CRSDepTime",
              "left_column": "r1.CRSArrTime", "right_column": "r2.CRSDepTime"}]
    with target_mode(ExecutionTarget.CPU):
        filtered = RP._apply_pre_collect_predicates(frame, specs)
        assert filtered is not None and filtered.collect().height == 1
    with target_mode(ExecutionTarget.GPU):
        assert RP._apply_pre_collect_predicates(frame, specs) is None


@pytest.mark.parametrize("const, attached", [
    (9_999_999, True), (10_000_000, True), (10_000_001, False),
], ids=["below-cap", "at-cap", "above-cap"])
@pytest.mark.route_engaged("q2-scheduled-precollect")
def test_constant_cutoff_below_at_above_attaches_and_matches_oracle(const, attached):
    q = _q(where_extra=((f"r1.CRSArrTime + {const} <= r2.CRSDepTime",), ("r1.ArrTime >= r2.DepTime",)))
    assert bool(_attached(q)) == attached
    assert _run(False, q) == _run(True, q) == _oracle(add=const)


def test_serialized_chain_carries_hint_and_old_server_rejects_unknown_param(monkeypatch):
    chain = cypher_to_gfql(_q())
    wire = chain.to_json()
    rows_json = next(op for op in wire["chain"] if op.get("function") == "rows")
    specs = rows_json["params"]["pre_collect_predicates"]
    assert specs == [{"kind": "expr", "text": "(r1.CRSArrTime + 100) <= r2.CRSDepTime",
                      "left_column": "r1.CRSArrTime", "right_column": "r2.CRSDepTime"}]
    restored = Chain.from_json(wire)
    rows_op = next(op for op in restored.chain if isinstance(op, ASTCall) and op.function == "rows")
    assert rows_op.params["pre_collect_predicates"] == specs

    cfg = validation.SAFELIST_V1["rows"]
    monkeypatch.setitem(validation.SAFELIST_V1, "rows", {
        **cfg,
        "allowed_params": set(cfg["allowed_params"]) - {"pre_collect_predicates"},
        "param_validators": {k: v for k, v in cfg["param_validators"].items() if k != "pre_collect_predicates"},
    })
    with pytest.raises(GFQLTypeError) as exc:
        ASTCall.from_json(rows_json)
    assert exc.value.code == ErrorCode.E303
    assert "pre_collect_predicates" in str(exc.value)


SEAM = "q2_scheduled_precollect"


def _seam_specs():
    return [{"kind": "expr", "text": "(r1.CRSArrTime + 100) <= r2.CRSDepTime",
             "left_column": "r1.CRSArrTime", "right_column": "r2.CRSDepTime"}]


@pytest.mark.route_engaged("q2-scheduled-precollect")
def test_explain_pin_serves_the_seam_on_the_cpu_target():
    from graphistry.tests.compute.gfql.engagement import assert_fast_path

    gfql_clear_caches()
    assert_fast_path(_graph(), _q(), SEAM, served=True, engine="polars")


@pytest.mark.route_engaged("q2-scheduled-precollect")
def test_explain_pin_declines_the_seam_under_the_gpu_target():
    """The pre-collect seam is CPU-only: under the GPU target it declines with its own
    reason (and never builds the host-side filter), shown through the explain seam."""
    from graphistry.compute.gfql.index.api import index_trace
    from graphistry.compute.gfql.lazy import ExecutionTarget, target_mode
    from graphistry.compute.gfql.lazy.engine.polars import row_pipeline as rp

    state = pl.LazyFrame({"r1.CRSArrTime": [1, 2], "r2.CRSDepTime": [5, 5]})
    with target_mode(ExecutionTarget.GPU), index_trace() as steps:
        out = rp._apply_pre_collect_predicates(state, _seam_specs())
    assert out is None
    seam = [s for s in steps if s.get("seam") == SEAM]
    assert seam and seam[-1]["served"] is False
    assert "GPU target" in seam[-1]["reason"]


@pytest.mark.route_engaged("q2-scheduled-precollect")
def test_explain_pin_declines_each_unlowerable_spec_with_its_own_reason():
    from graphistry.compute.gfql.index.api import index_trace
    from graphistry.compute.gfql.lazy.engine.polars import row_pipeline as rp

    float_state = pl.LazyFrame({"r1.CRSArrTime": [1.0], "r2.CRSDepTime": [5.0]})
    with index_trace() as steps:
        assert rp._apply_pre_collect_predicates(float_state, _seam_specs()) is None
    seam = [s for s in steps if s.get("seam") == SEAM]
    assert seam[-1]["served"] is False and "not Int64" in seam[-1]["reason"]

    with index_trace() as steps:
        assert rp._apply_pre_collect_predicates(float_state, []) is None
    assert [s for s in steps if s.get("seam") == SEAM] == []


@pytest.mark.skipif(
    not __import__("graphistry.tests.gpu_lanes", fromlist=["POLARS_GPU_LANE"]).POLARS_GPU_LANE,
    reason="requires TEST_POLARS_GPU=1 and cudf-polars",
)
def test_polars_gpu_query_declines_the_seam(monkeypatch):
    """Under engine='polars-gpu' the seam declines: applied stays empty and the explain
    seam records served=False with the GPU-target reason."""
    from graphistry.compute.gfql.index.api import index_trace
    from graphistry.compute.gfql.lazy import ExecutionTarget, target_mode
    from graphistry.compute.gfql.lazy.engine.polars import row_pipeline as rp

    applied = []
    orig = rp._apply_pre_collect_predicates

    def spy(joined_state, specs):
        out = orig(joined_state, specs)
        if out is not None:
            applied.append(True)
        return out

    monkeypatch.setattr(rp, "_apply_pre_collect_predicates", spy)
    gfql_clear_caches()
    try:
        with target_mode(ExecutionTarget.GPU), index_trace() as steps:
            out = _graph().gfql(_q(), engine="polars-gpu")._nodes
    finally:
        monkeypatch.setattr(rp, "_apply_pre_collect_predicates", orig)
    if hasattr(out, "collect"):
        out = out.collect()
    assert applied == [], "pre-collect seam must decline under the GPU target"
    seam = [s for s in steps if s.get("seam") == SEAM]
    assert seam and seam[-1]["served"] is False and "GPU target" in seam[-1]["reason"]


@pytest.mark.route_engaged("q2-scheduled-precollect")
def test_explain_shows_the_pre_collect_filter_only_when_engaged():
    """Engagement is asserted through the explain pin, not plan text.

    Polars 2.2 fuses the seam filter into the inner join, so the pre-collect filter does
    not appear as its own FILTER line in the plan; the ``q2_scheduled_precollect`` seam
    records the served/declined decision on every version.
    """
    from graphistry.tests.compute.gfql.engagement import assert_fast_path, fast_path_decisions

    gfql_clear_caches()
    with routes_off(["polars-row-finish-aggregate"]):
        assert_fast_path(_graph(), _q(), "q2_scheduled_precollect", served=True, engine="polars")
    gfql_clear_caches()
    with routes_off(["polars-row-finish-aggregate"]):
        with routes_off(["q2-scheduled-precollect"]):
            off_seen = fast_path_decisions(_graph(), _q(), engine="polars")
    # with the route off the seam stub returns None: the seam is absent or declined
    assert off_seen.get("q2_scheduled_precollect") in (None, False)


@pytest.mark.parametrize("after", [None, "NOT ((r1.t + 0) <= r2.t)", "(r1.t + 0) <= r2.t OR r1.t > 0", "(r1.t + 0) <= r2.t"],
                         ids=["no-where", "negated", "disjunction", "carried"])
def test_a_hint_no_following_where_rows_carries_never_filters(after):
    """The hint only filters early: a hand-written chain must answer on Polars what it answers on pandas."""
    import pandas as pd
    from graphistry.compute.ast import call, e_forward, n, serialize_binding_ops

    nodes = pd.DataFrame({"id": [1, 2, 3, 4]})
    edges = pd.DataFrame({"s": [1, 2, 3], "d": [2, 3, 4], "t": [5, 1, 9]})
    ops = serialize_binding_ops([n(name="a"), e_forward(name="r1"), n(name="b"), e_forward(name="r2"), n(name="c")])
    hint = [{"kind": "expr", "text": "(r1.t + 0) <= r2.t", "left_column": "r1.t", "right_column": "r2.t"}]
    chain = [call("rows", {"binding_ops": ops, "pre_collect_predicates": hint})]
    if after is not None:
        chain.append(call("where_rows", {"expr": after}))
    pandas = graphistry.nodes(nodes, "id").edges(edges, "s", "d").gfql(chain)._nodes
    polars = graphistry.nodes(pl.from_pandas(nodes), "id").edges(pl.from_pandas(edges), "s", "d").gfql(
        chain, engine="polars")._nodes
    assert sorted((r["r1.t"], r["r2.t"]) for r in polars.to_dicts()) == sorted(zip(pandas["r1.t"], pandas["r2.t"]))


def test_a_hint_on_a_rows_call_without_binding_ops_is_ignored():
    """``rows()`` alone has no aliases to check the hint against: it answers, it does not raise."""
    from graphistry.compute.ast import call

    hint = [{"kind": "expr", "text": "(r1.t + 0) <= r2.t", "left_column": "r1.t", "right_column": "r2.t"}]
    g = graphistry.nodes(pl.DataFrame({"id": [1, 2]}), "id").edges(pl.DataFrame({"s": [1], "d": [2]}), "s", "d")
    plain = g.gfql([call("rows", {"table": "edges"})], engine="polars")._nodes
    hinted = g.gfql([call("rows", {"table": "edges", "pre_collect_predicates": hint})], engine="polars")._nodes
    assert plain.height == 1 and hinted.rows() == plain.rows()


def _hinted_query(where):
    from graphistry.compute.ast import call, e_forward, n
    from graphistry.compute.chain import serialize_binding_ops

    ops = [n(name="s"), e_forward(name="a"), n(name="m"), e_forward(name="b"), n(name="t")]
    hint = [{"kind": "expr", "text": "a.x + 1 <= b.x", "left_column": "a.x", "right_column": "b.x"}]
    return [call("rows", {"binding_ops": serialize_binding_ops(ops), "pre_collect_predicates": hint}),
            call("where_rows", {"expr": where})]


def _one_path_graph():
    nodes = pl.DataFrame({"id": [1, 2, 3]})
    edges = pl.DataFrame({"s": [1, 2], "d": [2, 3], "f": [1, 0], "g": [0, 0], "x": [10, 0]})
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


_NOT_REQUIRED = [
    "a.f = 1 OR a.g = 2 AND a.x + 1 <= b.x",
    "a.x + 1 <= b.x AND a.g = 2 OR a.f = 1",
    "CASE WHEN a.g = 2 AND a.x + 1 <= b.x AND a.g = 3 THEN false ELSE true END",
]


@pytest.mark.parametrize("where", _NOT_REQUIRED, ids=["or-before", "or-after", "case"])
def test_a_hand_written_hint_the_where_does_not_require_drops_no_row(where):
    out = _one_path_graph().gfql(_hinted_query(where), engine="polars")._nodes
    assert out.height == 1


@pytest.mark.route_engaged("q2-scheduled-precollect")
@pytest.mark.parametrize("where,served", [("a.f = 1 AND a.x + 1 <= b.x", True)] + [(w, False) for w in _NOT_REQUIRED],
                         ids=["required", "or-before", "or-after", "case"])
def test_only_a_hint_the_where_requires_is_applied(where, served):
    from graphistry.tests.compute.gfql.engagement import assert_fast_path

    assert_fast_path(_one_path_graph(), _hinted_query(where), "q2_scheduled_precollect", served=served, engine="polars")
