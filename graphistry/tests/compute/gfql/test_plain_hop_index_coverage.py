"""#3224: an index that cannot serve a step must not take it off the plain single-hop lane. No skips.

The lane records no trace step, so it is watched directly. Edges: 0->1, 0->2, 3->0, 0->4, 4->0, 2->5.
Either direction from 0: 1, 2, 3, 4.
"""
import pytest

pytest.importorskip("polars")
pytestmark = pytest.mark.route_engaged("polars-plain")

import graphistry
from graphistry.compute.gfql.lazy.engine.polars import chain as polars_chain

EDGES = [(0, 1), (0, 2), (3, 0), (0, 4), (4, 0), (2, 5)]
PATTERNS = {"either": "-[e]-", "out": "-[e]->", "in": "<-[e]-"}
WANT = {"either": [1, 2, 3, 4], "out": [1, 2, 4], "in": [3, 4]}


def graph():
    import polars as pl

    nodes = pl.DataFrame({"id": [0, 1, 2, 3, 4, 5], "kind": ["s", "a", "a", "b", "b", "b"]})
    edges = pl.DataFrame({"src": [s for s, _ in EDGES], "dst": [d for _, d in EDGES], "type": ["F"] * len(EDGES)})
    return graphistry.nodes(nodes, "id").edges(edges, "src", "dst")


def node_id(g):
    return g.create_index("node_id", engine="polars")


INDEXES = {  # name: (build, directions a resident adjacency can serve)
    "none": (lambda g: g, set()),
    "node property only": (lambda g: g.create_index("node_prop", column="kind", engine="polars"), set()),
    "forward and typed": (
        lambda g: node_id(g).gfql_index_edges("forward", engine="polars", type_column="type", type_values=["F"]),
        {"out"}),
    "reverse": (lambda g: node_id(g).create_index("edge_in_adj", engine="polars"), {"in"}),
    "both": (lambda g: node_id(g).gfql_index_edges("both", engine="polars"), {"out", "in", "either"}),
}


def run(g, query, monkeypatch, **kwargs):
    real = polars_chain._plain_single_hop_polars
    served = []

    def spy(*args, **kwargs):
        result = real(*args, **kwargs)
        served.append(result is not None)
        return result

    monkeypatch.setattr(polars_chain, "_plain_single_hop_polars", spy)
    out = g.gfql(query, engine="polars", **kwargs)._nodes
    monkeypatch.setattr(polars_chain, "_plain_single_hop_polars", real)
    return out, any(served)


@pytest.mark.parametrize("direction", sorted(PATTERNS))
@pytest.mark.parametrize("name", sorted(INDEXES))
def test_counts_and_rows_match_and_only_a_covering_index_takes_over(monkeypatch, name, direction):
    build, covered = INDEXES[name]
    head = "MATCH (a {id: 0})" + PATTERNS[direction] + "(b) "
    count, _ = run(build(graph()), head + "RETURN count(DISTINCT b.id) AS n", monkeypatch)
    rows, lane = run(build(graph()), head + "RETURN b.id AS v ORDER BY v", monkeypatch)
    assert count["n"].to_list() == [len(set(WANT[direction]))], (name, direction, count)
    assert sorted(set(rows["v"].to_list())) == WANT[direction], (name, direction, rows)
    plain, _ = run(graph(), head + "RETURN b.id AS v ORDER BY v", monkeypatch)
    assert rows.rows() == plain.rows() and rows.dtypes == plain.dtypes, (rows, plain)
    if direction in covered:
        assert not lane, (name, direction, "the index should serve")


@pytest.mark.parametrize("name", ["forward and typed", "reverse"])
def test_the_lane_serves_an_uncovered_either_direction_step(monkeypatch, name):
    _, lane = run(INDEXES[name][0](graph()), "MATCH (a {id: 0})-[e]-(b) RETURN count(DISTINCT b.id) AS n", monkeypatch)
    assert lane, name


def test_a_filter_index_still_defers_the_lane(monkeypatch):
    g = INDEXES["node property only"][0](graph())
    _, lane = run(g, "MATCH (a {id: 0})-[e]-(b) RETURN count(DISTINCT b.id) AS n", monkeypatch)
    assert not lane


@pytest.mark.parametrize("policy", ["auto", "force"])
def test_auto_and_force_are_unchanged(monkeypatch, policy):
    g = INDEXES["forward and typed"][0](graph())
    out, lane = run(g, "MATCH (a {id: 0})-[e]-(b) RETURN count(DISTINCT b.id) AS n", monkeypatch, index_policy=policy)
    assert out["n"].to_list() == [4] and not lane


def _explain_state(case: str):
    import pandas as pd
    import polars as pl

    g = graph()
    if case == "none":
        return g
    if case == "property":
        return g.create_index("node_prop", column="kind", engine="polars")
    if case == "one side":
        return node_id(g).create_index("edge_out_adj", engine="polars")
    if case == "stale":
        indexed = node_id(g).gfql_index_edges("both", engine="polars")
        new_edges = pl.DataFrame(
            {"src": [s for s, _ in EDGES], "dst": [d for _, d in EDGES], "type": ["G"] * len(EDGES)}
        )
        return indexed.edges(new_edges, "src", "dst")
    if case == "foreign":
        from graphistry.plotter import Plotter
        nodes_pd = pd.DataFrame({"id": [0, 1, 2, 3, 4, 5], "kind": ["s", "a", "a", "b", "b", "b"]})
        edges_pd = pd.DataFrame({"src": [s for s, _ in EDGES], "dst": [d for _, d in EDGES], "type": ["F"] * len(EDGES)})
        g_pd = graphistry.nodes(nodes_pd, "id").edges(edges_pd, "src", "dst")
        assert isinstance(g_pd, Plotter)
        g_pd = g_pd.gfql_index_edges("both", engine="pandas")
        from graphistry.compute.gfql.index import get_registry, set_registry
        return set_registry(g, get_registry(g_pd))
    raise ValueError(case)


_POLICY_MATRIX = {
    ("foreign", "default"): (True, False, "engine_mismatch"),
    ("foreign", "use"): (True, False, "engine_mismatch"),
    ("foreign", "auto"): (False, False, "not_index_coverable"),
    ("foreign", "off"): (True, False, "policy_off"),
    ("stale", "default"): (True, False, "not_index_coverable"),
    ("stale", "use"): (True, False, "not_index_coverable"),
    ("stale", "auto"): (False, False, "not_index_coverable"),
    ("stale", "off"): (True, False, "policy_off"),
    ("one side", "default"): (True, False, "not_index_coverable"),
    ("one side", "use"): (True, False, "not_index_coverable"),
    ("one side", "auto"): (False, False, "not_index_coverable"),
    ("one side", "off"): (True, False, "policy_off"),
    ("property", "default"): (False, False, "not_index_coverable"),
    ("property", "use"): (False, False, "not_index_coverable"),
    ("property", "auto"): (False, False, "not_index_coverable"),
    ("property", "off"): (True, False, "policy_off"),
    ("none", "default"): (True, False, None),
    ("none", "use"): (True, False, None),
    ("none", "auto"): (True, False, None),
    ("none", "off"): (True, False, "policy_off"),
}


@pytest.mark.route_engaged("index-hop")
@pytest.mark.parametrize(("case", "policy"), sorted(_POLICY_MATRIX))
def test_plain_hop_policy_and_explain_matrix(monkeypatch, case, policy):
    from graphistry.compute.ast import e_undirected, n

    want_lane, want_used, want_code = _POLICY_MATRIX[(case, policy)]
    g = _explain_state(case)
    ops = [n({"id": 0}), e_undirected(), n()]
    kw = {} if policy == "default" else {"index_policy": policy}

    real = polars_chain._plain_single_hop_polars
    served = []

    def spy(*args, **kwargs):
        result = real(*args, **kwargs)
        served.append(result is not None)
        return result

    monkeypatch.setattr(polars_chain, "_plain_single_hop_polars", spy)
    res = g.gfql(ops, engine="polars", **kw)
    monkeypatch.setattr(polars_chain, "_plain_single_hop_polars", real)

    assert sorted(res._nodes["id"].to_list()) == [0, 1, 2, 3, 4]
    assert any(served) is want_lane, (case, policy, served)

    report = g.gfql_explain(ops, engine="polars", **kw)
    assert report["error"] is None, report
    assert report["used_index"] is want_used, (case, policy, report)
    assert report["decision_code"] == want_code, (case, policy, report)
    hop_steps = [s for s in report.get("steps", []) if s.get("op") == "hop"]
    if want_lane:
        want_hop_count = 0 if (policy == "off" or case == "none") else 1
        assert len(hop_steps) == want_hop_count, (case, policy, hop_steps)


@pytest.mark.route_engaged("index-hop")
@pytest.mark.parametrize("direction", ["forward", "reverse", "undirected"])
@pytest.mark.parametrize("side", ["out-only", "in-only", "both"])
@pytest.mark.parametrize("state", ["foreign", "stale"])
def test_direction_side_engine_state_matrix(direction, side, state):
    import pandas as pd
    import polars as pl
    from graphistry.compute.ast import e_forward, e_reverse, e_undirected, n
    from graphistry.compute.gfql.index import get_registry, set_registry

    g = graph()
    if state == "foreign":
        nodes_pd = pd.DataFrame({"id": [0, 1, 2, 3, 4, 5], "kind": ["s", "a", "a", "b", "b", "b"]})
        edges_pd = pd.DataFrame({"src": [s for s, _ in EDGES], "dst": [d for _, d in EDGES], "type": ["F"] * len(EDGES)})
        g_pd = graphistry.nodes(nodes_pd, "id").edges(edges_pd, "src", "dst")
        if side == "out-only":
            g_pd = g_pd.create_index("edge_out_adj", engine="pandas")
        elif side == "in-only":
            g_pd = g_pd.create_index("edge_in_adj", engine="pandas")
        else:
            g_pd = g_pd.gfql_index_edges("both", engine="pandas")
        g = set_registry(g, get_registry(g_pd))
    else:
        if side == "out-only":
            g = node_id(g).create_index("edge_out_adj", engine="polars")
        elif side == "in-only":
            g = node_id(g).create_index("edge_in_adj", engine="polars")
        else:
            g = node_id(g).gfql_index_edges("both", engine="polars")
        new_edges = pl.DataFrame(
            {"src": [s for s, _ in EDGES], "dst": [d for _, d in EDGES], "type": ["G"] * len(EDGES)}
        )
        g = g.edges(new_edges, "src", "dst")

    edge_op = {"forward": e_forward(), "reverse": e_reverse(), "undirected": e_undirected()}[direction]
    ops = [n({"id": 0}), edge_op, n()]
    report = g.gfql_explain(ops, engine="polars")
    assert report["error"] is None and report["used_index"] is False
    hop_steps = [s for s in report.get("steps", []) if s.get("op") == "hop"]
    assert len(hop_steps) == 1, (direction, side, state, hop_steps)

    # Foreign matches requested direction when that side is resident; directed seeded-index
    # reports index_path_unavailable otherwise while undirected single-pass reports not_index_coverable.
    covers_dir = (
        side == "both"
        or direction == "undirected"
        or (direction == "forward" and side == "out-only")
        or (direction == "reverse" and side == "in-only")
    )
    fallback_code = "not_index_coverable" if direction == "undirected" else "index_path_unavailable"
    want_code = "engine_mismatch" if (state == "foreign" and covers_dir) else fallback_code
    assert report["decision_code"] == want_code, (direction, side, state, report)


@pytest.mark.route_engaged("index-hop")
def test_seeded_index_emits_single_decision_and_record_unused_adjacency_guards(monkeypatch):
    from graphistry.Engine import Engine
    from graphistry.compute.ast import e_forward, n
    from graphistry.compute.gfql.index import api as index_api
    from graphistry.compute.gfql.index import coverage as index_coverage

    # Seeded-index plain shape (directed forward with filter on seed, resident foreign out-adj) emits exactly 1 hop decision.
    g_foreign = _explain_state("foreign")
    report = g_foreign.gfql_explain([n({"id": 0}), e_forward(), n()], engine="polars")
    hop_steps = [s for s in report.get("steps", []) if s.get("op") == "hop"]
    assert len(hop_steps) == 1, hop_steps
    assert report["decision_code"] == "engine_mismatch"

    # Unit checks for index_may_serve_hop policy + coverage gating.
    g_none = graph()
    g_one = _explain_state("one side")
    assert not index_coverage.index_may_serve_hop(g_none, "undirected", Engine.POLARS)
    assert index_coverage.index_may_serve_hop(index_api.with_index_policy(g_none, "force"), "undirected", Engine.POLARS)
    assert not index_coverage.index_may_serve_hop(index_api.with_index_policy(g_none, "auto"), "undirected", Engine.POLARS)
    assert index_coverage.index_may_serve_hop(index_api.with_index_policy(g_one, "auto"), "undirected", Engine.POLARS)
    assert not index_coverage.index_may_serve_hop(index_api.with_index_policy(g_one, "off"), "forward", Engine.POLARS)
    assert index_coverage.index_may_serve_hop(g_one, "forward", Engine.POLARS)
    assert not index_coverage.index_may_serve_hop(g_one, "undirected", Engine.POLARS)

    # Unit checks for record_unused_adjacency: inactive trace, policy_off, missing adjacency, dedupe, and empty mismatch string.
    index_coverage.record_unused_adjacency(g_foreign, "undirected", Engine.POLARS)  # no active trace -> no-op

    with index_api.index_trace() as steps:
        index_coverage.record_unused_adjacency(g_none, "undirected", Engine.POLARS)  # no adjacency -> no-op
        assert steps == []

        g_off = index_api.with_index_policy(g_foreign, "off")
        index_coverage.record_unused_adjacency(g_off, "undirected", Engine.POLARS)
        assert steps == []

        # Empty/whitespace mismatch string normalizes to not_index_coverable (never engine_mismatch with fallback reason).
        for empty_val in (None, "", "   "):
            steps.clear()
            monkeypatch.setattr(index_api, "_engine_mismatch_reason", lambda *a, _v=empty_val, **k: _v)
            index_coverage.record_unused_adjacency(g_foreign, "undirected", Engine.POLARS)
            assert len(steps) == 1
            assert steps[0]["decision_code"] == "not_index_coverable"
            assert steps[0]["decision_reason"] == "query not index-coverable"

        # Non-empty mismatch string yields engine_mismatch; second call is deduped by min_step_index.
        steps.clear()
        monkeypatch.setattr(index_api, "_engine_mismatch_reason", lambda *a, **k: "resident mismatch -> scan")
        index_coverage.record_unused_adjacency(g_foreign, "undirected", Engine.POLARS, min_step_index=0)
        index_coverage.record_unused_adjacency(g_foreign, "undirected", Engine.POLARS, min_step_index=0)
        assert len(steps) == 1
        assert steps[0]["decision_code"] == "engine_mismatch"
        assert steps[0]["decision_reason"] == "resident mismatch -> scan"


@pytest.mark.route_engaged("index-hop", "polars-seeded")
def test_record_unused_adjacency_per_hop_dedupe_inactive_and_real_reasons(monkeypatch):
    from graphistry.Engine import Engine
    from graphistry.compute.ast import e_forward, e_undirected, n
    from graphistry.compute.gfql.index import api as index_api
    from graphistry.compute.gfql.index import coverage as index_coverage

    g_foreign = _explain_state("foreign")
    g_stale = _explain_state("stale")
    g_one = _explain_state("one side")

    # Inactive trace (None) and empty-list guard: _record is never called.
    recorded_calls = []
    real_record = index_api._record

    def spy_record(step):
        recorded_calls.append(step)
        return real_record(step)

    monkeypatch.setattr(index_api, "_record", spy_record)
    assert index_api._get_trace_steps() is None and not index_api._trace_active()
    index_coverage.record_unused_adjacency(g_foreign, "undirected", Engine.POLARS)
    assert index_api._get_trace_steps() is None and recorded_calls == []

    # Non-monkeypatched real _engine_mismatch_reason paths + per-(direction, engine) dedupe + pre-existing trace entry isolation.
    with index_api.index_trace() as steps:
        index_coverage.record_unused_adjacency(g_foreign, "forward", Engine.POLARS, min_step_index=0)
        index_coverage.record_unused_adjacency(g_foreign, "forward", Engine.POLARS, min_step_index=0)  # duplicate -> suppressed
        index_coverage.record_unused_adjacency(g_foreign, "reverse", Engine.POLARS, min_step_index=0)  # distinct direction -> kept
        # Pre-existing trace entry before a subsequent chain run (min_step_index=len(steps)) still records the new hop.
        prior_len = len(steps)
        index_coverage.record_unused_adjacency(g_foreign, "forward", Engine.POLARS, min_step_index=prior_len)
        index_coverage.record_unused_adjacency(g_foreign, "forward", Engine.POLARS, min_step_index=prior_len)  # suppressed in new slice
        assert len(steps) == 3
        assert [s["direction"] for s in steps] == ["forward", "reverse", "forward"]
        assert all(
            s["engine"] == "polars" and s["decision_code"] == "engine_mismatch" and "pandas" in s["decision_reason"]
            for s in steps
        )

        # Two consecutive undirected hops inside one shared index_trace both emit their hop decision.
        steps.clear()
        g_foreign.gfql([n({"id": 0}), e_undirected(), n()], engine="polars")
        g_foreign.gfql([n({"id": 0}), e_undirected(), n()], engine="polars")
        hop_steps = [s for s in steps if s.get("op") == "hop"]
        assert len(hop_steps) == 2 and all(s["decision_code"] == "engine_mismatch" for s in hop_steps)

        steps.clear()
        index_coverage.record_unused_adjacency(g_stale, "undirected", Engine.POLARS, min_step_index=0)
        assert len(steps) == 1 and steps[0]["engine"] == "polars" and steps[0]["decision_code"] == "not_index_coverable"

        steps.clear()
        index_coverage.record_unused_adjacency(g_one, "undirected", Engine.POLARS, min_step_index=0)
        assert len(steps) == 1 and steps[0]["engine"] == "polars" and steps[0]["decision_code"] == "not_index_coverable"

    # Plain non-hop chains with resident foreign adjacency must NOT emit hop steps (pins isinstance(ops[1], ASTEdge) guard).
    for non_hop_ops in ([n({"id": 0})], [n({"id": 0}), n()]):
        non_hop_report = g_foreign.gfql_explain(non_hop_ops, engine="polars")
        assert non_hop_report["error"] is None
        assert [s for s in non_hop_report.get("steps", []) if s.get("op") == "hop"] == []

    # Seeded-index directed forward across foreign/stale/in-only/out-only x default/use/auto/off.
    # Note: seeded-index calls maybe_index_hop (which records 1 policy_off step when policy=='off'), whereas
    # undirected single-pass skips maybe_index_hop and record_unused_adjacency returns early on 'off' (0 hop steps).
    g_in_only = node_id(graph()).create_index("edge_in_adj", engine="polars")
    for case, g_case, expected_active_code, expected_used in (
        ("foreign", g_foreign, "engine_mismatch", False),
        ("stale", g_stale, "index_path_unavailable", False),
        ("in-only", g_in_only, "index_path_unavailable", False),
        ("out-only", g_one, "index_selected", True),
    ):
        for policy in ("default", "use", "auto", "off"):
            kw = {} if policy == "default" else {"index_policy": policy}
            report = g_case.gfql_explain([n({"id": 0}), e_forward(), n()], engine="polars", **kw)
            hop_steps = [s for s in report.get("steps", []) if s.get("op") == "hop"]
            if policy == "off":
                assert len(hop_steps) == 1 and hop_steps[0]["decision_code"] == "policy_off" and report["decision_code"] == "policy_off", (case, policy, report)
            elif policy == "auto":
                assert report["error"] is None and len(hop_steps) >= 1, (case, policy, report)
            else:
                assert len(hop_steps) == 1 and report["used_index"] is expected_used and report["decision_code"] == expected_active_code, (case, policy, report)
