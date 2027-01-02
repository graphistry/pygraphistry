"""Tests for GFQL physical indexes (pay-as-you-go seeded-traversal acceleration).

Behavioral / differential: the index fast path must return the SAME subgraph as
the scan/join path. Engine-parametrized (pandas/cudf/polars/polars-gpu) with
importorskip so GPU lanes run only where available.
"""
import importlib
from copy import copy

import numpy as np
import pandas as pd
import pytest

import graphistry
from graphistry.compute.ast import n, e_forward, e_reverse
from graphistry.compute.gfql.index.api import _engine_mismatch_reason, maybe_index_hop
from graphistry.compute.gfql.index import (
    CreateIndex, DropIndex, ShowIndexes, index_op_from_json, parse_index_ddl,
    get_registry,
)


def _engines():
    out = ["pandas"]
    try:
        import cudf  # noqa
        out.append("cudf")
    except Exception:
        pass
    try:
        import polars  # noqa
        out.append("polars")
        try:
            # `cudf_polars`, NOT `cudf`: engine='polars-gpu' is the cudf_polars GPU collect
            # target and raises `ImportError: GFQL engine='polars-gpu' requires the RAPIDS
            # cudf_polars stack` without it. Gating on `cudf` FABRICATED 20 failures on every
            # box that has cuDF but not cudf_polars — a real configuration, and the failures
            # are indistinguishable from product breakage. CI never caught it because its
            # polars lane installs neither, so the parameter simply did not exist there.
            import cudf_polars  # noqa
            out.append("polars-gpu")
        except Exception:
            pass
    except Exception:
        pass
    return out


ENGINES = _engines()


@pytest.fixture(scope="module")
def graph():
    rng = np.random.default_rng(0)
    n_nodes, deg = 2000, 6
    m = n_nodes * deg
    edf = pd.DataFrame({"src": rng.integers(0, n_nodes, m), "dst": rng.integers(0, n_nodes, m)})
    ndf = pd.DataFrame({"id": np.arange(n_nodes), "lab": rng.integers(0, 4, n_nodes)})
    return graphistry.nodes(ndf, "id").edges(edf, "src", "dst")


def _sig(g):
    def topd(df):
        mod = type(df).__module__
        return df.to_pandas() if ("cudf" in mod or "polars" in mod) else df
    nn = topd(g._nodes)
    ee = topd(g._edges)
    nodes = sorted(nn["id"].tolist())
    edges = sorted(map(tuple, ee[["src", "dst"]].itertuples(index=False, name=None)))
    return nodes, edges


SCENARIOS = [
    dict(hops=1, direction="forward"),
    dict(hops=1, direction="reverse"),
    dict(hops=1, direction="undirected"),
    dict(hops=2, direction="forward"),
    dict(hops=2, direction="undirected"),
    dict(hops=1, direction="forward", return_as_wave_front=True),
    dict(hops=2, direction="forward", return_as_wave_front=True),
    dict(hops=3, direction="forward"),
]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("sc", SCENARIOS)
def test_index_parity_vs_scan(graph, engine, sc):
    seeds = pd.DataFrame({"id": [0, 1, 2, 7, 42, 100]})
    gi = graph.gfql_index_all(engine=engine)
    base = graph.hop(nodes=seeds, engine=engine, **sc)
    idx = gi.hop(nodes=seeds, engine=engine, **sc)
    assert _sig(base) == _sig(idx)


@pytest.mark.parametrize("engine", ENGINES)
def test_create_show_drop(graph, engine):
    g = graph.create_index("edge_out_adj", engine=engine)
    g = g.create_index("edge_in_adj", engine=engine)
    si = g.show_indexes()
    assert set(si["kind"]) == {"edge_out_adj", "edge_in_adj"}
    g2 = g.drop_index("edge_in_adj")
    assert set(g2.show_indexes()["kind"]) == {"edge_out_adj"}
    g3 = g2.drop_index()  # drop all
    assert g3.show_indexes().shape[0] == 0


def test_cypher_ddl_recognizer():
    assert isinstance(parse_index_ddl("CREATE GFQL INDEX FOR edge_out_adj"), CreateIndex)
    assert parse_index_ddl("CREATE GFQL INDEX pk FOR node_id ON id").column == "id"
    assert isinstance(parse_index_ddl("DROP GFQL INDEX FOR edge_in_adj"), DropIndex)
    assert isinstance(parse_index_ddl("SHOW GFQL INDEXES"), ShowIndexes)
    assert parse_index_ddl("MATCH (a) RETURN a") is None
    with pytest.raises(ValueError):
        parse_index_ddl("CREATE GFQL INDEX FOR bogus_kind")


def test_cypher_ddl_regexes_are_lazy(monkeypatch):
    import graphistry.compute.gfql.index.cypher_ddl as ddl

    real_compile = ddl.re.compile
    calls = []

    def tracking_compile(*args, **kwargs):
        calls.append(args[0])
        return real_compile(*args, **kwargs)

    monkeypatch.setattr(ddl.re, "compile", tracking_compile)
    ddl = importlib.reload(ddl)

    assert calls == []
    assert ddl.looks_like_index_ddl("CREATE GFQL INDEX FOR edge_out_adj")
    assert len(calls) == 1
    assert ddl.parse_index_ddl("SHOW GFQL INDEXES") == ShowIndexes()
    assert len(calls) == 5
    assert isinstance(ddl.parse_index_ddl("DROP GFQL INDEX FOR edge_in_adj"), DropIndex)
    assert len(calls) == 5


def test_cypher_ddl_via_gfql(graph):
    g = graph.gfql("CREATE GFQL INDEX FOR edge_out_adj")
    assert get_registry(g).has("edge_out_adj")
    si = g.gfql("SHOW GFQL INDEXES")
    assert si.shape[0] == 1
    g2 = g.gfql("DROP GFQL INDEX FOR edge_out_adj")
    assert g2.show_indexes().shape[0] == 0


def test_wire_roundtrip(graph):
    op = CreateIndex(kind="edge_out_adj")
    assert index_op_from_json(op.to_json()) == op
    g = graph.gfql({"type": "CreateIndex", "kind": "edge_out_adj"})
    assert get_registry(g).has("edge_out_adj")
    show = g.gfql({"type": "ShowIndexes"})
    assert show.shape[0] == 1

def test_node_prop_ddl_and_wire_surfaces(graph):
    """The property index must be reachable from all three surfaces (review of #1777):
    Python, Cypher DDL, and the JSON wire protocol — including targeted drops."""
    from graphistry.compute.gfql.index import NODE_PROP

    # Cypher DDL
    assert parse_index_ddl("CREATE GFQL INDEX FOR node_prop ON lab").column == "lab"
    g = graph.gfql("CREATE GFQL INDEX FOR node_prop ON lab")
    assert get_registry(g).node_prop_cols() == ("lab",)
    assert g.gfql("SHOW GFQL INDEXES").shape[0] == 1

    # JSON wire, incl. a second column, then a TARGETED drop of just one of them
    g = g.gfql({"type": "CreateIndex", "kind": "node_prop", "column": "id"})
    assert get_registry(g).node_prop_cols() == ("id", "lab")
    g2 = g.gfql({"type": "DropIndex", "kind": "node_prop", "column": "lab"})
    assert get_registry(g2).node_prop_cols() == ("id",)

    # kind-wide drop, and idempotent re-create of a still-valid resident index
    assert get_registry(g.gfql({"type": "DropIndex", "kind": "node_prop"})).node_prop_cols() == ()
    again = g.gfql({"type": "CreateIndex", "kind": "node_prop", "column": "id"})
    assert get_registry(again).node_props["id"] is get_registry(g).node_props["id"]


def test_node_prop_drop_resident_does_not_raise(graph):
    """`has()` only knows kind-keyed indexes, so a resident property index must not
    report itself missing (review of #1777)."""
    g = graph.gfql("CREATE GFQL INDEX FOR node_prop ON lab")
    assert get_registry(g.gfql("DROP GFQL INDEX FOR node_prop")).node_prop_cols() == ()
    with pytest.raises(ValueError):
        graph.gfql("DROP GFQL INDEX FOR node_prop")  # none resident, no IF EXISTS
    assert graph.gfql("DROP GFQL INDEX IF EXISTS FOR node_prop") is not None


def test_node_prop_drop_by_name(graph):
    """A custom-named property index resolves by name, like the kind-keyed ones."""
    g = graph.create_index("node_prop", column="lab", name="by_lab")
    assert get_registry(g).node_props["lab"].name == "by_lab"
    assert get_registry(g.gfql("DROP GFQL INDEX by_lab")).node_prop_cols() == ()


def test_create_rebuilds_stale_resident_index():
    g = graphistry.edges(pd.DataFrame({"src": [0, 1], "dst": [1, 2]}), "src", "dst").materialize_nodes()
    gi = g.gfql("CREATE GFQL INDEX FOR edge_out_adj")
    assert bool(gi.show_indexes().iloc[0]["valid"]) is True

    g2 = gi.edges(pd.DataFrame({"src": [2, 3, 4], "dst": [3, 4, 5]}), "src", "dst")
    assert bool(g2.show_indexes().iloc[0]["valid"]) is False

    g3 = g2.gfql("CREATE GFQL INDEX FOR edge_out_adj")
    row = g3.show_indexes().iloc[0]
    assert bool(row["valid"]) is True
    assert int(row["n_rows"]) == 3

    g4 = g2.gfql({"type": "CreateIndex", "kind": "edge_out_adj"})
    row = g4.show_indexes().iloc[0]
    assert bool(row["valid"]) is True
    assert int(row["n_rows"]) == 3


def test_invalid_index_policy_raises(graph):
    chain = [n({"id": 0}), e_forward(hops=1)]
    with pytest.raises(ValueError, match="index_policy"):
        graph.gfql(chain, index_policy="bogus")
    with pytest.raises(ValueError, match="index_policy"):
        graph.gfql(chain, index_policy="")
    with pytest.raises(ValueError, match="index_policy"):
        graph.gfql_explain(chain, index_policy="bogus")

    # Documented values remain accepted.
    graph.gfql(chain, index_policy="off")
    graph.gfql_explain(chain, index_policy="use")


@pytest.mark.route_engaged("index-hop")
@pytest.mark.parametrize("engine", ENGINES)
def test_index_policy_force_and_explain(graph, engine):
    chain = [n({"id": 0}), e_forward(hops=1)]
    rep_off = graph.gfql_explain(chain, index_policy="off", engine=engine)
    assert rep_off["used_index"] is False
    assert rep_off["decision_code"] == "policy_off"
    assert rep_off["decision_reason"] == "policy=off"
    rep_force = graph.gfql_explain(chain, index_policy="force", engine=engine)
    assert rep_force["used_index"] is True
    assert rep_force["decision_code"] == "index_selected"
    # results identical regardless of policy
    r_scan = graph.gfql(chain, engine=engine)
    r_force = graph.gfql(chain, index_policy="force", engine=engine)
    assert _sig(r_scan) == _sig(r_force)
    assert rep_force["error"] is None


def test_maybe_index_hop_reports_no_resident_index(graph):
    """A direct planner caller gets a named scan decline when no index is resident."""
    from graphistry.Engine import Engine
    from graphistry.compute.gfql.index import index_trace

    with index_trace() as steps:
        result = maybe_index_hop(
            graph,
            Engine.PANDAS,
            nodes=pd.DataFrame({"id": [0]}),
            hops=1,
            direction="forward",
            return_as_wave_front=False,
            policy="use",
        )

    assert result is None
    assert steps[-1]["decision_code"] == "no_resident_index"


def test_maybe_index_hop_reports_missing_graph_columns(graph):
    """A resident index cannot make an unbound graph use a different query path."""
    from graphistry.Engine import Engine
    from graphistry.compute.gfql.index import index_trace

    unbound = copy(graph.gfql_index_all(engine="pandas"))
    unbound._nodes = None
    with index_trace() as steps:
        result = maybe_index_hop(
            unbound,
            Engine.PANDAS,
            nodes=pd.DataFrame({"id": [0]}),
            hops=1,
            direction="forward",
            return_as_wave_front=False,
            policy="use",
        )

    assert result is None
    assert steps[-1]["decision_code"] == "missing_graph_columns"


def test_maybe_index_hop_reports_auto_build_decline_with_scan_parity(graph):
    """An unselective auto request declines the build and preserves scan results."""
    from graphistry.Engine import Engine
    from graphistry.compute.gfql.index import index_trace

    seeds = graph._nodes.copy()
    with index_trace() as steps:
        result = maybe_index_hop(
            graph,
            Engine.PANDAS,
            nodes=seeds,
            hops=1,
            direction="forward",
            return_as_wave_front=False,
            policy="auto",
        )

    auto_graph = graph.bind()
    auto_graph._gfql_index_policy = "auto"
    auto_result = auto_graph.hop(nodes=seeds, engine="pandas", hops=1)
    scan_result = graph.hop(nodes=seeds, engine="pandas", hops=1)
    assert result is None
    assert steps[-1]["decision_code"] == "index_build_declined"
    assert _sig(auto_result) == _sig(scan_result)


@pytest.mark.route_engaged("index-hop")
@pytest.mark.parametrize("engine", ENGINES)
def test_explain_exposes_planner_diagnostics(graph, engine):
    """LP1: gfql_explain surfaces the planner's cost signal — seed cardinality, the
    free Σ-degree fanout estimate (from CSR group_offsets), chosen direction, the
    cost-gate threshold, and a human-readable decision_reason — not just a used-index
    yes/no. This is the EXPLAIN enrichment the indexing roadmap calls for."""
    chain = [n({"id": 0}), e_forward(hops=1)]
    # force → index path taken → per-step + top-level diagnostics populated
    rep = graph.gfql_explain(chain, index_policy="force", engine=engine)
    assert rep["used_index"] is True, (engine, rep)
    assert rep["chosen_direction"] == "forward"
    assert isinstance(rep["est_result_rows"], int) and rep["est_result_rows"] >= 0
    assert "index" in (rep["decision_reason"] or ""), rep["decision_reason"]
    step = next(s for s in rep["steps"] if s.get("path") == "index")
    for k in ("frontier_n", "n_keys", "seed_deg_sum", "est_result_rows", "threshold_frac"):
        assert k in step, (k, step)
    assert step["est_result_rows"] == step["seed_deg_sum"]  # est == free Σ-degree
    assert step["seed_deg_sum"] >= 0

    # off (index resident) → the planner records *why* it scanned, not just that it did
    gi = graph.gfql_index_all(engine=engine)
    rep_off = gi.gfql_explain(chain, index_policy="off", engine=engine)
    assert rep_off["used_index"] is False
    assert rep_off["decision_code"] == "policy_off"
    assert rep_off["decision_reason"] == "policy=off", rep_off


def test_seed_diagnostic_helpers_are_robust():
    """LP1 helpers degrade to None instead of crashing on odd inputs (they run under
    the explain trace and must never take down a real query)."""
    from graphistry.compute.gfql.index.api import _seed_id_array, _seed_deg_sum

    class _Col:  # a seed column with .values but no .to_numpy() (fallback branch)
        values = np.array([1, 2, 3])

    class _Frame:
        def __getitem__(self, k):
            return _Col()

    assert list(_seed_id_array(_Frame(), "id")) == [1, 2, 3]
    assert _seed_id_array(None, "id") is None  # nodes[None] raises → None, not a crash

    class _BadIdx:  # missing keys_sorted/group_offsets → None, not AttributeError
        pass

    assert _seed_deg_sum(_BadIdx(), np.array([0, 1])) is None


@pytest.mark.route_engaged("index-hop")
@pytest.mark.parametrize("engine", ENGINES)
def test_explain_decision_reasons_for_scan_fallbacks(engine):
    """LP1: when the planner declines the index it records *why*, so a silent scan is
    diagnosable. Covers the two fall-back branches: (a) a frontier past the cost gate,
    (b) a query the index doesn't cover (min_hops>1)."""
    from graphistry.compute.gfql.index import index_trace
    rng = np.random.default_rng(2)
    N, deg = 1000, 6
    edf = pd.DataFrame({"src": rng.integers(0, N, N * deg), "dst": rng.integers(0, N, N * deg)})
    ndf = pd.DataFrame({"id": np.arange(N)})
    g = graphistry.nodes(ndf, "id").edges(edf, "src", "dst")
    gi = g.gfql_index_all(engine=engine)

    # (a) cost-gate fallback: frontier = all keys >> frac*n_keys → scan, with a reason
    allseeds = pd.DataFrame({"id": np.arange(N, dtype=np.int64)})
    with index_trace() as steps:
        gi.hop(nodes=allseeds, engine=engine, hops=1, direction="forward")
    assert any("scan cheaper" in (s.get("decision_reason") or "") for s in steps), (engine, steps)
    assert not any(s.get("path") == "index" for s in steps), (engine, steps)

    # (b) not-coverable fallback: a feature outside the index fast path (zero-hop seed).
    # pandas-only: the Phase-1 polars hop rejects these features at its own engine layer
    # before the index planner is consulted, so the index "not-coverable" bail is
    # reachable via the pandas hop path here.
    if engine == "pandas":
        few = pd.DataFrame({"id": np.arange(4, dtype=np.int64)})
        with index_trace() as steps2:
            gi.hop(nodes=few, engine=engine, hops=1, direction="forward", include_zero_hop_seed=True)
        assert any(s.get("decision_reason") == "query not index-coverable" for s in steps2), (engine, steps2)


@pytest.mark.route_engaged("index-hop")
@pytest.mark.parametrize("engine", ENGINES)
def test_cost_gate_engine_aware_never_loses_to_scan(engine):
    """F1: the index-vs-scan crossover depends on scan speed, so the cost gate
    (maybe_index_hop) is engine-aware. A mid-frontier seeded hop (~frac 0.25 of source
    keys) still beats the slow pandas scan (→ index path) but would lose to the fast
    vectorized scan on polars/cudf/GPU (→ scan fallback), so a resident index never
    runs slower than the un-indexed path. Result is identical on either path."""
    from graphistry.compute.gfql.index import index_trace
    rng = np.random.default_rng(1)
    N, deg = 4000, 8
    m = N * deg
    edf = pd.DataFrame({"src": rng.integers(0, N, m), "dst": rng.integers(0, N, m)})
    ndf = pd.DataFrame({"id": np.arange(N)})
    g = graphistry.nodes(ndf, "id").edges(edf, "src", "dst")
    seeds = pd.DataFrame({"id": np.arange(N // 4, dtype=np.int64)})  # frac ~0.25 of n_keys (~N)
    gi = g.gfql_index_all(engine=engine)
    with index_trace() as steps:
        out = gi.hop(nodes=seeds, engine=engine, hops=1, direction="forward")
    took_index = any(s.get("path") == "index" for s in steps)
    assert took_index is (engine == "pandas"), (engine, steps)  # vectorized engines → scan
    scan_out = g.hop(nodes=seeds, engine=engine, hops=1, direction="forward")  # no resident index
    assert _sig(out) == _sig(scan_out), engine  # correctness path-independent


def test_cost_gate_frac_tuning(monkeypatch):
    from graphistry.Engine import Engine
    from graphistry.compute.gfql.index import (
        cost_gate_frac, reset_cost_gate_frac, set_cost_gate_frac,
    )

    reset_cost_gate_frac()
    monkeypatch.delenv("GFQL_INDEX_COST_GATE_FRAC", raising=False)
    monkeypatch.delenv("GFQL_INDEX_COST_GATE_FRAC_PANDAS", raising=False)
    assert cost_gate_frac(Engine.PANDAS) == 0.5

    monkeypatch.setenv("GFQL_INDEX_COST_GATE_FRAC", "0.11")
    assert cost_gate_frac(Engine.PANDAS) == 0.11

    monkeypatch.setenv("GFQL_INDEX_COST_GATE_FRAC_PANDAS", "0.22")
    assert cost_gate_frac(Engine.PANDAS) == 0.22

    set_cost_gate_frac(Engine.PANDAS, 0.33)
    assert cost_gate_frac(Engine.PANDAS) == 0.33

    set_cost_gate_frac(Engine.PANDAS, None)
    assert cost_gate_frac(Engine.PANDAS) == 0.22

    with pytest.raises(ValueError, match="cost gate fraction"):
        set_cost_gate_frac(Engine.PANDAS, 0)
    monkeypatch.setenv("GFQL_INDEX_COST_GATE_FRAC_PANDAS", "2")
    with pytest.raises(ValueError, match="GFQL_INDEX_COST_GATE_FRAC_PANDAS"):
        cost_gate_frac(Engine.PANDAS)
    reset_cost_gate_frac()


def test_column_mismatch_raises_not_silent(graph):
    # A custom column that doesn't match the binding must raise, not silently no-op.
    with pytest.raises(NotImplementedError):
        graph.create_index("edge_out_adj", column="not_src")
    # Matching column (the actual binding) is accepted.
    g = graph.create_index("edge_out_adj", column="src")
    assert get_registry(g).has("edge_out_adj")
    # Custom display name is honored.
    g2 = graph.create_index("node_id", name="pk")
    assert "pk" in g2.show_indexes()["name"].tolist()


def test_show_indexes_valid_and_nbytes(graph):
    g = graph.create_index("edge_out_adj")
    si = g.show_indexes()
    assert {"valid", "nbytes"}.issubset(si.columns)
    assert bool(si.iloc[0]["valid"]) is True
    assert int(si.iloc[0]["nbytes"]) > 0
    # After an edges rebind, the index is stale -> valid=False (and auto-skipped).
    rng = np.random.default_rng(2)
    new_edf = pd.DataFrame({"src": rng.integers(0, 2000, 50), "dst": rng.integers(0, 2000, 50)})
    g2 = g.edges(new_edf, "src", "dst")
    assert bool(g2.show_indexes().iloc[0]["valid"]) is False


def test_fingerprint_invalidation_is_safe(graph):
    # An index built over one edge frame must not be used after .edges() rebind.
    gi = graph.create_index("edge_out_adj")
    rng = np.random.default_rng(1)
    new_edf = pd.DataFrame({"src": rng.integers(0, 2000, 100), "dst": rng.integers(0, 2000, 100)})
    g2 = gi.edges(new_edf, "src", "dst")
    seeds = pd.DataFrame({"id": [0, 1, 2]})
    # registry attr carries over but fingerprint (frame id) no longer matches ->
    # treated as absent -> correct result computed by scan path.
    base = graph.edges(new_edf, "src", "dst").hop(nodes=seeds, hops=1)
    got = g2.hop(nodes=seeds, hops=1)
    assert _sig(base) == _sig(got)


# ---------------------------------------------------------------------------
# Adversarial-review regression tests (takeover 2026-06-28): each reproduces a
# CONFIRMED wrong-answer the original parity scenarios missed. The index MUST
# equal the scan oracle, or fall back to scan — never a wrong answer.
# ---------------------------------------------------------------------------

def _force(g, engine):
    """Index-all + force the index path past the cost gate (so we actually test it)."""
    gi = g.gfql_index_all(engine=engine)
    gi._gfql_index_policy = "force"
    return gi


def _nodeset(g):
    df = g._nodes
    mod = type(df).__module__
    df = df.to_pandas() if ("cudf" in mod or "polars" in mod) else df
    return df


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("hop_kw", [
    dict(hops=1, max_hops=3),   # B1: max_hops must win over hops (was silently ignored)
    dict(hops=5, max_hops=2),   # B1: hops ignored when max_hops set
])
def test_index_max_hops_honored(engine, hop_kw):
    edf = pd.DataFrame({"src": [0, 1, 2, 3, 4], "dst": [1, 2, 3, 4, 5]})
    g = graphistry.edges(edf, "src", "dst").materialize_nodes()
    seeds = pd.DataFrame({"id": [0]})
    base = g.hop(nodes=seeds, engine=engine, **hop_kw)
    idx = _force(g, engine).hop(nodes=seeds, engine=engine, **hop_kw)
    assert _sig(base) == _sig(idx), f"max_hops divergence {hop_kw}"


@pytest.mark.route_engaged("index-hop")
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("max_hops", [1, 2, 3])
def test_index_bounded_range_min_one_hops_none(engine, max_hops):
    """A bounded [1,max] hop is a depth union, not exactly max hops."""
    from graphistry.compute.gfql.index import index_trace

    edf = pd.DataFrame({"src": [0, 1, 2], "dst": [1, 2, 3]})
    g = graphistry.edges(edf, "src", "dst").materialize_nodes()
    seeds = pd.DataFrame({"id": [0]})
    kwargs = dict(hops=None, min_hops=1, max_hops=max_hops, direction="forward")
    base = g.hop(nodes=seeds, engine=engine, **kwargs)
    with index_trace() as steps:
        idx = _force(g, engine).hop(nodes=seeds, engine=engine, **kwargs)
    assert _sig(base) == _sig(idx), "range-hop index must equal scan"
    assert any(step["path"] == "index" for step in steps), steps


def test_index_coverability_bounded_range_boundaries():
    """Planner declines invalid direct-hop ranges before index traversal."""
    from graphistry.compute.gfql.index.api import _hop_is_index_coverable

    common = dict(
        nodes=pd.DataFrame({"id": [0]}),
        to_fixed_point=False,
        hops=None,
        min_hops=1,
        max_hops=2,
        output_min_hops=None,
        output_max_hops=None,
        label_node_hops=None,
        label_edge_hops=None,
        label_seeds=False,
        edge_match=None,
        source_node_match=None,
        destination_node_match=None,
        source_node_query=None,
        destination_node_query=None,
        edge_query=None,
        include_zero_hop_seed=False,
        target_wave_front=None,
        return_as_wave_front=False,
    )
    assert not _hop_is_index_coverable(**dict(common, max_hops=0))
    assert not _hop_is_index_coverable(**dict(common, min_hops=0))
    assert _hop_is_index_coverable(**dict(common, max_hops=1))
    assert _hop_is_index_coverable(**dict(common, hops=5, max_hops=2))
    assert not _hop_is_index_coverable(**dict(common, max_hops=None))
    assert not _hop_is_index_coverable(**dict(common, min_hops=2))
    assert not _hop_is_index_coverable(**dict(common, min_hops=3, max_hops=2))
    assert not _hop_is_index_coverable(**dict(common, nodes=None))

@pytest.mark.route_engaged("index-hop")
def test_index_min_two_bounded_range_scans_pandas(graph):
    """Unsupported [2,2] ranges scan without entering the indexed traversal."""
    from graphistry.compute.gfql.index import index_trace

    seeds = pd.DataFrame({"id": [0, 1]})
    kwargs = dict(hops=None, min_hops=2, max_hops=2, direction="forward")
    base = graph.hop(nodes=seeds, engine="pandas", **kwargs)
    with index_trace() as steps:
        indexed = _force(graph, "pandas").hop(nodes=seeds, engine="pandas", **kwargs)
    assert _sig(base) == _sig(indexed)
    assert not any(step["path"] == "index" for step in steps), steps
    assert any(step["decision_code"] == "not_index_coverable" for step in steps), steps

@pytest.mark.parametrize("engine", ENGINES)
def test_index_duplicate_node_ids(engine):
    # B2: duplicate node ids corrupted the unique-key node_id index. gfql_index_all
    # must skip node_id (build adjacency only) and stay scan-equal.
    ndf = pd.DataFrame({"id": [0, 1, 2, 3, 5, 5]})  # id 5 duplicated
    edf = pd.DataFrame({"src": [0, 1, 3], "dst": [1, 2, 5]})
    g = graphistry.nodes(ndf, "id").edges(edf, "src", "dst")
    seeds = pd.DataFrame({"id": [0, 1, 3]})
    base = g.hop(nodes=seeds, engine=engine, hops=1)
    idx = _force(g, engine).hop(nodes=seeds, engine=engine, hops=1)
    assert _sig(base) == _sig(idx)


@pytest.mark.parametrize("engine", ENGINES)
def test_index_missing_endpoint(engine):
    # B3: an edge endpoint absent from the node table — the scan synthesizes it as a
    # node row; the index dropped it. Must match (index falls back if it can't).
    ndf = pd.DataFrame({"id": [0, 1, 2, 3]})  # 99 absent
    edf = pd.DataFrame({"src": [0, 1, 2], "dst": [1, 2, 99]})
    g = graphistry.nodes(ndf, "id").edges(edf, "src", "dst")
    seeds = pd.DataFrame({"id": [0, 1, 2]})
    base = g.hop(nodes=seeds, engine=engine, hops=1)
    idx = _force(g, engine).hop(nodes=seeds, engine=engine, hops=1)
    assert _sig(base) == _sig(idx)


@pytest.mark.parametrize("engine", ENGINES)
def test_index_preserves_node_table_order(engine):
    # I4: a node_id-index materialization must keep the original .nodes row order
    # (not searchsorted/sorted-by-id order).
    ndf = pd.DataFrame({"id": [5, 3, 1, 0, 2, 4]})  # NOT sorted
    edf = pd.DataFrame({"src": [5, 3, 1], "dst": [3, 1, 0]})
    g = graphistry.nodes(ndf, "id").edges(edf, "src", "dst")
    seeds = pd.DataFrame({"id": [5, 3, 1]})
    base = g.hop(nodes=seeds, engine=engine, hops=1)
    idx = _force(g, engine).hop(nodes=seeds, engine=engine, hops=1)
    assert _nodeset(base)["id"].tolist() == _nodeset(idx)["id"].tolist(), "node order diverged"


@pytest.mark.parametrize("engine", ENGINES)
def test_index_mixed_id_dtypes(engine):
    # I6: int64 node-id seed vs int32 edge endpoints — narrowing the seed to the key
    # dtype could wrap/false-match; promotion keeps it correct.
    ndf = pd.DataFrame({"id": np.array([0, 1, 2, 3], dtype=np.int64)})
    edf = pd.DataFrame({"src": np.array([0, 1, 2], dtype=np.int32),
                        "dst": np.array([1, 2, 3], dtype=np.int32)})
    g = graphistry.nodes(ndf, "id").edges(edf, "src", "dst")
    seeds = pd.DataFrame({"id": [0, 1, 2]})
    base = g.hop(nodes=seeds, engine=engine, hops=1)
    idx = _force(g, engine).hop(nodes=seeds, engine=engine, hops=1)
    assert _sig(base) == _sig(idx)


@pytest.mark.parametrize("engine", ENGINES)
def test_index_stale_rebind_same_shape(engine):
    # I5: rebinding .edges() to a NEW same-shape frame must invalidate the index by
    # object identity (not id(), which can be recycled) -> scan fallback, never stale.
    g = graphistry.edges(pd.DataFrame({"src": [0, 1, 2], "dst": [1, 2, 3]}), "src", "dst").materialize_nodes()
    gi = g.gfql_index_all(engine=engine)
    new_edf = pd.DataFrame({"src": [0, 1, 2], "dst": [1, 2, 0]})  # same shape, different values
    g2 = gi.edges(new_edf, "src", "dst")
    seeds = pd.DataFrame({"id": [0]})
    base = g.edges(new_edf, "src", "dst").hop(nodes=seeds, engine=engine, hops=1)
    got = g2.hop(nodes=seeds, engine=engine, hops=1)
    assert _sig(base) == _sig(got)


def test_drop_index_by_custom_name():
    # B2 (review): DROP GFQL INDEX <custom-name> must resolve via the index name, not
    # silently no-op (the old code split the name on ':' and only matched default names).
    g = graphistry.edges(pd.DataFrame({"src": [0, 1, 2], "dst": [1, 2, 3]}), "src", "dst").materialize_nodes()
    g = g.create_index("edge_out_adj", name="myidx")
    assert "edge_out_adj" in g.show_indexes()["kind"].tolist()
    g2 = g.gfql("DROP GFQL INDEX myidx")
    assert g2.show_indexes().shape[0] == 0, "custom-named index was not dropped"
    # unresolvable name raises (not silent)
    with pytest.raises(ValueError):
        g.gfql("DROP GFQL INDEX nonexistent_name")


def test_drop_index_if_exists_semantics():
    # missing_ok / IF EXISTS: plain DROP of a missing index raises (SQL-style);
    # IF EXISTS makes it a no-op. Applies to both name- and kind-form.
    g = graphistry.edges(pd.DataFrame({"src": [0, 1], "dst": [1, 2]}), "src", "dst").materialize_nodes()

    # no-op forms succeed unchanged
    g2 = g.gfql("DROP GFQL INDEX IF EXISTS nonexistent_name")
    assert g2.show_indexes().shape[0] == 0
    g3 = g.gfql("DROP GFQL INDEX IF EXISTS FOR edge_out_adj")
    assert g3.show_indexes().shape[0] == 0

    # plain forms raise when missing
    with pytest.raises(ValueError):
        g.gfql("DROP GFQL INDEX nonexistent_name")
    with pytest.raises(ValueError):
        g.gfql("DROP GFQL INDEX FOR edge_out_adj")

    # wire JSON honors missing_ok both ways
    g4 = g.gfql({"type": "DropIndex", "name": "nope", "missing_ok": True})
    assert g4.show_indexes().shape[0] == 0
    with pytest.raises(ValueError):
        g.gfql({"type": "DropIndex", "name": "nope", "missing_ok": False})

    # and a resident index still drops through the plain form
    gi = g.create_index("edge_out_adj")
    assert gi.gfql("DROP GFQL INDEX FOR edge_out_adj").show_indexes().shape[0] == 0


# --- get_degrees index fast path (#5 degree-cache / #3 membership) ---

def _to_engine_frames(g, engine):
    if engine == "cudf":
        import cudf
        return g.nodes(cudf.from_pandas(g._nodes), g._node).edges(cudf.from_pandas(g._edges), g._source, g._destination)
    if engine in ("polars", "polars-gpu"):
        import polars as pl
        return g.nodes(pl.from_pandas(g._nodes), g._node).edges(pl.from_pandas(g._edges), g._source, g._destination)
    return g


def _degrees(g, engine):
    if engine in ("polars", "polars-gpu"):
        from graphistry.compute.gfql.lazy.engine.polars.degrees import get_degrees_polars
        return get_degrees_polars(g, engine=engine)
    return g.get_degrees()


def _degcols(g_res):
    nn = g_res._nodes
    nn = nn.to_pandas() if hasattr(nn, "to_pandas") else nn
    nn = nn.sort_values("id").reset_index(drop=True)
    return {c: nn[c].tolist() for c in ("degree", "degree_in", "degree_out")}


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("node_dtype", ["uint64", "int64"])
@pytest.mark.parametrize("edge_dtype", ["int64", "uint64"])
def test_get_degrees_exact_integer_ids(engine, node_dtype, edge_dtype, monkeypatch):
    import graphistry.compute.gfql.index.degrees as index_degrees
    from graphistry.compute.gfql.index.registry import EDGE_IN_ADJ, EDGE_OUT_ADJ

    x = 2**53
    high = 2**63 - 1
    # Adapted from Torch4084 (#2804): maximum unsigned probe and real zero
    # in both directions. Invalid probes must not match the zero placeholder.
    limits = [2**63, 2**64 - 1] if node_dtype == "uint64" else [-1, -(2**63)]
    ids = [x + 2, 0, x, x + 1, high, high - 1, *limits]
    nodes = pd.DataFrame({"id": pd.Series(ids, dtype=node_dtype)})
    edges = pd.DataFrame({
        "src": pd.Series([x + 1, x + 1, x + 2, 0, x + 1, high], dtype=edge_dtype),
        "dst": pd.Series([x + 2, x + 2, x + 2, x + 1, 0, 0], dtype=edge_dtype),
    })
    g = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    indexed = _to_engine_frames(g, engine).gfql_index_all(engine=engine)

    served = set()
    original = index_degrees._degree_for_nodes

    def record(index, node_ids, xp):
        result = original(index, node_ids, xp)
        served.add(index.kind)
        return result

    monkeypatch.setattr(index_degrees, "_degree_for_nodes", record)
    out = _degrees(indexed, engine)._nodes
    assert served == {EDGE_IN_ADJ, EDGE_OUT_ADJ}
    if engine != "pandas":
        out = out.to_pandas()
    assert out["id"].dtype == node_dtype
    assert out["id"].tolist() == ids
    for col in ("degree_in", "degree_out", "degree"):
        assert out[col].dtype == "int32"
    assert out["degree_in"].tolist() == [3, 2, 0, 1, 0, 0, 0, 0]
    assert out["degree_out"].tolist() == [1, 1, 0, 3, 1, 0, 0, 0]
    assert out["degree"].tolist() == [4, 3, 0, 4, 1, 0, 0, 0]


@pytest.mark.parametrize("engine", ENGINES)
def test_get_degrees_index_parity(graph, engine):
    g = _to_engine_frames(graph, engine)
    base = _degcols(_degrees(g, engine))                       # group_by scan path
    gi = g.gfql_index_all(engine=engine)
    idx = _degcols(_degrees(gi, engine))                       # index fast path
    assert base == idx


@pytest.mark.parametrize("engine", ENGINES)
def test_get_degrees_self_loops_and_isolated(graph, engine):
    # graph with self-loops + isolated nodes (0..N-1; some have no edge)
    import numpy as _np
    ndf = pd.DataFrame({"id": _np.arange(300)})
    edf = pd.DataFrame({"src": [0, 1, 2, 5, 5], "dst": [0, 2, 1, 5, 6]})  # self-loops at 0,5
    g0 = graphistry.nodes(ndf, "id").edges(edf, "src", "dst")
    g = _to_engine_frames(g0, engine)
    base = _degcols(_degrees(g, engine))
    gi = g.gfql_index_all(engine=engine)
    idx = _degcols(_degrees(gi, engine))
    assert base == idx
    # self-loop double-count contract: node 0 (self-loop only) degree==2
    assert idx["degree"][0] == 2


@pytest.mark.parametrize("engine", ENGINES)
def test_get_degrees_index_policy_off(graph, engine):
    g = _to_engine_frames(graph, engine)
    gi = g.gfql_index_all(engine=engine)
    setattr(gi, "_gfql_index_policy", "off")
    assert _degcols(_degrees(gi, engine)) == _degcols(_degrees(g, engine))


# --- EXISTS { (n)--() } prune-isolated via #3 membership (polars fast path) ---

@pytest.mark.parametrize("engine", [e for e in ENGINES if e in ("polars", "polars-gpu")])
def test_exists_prune_membership_parity(engine):
    import polars as pl
    rng = np.random.default_rng(4)
    N, E = 5000, 20000
    src = rng.integers(0, N, E)
    dst = rng.integers(0, N, E)
    dst[:50] = src[:50]  # self-loops (membership must still include them)
    g = graphistry.nodes(pl.DataFrame({"id": np.arange(N)}), "id").edges(
        pl.DataFrame({"src": src, "dst": dst}), "src", "dst")
    q = "MATCH (n) WHERE EXISTS { (n)--() } RETURN n.id AS id"
    def ids(gg):
        nn = gg.gfql(q, engine=engine)._nodes
        nn = nn.to_pandas() if hasattr(nn, "to_pandas") else nn
        return sorted(nn["id"].tolist())
    base = ids(g)
    gi = g.gfql_index_all(engine=engine)
    assert ids(gi) == base
    # policy='off' still correct
    gi2 = g.gfql_index_all(engine=engine)
    setattr(gi2, "_gfql_index_policy", "off")
    assert ids(gi2) == base


def test_get_degrees_polars_gpu_uses_matching_index_engine(monkeypatch):
    pl = pytest.importorskip("polars")
    from graphistry.Engine import Engine
    import graphistry.compute.gfql.index.degrees as index_degrees
    from graphistry.compute.gfql.lazy.engine.polars.degrees import get_degrees_polars

    g = graphistry.nodes(pl.DataFrame({"id": [0, 1, 2]}), "id").edges(
        pl.DataFrame({"src": [0, 1], "dst": [1, 2]}), "src", "dst")
    gi = g.gfql_index_all(engine="polars-gpu")

    seen = []
    orig = index_degrees.degrees_from_index

    def wrapped(registry, nodes_df, node_col, edges_df, cols, engine):
        seen.append(engine)
        return orig(registry, nodes_df, node_col, edges_df, cols, engine)

    monkeypatch.setattr(index_degrees, "degrees_from_index", wrapped)
    out = get_degrees_polars(gi, engine="polars-gpu")

    assert Engine.POLARS_GPU in seen
    assert "degree" in out._nodes.columns


def test_exists_prune_membership_polars_gpu_uses_matching_index_engine(monkeypatch):
    pl = pytest.importorskip("polars")
    from graphistry.Engine import Engine
    from graphistry.compute.ast import n, e_undirected, serialize_binding_ops
    import graphistry.compute.gfql.index.degrees as index_degrees
    from graphistry.compute.gfql.lazy import ExecutionTarget, target_mode
    from graphistry.compute.gfql.lazy.engine.polars.pattern_apply import _pattern_alias_keys_polars

    g = graphistry.nodes(pl.DataFrame({"id": [0, 1, 2]}), "id").edges(
        pl.DataFrame({"src": [0, 1], "dst": [1, 2]}), "src", "dst")
    gi = g.gfql_index_all(engine="polars-gpu")
    binding_ops = serialize_binding_ops([n(name="n"), e_undirected(), n(name="m")])

    seen = []
    orig = index_degrees.adjacency_membership_keys

    def wrapped(registry, direction, edges_df, cols, engine):
        seen.append(engine)
        return orig(registry, direction, edges_df, cols, engine)

    monkeypatch.setattr(index_degrees, "adjacency_membership_keys", wrapped)
    with target_mode(ExecutionTarget.GPU):
        keys = _pattern_alias_keys_polars(gi, binding_ops, "n")

    assert Engine.POLARS_GPU in seen
    assert keys is not None
    assert sorted(keys.get_column("id").to_list()) == [0, 1, 2]


# ---- chain / Cypher index engagement (#1658 through gfql(), incl. typed edges) -------
# Regression: a seeded hop expressed as a gfql()/Cypher CHAIN (not a direct g.hop())
# used to ALWAYS scan on pandas/cuDF, because _chain_impl attaches a synthetic per-edge
# id column -> a fresh edge frame -> the index's `source_ref is df` identity guard missed.
# rebind_edges (chain.py) re-points the adjacency index at the augmented frame; typed
# edges additionally route a simple scalar-equality edge_match through the index.

@pytest.fixture(scope="module")
def typed_graph():
    rng = np.random.default_rng(1)
    n_nodes, deg = 2000, 6
    m = n_nodes * deg
    edf = pd.DataFrame({
        "src": rng.integers(0, n_nodes, m),
        "dst": rng.integers(0, n_nodes, m),
        "etype": rng.integers(0, 3, m),
    })
    ndf = pd.DataFrame({"id": np.arange(n_nodes)})
    return graphistry.nodes(ndf, "id").edges(edf, "src", "dst")


def _sig_typed(g):
    def topd(df):
        mod = type(df).__module__
        return df.to_pandas() if ("cudf" in mod or "polars" in mod) else df
    nn = topd(g._nodes)
    ee = topd(g._edges)
    nodes = sorted(nn["id"].tolist())
    edges = sorted(map(tuple, ee[["src", "dst", "etype"]].itertuples(index=False, name=None)))
    return nodes, edges


_TYPED_CHAIN = [n({"id": 100}), e_forward({"etype": 1}, hops=1)]
_TYPED_2HOP = [n({"id": 100}), e_forward({"etype": 1}, hops=1), n(),
               e_forward({"etype": 2}, hops=1)]
_UNTYPED_CHAIN = [n({"id": 100}), e_forward(hops=1)]
_MEMBER_CHAIN = [n({"id": 100}), e_forward({"etype": [0, 1]}, hops=1)]
_RANGE_CHAIN = [n({"id": 100}), e_forward(
    min_hops=1, max_hops=2, output_min_hops=2, output_max_hops=2,
)]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("chain", [_TYPED_CHAIN, _TYPED_2HOP, _UNTYPED_CHAIN, _MEMBER_CHAIN])
def test_chain_index_parity_vs_scan(typed_graph, engine, chain):
    """Every chain shape returns the SAME subgraph via the index as via the scan,
    on every engine. Correctness is never traded for the fast path."""
    gi = typed_graph.gfql_index_all(engine=engine)
    base = typed_graph.gfql(chain, index_policy="off", engine=engine)
    idx = gi.gfql(chain, index_policy="use", engine=engine)
    assert _sig_typed(base) == _sig_typed(idx)


@pytest.mark.route_engaged("index-hop")
@pytest.mark.parametrize("engine", ENGINES)
def test_chain_typed_edge_engages_index(typed_graph, engine):
    """All four engines: a typed-edge (simple-equality edge_match) seeded chain hop
    ENGAGES the resident #1658 index instead of scanning (pandas/cuDF via the eager
    chain rebind; polars/polars-gpu via the native lazy chain executor rebind)."""
    gi = typed_graph.gfql_index_all(engine=engine)
    rep = gi.gfql_explain(_TYPED_CHAIN, index_policy="use", engine=engine)
    assert rep["used_index"] is True, (engine, rep)


@pytest.mark.route_engaged("index-hop")
@pytest.mark.parametrize("engine", ENGINES)
def test_chain_untyped_engages_index(typed_graph, engine):
    """An untyped seeded chain hop engages the index on every engine (pandas/cuDF via
    the rebind fix; polars/polars-gpu via their native lazy executor)."""
    gi = typed_graph.gfql_index_all(engine=engine)
    rep = gi.gfql_explain(_UNTYPED_CHAIN, index_policy="use", engine=engine)
    assert rep["used_index"] is True, (engine, rep)


@pytest.mark.parametrize("engine", ENGINES)
def test_chain_membership_edge_match_stays_on_scan(typed_graph, engine):
    """A membership-list edge_match is NOT simple-equality, so it deliberately stays on
    the scan path (parity preserved; no over-reach of the index coverage)."""
    gi = typed_graph.gfql_index_all(engine=engine)
    rep = gi.gfql_explain(_MEMBER_CHAIN, index_policy="use", engine=engine)
    assert rep["used_index"] is False, (engine, rep)


@pytest.mark.route_engaged("index-hop")
def test_chain_range_with_auto_labels_stays_on_scan(typed_graph):
    """A Cypher range needs per-depth records, so it must decline until indexed."""
    engine = "pandas"
    from graphistry.compute.gfql.index import index_trace

    gi = typed_graph.gfql_index_all(engine=engine)
    base = typed_graph.gfql(_RANGE_CHAIN, index_policy="off", engine=engine)
    with index_trace() as steps:
        indexed = gi.gfql(_RANGE_CHAIN, index_policy="force", engine=engine)
    rep = gi.gfql_explain(_RANGE_CHAIN, index_policy="force", engine=engine)
    assert _sig_typed(base) == _sig_typed(indexed)
    assert rep["used_index"] is False, (engine, rep)
    assert not any(step["path"] == "index" for step in steps), steps
    assert rep["decision_code"] == "not_index_coverable", rep
    assert any(step["decision_code"] == "not_index_coverable" for step in steps), steps


def test_rebind_edges_revalidates_after_shallow_augmentation():
    """rebind_edges re-points the edge adjacency index at a shallow-copied frame that
    merely ADDS a column (the chain's synthetic edge id), so get_valid recognizes it."""
    from graphistry.compute.gfql.index import get_registry
    from graphistry.compute.gfql.index.registry import EDGE_OUT_ADJ
    rng = np.random.default_rng(2)
    edf = pd.DataFrame({"src": rng.integers(0, 500, 3000), "dst": rng.integers(0, 500, 3000)})
    ndf = pd.DataFrame({"id": np.arange(500)})
    gi = graphistry.nodes(ndf, "id").edges(edf, "src", "dst").gfql_index_all(engine="pandas")
    reg = get_registry(gi)
    from graphistry.Engine import Engine as _E
    # augment like the chain does: shallow copy + an extra column -> a NEW frame object
    aug = gi._edges.copy(deep=False)
    aug["__synthetic_id__"] = aug.index
    assert reg.get_valid(EDGE_OUT_ADJ, aug, ("src", "dst"), _E.PANDAS) is None  # identity miss
    reg2 = reg.rebind_edges(aug, gi._edges)
    assert reg2.get_valid(EDGE_OUT_ADJ, aug, ("src", "dst"), _E.PANDAS) is not None  # now valid


def test_rebind_edges_drops_index_on_fingerprint_mismatch():
    """rebind_edges ENFORCES its contract structurally: a frame with a different row
    count (or missing indexed columns) cannot inherit the index — it is dropped
    (safe miss -> scan) instead of re-pointed at a frame it wasn't built over."""
    from graphistry.compute.gfql.index import get_registry
    from graphistry.compute.gfql.index.registry import EDGE_IN_ADJ, EDGE_OUT_ADJ
    rng = np.random.default_rng(3)
    edf = pd.DataFrame({"src": rng.integers(0, 100, 500), "dst": rng.integers(0, 100, 500)})
    ndf = pd.DataFrame({"id": np.arange(100)})
    gi = graphistry.nodes(ndf, "id").edges(edf, "src", "dst").gfql_index_all(engine="pandas")
    reg = get_registry(gi)
    assert reg.has(EDGE_OUT_ADJ) and reg.has(EDGE_IN_ADJ)

    # row count changed -> both edge indexes dropped, never mis-bound
    fewer = gi._edges.iloc[:-1].copy(deep=False)
    reg2 = reg.rebind_edges(fewer, gi._edges)
    assert not reg2.has(EDGE_OUT_ADJ) and not reg2.has(EDGE_IN_ADJ)

    # indexed column renamed away -> dropped
    renamed = gi._edges.rename(columns={"dst": "dst2"})
    reg3 = reg.rebind_edges(renamed, gi._edges)
    assert not reg3.has(EDGE_OUT_ADJ) and not reg3.has(EDGE_IN_ADJ)

    # same-shape shallow augmentation still rebinds (the intended use)
    aug = gi._edges.copy(deep=False)
    aug["__synthetic_id__"] = aug.index
    reg4 = reg.rebind_edges(aug, gi._edges)
    assert reg4.has(EDGE_OUT_ADJ) and reg4.has(EDGE_IN_ADJ)


# --- review F1/F2/F3 regressions: the guard's value/dtype domain must equal the scan's ----

def _cpu_engines():
    return [e for e in ENGINES if e in ("pandas", "polars")]


@pytest.mark.parametrize("engine", _cpu_engines())
def test_hop_frozenset_edge_match_parity_with_scan(typed_graph, engine):
    """frozenset is membership (isin) on the scan path; the index path must not treat
    it as scalar equality (a bare == is silently all-False). Parity, not zero rows."""
    from graphistry.Engine import Engine as _E, df_to_engine
    g = typed_graph
    if engine == "polars":
        g = g.edges(df_to_engine(g._edges, _E.POLARS), "src", "dst").nodes(
            df_to_engine(g._nodes, _E.POLARS), "id")
    gi = g.gfql_index_all(engine=engine)
    seeds = g._nodes[:5] if engine == "pandas" else g._nodes.head(5)
    kwargs = dict(hops=1, return_as_wave_front=True,
                  edge_match={"etype": frozenset({0, 1})}, engine=engine)
    base = g.hop(nodes=seeds, **kwargs)
    idx = gi.hop(nodes=seeds, **kwargs)

    def n_edges(h):
        return int(h._edges.shape[0])
    assert n_edges(base) > 0  # membership filter genuinely selects rows
    assert n_edges(idx) == n_edges(base)


@pytest.mark.parametrize("engine", _cpu_engines())
def test_hop_null_carrying_match_column_no_crash_and_parity(engine):
    """Null-carrying match columns (pandas nullable Int64 / polars nulls — common after
    NaN->null coercion) must not blow up mask indexing; null == val drops like scan."""
    from graphistry.Engine import Engine as _E, df_to_engine
    edf = pd.DataFrame({
        "src": [0, 0, 1, 1, 2, 2],
        "dst": [1, 2, 2, 3, 3, 0],
        "etype": pd.array([0, None, 0, 1, None, 0], dtype="Int64"),
    })
    ndf = pd.DataFrame({"id": np.arange(4)})
    g = graphistry.nodes(ndf, "id").edges(edf, "src", "dst")
    if engine == "polars":
        g = g.edges(df_to_engine(g._edges, _E.POLARS), "src", "dst").nodes(
            df_to_engine(g._nodes, _E.POLARS), "id")
    gi = g.gfql_index_all(engine=engine)
    seeds = g._nodes[:4] if engine == "pandas" else g._nodes.head(4)
    kwargs = dict(hops=1, return_as_wave_front=True, edge_match={"etype": 0}, engine=engine)
    base = g.hop(nodes=seeds, **kwargs)
    idx = gi.hop(nodes=seeds, **kwargs)  # was: IndexError from object-dtype mask
    assert int(idx._edges.shape[0]) == int(base._edges.shape[0]) == 3


@pytest.mark.parametrize("engine", _cpu_engines())
def test_hop_dtype_mismatch_edge_match_matches_scan_error(typed_graph, engine):
    """Numeric column vs string value: the scan raises (GFQLSchemaError E302 on pandas;
    polars raises its own ComputeError). The index path must decline (fall back to
    scan) so users get the SAME error as their engine's scan — never a silent empty
    subgraph."""
    from graphistry.Engine import Engine as _E, df_to_engine
    g = typed_graph
    if engine == "polars":
        g = g.edges(df_to_engine(g._edges, _E.POLARS), "src", "dst").nodes(
            df_to_engine(g._nodes, _E.POLARS), "id")
    gi = g.gfql_index_all(engine=engine)
    seeds = g._nodes[:5] if engine == "pandas" else g._nodes.head(5)
    kwargs = dict(hops=1, return_as_wave_front=True,
                  edge_match={"etype": "zero"}, engine=engine)
    with pytest.raises(Exception) as base_err:
        g.hop(nodes=seeds, **kwargs)
    with pytest.raises(Exception) as idx_err:
        gi.hop(nodes=seeds, **kwargs)
    assert type(idx_err.value) is type(base_err.value)
    if engine == "pandas":
        from graphistry.compute.exceptions import GFQLSchemaError
        assert isinstance(base_err.value, GFQLSchemaError)


# ---- typed-edge predicate cost is proportional to the traversal, not the graph -------
# Regression (measured 2026-07-26, LDBC SNB SF1 lane): the index path built the
# edge_match mask over ALL E edges (`(series == val)`) and then read it at only the
# handful of CSR-matched rows, putting an O(E) predicate scan inside an O(degree)
# traversal. On a 14M-edge graph that single compare was 248ms of a 308ms query, and
# it is why the indexed surface SCALED with the graph while the native hop stayed flat.
# These tests pin the SHAPE (predicate sees only candidate rows), not a wall-clock
# number, so they can't go flaky on a loaded host.

@pytest.mark.route_engaged("index-hop")
@pytest.mark.parametrize("engine", _cpu_engines())
def test_typed_edge_predicate_only_reads_candidate_rows(typed_graph, engine, monkeypatch):
    """The edge_match predicate must be evaluated on the CSR-matched rows only.

    A one-seed hop touches ~deg edges out of 12000; if the predicate is ever handed
    the whole column again this assertion fails loudly.
    """
    from graphistry.Engine import Engine as _E, df_to_engine
    from graphistry.compute.gfql.index import traverse as _traverse

    g = typed_graph
    if engine == "polars":
        g = g.edges(df_to_engine(g._edges, _E.POLARS), "src", "dst").nodes(
            df_to_engine(g._nodes, _E.POLARS), "id")
    n_edges = int(g._edges.shape[0])
    gi = g.gfql_index_all(engine=engine)

    seen = []
    orig = _traverse._gather_series

    def spy(series, rows, eng):
        seen.append(int(len(rows)))
        return orig(series, rows, eng)

    monkeypatch.setattr(_traverse, "_gather_series", spy)
    seeds = g._nodes[:1] if engine == "pandas" else g._nodes.head(1)
    kwargs = dict(hops=1, return_as_wave_front=True, edge_match={"etype": 1}, engine=engine)
    idx = gi.hop(nodes=seeds, **kwargs)
    base = g.hop(nodes=seeds, **kwargs)

    assert seen, "edge_match predicate never ran on the index path"
    assert int(idx._edges.shape[0]) == int(base._edges.shape[0])
    # Proportional to the traversal: a single seed's out-degree, not the edge count.
    assert max(seen) < n_edges // 10, (
        f"predicate saw {max(seen)} rows of {n_edges} — it is scanning the graph, "
        "not the traversal candidates")


@pytest.mark.route_engaged("index-hop")
@pytest.mark.parametrize("engine", _cpu_engines())
def test_typed_edge_predicate_cost_flat_in_graph_size(engine):
    """Growing the graph 8x while holding degree fixed must NOT grow the number of
    rows the edge_match predicate examines. This is the property that makes the
    indexed path O(degree); it is engine- and schema-independent."""
    from graphistry.Engine import Engine as _E, df_to_engine
    from graphistry.compute.gfql.index import traverse as _traverse

    def probe(n_nodes):
        rng = np.random.default_rng(7)
        deg = 6
        m = n_nodes * deg
        edf = pd.DataFrame({
            "src": rng.integers(0, n_nodes, m),
            "dst": rng.integers(0, n_nodes, m),
            "etype": rng.integers(0, 3, m),
        })
        ndf = pd.DataFrame({"id": np.arange(n_nodes)})
        g = graphistry.nodes(ndf, "id").edges(edf, "src", "dst")
        if engine == "polars":
            g = g.edges(df_to_engine(g._edges, _E.POLARS), "src", "dst").nodes(
                df_to_engine(g._nodes, _E.POLARS), "id")
        gi = g.gfql_index_all(engine=engine)
        seen = []
        orig = _traverse._gather_series

        def spy(series, rows, eng):
            seen.append(int(len(rows)))
            return orig(series, rows, eng)

        _traverse._gather_series = spy
        try:
            seeds = g._nodes[:1] if engine == "pandas" else g._nodes.head(1)
            gi.hop(nodes=seeds, hops=1, return_as_wave_front=True,
                   edge_match={"etype": 1}, engine=engine)
        finally:
            _traverse._gather_series = orig
        return sum(seen)

    small, big = probe(1000), probe(8000)
    assert small > 0 and big > 0
    # Degree is held fixed, so candidate rows must not scale with |E| (allow slack
    # for the random degree distribution of a single seed).
    assert big <= small * 4 + 20, (
        f"predicate rows grew {small} -> {big} as the graph grew 8x; "
        "the edge_match filter is scaling with the graph")


@pytest.mark.route_engaged("index-hop")
@pytest.mark.parametrize("engine", _cpu_engines())
def test_typed_edge_predicate_abandons_indexed_path_on_evaluation_failure(
    typed_graph, engine, monkeypatch
):
    """The one branch the candidate-row form adds: `mask_for` -> None -> abandon.

    It carries all of this path's parity risk and previously had no test. Force the
    gather to raise mid-traversal and assert the result is byte-identical to the
    no-index scan — i.e. the hop really did fall back, rather than returning a partial
    answer built from the rows it had already filtered.
    """
    from graphistry.Engine import Engine as _E, df_to_engine
    from graphistry.compute.gfql.index import traverse as _traverse

    g = typed_graph
    if engine == "polars":
        g = g.edges(df_to_engine(g._edges, _E.POLARS), "src", "dst").nodes(
            df_to_engine(g._nodes, _E.POLARS), "id")
    gi = g.gfql_index_all(engine=engine)
    seeds = g._nodes[:1] if engine == "pandas" else g._nodes.head(1)
    kwargs = dict(hops=1, return_as_wave_front=True, edge_match={"etype": 1}, engine=engine)

    expected = g.hop(nodes=seeds, **kwargs)

    calls = {"n": 0}

    def boom(series, rows, eng):
        calls["n"] += 1
        raise RuntimeError("synthetic gather failure")

    monkeypatch.setattr(_traverse, "_gather_series", boom)
    got = gi.hop(nodes=seeds, **kwargs)

    assert calls["n"] > 0, "the failure was never triggered — test proves nothing"
    assert int(got._edges.shape[0]) == int(expected._edges.shape[0])
    assert int(got._nodes.shape[0]) == int(expected._nodes.shape[0])
    def _pairs(df):
        col = (lambda c: df[c].to_list()) if hasattr(df[df.columns[0]], "to_list") \
            else (lambda c: df[c].tolist())
        return sorted(zip(col("src"), col("dst")))

    got_pairs, exp_pairs = _pairs(got._edges), _pairs(expected._edges)
    assert got_pairs == exp_pairs, "fallback did not reproduce the scan result exactly"


@pytest.mark.parametrize("engine", _cpu_engines())
def test_fixed_point_typed_walk_bounds_predicate_work(engine):
    """A fixed-point walk reaching most of the graph must NOT gather unboundedly.

    This is the regime where candidate-row evaluation loses to one whole-column compare
    (it gathers up to 2E by random access). The cumulative-cost guard must notice and
    switch to the whole-column mask, so total gathered stays a bounded fraction of E —
    and the answer must be unchanged either way.
    """
    from graphistry.Engine import Engine as _E, df_to_engine
    from graphistry.compute.gfql.index import traverse as _traverse

    rng = np.random.default_rng(11)
    n_nodes, n_edges = 4000, 40000
    nodes = pd.DataFrame({"id": np.arange(n_nodes, dtype=np.int64)})
    edges = pd.DataFrame({
        "src": rng.integers(0, n_nodes, n_edges).astype(np.int64),
        "dst": rng.integers(0, n_nodes, n_edges).astype(np.int64),
        "etype": rng.integers(0, 2, n_edges).astype(np.int64),
    })
    g = graphistry.edges(edges, "src", "dst").nodes(nodes, "id")
    if engine == "polars":
        g = g.edges(df_to_engine(g._edges, _E.POLARS), "src", "dst").nodes(
            df_to_engine(g._nodes, _E.POLARS), "id")
    gi = g.gfql_index_all(engine=engine)
    seeds = g._nodes[:1] if engine == "pandas" else g._nodes.head(1)
    kwargs = dict(to_fixed_point=True, direction="undirected", return_as_wave_front=True,
                  edge_match={"etype": 1}, engine=engine)

    gathered = []
    orig = _traverse._gather_series

    def spy(series, rows, eng):
        gathered.append(int(len(rows)))
        return orig(series, rows, eng)

    import unittest.mock as _mock
    with _mock.patch.object(_traverse, "_gather_series", spy):
        got = gi.hop(nodes=seeds, **kwargs)
    expected = g.hop(nodes=seeds, **kwargs)

    assert int(got._edges.shape[0]) == int(expected._edges.shape[0]), \
        "guard changed the answer"
    total = sum(gathered)
    limit = max(_traverse._EAGER_MASK_SWITCH_FLOOR,
                n_edges // _traverse._EAGER_MASK_SWITCH_DIVISOR)
    assert total <= limit, (
        f"gathered {total} rows of {n_edges} edges — the cost guard did not engage; "
        "an unbounded gather is the regression this pins"
    )


@pytest.mark.parametrize("engine", _cpu_engines())
@pytest.mark.parametrize("shape", ["one_hop", "two_hop", "fixed_point", "undirected"])
def test_both_sides_of_the_edge_mask_cost_boundary_agree(typed_graph, engine, shape, monkeypatch):
    """Either side of the optimization boundary must return the same answer.

    The candidate-row form and the whole-column form are two implementations of one
    predicate; the cost guard switches between them mid-traversal based on how much has
    been gathered. That switch is only safe if the two forms agree cell-for-cell, so pin
    it directly: force each side via GFQL_INDEX_CANDIDATE_EDGE_MASK and compare, with the
    unindexed scan as a third opinion so a shared bug in both forms cannot hide.
    """
    from graphistry.Engine import Engine as _E, df_to_engine

    g = typed_graph
    if engine == "polars":
        g = g.edges(df_to_engine(g._edges, _E.POLARS), "src", "dst").nodes(
            df_to_engine(g._nodes, _E.POLARS), "id")
    gi = g.gfql_index_all(engine=engine)
    seeds = g._nodes[:1] if engine == "pandas" else g._nodes.head(1)
    kw = dict(one_hop=dict(hops=1, direction="forward"),
              two_hop=dict(hops=2, direction="forward"),
              fixed_point=dict(to_fixed_point=True, direction="forward"),
              undirected=dict(to_fixed_point=True, direction="undirected"))[shape]
    kwargs = dict(return_as_wave_front=True, edge_match={"etype": 1}, engine=engine, **kw)

    def run():
        return gi.hop(nodes=seeds, **kwargs)

    monkeypatch.setenv("GFQL_INDEX_CANDIDATE_EDGE_MASK", "1")
    candidate = run()
    monkeypatch.setenv("GFQL_INDEX_CANDIDATE_EDGE_MASK", "0")
    whole_column = run()
    monkeypatch.delenv("GFQL_INDEX_CANDIDATE_EDGE_MASK", raising=False)
    scan = g.hop(nodes=seeds, **kwargs)   # no index at all — independent oracle

    def pairs(gg):
        df = gg._edges
        col = (lambda c: df[c].to_list()) if hasattr(df[df.columns[0]], "to_list") \
            else (lambda c: df[c].tolist())
        return sorted(zip(col("src"), col("dst")))

    assert pairs(candidate) == pairs(whole_column), f"[{shape}] the two forms disagree"
    assert pairs(candidate) == pairs(scan), f"[{shape}] both forms disagree with the scan"

    def node_ids(gg):
        s = gg._nodes["id"]
        return set(s.to_list() if hasattr(s, "to_list") else s.tolist())

    # The two forms must agree with each other EXACTLY — that is the boundary property this
    # test exists for, and it holds on nodes as well as edges.
    assert node_ids(candidate) == node_ids(whole_column), f"[{shape}] node sets differ"
    assert node_ids(candidate) == node_ids(scan), f"[{shape}] node set differs from the scan"


@pytest.mark.parametrize("engine", _cpu_engines())
@pytest.mark.parametrize("shape", ["one_hop", "two_hop", "fixed_point", "undirected"])
@pytest.mark.route_engaged("index-hop")
def test_indexed_wavefront_node_set_matches_the_scan(typed_graph, engine, shape):
    """The index must not change WHICH NODES a wave-front hop reports, only how fast it
    gets there — the scan is the oracle."""
    from graphistry.Engine import Engine as _E, df_to_engine

    g = typed_graph
    if engine == "polars":
        g = g.edges(df_to_engine(g._edges, _E.POLARS), "src", "dst").nodes(
            df_to_engine(g._nodes, _E.POLARS), "id")
    gi = g.gfql_index_all(engine=engine)
    seeds = g._nodes[:1] if engine == "pandas" else g._nodes.head(1)
    kw = dict(one_hop=dict(hops=1, direction="forward"),
              two_hop=dict(hops=2, direction="forward"),
              fixed_point=dict(to_fixed_point=True, direction="forward"),
              undirected=dict(to_fixed_point=True, direction="undirected"))[shape]
    kwargs = dict(return_as_wave_front=True, edge_match={"etype": 1}, engine=engine, **kw)

    def node_ids(gg):
        s = gg._nodes["id"]
        return set(s.to_list() if hasattr(s, "to_list") else s.tolist())

    assert node_ids(gi.hop(nodes=seeds, **kwargs)) == node_ids(g.hop(nodes=seeds, **kwargs))


@pytest.mark.route_engaged("index-hop")
@pytest.mark.parametrize("engine", _cpu_engines())
def test_forcing_the_whole_column_mask_actually_changes_the_path(typed_graph, engine, monkeypatch):
    """The negative side of the boundary must be reachable — otherwise the test above is
    comparing the candidate-row form against itself and proves nothing."""
    from graphistry.Engine import Engine as _E, df_to_engine
    from graphistry.compute.gfql.index import traverse as _traverse

    g = typed_graph
    if engine == "polars":
        g = g.edges(df_to_engine(g._edges, _E.POLARS), "src", "dst").nodes(
            df_to_engine(g._nodes, _E.POLARS), "id")
    gi = g.gfql_index_all(engine=engine)
    seeds = g._nodes[:1] if engine == "pandas" else g._nodes.head(1)
    kwargs = dict(hops=1, return_as_wave_front=True, edge_match={"etype": 1}, engine=engine)

    seen = []
    orig = _traverse._gather_series

    def spy(series, rows, eng):
        seen.append(int(len(rows)))
        return orig(series, rows, eng)

    monkeypatch.setattr(_traverse, "_gather_series", spy)

    monkeypatch.setenv("GFQL_INDEX_CANDIDATE_EDGE_MASK", "1")
    gi.hop(nodes=seeds, **kwargs)
    assert seen, "candidate-row path did not gather — the ON side never engaged"

    seen.clear()
    monkeypatch.setenv("GFQL_INDEX_CANDIDATE_EDGE_MASK", "0")
    gi.hop(nodes=seeds, **kwargs)
    assert not seen, "OFF side still gathered candidate rows — the switch does nothing"


@pytest.mark.parametrize(
    "index_kinds, edge, expected_kinds",
    [
        (("edge_out_adj",), e_forward, "edge_out_adj"),
        (("edge_in_adj",), e_reverse, "edge_in_adj"),
    ],
)
@pytest.mark.parametrize(
    "resident_engine, requested_engine",
    [("pandas", "polars"), ("polars", "pandas")],
)
@pytest.mark.route_engaged("index-hop", "polars-plain")
def test_explain_reports_bidirectional_engine_mismatch(
    graph, index_kinds, edge, expected_kinds, resident_engine, requested_engine
):
    """#1767: a valid foreign-engine index must explain its scan, not fail silently."""
    pytest.importorskip("polars")
    gi = graph
    for index_kind in index_kinds:
        gi = gi.create_index(index_kind, engine=resident_engine)
    shown = gi.show_indexes()
    assert all(bool(valid) for valid in shown["valid"].tolist())

    report = gi.gfql_explain(
        [n({"id": 0}), edge(hops=1)],
        index_policy="use",
        engine=requested_engine,
    )

    assert report["used_index"] is False, report
    assert report["decision_reason"] == (
        f"resident {expected_kinds} index "
        f"engine={resident_engine}, requested engine={requested_engine} -> scan"
    ), report


@pytest.mark.parametrize(
    "resident_engine, requested_engine",
    [("pandas", "polars"), ("polars", "pandas")],
)
def test_engine_mismatch_reason_reports_all_undirected_indexes(
    graph, resident_engine, requested_engine
):
    """The undirected diagnostic reports every valid resident foreign-engine index."""
    from graphistry.Engine import Engine

    pytest.importorskip("polars")
    gi = graph
    for index_kind in ("edge_out_adj", "edge_in_adj"):
        gi = gi.create_index(index_kind, engine=resident_engine)
    shown = gi.show_indexes()
    assert all(bool(valid) for valid in shown["valid"].tolist())

    reason = _engine_mismatch_reason(get_registry(gi), "undirected", Engine(requested_engine))

    assert reason == (
        "resident edge_out_adj, edge_in_adj index "
        f"engine={resident_engine}, requested engine={requested_engine} -> scan"
    ), reason


# ---------------------------------------------------------------------------
# 1743: engine=auto on polars-frame graphs routes to the native polars engine,
# so a polars-engine index built explicitly is actually consulted through
# g.gfql(...) with NO engine argument. Regression pin for the #1767 cliff:
# before the AUTO route, resolve_engine(AUTO) mapped polars frames to pandas,
# so the resident polars index was engine-mismatched and every query scanned.
# ---------------------------------------------------------------------------

def _polars_indexed_graph():
    pl = pytest.importorskip("polars")
    nodes = pd.DataFrame({
        "id": np.arange(1, 13, dtype=np.int64),
        "public": np.arange(100, 112, dtype=np.int64),
    })
    edges = pd.DataFrame({
        "src": [1, 1, 1, 2, 2, 3, 4, 5, 6, 8],
        "dst": [2, 2, 3, 4, 5, 5, 6, 6, 7, 1],
        "type": ["A", "A", "A", "B", "B", "B", "C", "C", "D", "REV"],
    })
    g = graphistry.nodes(pl.from_pandas(nodes), "id").edges(
        pl.from_pandas(edges), "src", "dst"
    )
    return g.gfql_index_all(engine="polars")


@pytest.mark.route_engaged("index-hop")
def test_auto_engine_gfql_serves_polars_index_1767_cliff():
    """#1767 cliff pin: polars frames + explicit polars index + gfql with NO engine
    argument must serve path=index on engine=polars (AUTO routes native, so the
    resident index is no longer engine-mismatched into a silent scan)."""
    from graphistry.compute.gfql.index import index_trace

    gi = _polars_indexed_graph()
    q = ("MATCH (source {public:100})-[:A]->(destination) "
         "RETURN destination.public AS destination ORDER BY destination")
    with index_trace() as steps:
        out = gi.gfql(q)  # no engine argument: default AUTO, default index policy
    assert "polars" in type(out._nodes).__module__, "AUTO must answer in polars frames"
    served = [s for s in steps if s.get("served") is True]
    assert served, ("no index-served step; AUTO fell off the polars route", steps)
    for s in served:
        assert s.get("path") == "index", steps
        assert s.get("engine") == "polars", steps
    assert out._nodes["destination"].to_list() == [101, 102]


@pytest.mark.route_engaged("index-hop")
def test_auto_engine_hop_agreed_gates_never_mismatch_1767():
    """Direct g.hop() with no engine on a polars-frame indexed graph: modern AUTO
    serves natively in polars (bridge-to-pandas was the 1767-era accident), and
    with build/query gates agreed the engine_mismatch decline CANNOT occur --
    every trace decision is an honest cost/coverage code on the agreed engine.
    Whether the index serves or scans on any given fixture is the cost gate's
    call, deliberately not pinned here."""
    from graphistry.compute.gfql.index import index_trace

    gi = _polars_indexed_graph()
    seeds = pd.DataFrame({"id": [1]})
    with index_trace() as steps:
        out = gi.hop(nodes=seeds, hops=1, direction="forward")  # no engine argument
    assert "polars" in type(out._nodes).__module__, (
        "modern AUTO serves hop natively on polars frames")
    assert steps, "expected trace decisions"
    for st in steps:
        assert st.get("decision_code") != "engine_mismatch", steps
        assert st.get("engine") == "polars", steps


#: Every kind `show_indexes` reports: the four registry indexes plus the build-time facts.
ALL_REPORTED_KINDS = {
    "edge_out_adj", "edge_in_adj", "node_id", "node_prop",
    "category", "endpoint_rows", "temporal_text",
}


class TestShowIndexesEngineUsability:
    """#1767 disposition: ``show_indexes`` must stop reporting an index as fine when
    the resolved query engine cannot use it. ``valid`` stays fingerprint-only (BC);
    ``query_engine``/``usable``/``reason`` add the engine-usability signal, reusing
    #1838's mismatch-reason wording."""

    def test_matching_engine_reports_usable(self, graph):
        g = graph.create_index("edge_out_adj", engine="pandas")
        row = g.show_indexes().iloc[0]
        assert bool(row["valid"]) is True
        assert row["query_engine"] == "pandas"
        assert bool(row["usable"]) is True
        assert row["reason"] is None

    def test_polars_index_auto_query_usable_the_1841_flip(self, graph):
        """THE #1841 FLIP: this exact cell pinned ``usable=False`` on master ("polars
        index, AUTO resolves pandas -> engine-unusable"). With #1743's AUTO routing
        underneath (all-polars-frame graphs run the native polars engine) and the
        index layer's matching AUTO resolution, the truthful answer for an AUTO
        query against a polars index on polars frames is now: it SERVES."""
        pytest.importorskip("polars")
        gi = graph.create_index("edge_out_adj", engine="polars")
        row = gi.show_indexes().iloc[0]  # AUTO: polars frames now resolve polars
        assert bool(row["valid"]) is True
        assert row["query_engine"] == "polars"
        assert bool(row["usable"]) is True
        assert row["reason"] is None
        # The mismatch diagnostic itself is alive and unchanged: previewing an
        # explicit pandas query against the same polars index still says not-usable,
        # with the #1838 wording.
        row_pd = gi.show_indexes(engine="pandas").iloc[0]
        assert bool(row_pd["valid"]) is True
        assert row_pd["query_engine"] == "pandas"
        assert bool(row_pd["usable"]) is False
        assert row_pd["reason"] == (
            "resident edge_out_adj index engine=polars, requested engine=pandas -> scan"
        )

    def test_polars_index_explicit_polars_query_usable(self, graph):
        pytest.importorskip("polars")
        gi = graph.create_index("edge_out_adj", engine="polars")
        row = gi.show_indexes(engine="polars").iloc[0]
        assert bool(row["valid"]) is True
        assert row["query_engine"] == "polars"
        assert bool(row["usable"]) is True
        assert row["reason"] is None

    def test_pandas_index_explicit_polars_query_not_usable(self, graph):
        g = graph.create_index("edge_out_adj", engine="pandas")
        row = g.show_indexes(engine="polars").iloc[0]
        assert bool(row["valid"]) is True
        assert bool(row["usable"]) is False
        assert row["reason"] == (
            "resident edge_out_adj index engine=pandas, requested engine=polars -> scan"
        )

    def test_stale_index_not_usable_even_when_engine_matches(self, graph):
        g = graph.create_index("edge_out_adj", engine="pandas")
        rng = np.random.default_rng(3)
        g2 = g.edges(
            pd.DataFrame({"src": rng.integers(0, 2000, 50), "dst": rng.integers(0, 2000, 50)}),
            "src", "dst",
        )
        row = g2.show_indexes().iloc[0]
        assert bool(row["valid"]) is False
        assert row["query_engine"] == "pandas"
        assert bool(row["usable"]) is False
        assert row["reason"] == "stale fingerprint (frames rebound since build) -> rebuild"

    def test_stale_and_engine_mismatched_reports_both(self, graph):
        pytest.importorskip("polars")
        gi = graph.create_index("edge_out_adj", engine="polars")
        rng = np.random.default_rng(4)
        g2 = gi.edges(
            pd.DataFrame({"src": rng.integers(0, 2000, 50), "dst": rng.integers(0, 2000, 50)}),
            "src", "dst",
        )
        row = g2.show_indexes(engine="polars").iloc[0]
        assert bool(row["valid"]) is False
        assert bool(row["usable"]) is False
        assert row["reason"] == "stale fingerprint (frames rebound since build) -> rebuild"
        row_pd = g2.show_indexes(engine="pandas").iloc[0]
        assert bool(row_pd["usable"]) is False
        assert row_pd["reason"] == (
            "resident edge_out_adj index engine=polars, requested engine=pandas -> scan"
            "; stale fingerprint (frames rebound since build) -> rebuild"
        )

    def test_every_kind_carries_per_row_reason(self, graph):
        pytest.importorskip("polars")
        gi = graph.gfql_index_all(engine="polars")
        gi = gi.create_index("node_prop", column="lab", engine="polars")
        # AUTO now resolves polars on the coerced-polars frames (#1743 alignment):
        # every kind is usable with no reason.
        si_auto = gi.show_indexes()
        # The build-time facts report here too: an index the memory signal cannot see is
        # memory nobody can tell they are paying for.
        assert set(si_auto["kind"]) == ALL_REPORTED_KINDS
        assert si_auto["valid"].all()
        assert si_auto["usable"].all()
        assert si_auto["reason"].isna().all()
        # The per-row mismatch reason still fires per kind under an explicit
        # mismatched engine preview.
        si = gi.show_indexes(engine="pandas")
        assert set(si["kind"]) == ALL_REPORTED_KINDS
        assert si["valid"].all()
        assert not si["usable"].any()
        for _, row in si.iterrows():
            assert row["reason"] == (
                f"resident {row['kind']} index engine=polars, "
                "requested engine=pandas -> scan"
            )

    def test_show_indexes_ddl_surface_respects_engine(self, graph):
        pytest.importorskip("polars")
        gi = graph.create_index("edge_out_adj", engine="polars")
        # AUTO through the DDL surface also reports the routed truth now (#1743
        # alignment): this asserted usable=False before the index-AUTO rework.
        si_auto = gi.gfql("SHOW GFQL INDEXES")
        assert si_auto.iloc[0]["query_engine"] == "polars"
        assert bool(si_auto.iloc[0]["usable"]) is True
        si_pl = gi.gfql("SHOW GFQL INDEXES", engine="polars")
        assert bool(si_pl.iloc[0]["usable"]) is True
        assert si_pl.iloc[0]["reason"] is None
        si_pd = gi.gfql("SHOW GFQL INDEXES", engine="pandas")
        assert bool(si_pd.iloc[0]["usable"]) is False
        assert si_pd.iloc[0]["reason"] == (
            "resident edge_out_adj index engine=polars, requested engine=pandas -> scan"
        )

    def test_cudf_index_pandas_query_not_usable(self, graph):
        pytest.importorskip("cudf")
        gi = graph.create_index("edge_out_adj", engine="cudf")
        row = gi.show_indexes(engine="pandas").iloc[0]
        assert bool(row["valid"]) is True
        assert bool(row["usable"]) is False
        assert row["reason"] == (
            "resident edge_out_adj index engine=cudf, requested engine=pandas -> scan"
        )
        row_auto = gi.show_indexes().iloc[0]  # AUTO on cudf frames resolves cudf
        assert row_auto["query_engine"] == "cudf"
        assert bool(row_auto["usable"]) is True


class TestIndexAutoPreservesPolarsFrames:
    """Rework of #1767, stacked on #1743's AUTO routing.

    ``gfql_index_all(engine='auto')`` on a polars graph must index in place, NOT
    coerce-and-replace the frames with pandas: the legacy AUTO mapping made
    create_index swap the frames, so every later polars hop paid a full-frame
    conversion per call while the pandas-engine index could never
    fingerprint-match. A 2026-07 revision was retracted because the query-side
    AUTO routing was not underneath it, regressing the default path to the scan
    floor (#1767 thread; magnitudes receipted in pyg-bench).
    ``test_inversion_auto_index_auto_gfql_serves_polars_index`` pins that exact
    scenario inverted into the win."""

    def _pl_graph(self):
        pl = pytest.importorskip("polars")
        ndf = pl.DataFrame({"id": [0, 1, 2, 3], "type": ["a", "b", "a", "b"]})
        edf = pl.DataFrame({"src": [0, 1, 2], "dst": [1, 2, 3]})
        return graphistry.nodes(ndf, "id").edges(edf, "src", "dst")

    def test_auto_keeps_polars_frames_and_polars_index(self):
        from graphistry.Engine import Engine
        g = self._pl_graph()
        gi = g.gfql_index_all()  # AUTO
        assert "polars" in type(gi._nodes).__module__
        assert "polars" in type(gi._edges).__module__
        # frames indexed in place: identity preserved so get_valid's `is` check holds
        assert gi._edges is g._edges
        from graphistry.compute.gfql.index import show_indexes
        idx = show_indexes(gi)
        assert set(idx["engine"]) == {Engine.POLARS.value}
        assert idx["valid"].all()

    def test_col_stats_auto_keeps_polars_frames_too(self):
        """gfql_index_col_stats is its own public entry point onto the same AUTO
        gate; when it used plain resolve_engine it silently un-preserved the
        frames as the LAST step of gfql_index_all."""
        g = self._pl_graph()
        gi = g.gfql_index_col_stats()  # AUTO, no engine argument
        assert "polars" in type(gi._nodes).__module__
        assert gi._edges is g._edges

    def test_col_stats_auto_narrows_lazy_frames(self):
        """The discriminating arm: plain resolve_engine resolves LazyFrame
        graphs to POLARS, and a col-stats build cannot gather rows from a lazy
        plan -- it crashes. The index gate must narrow instead, so the same call
        ANSWERS (any engine, no raise)."""
        pytest.importorskip("polars")
        g = self._pl_graph()
        gl = graphistry.nodes(g._nodes.lazy(), "id").edges(g._edges.lazy(), "src", "dst")
        gi = gl.gfql_index_col_stats()  # AUTO on lazy frames must not crash
        assert gi is not None

    @pytest.mark.route_engaged("index-hop")
    def test_inversion_auto_index_auto_gfql_serves_polars_index(self):
        """THE INVERSION PIN. The exact scenario the retracted #1767 regressed
        to the scan floor: ``gfql_index_all()`` with NO engine + ``g.gfql(<index-
        served query>)`` with NO engine. Old world: AUTO built a polars index,
        AUTO query resolved pandas, ``get_valid`` declined on engine AND frame
        identity, every hop paid the O(E) scan. With #1743's routing underneath,
        the same two default-spelling calls stay on the resident polars index:
        path=index, engine=polars, per ``index_trace()``."""
        pl = pytest.importorskip("polars")
        from graphistry.compute.gfql.index import index_trace

        nodes = pd.DataFrame({
            "id": np.arange(1, 13, dtype=np.int64),
            "public": np.arange(100, 112, dtype=np.int64),
        })
        edges = pd.DataFrame({
            "src": [1, 1, 1, 2, 2, 3, 4, 5, 6, 8],
            "dst": [2, 2, 3, 4, 5, 5, 6, 6, 7, 1],
            "type": ["A", "A", "A", "B", "B", "B", "C", "C", "D", "REV"],
        })
        g = graphistry.nodes(pl.from_pandas(nodes), "id").edges(
            pl.from_pandas(edges), "src", "dst"
        )
        gi = g.gfql_index_all()  # NO engine argument: AUTO
        q = ("MATCH (source {public:100})-[:A]->(destination) "
             "RETURN destination.public AS destination ORDER BY destination")
        with index_trace() as steps:
            out = gi.gfql(q)  # NO engine argument: AUTO
        assert "polars" in type(out._nodes).__module__, "AUTO must answer in polars frames"
        served = [s for s in steps if s.get("served") is True]
        assert served, ("no index-served step; the AUTO index/AUTO query pair "
                        "fell back to the scan — the retracted-#1767 cliff", steps)
        for s in served:
            assert s.get("path") == "index", steps
            assert s.get("engine") == "polars", steps
        assert out._nodes["destination"].to_list() == [101, 102]
        # value parity vs BOTH explicit-engine spellings of the same query
        gi_pl = g.gfql_index_all(engine="polars")
        out_pl = gi_pl.gfql(q, engine="polars")
        assert out._nodes["destination"].to_list() == out_pl._nodes["destination"].to_list()
        g_pd = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
        gi_pd = g_pd.gfql_index_all(engine="pandas")
        out_pd = gi_pd.gfql(q, engine="pandas")
        assert out._nodes["destination"].to_list() == out_pd._nodes["destination"].tolist()

    def test_auto_built_index_reports_usable_under_auto(self):
        """The #1841 flip on the ALL-DEFAULT spelling: an AUTO-built index on a
        polars graph reports usable=True under AUTO resolution (it used to be the
        not-usable combination show_indexes was taught to call out)."""
        pytest.importorskip("polars")
        from graphistry.compute.gfql.index import show_indexes
        gi = self._pl_graph().gfql_index_all()  # AUTO build
        si = show_indexes(gi)  # AUTO resolution
        assert len(si) > 0
        assert set(si["query_engine"]) == {"polars"}
        assert si["valid"].all()
        assert si["usable"].all()
        assert si["reason"].isna().all()

    @pytest.mark.route_engaged("index-hop")
    def test_auto_polars_hop_engages_index(self, monkeypatch):
        # big enough that one seed passes the frontier-fraction cost gate
        pl = pytest.importorskip("polars")
        import graphistry.compute.gfql.index.api as index_api
        rng = np.random.default_rng(0)
        n_nodes, m = 2000, 12000
        ndf = pl.DataFrame({"id": np.arange(n_nodes)})
        edf = pl.DataFrame({"src": rng.integers(0, n_nodes, m), "dst": rng.integers(0, n_nodes, m)})
        g = graphistry.nodes(ndf, "id").edges(edf, "src", "dst").gfql_index_all()
        hits = []
        orig = index_api.index_seeded_hop

        def spy(*a, **k):
            out = orig(*a, **k)
            hits.append(out is not None)  # None = scan fallback; only a real serve counts
            return out
        monkeypatch.setattr(index_api, "index_seeded_hop", spy)
        r = g.hop(nodes=pl.DataFrame({"id": [7]}), hops=1, direction="forward", engine="polars")
        assert any(hits), "resident polars index did not SERVE the polars hop (call alone is not service)"
        # parity vs the pandas indexed oracle on the same data
        gp = graphistry.nodes(ndf.to_pandas(), "id").edges(edf.to_pandas(), "src", "dst").gfql_index_all()
        rp = gp.hop(nodes=pd.DataFrame({"id": [7]}), hops=1, direction="forward", engine="pandas")
        assert sorted(r._nodes.get_column("id").to_list()) == sorted(rp._nodes["id"].tolist())

    def test_explicit_engine_still_coerces(self):
        g = self._pl_graph()
        gi = g.gfql_index_all(engine="pandas")
        assert isinstance(gi._edges, pd.DataFrame)
        from graphistry.compute.gfql.index import show_indexes
        assert set(show_indexes(gi)["engine"]) == {"pandas"}

    def test_edges_only_polars_keeps_legacy_pandas_path(self):
        # nodes=None stays legacy: create_index('node_id')'s materialize_nodes()
        # cannot yet produce polars nodes from polars edges (pre-existing gap), so
        # AUTO must not guess polars into a crash. Post-build frames are pandas, so
        # later AUTO queries route pandas and the index still serves (consistent).
        pl = pytest.importorskip("polars")
        g = graphistry.edges(
            pl.DataFrame({"src": [0, 1, 2], "dst": [1, 2, 3]}), "src", "dst"
        )
        gi = g.gfql_index_all()
        assert isinstance(gi._nodes, pd.DataFrame)
        assert isinstance(gi._edges, pd.DataFrame)
        from graphistry.compute.gfql.index import show_indexes
        assert set(show_indexes(gi)["engine"]) == {"pandas"}

    def test_nodes_only_polars_keeps_legacy_pandas_path(self):
        pl = pytest.importorskip("polars")
        gi = (
            graphistry.nodes(pl.DataFrame({"id": [0, 1, 2]}), "id")
            .create_index("node_id")
        )
        assert isinstance(gi._nodes, pd.DataFrame)
        from graphistry.compute.gfql.index import show_indexes
        assert set(show_indexes(gi)["engine"]) == {"pandas"}

    def test_lazyframe_auto_keeps_legacy_pandas_path(self):
        # M1 pin: LazyFrame frames under AUTO must coerce to pandas like master
        # (the eager-polars-only gate), never crash in a polars index build.
        pl = pytest.importorskip("polars")
        g = graphistry.nodes(pl.LazyFrame({"id": [0, 1, 2]}), "id").edges(
            pl.LazyFrame({"src": [0, 1], "dst": [1, 2]}), "src", "dst")
        gi = g.gfql_index_all()
        from graphistry.compute.gfql.index import show_indexes
        assert set(show_indexes(gi)["engine"]) == {"pandas"}

    def test_pandas_auto_stays_pandas(self):
        ndf = pd.DataFrame({"id": [0, 1, 2]})
        edf = pd.DataFrame({"src": [0, 1], "dst": [1, 2]})
        gi = (
            graphistry.nodes(ndf, "id")
            .edges(edf, "src", "dst")
            .gfql_index_all()
        )
        assert isinstance(gi._nodes, pd.DataFrame)
        assert isinstance(gi._edges, pd.DataFrame)
        from graphistry.compute.gfql.index import show_indexes
        si = show_indexes(gi)
        assert set(si["engine"]) == {"pandas"}
        assert si["usable"].all()  # pandas graphs: AUTO unchanged, still served

    def test_cudf_auto_stays_cudf(self):
        cudf = pytest.importorskip("cudf")
        ndf = cudf.DataFrame({"id": [0, 1, 2]})
        edf = cudf.DataFrame({"src": [0, 1], "dst": [1, 2]})
        gi = (
            graphistry.nodes(ndf, "id")
            .edges(edf, "src", "dst")
            .gfql_index_all()
        )
        assert isinstance(gi._nodes, cudf.DataFrame)
        assert isinstance(gi._edges, cudf.DataFrame)
        from graphistry.compute.gfql.index import show_indexes
        assert set(show_indexes(gi)["engine"]) == {"cudf"}

    @pytest.mark.parametrize("polars_side", ["nodes", "edges"])
    def test_mixed_eager_frames_keep_legacy_pandas_path(self, polars_side):
        pl = pytest.importorskip("polars")
        if polars_side == "nodes":
            ndf = pl.DataFrame({"id": [0, 1, 2]})
            edf = pd.DataFrame({"src": [0, 1], "dst": [1, 2]})
        else:
            ndf = pd.DataFrame({"id": [0, 1, 2]})
            edf = pl.DataFrame({"src": [0, 1], "dst": [1, 2]})
        gi = (
            graphistry.nodes(ndf, "id")
            .edges(edf, "src", "dst")
            .gfql_index_all()
        )
        assert isinstance(gi._nodes, pd.DataFrame)
        assert isinstance(gi._edges, pd.DataFrame)
        from graphistry.compute.gfql.index import show_indexes
        assert set(show_indexes(gi)["engine"]) == {"pandas"}


# ---- #1913: a STALE adjacency index must not survive an .edges() rebind ---------------
# Root cause: both chain executors attach a synthetic per-edge id column and then called
# ``registry.rebind_edges()`` UNCONDITIONALLY. rebind_edges validated only the NEW frame's
# structural fingerprint (row count + bound cols + engine), never that the index was still
# live for the frame it was augmenting. So after an ordinary ``g.edges(other_frame)`` -- the
# identity guard having ALREADY missed -- a same-row-count frame re-passed the structural
# check and a CSR built over the OLD edges was re-marked valid for the NEW ones: silent
# wrong answers on pandas and polars, including a plain ``df.sort_values`` permutation of
# the SAME edge set. Shipped in 0.58.0 (9b121e4fb, 129d72cb4).
#
# The contract these pins hold: staleness always falls back to the scan (still correct),
# never a re-pointed index -- while the executor's own shallow augmentation of a frame the
# index IS live for keeps engaging.

_I1913_NN = 4000
_I1913_2HOP = [n({"id": 0}), e_forward(), n(), e_forward(), n()]
_I1913_VARLEN = [n({"id": 0}), e_forward(min_hops=1, max_hops=3), n()]


def _i1913_conv(df, engine):
    if engine == "polars":
        import polars as pl
        return pl.from_pandas(df)
    return df


def _i1913_ids(g, ops, engine):
    # Result frame type follows the SERVING engine, not the requested one (a
    # cudf/polars-gpu request can hand back a polars Series), and the three
    # Series types spell this differently: polars/pandas `to_list`, cudf
    # `to_arrow().to_pylist()` -- cudf HAS `tolist` but it raises on purpose.
    ids = g.gfql(ops, engine=engine)._nodes["id"]
    # cudf's to_list AND tolist both raise on purpose (host-transfer guard), so
    # attribute probing cannot discriminate -- sniff the module, as dtypes.py does.
    if type(ids).__module__.startswith("cudf"):
        return sorted(ids.to_arrow().to_pylist())
    if hasattr(ids, "to_list"):  # polars, pandas
        return sorted(ids.to_list())
    return sorted(ids.tolist())


def _i1913_frames(nn=_I1913_NN):
    """A path graph 0->1->...->nn-1 (2-hop from 0 is unambiguous: [0, 1, 2])."""
    ndf = pd.DataFrame({"id": list(range(nn))})
    edf = pd.DataFrame({"s": list(range(nn - 1)), "d": list(range(1, nn))})
    return ndf, edf


def _i1913_indexed(ndf, edf, engine):
    g = graphistry.nodes(_i1913_conv(ndf, engine), "id").edges(_i1913_conv(edf, engine), "s", "d")
    return g.gfql_index_all(engine=engine)


# GPU lanes PROVEN affected by #1913 (dgx: cuDF and polars-gpu both returned the
# stale-index answer pre-fix, correct post-fix), so these two correctness pins run
# the full ENGINES matrix. On a box with cudf importable but no device they fail
# like every other cudf-parameterized test here; the dgx sweep is their real gate.
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("ops", [_I1913_2HOP, _I1913_VARLEN], ids=["two-hop", "var-length"])
def test_rebind_to_different_values_does_not_resurrect_the_index(engine, ops):
    """SAME row count, DIFFERENT edges: the reported silent-wrong repro. Multi-hop and
    variable-length shapes both, since the single-hop seed never went through the rebind."""
    ndf, edf = _i1913_frames()
    rng = np.random.default_rng(0)
    perm = rng.permutation(_I1913_NN)
    other = pd.DataFrame({"s": perm[:-1], "d": perm[1:]})
    assert len(other) == len(edf)

    oracle = _i1913_ids(
        graphistry.nodes(_i1913_conv(ndf, engine), "id").edges(_i1913_conv(other, engine), "s", "d"),
        ops, engine)
    gi = _i1913_indexed(ndf, edf, engine)
    _i1913_ids(gi, ops, engine)  # warm: build + engage over the ORIGINAL edges
    rebound = gi.edges(_i1913_conv(other, engine), "s", "d")
    assert _i1913_ids(rebound, ops, engine) == oracle


# GPU lanes PROVEN affected by #1913 (dgx: cuDF and polars-gpu both returned the
# stale-index answer pre-fix, correct post-fix), so these two correctness pins run
# the full ENGINES matrix. On a box with cudf importable but no device they fail
# like every other cudf-parameterized test here; the dgx sweep is their real gate.
@pytest.mark.parametrize("engine", ENGINES)
def test_rebind_to_a_row_permutation_does_not_resurrect_the_index(engine):
    """``df.sort_values(...)`` is an ordinary user action and preserves the edge SET, so
    every structural check passes -- yet the CSR's row positions are now meaningless."""
    ndf, edf = _i1913_frames()
    permuted = edf.sort_values("d", ascending=False).reset_index(drop=True)

    oracle = _i1913_ids(
        graphistry.nodes(_i1913_conv(ndf, engine), "id").edges(_i1913_conv(permuted, engine), "s", "d"),
        _I1913_2HOP, engine)
    assert oracle == [0, 1, 2]  # hand oracle: a permutation cannot change the answer
    gi = _i1913_indexed(ndf, edf, engine)
    _i1913_ids(gi, _I1913_2HOP, engine)
    rebound = gi.edges(_i1913_conv(permuted, engine), "s", "d")
    assert _i1913_ids(rebound, _I1913_2HOP, engine) == oracle


@pytest.mark.parametrize("engine", _cpu_engines())
def test_rebind_to_a_different_row_count_stays_correct(engine):
    """The case the structural fingerprint already caught -- pinned so the #1913 guard
    cannot be 'simplified' into dropping the row-count check it subsumes."""
    ndf, edf = _i1913_frames()
    fewer = edf.iloc[:-500].reset_index(drop=True)

    oracle = _i1913_ids(
        graphistry.nodes(_i1913_conv(ndf, engine), "id").edges(_i1913_conv(fewer, engine), "s", "d"),
        _I1913_2HOP, engine)
    gi = _i1913_indexed(ndf, edf, engine)
    _i1913_ids(gi, _I1913_2HOP, engine)
    assert _i1913_ids(gi.edges(_i1913_conv(fewer, engine), "s", "d"), _I1913_2HOP, engine) == oracle


@pytest.mark.parametrize("engine", _cpu_engines())
def test_shallow_augmentation_rebind_stays_correct(engine):
    """``E.assign(w=...)`` / a deep copy preserve the src/dst values, so these were CORRECT
    before the fix -- pinned so the guard cannot regress them into wrong answers either.

    They are now served by the SCAN: a caller-supplied frame carries no promise that its
    values were preserved, and no structural check can tell ``E.copy(deep=True)`` from a
    same-shaped different edge set. Correctness first; the executor's own augmentation
    still engages -- see the engagement pin below.
    """
    ndf, edf = _i1913_frames()
    for label, aug in (("assign", edf.assign(w=1)), ("deep-copy", edf.copy(deep=True))):
        aug_e = _i1913_conv(aug, engine)
        oracle = _i1913_ids(
            graphistry.nodes(_i1913_conv(ndf, engine), "id").edges(aug_e, "s", "d"),
            _I1913_2HOP, engine)
        assert oracle == [0, 1, 2], label
        gi = _i1913_indexed(ndf, edf, engine)
        _i1913_ids(gi, _I1913_2HOP, engine)
        assert _i1913_ids(gi.edges(aug_e, "s", "d"), _I1913_2HOP, engine) == oracle, label


@pytest.mark.route_engaged("index-hop")
@pytest.mark.parametrize("engine", _cpu_engines())
def test_i1913_guard_keeps_the_executor_rebind_engaging(typed_graph, engine):
    """WHAT THE GUARD MUST NOT COST: the chain's own synthetic-edge-id augmentation is
    derived from a frame the index IS live for, so it still migrates and the seeded hop is
    served from the index rather than the scan. Engagement, not just correctness --
    a fix that disabled the index everywhere would 'pass' every correctness pin above.
    (The GPU lanes of the same assertion are already carried by
    ``test_chain_typed_edge_engages_index`` / ``test_chain_untyped_engages_index``.)"""
    from graphistry.compute.gfql.index import index_trace

    gi = typed_graph.gfql_index_all(engine=engine)
    rep = gi.gfql_explain(_TYPED_CHAIN, index_policy="use", engine=engine)
    assert rep["used_index"] is True, (engine, rep)
    with index_trace() as steps:
        gi.gfql(_TYPED_CHAIN, index_policy="use", engine=engine)
    assert any(step["path"] == "index" for step in steps), (engine, steps)


def test_rebind_edges_refuses_an_index_already_stale_for_the_augmented_frame():
    """THE GAP the two older rebind tests miss: both start from an index that is ALREADY
    VALID for the frame being augmented. Here the index is live for ``edf`` while the
    frame handed over descends from ``other`` -- same row count, same columns, different
    edges. The migration must refuse, and must not corrupt the entry it declined."""
    from graphistry.Engine import Engine as _E
    from graphistry.compute.gfql.index import get_registry
    from graphistry.compute.gfql.index.registry import EDGE_IN_ADJ, EDGE_OUT_ADJ

    rng = np.random.default_rng(4)
    edf = pd.DataFrame({"src": rng.integers(0, 100, 500), "dst": rng.integers(0, 100, 500)})
    other = pd.DataFrame({"src": rng.integers(0, 100, 500), "dst": rng.integers(0, 100, 500)})
    ndf = pd.DataFrame({"id": np.arange(100)})
    gi = graphistry.nodes(ndf, "id").edges(edf, "src", "dst").gfql_index_all(engine="pandas")
    reg = get_registry(gi)

    aug = other.copy(deep=False)          # exactly what the chain executor builds...
    aug["__synthetic_id__"] = aug.index   # ...but from a frame the index never saw
    reg2 = reg.rebind_edges(aug, other)
    for kind in (EDGE_OUT_ADJ, EDGE_IN_ADJ):
        assert reg2.get_valid(kind, aug, ("src", "dst"), _E.PANDAS) is None, kind
        # left un-migrated rather than dropped: it still truthfully describes `edf`, so
        # show_indexes/gfql_explain can report it as resident-and-stale, not absent
        assert reg2.get_valid(kind, gi._edges, ("src", "dst"), _E.PANDAS) is not None, kind


def test_rebind_edges_leaves_index_resident_after_in_place_shape_mutation():
    """Lineage is get_valid, not bare identity: a frame mutated OUT OF SHAPE in place
    (documented undefined behavior) still passes the ``source_ref is old_edges`` identity
    test, but the index is no longer valid for it. The migration must refuse AND leave
    the entry resident (reported stale, never silently migrated or dropped)."""
    from graphistry.Engine import Engine as _E
    from graphistry.compute.gfql.index import get_registry
    from graphistry.compute.gfql.index.registry import EDGE_IN_ADJ, EDGE_OUT_ADJ

    rng = np.random.default_rng(5)
    edf = pd.DataFrame({"src": rng.integers(0, 50, 200), "dst": rng.integers(0, 50, 200)})
    ndf = pd.DataFrame({"id": np.arange(50)})
    gi = graphistry.nodes(ndf, "id").edges(edf, "src", "dst").gfql_index_all(engine="pandas")
    reg = get_registry(gi)
    live_edges = gi._edges

    live_edges.loc[len(live_edges)] = [0, 1]      # in-place shape mutation: row count changed
    aug = live_edges.copy(deep=False)
    aug["__synthetic_id__"] = aug.index
    reg2 = reg.rebind_edges(aug, live_edges)
    for kind in (EDGE_OUT_ADJ, EDGE_IN_ADJ):
        assert kind in reg2.indexes, f"{kind}: stale entry was dropped, not left resident"
        assert reg2.get_valid(kind, aug, ("src", "dst"), _E.PANDAS) is None, kind


@pytest.mark.route_engaged("index-hop")
@pytest.mark.parametrize("engine", _cpu_engines())
def test_documented_recovery_from_in_place_mutation(engine):
    """The recovery matrix named in ``ComputeMixin.gfql``'s docstring, after in-place edits
    to BOTH indexed columns (documented undefined behavior).

    ``gfql_clear_caches()`` is asserted to NOT recover: it empties process-lifetime memos and
    says so, while the index registry is graph-keyed state living on the Plottable. The
    ``gfql()`` docstring used to name it as a recovery; it now names these three instead."""
    from graphistry.compute.gfql_unified import gfql_clear_caches

    ndf, edf = _i1913_frames()
    nf, ef = _i1913_conv(ndf, engine), _i1913_conv(edf, engine)
    gi = graphistry.nodes(nf, "id").edges(ef, "s", "d").gfql_index_all(engine=engine)
    _i1913_ids(gi, _I1913_2HOP, engine)  # warm

    if engine == "pandas":
        ef.loc[0, "d"] = 2000
        ef.loc[1999, "s"] = 2000
        ef.loc[1999, "d"] = 3000
    else:
        import polars as pl  # polars-only arm; this test also runs on pandas-only installs
        s, d = ef["s"].to_list(), ef["d"].to_list()
        d[0] = 2000
        s[1999] = 2000
        d[1999] = 3000
        ef.replace_column(ef.columns.index("s"), pl.Series("s", s))
        ef.replace_column(ef.columns.index("d"), pl.Series("d", d))

    mutated = ef.to_pandas() if engine == "polars" else ef.copy(deep=True)
    oracle = _i1913_ids(
        graphistry.nodes(_i1913_conv(ndf, engine), "id").edges(_i1913_conv(mutated, engine), "s", "d"),
        _I1913_2HOP, engine)
    assert oracle == [0, 2000, 2001, 3000]  # hand oracle for the rewired path

    gfql_clear_caches()
    assert _i1913_ids(gi, _I1913_2HOP, engine) != oracle, (
        "gfql_clear_caches() is documented NOT to touch graph-keyed state; if it starts "
        "clearing index registries, update BOTH docstrings and this pin together")

    fresh = ef.clone() if engine == "polars" else ef.copy(deep=True)
    assert _i1913_ids(gi.edges(fresh, "s", "d"), _I1913_2HOP, engine) == oracle
    dropped = gi.drop_index("edge_out_adj").drop_index("edge_in_adj")
    assert _i1913_ids(dropped, _I1913_2HOP, engine) == oracle
    brand_new = graphistry.nodes(nf, "id").edges(ef, "s", "d")
    assert _i1913_ids(brand_new, _I1913_2HOP, engine) == oracle


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("dtype,big", [("Int64", 2**53), ("UInt64", 2**63)])
@pytest.mark.parametrize("shape", ["empty", "all-null", "mixed", "no-null"])
def test_nullable_integer_index_positions_and_precision(engine, dtype, big, shape):
    from graphistry.Engine import Engine
    from graphistry.compute.gfql.index.engine_arrays import array_namespace
    from graphistry.compute.gfql.index.lookup import lookup_edge_rows, lookup_node_rows
    from graphistry.compute.gfql.index.registry import EDGE_OUT_ADJ, EDGE_IN_ADJ, NODE_ID

    ids = [None, big + 1, big, 0]
    src = [None, big + 1, big, None, big, 0]
    dst = [big, big, big + 1, None, None, 0]
    if shape == "empty":
        ids, src, dst = [], [], []
    elif shape == "all-null":
        ids, src, dst = [None, None], [None, None], [None, None]
    elif shape == "no-null":
        ids, src, dst = [big + 1, big, 0], [big + 1, big, 0], [big, big + 1, 0]
    nodes = pd.DataFrame({"id": pd.array(np.asarray(ids, dtype=object), dtype=dtype)})
    edges = pd.DataFrame({"src": pd.array(np.asarray(src, dtype=object), dtype=dtype), "dst": pd.array(np.asarray(dst, dtype=object), dtype=dtype)})
    g = graphistry.nodes(nodes, "id").edges(edges, "src", "dst").gfql_index_all(engine=engine)
    registry = get_registry(g)
    xp, _ = array_namespace(Engine(engine))
    query_dtype = "uint64" if dtype == "UInt64" else "int64"
    queries = [0, big, big + 1, big + 2]
    node_index = registry.get_valid(NODE_ID, g._nodes, ("id",), Engine(engine))
    assert node_index is not None
    from graphistry.compute.gfql.index.bindings import _integer_index
    assert _integer_index(node_index) == all(value is not None for value in ids)
    for query in queries:
        probe = xp.asarray([query], dtype=query_dtype)
        assert lookup_node_rows(node_index, probe, xp).tolist() == [i for i, value in enumerate(ids) if value == query]
        for kind, keys in [(EDGE_OUT_ADJ, src), (EDGE_IN_ADJ, dst)]:
            index = registry.get_valid(kind, g._edges, ("src", "dst"), Engine(engine))
            assert index is not None
            assert index.n_edges == len(edges)
            actual_rows, matched = lookup_edge_rows(index, probe, xp)
            expected_rows = [i for i, key in enumerate(keys) if key == query and src[i] is not None and dst[i] is not None]
            assert sorted(actual_rows.tolist()) == expected_rows
            assert matched.tolist() == ([query] if expected_rows else [])
            other = dst if kind == EDGE_OUT_ADJ else src
            assert index.other_values[actual_rows].tolist() == [other[i] for i in actual_rows.tolist()]
    pd.testing.assert_frame_equal(nodes, pd.DataFrame({"id": pd.array(np.asarray(ids, dtype=object), dtype=dtype)}))
    pd.testing.assert_frame_equal(edges, pd.DataFrame({"src": pd.array(np.asarray(src, dtype=object), dtype=dtype), "dst": pd.array(np.asarray(dst, dtype=object), dtype=dtype)}))


@pytest.mark.parametrize("engine", [engine for engine in ENGINES if engine in ("pandas", "cudf")])
@pytest.mark.parametrize("dtype,big", [("Int64", 2**53), ("UInt64", 2**63)])
@pytest.mark.parametrize("seed_offset", [0, 1, 2])
@pytest.mark.parametrize("include_nulls", [False, True])
def test_nullable_integer_hop_exact_identity(engine, dtype, big, seed_offset, include_nulls):
    value = big if include_nulls else 10
    node_ids = ([None] if include_nulls else []) + [value + 1, value]
    if include_nulls:
        edge_src = [None, value, value + 1, value]
        edge_dst = [value, value + 1, value, None]
    else:
        edge_src = [value, value + 1]
        edge_dst = [value + 1, value]
    seed_id = value + seed_offset
    seed_ids = [seed_id] + ([None] if include_nulls else [])
    nodes = pd.DataFrame({"id": pd.array(np.asarray(node_ids, dtype=object), dtype=dtype)})
    edges = pd.DataFrame({
        "src": pd.array(np.asarray(edge_src, dtype=object), dtype=dtype),
        "dst": pd.array(np.asarray(edge_dst, dtype=object), dtype=dtype),
    })
    g = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    seeds = pd.DataFrame({"id": pd.array(np.asarray(seed_ids, dtype=object), dtype=dtype)})
    expected = ([value, value + 1], [(value, value + 1)]) if seed_offset == 0 else (
        ([value, value + 1], [(value + 1, value)]) if seed_offset == 1 else ([], [])
    )
    g._gfql_index_policy = "off"
    actual = g.hop(nodes=seeds, hops=1, direction="forward", engine=engine)
    assert _sig(actual) == expected


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("null_nodes", [False, True])
@pytest.mark.parametrize("null_edges", [False, True])
def test_nullable_index_degree_boundary(engine, null_nodes, null_edges):
    from graphistry.Engine import Engine
    from graphistry.compute.gfql.index.build import build_degree_fact
    from graphistry.compute.gfql.index.degrees import degrees_from_index

    nodes = pd.DataFrame({"id": pd.array([0, 1] + ([None] if null_nodes else []), dtype="Int64")})
    edges = pd.DataFrame({
        "src": pd.array([0, 1] + ([0, None] if null_edges else []), dtype="Int64"),
        "dst": pd.array([1, 0] + ([None, 1] if null_edges else []), dtype="Int64"),
    })
    base = _to_engine_frames(graphistry.nodes(nodes, "id").edges(edges, "src", "dst"), engine)
    indexed = base.gfql_index_all(engine=engine)
    assert _degcols(_degrees(indexed, engine)) == _degcols(_degrees(base, engine))
    native_engine = Engine(engine)
    degree_arrays = degrees_from_index(get_registry(indexed), indexed._nodes, "id", indexed._edges, ("src", "dst"), native_engine)
    assert (degree_arrays is None) == (null_nodes or null_edges)
    fact = build_degree_fact(indexed._edges, "src", "dst", 0, 1, native_engine)
    assert (fact is None) == null_edges


@pytest.mark.route_engaged("index-hop")
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("with_node_index", [True, False])
def test_index_two_hop_mixed_keeps_middle_node(engine, with_node_index):
    from graphistry.compute.gfql.index import index_trace
    from graphistry.compute.gfql.index.api import gfql_index_edges, with_index_policy

    base = 2**53
    nodes = pd.DataFrame({"id": pd.Series([base, base + 1, base + 2], dtype="int64")})
    edges = pd.DataFrame(
        {
            "s": pd.Series([base, base + 1], dtype="uint64"),
            "d": pd.Series([base + 1, base + 2], dtype="int64"),
            "eid": [1, 2],
        }
    )
    graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d").bind(edge="eid")
    indexed = (
        _force(graph, engine)
        if with_node_index
        else with_index_policy(gfql_index_edges(graph, "forward", engine=engine), "force")
    )
    seeds = pd.DataFrame({"id": pd.Series([base], dtype="int64")})
    with index_trace() as steps:
        out = indexed.hop(seeds, hops=2, direction="forward", engine=engine)

    assert [step.get("path") for step in steps] == ["index"]
    nodes_out = _nodeset(out)
    assert nodes_out["id"].tolist() == [base, base + 1, base + 2]
    edges_out = out._edges
    edges_out = edges_out.to_pandas() if hasattr(edges_out, "to_pandas") else edges_out
    rows = [
        (int(eid), int(src), int(dst))
        for eid, src, dst in edges_out[["eid", "s", "d"]].itertuples(index=False, name=None)
    ]
    assert rows == [(1, base, base + 1), (2, base + 1, base + 2)]
    assert nodes_out["id"].dtype == nodes["id"].dtype
    assert edges_out["s"].dtype == edges["s"].dtype
    assert edges_out["d"].dtype == edges["d"].dtype


@pytest.mark.route_engaged("index-hop")
@pytest.mark.parametrize("engine", ENGINES)
def test_index_destination_filter_rejects_wrong_high_endpoint(engine):
    from graphistry.compute.gfql.index import index_trace
    from graphistry.compute.gfql.index.api import gfql_index_node_types, with_index_policy

    base = 2**53
    nodes = pd.DataFrame(
        {
            "id": pd.Series([base, base + 1], dtype="int64"),
            "kind": ["tail", "other"],
        }
    )
    edges = pd.DataFrame(
        {
            "s": pd.Series([base, base], dtype="int64"),
            "d": pd.Series([base, base + 1], dtype="uint64"),
            "eid": [0, 1],
            "rel": ["keep", "keep"],
        }
    )
    graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d").bind(edge="eid")
    indexed = with_index_policy(
        gfql_index_node_types(
            _force(graph, engine),
            engine=engine,
            type_column="kind",
            type_values=["tail"],
        ),
        "force",
    )
    seeds = pd.DataFrame({"id": pd.Series([base], dtype="int64")})
    with index_trace() as steps:
        out = indexed.hop(
            seeds,
            hops=1,
            direction="forward",
            destination_node_match={"kind": "tail"},
            engine=engine,
        )

    assert [step.get("path") for step in steps] == ["index"]
    nodes_out = _nodeset(out)
    assert nodes_out["id"].tolist() == [base]
    edges_out = out._edges
    edges_out = edges_out.to_pandas() if hasattr(edges_out, "to_pandas") else edges_out
    rows = [
        (int(eid), int(src), int(dst), str(rel))
        for eid, src, dst, rel in edges_out[["eid", "s", "d", "rel"]].itertuples(
            index=False, name=None
        )
    ]
    assert rows == [(0, base, base, "keep")]
    assert nodes_out["id"].dtype == nodes["id"].dtype
    assert all(edges_out[col].dtype == edges[col].dtype for col in ("s", "d", "eid", "rel"))


@pytest.mark.route_engaged("index-hop")
@pytest.mark.parametrize(
    "node_dtype,edge_dtype",
    [("uint64", "int64"), ("int64", "uint64"), ("int64", "int64")],
)
def test_index_one_hop_never_returns_adjacent_isolated_node(node_dtype, edge_dtype):
    from graphistry.compute.gfql.index import index_trace

    base = 2**53
    nodes = pd.DataFrame(
        {
            "id": pd.Series(
                [10, 20, 30, 40, 50, base, base + 1],
                dtype=node_dtype,
            )
        }
    )
    edges = pd.DataFrame(
        {
            "s": pd.Series([10, 20, 40], dtype=edge_dtype),
            "d": pd.Series([base + 1, 30, 50], dtype=edge_dtype),
        }
    )
    graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    indexed = _force(graph, "pandas")
    with index_trace() as steps:
        out = indexed.hop(
            nodes=nodes.iloc[:1],
            hops=1,
            direction="forward",
            engine="pandas",
        )

    assert [step.get("path") for step in steps] == ["index"]
    nodes_out = _nodeset(out)
    assert nodes_out["id"].tolist() == [10, base + 1]
    edges_out = out._edges
    edges_out = edges_out.to_pandas() if hasattr(edges_out, "to_pandas") else edges_out
    rows = [
        (int(src), int(dst))
        for src, dst in edges_out[["s", "d"]].itertuples(index=False, name=None)
    ]
    assert rows == [(10, base + 1)]
    assert nodes_out["id"].dtype == nodes["id"].dtype
    assert edges_out["s"].dtype == edges["s"].dtype
    assert edges_out["d"].dtype == edges["d"].dtype


@pytest.mark.route_engaged("index-hop")
@pytest.mark.parametrize("engine", ENGINES)
def test_index_undirected_mixed_high_ids_both_directions(engine):
    from graphistry.compute.gfql.index import index_trace

    base = 2**53
    nodes = pd.DataFrame({"id": pd.Series([10, base, base + 1, base + 2], dtype="int64")})
    edges = pd.DataFrame(
        {
            "s": pd.Series([10, base + 1], dtype="uint64"),
            "d": pd.Series([base + 2, 10], dtype="int64"),
            "eid": [7, 8],
        }
    )
    graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d").bind(edge="eid")
    indexed = _force(graph, engine)
    with index_trace() as steps:
        out = indexed.hop(
            nodes.iloc[:1],
            hops=1,
            direction="undirected",
            return_as_wave_front=True,
            engine=engine,
        )

    assert [step.get("path") for step in steps] == ["index"]
    nodes_out = _nodeset(out)
    assert sorted(nodes_out["id"].tolist()) == [base + 1, base + 2]
    edges_out = out._edges
    edges_out = edges_out.to_pandas() if hasattr(edges_out, "to_pandas") else edges_out
    rows = sorted(
        (int(eid), int(src), int(dst))
        for eid, src, dst in edges_out[["eid", "s", "d"]].itertuples(index=False, name=None)
    )
    assert rows == [(7, 10, base + 2), (8, base + 1, 10)]
    assert nodes_out["id"].dtype == nodes["id"].dtype
    assert edges_out["s"].dtype == edges["s"].dtype
    assert edges_out["d"].dtype == edges["d"].dtype


@pytest.mark.route_engaged("index-hop")
def test_index_signed_seed_with_unsigned_node_table_keeps_index():
    from graphistry.compute.gfql.index import index_trace

    base = 2**53
    nodes = pd.DataFrame({"id": pd.Series([base, base + 1], dtype="uint64")})
    edges = pd.DataFrame({"s": [base], "d": [base + 1], "eid": [10]})
    seed = pd.DataFrame({"id": [base]})
    graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d").bind(edge="eid")
    indexed = _force(graph, "pandas")

    with index_trace() as steps:
        out = indexed.hop(seed, hops=1, direction="forward", engine="pandas")

    assert out._nodes["id"].tolist() == [base, base + 1]
    assert out._nodes["id"].dtype == nodes["id"].dtype
    assert out._edges["eid"].tolist() == [10]
    assert [step.get("path") for step in steps] == ["index"]


@pytest.mark.route_engaged("index-hop")
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("node_type,edge_type", [("int64", "uint64"), ("uint64", "int64")])
def test_index_edge_only_membership_excludes_adjacent_isolate(engine, node_type, edge_type):
    from graphistry.compute.gfql.index import index_trace

    a = 2**53
    # Unrelated duplicates prevent a temporary node ID index from hiding the membership scan.
    nodes = pd.DataFrame({"id": pd.Series([10, 0, a, a + 1, 12, 12], dtype=node_type)})
    edges = pd.DataFrame({
        "s": pd.Series([10], dtype=edge_type),
        "d": pd.Series([a + 1], dtype=edge_type),
    })
    indexed = _force(graphistry.nodes(nodes, "id").edges(edges, "s", "d"), engine)
    seed = pd.DataFrame({"id": pd.Series([10], dtype=edge_type)})
    with index_trace() as steps:
        out = indexed.hop(seed, hops=1, direction="forward", engine=engine)
    assert [step.get("path") for step in steps] == ["index"]
    assert _nodeset(out)["id"].tolist() == [10, a + 1]
    assert out._edges.shape[0] == 1


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("node_type,edge_type", [("int64", "uint64"), ("uint64", "int64")])
def test_index_edge_only_membership_keeps_real_zero(engine, node_type, edge_type):
    nodes = pd.DataFrame({"id": pd.Series([10, 0, 12, 12], dtype=node_type)})
    edges = pd.DataFrame({
        "s": pd.Series([10], dtype=edge_type),
        "d": pd.Series([0], dtype=edge_type),
    })
    indexed = _force(graphistry.nodes(nodes, "id").edges(edges, "s", "d"), engine)
    seed = pd.DataFrame({"id": pd.Series([10], dtype=edge_type)})
    out = indexed.hop(seed, hops=1, direction="forward", engine=engine)
    assert sorted(_nodeset(out)["id"].tolist()) == [0, 10]
    assert out._edges.shape[0] == 1


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("node_type,edge_type,invalid", [("int64", "uint64", 2**63), ("uint64", "int64", -1)])
def test_index_edge_only_membership_declines_unrepresentable_id(engine, node_type, edge_type, invalid):
    from graphistry.Engine import Engine
    from graphistry.compute.gfql.index.traverse import index_seeded_hop

    nodes = pd.DataFrame({"id": pd.Series([10, 0, 12, 12], dtype=node_type)})
    edges = pd.DataFrame({
        "s": pd.Series([10], dtype=edge_type),
        "d": pd.Series([invalid], dtype=edge_type),
    })
    base = _to_engine_frames(graphistry.nodes(nodes, "id").edges(edges, "s", "d"), engine)
    indexed = base.gfql_index_all(engine=engine)
    seed = pd.DataFrame({"id": pd.Series([10], dtype=edge_type)})
    result = index_seeded_hop(
        indexed, get_registry(indexed), nodes=seed, node_col="id", src="s", dst="d",
        engine=Engine(engine), hops=1, to_fixed_point=False, direction="forward",
        return_as_wave_front=False,
    )
    assert result is None


_WAVEFRONT_PATH = [(0, 1), (1, 2), (2, 3)]


@pytest.mark.route_engaged("index-hop")
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("id_type", ["int", "str"])
@pytest.mark.parametrize("reach", [dict(hops=3), dict(to_fixed_point=True)], ids=["hops3", "fixed_point"])
@pytest.mark.parametrize("pairs,seeds,expected", [
    pytest.param(_WAVEFRONT_PATH, [0], [1, 2, 3], id="path"),
    pytest.param(_WAVEFRONT_PATH, [1], [0, 2, 3], id="seed_inside_path"),
    pytest.param([(1, 0), (1, 2), (3, 2)], [0], [1, 2, 3], id="path_mixed_arrows"),
    pytest.param(_WAVEFRONT_PATH, [0, 2], [0, 1, 2, 3], id="two_seeds_on_path"),
    pytest.param([(0, 1), (1, 2), (2, 0)], [0], [0, 1, 2], id="cycle"),
    pytest.param([(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)], [0], [0, 1, 2, 3, 4], id="long_cycle"),
    pytest.param([(0, 0), (0, 1)], [0], [0, 1], id="self_loop"),
    pytest.param([(0, 1), (0, 1), (1, 2)], [0], [0, 1, 2], id="parallel_edges"),
    pytest.param(_WAVEFRONT_PATH, [4], [], id="isolated_seed"),
])
def test_index_undirected_wavefront_seed_matches_scan(engine, id_type, reach, pairs, seeds, expected):
    from graphistry.compute.gfql.index import index_trace

    if id_type == "str" and engine == "cudf":
        pytest.skip("cuDF adjacency indexes need numeric ids")

    def as_id(i):
        return f"n{i}" if id_type == "str" else i

    nodes = pd.DataFrame({"id": [as_id(i) for i in [4, 3, 1, 0, 2]], "score": [40, 30, 10, 0, 20]})
    edges = pd.DataFrame([(as_id(s), as_id(d)) for s, d in pairs], columns=["s", "d"])
    graph = _to_engine_frames(graphistry.nodes(nodes, "id").edges(edges, "s", "d"), engine)
    kwargs = dict(
        nodes=nodes[nodes["id"].isin([as_id(i) for i in seeds])], direction="undirected",
        return_as_wave_front=True, engine=engine, **reach,
    )
    with index_trace() as steps:
        out = _nodeset(_force(graph, engine).hop(**kwargs))

    assert [step.get("decision_code") for step in steps] == ["index_selected"]
    assert sorted(zip(out["id"], out["score"])) == [(as_id(i), i * 10) for i in expected]
    assert sorted(_nodeset(graph.hop(**kwargs))["id"]) == sorted(out["id"])


@pytest.mark.route_engaged("index-hop")
@pytest.mark.parametrize("engine", ENGINES)
def test_index_undirected_wavefront_drops_seed_of_each_separate_path(engine):
    starts = range(0, 512, 4)
    nodes = pd.DataFrame({"id": range(512)})
    edges = pd.DataFrame([(a + k, a + k + 1) for a in starts for k in range(3)], columns=["s", "d"])
    indexed = _force(graphistry.nodes(nodes, "id").edges(edges, "s", "d"), engine)
    kwargs = dict(nodes=pd.DataFrame({"id": starts}), hops=3, direction="undirected", engine=engine)

    out = indexed.hop(return_as_wave_front=True, **kwargs)
    assert sorted(_nodeset(out)["id"]) == [i for i in range(512) if i % 4]
    assert out._edges.shape[0] == 384
    assert len(_nodeset(indexed.hop(return_as_wave_front=False, **kwargs))) == 512


@pytest.mark.route_engaged("index-hop")
@pytest.mark.parametrize("engine", ENGINES)
def test_index_undirected_wavefront_seed_ignores_cycle_closed_by_unmatched_edge(engine):
    nodes = pd.DataFrame({"id": [0, 1, 2]})
    edges = pd.DataFrame({"s": [0, 1, 2], "d": [1, 2, 0], "kind": ["a", "a", "b"]})
    indexed = _force(graphistry.nodes(nodes, "id").edges(edges, "s", "d"), engine)
    kwargs = dict(nodes=nodes[:1], hops=3, direction="undirected", return_as_wave_front=True, engine=engine)

    assert sorted(_nodeset(indexed.hop(**kwargs))["id"]) == [0, 1, 2]
    assert sorted(_nodeset(indexed.hop(edge_match={"kind": "a"}, **kwargs))["id"]) == [1, 2]


def _seeds_found_without_reusing_an_edge(pairs, seeds):
    """Exhaustive search over every walk that uses each edge at most once."""
    found = set()
    stack = [(seed, frozenset()) for seed in seeds]
    done = set(stack)
    while stack:
        at, used = stack.pop()
        for i, (s, d) in enumerate(pairs):
            if i in used or at not in (s, d):
                continue
            state = (d if at == s else s, used | {i})
            found.update({state[0]} & set(seeds))
            if state not in done:
                done.add(state)
                stack.append(state)
    return found


@pytest.mark.route_engaged("index-hop")
@pytest.mark.parametrize("engine", ENGINES)
def test_index_undirected_wavefront_drops_seed_on_bridge_between_cycles(engine):
    pairs = [(3, 2), (2, 3), (1, 5), (2, 1), (4, 5), (5, 4)]
    assert _seeds_found_without_reusing_an_edge(pairs, [1]) == set()
    nodes = pd.DataFrame({"id": [1, 2, 3, 4, 5]})
    indexed = _force(graphistry.nodes(nodes, "id").edges(pd.DataFrame(pairs, columns=["s", "d"]), "s", "d"), engine)
    out = indexed.hop(
        nodes=nodes[:1], to_fixed_point=True, direction="undirected", return_as_wave_front=True, engine=engine)
    assert sorted(_nodeset(out)["id"]) == [2, 3, 4, 5]


@pytest.mark.route_engaged("index-hop")
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("reach", [dict(hops=2), dict(to_fixed_point=True)], ids=["hops2", "fixed_point"])
def test_index_undirected_wavefront_seeds_match_exhaustive_search(engine, reach):
    rng = np.random.default_rng(0)
    kept = dropped = 0
    for _ in range(60):
        size = int(rng.integers(2, 8))
        nodes = pd.DataFrame({"id": range(size)})
        edges = pd.DataFrame(rng.integers(0, size, (int(rng.integers(2, 9)), 2)), columns=["src", "dst"])
        seeds = set(rng.integers(0, size, int(rng.integers(1, 3))).tolist())
        out = _force(graphistry.nodes(nodes, "id").edges(edges, "src", "dst"), engine).hop(
            nodes=nodes[nodes["id"].isin(seeds)], direction="undirected",
            return_as_wave_front=True, engine=engine, **reach)
        reached, walked = _sig(out)
        found = _seeds_found_without_reusing_an_edge(walked, seeds)
        assert reached == sorted({end for pair in walked for end in pair} - (seeds - found)), (walked, seeds)
        kept += bool(found)
        dropped += bool(walked) and found != seeds
    assert kept > 10 and dropped > 10


@pytest.mark.route_engaged("index-hop")
@pytest.mark.parametrize("engine", ENGINES)
def test_index_undirected_wavefront_min_hops_zero_keeps_seed(engine):
    nodes = pd.DataFrame({"id": [0, 1, 2, 3]})
    edges = pd.DataFrame(_WAVEFRONT_PATH, columns=["s", "d"])
    indexed = _force(graphistry.nodes(nodes, "id").edges(edges, "s", "d"), engine)
    out = indexed.hop(
        nodes=nodes[:1], min_hops=0, hops=3, direction="undirected", return_as_wave_front=True, engine=engine)
    assert sorted(_nodeset(out)["id"]) == [0, 1, 2, 3]


@pytest.mark.route_engaged("index-hop")
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("node_col,src_col", [("s", "s"), ("index", "s"), ("id", "index")])
def test_index_undirected_wavefront_drops_seed_with_shared_column_names(engine, node_col, src_col):
    nodes = pd.DataFrame({node_col: [0, 1, 2, 3]})
    edges = pd.DataFrame(_WAVEFRONT_PATH, columns=[src_col, "d"])
    indexed = _force(graphistry.nodes(nodes, node_col).edges(edges, src_col, "d"), engine)
    out = indexed.hop(nodes=nodes[:1], hops=3, direction="undirected", return_as_wave_front=True, engine=engine)
    assert sorted(_nodeset(out)[node_col]) == [1, 2, 3]


@pytest.mark.route_engaged("index-hop")
@pytest.mark.parametrize("engine", ENGINES)
def test_index_undirected_wavefront_drops_seed_with_mixed_high_ids(engine):
    base = 2**53
    nodes = pd.DataFrame({"id": pd.Series([base, base + 1, base + 2, base + 3], dtype="int64")})
    edges = pd.DataFrame({
        "s": pd.Series([base, base + 1, base + 2], dtype="uint64"),
        "d": pd.Series([base + 1, base + 2, base + 3], dtype="int64"),
    })
    indexed = _force(graphistry.nodes(nodes, "id").edges(edges, "s", "d"), engine)
    out = indexed.hop(nodes=nodes[:1], hops=3, direction="undirected", return_as_wave_front=True, engine=engine)
    assert sorted(_nodeset(out)["id"]) == [base + 1, base + 2, base + 3]


@pytest.mark.route_engaged("index-hop")
@pytest.mark.parametrize("engine", ENGINES)
def test_index_undirected_chain_does_not_name_seed_as_reached(engine):
    from graphistry.compute.ast import e_undirected

    nodes = pd.DataFrame({"id": [0, 1, 2, 3]})
    edges = pd.DataFrame(_WAVEFRONT_PATH, columns=["s", "d"])
    graph = _to_engine_frames(graphistry.nodes(nodes, "id").edges(edges, "s", "d"), engine)
    chain = [n({"id": 0}), e_undirected(hops=3), n(name="b")]

    def named(out):
        df = _nodeset(out)
        return sorted(df[df["b"].fillna(False).astype(bool)]["id"])

    scan = graph.gfql(chain, engine=engine, index_policy="off")
    indexed = _force(graph, engine).gfql(chain, engine=engine, index_policy="force")
    assert named(indexed) == named(scan) == [1, 2, 3]


def test_registry_is_empty_covers_all_sidecars():
    import numpy as np
    from graphistry.Engine import Engine
    from graphistry.compute.gfql.index.registry import (
        CategoryIndex,
        DegreeFact,
        EMPTY_REGISTRY,
        EndpointRowsFact,
        NodePropIndex,
        TemporalTextFact,
    )

    assert EMPTY_REGISTRY.is_empty() is True

    cat = CategoryIndex(
        role="nodes", column="kind", codes=np.array([0], dtype=np.int32),
        value_codes={"a": 0}, backend="numpy", engine=Engine.PANDAS,
    )
    reg_cat = EMPTY_REGISTRY.with_category(cat)
    assert reg_cat.is_empty() is False
    assert reg_cat.without_categories().is_empty() is True

    ep = EndpointRowsFact(
        src_col="s", dst_col="d", node_col="id",
        src_rows=np.array([0], dtype=np.int64), dst_rows=np.array([0], dtype=np.int64),
        backend="numpy", engine=Engine.PANDAS,
    )
    reg_ep = EMPTY_REGISTRY.with_endpoint_rows(ep)
    assert reg_ep.is_empty() is False
    assert reg_ep.without_endpoint_rows().is_empty() is True

    tt = TemporalTextFact(role="nodes", verdicts={"t": False}, engine=Engine.PANDAS)
    reg_tt = EMPTY_REGISTRY.with_temporal_text(tt)
    assert reg_tt.is_empty() is False
    assert reg_tt.without_temporal_text().is_empty() is True

    deg = DegreeFact(
        src_col="s", dst_col="d",
        indeg=np.array([0, 1], dtype=np.int64), outdeg=np.array([1, 0], dtype=np.int64),
        lo=0, hi=1, backend="numpy", engine=Engine.PANDAS,
    )
    reg_deg = EMPTY_REGISTRY.with_degrees(deg)
    assert reg_deg.is_empty() is False
    assert reg_deg.without_degrees().is_empty() is True

    seg = NodePropIndex(
        key_col="type", keys_sorted=np.array([], dtype=np.int64),
        group_offsets=np.array([0], dtype=np.int64),
        row_positions=np.array([0], dtype=np.int64),
        backend="numpy", engine=Engine.PANDAS,
    )
    reg_seg = EMPTY_REGISTRY.with_node_segment("type", "Person", seg)
    assert reg_seg.is_empty() is False
    assert reg_seg.without("node_type_segment").is_empty() is True


def test_registry_without_node_type_segment_clears_segments():
    import numpy as np
    from graphistry.Engine import Engine
    from graphistry.compute.gfql.index.registry import (
        EMPTY_REGISTRY,
        NODE_ID,
        NODE_TYPE_SEGMENT,
        NodeIdIndex,
        NodePropIndex,
    )

    seg = NodePropIndex(
        key_col="type", keys_sorted=np.array([], dtype=np.int64),
        group_offsets=np.array([0], dtype=np.int64),
        row_positions=np.array([0], dtype=np.int64),
        backend="numpy", engine=Engine.PANDAS,
    )
    node_id = NodeIdIndex(
        key_col="id", keys_sorted=np.array([0], dtype=np.int64),
        row_positions=np.array([0], dtype=np.int64),
        backend="numpy", engine=Engine.PANDAS,
    )
    reg = EMPTY_REGISTRY.with_index(NODE_ID, node_id).with_node_segment("type", "Person", seg)
    assert ("type", "Person") in reg.node_type_segments

    cleared = reg.without(NODE_TYPE_SEGMENT)
    assert cleared.node_type_segments == {}
    assert cleared.has(NODE_ID) is True
    assert cleared.is_empty() is False
    assert cleared.without(NODE_ID).is_empty() is True
