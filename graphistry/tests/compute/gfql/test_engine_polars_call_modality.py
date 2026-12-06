"""PHASE 12: off-engine ``call()`` modality policy (call_mode auto/strict) under polars. An
analytic call() with no native polars impl (hypergraph/umap/compute_cugraph/...) runs OFF-ENGINE
on pandas (polars) / cuDF (polars-gpu) under the default call_mode='auto', coerced back to polars
losslessly (Arrow), warning once per (process, function); 'strict' declines with
NotImplementedError. Traversal/row ops stay parity-or-NIE (tested elsewhere). CPU lane only; GPU
parity (incl. the GPU-or-error decline) lives on the dgx GPU conformance lane."""
import warnings
import pandas as pd
import pytest

from graphistry.compute.ast import call, let
from graphistry.Engine import Engine
from graphistry.compute.calls import hypergraph
from graphistry.tests.test_compute import CGFull
from graphistry.compute.gfql.lazy import call_mode, set_call_mode
from graphistry.compute.gfql.call.executor import execute_call

pl = pytest.importorskip("polars")


@pytest.fixture(autouse=True)
def _reset_call_mode():
    """Isolate the process-global call_mode override + warn-once tracker per test."""
    from graphistry.compute.gfql.call import executor as _ex
    set_call_mode(None)
    _ex._OFFENGINE_BRIDGE_WARNED.clear()
    yield
    set_call_mode(None)
    _ex._OFFENGINE_BRIDGE_WARNED.clear()


# --------------------------------------------------------------------------- config surface
def test_call_mode_default_auto(monkeypatch):
    monkeypatch.delenv("GFQL_POLARS_CALL_MODE", raising=False)
    set_call_mode(None)
    assert call_mode() == "auto"


def test_call_mode_env_strict(monkeypatch):
    monkeypatch.setenv("GFQL_POLARS_CALL_MODE", "strict")
    set_call_mode(None)
    assert call_mode() == "strict"


def test_call_mode_env_invalid_falls_back_auto(monkeypatch):
    monkeypatch.setenv("GFQL_POLARS_CALL_MODE", "banana")
    set_call_mode(None)
    assert call_mode() == "auto"


def test_call_mode_python_override_beats_env(monkeypatch):
    monkeypatch.setenv("GFQL_POLARS_CALL_MODE", "strict")
    set_call_mode("auto")
    assert call_mode() == "auto"
    set_call_mode(None)  # reset override -> env wins again
    assert call_mode() == "strict"


def test_set_call_mode_invalid_raises():
    with pytest.raises(ValueError):
        set_call_mode("nope")


def test_compute_igraph_is_native_under_polars_strict_mode(monkeypatch):
    pytest.importorskip("igraph")
    from graphistry.compute.gfql.call import executor as _ex

    graph = CGFull().nodes(pl.DataFrame({"id": ["a", "b", "c"]}), "id").edges(
        pl.DataFrame({"s": ["a", "b", "c"], "d": ["b", "c", "a"]}), "s", "d"
    )
    set_call_mode("strict")
    monkeypatch.setattr(
        _ex, "_bridge_graph_for_offengine_call",
        lambda *args, **kwargs: pytest.fail("compute_igraph attempted an off-engine frame bridge"),
    )

    result = execute_call(graph, "compute_igraph", {"alg": "pagerank"}, Engine.POLARS)

    assert isinstance(result._nodes, pl.DataFrame)
    assert isinstance(result._edges, pl.DataFrame)
    assert "pagerank" in result._nodes.columns


def test_compute_igraph_pandas_input_still_declines_under_polars_strict_mode():
    pytest.importorskip("igraph")
    graph = CGFull().nodes(pd.DataFrame({"id": ["a", "b", "c"]}), "id").edges(
        pd.DataFrame({"s": ["a", "b", "c"], "d": ["b", "c", "a"]}), "s", "d"
    )
    set_call_mode("strict")

    with pytest.raises(NotImplementedError, match="call_mode='strict'"):
        execute_call(graph, "compute_igraph", {"alg": "pagerank"}, Engine.POLARS)


def test_declared_native_polars_capability_is_generic_and_gpu_declines(monkeypatch):
    from graphistry.compute.gfql.call import executor as _ex
    from graphistry.graph_bridge import bridge_polars_graph

    graph = CGFull().nodes(pl.DataFrame({"id": ["a", "b"]}), "id").edges(
        pl.DataFrame({"s": ["a"], "d": ["b"]}), "s", "d"
    )
    calls = []

    def native_cpu_test(g):
        calls.append(g)
        return g

    monkeypatch.setattr(
        type(graph), "native_cpu_test", bridge_polars_graph(native_polars=True)(native_cpu_test), raising=False
    )
    monkeypatch.setattr(
        _ex, "_bridge_graph_for_offengine_call",
        lambda *args, **kwargs: pytest.fail("native method attempted an off-engine bridge"),
    )

    result = _ex._execute_validated_call(graph, "native_cpu_test", {}, Engine.POLARS)
    assert result._edges.equals(graph._edges)
    assert len(calls) == 1
    with pytest.raises(NotImplementedError, match="no native GPU capability"):
        _ex._execute_validated_call(graph, "native_cpu_test", {}, Engine.POLARS_GPU)
    assert len(calls) == 1

    observed_engines = []

    def native_gpu_test(g, engine="auto"):
        calls.append(g)
        observed_engines.append(engine)
        return g

    monkeypatch.setattr(
        type(graph),
        "native_gpu_test",
        bridge_polars_graph(
            native_polars=True,
            native_polars_engines=(Engine.POLARS, Engine.POLARS_GPU),
            )(native_gpu_test),
        raising=False,
    )
    gpu_result = _ex._execute_validated_call(graph, "native_gpu_test", {}, Engine.POLARS_GPU)
    assert gpu_result._edges.equals(graph._edges)
    assert len(calls) == 2
    assert observed_engines == [Engine.POLARS_GPU.value]


# --------------------------------------------------------------------------- fixtures / helpers
def _selfedge_graph():
    # (1,1)/(2,2) self-loops for prune_self_edges to drop. Explicit nodes so the let() DAG
    # surface doesn't pre-materialize (materialize_nodes had a pandas-only gap under polars for
    # edges-only graphs — PHASE 12 follow-up).
    nodes = pd.DataFrame({"id": [0, 1, 2]})
    edges = pd.DataFrame({"s": [0, 1, 2, 2], "d": [1, 1, 2, 0]})
    return CGFull().nodes(nodes, "id").edges(edges, "s", "d")


def _events_graph():
    events = pd.DataFrame({
        "user": ["alice", "bob", "alice", "carol"],
        "product": ["laptop", "phone", "tablet", "laptop"],
        "type": ["person", "person", "person", "person"],
    })
    return CGFull().nodes(events)


def _val_sig(df):
    """Order-insensitive value signature of a frame (polars or pandas)."""
    if df is None:
        return None
    pdf = df.to_pandas() if hasattr(df, "to_pandas") and "polars" in type(df).__module__ else df
    pdf = pdf.reindex(sorted(pdf.columns), axis=1)
    obj = pdf.astype(object).where(pdf.notna(), None)
    rows = sorted(tuple(str(v) for v in r) for r in obj.to_numpy().tolist())
    return (tuple(sorted(str(c) for c in pdf.columns)), tuple(rows))


# --------------------------------------------------------------------------- regressions
def test_materialize_nodes_polars_edges_only_let_dag():
    """Regression (P13.6-fix): a let() DAG on an EDGES-ONLY polars graph pre-materializes nodes
    (chain_let), which crashed while materialize_nodes used pandas-only .drop_duplicates()/
    .reset_index() on a polars Series; now polars-aware (.unique(maintain_order=True))."""
    edges = pd.DataFrame({"s": [0, 1, 2, 2], "d": [1, 1, 2, 0]})
    g = CGFull().edges(edges, "s", "d")   # NO explicit nodes -> triggers materialize_nodes
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = g.gfql(let({"a": call("prune_self_edges")}), engine="polars")
    oracle = g.gfql(let({"a": call("prune_self_edges")}), engine="pandas")
    assert _val_sig(out._edges) == _val_sig(oracle._edges)


# --------------------------------------------------------------------------- auto bridge (default)
def test_prune_self_edges_auto_bridges_and_matches_pandas_oracle():
    """call_mode='auto' (default): non-native analytic runs off-engine, coerced back to polars,
    byte-parity with the pandas oracle (NO-CHEATING: bridge OK, wrong answer NOT); exercises the
    polars CHAIN _run_calls_polars -> execute_call delegation."""
    g = _selfedge_graph()
    oracle = g.gfql([call("prune_self_edges")], engine="pandas")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = g.gfql([call("prune_self_edges")], engine="polars")
    assert "polars" in type(out._edges).__module__, "off-engine result not coerced back to polars"
    assert _val_sig(out._edges) == _val_sig(oracle._edges)


def test_prune_self_edges_chain_vs_dag_consistent():
    """Both the chain and the let()/DAG surfaces must bridge identically (no surface may decline
    where the other bridges)."""
    g = _selfedge_graph()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        chain_out = g.gfql([call("prune_self_edges")], engine="polars")
        dag_out = g.gfql(let({"a": call("prune_self_edges")}), engine="polars")
    assert _val_sig(chain_out._edges) == _val_sig(dag_out._edges)


def test_hypergraph_auto_bridges_under_polars():
    """A schema-changer analytic (hypergraph) bridges off-engine and returns polars frames."""
    g = _events_graph()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = g.gfql(hypergraph(entity_types=["user", "product"], direct=True), engine="polars")
    assert out._nodes is not None and out._edges is not None
    assert "polars" in type(out._nodes).__module__
    assert "polars" in type(out._edges).__module__
    assert len(out._nodes) > 0 and len(out._edges) > 0


def test_compound_graph_call_auto_returns_polars() -> None:
    pytest.importorskip("igraph", reason="PageRank CALL requires optional python-igraph")
    g = _selfedge_graph()
    query = (
        "GRAPH g1 = GRAPH { MATCH (n)-[e]-(m) } "
        "GRAPH { USE g1 CALL graphistry.igraph.pagerank.write() }"
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = g.gfql(query, engine="polars")
        oracle = g.gfql(query, engine="pandas")
    assert out._nodes is not None and out._edges is not None
    assert oracle._nodes is not None and oracle._edges is not None
    assert "polars" in type(out._nodes).__module__
    assert "polars" in type(out._edges).__module__
    assert "pandas" in type(oracle._nodes).__module__
    assert "pandas" in type(oracle._edges).__module__
    assert _val_sig(out._nodes) == _val_sig(oracle._nodes)
    assert _val_sig(out._edges) == _val_sig(oracle._edges)


def test_standalone_graph_call_auto_uses_resident_polars_engine() -> None:
    pytest.importorskip("igraph", reason="PageRank CALL requires optional python-igraph")
    g = _selfedge_graph()
    match_query = "GRAPH { MATCH (n)-[e]-(m) }"
    call_query = "GRAPH { CALL graphistry.igraph.pagerank.write() }"
    resident_polars = g.gfql(match_query, engine="polars")
    resident_pandas = g.gfql(match_query, engine="pandas")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = resident_polars.gfql(call_query, engine="auto")
        oracle = resident_pandas.gfql(call_query, engine="pandas")
    assert out._nodes is not None and out._edges is not None
    assert "polars" in type(out._nodes).__module__
    assert "polars" in type(out._edges).__module__
    assert _val_sig(out._nodes) == _val_sig(oracle._nodes)
    assert _val_sig(out._edges) == _val_sig(oracle._edges)


def test_match_graph_constructor_without_call_preserves_polars() -> None:
    g = _selfedge_graph()
    query = "GRAPH { MATCH (n)-[e]-(m) }"
    out = g.gfql(query, engine="polars")
    oracle = g.gfql(query, engine="pandas")
    assert out._nodes is not None and out._edges is not None
    assert "polars" in type(out._nodes).__module__
    assert "polars" in type(out._edges).__module__
    assert _val_sig(out._nodes) == _val_sig(oracle._nodes)
    assert _val_sig(out._edges) == _val_sig(oracle._edges)


# --------------------------------------------------------------------------- strict decline
def test_prune_self_edges_strict_declines():
    """call_mode='strict' declines the off-engine bridge with NotImplementedError (no hidden
    modality switch — for benchmark integrity / a hard memory ceiling)."""
    g = _selfedge_graph()
    set_call_mode("strict")
    with pytest.raises(NotImplementedError):
        g.gfql([call("prune_self_edges")], engine="polars")


def test_hypergraph_strict_declines_dag():
    g = _events_graph()
    set_call_mode("strict")
    with pytest.raises(NotImplementedError):
        g.gfql(let({"a": hypergraph(entity_types=["user", "product"], direct=True)}), engine="polars")


# --------------------------------------------------------------------------- warn once
def test_offengine_bridge_warns_once_per_function():
    g = _selfedge_graph()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        g.gfql([call("prune_self_edges")], engine="polars")
        g.gfql([call("prune_self_edges")], engine="polars")
    bridge = [w for w in caught
              if issubclass(w.category, RuntimeWarning) and "off-engine" in str(w.message)]
    assert len(bridge) == 1, f"expected one off-engine warning per function, got {len(bridge)}"
