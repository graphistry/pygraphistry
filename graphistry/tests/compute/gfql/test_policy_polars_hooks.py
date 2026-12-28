"""Policy hooks on engine="polars" match the pandas chain: same events, same denials, nothing computed first."""
import pandas as pd
import pytest

import graphistry
from graphistry.compute.ast import ASTLet, call, e_forward, n
from graphistry.compute.ASTSerializable import ASTSerializable
from graphistry.compute.gfql.policy import PolicyException

pl = pytest.importorskip("polars")

HOOKS = ("preload", "postload", "precompile", "postcompile", "prechain", "postchain", "precall", "postcall",
         "prelet", "postlet", "preletbinding", "postletbinding")

NAMED = [n(name="a"), e_forward(name="r"), n(name="b")]

SHAPES = [
    ("chain-hop", [n(), e_forward(), n()], {}),
    ("chain-seeded", [n({"id": 1}), e_forward(), n()], {}),
    ("chain-edge-first", [e_forward()], {}),
    ("chain-rows", [n(name="a"), e_forward(), n(name="b"), call("rows", {"table": "nodes", "source": "b"})], {}),
    ("rows-limit", [n(), call("rows", {"table": "nodes"}), call("limit", {"value": 2})], {}),
    ("call-only", [call("get_degrees")], {}),
    ("named-rows", NAMED + [call("rows")], {}),
    ("named-rows-where", NAMED + [call("rows"), call("where_rows", {"expr": "a.p > 1"})], {}),
    ("cypher-match", "MATCH (a)-[r]->(b) RETURN a.id AS a, b.id AS b", {}),
    ("cypher-count", "MATCH (a)-[r]->(b) RETURN count(*) AS c", {}),
    ("cypher-two-hop-count", "MATCH (a)-[]->(b)-[]->(c) RETURN count(*) AS c", {}),
    ("cypher-two-hop-count-seeded", "MATCH (a {id: 1})-[]->(b)-[]->(c) RETURN count(*) AS c", {}),
    ("cypher-two-hop-distinct", "MATCH (a {id: 1})-[]->(b)-[]->(c) RETURN count(DISTINCT c.id) AS c", {}),
    ("cypher-group", "MATCH (a)-[r]->(b) RETURN a.id AS a, count(*) AS c ORDER BY a", {}),
    ("cypher-group-unnamed-edge", "MATCH (a)-[]->(b) RETURN b.p AS k, count(*) AS c ORDER BY k", {}),
    ("cypher-optional", "MATCH (a) OPTIONAL MATCH (a)-[r]->(b) RETURN a.id AS a, b.id AS b", {}),
    ("cypher-union", "MATCH (a) RETURN a.id AS a UNION MATCH (b) RETURN b.id AS a", {}),
    ("cypher-unknown-column", "MATCH (a) RETURN a.id AS a ORDER BY nope", {}),
    ("let-chain", ASTLet({"one": n({"p": 1}), "two": n()}), {"output": "two"}),
    ("let-call", ASTLet({"deg": call("get_degrees")}), {}),
]
CHAIN_ROWS = dict((name, query) for name, query, _ in SHAPES)["chain-rows"]
INPUTS = ["eager", "lazy", "indexed"]
# every shape but the one that fails to compile and the let() of a bare call, which run no chain
CHAINED = [shape for shape in SHAPES if shape[0] not in ("cypher-unknown-column", "let-call")]


def _graph(engine, inputs="eager"):
    nodes = pd.DataFrame({"id": [1, 2, 3], "p": [1, 2, 3]})
    edges = pd.DataFrame({"src": [1, 2, 3], "dst": [2, 3, 1]})
    if engine == "polars":
        nodes, edges = pl.from_pandas(nodes), pl.from_pandas(edges)
        if inputs == "lazy":
            nodes, edges = nodes.lazy(), edges.lazy()
    g = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    return g.gfql_index_all(engine=engine) if inputs == "indexed" else g


def _scanned_graph(directory):
    eager = _graph("polars")
    eager._nodes.write_parquet(directory / "nodes.parquet")
    eager._edges.write_parquet(directory / "edges.parquet")
    nodes, edges = pl.scan_parquet(directory / "nodes.parquet"), pl.scan_parquet(directory / "edges.parquet")
    return graphistry.nodes(nodes, "id").edges(edges, "src", "dst")


def _spy_reads(monkeypatch, record):
    """Record every collect except the row counts behind the graph statistics that hooks receive; return those counts."""
    from graphistry.compute.gfql.policy import stats

    counting, counted = [], []
    count, collect = stats.frame_row_count, pl.LazyFrame.collect

    def count_rows(frame):
        counting.append(True)
        counted.append("count")
        try:
            return count(frame)
        finally:
            counting.pop()

    def spied(self, *args, **kwargs):
        if not counting:
            record.append("collect")
        return collect(self, *args, **kwargs)

    monkeypatch.setattr(stats, "frame_row_count", count_rows)
    monkeypatch.setattr(pl.LazyFrame, "collect", spied)
    return counted


def _run(engine, query, extra, inputs="eager", deny=(), graph=None):
    """(outcome, events). Each hook in ``deny`` raises the first time it runs."""
    events = []

    def handler(hook):
        def run(context):
            events.append((hook, context.get("query_type"), context.get("operation_path"),
                           context.get("execution_depth"), context.get("success")))
            if hook in deny and sum(1 for event in events if event[0] == hook) == 1:
                raise PolicyException(context["phase"], f"no {hook}")
        return run

    try:
        g = _graph(engine, inputs) if graph is None else graph
        g.gfql(query, engine=engine, policy={hook: handler(hook) for hook in HOOKS}, **extra)
    except PolicyException as error:
        return (error.phase, error.reason, type(error.__cause__).__name__), events
    except Exception as error:  # noqa: BLE001
        return (type(error).__name__,), events
    return ("answered",), events


def _answer(query, extra, policy):
    out = _graph("polars").gfql(query, engine="polars", policy=policy, **extra)
    nodes, edges = out._nodes, out._edges
    # which columns an empty edge frame keeps depends on the route that answered, with pandas too
    return [(nodes.columns, sorted(map(repr, nodes.rows()))),
            None if edges is None else (edges.columns if edges.height else None, sorted(map(repr, edges.rows())))]


@pytest.mark.parametrize("inputs", INPUTS)
@pytest.mark.parametrize("name,query,extra", SHAPES, ids=[shape[0] for shape in SHAPES])
def test_polars_fires_the_pandas_hooks(name, query, extra, inputs):
    outcome, events = _run("pandas", query, extra)
    assert any(event[0] == "preload" for event in events), name
    assert _run("polars", query, extra, inputs) == (outcome, events)


@pytest.mark.parametrize("name,query,extra", SHAPES, ids=[shape[0] for shape in SHAPES])
def test_denial_outcome_and_later_events_match_pandas(name, query, extra):
    fired = {event[0] for event in _run("pandas", query, extra)[1]}
    for hook in sorted(fired):
        assert _run("polars", query, extra, deny=(hook,)) == _run("pandas", query, extra, deny=(hook,)), hook


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("name", ["cypher-two-hop-count", "cypher-two-hop-count-seeded", "cypher-two-hop-distinct"])
def test_a_two_hop_count_runs_the_chain_hooks_and_a_denial_stops_it(name, engine):
    query = dict((shape, text) for shape, text, _ in SHAPES)[name]
    fired = [event[0] for event in _run(engine, query, {})[1]]
    assert "prechain" in fired and "postchain" in fired
    assert _run(engine, query, {}, deny=("prechain",))[0][:2] == ("prechain", "no prechain")


# fast path -> (query that it answers without a policy, engines and inputs on which it does)
FAST_PATHS = {
    "single_node_grouped_aggregate": ("MATCH (a) RETURN a.kind AS k, count(*) AS c ORDER BY k", [("polars", "eager")]),
    "single_hop_grouped_aggregate": (
        "MATCH (a {kind: 'P'})-[{t: 'R'}]->(b) RETURN b.kind AS k, count(*) AS c ORDER BY k",
        [("pandas", "eager"), ("polars", "eager")]),
    "two_hop_count": ("MATCH (a)-[]->(b)-[]->(c) RETURN count(*) AS c", [("pandas", "eager"), ("polars", "eager")]),
    "seeded_typed_hop": (
        "MATCH (a {id: 1})-[{t: 'R'}]->(b) RETURN b.id AS x ORDER BY x", [("pandas", "eager"), ("polars", "eager")]),
    "seeded_node_lookup": ("MATCH (a {id: 1}) RETURN a.kind AS k", [("pandas", "eager"), ("polars", "eager")]),
    "seeded_lazy_two_hop": (
        "MATCH (a)-[e1 {t: 'R'}]->(b)-[e2 {t: 'R'}]->(c) WHERE a.id IN [1, 2] RETURN DISTINCT c.id AS x ORDER BY x",
        [("polars", "lazy")]),
    "seeded_lazy_converging": (
        "MATCH (a)-[e1 {t: 'R'}]->(x)<-[e2 {t: 'R'}]-(b) WHERE a.id IN [1, 2] RETURN DISTINCT x.id AS id ORDER BY id",
        [("polars", "lazy")]),
    "lazy_hop_rows": ("MATCH (a)-[e {t: 'R'}]->(b) RETURN a.id AS x ORDER BY x DESC LIMIT 4", [("polars", "lazy")]),
    "seeded_three_hop": (
        "MATCH (a)-[e1 {t: 'R'}]->(b)-[e2 {t: 'R'}]->(c)-[e3 {t: 'R'}]->(d) WHERE a.id IN [1] "
        "RETURN DISTINCT d.id AS x ORDER BY x", [("polars", "eager"), ("polars", "lazy")]),
}
FAST_PATH_CASES = [(path, engine, inputs) for path, (_, served_on) in FAST_PATHS.items() for engine, inputs in served_on]


def _fast_path_graph(engine, inputs):
    nodes = pd.DataFrame({"id": [1, 2, 3, 4, 5], "kind": ["P", "P", "C", "C", "P"]})
    edges = pd.DataFrame({"src": [1, 2, 3, 4, 1, 2], "dst": [2, 3, 4, 5, 3, 4], "t": ["R", "R", "R", "R", "S", "R"]})
    if engine == "polars":
        nodes, edges = pl.from_pandas(nodes), pl.from_pandas(edges)
        if inputs == "lazy":
            nodes, edges = nodes.lazy(), edges.lazy()
    return graphistry.nodes(nodes, "id").edges(edges, "src", "dst")


@pytest.mark.route_engaged("cypher-fast", "polars-single-node")
@pytest.mark.parametrize("path,engine,inputs", FAST_PATH_CASES)
def test_the_sweep_queries_engage_their_fast_path(path, engine, inputs):
    from graphistry.compute.gfql.index import index_trace

    with index_trace() as steps:
        _fast_path_graph(engine, inputs).gfql(FAST_PATHS[path][0], engine=engine)
    assert any(step.get("seam") == path and step.get("served") for step in steps)


@pytest.mark.parametrize("path,engine,inputs", FAST_PATH_CASES)
def test_every_fast_path_runs_the_chain_hooks_and_a_denial_stops_it(path, engine, inputs):
    query = FAST_PATHS[path][0]
    fired = [event[0] for event in _run(engine, query, {}, graph=_fast_path_graph(engine, inputs))[1]]
    assert "prechain" in fired and "postchain" in fired
    denied = _run(engine, query, {}, deny=("prechain",), graph=_fast_path_graph(engine, inputs))[0]
    assert denied[:2] == ("prechain", "no prechain")


STARS = "MATCH (p {kind: 'P'})-[{t: 'F'}]->(i {kind: 'I'}), (p)-[{t: 'L'}]->(c {kind: 'C'}) "
TWO_STAR = {"count": STARS + "RETURN count(p) AS n", "grouped": STARS + "RETURN c.id AS key, count(p) AS n ORDER BY key"}


def _two_star_graph(engine):
    nodes = pd.DataFrame({"id": [1, 2, 3, 4, 5, 6], "kind": ["P", "P", "I", "I", "C", "C"]})
    edges = pd.DataFrame({"src": [1, 1, 2, 2, 1], "dst": [3, 5, 4, 6, 6], "t": ["F", "L", "F", "L", "L"]})
    if engine == "polars":
        nodes, edges = pl.from_pandas(nodes), pl.from_pandas(edges)
    return graphistry.nodes(nodes, "id").edges(edges, "src", "dst")


def _two_star_shortcut_answers(monkeypatch, engine, query, policy=None):
    import graphistry.compute.gfql_unified as unified

    answered = []
    grouped_count = unified._connected_join_two_star_fast_grouped_count

    def spy(*args, **kwargs):
        out = grouped_count(*args, **kwargs)
        answered.append(out is not None)
        return out

    monkeypatch.setattr(unified, "_connected_join_two_star_fast_grouped_count", spy)
    _two_star_graph(engine).gfql(query, engine=engine, policy=policy)
    return any(answered)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("shape", sorted(TWO_STAR))
def test_a_two_star_count_takes_its_shortcut_only_without_a_policy(monkeypatch, shape, engine):
    assert _two_star_shortcut_answers(monkeypatch, engine, TWO_STAR[shape])
    assert not _two_star_shortcut_answers(monkeypatch, engine, TWO_STAR[shape], policy={"prechain": lambda context: None})


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("shape", sorted(TWO_STAR))
def test_a_two_star_count_runs_the_chain_hooks_and_a_denial_stops_it(shape, engine):
    graph = _two_star_graph(engine)
    outcome, events = _run(engine, TWO_STAR[shape], {}, graph=graph)
    assert outcome == ("answered",) and "prechain" in [event[0] for event in events]
    assert _run(engine, TWO_STAR[shape], {}, deny=("prechain",), graph=graph)[0][:2] == ("prechain", "no prechain")
    plain = graph.gfql(TWO_STAR[shape], engine=engine)._nodes
    hooked = graph.gfql(TWO_STAR[shape], engine=engine, policy={"prechain": lambda context: None})._nodes
    assert _records(plain) == _records(hooked) and len(_records(plain)) > 0


def _records(frame):
    return frame.to_dicts() if isinstance(frame, pl.DataFrame) else frame.to_dict("records")


def _serialized(value):
    if isinstance(value, list):
        return [_serialized(item) for item in value]
    return value.to_json(validate=False) if isinstance(value, ASTSerializable) else value


def _handed_to_hooks(engine, query, extra):
    seen = []

    def record(context):
        stats = context.get("graph_stats") or {}
        seen.append((context["hook"], context.get("call_op"), repr(context.get("call_params")),
                     repr(_serialized(context.get("query"))), stats.get("nodes"), stats.get("edges"),
                     context.get("error_type"), sorted((key, type(value).__name__) for key, value in context.items()),
                     sorted(context.get("graph_stats") or {})))

    try:
        _graph(engine).gfql(query, engine=engine, policy={hook: record for hook in HOOKS}, **extra)
    except Exception as error:  # noqa: BLE001
        seen.append(type(error).__name__)
    return seen


# Polars runs OPTIONAL MATCH by seeding the optional arm with node ids, which its prechain query shows
SAME_PLAN = [shape for shape in SHAPES if shape[0] != "cypher-optional"]


@pytest.mark.parametrize("name,query,extra", SAME_PLAN, ids=[shape[0] for shape in SAME_PLAN])
def test_polars_hooks_are_handed_what_pandas_hooks_are_handed(name, query, extra):
    assert _handed_to_hooks("polars", query, extra) == _handed_to_hooks("pandas", query, extra), name


@pytest.mark.parametrize("deny", [("prechain", "postchain"), ("precall", "postchain"), ("postchain", "postload"),
                                  ("postcall", "postload")], ids="+".join)
def test_which_denial_wins_matches_pandas(deny):
    query = CHAIN_ROWS
    expected = _run("pandas", query, {}, deny=deny)
    assert expected[0][0] != "answered"
    assert _run("polars", query, {}, deny=deny) == expected


@pytest.mark.parametrize("name,query,extra", SHAPES, ids=[shape[0] for shape in SHAPES])
def test_a_policy_does_not_change_the_polars_answer(name, query, extra):
    if name == "cypher-unknown-column":
        pytest.skip("raises with and without a policy")
    answer = _answer(query, extra, None)
    assert any(frame is not None and frame[1] for frame in answer)
    assert _answer(query, extra, {hook: lambda context: None for hook in HOOKS}) == answer


@pytest.mark.parametrize("inputs", INPUTS)
@pytest.mark.parametrize("name,query,extra", CHAINED, ids=[shape[0] for shape in CHAINED])
def test_prechain_denial_stops_before_any_work(monkeypatch, name, query, extra, inputs):
    from graphistry.compute.gfql.lazy.engine.polars import chain as polars_chain

    g = _graph("polars", inputs)
    work = []
    run_chain = polars_chain.chain_polars
    counted = _spy_reads(monkeypatch, work)
    monkeypatch.setattr(polars_chain, "chain_polars", lambda *a, **k: (work.append("chain"), run_chain(*a, **k))[1])

    def deny(context):
        raise PolicyException(context["phase"], "no")

    with pytest.raises((PolicyException, RuntimeError), match="no"):  # let() wraps in RuntimeError, as on pandas
        g.gfql(query, engine="polars", policy={"prechain": deny}, **extra)
    assert work == []
    assert len(counted) == (2 if inputs == "lazy" else 0)  # one row count per lazy frame, for the hook's graph_stats


@pytest.mark.parametrize("query", [[call("get_degrees")], ASTLet({"deg": call("get_degrees")})], ids=["chain", "let"])
def test_precall_denial_stops_before_the_call_runs(monkeypatch, query):
    from graphistry.compute.gfql.call import executor
    from graphistry.compute.gfql.lazy.engine.polars import chain as polars_chain

    work = []
    for module, name in ((polars_chain, "get_degrees_polars"), (executor, "_execute_validated_call")):
        kernel = getattr(module, name)
        monkeypatch.setattr(module, name, lambda *a, _kernel=kernel, **k: (work.append(1), _kernel(*a, **k))[1])

    def deny(context):
        raise PolicyException(context["phase"], "no")

    _graph("polars").gfql(query, engine="polars")
    assert work, "the spy must see the call run"
    work.clear()
    with pytest.raises((PolicyException, RuntimeError), match="no"):
        _graph("polars").gfql(query, engine="polars", policy={"precall": deny})
    assert work == []


@pytest.mark.parametrize("name,query,extra", CHAINED, ids=[shape[0] for shape in CHAINED])
def test_scan_input_fires_the_pandas_hooks_and_a_denial_reads_only_row_counts(monkeypatch, tmp_path, name, query, extra):
    g = _scanned_graph(tmp_path)
    assert _run("polars", query, extra, graph=g) == _run("pandas", query, extra), name
    reads = []
    counted = _spy_reads(monkeypatch, reads)
    assert _run("polars", query, extra, graph=g, deny=("prechain",))[0][0] != "answered"
    assert reads == []
    assert counted and len(counted) % 2 == 0  # node and edge row counts, for each hook that is handed graph_stats


@pytest.mark.parametrize("query", [[n(name="a"), e_forward(), n(name="a")], [n(), call("rows"), e_forward(), n()]],
                         ids=["duplicate-alias", "interior-call"])
def test_a_rejected_chain_fires_the_pandas_hooks(query):
    expected = _run("pandas", query, {})
    assert expected[0][0] != "answered"
    assert _run("polars", query, {}) == expected


def test_a_query_inside_a_hook_and_the_next_query_are_not_policied():
    from graphistry.compute.gfql.call.executor import _thread_local

    events = []

    def prechain(context):
        events.append(context["operation_path"])
        _graph("polars").gfql(CHAIN_ROWS, engine="polars")

    _graph("polars").gfql(SHAPES[0][1], engine="polars", policy={"prechain": prechain})
    assert len(events) == 1
    assert getattr(_thread_local, "policy", None) is None


def test_hooks_see_the_rows_before_a_where_that_could_run_early():
    """Without a policy, part of this WHERE runs inside rows(); with hooks, where_rows() must do it."""
    from graphistry.tests.compute.gfql import test_q2_scheduled_precollect as early

    seen = []

    def record(context):
        seen.append((context.get("call_op"), (context.get("graph_stats") or {}).get("nodes")))

    early._graph().gfql(early._q(), engine="polars", policy={"postcall": record})
    (first, before), (second, after) = seen[:2]
    assert (first, second, after) == ("rows", "where_rows", 5) and before > after, seen
