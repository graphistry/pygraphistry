"""Column projection of the binding-row collect ahead of a grouped ``count(DISTINCT)`` on the Polars GPU target.

The GPU target is requested on the CPU: the planner sees ``ExecutionTarget.GPU`` while every collect uses the default
CPU engine. That checks which columns are collected and what the query answers, not cudf-polars execution.
"""
import random

import pytest

pl = pytest.importorskip("polars")

import graphistry  # noqa: E402
from graphistry.compute.ast import ASTCall, e_forward, n  # noqa: E402
from graphistry.compute.gfql.index.api import index_trace  # noqa: E402
from graphistry.compute.gfql.lazy.engine.polars import row_finish_projection as projection  # noqa: E402

HOP2 = ("MATCH (a)-[r1]->(b)-[r2]->(c) "
        "WHERE r1.day = 1 AND r1.day = r2.day AND r1.tag = r2.tag AND r1.tag IS NOT NULL AND r1.tag <> '' "
        "AND r1.closed < r2.opened ")
HOP3 = ("MATCH (a)-[r1]->(b)-[r2]->(c)-[r3]->(d) "
        "WHERE r1.day = 1 AND r1.day = r2.day AND r1.day = r3.day AND r1.tag = r2.tag AND r1.tag = r3.tag "
        "AND r1.tag IS NOT NULL AND r1.tag <> '' AND r1.closed < r2.opened AND r2.closed < r3.opened ")
GROUPED = HOP2 + "RETURN b.code AS code, count(DISTINCT r1.tag) AS tags ORDER BY tags DESC, code ASC LIMIT 5"
TOTAL = HOP3 + "RETURN count(DISTINCT r1.tag) AS tags"
GROUPED_READS = {"r1.day", "r1.tag", "r1.closed", "r2.day", "r2.tag", "r2.opened", "b.code"}
TOTAL_READS = {"r1.day", "r1.tag", "r1.closed", "r2.day", "r2.tag", "r2.opened", "r2.closed",
               "r3.day", "r3.tag", "r3.opened"}
TAGS = ("t0", "t1", "t2", "t3", "", None)


def _frames(tags=TAGS, days=(0, 1), n_edges=240, null_codes=False):
    rng = random.Random(5)
    n_nodes = 12
    nodes = {"id": list(range(n_nodes)),
             "code": [None if null_codes and i % 3 == 0 else "n%02d" % i for i in range(n_nodes)],
             "kind": ["x" if i % 2 else "y" for i in range(n_nodes)]}
    edges = {name: [] for name in ("s", "d", "day", "tag", "opened", "closed", "weight", "note")}
    for i in range(n_edges):
        edges["s"].append(rng.randrange(n_nodes))
        edges["d"].append(rng.randrange(n_nodes))
        edges["day"].append(days[rng.randrange(len(days))])
        edges["tag"].append(tags[rng.randrange(len(tags))])
        edges["opened"].append(rng.randrange(50))
        edges["closed"].append(rng.randrange(50))
        edges["weight"].append(rng.random())
        edges["note"].append("row %d" % i)
    return nodes, edges


def _graph(**kwargs):
    nodes, edges = _frames(**kwargs)
    return graphistry.nodes(pl.DataFrame(nodes, schema_overrides={"code": pl.String}), "id").edges(
        pl.DataFrame(edges, schema_overrides={"tag": pl.String}), "s", "d")


def _pandas_rows(query):
    pd = pytest.importorskip("pandas")
    nodes, edges = _frames()
    graph = graphistry.nodes(pd.DataFrame(nodes), "id").edges(pd.DataFrame(edges), "s", "d")
    return list(graph.gfql(query, engine="pandas")._nodes.itertuples(index=False, name=None))


def _run(monkeypatch, graph, query, gpu=True, projected=True, policy=None):
    """(result table, column lists of the ROW_FINISH collects, what the projection was asked and answered)."""
    from graphistry.compute.gfql import lazy

    collected, decisions = [], []
    collect, select = lazy.collect, projection.projection_columns

    def spy(frame, *args, **kwargs):
        out = collect(frame, *args, **kwargs)
        if kwargs.get("site") is lazy.CpuCollectSite.ROW_FINISH:
            collected.append(list(out.columns))
        return out

    def consulted(*args, **kwargs):
        decisions.append(select(*args, **kwargs) if projected else None)
        return decisions[-1]

    with monkeypatch.context() as patch:
        patch.setattr(lazy, "collect", spy)
        patch.setattr(projection, "projection_columns", consulted)
        if gpu:
            from graphistry.compute.gfql import cudf_compat

            patch.setattr(cudf_compat, "cudf_version", lambda: (26, 10))
            patch.setattr(lazy, "active_target", lambda: lazy.ExecutionTarget.GPU)
            patch.setattr(lazy, "_engine_for", lambda target: None)
        kwargs = {} if policy is None else {"policy": policy}
        table = graph.gfql(query, engine="polars", **kwargs)._nodes
    return table, collected, decisions


def _shape(table):
    return list(table.columns), [str(t) for t in table.dtypes], table.rows()


@pytest.mark.parametrize("query,reads", [(GROUPED, GROUPED_READS), (TOTAL, TOTAL_READS)], ids=["grouped", "total"])
@pytest.mark.route_engaged("polars-row-finish-projection")
def test_only_the_columns_read_later_are_collected(monkeypatch, query, reads):
    on, narrow, asked = _run(monkeypatch, _graph(), query)
    off, full, _ = _run(monkeypatch, _graph(), query, projected=False)

    assert len(asked) == 1 and asked[0] is not None
    assert len(narrow) == len(full) == 1  # no retry
    assert set(narrow[0]) == reads and len(full[0]) > len(reads)
    assert narrow[0] == [name for name in full[0] if name in reads]  # the table's own order
    assert _shape(on) == _shape(off)


@pytest.mark.parametrize("query", [GROUPED, TOTAL], ids=["grouped", "total"])
def test_projection_result_matches_pandas(monkeypatch, query):
    on, _, _ = _run(monkeypatch, _graph(), query)
    assert on.height > 0 and on.rows() == _pandas_rows(query)
    assert max(row[-1] for row in on.rows()) > 0


def test_the_cpu_target_is_not_projected(monkeypatch):
    table, collected, asked = _run(monkeypatch, _graph(), GROUPED, gpu=False)
    assert asked == [] and table.height > 0
    assert len(collected) == 1 and len(collected[0]) > len(GROUPED_READS)


def test_a_policy_hook_sees_every_binding_column(monkeypatch):
    plain, full, _ = _run(monkeypatch, _graph(), GROUPED, projected=False)
    seen = []

    def postcall(context):
        if context.get("call_op") == "rows":
            seen.append(list(context["plottable"]._nodes.columns))

    hooked, collected, asked = _run(monkeypatch, _graph(), GROUPED, policy={"postcall": postcall})

    assert asked == []
    assert collected[-1] == full[0]
    assert seen and set(full[0]) <= set(seen[-1])
    assert _shape(hooked) == _shape(plain)


@pytest.mark.parametrize("data", [dict(days=(0,)), dict(tags=(None,)), dict(tags=("",))],
                         ids=["no_match", "null_tags", "empty_tags"])
@pytest.mark.parametrize("query,rows", [(GROUPED, []), (TOTAL, [(0,)])], ids=["grouped", "total"])
def test_nothing_to_count_answers_as_without_the_projection(monkeypatch, data, query, rows):
    on, _, asked = _run(monkeypatch, _graph(**data), query)
    off, _, _ = _run(monkeypatch, _graph(**data), query, projected=False)
    assert on.rows() == rows
    assert _shape(on) == _shape(off)


def test_a_null_group_key_is_kept(monkeypatch):
    query = GROUPED.replace(" LIMIT 5", "")
    on, _, asked = _run(monkeypatch, _graph(null_codes=True), query)
    off, _, _ = _run(monkeypatch, _graph(null_codes=True), query, projected=False)
    assert None in on["code"].to_list()
    assert _shape(on) == _shape(off)


@pytest.mark.route_engaged("polars-row-finish-aggregate")
def test_plain_count_bypasses_projection(monkeypatch):
    query = HOP2 + "WITH b.code AS code, count(*) AS n RETURN code, n ORDER BY code"
    with index_trace() as steps:
        cpu, _, _ = _run(monkeypatch, _graph(), query, gpu=False)
    table, _, asked = _run(monkeypatch, _graph(), query)
    assert [s["served"] for s in steps if s.get("seam") == "row_finish_aggregate_fused"] == [True]
    assert asked == []  # Plain counts bypass this optimization with or without GPU fusion.
    assert table.height > 0 and _shape(table) == _shape(cpu)


# ---- what the projection declines ----

SCHEMA = {"r1.day": pl.Int64, "r1.tag": pl.String, "r1.weight": pl.Float64, "b": pl.Boolean, "b.code": pl.String,
          "b.kind": pl.String, "r2.day": pl.Int64, "r2.tag": pl.String}
WHERE = "r1.day = r2.day AND r1.tag <> ''"
ITEMS = [("code", "b.code"), ("counted", "r1.tag")]
SPEC = ("tags", "count_distinct", "counted")
READ = ["r1.day", "r1.tag", "b.code", "r2.day"]


def _calls(where=None, items=ITEMS, keys=("code",), spec=SPEC, between=(), after=()):
    return ([ASTCall("where_rows", where or {"expr": WHERE}),
             ASTCall("with_", {"items": list(items), "extend": True})]
            + list(between)
            + [ASTCall("group_by", {"keys": list(keys), "aggregations": [spec]})]
            + list(after))


def _ask(calls, schema=SCHEMA, names=("a", "r1", "b", "r2", "c")):
    graph = graphistry.nodes(pl.DataFrame({"id": [0]}), "id").edges(pl.DataFrame({"s": [0], "d": [0]}), "s", "d")
    ops = [e_forward(name=name) if i % 2 else n(name=name) for i, name in enumerate(names)]
    return projection.projection_columns(calls, graph, ops, schema)


def test_the_accepted_shape_that_the_refusals_vary():
    assert _ask(_calls()) == READ
    assert _ask(_calls(after=[ASTCall("order_by", {"keys": [("code", "asc")]})])) == READ


@pytest.mark.parametrize("expr", [
    "r1.day = ", "r1.tag =~ 't.*'", "toUpper(r1.tag) = 'T0'", "r1.day + 1 = r2.day", "r1.day IN [1]",
    "r1.missing = 1", "z.day = 1", "r1 IS NOT NULL", "__current__ IS NOT NULL",
], ids=["malformed", "regex", "function", "arithmetic", "in_list", "missing", "unknown_alias", "bare_alias", "hidden"])
def test_a_predicate_outside_the_proved_forms_keeps_every_column(expr):
    assert _ask(_calls(where={"expr": expr})) is None


def test_a_filter_dict_beside_the_expression_keeps_every_column():
    assert _ask(_calls(where={"expr": WHERE, "filter_dict": {"r1.day": 1}})) is None


def test_a_dotted_name_with_two_readings_keeps_every_column():
    schema = dict(SCHEMA, **{"r1.x.y": pl.String})
    assert _ask(_calls(where={"expr": "r1.`x.y` IS NOT NULL"}), schema=schema) is None


@pytest.mark.parametrize("items", [
    [("code", "b.missing"), ("counted", "r1.tag")],
    [("code", "__current__"), ("counted", "r1.tag")],
    [("code", "r1.day + 1"), ("counted", "r1.tag")],
    [("code", "b"), ("counted", "r1.tag")],
    [("code", "b.code"), ("code", "r1.tag")],
    [("b", "b.code"), ("counted", "r1.tag")],
    [("r1.day", "b.code"), ("counted", "r1.tag")],
    [("__gfql_x", "b.code"), ("counted", "r1.tag")],
], ids=["missing", "hidden", "expression", "bare_alias", "reused", "shadows_alias", "shadows_column", "reserved"])
def test_a_with_item_that_is_not_a_plain_new_name_keeps_every_column(items):
    assert _ask(_calls(items=items)) is None


@pytest.mark.parametrize("calls", [
    _calls(keys=()),
    _calls(keys=("r1",)),
    _calls(keys=("missing",)),
    _calls(keys=("^b.*$",)),
    _calls(spec=("tags", "count", "counted")),
    _calls(spec=("tags", "sum", "counted")),
    _calls(spec=("tags", "count_distinct")),
    _calls(between=[ASTCall("distinct", {})]),
    _calls(between=[ASTCall("where_rows", {"expr": WHERE})]),
    _calls(after=[ASTCall("unwind", {"expr": "tags", "as_": "x"})]),
    _calls()[:2],
    [],
], ids=["no_keys", "alias_key", "missing_key", "pattern_key", "count", "sum", "short_spec", "distinct_before",
        "filter_after_with", "unwind_after", "no_group", "no_calls"])
def test_an_unsupported_suffix_keeps_every_column(calls):
    assert _ask(calls) is None


@pytest.mark.parametrize("dtype", [pl.List(pl.String), pl.Struct({"x": pl.String})], ids=["list", "struct"])
def test_a_nested_column_that_is_read_keeps_every_column(dtype):
    assert _ask(_calls(), schema=dict(SCHEMA, **{"b.code": dtype})) is None


def test_a_name_bound_twice_keeps_every_column():
    assert _ask(_calls(), names=("a", "r1", "b", "r1", "c")) is None
