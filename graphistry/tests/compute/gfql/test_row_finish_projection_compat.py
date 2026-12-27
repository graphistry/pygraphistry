"""Companion to ``test_row_finish_projection_generic``: the column projection changes no error, warning or hook table,
and each guard of ``projection_columns`` that the first file does not reach declines."""
import contextlib
import warnings

import pytest

pl = pytest.importorskip("polars")

import graphistry  # noqa: E402
from graphistry.compute.ast import (  # noqa: E402
    ASTCall, e_forward, group_by, n, order_by, rows, serialize_binding_ops, with_,
)
from graphistry.compute.exceptions import GFQLSchemaError, GFQLValidationError  # noqa: E402
from graphistry.compute.gfql.lazy.engine.polars import row_finish_projection as projection  # noqa: E402
from graphistry.compute.gfql_unified import gfql_clear_caches  # noqa: E402
from graphistry.tests.compute.gfql.test_row_finish_projection_generic import (  # noqa: E402
    HOP2, ITEMS, READ, SPEC, WHERE, _ask, _calls, _frames, _graph, _run, _shape,
)


@contextlib.contextmanager
def _gpu_request(monkeypatch, projected):
    """The planner sees a GPU target, collects stay on the CPU; yields what the projection answered."""
    from graphistry.compute.gfql import cudf_compat, lazy

    asked = []
    select = projection.projection_columns

    def consulted(*args, **kwargs):
        asked.append(select(*args, **kwargs) if projected else None)
        return asked[-1]

    with monkeypatch.context() as patch:
        patch.setattr(cudf_compat, "cudf_version", lambda: (26, 10))
        patch.setattr(lazy, "active_target", lambda: lazy.ExecutionTarget.GPU)
        patch.setattr(lazy, "_engine_for", lambda target: None)
        patch.setattr(projection, "projection_columns", consulted)
        yield asked


def _outcome(monkeypatch, graph, query, projected, strict=False):
    """((error type, message) or (table shape, user warnings), what the projection answered)."""
    gfql_clear_caches()  # a cached compile would not warn again
    with warnings.catch_warnings(record=True) as seen, _gpu_request(monkeypatch, projected) as asked:
        warnings.simplefilter("always")
        try:
            table = graph.gfql(query, engine="polars", strict=strict)._nodes
        except (GFQLValidationError, NotImplementedError) as error:
            return ("error", type(error), str(error)), asked
    return ("answer", _shape(table), [str(w.message) for w in seen if w.category is UserWarning]), asked


def _call_list(items):
    return [rows(binding_ops=serialize_binding_ops([n(name="a"), e_forward(name="r1"), n(name="b")])),
            with_(items, extend=True),
            group_by(["code"], [("tags", "count_distinct", "counted")]),
            order_by([("code", "asc")])]


UNUSED_MISSING = [("code", "b.code"), ("counted", "r1.tag"), ("unused", "r1.missing")]


@pytest.mark.parametrize("strict", [True, False])
def test_a_missing_property_in_an_unused_item_preserves_the_baseline(monkeypatch, strict):
    on, asked = _outcome(monkeypatch, _graph(), _call_list(UNUSED_MISSING), True, strict)
    off, _ = _outcome(monkeypatch, _graph(), _call_list(UNUSED_MISSING), False, strict)
    assert on == off
    assert all(value is None for value in asked)
    if strict:
        assert on[:2] == ("error", GFQLSchemaError)
    else:
        assert on[0] == "answer" and on[2] == []
        assert on[1][2] == [("n%02d" % i, 4 if i in (2, 9, 10) else 5) for i in range(12)]


@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize("query", [
    "MATCH (a)-[r1]->(b) RETURN b.code AS code, count(DISTINCT r1.missing) AS tags ORDER BY code",
    "MATCH (a)-[r1]->(b) RETURN b.missing AS code, count(DISTINCT r1.tag) AS tags ORDER BY code",
    "MATCH (a)-[r1]->(b)-[r2]->(c) WHERE r1.missing = r2.day "
    "RETURN b.code AS code, count(DISTINCT r1.tag) AS tags ORDER BY code",
], ids=["counted", "key", "predicate"])
def test_a_missing_property_in_a_compiled_query_behaves_as_before(monkeypatch, query, strict):
    on, asked = _outcome(monkeypatch, _graph(), query, True, strict)
    off, _ = _outcome(monkeypatch, _graph(), query, False, strict)
    assert on == off
    assert all(columns is None for columns in asked)


def _dotted_graph():
    nodes, edges = _frames()
    nodes["x.y"] = list(nodes["code"])
    return graphistry.nodes(pl.DataFrame(nodes), "id").edges(pl.DataFrame(edges), "s", "d")


@pytest.mark.parametrize("expr", ["b.x.y", "b.`x.y`", "'b.code'"], ids=["dotted", "quoted_dotted", "literal"])
def test_dotted_and_literal_items_behave_as_before(monkeypatch, expr):
    calls = _call_list([("code", expr), ("counted", "r1.tag")])
    on, asked = _outcome(monkeypatch, _dotted_graph(), calls, True)
    off, _ = _outcome(monkeypatch, _dotted_graph(), calls, False)
    assert on == off
    assert all(columns is None for columns in asked)


def test_a_rows_hook_gets_the_same_columns_in_the_same_order(monkeypatch):
    calls = _call_list([("code", "b.code"), ("counted", "r1.tag")])

    def seen_by_hook(projected):
        found = []

        def postcall(context):
            if context.get("call_op") == "rows":
                found.append(list(context["plottable"]._nodes.columns))

        with _gpu_request(monkeypatch, projected) as asked:
            _graph().gfql(calls, engine="polars", policy={"postcall": postcall})
        assert asked == []
        return found

    with_projection = seen_by_hook(True)
    assert with_projection == seen_by_hook(False)
    assert with_projection and "r1.weight" in with_projection[0]


@pytest.mark.parametrize("tail", [
    "AND r1.closed + 1 < r2.opened ",
    "AND r1.closed < r2.opened + 1 ",
], ids=["left", "right"])
def test_an_unsupported_predicate_collects_every_column(monkeypatch, tail):
    query = HOP2 + tail + "RETURN b.code AS code, count(DISTINCT r1.tag) AS tags ORDER BY tags DESC, code ASC"
    on, collected, asked = _run(monkeypatch, _graph(), query)
    off, full, _ = _run(monkeypatch, _graph(), query, projected=False)
    assert all(value is None for value in asked) and collected == full
    assert on.height > 0 and _shape(on) == _shape(off)


# ---- guards of the helper itself ----

@pytest.mark.parametrize("expr", ["NOT r1.day = r2.day", "NOT (r1.tag IS NULL) AND r1.day = r2.day"])
def test_not_is_a_proved_predicate(expr):
    assert _ask(_calls(where={"expr": expr})) == READ


@pytest.mark.parametrize("expr", ["r1.tag <> 'b.kind'", "r1.tag <> '^.*$'"], ids=["column_like", "pattern_like"])
def test_a_literal_is_not_a_read(expr):
    assert _ask(_calls(where={"expr": expr})) == ["r1.tag", "b.code"]


@pytest.mark.parametrize("params", [{}, {"expr": None}, {"expr": 1}], ids=["absent", "none", "number"])
def test_a_where_without_text_keeps_every_column(params):
    calls = _calls()
    calls[0] = ASTCall("where_rows", params)
    assert _ask(calls) is None


@pytest.mark.parametrize("items", [
    None, [], tuple(ITEMS), ["b.code"], [("code", "b.code", "x")], [("code", ["b.code"])], [("code", {"b": "code"})],
], ids=["none", "empty", "not_a_list", "bare_string", "triple", "list_value", "dict_value"])
def test_malformed_with_items_keep_every_column(items):
    calls = _calls()
    calls[1] = ASTCall("with_", {"items": items, "extend": True})
    assert _ask(calls) is None


@pytest.mark.parametrize("value", [None, True, 1, 1.5])
def test_a_constant_item_is_accepted(value):
    assert _ask(_calls(items=ITEMS + [("constant", value)])) == READ


@pytest.mark.parametrize("calls", [_calls(keys=(1,)), _calls(spec=("tags", "count_distinct", 1))],
                         ids=["key", "aggregation_input"])
def test_a_name_that_is_not_text_keeps_every_column(calls):
    assert _ask(calls) is None


def test_a_grouping_without_where_or_with_reads_its_own_columns():
    calls = [ASTCall("group_by", {"keys": ["b.code"], "aggregations": [("tags", "count_distinct", "r1.tag")]})]
    assert _ask(calls) == ["r1.tag", "b.code"]


def test_a_with_without_where_reads_its_own_columns():
    calls = [ASTCall("with_", {"items": ITEMS, "extend": True}),
             ASTCall("group_by", {"keys": ["code"], "aggregations": [SPEC]})]
    assert _ask(calls) == ["r1.tag", "b.code"]


@pytest.mark.parametrize("lowered", [None, pl.col("r1.weight")], ids=["not_lowered", "reads_another_column"])
def test_a_lowering_that_disagrees_with_the_parse_keeps_every_column(monkeypatch, lowered):
    from graphistry.compute.gfql.lazy.engine.polars import row_pipeline

    assert _ask(_calls(where={"expr": WHERE})) == READ
    monkeypatch.setattr(row_pipeline, "_lower_row_predicate", lambda *args, **kwargs: lowered)
    assert _ask(_calls(where={"expr": WHERE})) is None


@pytest.mark.route_engaged("polars-row-finish-projection")
def test_projection_explains_eligible_and_declined_queries(monkeypatch):
    from graphistry.tests.compute.gfql.engagement import assert_fast_path
    from graphistry.tests.compute.gfql.test_row_finish_projection_generic import GROUPED, TOTAL

    with _gpu_request(monkeypatch, True):
        for query in (GROUPED, TOTAL):
            assert_fast_path(_graph(), query, "row_finish_projection", served=True, engine="polars")
        unsupported = GROUPED.replace("count(DISTINCT r1.tag)", "sum(r1.opened)")
        assert_fast_path(_graph(), unsupported, "row_finish_projection", served=False, engine="polars")


@pytest.mark.parametrize("name", ["code ", "`code`"], ids=["space", "backticks"])
@pytest.mark.parametrize("site", ["with", "key", "operand"])
def test_exact_binding_name_precedes_parsed_property(monkeypatch, name, site):
    nodes = pl.DataFrame({"id": [0, 1, 2], "code": ["a", "b", "c"], name: ["x", "x", "x"]})
    edges = pl.DataFrame({"s": [0, 0], "d": [1, 2], "tag": ["same", "same"]})
    graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    field = "b." + name
    calls = _call_list([("code", field), ("counted", "r1.tag")])
    if site == "key":
        calls = [calls[0], group_by([field], [("tags", "count_distinct", "r1.tag")])]
    elif site == "operand":
        calls = [calls[0], group_by(["r1.tag"], [("tags", "count_distinct", field)])]
    off, _ = _outcome(monkeypatch, graph, calls, False)
    on, _ = _outcome(monkeypatch, graph, calls, True)
    assert off[0] == "answer" and off[1][2] == [("same" if site == "operand" else "x", 1)]
    assert on == off


@pytest.mark.parametrize("alias", ["^(.+[.]tag|b[.]code)$", "*"])
@pytest.mark.parametrize("site", ["key", "operand"])
def test_selector_alias_preserves_full_binding(monkeypatch, alias, site):
    nodes = pl.DataFrame({"id": [0, 1, 2], "code": ["a", "b", "c"]})
    edges = pl.DataFrame({"s": [0, 0], "d": [1, 2], "tag": ["same", "same"]})
    graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    binding = _call_list([("code", "b.code")])[0]
    key, operand = (alias, "r1.tag") if site == "key" else ("r1.tag", alias)
    calls = [binding, with_([(alias, "r1.tag")], extend=True),
             group_by([key], [("n", "count_distinct", operand)])]
    off, _ = _outcome(monkeypatch, graph, calls, False)
    on, decisions = _outcome(monkeypatch, graph, calls, True)
    assert off[0] == ("error" if alias == "*" and site == "operand" else "answer")
    assert on == off
    assert decisions in ([], [None])  # Forced-off replay bypasses the selector.
