"""Remote compilation must preserve semantics or decline before upload/HTTP."""
from graphistry.tests.gpu_lanes import CUDF_LANE

import os
from unittest.mock import patch

import pandas as pd
import pytest

import graphistry
from graphistry.Engine import series_to_pylist
from graphistry.compute import e_forward, let, n
from graphistry.compute.ast import ASTCall, ASTRef, from_json
from graphistry.compute.chain import Chain
from graphistry.compute.chain_remote import _compiled_to_let_json
from graphistry.compute.exceptions import GFQLValidationError
from graphistry.compute.gfql.cypher.lowering import compile_cypher_query
from graphistry.compute.gfql.cypher.parser import parse_cypher
from graphistry.compute.gfql.same_path_types import col, compare
from graphistry.tests.compute.test_chain_remote_v2 import _JSON_RESPONSE, _mock_plottable, _send


def _graph():
    return graphistry.nodes(
        pd.DataFrame({"id": ["u", "v", "x", "y"], "t": [1, 2, 5, 3]}), "id"
    ).edges(pd.DataFrame({"s": ["u", "x"], "d": ["v", "y"], "eid": ["k", "m"]}), "s", "d").bind(edge="eid")


@pytest.mark.parametrize("validate", [True, False])
@pytest.mark.parametrize(
    "query,field",
    [
        ("GRAPH g = GRAPH { MATCH (n) WHERE n.t > 3 OR n.t < 2 } USE g MATCH (n) RETURN n.id", "where"),
        ("GRAPH { MATCH (n) WHERE n.t > 3 OR n.t < 2 }", "where"),
        ("GRAPH g = GRAPH { MATCH (a)-[r]->(b) WHERE a.t < b.t } USE g MATCH (n) RETURN n.id", "where"),
        ("GRAPH g0 = GRAPH { MATCH (n) } GRAPH g1 = GRAPH { USE g0 MATCH (a)-[r]->(b) WHERE a.t < b.t } USE g1 MATCH (n) RETURN n.id", "where"),
        ("CALL graphistry.degree.write()", "call"),
        ("GRAPH { CALL graphistry.degree.write() }", "call"),
        ("CALL graphistry.degree()", "call"),
        ("CALL graphistry.degree() YIELD nodeId, degree RETURN nodeId, degree", "call"),
        ("GRAPH g = GRAPH { CALL graphistry.degree.write() } USE g MATCH (n) RETURN n.id", "call"),
        ("MATCH (a) OPTIONAL MATCH (a)-[r]->(b) RETURN a.id AS a, b.id AS b", "optional_match"),
        ("MATCH (a) OPTIONAL MATCH (a)-[r]->(b) RETURN b", "optional_match"),
        ("MATCH (a) OPTIONAL MATCH (a)-[r]->(b) RETURN a, b", "optional_match"),
        ("MATCH (a) WITH a OPTIONAL MATCH (a)-[r]->(b) RETURN a.id AS a, b.id AS b", "optional_match"),
        ("MATCH (a)-[r]->(b), (a)-[q]->(c) RETURN count(*) AS n", "match"),
        ("MATCH (a)-[r]->(b), (a)-[q]->(c), (a)-[z]->(d) RETURN d.id AS d", "match"),
        ("MATCH (a {id: 'u'}) WITH a MATCH (a)-[r]->(b) RETURN b.id AS b", "with"),
        ("MATCH (a) WITH a ORDER BY a.t LIMIT 1 MATCH (a)-[r]->(b) RETURN b.id AS b", "with"),
        ("GRAPH g = GRAPH { MATCH (a)-[r]->(b) } USE g MATCH (a) OPTIONAL MATCH (a)-[r]->(b) RETURN a.id AS a, b.id AS b", "optional_match"),
        ("GRAPH g = GRAPH { MATCH (a)-[r]->(b) } USE g MATCH (a)-[r]->(b), (a)-[q]->(c) RETURN count(*) AS n", "match"),
        ("RETURN 1 AS x", "match"),
        ("UNWIND [1, 2] AS x RETURN sum(x) AS s", "match"),
        ("WITH 1 AS x RETURN x", "match"),
        ("GRAPH g = GRAPH { MATCH (a)-[r]->(b) } USE g RETURN 1 AS x", "match"),
        ("MATCH (a) RETURN a, a.t + 1 AS z", "return"),
        ("MATCH (a) RETURN a, a.t AS z", "return"),
        ("MATCH (a) WITH a, a.t + 1 AS z RETURN a, z", "return"),
        ("MATCH (a)-[r]->(b) RETURN r, r.w + 1 AS z", "return"),
        ("MATCH (a)-[r]->(b) RETURN a, b, b.t + 1 AS z", "return"),
        ("GRAPH g = GRAPH { MATCH (a)-[r]->(b) } USE g MATCH (a) RETURN a, 7 AS z", "return"),
    ],
)
def test_unrepresentable_cypher_declines_before_io(query, field, validate):
    g = _mock_plottable(dataset_id=None)
    g.upload.return_value = _mock_plottable(dataset_id="uploaded-dataset")
    with patch("graphistry.compute.chain_remote.requests.post") as post:
        post.return_value = _JSON_RESPONSE
        with pytest.raises(GFQLValidationError) as exc:
            from graphistry.compute.chain_remote import chain_remote_generic

            chain_remote_generic(g, query, validate=validate, format="json")
        assert exc.value.context["field"] == field
    g.upload.assert_not_called()
    g._pygraphistry.refresh.assert_not_called()
    post.assert_not_called()


@pytest.mark.parametrize(
    "query",
    [
        "MATCH (a)-[r]->(b) RETURN a.id AS a, b.id AS b",
        "MATCH (a)-[r]->(b), (b)-[q]->(c) RETURN a.id AS a, c.id AS c",
        "MATCH (a) WITH a.id AS x RETURN x",
        "MATCH (a)-[r]->(b) RETURN count(*) AS n, sum(b.t) AS s",
    ],
)
def test_match_kept_whole_in_the_chain_still_sends(query):
    g = _graph()
    wire = _send(query)["gfql_query"]
    out = g.gfql(Chain.from_json(wire))
    pd.testing.assert_frame_equal(out._nodes, g.gfql(query)._nodes)


@pytest.mark.parametrize(
    "query,columns",
    [
        ("MATCH (a) RETURN a", {"id", "t"}),
        ("MATCH (a) RETURN a, a.t", {"id", "t"}),
        ("MATCH (a)-[r]->(b) RETURN a, b", {"a.id", "a.t", "b.id", "b.t"}),
        ("MATCH (a)-[r]->(b) RETURN a, b.id", {"a.id", "a.t", "b.id"}),
        ("MATCH (a)-[r]->(b) RETURN a, count(b) AS n", {"a.id", "a.t", "n"}),
    ],
)
def test_whole_entity_return_sends_every_value(query, columns):
    """The chain yields the entity's columns under its own names; ``g.gfql()`` relabels them afterwards."""
    g = _graph()
    out = g.gfql(Chain.from_json(_send(query)["gfql_query"]))._nodes
    local = g.gfql(query)._nodes
    assert columns <= set(out.columns)
    for name in columns:
        local_name = name if name in local.columns else f"a.{name}"
        assert out[name].tolist() == local[local_name].tolist()


def test_native_safelisted_call_still_serializes():
    body = _send(Chain([ASTCall("get_degrees", {})]))
    assert body["gfql_query"]["chain"][0]["function"] == "get_degrees"


@pytest.mark.parametrize(
    "query",
    [
        "GRAPH Cand = GRAPH { MATCH (a)-[r]->(b) WHERE a.t > 2 } USE cand MATCH (a)-[r]->(b) RETURN r.eid AS eid",
        "GRAPH G0 = GRAPH { MATCH (a)-[r]->(b) } GRAPH Cand = GRAPH { USE g0 MATCH (a)-[r]->(b) WHERE a.t > 2 } USE CAND MATCH (a)-[r]->(b) RETURN r.eid AS eid",
    ],
)
def test_compiled_graph_refs_keep_declared_case(query):
    g = _graph()
    wire = _compiled_to_let_json(compile_cypher_query(parse_cypher(query)))
    out = g.gfql(from_json(wire, validate=True))
    assert series_to_pylist(out._nodes["eid"]) == series_to_pylist(g.gfql(query)._nodes["eid"]) == ["m"]


@pytest.mark.parametrize("serialized", [False, True])
@pytest.mark.parametrize("engine", ["pandas", "cudf"])
@pytest.mark.parametrize("nested", [False, True])
def test_local_let_executes_chain_predicate(serialized, engine, nested):
    g = _graph()
    if engine == "cudf":
        if not CUDF_LANE:
            pytest.skip("cuDF coverage requires TEST_CUDF=1")
        cudf = pytest.importorskip("cudf")
        g = g.nodes(cudf.from_pandas(g._nodes)).edges(cudf.from_pandas(g._edges))
    query = let({"filtered": Chain(
        [n(name="a"), e_forward(name="r"), n(name="b")],
        where=[compare(col("a", "t"), "<", col("b", "t"))],
    )})
    if nested:
        query = let({"inner": query})
    if serialized:
        query = from_json(query.to_json(), validate=True)
    out = g.gfql(query, engine=engine)
    assert series_to_pylist(out._edges["eid"]) == ["k"]


def test_native_let_names_remain_case_sensitive():
    g = _graph()
    out = g.gfql(let({"Cand": n({"id": "u"}), "cand": n({"id": "v"})}), output="cand")
    assert series_to_pylist(out._nodes["id"]) == ["v"]


@pytest.mark.parametrize("serialized", [False, True])
@pytest.mark.parametrize("nested", [False, True, "ref"])
def test_remote_native_let_where_declines_before_http(serialized, nested):
    query = let({"filtered": Chain(
        [n(name="a"), e_forward(name="r"), n(name="b")],
        where=[compare(col("a", "t"), "<", col("b", "t"))],
    )})
    if nested == "ref":
        query = let({"source": n(), "filtered": ASTRef("source", [query])})
    elif nested:
        query = let({"inner": query})
    if serialized:
        query = query.to_json()
    from graphistry.compute.chain_remote import chain_remote_generic

    with patch("graphistry.compute.chain_remote.requests.post") as post:
        post.return_value = _JSON_RESPONSE
        with pytest.raises(GFQLValidationError) as exc:
            chain_remote_generic(_mock_plottable(), query, validate=False, format="json")
    assert exc.value.context["field"] == "where"
    post.assert_not_called()


@pytest.mark.parametrize("validate", [False, True])
@pytest.mark.parametrize("root_form", ["chain", "list", "serialized", "legacy"])
def test_nested_let_where_in_chain_root_declines_before_io(root_form, validate):
    nested = let({"filtered": Chain(
        [n(name="a"), e_forward(name="r"), n(name="b")],
        where=[compare(col("a", "t"), "<", col("b", "t"))],
    )})
    query = Chain([nested])
    if root_form == "list":
        query = [nested]
    elif root_form in ("serialized", "legacy"):
        query = query.to_json()
        if root_form == "legacy":
            query.pop("type")
    g = _mock_plottable(dataset_id=None)
    g.upload.return_value = _mock_plottable(dataset_id="uploaded-dataset")
    from graphistry.compute.chain_remote import chain_remote_generic

    with patch("graphistry.compute.chain_remote.requests.post") as post:
        post.return_value = _JSON_RESPONSE
        with pytest.raises(GFQLValidationError) as exc:
            chain_remote_generic(g, query, validate=validate, format="json")
        assert exc.value.context["field"] == "where"
    g.upload.assert_not_called()
    g._pygraphistry.refresh.assert_not_called()
    post.assert_not_called()


@pytest.mark.parametrize("root_form", ["chain", "serialized", "legacy"])
def test_flat_chain_where_remains_remote_supported(root_form):
    query = Chain(
        [n(name="a"), e_forward(name="r"), n(name="b")],
        where=[compare(col("a", "t"), "<", col("b", "t"))],
    )
    if root_form != "chain":
        query = query.to_json()
        if root_form == "legacy":
            query.pop("type")
    body = _send(query)
    assert body["gfql_query"]["where"] == [{"lt": {"left": "a.t", "right": "b.t"}}]


def test_chain_nested_let_without_where_still_serializes():
    body = _send(Chain([let({"filtered": n({"where": 1})})]))
    assert body["gfql_query"]["chain"][0]["bindings"]["filtered"]["filter_dict"] == {"where": 1}


def test_guard_does_not_inspect_call_parameter_values():
    from graphistry.compute.chain_remote import _reject_let_where

    payload = {"type": "Chain", "chain": [
        {"type": "Call", "function": "filter_nodes_by_dict", "params": {
            "filter_dict": {"property": {"type": "Let", "bindings": {
                "data": {"type": "Chain", "where": [{"lt": {"left": "a.x", "right": "b.x"}}]}
            }}}
        }}
    ]}
    _reject_let_where(payload)
