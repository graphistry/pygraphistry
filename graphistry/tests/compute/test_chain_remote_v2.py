"""Tests for gfql_remote() v2: WHERE passthrough, Let support, Cypher string support."""

from __future__ import annotations

from typing import Any, Dict
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from graphistry.compute.ast import ASTLet, ASTNode, ASTEdge
from graphistry.compute.chain import Chain
from graphistry.compute.chain_remote import chain_remote_generic
from graphistry.compute.exceptions import GFQLValidationError
from graphistry.compute.gfql.same_path_types import col, compare


class _FakeProcedureCall:
    def __init__(self, procedure: str, call_params: Dict[str, Any]):
        self.procedure = procedure
        self.call_params = call_params


class _FakeBinding:
    def __init__(
        self,
        name: str,
        chain: Chain,
        procedure_call: _FakeProcedureCall | None = None,
        use_ref: str | None = None,
    ):
        self.name = name
        self.chain = chain
        self.procedure_call = procedure_call
        self.use_ref = use_ref
        self.graph_residual_filters = ()


class _FakeCompiledQuery:
    def __init__(
        self,
        chain: Chain,
        graph_bindings: list[_FakeBinding] | None = None,
        procedure_call: _FakeProcedureCall | None = None,
        use_ref: str | None = None,
    ):
        self.chain = chain
        self.graph_bindings = graph_bindings or []
        self.procedure_call = procedure_call
        self.use_ref = use_ref
        self.graph_residual_filters = ()


class _FakeCompiledUnion:
    def __init__(self):
        self.branches = ()


def _mock_plottable(dataset_id: str | None = "test-dataset-123") -> MagicMock:
    mock = MagicMock()
    mock._dataset_id = dataset_id
    mock._edges = pd.DataFrame({"s": [0], "d": [1]})
    mock._nodes = pd.DataFrame({"id": [0, 1]})
    mock._privacy = None
    mock._url_params = {}
    mock.session.api_token = "test-token"
    mock.session.certificate_validation = True
    mock.base_url_server.return_value = "https://test.graphistry.com"
    return mock


_JSON_RESPONSE = MagicMock(
    ok=True, json=lambda: {"nodes": [], "edges": []},
    headers={"content-type": "application/json"},
)


def _send(query: Any, **kwargs: Any) -> Dict[str, Any]:
    """Send query through chain_remote_generic, return the request body JSON."""
    with patch("graphistry.compute.chain_remote.requests.post") as mock_post:
        mock_post.return_value = _JSON_RESPONSE
        chain_remote_generic(_mock_plottable(), query, format="json", **kwargs)
        return mock_post.call_args.kwargs["json"]


class TestWherePassthrough:
    """P0: WHERE clauses must be included in gfql_query field."""

    def test_chain_with_where(self) -> None:
        body = _send(Chain(
            [ASTNode(filter_dict={"type": "Person"}, name="a"), ASTEdge(), ASTNode(name="b")],
            where=[compare(col("a", "owner_id"), "==", col("b", "owner_id"))],
        ))
        assert body["gfql_query"]["type"] == "Chain"
        assert len(body["gfql_query"]["where"]) > 0
        assert isinstance(body["gfql_operations"], list)

    def test_chain_without_where(self) -> None:
        body = _send(Chain([ASTNode(filter_dict={"type": "Person"})]))
        assert body["gfql_query"]["type"] == "Chain"
        assert "gfql_operations" in body

    def test_list_input(self) -> None:
        body = _send([ASTNode(filter_dict={"type": "Person"})])
        assert body["gfql_query"]["type"] == "Chain"

    def test_cypher_with_cross_step_where(self) -> None:
        """Regression: Cypher cross-step WHERE must survive compile → serialize."""
        body = _send("MATCH (a:Person)-[r]->(b:Person) WHERE a.team = b.team RETURN a.name AS name")
        assert body["gfql_query"]["type"] == "Chain"
        assert len(body["gfql_query"].get("where", [])) > 0
        assert len(body["gfql_operations"]) > 0


class TestLetSupport:
    """P1: ASTLet and Let dicts must serialize correctly."""

    def test_astlet(self) -> None:
        body = _send(ASTLet({"people": ASTNode(filter_dict={"type": "person"})}))
        assert body["gfql_query"]["type"] == "Let"
        assert "people" in body["gfql_query"]["bindings"]
        assert "gfql_operations" not in body

    def test_let_dict(self) -> None:
        body = _send({"type": "Let", "bindings": {"people": {"type": "Node", "filter_dict": {"type": "person"}}}})
        assert body["gfql_query"]["type"] == "Let"
        assert "gfql_operations" not in body

    def test_let_with_output(self) -> None:
        body = _send(
            ASTLet({"people": ASTNode(filter_dict={"type": "person"})}),
            output="people",
        )
        assert body["gfql_output"] == "people"


class TestCypherStringSupport:
    """P2: Cypher strings must compile locally and serialize."""

    def test_simple_match_return(self) -> None:
        body = _send("MATCH (n:Person) RETURN n")
        assert body["gfql_query"]["type"] == "Chain"
        assert len(body["gfql_operations"]) > 0

    def test_graph_constructor(self) -> None:
        body = _send("GRAPH { MATCH (a)-[r]->(b) WHERE a.id = 'x' }")
        assert body["gfql_query"]["type"] == "Chain"
        assert len(body["gfql_operations"]) > 0

    def test_graph_binding_with_use(self) -> None:
        body = _send("GRAPH g1 = GRAPH { MATCH (a)-[r]->(b) } USE g1 MATCH (x) RETURN x")
        assert body["gfql_query"]["type"] == "Let"
        assert "g1" in body["gfql_query"]["bindings"]
        assert "__result__" in body["gfql_query"]["bindings"]
        assert "gfql_operations" not in body

    def test_graph_constructor_with_call_write(self) -> None:
        with pytest.raises(GFQLValidationError) as exc:
            _send("GRAPH g1 = GRAPH { MATCH (a)-[r]->(b) } GRAPH { USE g1 CALL graphistry.degree.write() }")
        assert exc.value.context["field"] == "call"

    def test_standalone_call_write(self) -> None:
        with pytest.raises(GFQLValidationError) as exc:
            _send("GRAPH { CALL graphistry.degree.write() }")
        assert exc.value.context["field"] == "call"

    def test_call_params_preserved(self) -> None:
        """Parameterized procedures decline instead of sending a lossy call."""
        with pytest.raises(GFQLValidationError) as exc:
            _send(
                "GRAPH g1 = GRAPH { MATCH (a)-[r]->(b) } "
                "GRAPH { USE g1 CALL graphistry.cugraph.pagerank.write({damping: 0.85}) }"
            )
        assert exc.value.context["field"] == "call"

    def test_cypher_with_params(self) -> None:
        body = _send("MATCH (n:Person) WHERE n.score > $cutoff RETURN n.id AS id", params={"cutoff": 10})
        assert body["gfql_query"]["type"] == "Chain"
        assert len(body["gfql_operations"]) > 0

    def test_union_raises(self) -> None:
        with pytest.raises((ValueError, Exception)):
            _send("MATCH (n) RETURN n.id AS id UNION MATCH (m) RETURN m.id AS id")

    def test_structural_compiled_query_with_bindings(self) -> None:
        """Remote serialization should only depend on structural shape, not CompiledCypher classes."""
        fake_compiled = _FakeCompiledQuery(
            chain=Chain([ASTNode(name="x")]),
            graph_bindings=[
                _FakeBinding(
                    "g1",
                    Chain([ASTNode(name="a"), ASTEdge(), ASTNode(name="b")]),
                    procedure_call=_FakeProcedureCall("graphistry.degree.write", {"k": 1}),
                )
            ],
            procedure_call=_FakeProcedureCall("graphistry.layout.fa2", {"iterations": 10}),
            use_ref="g1",
        )

        with patch("graphistry.compute.chain_remote.parse_cypher", return_value=object()):
            with patch("graphistry.compute.chain_remote.compile_cypher_query", return_value=fake_compiled):
                with pytest.raises(GFQLValidationError) as exc:
                    _send("MATCH (n) RETURN n")
        assert exc.value.context["field"] == "call"

    def test_structural_union_shape_rejected(self) -> None:
        with patch("graphistry.compute.chain_remote.parse_cypher", return_value=object()):
            with patch("graphistry.compute.chain_remote.compile_cypher_query", return_value=_FakeCompiledUnion()):
                with pytest.raises(ValueError, match="UNION queries are not yet supported"):
                    _send("MATCH (n) RETURN n")

    def test_cypher_string_path_does_not_call_deprecated_compile_helper(self) -> None:
        with patch(
            "graphistry.compute.gfql.cypher.api.compile_cypher",
            side_effect=AssertionError("Deprecated helper should not be called by gfql_remote string path"),
        ):
            with pytest.raises(ValueError, match="UNION queries are not yet supported"):
                _send("MATCH (n) RETURN n AS v UNION MATCH (m) RETURN m AS v")


class TestBackwardCompat:
    """Backward compatibility: old-format dict input still works."""

    def test_legacy_dict(self) -> None:
        d = {"type": "Chain", "chain": [{"type": "Node", "filter_dict": {"type": "Person"}}]}
        body = _send(d)
        assert body["gfql_operations"] == d["chain"]
        assert body["gfql_query"] == d

    def test_empty_chain(self) -> None:
        body = _send([])
        assert "gfql_query" in body
        assert body["gfql_operations"] == []


class TestEdgeCases:
    """Edge cases and error handling."""

    def test_invalid_cypher(self) -> None:
        with pytest.raises(Exception):
            _send("hello world not cypher")

    def test_invalid_type(self) -> None:
        with pytest.raises(TypeError, match="gfql_remote"):
            _send(42)  # type: ignore

    def test_let_emits_warning(self) -> None:
        captured: list = []
        import graphistry.compute.chain_remote as _cr
        _orig = _cr.warnings.warn
        _cr.warnings.warn = lambda *a, **kw: (captured.append(a), _orig(*a, **kw))  # type: ignore
        try:
            _send(ASTLet({"people": ASTNode(filter_dict={"type": "person"})}))
        finally:
            _cr.warnings.warn = _orig  # type: ignore
        assert any("Let/DAG" in str(a[0]) for a in captured)

    def test_validate_true_rejects_before_implicit_upload(self) -> None:
        g = _mock_plottable(dataset_id=None)

        with patch("graphistry.compute.chain_remote.requests.post") as mock_post:
            with pytest.raises(Exception):
                chain_remote_generic(
                    g,
                    "MATCH (n RETURN n",
                    format="json",
                    validate=True,
                )

        g.upload.assert_not_called()
        mock_post.assert_not_called()

    def test_validate_true_uses_remote_safe_local_preflight(self) -> None:
        g = _mock_plottable()
        ok_report = {"ok": True, "query_type": "chain", "language": "gfql", "diagnostics": []}

        with patch("graphistry.compute.chain_remote.gfql_preflight_validate", return_value=ok_report) as mock_validate:
            with patch("graphistry.compute.chain_remote.requests.post") as mock_post:
                mock_post.return_value = _JSON_RESPONSE
                chain_remote_generic(
                    g,
                    [ASTNode(filter_dict={"type": "Person"})],
                    format="json",
                    validate=True,
                )

        kwargs = mock_validate.call_args.kwargs
        assert kwargs["strict"] == "warn"
        assert kwargs["schema"] is False


class TestNullTimezoneGate:
    def test_naive_datetime_wire_is_rejected_before_post(self) -> None:
        from graphistry.compute.exceptions import ErrorCode
        from graphistry.compute.predicates.is_in import IsIn

        naive_query = Chain([ASTNode(filter_dict={"ts": IsIn([pd.Timestamp("2021-06-15T08:30:00")])})])
        with patch("graphistry.compute.chain_remote.requests.post") as mock_post:
            with pytest.raises(GFQLValidationError) as exc_info:
                chain_remote_generic(_mock_plottable(), naive_query, format="json")
            mock_post.assert_not_called()
        assert exc_info.value.code == ErrorCode.E110
        assert exc_info.value.context["field"] == "timezone"

    def test_aware_datetime_wire_is_still_sent(self) -> None:
        from graphistry.compute.predicates.is_in import IsIn

        aware_query = Chain([ASTNode(filter_dict={"ts": IsIn([pd.Timestamp("2021-06-15T08:30:00Z")])})])
        with patch(
            "graphistry.compute.chain_remote.requests.post",
            return_value=_JSON_RESPONSE,
        ) as mock_post:
            chain_remote_generic(_mock_plottable(), aware_query, format="json")
        posted = mock_post.call_args.kwargs["json"]
        assert posted["gfql_operations"][0]["filter_dict"]["ts"]["options"][0]["timezone"] == "UTC"
