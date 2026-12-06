from __future__ import annotations

from typing import Any, cast

import pandas as pd
import pytest  # type: ignore[import-not-found]

import graphistry
from graphistry.Engine import Engine
from graphistry.compute.exceptions import GFQLValidationError
from graphistry.compute.gfql.call.executor import execute_call
from graphistry.compute.gfql.ir.types import ScalarType
from graphistry.compute.gfql.schema_effects import (
    SchemaEffect,
    schema_effect_for_call,
    schema_effect_for_procedure_output,
)
from graphistry.schema import EdgeType, GraphSchema, NodeType


def _bound_graph() -> Any:
    nodes = pd.DataFrame(
        [
            {"id": "a", "label__Node": True},
            {"id": "b", "label__Node": True},
            {"id": "c", "label__Node": True},
        ]
    )
    edges = pd.DataFrame(
        [
            {"src": "a", "dst": "b", "label__REL": True},
            {"src": "b", "dst": "c", "label__REL": True},
        ]
    )
    schema = GraphSchema(
        node_types=[NodeType("Node", {"id": str})],
        edge_types=[EdgeType("REL", "Node", "Node", {})],
        node_id_column="id",
        edge_source_column="src",
        edge_destination_column="dst",
    )
    return graphistry.bind(source="src", destination="dst", node="id", schema=schema).edges(edges).nodes(nodes)


def _assert_node_property_validates(g: Any, prop: str) -> None:
    report = g.gfql_validate(f"MATCH (n:Node) RETURN n.{prop} AS value")
    assert report["ok"] is True


def _assert_edge_property_validates(g: Any, prop: str) -> None:
    report = g.gfql_validate(f"MATCH (:Node)-[e:REL]->(:Node) RETURN e.{prop} AS value")
    assert report["ok"] is True


def test_schema_effect_model_is_internal_and_confidence_checked() -> None:
    assert not hasattr(graphistry, "SchemaEffect")

    effect = SchemaEffect(confidence="declared")
    assert effect.confidence == "declared"

    with pytest.raises(ValueError, match="SchemaEffect.confidence"):
        SchemaEffect(confidence="guessed")  # type: ignore[arg-type]


def test_schema_effect_for_scipy_pagerank_declares_output_property():
    effect = schema_effect_for_call("compute_scipy", {"out_col": "pr"})

    assert effect is not None
    assert effect.adds_node_properties == {"pr": ScalarType("float64")}
    assert effect.confidence == "declared"


def test_schema_effect_for_graphblas_algorithm_declares_output_property():
    effect = schema_effect_for_call(
        "compute_graphblas", {"alg": "pagerank", "out_col": "rank"}
    )

    assert effect is not None
    assert effect.adds_node_properties == {"rank": ScalarType("float64")}
    assert effect.confidence == "declared"


def test_schema_effect_for_graphblas_triangles_declares_integer_output():
    effect = schema_effect_for_call("compute_graphblas", {"alg": "triangles"})

    assert effect is not None
    assert effect.adds_node_properties == {"triangles": ScalarType("int64")}


@pytest.mark.parametrize(
    ("function", "params", "expected_column", "expected_type"),
    [
        ("compute_scipy", {"out_col": None}, "pagerank", "float64"),
        ("compute_graphblas", {"alg": "pagerank", "out_col": None}, "pagerank", "float64"),
        ("compute_graphblas", {"alg": "triangles", "out_col": None}, "triangles", "int64"),
        ("compute_pagerank", {"out_col": None}, "pagerank", "float64"),
    ],
)
def test_none_out_col_schema_effect_uses_algorithm_default(
    function: str,
    params: dict[str, Any],
    expected_column: str,
    expected_type: str,
) -> None:
    effect = schema_effect_for_call(function, params)

    assert effect is not None
    assert effect.adds_node_properties == {expected_column: ScalarType(expected_type)}


def test_pagerank_ast_call_declared_type_matches_returned_column():
    pytest.importorskip("scipy")
    from graphistry.compute.ast import call

    result = _bound_graph().gfql(
        [call("compute_pagerank", {"backend": "scipy"})], engine=Engine.PANDAS
    )

    assert result._nodes is not None
    assert result._nodes["pagerank"].dtype == "float64"
    _assert_node_property_validates(result, "pagerank")


def test_schema_effect_for_graphblas_without_algorithm_is_unknown():
    assert schema_effect_for_call("compute_graphblas", {}) is None


def test_schema_effect_for_networkit_algorithm_declares_output_property():
    effect = schema_effect_for_call(
        "compute_networkit", {"alg": "louvain", "out_col": "community"}
    )

    assert effect is not None
    assert effect.adds_node_properties == {"community": ScalarType("int64")}
    assert effect.confidence == "declared"


def test_schema_effect_for_networkit_without_algorithm_is_unknown():
    assert schema_effect_for_call("compute_networkit", {}) is None


def test_schema_effect_for_networkit_triangles_uses_integer_node_property():
    effect = schema_effect_for_call("compute_networkit", {"alg": "triangles"})

    assert effect is not None
    assert effect.adds_node_properties == {"triangles": ScalarType("int64")}


def test_schema_effect_for_dispatch_pagerank_procedure_declares_float_output():
    effect = schema_effect_for_procedure_output(
        backend="dispatch",
        algorithm="pagerank",
        row_kind="node",
        value_columns=("rank",),
    )

    assert effect is not None
    assert effect.adds_node_properties == {"rank": ScalarType("float64")}
    assert effect.confidence == "declared"


def test_execute_call_degree_updates_bound_schema_for_chain_continuation() -> None:
    g = _bound_graph()
    with pytest.raises(GFQLValidationError):
        _assert_node_property_validates(g, "degree")

    out = cast(Any, execute_call(g, "get_degrees", {}, Engine.PANDAS))

    _assert_node_property_validates(out, "degree")
    _assert_node_property_validates(out, "degree_in")
    assert out._gfql_schema.node_types[0].properties["degree"] == ScalarType("int32")
    assert "degree" not in g._gfql_schema.node_types[0].properties


def test_igraph_call_schema_survives_temporary_edge_id_cleanup() -> None:
    pytest.importorskip("igraph")
    from graphistry.compute.ast import call

    result = _bound_graph().gfql(
        [call("compute_igraph", {"alg": "pagerank"})], engine=Engine.PANDAS
    )

    assert result._nodes is not None
    assert "pagerank" in result._nodes.columns
    assert "pagerank" in result._gfql_schema.node_types[0].properties
    _assert_node_property_validates(result, "pagerank")


def test_output_column_resolver_keeps_empty_string_contracts() -> None:
    from graphistry._output_column import resolve_output_column

    assert resolve_output_column(None, "pagerank") == "pagerank"
    assert resolve_output_column("", "pagerank") == ""


def test_execute_call_cugraph_edge_write_updates_bound_schema_for_chain_continuation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    g = _bound_graph()

    def fake_compute_cugraph(self: Any, alg: str, out_col: str | None = None, **kwargs: object) -> Any:
        assert alg == "edge_betweenness_centrality"
        assert self._edges is not None
        return self.edges(
            self._edges.assign(**{out_col or "betweenness_centrality": [1.0, 2.0]}),
            self._source,
            self._destination,
        )

    monkeypatch.setattr(type(g), "compute_cugraph", fake_compute_cugraph)

    out = cast(
        Any,
        execute_call(
            g,
            "compute_cugraph",
            {"alg": "edge_betweenness_centrality", "out_col": "ebc"},
            Engine.PANDAS,
        ),
    )

    _assert_edge_property_validates(out, "ebc")
    assert out._gfql_schema.edge_types[0].properties["ebc"] == ScalarType("float64")


def test_execute_call_cugraph_hits_updates_all_bound_schema_columns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    g = _bound_graph()

    def fake_compute_cugraph(self: Any, alg: str, out_col: str | None = None, **kwargs: object) -> Any:
        assert alg == "hits"
        assert self._nodes is not None
        return self.nodes(
            self._nodes.assign(**{out_col or alg: [0.1, 0.2, 0.3], "authorities": [0.4, 0.5, 0.6]}),
            self._node,
        )

    monkeypatch.setattr(type(g), "compute_cugraph", fake_compute_cugraph)

    out = cast(Any, execute_call(g, "compute_cugraph", {"alg": "hits"}, Engine.PANDAS))

    _assert_node_property_validates(out, "hits")
    _assert_node_property_validates(out, "authorities")
    assert out._gfql_schema.node_types[0].properties["hits"] == ScalarType("float64")
    assert out._gfql_schema.node_types[0].properties["authorities"] == ScalarType("float64")


def test_cypher_degree_write_updates_bound_schema_for_next_validation() -> None:
    enriched = _bound_graph().gfql("CALL graphistry.degree.write()")

    _assert_node_property_validates(enriched, "degree")
    assert enriched._gfql_schema.node_types[0].properties["degree_in"] == ScalarType("int32")


def test_cypher_igraph_pagerank_write_updates_bound_schema_for_next_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    g = _bound_graph()

    def fake_compute_igraph(self: Any, alg: str, out_col: str | None = None, **kwargs: object) -> Any:
        assert alg == "pagerank"
        assert self._nodes is not None
        return self.nodes(
            self._nodes.assign(**{out_col or alg: [0.2, 0.3, 0.5]}),
            self._node,
        )

    monkeypatch.setattr(type(g), "compute_igraph", fake_compute_igraph)

    enriched = g.gfql("CALL graphistry.igraph.pagerank.write()")

    _assert_node_property_validates(enriched, "pagerank")
    assert enriched._gfql_schema.node_types[0].properties["pagerank"] == ScalarType("float64")


def test_cypher_cugraph_edge_write_updates_bound_schema_for_next_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    g = _bound_graph()

    def fake_compute_cugraph(self: Any, alg: str, out_col: str | None = None, **kwargs: object) -> Any:
        assert alg == "edge_betweenness_centrality"
        assert self._edges is not None
        return self.edges(
            self._edges.assign(**{out_col or alg: [1.0, 2.0]}),
            self._source,
            self._destination,
        )

    monkeypatch.setattr(type(g), "compute_cugraph", fake_compute_cugraph)

    enriched = g.gfql("CALL graphistry.cugraph.edge_betweenness_centrality.write({out_col: 'ebc'})")

    _assert_edge_property_validates(enriched, "ebc")
    assert enriched._gfql_schema.edge_types[0].properties["ebc"] == ScalarType("float64")
