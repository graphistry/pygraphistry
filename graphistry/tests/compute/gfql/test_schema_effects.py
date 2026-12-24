from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
from typing import Any, cast

import pandas as pd
import pytest  # type: ignore[import-not-found]

import graphistry
from graphistry.Engine import Engine
from graphistry.compute.exceptions import GFQLValidationError
from graphistry.compute.gfql.call.executor import execute_call
from graphistry.compute.gfql.call.validation import SAFELIST_V1
from graphistry.compute.gfql.ir.types import ScalarType
from graphistry.plugins.scipy._registry import (
    scipy_node_schema_columns,
    scipy_output_column_types,
    scipy_result_kind,
)
from graphistry.compute.gfql.schema_effects import (
    SchemaEffect,
    apply_graph_schema_effect,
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


@pytest.mark.parametrize(
    "params,expected_kind",
    [
        ({"alg": None}, None),
        ({"alg": "minimum_spanning_tree"}, "graph"),
        ({"alg": "pagerank", "out_col": 1}, None),
        ({"alg": "yen"}, "edge"),
        ({"alg": "pagerank"}, "node"),
        ({"alg": "not_a_scipy_algorithm"}, None),
    ],
)
def test_scipy_call_schema_effect_branches(params, expected_kind):
    effect = schema_effect_for_call("compute_scipy", params)

    if expected_kind == "graph":
        assert effect == SchemaEffect(confidence="declared")
    elif expected_kind == "edge":
        assert effect is not None
        assert effect.adds_edge_properties == {
            "path_index": ScalarType("int64"),
            "step": ScalarType("int64"),
            "distance": ScalarType("float64"),
        }
    elif expected_kind == "node":
        assert effect is not None
        assert effect.adds_node_properties == {"pagerank": ScalarType("float64")}
    else:
        assert effect is None


@pytest.mark.parametrize(
    "algorithm,row_kind,value_columns,expected",
    [
        (None, "node", ("score",), None),
        ("minimum_spanning_tree", "graph", (), "graph"),
        ("pagerank", "node", (), None),
        ("yen", "edge", ("distance",), None),
        (
            "yen",
            "edge",
            ("path_index", "step", "distance"),
            "edge",
        ),
        ("pagerank", "node", ("score",), "node"),
        ("pagerank", "unexpected", ("score",), None),
    ],
)
def test_scipy_procedure_schema_effect_branches(algorithm, row_kind, value_columns, expected):
    effect = schema_effect_for_procedure_output(
        backend="scipy",
        algorithm=algorithm,
        row_kind=row_kind,
        value_columns=value_columns,
    )

    if expected == "graph":
        assert effect == SchemaEffect(confidence="declared")
    elif expected == "edge":
        assert effect is not None
        assert effect.adds_edge_properties == {
            "path_index": ScalarType("int64"),
            "step": ScalarType("int64"),
            "distance": ScalarType("float64"),
        }
    elif expected == "node":
        assert effect is not None
        assert effect.adds_node_properties == {"score": ScalarType("float64")}
    else:
        assert effect is None


def test_scipy_registry_schema_helpers_cover_output_kinds():
    assert scipy_result_kind("minimum_spanning_tree") == "graph_only"
    assert scipy_result_kind("yen") == "edge"
    assert scipy_result_kind("pagerank") == "node"
    assert scipy_result_kind("unknown") == "unknown"

    assert scipy_node_schema_columns({"alg": 1}) == ()
    assert scipy_node_schema_columns({"alg": "minimum_spanning_tree"}) == ()
    assert scipy_node_schema_columns({"alg": "pagerank", "out_col": 1}) == ()
    assert scipy_node_schema_columns({"alg": "pagerank", "out_col": "score"}) == (
        "score",
    )

    assert scipy_output_column_types("pagerank", "score") == {"score": "float64"}
    assert scipy_output_column_types("yen") == {
        "path_index": "int64",
        "step": "int64",
        "distance": "float64",
    }
    assert scipy_output_column_types("unknown") == {}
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
    "algorithm", ["spanning_edge_centrality", "approx_spanning_edge_centrality"]
)
def test_networkit_safelist_declares_edge_algorithm_output_on_edges(algorithm):
    schema_effects = SAFELIST_V1["compute_networkit"]["schema_effects"]
    params = {"alg": algorithm, "out_col": "edge_score"}

    assert schema_effects["adds_node_cols"](params) == []
    assert schema_effects["adds_edge_cols"](params) == ["edge_score"]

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
    try:
        version("scipy")
    except PackageNotFoundError:
        pytest.skip("SciPy PageRank tests require the scipy distribution")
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


def test_graphblas_synthetic_schema_effects_replace_stale_labels_and_types():
    graph = _bound_graph()
    scalar_effect = schema_effect_for_call("compute_graphblas", {"alg": "total_triangles"})
    assert scalar_effect is not None
    scalar_result = graph.nodes(
        pd.DataFrame({"__graph_metric__": ["graph"], "total_triangles": [1]}),
        "__graph_metric__",
    ).edges(pd.DataFrame(columns=["src", "dst"]), "src", "dst", edge=None)
    scalar_result._edge = None
    scalar = apply_graph_schema_effect(graph, scalar_result, scalar_effect)
    assert scalar._gfql_schema.node_types[0].labels == frozenset()
    assert scalar._gfql_schema.node_types[0].properties == {
        "__graph_metric__": ScalarType("string"),
        "total_triangles": ScalarType("int64"),
    }
    assert scalar._gfql_schema.edge_types == ()

    pair_effect = schema_effect_for_procedure_output(
        backend="graphblas", algorithm="jaccard", row_kind="edge", value_columns=["jaccard"]
    )
    assert pair_effect is not None
    pair_result = graph.edges(
        pd.DataFrame({"src": ["a"], "dst": ["b"], "jaccard": [0.5]}),
        "src",
        "dst",
        edge=None,
    )
    pair_result._edge = None
    pair = apply_graph_schema_effect(graph, pair_result, pair_effect)
    assert pair._gfql_schema.edge_types == ()

    graph_only_effect = schema_effect_for_procedure_output(
        backend="graphblas", algorithm="complement", row_kind="graph", value_columns=[]
    )
    assert graph_only_effect is not None
    graph_only = apply_graph_schema_effect(graph, graph, graph_only_effect)
    assert graph_only._gfql_schema.node_types[0].properties == {}
    assert graph_only._gfql_schema.node_types[0].labels == frozenset()
    assert graph_only._gfql_schema.edge_types == ()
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
    from graphistry.utils._output_column import resolve_output_column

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
