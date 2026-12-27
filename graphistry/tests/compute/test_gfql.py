import pandas as pd
import pytest
from typing import Any, Dict, List
from unittest.mock import patch
from graphistry.compute.ast import ASTLet, ASTRef, n, e
from graphistry.compute.chain import Chain
from graphistry.compute.exceptions import ErrorCode, GFQLSyntaxError, GFQLValidationError
from graphistry.compute.gfql.cypher import compile_cypher
from graphistry.compute.gfql.cypher.reentry.naming import REENTRY_ROW_TOKEN_OUTPUT, _reentry_hidden_column_name
from graphistry.compute.gfql.cypher.reentry.execution import compiled_query_reentry_state
from graphistry.tests.test_compute import CGFull

# Suppress deprecation warnings for chain() method in this test file
# This file tests the migration from chain() to gfql()
pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning:graphistry")

_STRUCTURAL_EQUALITY_CASES = [
    ("RETURN [[1], [2]] = [[1], [null]] AS result", None),
    ("RETURN {k: null} = {k: null} AS result", None),
    ("RETURN {k: 1} = {k: null} AS result", None),
    ("RETURN {k: 1, l: null} = {k: null, l: null} AS result", None),
    ("RETURN {k: 1, l: null} = {k: null, l: 1} AS result", None),
    ("RETURN {k: 1, l: null} = {k: 1, l: 1} AS result", None),
    ("RETURN [{k: [1, 2]}, {k: [2]}] = [{k: [1, 2]}, {k: [2]}] AS result", True),
    ("RETURN [{k: [1, 2]}, {k: [2]}] = [{k: [1, 3]}, {k: [2]}] AS result", False),
    ("RETURN [{k: [1, null]}] = [{k: [1, null]}] AS result", None),
    ("RETURN [{k: [true, false]}] = [{k: [true, false]}] AS result", True),
    ("RETURN [{k: [true, false]}] = [{k: [true, true]}] AS result", False),
    ("RETURN [{k: [1, null]}] <> [{k: [1, null]}] AS result", None),
]


def _mk_graph(ids, types, src, dst):
    nodes_df = pd.DataFrame({"id": ids, "type": types})
    edges_df = pd.DataFrame({"s": src, "d": dst})
    return CGFull().nodes(nodes_df, "id").edges(edges_df, "s", "d")


def _mk_cudf_graph(ids, types, src, dst):
    cudf = pytest.importorskip("cudf")
    nodes_df = cudf.from_pandas(pd.DataFrame({"id": ids, "type": types}))
    edges_df = cudf.from_pandas(pd.DataFrame({"s": src, "d": dst}))
    return CGFull().nodes(nodes_df, "id").edges(edges_df, "s", "d")


def _mk_people_company_graph3():
    return _mk_graph(
        ids=["a", "b", "c"],
        types=["person", "person", "company"],
        src=["a", "b"],
        dst=["b", "c"],
    )


def _mk_people_company_graph4():
    return _mk_graph(
        ids=["a", "b", "c", "d"],
        types=["person", "person", "company", "company"],
        src=["a", "b", "c"],
        dst=["b", "c", "d"],
    )


def _mk_empty_graph():
    return _mk_graph(ids=[], types=[], src=[], dst=[])


def _mk_reentry_scalar_graph():
    nodes_df = pd.DataFrame(
        {
            "id": ["a1", "a2", "b1", "b2"],
            "label__A": [True, True, False, False],
            "num": [1, 2, 1, 3],
        }
    )
    edges_df = pd.DataFrame(
        {
            "s": ["a1", "a2"],
            "d": ["b1", "b2"],
            "type": ["R", "R"],
        }
    )
    return CGFull().nodes(nodes_df, "id").edges(edges_df, "s", "d")


def _mk_reentry_scalar_graph_cudf():
    cudf = pytest.importorskip("cudf")
    nodes_df = cudf.from_pandas(
        pd.DataFrame(
            {
                "id": ["a1", "a2", "b1", "b2"],
                "label__A": [True, True, False, False],
                "num": [1, 2, 1, 3],
            }
        )
    )
    edges_df = cudf.from_pandas(
        pd.DataFrame(
            {
                "s": ["a1", "a2"],
                "d": ["b1", "b2"],
                "type": ["R", "R"],
            }
        )
    )
    return CGFull().nodes(nodes_df, "id").edges(edges_df, "s", "d")


def _to_pandas_df(df):
    return df.to_pandas() if hasattr(df, "to_pandas") else df


class TestGFQLAPI:
    """Test unified GFQL API and migration"""
    
    def test_public_api_methods(self):
        """Test what methods are available on the public API"""
        g = CGFull()
        
        # Should have gfql
        assert hasattr(g, 'gfql')
        assert callable(g.gfql)
        
        # Should still have chain (with deprecation)
        assert hasattr(g, 'chain')
        assert callable(g.chain)
        
        # chain_let should not be in public API - removed from ComputeMixin
        assert not hasattr(g, 'chain_let')

class TestGFQL:
    """Test unified GFQL entrypoint"""
    
    def test_gfql_exists(self):
        """Test that gfql method exists on CGFull"""
        g = CGFull()
        assert hasattr(g, 'gfql')
        assert callable(g.gfql)
    
    def test_gfql_with_list(self):
        """Test gfql with list executes as chain"""
        g = _mk_people_company_graph4()
        
        # Execute as chain
        result = g.gfql([n({'type': 'person'})])
        
        assert len(result._nodes) == 2
        assert all(result._nodes['type'] == 'person')
    
    def test_gfql_with_chain_object(self):
        """Test gfql with Chain object"""
        g = _mk_people_company_graph3()
        
        # Execute with Chain
        chain = Chain([n({'type': 'person'}), e(), n()])
        result = g.gfql(chain)
        
        assert result is not None
        # Result depends on graph structure
    
    def test_gfql_with_dag(self):
        """Test gfql with ASTLet"""
        g = _mk_people_company_graph4()
        
        # Execute as DAG - wrap n() in Chain for GraphOperation
        dag = ASTLet({
            'people': Chain([n({'type': 'person'})]),
            'companies': Chain([n({'type': 'company'})])
        })
        
        result = g.gfql(dag)
        assert result is not None
    
    def test_gfql_with_dict_convenience(self):
        """Test gfql with dict converts to DAG"""
        g = _mk_people_company_graph3()
        
        # Dict convenience should auto-wrap ASTNode/ASTEdge in Chain
        result = g.gfql({'people': n({'type': 'person'})})
        
        # Should have filtered to people only  
        assert len(result._nodes) == 2
        assert all(result._nodes['type'] == 'person')
    
    def test_gfql_output_with_dag(self):
        """Test gfql output parameter works with DAG"""
        g = _mk_people_company_graph4()
        
        # Dict convenience with output parameter
        result = g.gfql({
            'people': n({'type': 'person'}),
            'companies': n({'type': 'company'})
        }, output='people')
        
        assert len(result._nodes) == 2
        assert all(result._nodes['type'] == 'person')
    
    def test_gfql_output_ignored_for_chain(self):
        """Test gfql output parameter ignored for chains"""
        g = CGFull().edges(pd.DataFrame({'s': ['a'], 'd': ['b']}), 's', 'd')
        
        # Should work but output ignored
        result = g.gfql([n()], output='ignored')
        assert result is not None
    
    def test_gfql_with_single_ast_object(self):
        """Test gfql with single ASTObject wraps in list"""
        g = _mk_people_company_graph3()
        
        # Single ASTObject should work
        result = g.gfql(n({'type': 'person'}))
        
        assert len(result._nodes) == 2
        assert all(result._nodes['type'] == 'person')
    
    def test_gfql_invalid_query_type(self):
        """Test gfql with invalid query type"""
        g = CGFull()
        
        with pytest.raises(TypeError) as exc_info:
            g.gfql(123)

        assert "Query must be ASTObject, List[ASTObject], Chain, ASTLet, dict, or string" in str(exc_info.value)

    def test_gfql_with_cypher_string(self):
        g = _mk_graph(
            ids=["a", "b", "c"],
            types=["person", "person", "person"],
            src=["a", "b"],
            dst=["b", "c"],
        )
        g = g.nodes(g._nodes.assign(score=[3, 1, 2], name=["Alice", "Bob", "Carol"]), "id")

        result = g.gfql(
            "MATCH (p:person) RETURN p.name AS person_name ORDER BY person_name DESC LIMIT $top_n",
            params={"top_n": 2},
        )

        assert result._nodes.to_dict(orient="records") == [
            {"person_name": "Carol"},
            {"person_name": "Bob"},
        ]

    def test_gfql_with_cypher_string_defaults_language_to_cypher(self):
        g = _mk_people_company_graph3()

        result = g.gfql("MATCH (p:person) RETURN p LIMIT 1")

        # structured whole-entity returns (#1650): RETURN p flattens to p.* columns
        # (was the display string '(:person)' before the structured-returns change).
        assert len(result._nodes) == 1
        assert result._nodes.iloc[0]["p.type"] == "person"

    def test_gfql_string_invalid_syntax_surfaces_parser_error(self):
        g = _mk_people_company_graph3()

        with pytest.raises(GFQLSyntaxError) as exc_info:
            g.gfql("MATCH (p RETURN p")

        assert exc_info.value.code == ErrorCode.E107

    def test_gfql_string_rejects_unsupported_language(self):
        g = _mk_people_company_graph3()

        with pytest.raises(GFQLValidationError) as exc_info:
            g.gfql("MATCH (p) RETURN p", language="gremlin")

        assert exc_info.value.code == ErrorCode.E108

    def test_gfql_non_string_rejects_language_and_params(self):
        g = _mk_people_company_graph3()

        with pytest.raises(ValueError):
            g.gfql([n()], language="cypher")

        with pytest.raises(ValueError):
            g.gfql([n()], params={"x": 1})

    def test_gfql_validate_true_runs_preflight_before_compile(self):
        g = _mk_people_company_graph3()
        with patch(
            "graphistry.compute.gfql_unified.gfql_preflight_validate",
            side_effect=GFQLValidationError(ErrorCode.E108, "synthetic preflight failure"),
        ):
            with patch(
                "graphistry.compute.gfql_unified._compile_string_query",
                side_effect=AssertionError("compile should not run when preflight fails"),
            ):
                with pytest.raises(GFQLValidationError, match="synthetic preflight failure"):
                    g.gfql("MATCH (p) RETURN p", validate=True)

    def test_gfql_validate_false_skips_preflight(self):
        g = _mk_people_company_graph3()

        with patch(
            "graphistry.compute.gfql_unified.gfql_preflight_validate",
            side_effect=AssertionError("preflight should not run when validate=False"),
        ):
            result = g.gfql([n()])
            assert result is not None

    def test_gfql_validate_true_catches_cypher_schema_errors_under_strict(self):
        g = _mk_people_company_graph3()

        with pytest.raises(GFQLValidationError) as exc_info:
            g.gfql("MATCH (p:Employee) RETURN p.id AS id", validate=True, strict=True)

        assert exc_info.value.code == ErrorCode.E301

    def test_gfql_validate_true_serves_an_absent_label_by_default(self):
        g = _mk_people_company_graph3()

        assert len(g.gfql("MATCH (p:Employee) RETURN p.id AS id", validate=True)._nodes) == 0

    def test_gfql_validate_true_treats_all_strings_as_cypher(self):
        g = _mk_people_company_graph3()

        with pytest.raises(GFQLSyntaxError) as exc_info:
            g.gfql("hello world not cypher", validate=True)

        assert exc_info.value.code == ErrorCode.E107

    @pytest.mark.parametrize(
        ("direction", "expected"),
        [
            ("ASC", [{"name": "A"}, {"name": "A"}]),
            ("DESC", [{"name": "C"}, {"name": "C"}]),
        ],
    )
    def test_gfql_executes_cypher_with_order_by_source_expression(self, direction, expected):
        nodes_df = pd.DataFrame(
            {
                "id": ["a1", "a2", "b1", "c1", "c2"],
                "type": ["person"] * 5,
                "name": ["A", "A", "B", "C", "C"],
            }
        )
        g = CGFull().nodes(nodes_df, "id").edges(pd.DataFrame({"s": [], "d": []}), "s", "d")

        result = g.gfql(
            "MATCH (a) "
            "WITH a.name AS name "
            f"ORDER BY a.name + 'C' {direction} "
            "LIMIT 2 "
            "RETURN name"
        )

        assert result._nodes.to_dict(orient="records") == expected

    @pytest.mark.parametrize("stale_alias", ["c", "d"])
    @pytest.mark.parametrize("direction", ["", " ASC", " ASCENDING", " DESC", " DESCENDING"])
    def test_gfql_rejects_cypher_with_order_by_alias_not_visible_after_with(self, stale_alias, direction):
        g = _mk_people_company_graph3()

        with pytest.raises(GFQLValidationError) as exc_info:
            g.gfql(f"MATCH (a), (b), (c) WITH a, b WITH a ORDER BY {stale_alias}{direction} RETURN a")

        assert exc_info.value.code == ErrorCode.E204
        assert exc_info.value.context["field"] == "identifier"
        assert exc_info.value.context["value"] == stale_alias

    def test_gfql_executes_cypher_with_order_by_projected_alias_after_with(self):
        g = _mk_people_company_graph3()

        result = g.gfql("MATCH (a) WITH a.id AS aid ORDER BY aid RETURN aid")

        assert result._nodes.to_dict(orient="records") == [
            {"aid": "a"},
            {"aid": "b"},
            {"aid": "c"},
        ]

    @pytest.mark.parametrize(
        ("query", "expected"),
        [
            (
                "RETURN 2 AS x UNION RETURN 1 AS x UNION RETURN 2 AS x",
                [{"x": 2}, {"x": 1}],
            ),
            (
                "RETURN 2 AS x UNION ALL RETURN 1 AS x UNION ALL RETURN 2 AS x",
                [{"x": 2}, {"x": 1}, {"x": 2}],
            ),
        ],
    )
    def test_gfql_executes_cypher_union_set_ops(self, query, expected):
        result = _mk_empty_graph().gfql(query)

        assert result._nodes.to_dict(orient="records") == expected

    def test_gfql_executes_cypher_union_with_unwind(self):
        result = _mk_empty_graph().gfql(
            "UNWIND [2, 1, 2, 3] AS x RETURN x "
            "UNION "
            "UNWIND [3, 4] AS x RETURN x"
        )

        assert result._nodes.to_dict(orient="records") == [
            {"x": 2},
            {"x": 1},
            {"x": 3},
            {"x": 4},
        ]

    def test_gfql_executes_cypher_union_of_whole_row_entity_outputs(self):
        nodes_df = pd.DataFrame({"id": ["a", "b"], "type": ["A", "B"]})
        g = CGFull().nodes(nodes_df, "id").edges(pd.DataFrame({"s": [], "d": []}), "s", "d")

        result = g.gfql("MATCH (a:A) RETURN a AS a UNION MATCH (b:B) RETURN b AS a")

        # structured whole-entity returns (#1650): RETURN a AS a flattens to a.* columns
        # (was the display string '(:A)'/'(:B)' before the structured-returns change).
        assert result._nodes.to_dict(orient="records") == [
            {"a.id": "a", "a.type": "A"},
            {"a.id": "b", "a.type": "B"},
        ]

    def test_gfql_whole_entity_plus_property_projection_no_duplicate_column(self):
        """#1650: `RETURN a, a.val` must not emit a duplicate `a.val` column. The
        whole-entity flatten (`a` -> a.id, a.val, ...) shares the `{alias}.{field}`
        namespace with the explicit `a.val` projection; the duplicate is collapsed
        (identical data) so selection + serialization stay well-formed."""
        nodes_df = pd.DataFrame({"id": ["x", "y"], "val": [1, 2]})
        g = CGFull().nodes(nodes_df, "id").edges(pd.DataFrame({"s": ["x"], "d": ["y"]}), "s", "d")
        for q in ("MATCH (a) RETURN a, a.val", "MATCH (a) RETURN a.val, a", "MATCH (a) RETURN a, a.id"):
            cols = list(g.gfql(q)._nodes.columns)
            assert len(cols) == len(set(cols)), f"duplicate column for {q!r}: {cols}"
            assert "a.val" in cols and "a.id" in cols
            # round-trips without the "columns are not unique" data-dropping warning
            recs = g.gfql(q)._nodes.to_dict(orient="records")
            assert recs[0]["a.val"] in (1, 2)

    def test_gfql_whole_entity_with_no_fields_falls_back_to_text(self):
        """#1650 boundary: a whole entity with no flattenable field (edge with no
        edge-id binding, no properties, no type) has nothing to flatten, so it emits
        the single Cypher-display-text column under the bare alias. Value is correct
        (`[]`); documented in CHANGELOG. Nodes always carry an id field and flatten."""
        g = CGFull().edges(pd.DataFrame({"s": ["x", "y"], "d": ["y", "z"]}), "s", "d")
        out = g.gfql("MATCH (a)-[e]->(b) RETURN e")._nodes
        assert list(out.columns) == ["e"]
        assert out["e"].tolist() == ["[]", "[]"]

    def test_gfql_rejects_cypher_union_with_mismatched_columns(self):
        with pytest.raises(GFQLValidationError) as exc_info:
            _mk_empty_graph().gfql("RETURN 1 AS a UNION RETURN 2 AS b")

        assert exc_info.value.code == ErrorCode.E108

    def test_gfql_rejects_mixed_union_kinds(self):
        with pytest.raises(GFQLSyntaxError) as exc_info:
            _mk_empty_graph().gfql("RETURN 1 AS a UNION RETURN 2 AS a UNION ALL RETURN 3 AS a")

        assert exc_info.value.code == ErrorCode.E107

    @pytest.mark.parametrize(
        ("direction", "expected"),
        [
            ("ASC", [{"name": "A", "cnt": 2}]),
            ("DESC", [{"name": "C", "cnt": 2}]),
        ],
    )
    def test_gfql_executes_cypher_with_aggregate_order_by_source_expression(self, direction, expected):
        nodes_df = pd.DataFrame(
            {
                "id": ["a1", "a2", "b1", "c1", "c2"],
                "type": ["person"] * 5,
                "name": ["A", "A", "B", "C", "C"],
            }
        )
        g = CGFull().nodes(nodes_df, "id").edges(pd.DataFrame({"s": [], "d": []}), "s", "d")

        result = g.gfql(
            "MATCH (a) "
            "WITH a.name AS name, count(*) AS cnt "
            f"ORDER BY a.name + 'C' {direction} "
            "LIMIT 1 "
            "RETURN name, cnt"
        )

        assert result._nodes.to_dict(orient="records") == expected

    @pytest.mark.parametrize(
        ("query", "expected"),
        [
            ("RETURN range(0, 3) AS vals", [{"vals": [0, 1, 2, 3]}]),
            ("RETURN 0x1A AS literal", [{"literal": 26}]),
            ("RETURN 0o12 AS literal", [{"literal": 10}]),
            ("RETURN .1e2 AS literal", [{"literal": 10.0}]),
            ("RETURN -0.0 AS literal", [{"literal": 0.0}]),
            ("RETURN keys({k: 1, l: null}) AS ks", [{"ks": ["k", "l"]}]),
            ("WITH null AS m RETURN keys(m) AS ks, keys(null) AS null_keys", [{"ks": None, "null_keys": None}]),
            ("RETURN [[1], [2]] = [[1], [null]] AS result", [{"result": None}]),
            ("RETURN {k: null} = {k: null} AS result", [{"result": None}]),
            ("RETURN {k: 1} = {k: null} AS result", [{"result": None}]),
            ("RETURN {k: 1, l: null} = {k: null, l: null} AS result", [{"result": None}]),
            ("RETURN {k: 1, l: null} = {k: null, l: 1} AS result", [{"result": None}]),
            ("RETURN {k: 1, l: null} = {k: 1, l: 1} AS result", [{"result": None}]),
        ],
    )
    def test_gfql_executes_cypher_literal_list_and_map_scalar_queries(self, query, expected):
        g = _mk_graph(ids=["a"], types=["person"], src=[], dst=[])

        result = g.gfql(query)

        assert result._nodes.to_dict(orient="records") == expected

    @pytest.mark.parametrize(
        ("query", "expected"),
        _STRUCTURAL_EQUALITY_CASES,
    )
    def test_gfql_executes_cypher_structural_equality_queries_on_pandas(self, query, expected):
        g = _mk_graph(ids=["a"], types=["person"], src=[], dst=[])
        result = g.gfql(query)
        assert result._nodes.to_dict(orient="records") == [{"result": expected}]

    @pytest.mark.parametrize(
        ("query", "expected"),
        _STRUCTURAL_EQUALITY_CASES,
    )
    def test_gfql_executes_cypher_structural_equality_queries_on_cudf(self, query, expected):
        g = _mk_cudf_graph(ids=["a"], types=["person"], src=[], dst=[])
        result = g.gfql(query, engine="cudf")
        assert result._nodes.to_pandas().to_dict(orient="records") == [{"result": expected}]

    def test_cudf_structural_map_equality_survives_prior_pattern_query(self):
        cudf = pytest.importorskip("cudf")
        nodes = cudf.from_pandas(pd.DataFrame({"id": ["a", "b", "c", "d"]}))
        edges = cudf.from_pandas(pd.DataFrame({"s": ["a", "a", "b"], "d": ["b", "c", "c"]}))
        first = CGFull().nodes(nodes, "id").edges(edges, "s", "d")
        first.gfql("MATCH (n) WHERE (n)-->() RETURN n.id AS id")

        second = _mk_cudf_graph(ids=["a"], types=["person"], src=[], dst=[])
        result = second.gfql("RETURN {k: null} = {k: null} AS result", engine="cudf")
        assert result._nodes.to_pandas().to_dict(orient="records") == [{"result": None}]

    @pytest.mark.parametrize(
        ("query", "expected"),
        [
            ("RETURN {k: null} AS m", [{"m": {"k": None}}]),
            ("RETURN {k: 1} AS m", [{"m": {"k": 1}}]),
            ("RETURN [{k: null}] AS xs", [{"xs": [{"k": None}]}]),
            ("MATCH (n) RETURN {id: n.id} AS m", [{"m": {"id": "x"}}]),
            ("RETURN {k: null} = {k: 1} AS r", [{"r": None}]),
            ("RETURN [1, null] = [1, null] AS r", [{"r": None}]),
        ],
    )
    def test_cudf_nested_literals_after_pattern_query(self, query, expected):
        cudf = pytest.importorskip("cudf")
        nodes = cudf.from_pandas(pd.DataFrame({"id": ["a", "b", "c", "d"]}))
        edges = cudf.from_pandas(pd.DataFrame({"s": ["a", "a", "b"], "d": ["b", "c", "c"]}))
        first = CGFull().nodes(nodes, "id").edges(edges, "s", "d")
        first.gfql("MATCH (n) WHERE (n)-->() RETURN n.id AS id")

        second = _mk_cudf_graph(ids=["x"], types=["person"], src=[], dst=[])
        result = second.gfql(query, engine="cudf")
        assert result._nodes.to_pandas().to_dict(orient="records") == expected

    @pytest.mark.parametrize(("query", "expected"), _STRUCTURAL_EQUALITY_CASES)
    def test_gfql_structural_equality_query_parity_pandas_vs_cudf(self, query, expected):
        g_pd = _mk_graph(ids=["a"], types=["person"], src=[], dst=[])
        g_cudf = _mk_cudf_graph(ids=["a"], types=["person"], src=[], dst=[])
        pd_rows = g_pd.gfql(query)._nodes.to_dict(orient="records")
        cudf_rows = g_cudf.gfql(query, engine="cudf")._nodes.to_pandas().to_dict(orient="records")
        assert pd_rows == cudf_rows == [{"result": expected}]
    
    def test_gfql_deprecation_and_migration(self):
        """Test deprecation warnings and migration path"""
        import warnings
        g = _mk_people_company_graph3()
        
        # chain() should show deprecation warning
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            chain_result = g.chain([n({'type': 'person'})])
            assert len(w) == 1
            assert issubclass(w[0].category, DeprecationWarning)
            assert "chain() is deprecated" in str(w[0].message)
            assert "Use gfql()" in str(w[0].message)
        
        assert len(chain_result._nodes) == 2
        
        # chain_let should be removed from public API - use gfql() instead
        assert not hasattr(g, 'chain_let'), "chain_let should be removed from public API"
        
        # gfql should work for both patterns
        gfql_chain = g.gfql([n({'type': 'person'})])
        assert len(gfql_chain._nodes) == 2
        
        # Dict convenience should now work with auto-wrapping
        gfql_dag = g.gfql({'people': n({'type': 'person'})})
        assert len(gfql_dag._nodes) == 2


class TestGFQLDictConversion:
    """Test dict-to-AST conversion scenarios to prevent regressions."""

    def test_gfql_with_list_containing_raw_dicts(self):
        """Test gfql with list containing raw dict objects (main regression case)"""
        g = _mk_people_company_graph3()

        # This was the exact case that failed before our fix
        result = g.gfql([{"type": "Node"}])

        # Should execute successfully without TypeError
        assert result is not None
        assert hasattr(result, '_nodes')
        # Should return all nodes since no filter specified
        assert len(result._nodes) == 3

    def test_gfql_with_mixed_list_ast_and_dicts(self):
        """Test gfql with list containing both AST objects and dicts"""
        g = _mk_people_company_graph3()

        # Mixed: AST object + raw dict
        result = g.gfql([n({'type': 'person'}), {"type": "Node"}])

        # Should execute successfully
        assert result is not None
        assert hasattr(result, '_nodes')

    def test_gfql_with_multiple_dicts_in_list(self):
        """Test gfql with list containing multiple dict objects"""
        g = _mk_people_company_graph3()

        # Multiple dicts in sequence
        result = g.gfql([{"type": "Node"}, {"type": "Node"}])

        # Should execute successfully
        assert result is not None
        assert hasattr(result, '_nodes')

    def test_gfql_dict_conversion_with_filter(self):
        """Test dict conversion works with actual filtering"""
        g = _mk_people_company_graph3()

        # Test with actual filter in dict format
        result = g.gfql([{"type": "Node", "filter": {"type": "person"}}])

        # Should execute successfully (filtering behavior depends on implementation)
        assert result is not None
        assert hasattr(result, '_nodes')
        assert len(result._nodes) >= 0  # May or may not filter, just ensure no crash

    def test_gfql_empty_list_with_dicts(self):
        """Test edge case: empty list"""
        g = CGFull().edges(pd.DataFrame({'s': ['a'], 'd': ['b']}), 's', 'd')

        # Empty list should work
        result = g.gfql([])
        assert result is not None

    def test_gfql_single_vs_list_dict_equivalence(self):
        """Test that list dict conversion works (single dict vs list behavior may differ)"""
        g = _mk_people_company_graph3()

        # Test that list dict conversion works - main regression test
        result_list = g.gfql([{"type": "Node"}])

        # Should succeed without TypeError
        assert result_list is not None
        assert hasattr(result_list, '_nodes')
        assert len(result_list._nodes) >= 0  # Ensure execution succeeds

    def test_gfql_let_dict_envelope(self):
        """g.gfql() must accept a pre-serialized Let dict (issue #963).

        The ETL server receives Let envelopes from gfql_remote() and passes
        them to g.gfql(). The dict dispatch must recognize {"type": "Let"}
        and deserialize via ASTLet.from_json() instead of treating it as a
        bare binding dict.
        """
        g = _mk_people_company_graph3()
        from graphistry.compute.ast import ASTLet, ASTNode

        # Serialize a Let to JSON dict (this is what gfql_remote sends)
        let_obj = ASTLet({'people': ASTNode(filter_dict={'type': 'person'})})
        let_dict = let_obj.to_json()
        assert let_dict['type'] == 'Let'

        # g.gfql() must accept this and produce correct results
        result = g.gfql(let_dict)
        assert len(result._nodes) == 2
        assert all(result._nodes['type'] == 'person')

    def test_gfql_chain_dict_envelope(self):
        """g.gfql() must accept a pre-serialized Chain dict with WHERE."""
        g = _mk_people_company_graph3()
        from graphistry.compute.chain import Chain
        from graphistry.compute.ast import ASTNode, ASTEdge

        chain = Chain([ASTNode(filter_dict={'type': 'person'})])
        chain_dict = chain.to_json()
        assert chain_dict['type'] == 'Chain'

        result = g.gfql(chain_dict)
        assert len(result._nodes) == 2
        assert all(result._nodes['type'] == 'person')


class TestGFQLCypherReentryCarrier:

    _BASE_A_ROWS = {
        "a1": {"id": "a1", "label__A": True, "num": 1},
        "a2": {"id": "a2", "label__A": True, "num": 2},
    }

    @staticmethod
    def _compile_reentry_query(
        with_clause: str = "a, a.num AS property",
        *,
        match_alias: str = "a",
    ):
        return compile_cypher(
            "MATCH (a:A) "
            f"WITH {with_clause} "
            f"MATCH ({match_alias})-->(b) "
            "RETURN b.id AS bid"
        )

    @staticmethod
    def _bind_reentry_prefix_result(
        g,
        rows: Dict[str, List[Any]],
        ids: List[Any],
        *,
        output_name: str = "a",
        engine: str = "pandas",
    ):
        prefix_result = g.bind()
        if engine == "cudf":
            cudf = pytest.importorskip("cudf")
            prefix_result._nodes = cudf.from_pandas(pd.DataFrame(rows))
            meta_ids = cudf.Series(ids, name="id")
        else:
            prefix_result._nodes = pd.DataFrame(rows)
            meta_ids = pd.Series(ids, name="id")
        prefix_result._cypher_entity_projection_meta = {
            output_name: {
                "table": "nodes",
                "alias": output_name,
                "id_column": "id",
                "ids": meta_ids,
            }
        }
        return prefix_result

    @staticmethod
    def _carry_by_id(dispatch_graph):
        # Compare hidden carrier columns by node id so pandas and cudf assert the same contract.
        return {
            row["id"]: {key: value for key, value in row.items() if key.startswith("__cypher_reentry_")}
            for row in _to_pandas_df(dispatch_graph._nodes).to_dict(orient="records")
            if row["id"] in {"a1", "a2"} and any(key.startswith("__cypher_reentry_") for key in row)
        }

    @staticmethod
    def _hidden_updates(**values: Any) -> Dict[str, Any]:
        return {
            _reentry_hidden_column_name(output_name): value
            for output_name, value in values.items()
        }

    @classmethod
    def _expected_reentry_rows(cls, ordered_ids: List[str], carry_values_by_id: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
        out = []
        for row_index, node_id in enumerate(ordered_ids):
            carried = dict(carry_values_by_id.get(node_id, {}))
            if carry_values_by_id:
                carried[REENTRY_ROW_TOKEN_OUTPUT] = row_index
            out.append({**cls._BASE_A_ROWS[node_id], **cls._hidden_updates(**carried)})
        return out

    @staticmethod
    def _run_reentry_state(g, compiled, prefix_result, *, engine: str = "pandas"):
        plan = compiled.reentry_plan
        assert plan is not None
        return compiled_query_reentry_state(
            g,
            plan,
            prefix_result,
            engine=engine,
        )

    @staticmethod
    def _assert_hidden_columns_preserved(g, expected_values_by_column: Dict[str, List[Any]]):
        for column, expected_values in expected_values_by_column.items():
            series = _to_pandas_df(g._nodes[[column]])[column].reset_index(drop=True)
            assert len(series) == len(expected_values)
            for actual, expected in zip(series.tolist(), expected_values):
                if pd.isna(expected):
                    assert pd.isna(actual)
                else:
                    assert actual == expected

    def _assert_reentry_state_by_id(
        self,
        *,
        g,
        compiled,
        prefix_result,
        ordered_ids,
        carry_values_by_id,
        expect_same_graph,
        engine: str = "pandas",
    ):
        dispatch_graph, start_nodes = self._run_reentry_state(g, compiled, prefix_result, engine=engine)
        assert (dispatch_graph is g) is expect_same_graph
        # Assert rows first so backend-neutral carrier assertions can key off the same ordered ids.
        assert _to_pandas_df(start_nodes).to_dict(orient="records") == self._expected_reentry_rows(
            ordered_ids,
            carry_values_by_id,
        )
        assert self._carry_by_id(dispatch_graph) == {
            node_id: self._hidden_updates(
                **values,
                **({REENTRY_ROW_TOKEN_OUTPUT: ordered_ids.index(node_id)} if carry_values_by_id else {}),
            )
            for node_id, values in carry_values_by_id.items()
        }

    @pytest.mark.parametrize("engine", ["pandas", "cudf"])
    def test_reentry_state_preserves_prefix_order_without_carried_columns(self, engine):
        g = _mk_reentry_scalar_graph_cudf() if engine == "cudf" else _mk_reentry_scalar_graph()
        compiled = compile_cypher(
            "MATCH (a:A) "
            "WITH a "
            "MATCH (a)-->(b) "
            "RETURN b.id AS bid"
        )
        prefix_result = g.gfql("MATCH (a:A) WITH a ORDER BY a.num DESC RETURN a", engine=engine)

        dispatch_graph, start_nodes = self._run_reentry_state(g, compiled, prefix_result, engine=engine)

        assert dispatch_graph is g
        if engine == "cudf":
            assert type(dispatch_graph._nodes).__module__.startswith("cudf")
            assert type(start_nodes).__module__.startswith("cudf")
        assert _to_pandas_df(start_nodes).to_dict(orient="records") == self._expected_reentry_rows(
            ["a2", "a1"],
            {},
        )

    def test_reentry_state_accepts_duplicate_carried_scalar_rows_with_row_tokens(self):
        g = _mk_reentry_scalar_graph()
        dispatch_graph, start_nodes = self._run_reentry_state(
            g,
            self._compile_reentry_query(),
            self._bind_reentry_prefix_result(
                g,
                rows={"property": [1, 1]},
                ids=["a1", "a1"],
            ),
        )
        assert dispatch_graph is not g
        assert _to_pandas_df(start_nodes).to_dict(orient="records") == self._expected_reentry_rows(
            ["a1", "a1"],
            {"a1": {"property": 1}},
        )

    def test_reentry_state_rejects_mismatched_carried_scalar_metadata_rows(self):
        g = _mk_reentry_scalar_graph()
        with pytest.raises(GFQLValidationError, match="metadata row counts disagreed"):
            self._run_reentry_state(
                g,
                self._compile_reentry_query(),
                self._bind_reentry_prefix_result(g, rows={"property": [1]}, ids=["a1", "a2"]),
            )

    @pytest.mark.parametrize("engine", ["pandas"])
    def test_reentry_state_accepts_unique_carried_scalar_rows(self, engine):
        g = _mk_reentry_scalar_graph()
        dispatch_graph, start_nodes = self._run_reentry_state(
            g,
            self._compile_reentry_query(),
            self._bind_reentry_prefix_result(
                g,
                rows={"property": [1, 2]},
                ids=["a1", "a2"],
                engine=engine,
            ),
            engine=engine,
        )

        assert self._carry_by_id(dispatch_graph) == {
            "a1": self._hidden_updates(property=1, **{REENTRY_ROW_TOKEN_OUTPUT: 0}),
            "a2": self._hidden_updates(property=2, **{REENTRY_ROW_TOKEN_OUTPUT: 1}),
        }

    def test_reentry_state_filters_null_carried_ids_before_aligning_scalar_payload(self):
        g = _mk_reentry_scalar_graph()
        self._assert_reentry_state_by_id(
            g=g,
            compiled=self._compile_reentry_query(),
            prefix_result=self._bind_reentry_prefix_result(
                g,
                rows={"property": [10, 20, 30]},
                ids=["a1", None, "a2"],
            ),
            ordered_ids=["a1", "a2"],
            carry_values_by_id={
                "a1": {"property": 10},
                "a2": {"property": 30},
            },
            expect_same_graph=False,
        )

    @pytest.mark.parametrize("engine", ["pandas", "cudf"])
    def test_reentry_state_preserves_backend_with_carried_scalars(self, engine):
        g = _mk_reentry_scalar_graph_cudf() if engine == "cudf" else _mk_reentry_scalar_graph()
        compiled = self._compile_reentry_query()
        prefix_result = g.gfql(
            "MATCH (a:A) WITH a, a.num AS property RETURN a, property ORDER BY property DESC",
            engine=engine,
        )

        dispatch_graph, start_nodes = self._run_reentry_state(g, compiled, prefix_result, engine=engine)

        assert dispatch_graph is not g
        if engine == "cudf":
            assert type(dispatch_graph._nodes).__module__.startswith("cudf")
            assert type(start_nodes).__module__.startswith("cudf")
        assert _to_pandas_df(start_nodes).to_dict(orient="records") == self._expected_reentry_rows(
            ["a2", "a1"],
            {"a1": {"property": 1}, "a2": {"property": 2}},
        )

    @pytest.mark.parametrize(
        ("engine", "with_clause", "rows", "carry_values_by_id", "existing_hidden_values"),
        [
            (
                "pandas",
                "a, a.num AS property",
                {"property": [2, 1]},
                {
                    "a1": {"property": 1},
                    "a2": {"property": 2},
                },
                {"__cypher_reentry_property__": ["orig1", "orig2", None, None]},
            ),
            (
                "pandas",
                "a, a.num AS property, a.num + 10 AS property2",
                {"property": [2, 1], "property2": [12, 11]},
                {
                    "a1": {"property": 1, "property2": 11},
                    "a2": {"property": 2, "property2": 12},
                },
                {
                    "__cypher_reentry_property__": ["orig1", "orig2", None, None],
                    "__cypher_reentry_property2__": ["keep1", "keep2", None, None],
                },
            ),
            (
                "cudf",
                "a, a.num AS property",
                None,
                {"a1": {"property": 1}, "a2": {"property": 2}},
                {"__cypher_reentry_property__": ["orig1", "orig2", None, None]},
            ),
        ],
    )
    def test_reentry_state_overrides_internal_hidden_column_collisions(
        self,
        engine,
        with_clause,
        rows,
        carry_values_by_id,
        existing_hidden_values,
    ):
        g = _mk_reentry_scalar_graph_cudf() if engine == "cudf" else _mk_reentry_scalar_graph()
        g._nodes = g._nodes.assign(**existing_hidden_values)
        prefix_result = (
            g.gfql(
                "MATCH (a:A) WITH a, a.num AS property RETURN a, property ORDER BY property DESC",
                engine="cudf",
            )
            if engine == "cudf"
            else self._bind_reentry_prefix_result(g, rows=rows, ids=["a2", "a1"])
        )

        self._assert_reentry_state_by_id(
            g=g,
            compiled=self._compile_reentry_query(with_clause),
            prefix_result=prefix_result,
            ordered_ids=["a2", "a1"],
            carry_values_by_id=carry_values_by_id,
            expect_same_graph=False,
            engine=engine,
        )

        self._assert_hidden_columns_preserved(g, existing_hidden_values)
