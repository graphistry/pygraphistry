"""
Comprehensive test suite for ASTCall operations in GFQL chains.

Tests various hazard types and operation combinations to ensure proper
chaining behavior for filter, enrichment, and transformation operations.

This test suite documents the behavior of pure call() chains (which work correctly)
and mixed call()/n()/e() chains (which raise GFQLValidationError per #791).
"""
import pandas as pd
import pytest
from graphistry import PyGraphistry
from graphistry.compute.ast import ASTCall, n, e_forward
from graphistry.compute.exceptions import GFQLValidationError
from graphistry.tests.gpu_lanes import requires_cudf
from graphistry.tests.test_compute import CGFull


class TestASTCallChainHazards:
    """Test suite for tricky ASTCall chain scenarios.

    Categories:
    1. Filter chains (multiple filters in sequence)
    2. Mixed filter + traversal operations
    3. Enrichment operations (add columns)
    4. Filter + enrichment combinations
    5. Edge cases (empty results, all filtered out, etc.)
    """

    @pytest.fixture
    def sample_graph(self):
        """Create test data with multiple attributes for filtering."""
        edges_df = pd.DataFrame({
            'src': ['A', 'B', 'C', 'A', 'B', 'C', 'D', 'E'],
            'dst': ['B', 'C', 'A', 'C', 'A', 'B', 'E', 'A'],
            'type': ['forward', 'forward', 'forward', 'backward', 'backward', 'backward', 'forward', 'forward'],
            'weight': [1, 2, 3, 4, 5, 6, 7, 8],
            'category': ['low', 'med', 'med', 'high', 'high', 'high', 'high', 'high']
        })

        nodes_df = pd.DataFrame({
            'id': ['A', 'B', 'C', 'D', 'E'],
            'type': ['person', 'person', 'org', 'org', 'person'],
            'score': [10, 20, 30, 40, 50]
        })

        return CGFull().edges(edges_df, 'src', 'dst').nodes(nodes_df, 'id')

    # ========================================================================
    # CATEGORY 1: Filter Chains (Core Bug from Issue #786)
    # ========================================================================

    def test_single_edge_filter(self, sample_graph):
        """Baseline: Single filter should work correctly."""
        filter_op = ASTCall('filter_edges_by_dict', {'filter_dict': {'type': 'forward'}})
        result = sample_graph.gfql([filter_op])

        # Should have 5 forward edges (weights 1,2,3,7,8)
        assert len(result._edges) == 5
        assert all(result._edges['type'] == 'forward')

    def test_two_edge_filters_sequential(self, sample_graph):
        """Core bug: Two filters should both apply."""
        from graphistry.compute.predicates.numeric import Between

        filter_by_type = ASTCall('filter_edges_by_dict', {'filter_dict': {'type': 'forward'}})
        filter_by_weight = ASTCall('filter_edges_by_dict', {
            'filter_dict': {'weight': Between(2, 6)}
        })
        result = sample_graph.gfql([filter_by_type, filter_by_weight])

        # Should have 2 edges: forward AND weight 2-6 (weights 2,3)
        assert len(result._edges) == 2
        assert all(result._edges['type'] == 'forward')
        assert all((result._edges['weight'] >= 2) & (result._edges['weight'] <= 6))

    def test_three_edge_filters_sequential(self, sample_graph):
        """Extended case: Three filters should all apply."""
        from graphistry.compute.predicates.numeric import ge

        filter1 = ASTCall('filter_edges_by_dict', {'filter_dict': {'type': 'forward'}})
        filter2 = ASTCall('filter_edges_by_dict', {'filter_dict': {'weight': ge(2)}})
        filter3 = ASTCall('filter_edges_by_dict', {'filter_dict': {'category': 'med'}})
        result = sample_graph.gfql([filter1, filter2, filter3])

        # Should have 2 edges: forward AND weight>=2 AND category=med (weights 2,3)
        assert len(result._edges) == 2
        assert all(result._edges['type'] == 'forward')
        assert set(result._edges['weight']) == {2, 3}
        assert set(result._edges['category']) == {'med'}

    def test_single_node_filter(self, sample_graph):
        """Baseline: Single node filter should work."""
        filter_op = ASTCall('filter_nodes_by_dict', {'filter_dict': {'type': 'person'}})
        result = sample_graph.gfql([filter_op])

        # Should have 3 person nodes (A, B, E)
        assert len(result._nodes) == 3
        assert all(result._nodes['type'] == 'person')

    def test_two_node_filters_sequential(self, sample_graph):
        """Node filter chaining should work like edge filters."""
        from graphistry.compute.predicates.numeric import ge

        filter1 = ASTCall('filter_nodes_by_dict', {'filter_dict': {'type': 'person'}})
        filter2 = ASTCall('filter_nodes_by_dict', {'filter_dict': {'score': ge(20)}})
        result = sample_graph.gfql([filter1, filter2])

        # Should have 2 nodes: person AND score>=20 (B, E with scores 20, 50)
        assert len(result._nodes) == 2
        assert all(result._nodes['type'] == 'person')
        assert all(result._nodes['score'] >= 20)

    def test_edge_then_node_filter(self, sample_graph):
        """Mixed filter types should both apply."""
        edge_filter = ASTCall('filter_edges_by_dict', {'filter_dict': {'type': 'forward'}})
        node_filter = ASTCall('filter_nodes_by_dict', {'filter_dict': {'type': 'person'}})
        result = sample_graph.gfql([edge_filter, node_filter])

        # Should filter edges first, then nodes
        assert len(result._edges) == 5  # All forward edges
        assert len(result._nodes) == 3  # Only person nodes

    # ========================================================================
    # CATEGORY 2: Filter + Traversal Operations
    # ========================================================================

    def test_filter_then_hop_forward(self, sample_graph):
        """Filter edges, then perform graph traversal on filtered graph."""
        filter_op = ASTCall('filter_edges_by_dict', {'filter_dict': {'type': 'forward'}})
        # After filtering to forward edges, do a simple traversal
        result = sample_graph.gfql([filter_op, n(), e_forward(), n()])

        # Traversal should only see forward edges
        # This tests if filtered graph is passed to subsequent operations
        # Expected: Only paths using forward edges
        # Actual: May use all edges if filter is ignored
        assert all(result._edges['type'] == 'forward') if len(result._edges) > 0 else True

    def test_hop_then_filter(self, sample_graph):
        """Suffix boundary pattern: [n(), e(), n(), call()] - Should succeed without error (#792)."""
        # Start at node A, hop forward, then filter - this is a valid suffix pattern
        # Note: Traversal ends with n() (node wavefront), so edges may be empty for filter
        result = sample_graph.gfql([
            n({'id': 'A'}),
            e_forward(),
            n(),
            ASTCall('filter_edges_by_dict', {'filter_dict': {'weight': {'gte': 1}}})
        ])

        # Should complete successfully - the key is no GFQLValidationError is raised
        assert result is not None
        # Edges may be empty since traversal ended with node wavefront
        assert result._edges is not None

    def test_filter_between_hops(self, sample_graph):
        """Mixed chains now raise GFQLValidationError (#791)."""
        # Filter in the middle of traversal - this is a mixed chain
        with pytest.raises(GFQLValidationError, match="Cannot mix call.*operations with n.*e.*traversals"):
            sample_graph.gfql([
                n({'id': 'A'}),
                e_forward(),
                ASTCall('filter_edges_by_dict', {'filter_dict': {'type': 'forward'}}),
                n(),
                e_forward(),
                n()
            ])

    # ========================================================================
    # CATEGORY 3: Edge Cases
    # ========================================================================

    def test_filter_to_empty_edges(self, sample_graph):
        """Filter that eliminates all edges."""
        filter_op = ASTCall('filter_edges_by_dict', {'filter_dict': {'type': 'nonexistent'}})
        result = sample_graph.gfql([filter_op])

        # Should return empty graph gracefully
        assert len(result._edges) == 0
        assert result._edges is not None  # Should be empty DataFrame, not None

    def test_filter_to_empty_then_filter_again(self, sample_graph):
        """Chain filters where first eliminates all data."""
        filter1 = ASTCall('filter_edges_by_dict', {'filter_dict': {'type': 'nonexistent'}})
        filter2 = ASTCall('filter_edges_by_dict', {'filter_dict': {'weight': {'gte': 5}}})
        result = sample_graph.gfql([filter1, filter2])

        # Should handle empty intermediate result
        assert len(result._edges) == 0

    def test_filter_to_empty_nodes(self, sample_graph):
        """Filter that eliminates all nodes."""
        filter_op = ASTCall('filter_nodes_by_dict', {'filter_dict': {'type': 'nonexistent'}})
        result = sample_graph.gfql([filter_op])

        # Should return empty nodes gracefully
        assert len(result._nodes) == 0
        assert result._nodes is not None

    # ========================================================================
    # CATEGORY 4: Complex Predicate Filters
    # ========================================================================

    def test_filter_with_numeric_predicates(self, sample_graph):
        """Filters using numeric comparison predicates."""
        from graphistry.compute.predicates.numeric import Between

        filter_op = ASTCall('filter_edges_by_dict', {
            'filter_dict': {'weight': Between(2, 6)}
        })
        result = sample_graph.gfql([filter_op])

        # Should filter to weights 2-6
        assert len(result._edges) == 5  # weights 2,3,4,5,6
        assert all((result._edges['weight'] >= 2) & (result._edges['weight'] <= 6))

    def test_chained_filters_with_predicates(self, sample_graph):
        """Chain two filters using predicates."""
        from graphistry.compute.predicates.numeric import gt, lt

        filter1 = ASTCall('filter_edges_by_dict', {'filter_dict': {'weight': gt(2)}})
        filter2 = ASTCall('filter_edges_by_dict', {'filter_dict': {'weight': lt(7)}})
        result = sample_graph.gfql([filter1, filter2])

        # Should filter to 2 < weight < 7 (weights 3,4,5,6)
        assert len(result._edges) == 4
        assert all((result._edges['weight'] > 2) & (result._edges['weight'] < 7))

    # ========================================================================
    # CATEGORY 6: Order Sensitivity Tests
    # ========================================================================

    def test_filter_order_should_not_matter(self, sample_graph):
        """Applying filters in different orders should give same result."""
        from graphistry.compute.predicates.numeric import Between

        # Order 1: type then weight
        filter1a = ASTCall('filter_edges_by_dict', {'filter_dict': {'type': 'forward'}})
        filter1b = ASTCall('filter_edges_by_dict', {'filter_dict': {'weight': Between(2, 6)}})
        result1 = sample_graph.gfql([filter1a, filter1b])

        # Order 2: weight then type
        filter2a = ASTCall('filter_edges_by_dict', {'filter_dict': {'weight': Between(2, 6)}})
        filter2b = ASTCall('filter_edges_by_dict', {'filter_dict': {'type': 'forward'}})
        result2 = sample_graph.gfql([filter2a, filter2b])

        # Results should be identical (both filters applied)
        assert len(result1._edges) == len(result2._edges)
        assert len(result1._edges) == 2  # Should be 2 edges in both cases

    # ========================================================================
    # CATEGORY 7: Performance/Optimization Tests
    # ========================================================================

    def test_redundant_filters(self, sample_graph):
        """Apply the same filter twice - second should be a no-op."""
        filter_op = ASTCall('filter_edges_by_dict', {'filter_dict': {'type': 'forward'}})
        result = sample_graph.gfql([filter_op, filter_op])

        # Should still have 5 forward edges (filter is idempotent)
        assert len(result._edges) == 5
        assert all(result._edges['type'] == 'forward')

    def test_contradictory_filters(self, sample_graph):
        """Apply contradictory filters - should result in empty."""
        filter1 = ASTCall('filter_edges_by_dict', {'filter_dict': {'type': 'forward'}})
        filter2 = ASTCall('filter_edges_by_dict', {'filter_dict': {'type': 'backward'}})
        result = sample_graph.gfql([filter1, filter2])

        # No edges can be both forward and backward
        assert len(result._edges) == 0

    # ========================================================================
    # CATEGORY 8: Mixed Operation Type Chains
    # ========================================================================

    def test_complex_mixed_chain(self, sample_graph):
        """Both boundaries pattern: [call(), call(), n(), e(), n(), call()] - Should succeed (#792)."""
        # Complex chain with boundary calls - this is a valid boundary pattern
        result = sample_graph.gfql([
            ASTCall('filter_nodes_by_dict', {'filter_dict': {'score': {'gte': 30}}}),  # C, D, E
            ASTCall('filter_edges_by_dict', {'filter_dict': {'type': 'forward'}}),     # Only forward edges
            n(),  # Get nodes
            e_forward(),  # Traverse forward
            n(),  # Get destination nodes
            ASTCall('get_degrees', {}),  # Enrich with degree info instead of filtering
        ])

        # Should complete successfully with filtered data
        assert result is not None
        # Verify enrichment was applied
        assert 'degree' in result._nodes.columns

    # ========================================================================
    # CATEGORY 9: Safelist Validation
    # ========================================================================

    @pytest.mark.parametrize("engine", ["pandas", pytest.param("cudf", marks=requires_cudf)])
    @pytest.mark.parametrize("function,column,values", [
        ("get_degrees", "degree", [1, 2, 1]),
        ("get_indegrees", "degree_in", [0, 1, 1]),
        ("get_topological_levels", "level", [0, 1, 2]),
    ])
    def test_enrichment_on_edges_only_graph_reaches_the_next_step(self, engine, function, column, values):
        """The nodes made from the edges keep their id binding, so n() can filter on the new column."""
        edges = pd.DataFrame({"s": ["a", "b"], "d": ["b", "c"]})
        g = CGFull().edges(edges, "s", "d")

        enriched = g.gfql([ASTCall(function)], engine=engine)
        assert enriched._node == "id"

        ids = ["a", "b", "c"]
        for value in set(values):
            out = g.gfql([ASTCall(function), n({column: value})], engine=engine)._nodes
            assert sorted(out["id"].to_numpy().tolist()) == [i for i, v in zip(ids, values) if v == value]

    @pytest.mark.parametrize("edge_id", [None, "eid"])
    @pytest.mark.parametrize("around", ["alone", "before", "after"])
    @pytest.mark.parametrize("function,params,settings", [
        ("encode_point_color", {"column": "score", "palette": ["blue", "red"], "as_continuous": True},
         lambda g: g._complex_encodings["node_encodings"]["default"]["pointColorEncoding"]["attribute"]),
        ("encode_point_size", {"column": "score"}, lambda g: g._point_size),
        ("ring_continuous_layout", {"ring_col": "score"},
         lambda g: (g._point_x, g._point_y, g._url_params["lockedR"],
                    g._complex_encodings["node_encodings"]["default"]["pointAxisEncoding"])),
        ("name", {"name": "my graph"}, lambda g: g._name),
    ], ids=["color", "size", "layout", "name"])
    def test_settings_of_a_call_stay_on_the_result(self, sample_graph, edge_id, around, function, params, settings):
        """A call through gfql() sets the same bindings and encodings as the method does."""
        edges = sample_graph._edges.assign(eid=range(len(sample_graph._edges)))
        g = sample_graph.edges(edges, "src", "dst", edge_id)
        step = ASTCall(function, params)
        out = g.gfql({"alone": [step], "before": [step, n()], "after": [n(), step]}[around])

        assert settings(out) == settings(getattr(g, function)(**params))
        assert out._edge == edge_id
        assert list(out._edges.columns) == list(edges.columns)

    def test_enrichment_on_edges_only_graph_then_hop(self):
        g = CGFull().edges(pd.DataFrame({"s": ["a", "b"], "d": ["b", "c"]}), "s", "d")
        out = g.gfql([ASTCall("get_degrees"), n({"degree_in": 0}), e_forward(), n()])
        assert out._nodes.set_index("id")["degree"].to_dict() == {"a": 1, "b": 2}
        assert out._edges.to_dict(orient="records") == [{"s": "a", "d": "b"}]

    def test_filter_edges_in_safelist(self):
        """Verify filter_edges_by_dict is in call safelist."""
        from graphistry.compute.gfql.call.validation import SAFELIST_V1
        assert 'filter_edges_by_dict' in SAFELIST_V1

    def test_filter_nodes_in_safelist(self):
        """Verify filter_nodes_by_dict is in call safelist."""
        from graphistry.compute.gfql.call.validation import SAFELIST_V1
        assert 'filter_nodes_by_dict' in SAFELIST_V1

    def test_invalid_call_raises_error(self, sample_graph):
        """Calling non-safelisted method should raise error."""
        invalid_op = ASTCall('not_a_real_method', {'param': 'value'})

        with pytest.raises(Exception):  # Should raise validation error
            sample_graph.gfql([invalid_op])


class TestASTCallRemoteChains:
    """Test ASTCall chains in remote execution mode.

    These tests require a running Graphistry server and are skipped
    if server is not available. They verify that the bug affects
    both local and remote execution.
    """

    @pytest.mark.skip(reason="Requires running Graphistry server")
    def test_remote_two_edge_filters(self):
        """Remote execution should have same bug as local."""
        edges_df = pd.DataFrame({
            'src': ['A', 'B', 'C'],
            'dst': ['B', 'C', 'A'],
            'type': ['forward', 'forward', 'backward'],
            'weight': [1, 2, 3]
        })

        g = CGFull().edges(edges_df, 'src', 'dst')
        uploaded = g.upload()  # Requires server

        filter1 = ASTCall('filter_edges_by_dict', {'filter_dict': {'type': 'forward'}})
        filter2 = ASTCall('filter_edges_by_dict', {'filter_dict': {'weight': {'gte': 2}}})

        result = uploaded.gfql_remote([filter1, filter2])

        # Bug should affect remote execution too
        # Expected: 1 edge (forward AND weight>=2)
        # Actual (bug): 2 edges (only first filter)
        assert len(result._edges) == 1  # Will fail with bug


# Run tests with: WITH_BUILD=0 WITH_TEST=1 ./test-cpu-local-minimal.sh graphistry/tests/compute/test_astcall_chains.py -x
