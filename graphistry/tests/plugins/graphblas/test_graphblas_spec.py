"""Static conformance checks for GraphBLAS algorithm specifications."""

import pytest

from graphistry.plugins.graphblas._registry import (
    ALGORITHM_COLUMNS,
    ALGORITHM_OUTPUT_TYPES,
    COMPUTE_ALGS,
    GRAPHBLAS_ALGORITHM_SPECS,
    algorithm_column_types,
    algorithm_output_columns,
    algorithm_result_kind,
    algorithm_schema_columns,
)


def test_graphblas_specs_cover_the_complete_public_catalog():
    assert len(COMPUTE_ALGS) == 76
    assert set(COMPUTE_ALGS) == set(GRAPHBLAS_ALGORITHM_SPECS)
    assert len(set(COMPUTE_ALGS)) == len(COMPUTE_ALGS)


@pytest.mark.parametrize("algorithm", COMPUTE_ALGS)
def test_graphblas_specs_match_registry_output_contract(algorithm):
    spec = GRAPHBLAS_ALGORITHM_SPECS[algorithm]
    assert ALGORITHM_COLUMNS[algorithm] == (spec.output_columns[0] if len(spec.output_columns) == 1 else "")
    assert algorithm_result_kind(algorithm) in {"node", "edge", "graph_only"}
    assert len(spec.output_columns) == len(spec.output_types)
    assert algorithm_output_columns(algorithm) == spec.output_columns

    if spec.output_types:
        expected_type = "float64" if spec.handler_family == "node_multi" else (
            "multi" if spec.handler_family == "edge_multi" else spec.output_types[0]
        )
        assert ALGORITHM_OUTPUT_TYPES[algorithm] == expected_type
        value_columns = algorithm_column_types(algorithm)
        assert tuple(value_columns.values()) == spec.output_types
    else:
        assert algorithm_schema_columns(algorithm) == ((), ())


@pytest.mark.parametrize(
    ("algorithm", "parameter", "default", "constraint"),
    [
        ("pagerank", "damping", 0.85, "range-[0,1]"),
        ("pagerank", "max_iter", 100, "positive-int"),
        ("betweenness_centrality", "endpoints", False, "must-be-falsey"),
        ("descendants_at_distance", "distance", None, "non-negative-int"),
        ("google_matrix", "alpha", 0.85, "finite-range-[0,1]"),
        ("k_truss", "k", None, "int-at-least-2"),
    ],
)
def test_graphblas_specs_record_adapter_parameter_contracts(algorithm, parameter, default, constraint):
    spec = GRAPHBLAS_ALGORITHM_SPECS[algorithm].params[parameter]
    assert spec.default == default
    assert spec.constraint == constraint


@pytest.mark.parametrize(
    ("algorithm", "constraint"),
    [
        ("triangles", "directed-false"),
        ("triangles", "weights-none"),
        ("betweenness_centrality", "weights-positive-finite"),
        ("jaccard", "candidate-pairs-valid-and-at-most-1000000"),
        ("google_matrix", "output-pairs-at-most-1000000"),
        ("adjacency_matrix", "output-pairs-at-most-1000000"),
        ("k_truss", "k-integer-at-least-2"),
        ("inter_community_edges", "partition-disjoint-known-nodes-covers-graph"),
    ],
)
def test_graphblas_specs_record_graph_level_constraints(algorithm, constraint):
    assert constraint in GRAPHBLAS_ALGORITHM_SPECS[algorithm].graph_constraints
