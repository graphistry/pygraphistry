"""Static conformance checks for GraphBLAS algorithm specifications."""

import re
from pathlib import Path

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
from graphistry.plugins.graphblas._validation import (
    validate_graphblas_graph_constraints,
    validate_graphblas_param_specs,
)


PARAMETER_BOUNDARIES = {
    "range-[0,1]": (0.5, 1.1),
    "positive-int": (1, 0),
    "positive-finite": (1.0, 0.0),
    "must-be-falsey": (False, True),
    "non-negative-int": (0, -1),
    "non-negative-int-or-none": (None, -1),
    "finite-number-or-none": (None, float("inf")),
    "finite-range-[0,1]": (0.5, float("nan")),
}


def _parameter_constraint_cases():
    cases = []
    for algorithm, spec in GRAPHBLAS_ALGORITHM_SPECS.items():
        for name, declaration in spec.params.items():
            constraint = (declaration.constraint or "").split(";", 1)[0].strip()
            if declaration.validation_phase is None or constraint not in PARAMETER_BOUNDARIES:
                continue
            valid, invalid = PARAMETER_BOUNDARIES[constraint]
            cases.append((algorithm, name, declaration.validation_phase, valid, invalid))
    return cases


def _generic_graph_constraint_cases():
    cases = []
    generic_constraints = {"directed-false", "directed-true", "weights-none"}
    for algorithm, spec in GRAPHBLAS_ALGORITHM_SPECS.items():
        for constraint in spec.graph_constraints:
            if constraint in generic_constraints:
                phase = (spec.graph_constraint_phases or {}).get(constraint, "post-node-ids")
                cases.append((algorithm, constraint, phase))
    return cases


def test_graphblas_specs_cover_the_complete_public_catalog():
    assert len(COMPUTE_ALGS) == 76
    assert set(COMPUTE_ALGS) == set(GRAPHBLAS_ALGORITHM_SPECS)
    assert len(set(COMPUTE_ALGS)) == len(COMPUTE_ALGS)


def test_graphblas_specs_match_documented_algorithm_options():
    docs_path = Path(__file__).parents[4] / "docs/source/api/plugins/compute/graphblas.rst"
    docs = docs_path.read_text(encoding="utf-8")
    rows = re.split(r"(?=   \* - .*\n)", docs)
    rows_by_algorithm = {}
    for row in rows:
        first = row.splitlines()[0] if row.splitlines() else ""
        if not first.startswith("   * - "):
            continue
        for name in re.findall(r"``([^`]+)``", first):
            rows_by_algorithm.setdefault(name, row)

    assert set(GRAPHBLAS_ALGORITHM_SPECS) <= set(rows_by_algorithm)
    hidden_constraints = {"unsupported", "unsupported-use-weights-argument", "derived-from-weights"}
    for algorithm, spec in GRAPHBLAS_ALGORITHM_SPECS.items():
        row = rows_by_algorithm[algorithm]
        for name, declaration in spec.params.items():
            if declaration.constraint in hidden_constraints:
                continue
            documented = f"params.{name}" in row or re.search(
                rf"``{re.escape(name)}\s*:", row
            ) is not None
            assert documented, f"{algorithm}.{name} is missing from the GraphBLAS options table"
            if declaration.required:
                required = re.search(
                    rf"required[^\n]*params\.{re.escape(name)}\b", row, re.IGNORECASE
                ) is not None
                assert required, f"{algorithm}.{name} is required by the spec but not the options table"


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
        assert tuple(value_columns[column] for column in spec.output_columns) == spec.output_types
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


@pytest.mark.parametrize(
    ("algorithm", "parameter", "phase", "valid", "invalid"),
    _parameter_constraint_cases(),
)
def test_graphblas_declared_parameter_boundaries(algorithm, parameter, phase, valid, invalid):
    spec = GRAPHBLAS_ALGORITHM_SPECS[algorithm]
    options = {
        name: 0
        for name, declaration in spec.params.items()
        if name != parameter and declaration.required and declaration.validation_phase == phase
    }
    options[parameter] = valid
    validate_graphblas_param_specs(spec, options, phase=phase)
    options[parameter] = invalid
    with pytest.raises(ValueError):
        validate_graphblas_param_specs(spec, options, phase=phase)


@pytest.mark.parametrize(("algorithm", "constraint", "phase"), _generic_graph_constraint_cases())
def test_graphblas_declared_graph_constraint_boundaries(algorithm, constraint, phase):
    spec = GRAPHBLAS_ALGORITHM_SPECS[algorithm]
    directed = False if "directed-false" in spec.graph_constraints else (
        True if "directed-true" in spec.graph_constraints else False
    )
    validate_graphblas_graph_constraints(
        spec, phase=phase, directed=directed, weights=None
    )
    if constraint == "directed-false":
        with pytest.raises(ValueError):
            validate_graphblas_graph_constraints(
                spec, phase=phase, directed=True, weights=None
            )
    elif constraint == "directed-true":
        with pytest.raises(ValueError):
            validate_graphblas_graph_constraints(
                spec, phase=phase, directed=False, weights=None
            )
    else:
        with pytest.raises(ValueError):
            validate_graphblas_graph_constraints(
                spec, phase=phase, directed=directed, weights=object()
            )


@pytest.mark.parametrize(
    ("algorithm", "options", "message"),
    [
        (
            "descendants_at_distance",
            {},
            "GraphBLAS descendants_at_distance requires params.distance >= 0.",
        ),
        (
            "descendants_at_distance",
            {"distance": "1"},
            "GraphBLAS descendants_at_distance requires params.distance >= 0.",
        ),
        (
            "descendants_at_distance",
            {"distance": -1},
            "GraphBLAS descendants_at_distance requires params.distance >= 0.",
        ),
        (
            "single_source_shortest_path_length",
            {"source": 0, "cutoff": -1},
            "GraphBLAS single_source_shortest_path_length requires params.cutoff >= 0 or None.",
        ),
        (
            "single_target_shortest_path_length",
            {"target": 0, "cutoff": -1},
            "GraphBLAS single_target_shortest_path_length requires params.cutoff >= 0 or None.",
        ),
        (
            "single_source_bellman_ford_path_length",
            {"source": 0, "cutoff": float("inf")},
            "GraphBLAS single_source_bellman_ford_path_length requires a finite numeric cutoff or None.",
        ),
        (
            "all_pairs_shortest_path_length",
            {"cutoff": -1},
            "GraphBLAS all_pairs_shortest_path_length requires params.cutoff >= 0 or None.",
        ),
    ],
)
def test_graphblas_templated_constraint_messages_remain_byte_identical(
    algorithm, options, message
):
    spec = GRAPHBLAS_ALGORITHM_SPECS[algorithm]
    with pytest.raises(ValueError) as error:
        validate_graphblas_param_specs(spec, options, phase="post-node-ids")
    assert str(error.value) == message
