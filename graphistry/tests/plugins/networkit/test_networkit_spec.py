"""Conformance checks for the first NetworKit spec migration slice."""

import re
from pathlib import Path

import pytest

from graphistry.plugins.networkit._registry import NETWORKIT_PARAM_ALLOWLISTS, NETWORKIT_REGISTRY
from graphistry.plugins.networkit._spec import (
    CONSTRAINTS,
    CONTEXT_CONSTRAINTS,
    NETWORKIT_ALGORITHM_SPECS,
    validate_spec_context,
)


def test_networkit_specs_match_runtime_metadata_and_options_docs():
    docs_path = Path(__file__).parents[4] / "docs/source/api/plugins/compute/networkit.rst"
    docs = docs_path.read_text(encoding="utf-8")
    rows = re.split(r"(?=   \* - ``[^`]+``\n)", docs)

    assert len(NETWORKIT_ALGORITHM_SPECS) == len(set(NETWORKIT_ALGORITHM_SPECS))
    for name, spec in NETWORKIT_ALGORITHM_SPECS.items():
        runtime = NETWORKIT_REGISTRY[name]
        assert spec.name == name
        assert spec.row_kind == runtime.row_kind
        assert spec.output_columns == (name,)
        assert spec.output_types == (runtime.value_type,)
        assert set(spec.params) == NETWORKIT_PARAM_ALLOWLISTS[name]
        row = next((candidate for candidate in rows if f"* - ``{name}``" in candidate), None)
        assert row is not None, f"missing {name} from the NetworKit options table"
        for param_name, param in spec.params.items():
            assert re.search(rf"\b{re.escape(param_name)}\b", row), (
                f"{name}.{param_name} is absent from the NetworKit options table"
            )
            if param.required:
                assert re.search(rf"``{re.escape(param_name)}``\s+\(required\)", row)
            else:
                default = re.escape(str(param.default))
                quoted_default = rf"['\"]?{default}['\"]?" if isinstance(param.default, str) else default
                direct_default = rf"``{re.escape(param_name)}={quoted_default}``"
                params_default = rf"['\"]{re.escape(param_name)}['\"]:\s*{quoted_default}"
                assert re.search(direct_default, row) or re.search(params_default, row), (
                    f"{name}.{param_name} default is absent from the NetworKit options table"
                )
            if param.constraint is not None:
                constraint_text = CONSTRAINTS[param.constraint][1]
                assert constraint_text in row, (
                    f"{name}.{param_name} constraint is absent from the NetworKit options table"
                )
            if param.constraint in CONTEXT_CONSTRAINTS:
                assert param.constraint_source, (
                    f"{name}.{param_name} context constraint has no source citation"
                )


@pytest.mark.parametrize(
    ("algorithm", "parameter", "valid", "invalid"),
    [
        ("approx_group_betweenness", "groupSize", 2, 3),
        ("group_degree", "k", 3, 4),
        ("group_harmonic_closeness", "k", 2, 3),
        ("group_closeness", "k", 3, 4),
        ("top_closeness", "k", 3, 4),
        ("top_harmonic_closeness", "k", 3, 4),
        ("spectral_partitioner", "count", 1, 2),
    ],
)
def test_networkit_spec_context_constraints_on_three_node_graph(
    algorithm, parameter, valid, invalid
):
    three_node_graph_node_count = 3
    validate_spec_context(algorithm, {parameter: valid}, three_node_graph_node_count)
    if algorithm == "spectral_partitioner":
        with pytest.raises(ValueError, match="count \\+ 1 less than node count"):
            validate_spec_context(algorithm, {parameter: invalid}, three_node_graph_node_count)
    else:
        with pytest.raises(ValueError):
            validate_spec_context(algorithm, {parameter: invalid}, three_node_graph_node_count)
    with pytest.raises(ValueError):
        validate_spec_context(algorithm, {parameter: 0}, three_node_graph_node_count)
