"""Conformance checks for the first NetworKit spec migration slice."""

import re
from dataclasses import replace
from pathlib import Path

import pytest

from graphistry.plugins.networkit._registry import NETWORKIT_PARAM_ALLOWLISTS, NETWORKIT_REGISTRY
from graphistry.plugins.networkit._spec import (
    CONSTRAINTS,
    CONTEXT_CONSTRAINTS,
    NETWORKIT_ALGORITHM_SPECS,
    validate_spec_context,
    validate_spec_params,
)


BOUNDARY_VALUES = {
    "count-plus-one-lt-n": (1, 2),
    "finite-number": (0.0, float("inf")),
    "gce-quality": ("M", "invalid"),
    "gedwalk-bound-strategy": ("no", "invalid"),
    "gedwalk-greedy-strategy": ("lazy", "invalid"),
    "le-n": (3, 4),
    "le-n-minus-1": (2, 3),
    "map-equation-strategy": ("relaxmap", "invalid"),
    "non-empty-group": ([0], []),
    "non-empty-seed": (0, []),
    "non-negative-finite": (0.0, -0.1),
    "non-negative-int": (0, -1),
    "non-negative-int-or-none": (0, -1),
    "partition-labels-match-n": ([0, 1, 1], [0, 1]),
    "positive-finite": (1.0, 0.0),
    "positive-int": (1, 0),
    "positive-int-or-none": (1, 0),
    "range-(0,1)": (0.5, 0.0),
    "range-[-0.5,0.5]": (-0.5, -0.5001),
    "range-[0,1)": (0.0, 1.0),
    "range-[0,1]": (1.0, 1.1),
    "zero-int": (0, 1),
}


def _spec_constraint_cases():
    cases = []
    for algorithm, spec in NETWORKIT_ALGORITHM_SPECS.items():
        for name, definition in spec.params.items():
            if definition.constraint is None:
                continue
            valid, invalid = BOUNDARY_VALUES[definition.constraint]
            cases.append((algorithm, name, definition.constraint, valid, invalid))
    return cases


def _documented_default_matches(row, param_name, default):
    if isinstance(default, (int, float)) and not isinstance(default, bool):
        candidates = []
        direct = re.search(rf"``{re.escape(param_name)}=([^`]+)``", row)
        params = re.search(rf"['\"]{re.escape(param_name)}['\"]:\s*([^, }}]+)", row)
        if direct:
            candidates.append(direct.group(1))
        if params:
            candidates.append(params.group(1))
        for candidate in candidates:
            try:
                if float(candidate) == float(default):
                    return True
            except ValueError:
                pass
        return False
    default_text = re.escape(str(default))
    quoted_default = rf"['\"]?{default_text}['\"]?" if isinstance(default, str) else default_text
    direct_default = rf"``{re.escape(param_name)}={quoted_default}``"
    params_default = rf"['\"]{re.escape(param_name)}['\"]:\s*{quoted_default}"
    return re.search(direct_default, row) is not None or re.search(params_default, row) is not None


def _documented_constraint_matches(row, constraint_text):
    variants = {constraint_text}
    if "value in" in constraint_text:
        variants.add(constraint_text.replace("value in", "values in"))
    if "public node IDs" in constraint_text:
        variants.add(constraint_text.replace("public node IDs", "original public Graphistry node IDs"))
    return any(variant in row for variant in variants)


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
            if name == "estimate_betweenness" and param_name == "nSamples":
                assert (
                    "required when ``params`` is supplied and defaults to 100 "
                    "when ``params`` is omitted"
                ) in row
            if param.required:
                assert re.search(rf"``{re.escape(param_name)}``\s+\(required\)", row)
            elif name == "estimate_betweenness" and param_name == "nSamples":
                continue
            else:
                assert _documented_default_matches(row, param_name, param.default), (
                    f"{name}.{param_name} default is absent from the NetworKit options table"
                )
            if param.constraint is not None:
                constraint_text = CONSTRAINTS[param.constraint][1]
                assert _documented_constraint_matches(row, constraint_text), (
                    f"{name}.{param_name} constraint is absent from the NetworKit options table"
                )
            if param.constraint in CONTEXT_CONSTRAINTS:
                assert param.constraint_source, (
                    f"{name}.{param_name} context constraint has no source citation"
                )


def test_estimate_betweenness_n_samples_default_tracks_params_presence():
    validate_spec_params("estimate_betweenness", {"nSamples": 100}, options_supplied=False)
    with pytest.raises(ValueError, match=r"requires params\.nSamples when params is supplied"):
        validate_spec_params("estimate_betweenness", {}, options_supplied=True)


@pytest.mark.parametrize(
    ("algorithm", "parameter", "constraint", "valid", "invalid"),
    _spec_constraint_cases(),
)
def test_networkit_spec_constraint_boundaries_on_three_node_graph(
    algorithm, parameter, constraint, valid, invalid
):
    node_count = 3
    spec = NETWORKIT_ALGORITHM_SPECS[algorithm]
    params = {
        name: definition.default
        for name, definition in spec.params.items()
        if not definition.required
    }
    for name, definition in spec.params.items():
        if definition.required:
            params[name] = [0, 1, 1] if name == "partition" else [0] if name == "group" else 0
        if definition.constraint in CONTEXT_CONSTRAINTS:
            params[name] = BOUNDARY_VALUES[definition.constraint][0]

    params[parameter] = valid
    validate_spec_params(algorithm, params)
    validate_spec_context(algorithm, params, node_count)

    params[parameter] = invalid
    message = re.escape(CONSTRAINTS[constraint][1])
    with pytest.raises(ValueError, match=message):
        validate_spec_params(algorithm, params)
        validate_spec_context(algorithm, params, node_count)


def test_generic_native_dispatch_falls_back_for_unmapped_handler_family(monkeypatch):
    from graphistry.plugins.networkit import _algorithms

    spec = NETWORKIT_ALGORITHM_SPECS["louvain"]
    monkeypatch.setitem(
        _algorithms.NETWORKIT_ALGORITHM_SPECS,
        "louvain",
        replace(spec, handler_family="custom"),
    )
    assert _algorithms._run_native_spec("louvain", object(), None) is None
