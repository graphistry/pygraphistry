"""Conformance checks for the first NetworKit spec migration slice."""

import re
from pathlib import Path

from graphistry.plugins.networkit._registry import NETWORKIT_PARAM_ALLOWLISTS, NETWORKIT_REGISTRY
from graphistry.plugins.networkit._spec import NETWORKIT_ALGORITHM_SPECS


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
        for param_name in spec.params:
            assert re.search(rf"\b{re.escape(param_name)}\b", row), (
                f"{name}.{param_name} is absent from the NetworKit options table"
            )
