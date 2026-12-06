import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
NO_ASSERT_FILES = [
    "graphistry/compute/chain.py",
    "graphistry/compute/hop.py",
    "graphistry/compute/gfql/row/pipeline.py",
    "graphistry/compute/gfql/row/ordering.py",
]


@pytest.mark.parametrize("relative", NO_ASSERT_FILES)
def test_runtime_checks_do_not_use_assert(relative):
    """`python -O` strips assert statements, so runtime checks here must raise explicitly."""
    tree = ast.parse((ROOT / relative).read_text(encoding="utf-8"))
    lines = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    assert lines == [], f"{relative}: replace assert with an explicit raise at lines {lines}"
