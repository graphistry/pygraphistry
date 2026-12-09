"""Pins for the compare-to-"1" check of bin/ci/ci_gpu_gate_audit.py: what it must catch, and what it must not."""

import importlib.util
import os
import sys

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
AUDIT_PATH = os.path.join(REPO_ROOT, "bin", "ci", "ci_gpu_gate_audit.py")


pytestmark = pytest.mark.skipif(
    not os.path.exists(AUDIT_PATH), reason="audit script is not shipped in the installed package"
)


def _load_audit() -> object:
    spec = importlib.util.spec_from_file_location("ci_gpu_gate_audit", AUDIT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


AUDIT = _load_audit() if os.path.exists(AUDIT_PATH) else None


def gate_sources(tmp_path, source: str) -> list:
    (tmp_path / "test_sample.py").write_text("import os\nimport pytest\n\n" + source, encoding="utf-8")
    gates, errors = AUDIT.collect_gates(tmp_path)  # type: ignore[attr-defined]
    assert errors == []
    return [gate.source for gate in gates]


@pytest.mark.parametrize("gate", [
    '@pytest.mark.skipif("TEST_CUDF" not in os.environ, reason="cuDF lane: set TEST_CUDF=1")\ndef test_x():\n    pass\n',
    '@pytest.mark.skipif("TEST_CUDF" not in __import__("os").environ, reason="cuDF lane: set TEST_CUDF=1")\ndef test_x():\n    pass\n',
    'def test_x():\n    if not os.environ.get("TEST_CUDF"):\n        pytest.skip("TEST_CUDF is required for GPU tests")\n',
])
def test_a_presence_or_truthiness_gate_is_flagged(tmp_path, gate):
    [source] = gate_sources(tmp_path, gate)
    assert not AUDIT.compares_flag_to_one(source)  # type: ignore[attr-defined]


@pytest.mark.parametrize("gate", [
    '@pytest.mark.skipif(os.environ.get("TEST_CUDF") != "1", reason="cudf tests need TEST_CUDF=1")\ndef test_x():\n    pass\n',
    '@pytest.mark.skipif(os.environ.get("TEST_CUDF", "0") != "1", reason="cudf tests need TEST_CUDF=1 and a GPU")\ndef test_x():\n    pass\n',
    '@pytest.mark.skipif(\n    not ("TEST_CUDF" in os.environ and os.environ["TEST_CUDF"] == "1"),\n    reason="cudf tests need TEST_CUDF=1",\n)\ndef test_x():\n    pass\n',
    "def test_x():\n    if os.environ.get('TEST_CUDF') != '1':\n        pytest.skip('cudf tests need TEST_CUDF=1')\n",
])
def test_a_gate_that_requires_one_passes(tmp_path, gate):
    [source] = gate_sources(tmp_path, gate)
    assert AUDIT.compares_flag_to_one(source)  # type: ignore[attr-defined]


def test_every_repository_gate_requires_one():
    gates, _ = AUDIT.collect_gates(AUDIT.TESTS)  # type: ignore[attr-defined]
    assert gates
    loose = [gate.where() for gate in gates if not AUDIT.compares_flag_to_one(gate.source)]  # type: ignore[attr-defined]
    assert loose == []


def test_the_repository_conftest_carries_the_central_rule():
    assert AUDIT.central_rule_present(AUDIT.CONFTEST.read_text(encoding="utf-8"))  # type: ignore[attr-defined]


@pytest.mark.parametrize("conftest", [
    "",
    'import os\nif os.environ.get("TEST_CUDF") != "1":\n    pass\n',
    'import sys\nsys.modules["cudf"] = None\n',
    'import os, sys\nif "TEST_CUDF" not in os.environ:\n    sys.modules["cudf"] = None\n',
])
def test_a_conftest_without_the_central_rule_is_flagged(conftest):
    assert not AUDIT.central_rule_present(conftest)  # type: ignore[attr-defined]
