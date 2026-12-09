from __future__ import annotations

import importlib.util
import time
import unittest
from pathlib import Path

BIN = Path(__file__).resolve().parents[1]


def load_script(name: str, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, BIN / name)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {name}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


validator = load_script("validate-refresh-lockfiles-artifact.py", "refresh_validator")
bump = load_script("bump-spark-lock-pins.py", "spark_pin_bump")
VALID_REQUIREMENTS = (
    "pkg>=1.0",
    "pkg[extra]>=1!2.0,<3",
    "pkg==1.0.*",
    "pkg~=2.1,!=2.1.3",
    "pkg===1.0",
    "pkg",
)
PATHOLOGICAL_REQUIREMENT = "a0<!," + "<=!," * 200 + "\n"


class RequirementSpecifierRegexTests(unittest.TestCase):
    def test_validator_requirement_regex_rejects_backtracking_input_quickly(self) -> None:
        start = time.perf_counter()
        self.assertIsNone(validator.REQUIREMENT.fullmatch(PATHOLOGICAL_REQUIREMENT))
        self.assertLess(time.perf_counter() - start, 1.0)
        for value in VALID_REQUIREMENTS:
            with self.subTest(script="validator", value=value):
                self.assertIsNotNone(validator.REQUIREMENT.fullmatch(value))

    def test_spark_pin_setup_regex_rejects_backtracking_input_quickly(self) -> None:
        start = time.perf_counter()
        self.assertIsNone(bump.SETUP_REQUIREMENT.fullmatch(PATHOLOGICAL_REQUIREMENT))
        self.assertLess(time.perf_counter() - start, 1.0)
        for value in VALID_REQUIREMENTS:
            with self.subTest(script="spark-pin-bump", value=value):
                self.assertIsNotNone(bump.SETUP_REQUIREMENT.fullmatch(value))


if __name__ == "__main__":
    unittest.main()
