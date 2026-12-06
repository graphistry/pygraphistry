"""Assertions for exact values with backend-specific null sentinels."""
from __future__ import annotations

from typing import Any

import pandas as pd


def assert_null_aware_equal(actual: Any, expected: Any) -> None:
    """Compare nested results exactly, accepting any pandas-recognized null sentinel for None."""
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key, expected_value in expected.items():
            assert_null_aware_equal(actual[key], expected_value)
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for actual_value, expected_value in zip(actual, expected):
            assert_null_aware_equal(actual_value, expected_value)
    elif expected is None:
        assert pd.isna(actual)
    else:
        assert actual == expected
