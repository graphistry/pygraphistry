"""Focused version-boundary tests for centralized Polars compatibility gates."""

import pytest

from graphistry.compute.gfql.polars_compat import (
    categorical_approx_n_unique_supported,
    enum_absent_equality_supported,
    polars_132_distinct_aggregation,
    temporal_days_in_month_supported,
)


@pytest.mark.parametrize(
    "version,expected",
    [("1.35.0", False), ("1.35.1", False), ("1.35.2", True), ("1.44.2", True)],
)
def test_categorical_approx_n_unique_version_boundary(version, expected):
    assert categorical_approx_n_unique_supported(version) is expected


@pytest.mark.parametrize(
    "version,expected",
    [("1.31.9", False), ("1.32.0", True), ("1.44.2", True)],
)
def test_enum_absent_equality_version_boundary(version, expected):
    assert enum_absent_equality_supported(version) is expected


@pytest.mark.parametrize(
    "version,expected",
    [("1.32.1", False), ("1.32.2", False), ("1.32.3", False), ("1.33.0", True), ("1.44.2", True)],
)
def test_temporal_days_in_month_version_boundary(version, expected):
    assert temporal_days_in_month_supported(version) is expected


@pytest.mark.parametrize(
    "version,expected",
    [
        ("1.31.9", False),
        ("1.32.0", True),
        ("1.32.1", True),
        ("1.32.2", True),
        ("1.32.3", True),
        ("1.33.0", False),
    ],
)
def test_polars_132_distinct_aggregation_version_boundary(version, expected):
    assert polars_132_distinct_aggregation(version) is expected
