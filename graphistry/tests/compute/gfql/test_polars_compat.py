"""Focused version-boundary tests for centralized Polars compatibility gates."""

import pytest

from graphistry.compute.gfql.polars_compat import (
    named_collect_engines_supported,
    round_mode_supported,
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


@pytest.mark.parametrize("version, expected", [
    ("1.21.0", False), ("1.28.1", False), ("1.29.0", True), ("1.44.2", True), ("2.2.0", True), ("dev", False),
])
def test_floor_api_version_boundaries(version, expected):
    assert named_collect_engines_supported(version) is expected
    assert round_mode_supported(version) is expected


@pytest.mark.parametrize("supported", [True, False])
def test_collect_passes_engine_names_only_when_supported(monkeypatch, supported):
    pl = pytest.importorskip("polars")
    from graphistry.compute.gfql import lazy

    monkeypatch.setattr(lazy, "named_collect_engines_supported_here", lambda: supported)
    seen = []
    original = pl.LazyFrame.collect

    def spy(frame, *args, **kwargs):
        seen.append(kwargs.get("engine"))
        return original(frame, *args, **kwargs)

    monkeypatch.setattr(pl.LazyFrame, "collect", spy)
    out = lazy.collect(pl.LazyFrame({"x": [1, 2]}), engine="streaming")
    assert out["x"].to_list() == [1, 2]
    assert seen == ["streaming" if supported else None]


@pytest.mark.parametrize("supported", [True, False])
def test_round_passes_mode_only_when_supported(monkeypatch, supported):
    pl = pytest.importorskip("polars")
    import graphistry
    from graphistry.compute.gfql.lazy.engine.polars import row_pipeline

    monkeypatch.setattr(row_pipeline, "round_mode_supported_here", lambda: supported)
    modes = []
    original = pl.Expr.round

    def spy(expr, *args, **kwargs):
        modes.append(kwargs.get("mode"))
        return original(expr, *args, **kwargs)

    monkeypatch.setattr(pl.Expr, "round", spy)
    g = graphistry.nodes(pl.DataFrame({"id": [1], "x": [1.26]}), "id")
    out = g.gfql("MATCH (n) RETURN round(n.x, 1) AS r", engine="polars")
    assert out._nodes["r"].to_list() == [1.3]
    assert set(modes) == {"half_away_from_zero" if supported else None}
