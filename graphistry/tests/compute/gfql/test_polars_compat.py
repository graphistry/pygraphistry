"""Focused version-boundary tests for centralized Polars compatibility gates."""

import pytest

from graphistry.compute.gfql.polars_compat import (
    literal_replace_many_broadcasts,
    named_collect_engines_supported,
    named_collect_engines_supported_here,
    round_mode_supported,
    round_mode_supported_here,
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


@pytest.mark.parametrize("version, engine_names, floor_apis", [
    ("1.21.0", False, False), ("1.24.0", False, False), ("1.25.0", True, False), ("1.28.1", True, False),
    ("1.29.0", True, True), ("1.44.2", True, True), ("2.2.0", True, True), ("dev", False, False),
])
def test_floor_api_version_boundaries(version, engine_names, floor_apis):
    assert named_collect_engines_supported(version) is engine_names
    assert round_mode_supported(version) is floor_apis
    assert literal_replace_many_broadcasts(version) is floor_apis


@pytest.mark.parametrize("supported", [True, False])
def test_collect_passes_engine_names_only_when_supported(monkeypatch, supported):
    pl = pytest.importorskip("polars")
    if supported and not named_collect_engines_supported_here():
        pytest.skip("this Polars takes no collect engine names")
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
    if supported and not round_mode_supported_here():
        pytest.skip("this Polars has no round(mode=)")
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


@pytest.mark.parametrize("native", [True, False])
@pytest.mark.parametrize("ids", [[], [1], [1, 2, 3]])
def test_tointeger_of_a_string_literal_has_one_value_per_row(monkeypatch, native, ids):
    pl = pytest.importorskip("polars")
    if native and not literal_replace_many_broadcasts(pl.__version__):
        pytest.skip("this Polars does not broadcast replace_many on a literal")
    import graphistry
    from graphistry.compute.gfql.lazy.engine.polars import row_pipeline

    monkeypatch.setattr(row_pipeline, "literal_replace_many_broadcasts_here", lambda: native)
    nodes = pl.DataFrame({"id": ids, "s": [str(i) for i in ids]}, schema={"id": pl.Int64, "s": pl.String})
    g = graphistry.nodes(nodes, "id")
    literal = g.gfql("MATCH (n) RETURN n.id AS id, toInteger('41') AS v", engine="polars")._nodes
    assert literal["v"].to_list() == [41] * len(ids)
    column = g.gfql("MATCH (n) RETURN n.id AS id, toInteger(n.s) AS v", engine="polars")._nodes
    assert column["v"].to_list() == ids
