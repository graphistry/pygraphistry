"""_pl_nan_to_null: NaN->null correctness + the bound-frame immutability contract.

Frames handed to GFQL are immutable by contract; the clean-verdict cache is
sound under it AND is registered, so the supported after-mutation recipes
(gfql_clear_caches(), or hand a new frame) actually restore freshness -- the
pre-#1883 cache was unregistered, which turned a contract violation into an
unflushable wrong answer.
"""
import pytest

pl = pytest.importorskip("polars")

from graphistry.compute.gfql.lazy.engine.polars.nan_clean import (  # noqa: E402
    _nan_free_frame_id_cache,
    _pl_nan_to_null,
)


def test_no_float_cols_is_noop_same_object():
    df = pl.DataFrame({"a": [1, 2, 3], "s": ["x", "y", "z"]})
    assert _pl_nan_to_null(df) is df


def test_nan_present_is_cleaned_to_null():
    df = pl.DataFrame({"w": [1.0, float("nan"), 3.0]})
    out = _pl_nan_to_null(df)
    assert out.get_column("w").null_count() == 1
    assert not bool(out.get_column("w").is_nan().any())


def test_clean_float_frame_identity_stable_and_cached():
    df = pl.DataFrame({"w": [1.0, 2.0, 3.0]})
    assert _pl_nan_to_null(df) is df
    assert id(df) in _nan_free_frame_id_cache
    assert _pl_nan_to_null(df) is df  # O(1) repeat


def test_verdict_cache_is_registered_and_flushable():
    """THE F-01 FIX under the immutability contract: the cache may exist, but it
    must be visible to gfql_clear_caches so the after-mutation recipe works."""
    from graphistry.compute.gfql_unified import gfql_clear_caches

    df = pl.DataFrame({"w": [1.0, 2.0, 3.0]})
    _pl_nan_to_null(df)
    assert id(df) in _nan_free_frame_id_cache
    df.replace_column(0, pl.Series("w", [1.0, float("nan"), 3.0]))  # contract violation
    gfql_clear_caches()  # the supported recovery recipe
    out = _pl_nan_to_null(df)
    assert out.get_column("w").null_count() == 1, "clear_caches did not restore freshness"


def test_new_frame_is_never_served_by_a_dead_frames_verdict():
    import gc

    dirty = pl.DataFrame({"w": [float("nan"), 2.0]})
    cleaned = _pl_nan_to_null(dirty)
    assert id(cleaned) in _nan_free_frame_id_cache
    key = id(cleaned)
    del cleaned
    gc.collect()
    assert key not in _nan_free_frame_id_cache  # weakref.finalize evicted


def test_distinct_frames_do_not_cross_contaminate():
    clean = pl.DataFrame({"w": [1.0, 2.0]})
    _pl_nan_to_null(clean)
    dirty = pl.DataFrame({"w": [float("nan"), 2.0]})
    assert _pl_nan_to_null(dirty).get_column("w").null_count() == 1


def test_lazyframe_keeps_unconditional_rewrite():
    lf = pl.DataFrame({"w": [1.0, float("nan")]}).lazy()
    out = _pl_nan_to_null(lf)
    assert isinstance(out, pl.LazyFrame)
    assert out.collect().get_column("w").null_count() == 1


@pytest.mark.route_engaged("cypher-fast")
@pytest.mark.parametrize(
    "query,expected_seam",
    [
        ("MATCH (p {id: 1}) RETURN p.v AS v", "seeded_node_lookup"),
        ("MATCH (a {id: 0})-[:T]->(p) RETURN p.v AS v", "seeded_typed_hop"),
    ],
)
def test_polars_fast_point_lookups_coerce_nan_to_null(
    query: str, expected_seam: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import graphistry
    from graphistry.compute.gfql.index import index_trace

    nodes = pl.DataFrame({"id": [0, 1], "v": [1.0, float("nan")]})
    edges = pl.DataFrame({"s": [0], "d": [1], "type": ["T"]})
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")

    with index_trace() as trace:
        fast_res = g.gfql(query, engine="polars")._nodes
    served_seams = [dict(step).get("seam") for step in trace if dict(step).get("served")]
    assert expected_seam in served_seams, f"expected {expected_seam} in {served_seams}"
    assert isinstance(fast_res, pl.DataFrame)
    assert fast_res.rows() == [(None,)]

    monkeypatch.setenv("GFQL_ROUTES_OFF", "cypher-fast")
    general_res = g.gfql(query, engine="polars")._nodes
    assert isinstance(general_res, pl.DataFrame)
    assert fast_res.rows() == general_res.rows()


@pytest.mark.route_engaged("cypher-fast")
def test_polars_fast_point_lookups_clean_frame_takes_no_column_copy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import graphistry
    from graphistry.compute.gfql.index import index_trace

    nodes = pl.DataFrame({"id": [0, 1], "v": [1.0, 2.0]})
    edges = pl.DataFrame({"s": [0], "d": [1], "type": ["T"]})
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")

    def _forbid_fill_nan(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("fill_nan must not copy columns on a NaN-free frame")

    monkeypatch.setattr(pl.Expr, "fill_nan", _forbid_fill_nan)

    for query, expected_seam in [
        ("MATCH (p {id: 1}) RETURN p.v AS v", "seeded_node_lookup"),
        ("MATCH (a {id: 0})-[:T]->(p) RETURN p.v AS v", "seeded_typed_hop"),
    ]:
        with index_trace() as trace:
            res = g.gfql(query, engine="polars")._nodes
        served_seams = [dict(step).get("seam") for step in trace if dict(step).get("served")]
        assert expected_seam in served_seams
        assert isinstance(res, pl.DataFrame)
        assert res.rows() == [(2.0,)]
