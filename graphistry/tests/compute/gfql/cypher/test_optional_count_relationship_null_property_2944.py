"""count(r) after OPTIONAL MATCH counts matched relationships, null properties or not (#2944)."""
import pandas as pd
import pytest

import graphistry
from graphistry.tests.gpu_lanes import CUDF_LANE, POLARS_GPU_LANE


@pytest.fixture(params=["pandas", "cudf", "polars", "polars-gpu"])
def run(request):
    engine = request.param
    if engine in {"polars", "polars-gpu"}:
        pytest.importorskip("polars", reason=f"{engine} engine lane requires Polars")
    if engine == "cudf" and not CUDF_LANE:
        pytest.skip("cudf tests need TEST_CUDF=1")
    if engine == "polars-gpu" and not POLARS_GPU_LANE:
        pytest.skip("requires actual polars-gpu")
    # Node 3 has no outgoing edge; the 1->2 edge's only properties are null.
    nodes = pd.DataFrame({"id": [1, 2, 3]})
    edges = pd.DataFrame({
        "src": [1, 2],
        "dst": [2, 1],
        "w": [None, 5.0],
        "id": [None, 9.0],
    })
    if engine == "cudf":
        import cudf
        nodes, edges = cudf.from_pandas(nodes), cudf.from_pandas(edges)
    elif engine in {"polars", "polars-gpu"}:
        import polars as pl
        nodes, edges = pl.from_pandas(nodes), pl.from_pandas(edges)
    g = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")

    def _run(query):
        frame = g.gfql(query, engine=engine)._nodes
        if hasattr(frame, "to_pandas"):
            frame = frame.to_pandas()
        return frame.to_dict("records")

    return _run


def test_count_relationship_skips_only_unmatched_rows(run):
    query = (
        "MATCH (a) OPTIONAL MATCH (a)-[r]->(b) "
        "RETURN count(r) AS v, count(*) AS s, count(b) AS c, count(r.w) AS cw"
    )
    assert run(query) == [{"v": 2, "s": 3, "c": 2, "cw": 1}]


def test_grouped_count_relationship_with_null_property(run):
    query = (
        "MATCH (a) OPTIONAL MATCH (a)-[r]->(b) "
        "RETURN a.id AS id, count(r) AS v ORDER BY id"
    )
    assert run(query) == [
        {"id": 1, "v": 1},
        {"id": 2, "v": 1},
        {"id": 3, "v": 0},
    ]


def test_relationship_is_null_only_when_unmatched(run):
    query = (
        "MATCH (a) OPTIONAL MATCH (a)-[r]->(b) "
        "RETURN a.id AS id, r IS NULL AS missing ORDER BY id"
    )
    assert run(query) == [
        {"id": 1, "missing": False},
        {"id": 2, "missing": False},
        {"id": 3, "missing": True},
    ]


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_bare_alias_falls_back_when_no_preferred_column_present(engine):
    from graphistry.compute.gfql_unified import _synthesize_bare_alias_from_prefixed_column

    if engine == "polars":
        pl = pytest.importorskip("polars", reason="polars engine lane requires Polars")
        joined = pl.DataFrame({"r.w": [None, 5.0], "r.other": [1.0, 2.0]})
    else:
        joined = pd.DataFrame({"r.w": [None, 5.0], "r.other": [1.0, 2.0]})
    preferred = {"r": ("__gfql_edge_index_0__", "src", "dst", "r")}
    result = _synthesize_bare_alias_from_prefixed_column(joined, ["r", "q"], preferred)
    bare = result["r"].to_list() if engine == "polars" else result["r"].tolist()
    assert bare[0] is None or pd.isna(bare[0])
    assert bare[1] == 5.0
    assert "q" not in result.columns


def test_bare_alias_without_preferred_suffixes_mirrors_first_prefixed_column():
    from graphistry.compute.gfql_unified import _synthesize_bare_alias_from_prefixed_column

    joined = pd.DataFrame({"r": [7.0, None], "r.w": [None, 5.0]})
    result = _synthesize_bare_alias_from_prefixed_column(joined, ["r"])
    assert result["r"].tolist()[0] == 7.0
    assert pd.isna(result["r"].tolist()[1])


def _identity_graph(engine, *, eid_first=False, eid_bound=False, prepend=False):
    nodes = pd.DataFrame({"id": [0, 1, 2, 3] if prepend else [1, 2, 3]})
    src, dst, eid = ([0, 1, 1], [1, 2, 3], [5, 10, 20]) if prepend else ([1, 1], [2, 3], [10, 20])
    edges = (
        pd.DataFrame({"eid": eid, "src": src, "dst": dst})
        if eid_first
        else pd.DataFrame({"src": src, "dst": dst, "eid": eid})
    )
    if engine == "polars":
        pl = pytest.importorskip("polars", reason="polars engine lane requires Polars")
        nodes, edges = pl.from_pandas(nodes), pl.from_pandas(edges)
    bound = graphistry.nodes(nodes, "id")
    return bound.edges(edges, "src", "dst", edge="eid") if eid_bound else bound.edges(edges, "src", "dst")


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("eid_first,eid_bound", [(False, False), (True, False), (False, True)])
@pytest.mark.parametrize("op", ["=", "<>"])
def test_optional_relationship_comparison_compares_identity(engine, eid_first, eid_bound, op):
    # Both relationships share source node 1, so mirroring an endpoint (or a
    # presence marker) as the bare alias would make every pair equal.
    g = _identity_graph(engine, eid_first=eid_first, eid_bound=eid_bound)
    query = (
        "MATCH (a) OPTIONAL MATCH (a)-[r]->(b) OPTIONAL MATCH (a)-[s]->(c) "
        f"WITH a, r, s WHERE r {op} s RETURN a.id AS id"
    )
    frame = g.gfql(query, engine=engine)._nodes
    if hasattr(frame, "to_pandas"):
        frame = frame.to_pandas()
    assert frame.to_dict("records") == [{"id": 1}, {"id": 1}]


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("op", ["=", "<>"])
def test_optional_parallel_relationships_with_null_property_keep_distinct_identities(engine, op):
    nodes = pd.DataFrame({"id": [1, 2]})
    edges = pd.DataFrame({"src": [1, 1], "dst": [2, 2], "w": [None, None]})
    if engine == "polars":
        pl = pytest.importorskip("polars", reason="polars engine lane requires Polars")
        nodes, edges = pl.from_pandas(nodes), pl.from_pandas(edges)
    g = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    query = (
        "MATCH (a) OPTIONAL MATCH (a)-[r]->(b) OPTIONAL MATCH (a)-[s]->(c) "
        f"WITH a, r, s WHERE r {op} s RETURN a.id AS id"
    )
    frame = g.gfql(query, engine=engine)._nodes
    if hasattr(frame, "to_pandas"):
        frame = frame.to_pandas()
    assert frame.to_dict("records") == [{"id": 1}, {"id": 1}]


def test_return_optional_relationship_exposes_no_internal_join_columns():
    g = _identity_graph("pandas", prepend=True)
    frame = g.gfql(
        "MATCH (x)-[]->(a) OPTIONAL MATCH (a)-[r]->(b) RETURN r", engine="pandas"
    )._nodes
    assert not [col for col in frame.columns if "__" in col or col.endswith("_join__")]
    assert list(frame.columns) == ["r.eid"]
    records = frame.to_dict("records")
    assert [record["r.eid"] for record in records[:2]] == [10.0, 20.0]
    assert all(pd.isna(record["r.eid"]) for record in records[2:])


def test_lazy_polars_optional_count_and_prechain_denial_collects_nothing(monkeypatch):
    # Adding the relationship identity must not collect lazy input before the
    # prechain policy hook can deny the chain (row-count collects for the
    # hook's graph_stats aside, as in test_policy_polars_hooks).
    from graphistry.compute.gfql.policy import PolicyException, stats

    pl = pytest.importorskip("polars", reason="polars engine lane requires Polars")
    nodes = pl.DataFrame({"id": [1, 2, 3]}).lazy()
    edges = pl.DataFrame({"src": [1, 2], "dst": [2, 1], "w": [None, 5.0]}).lazy()
    g = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    query = "MATCH (a) OPTIONAL MATCH (a)-[r]->(b) RETURN count(r) AS v"
    assert g.gfql(query, engine="polars")._nodes.to_dicts() == [{"v": 2}]

    collects, counting = [], []
    count, collect = stats.frame_row_count, pl.LazyFrame.collect

    def count_rows(frame):
        counting.append(True)
        try:
            return count(frame)
        finally:
            counting.pop()

    def spied(self, *args, **kwargs):
        if not counting:
            collects.append("collect")
        return collect(self, *args, **kwargs)

    monkeypatch.setattr(stats, "frame_row_count", count_rows)
    monkeypatch.setattr(pl.LazyFrame, "collect", spied)

    def deny(context):
        raise PolicyException(context["phase"], "no")

    with pytest.raises(PolicyException, match="no"):
        g.gfql(query, engine="polars", policy={"prechain": deny})
    assert collects == []


def test_with_edge_identity_keeps_lazy_polars_lazy_and_is_idempotent():
    from graphistry.Engine import Engine
    from graphistry.compute.gfql_unified import _with_edge_identity

    pl = pytest.importorskip("polars", reason="polars engine lane requires Polars")
    edges = pl.DataFrame({"src": [1, 2], "dst": [2, 1]}).lazy()
    g = graphistry.edges(edges, "src", "dst")
    once = _with_edge_identity(g, engine=Engine.POLARS, identity_col="__edge_id__")
    assert isinstance(once._edges, pl.LazyFrame)
    assert once._edges.collect().to_dicts() == [
        {"src": 1, "dst": 2, "__edge_id__": 0},
        {"src": 2, "dst": 1, "__edge_id__": 1},
    ]
    twice = _with_edge_identity(once, engine=Engine.POLARS, identity_col="__edge_id__")
    assert twice is once
