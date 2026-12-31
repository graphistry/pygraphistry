"""Fast paths are contracted "same answer, faster", so a DEAD one is invisible:
the query still returns the right result via the fallback and every value test
passes. These assert ENGAGEMENT -- that the path actually fired -- which is the
assertion a value test structurally cannot make.
"""
from graphistry.tests.gpu_lanes import CUDF_LANE, POLARS_GPU_LANE
import os
import random

import pandas as pd
import pytest

from graphistry.tests.compute.gfql.engagement import (
    assert_fast_path, fast_path_decisions,
)

import graphistry

Q_TWO_HOP = ("MATCH (a {kind:'P'})-[{rel:'F'}]->(b {kind:'P'})"
             "-[{rel:'F'}]->(c {kind:'P'}) RETURN count(*) AS n")
Q_GROUPED = ("MATCH (p {kind:'P'})-[{rel:'L'}]->(c {kind:'C'}) "
             "RETURN c.city AS city, count(*) AS n ORDER BY city ASC")
Q_PLAIN = "MATCH (a)-[]->(b) RETURN a.id AS x ORDER BY x ASC"


def _graph(engine: str = "pandas"):
    nodes = pd.DataFrame({"id": list(range(6)), "kind": ["P"] * 3 + ["C"] * 3,
                          "city": ["LA", "NY", "SF"] * 2})
    edges = pd.DataFrame({"s": [0, 1, 2, 0, 0], "d": [1, 2, 0, 3, 4],
                          "rel": ["F", "F", "F", "L", "L"]})
    if engine == "polars":
        pl = pytest.importorskip("polars")
        nodes, edges = pl.from_pandas(nodes), pl.from_pandas(edges)
    elif engine == "cudf":
        cudf = pytest.importorskip("cudf")
        nodes, edges = cudf.from_pandas(nodes), cudf.from_pandas(edges)
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


ENGINES = ["pandas", "polars", "cudf"]


@pytest.mark.route_engaged("cypher-fast")
@pytest.mark.parametrize("engine", ENGINES)
def test_two_hop_count_fast_path_engages(engine: str) -> None:
    """Engagement is per-ENGINE: a path that serves on pandas can silently decline
    on polars or cuDF and no value test would notice, because both answer."""
    assert_fast_path(_graph(engine), Q_TWO_HOP, "two_hop_count",
                     served=True, engine=engine)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.route_engaged("cypher-fast")
def test_grouped_aggregate_fast_path_engages(engine: str) -> None:
    assert_fast_path(_graph(engine), Q_GROUPED, "single_hop_grouped_aggregate",
                     served=True, engine=engine)


_requires_test_cudf = pytest.mark.skipif(
    not CUDF_LANE, reason="cudf tests need TEST_CUDF=1 and a GPU")
GPU_GATED_ENGINES = ["pandas", "polars", pytest.param("cudf", marks=_requires_test_cudf)]

# 1 A x 10, 2 B y 20, 3 B x 30, 4 null y 40, 5 C x 50; edges 1->2, 1->3, 1->4, 2->3, 3->4, 5->1
GROUPED_BY_PROPERTY = [
    ("seeded", "MATCH (a {id:1})-[:R]->(b) RETURN b.COL AS key, count(a) AS c ORDER BY key",
     [{"key": "B", "c": 2}, {"key": None, "c": 1}]),
    ("key_named_after_column", "MATCH (a)-[:R]->(b) RETURN b.COL AS COL, count(*) AS c ORDER BY COL",
     [{"COL": "A", "c": 1}, {"COL": "B", "c": 3}, {"COL": None, "c": 2}]),
    ("null_group_and_sum", "MATCH (a)-[:R]->(b) RETURN b.COL AS key, count(b) AS c, sum(b.w) AS s ORDER BY key",
     [{"key": "A", "c": 1, "s": 10}, {"key": "B", "c": 3, "s": 80}, {"key": None, "c": 2, "s": 80}]),
]


def _rows(df) -> list:
    df = df.to_pandas() if hasattr(df, "to_pandas") else df
    rows = [{k: (None if pd.isna(v) else v) for k, v in r.items()} for r in df.to_dict("records")]
    return sorted(rows, key=lambda r: str(r))


def _graph_with_property(engine: str, col: str):
    nodes = pd.DataFrame({"id": [1, 2, 3, 4, 5], col: ["A", "B", "B", None, "C"],
                          "kind": ["x", "y", "x", "y", "x"], "w": [10, 20, 30, 40, 50]})
    edges = pd.DataFrame({"s": [1, 1, 1, 2, 3, 5], "d": [2, 3, 4, 3, 4, 1], "type": ["R"] * 6})
    if engine == "polars":
        pl = pytest.importorskip("polars")
        nodes, edges = pl.from_pandas(nodes), pl.from_pandas(edges)
    elif engine == "cudf":
        cudf = pytest.importorskip("cudf")
        nodes, edges = cudf.from_pandas(nodes), cudf.from_pandas(edges)
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


@pytest.mark.route_engaged("cypher-fast")
@pytest.mark.parametrize("engine", GPU_GATED_ENGINES)
@pytest.mark.parametrize("col", ["title", "name"])
@pytest.mark.parametrize("_case,query,expected", GROUPED_BY_PROPERTY, ids=[c[0] for c in GROUPED_BY_PROPERTY])
def test_grouped_aggregate_fast_path_serves_a_property_named_name(engine, col, _case, query, expected) -> None:
    """A node property named ``name`` crashed this path on cuDF (#1946); ``title`` is the control."""
    g = _graph_with_property(engine, col)
    assert_fast_path(g, query.replace("COL", col), "single_hop_grouped_aggregate", served=True, engine=engine)


@pytest.mark.parametrize("engine", GPU_GATED_ENGINES)
@pytest.mark.parametrize("col", ["title", "name"])
@pytest.mark.parametrize("_case,query,expected", GROUPED_BY_PROPERTY, ids=[c[0] for c in GROUPED_BY_PROPERTY])
def test_grouped_aggregate_by_a_property_named_name_matches_the_oracle(engine, col, _case, query, expected) -> None:
    g = _graph_with_property(engine, col)
    want = [{(col if k == "COL" else k): v for k, v in row.items()} for row in expected]
    assert _rows(g.gfql(query.replace("COL", col), engine=engine)._nodes) == sorted(want, key=lambda r: str(r))


Q_BY_SOURCE_KIND = "MATCH (a)-[]->(b) RETURN a.kind AS k, count(*) AS c ORDER BY k"


def _graph_with_edge_source_named_name(engine: str):
    nodes = pd.DataFrame({"id": [1, 2, 3, 4, 5], "kind": ["x", "y", "x", "y", "x"]})
    edges = pd.DataFrame({"name": [1, 1, 1, 2, 3, 5], "d": [2, 3, 4, 3, 4, 1]})
    if engine == "polars":
        pl = pytest.importorskip("polars")
        nodes, edges = pl.from_pandas(nodes), pl.from_pandas(edges)
    elif engine == "cudf":
        cudf = pytest.importorskip("cudf")
        nodes, edges = cudf.from_pandas(nodes), cudf.from_pandas(edges)
    return graphistry.nodes(nodes, "id").edges(edges, "name", "d")


@pytest.mark.route_engaged("cypher-fast")
@pytest.mark.parametrize("engine", GPU_GATED_ENGINES)
def test_grouped_aggregate_fast_path_serves_an_edge_source_column_named_name(engine) -> None:
    assert_fast_path(_graph_with_edge_source_named_name(engine), Q_BY_SOURCE_KIND,
                     "single_hop_grouped_aggregate", served=True, engine=engine)


@pytest.mark.parametrize("engine", GPU_GATED_ENGINES)
def test_grouped_aggregate_with_an_edge_source_column_named_name_matches_the_oracle(engine) -> None:
    g = _graph_with_edge_source_named_name(engine)
    assert _rows(g.gfql(Q_BY_SOURCE_KIND, engine=engine)._nodes) == [{"k": "x", "c": 5}, {"k": "y", "c": 1}]


@pytest.mark.parametrize("engine", ENGINES)
def test_grouped_aggregate_fast_path_declines_output_name_colliding_with_edge_endpoint(engine: str) -> None:
    """An output name equal to an edge endpoint column ('s') is a collision BOTH lanes get
    wrong: the eager pandas merges suffix it and the groupby raises a bare KeyError, and the
    fused polars lane silently returned the edge src id instead of c.city. The decline is
    asserted on every engine because a per-lane guard is what let polars answer wrong."""
    g = _graph(engine)
    q = "MATCH (p {kind:'P'})-[{rel:'L'}]->(c {kind:'C'}) RETURN c.city AS s, count(*) AS n"
    assert_fast_path(g, q, "single_hop_grouped_aggregate", served=False, engine=engine)
    out = g.gfql(q, engine=engine)._nodes
    if hasattr(out, "to_pandas"):
        out = out.to_pandas()
    assert sorted(out["s"].tolist()) == ["LA", "NY"]


@pytest.mark.route_engaged("bindings-skip-traversal")
@pytest.mark.route_engaged("cypher-fast")
@pytest.mark.parametrize("engine", ENGINES)
def test_a_shape_neither_path_serves_declines_both(engine: str) -> None:
    """The negative side: EVERY path consulted, all decline, answer still correct.

    Asserted as an exact dict rather than a subset so that instrumenting a new
    fast path forces this control to be revisited -- a negative control that
    silently ignores a new path stops being a control."""
    g = _graph(engine)
    seen = fast_path_decisions(g, Q_PLAIN, engine=engine)
    # The general pipeline's own boundary skips the traversal its bindings rows never read.
    expected = {"single_hop_grouped_aggregate": False, "two_hop_count": False,
                "seeded_typed_hop": False, "seeded_node_lookup": False,
                    "single_node_grouped_aggregate": False,
                    "rows_bindings_skip_traversal": True}
    if engine == "polars":
        expected.update({
            "seeded_lazy_two_hop": False,
            "lazy_hop_rows": False,
            "seeded_lazy_converging": False,
            "binding_order_insensitive": False,
            "row_finish_aggregate_fused": False,
        })
    assert seen == expected


@pytest.mark.parametrize("engine", ENGINES)
def test_a_shape_neither_path_serves_keeps_bag_multiplicity(engine: str) -> None:
    g = _graph(engine)
    # openCypher bag semantics (#1899): one row per pattern match. Edges are
    # (0->1),(1->2),(2->0),(0->3),(0->4), so a.id is [0,0,0,1,2] -- 5 rows.
    # The old `== 3` asserted the deduplicated node set, i.e. the #1899
    # multiplicity-collapse bug this suite's fallback now no longer has.
    out = g.gfql(Q_PLAIN, engine=engine)._nodes
    if hasattr(out, "to_pandas"):
        out = out.to_pandas()
    assert [int(v) for v in out["x"]] == [0, 0, 0, 1, 2]


@pytest.mark.route_engaged("cypher-fast")
def test_short_circuit_is_distinguishable_from_decline() -> None:
    """When grouped-agg serves, two_hop_count is never CONSULTED -- absent from the
    map rather than present-and-False. Conflating those would let a genuinely dead
    path read as 'declined for a good reason'."""
    seen = fast_path_decisions(_graph(), Q_GROUPED)
    assert seen.get("single_hop_grouped_aggregate") is True
    assert "two_hop_count" not in seen


@pytest.mark.route_engaged("cypher-fast")
def test_assert_fast_path_fails_when_the_path_did_not_fire() -> None:
    """An engagement pin that cannot fail is worse than none."""
    with pytest.raises(AssertionError, match="expected served=True"):
        assert_fast_path(_graph(), Q_PLAIN, "two_hop_count", served=True)
    with pytest.raises(AssertionError, match="never consulted"):
        assert_fast_path(_graph(), Q_GROUPED, "two_hop_count", served=True)


def test_unknown_fast_path_name_is_reported_not_silently_missing() -> None:
    """``FastPathName`` is a Literal so a typo is a TYPE error at author time; at
    RUNTIME an unknown name must still fail loudly rather than read as 'not
    consulted', which would look exactly like a correctly-declining path."""
    with pytest.raises(AssertionError, match="never consulted"):
        assert_fast_path(_graph(), Q_TWO_HOP, "two_hop_cont", served=True)  # type: ignore[arg-type]


@pytest.mark.route_engaged("cypher-fast")
@pytest.mark.parametrize("engine", ENGINES)
def test_seeded_typed_hop_fast_path_engages(engine: str) -> None:
    """The third path. It is consulted LAST, so its pin doubles as evidence the
    two ahead of it declined rather than short-circuited -- all three appear."""
    nodes = pd.DataFrame({"id": list(range(8)), "kind": ["P"] * 4 + ["C"] * 4})
    edges = pd.DataFrame({"s": [0, 1, 2, 3], "d": [1, 2, 3, 4], "rel": ["F"] * 4})
    if engine == "polars":
        pl = pytest.importorskip("polars")
        nodes, edges = pl.from_pandas(nodes), pl.from_pandas(edges)
    elif engine == "cudf":
        cudf = pytest.importorskip("cudf")
        nodes, edges = cudf.from_pandas(nodes), cudf.from_pandas(edges)
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    q = "MATCH (a {id:0})-[{rel:'F'}]->(b) RETURN b.id AS x ORDER BY x ASC"

    seen = fast_path_decisions(g, q, engine=engine)
    assert seen.get("seeded_typed_hop") is True
    assert seen.get("single_hop_grouped_aggregate") is False
    assert seen.get("two_hop_count") is False


@pytest.mark.route_engaged("cypher-fast")
@pytest.mark.parametrize("engine", ENGINES)
def test_seeded_node_lookup_fast_path_engages(engine: str) -> None:
    """The fourth path, consulted last: a seeded single-node pattern with a property
    RETURN. The three ahead of it decline on op shape, so all four appear."""
    g = _graph(engine)
    q = "MATCH (a {id: 1}) RETURN a.city AS c"
    seen = fast_path_decisions(g, q, engine=engine)
    expected = {"single_hop_grouped_aggregate": False, "two_hop_count": False,
                "single_node_grouped_aggregate": False, "seeded_typed_hop": False,
                "seeded_node_lookup": True}
    assert seen == expected
    assert "single_node_grouped_aggregate" in seen
    out = g.gfql(q, engine=engine)._nodes
    if hasattr(out, "to_pandas"):
        out = out.to_pandas()
    assert out["c"].tolist() == ["NY"]


def test_fast_paths_have_no_bare_collect():
    """#1824: a bare LazyFrame.collect() in a fast path runs on CPU regardless of
    the requested engine, silently mislabeling CPU work as polars-gpu. Every
    collect must go through the target-honoring lazy.collect/collect_all."""
    import re
    from pathlib import Path
    import graphistry.compute.gfql_fast_paths as fp

    src = Path(fp.__file__).read_text()
    code = [l for l in src.splitlines() if not l.lstrip().startswith("#")]
    offenders = [l.strip() for l in code
                 if re.search(r"\.collect\(\)", l) or re.search(r"\bpl\.collect_all\(", l)]
    assert not offenders, f"bare collects bypass the execution target: {offenders}"


@pytest.mark.route_engaged("cypher-fast")
@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_fast_paths_serve_identically_under_cpu_target_context(engine: str) -> None:
    """The #1824 target threading must be a no-op on CPU engines: same answers,
    same engagement, with the dispatch now setting an explicit CPU target."""
    assert_fast_path(_graph(engine), Q_TWO_HOP, "two_hop_count",
                     served=True, engine=engine)
    assert_fast_path(_graph(engine), Q_GROUPED, "single_hop_grouped_aggregate",
                     served=True, engine=engine)


Q_TWO_HOP_UNFILTERED = "MATCH (a)-[]->(b)-[]->(c) RETURN count(*) AS n"

_TWO_HOP_FIXTURES = {
    "triangle": ([0, 1, 2], [(0, 1), (1, 2), (2, 0)]),
    "self_loops_and_parallel_edges": ([0, 1, 2, 3], [(0, 1), (0, 1), (1, 1), (1, 2), (2, 3), (3, 3)]),
    "no_two_hop": ([0, 1], [(0, 1)]),
    "dense": (list(range(12)), [((i * 5) % 12, (i * 7 + 3) % 12) for i in range(60)]),
}


def _two_hop_trail_count(edge_pairs):
    """Independent oracle: ordered pairs of DISTINCT relationships r1, r2 with dst(r1) == src(r2)."""
    return sum(
        1
        for i, (_, d1) in enumerate(edge_pairs)
        for j, (s2, _) in enumerate(edge_pairs)
        if i != j and s2 == d1
    )


def _two_hop_polars_graph(name: str):
    pl = pytest.importorskip("polars")
    node_ids, edge_pairs = _TWO_HOP_FIXTURES[name]
    nodes = pl.DataFrame({"id": node_ids}, schema={"id": pl.Int64})
    edges = pl.DataFrame({"s": [s for s, _ in edge_pairs], "d": [d for _, d in edge_pairs]},
                         schema={"s": pl.Int64, "d": pl.Int64})
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d"), _two_hop_trail_count(edge_pairs)


@pytest.mark.parametrize("name", sorted(_TWO_HOP_FIXTURES))
def test_two_hop_count_fused_lane_matches_oracle_on_equal_domains(name: str) -> None:
    """#2828: the GPU target sends the equal-domain shape through the fused lazy lane, so
    that lane must agree with an independent count and with the served CPU answer."""
    pl = pytest.importorskip("polars")
    from graphistry.compute.gfql_fast_paths import _two_hop_count_fused_polars

    g, want = _two_hop_polars_graph(name)
    fused = _two_hop_count_fused_polars(
        g._nodes, g._nodes, g._nodes, g._edges, g._edges,
        node_col="id", src_col="s", dst_col="d", alias="n", illegal_pairs=None)
    assert isinstance(fused, pl.DataFrame)
    assert fused.schema == {"n": pl.Int64}
    assert fused["n"].to_list() == [want]
    served = g.gfql(Q_TWO_HOP_UNFILTERED, engine="polars")._nodes
    assert served["n"].to_list() == [want]


@pytest.mark.route_engaged("cypher-fast")
@pytest.mark.parametrize("frame", ["pandas", "polars", "polars-lazy"])
@pytest.mark.parametrize("distinct_domains", [False, True])
@pytest.mark.parametrize("degree,hubs,self_loop", [
    (3, 1, False),
    (65535, 1, False),
    (65536, 1, False),
    (50000, 2, False),
    (70000, 1, True),
])
def test_two_hop_count_preserves_wide_degree_products(frame, distinct_domains, degree, hubs, self_loop):
    """Sparse hubs exercise the degree reduction, not the dense-id shortcut."""
    import numpy as np

    width = 2 * degree + 1
    ids = np.arange(hubs * width, dtype=np.int64) * 2
    src_parts, dst_parts = [], []
    start, end = np.zeros(len(ids), dtype=bool), np.zeros(len(ids), dtype=bool)
    for i in range(hubs):
        lo = i * width
        hub = ids[lo + degree]
        left = ids[lo:lo + degree]
        right = ids[lo + degree + 1:lo + width]
        src_parts.extend([left, np.full(degree, hub)])
        dst_parts.extend([np.full(degree, hub), right])
        start[lo:lo + degree + 1] = True
        end[lo + degree:lo + width] = True
        if self_loop:
            src_parts.append(np.array([hub]))
            dst_parts.append(np.array([hub]))

    nodes = pd.DataFrame({"id": ids, "label__Person": True, "label__Start": start, "label__End": end})
    edges = pd.DataFrame({"s": np.concatenate(src_parts), "d": np.concatenate(dst_parts), "type": "FOLLOWS"})
    engine = "pandas" if frame == "pandas" else "polars"
    if engine == "polars":
        pl = pytest.importorskip("polars")
        nodes, edges = pl.from_pandas(nodes), pl.from_pandas(edges)
        if frame == "polars-lazy":
            nodes, edges = nodes.lazy(), edges.lazy()
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    query = (
        "MATCH (a:Start)-[:FOLLOWS]->(b:Person)-[:FOLLOWS]->(c:End) RETURN count(*) AS n"
        if distinct_domains else
        "MATCH (a:Person)-[:FOLLOWS]->(b:Person)-[:FOLLOWS]->(c:Person) RETURN count(*) AS n"
    )
    # A loop can be the first or second relationship, but cannot pair with itself.
    expected = hubs * (degree + int(self_loop)) ** 2 - hubs * int(self_loop)
    from graphistry.compute.gfql.cypher.api import cypher_to_gfql
    from graphistry.compute.gfql_fast_paths import _execute_two_hop_count_fast_path

    # Only the tiny fixture may fall back to full path expansion.
    if degree == 3:
        assert_fast_path(g, query, "two_hop_count", served=True, engine=engine)
        assert g.gfql(query, engine=engine)._nodes["n"].to_list() == [expected]
    served = _execute_two_hop_count_fast_path(g, cypher_to_gfql(query), engine=engine)
    assert served is not None
    result = served._nodes
    if engine == "polars":
        assert result.schema == {"n": pl.Int64}
        assert result["n"].to_list() == [expected]
    else:
        assert result["n"].tolist() == [expected]


def test_two_hop_count_fused_mixed_relationships_preserves_wide_degree_products():
    """Separate relationship domains use the fused lane with explicit correction."""
    import numpy as np
    pl = pytest.importorskip("polars")
    from graphistry.compute.gfql_fast_paths import _two_hop_count_fused_polars

    degree = 65536
    ids = np.arange(2 * degree + 1, dtype=np.int64) * 2
    hub = ids[degree]
    nodes = pl.DataFrame({"id": ids})
    first = pl.DataFrame({"s": ids[:degree], "d": np.full(degree, hub)})
    second = pl.DataFrame({"s": np.full(degree, hub), "d": ids[degree + 1:]})
    result = _two_hop_count_fused_polars(
        nodes, nodes, nodes, first, second,
        node_col="id", src_col="s", dst_col="d", alias="n", illegal_pairs=0)
    assert isinstance(result, pl.DataFrame)
    assert result.schema == {"n": pl.Int64}
    assert result["n"].to_list() == [degree ** 2]


@pytest.mark.route_engaged("cypher-fast")
def test_two_hop_count_eager_arms_never_serve_polars_gpu(monkeypatch) -> None:
    """#2828: with the lazy lane unavailable, a polars-gpu request must not be answered by the
    eager two-hop count arms. Honest outcomes are a decline or the missing-GPU error."""
    pytest.importorskip("polars")
    import graphistry.compute.gfql_fast_paths as fp

    monkeypatch.setattr(fp, "_two_hop_count_fused_polars", lambda *args, **kwargs: None)
    g, _ = _two_hop_polars_graph("triangle")
    try:
        decisions = fast_path_decisions(g, Q_TWO_HOP_UNFILTERED, engine="polars-gpu")
    except (NotImplementedError, ImportError):
        return
    assert decisions.get("two_hop_count") is False


@pytest.mark.route_engaged("cypher-fast")
def test_two_hop_count_eager_arms_still_serve_polars_cpu(monkeypatch) -> None:
    """#2828 guard is GPU-target only: the CPU engine keeps its eager arms."""
    pytest.importorskip("polars")
    import graphistry.compute.gfql_fast_paths as fp

    monkeypatch.setattr(fp, "_two_hop_count_fused_polars", lambda *args, **kwargs: None)
    g, want = _two_hop_polars_graph("triangle")
    assert_fast_path(g, Q_TWO_HOP_UNFILTERED, "two_hop_count", served=True, engine="polars")
    assert g.gfql(Q_TWO_HOP_UNFILTERED, engine="polars")._nodes["n"].to_list() == [want]


@pytest.mark.route_engaged("cypher-fast")
@pytest.mark.parametrize("name", sorted(_TWO_HOP_FIXTURES))
@pytest.mark.skipif(not POLARS_GPU_LANE, reason="requires TEST_POLARS_GPU=1 and cudf-polars")
def test_two_hop_count_serves_polars_gpu_with_strict_gpu_collect(monkeypatch, name: str) -> None:
    """#2828: a served two-hop count under polars-gpu runs a raise-on-fail GPU collect."""
    import polars as pl

    gpu_collects = []
    original_collect = pl.LazyFrame.collect
    original_collect_all = pl.collect_all

    def record_gpu(engine) -> None:
        if isinstance(engine, pl.GPUEngine):
            assert engine.config.get("raise_on_fail") is True
            gpu_collects.append(engine)

    def collect(frame, *args, **kwargs):
        result = original_collect(frame, *args, **kwargs)
        record_gpu(kwargs.get("engine"))
        return result

    def collect_all(frames, *args, **kwargs):
        result = original_collect_all(frames, *args, **kwargs)
        record_gpu(kwargs.get("engine"))
        return result

    monkeypatch.setattr(pl.LazyFrame, "collect", collect)
    monkeypatch.setattr(pl, "collect_all", collect_all)
    g, want = _two_hop_polars_graph(name)
    assert_fast_path(g, Q_TWO_HOP_UNFILTERED, "two_hop_count", served=True, engine="polars-gpu")
    assert gpu_collects
    gpu_collects.clear()
    assert g.gfql(Q_TWO_HOP_UNFILTERED, engine="polars-gpu")._nodes["n"].to_list() == [want]
    assert gpu_collects

def _diversity_datasets():
    hub_rng, multi_rng, loop_rng = random.Random(11), random.Random(23), random.Random(37)
    hub = [(0, leaf % 301, "F") for leaf in range(1, 401)] + [(leaf, 0, "F") for leaf in range(1, 41)]
    for _ in range(600):
        src, dst = hub_rng.randrange(1, 301), hub_rng.randrange(1, 301)
        hub.append((src, dst, hub_rng.choice(["F", "G"])))
    multi = [(multi_rng.randrange(120), multi_rng.randrange(120), "FGH"[multi_rng.randrange(3)]) for _ in range(700)]
    multi += [(0, 1, "F"), (0, 1, "G"), (1, 2, "F"), (2, 3, "H"), (3, 4, "F"), (4, 5, "G")]
    small = [(s, d, "F") for s, d in [(0, 1), (1, 2), (2, 3), (4, 5), (5, 6), (0, 2), (1, 3), (6, 7), (7, 8),
                                      (8, 0), (4, 6), (5, 7), (2, 6), (7, 0), (8, 3), (6, 1), (3, 0)]]
    small += [(s, d, "G") for s, d in [(3, 4), (2, 4), (3, 5), (0, 8), (1, 4), (4, 2)]]
    loops = [(i, i, "F") for i in range(0, 40, 4)]
    for src, dst in [(0, 1), (1, 2), (2, 3), (3, 4), (0, 2), (1, 1), (2, 2), (5, 5), (6, 7), (7, 8)]:
        loops += [(src, dst, "F"), (src, dst, "F"), (src, dst, "G")]
    for _ in range(300):
        src, dst = loop_rng.randrange(40), loop_rng.randrange(40)
        loops.append((src, dst, loop_rng.choice(["F", "G", "H"])))
    return {
        "hub_skew": (["P" if i % 3 else "Q" for i in range(301)], hub),
        "multi_type": (["PQR"[i % 3] for i in range(120)], multi),
        "small_graph": (["P" if i % 2 == 0 else "Q" for i in range(9)], small),
        "self_loops_multi_edges": (["P" if i % 2 == 0 else "Q" for i in range(40)], loops),
    }


_DIVERSITY = _diversity_datasets()
_DIVERSITY_QUERIES = {
    "equal_p_f_f": Q_TWO_HOP,
    "node_distinct_p_q_p": ("MATCH (a {kind:'P'})-[{rel:'F'}]->(b {kind:'Q'})"
                            "-[{rel:'F'}]->(c {kind:'P'}) RETURN count(*) AS n"),
    "edge_distinct_f_g": ("MATCH (a {kind:'P'})-[{rel:'F'}]->(b {kind:'P'})"
                          "-[{rel:'G'}]->(c {kind:'P'}) RETURN count(*) AS n"),
    "unfiltered": Q_TWO_HOP_UNFILTERED,
}
_DIVERSITY_COUNTS = {
    "hub_skew": {"equal_p_f_f": 74, "node_distinct_p_q_p": 7241, "edge_distinct_f_g": 74, "unfiltered": 18606},
    "multi_type": {"equal_p_f_f": 15, "node_distinct_p_q_p": 19, "edge_distinct_f_g": 11, "unfiltered": 4116},
    "small_graph": {"equal_p_f_f": 2, "node_distinct_p_q_p": 7, "edge_distinct_f_g": 2, "unfiltered": 60},
    "self_loops_multi_edges": {"equal_p_f_f": 59, "node_distinct_p_q_p": 52, "edge_distinct_f_g": 54,
                               "unfiltered": 2857},
}
_DIVERSITY_ENGINES = [
    "polars",
    pytest.param("polars-gpu", marks=pytest.mark.skipif(
        not POLARS_GPU_LANE, reason="requires TEST_POLARS_GPU=1 and cudf-polars")),
]


def _diversity_graph(pl, name):
    kinds, edges = _DIVERSITY[name]
    nodes = pl.DataFrame({"id": list(range(len(kinds))), "kind": kinds})
    frame = pl.DataFrame({"s": [e[0] for e in edges], "d": [e[1] for e in edges], "rel": [e[2] for e in edges]})
    return graphistry.nodes(nodes, "id").edges(frame, "s", "d")


@pytest.mark.parametrize("engine", _DIVERSITY_ENGINES)
@pytest.mark.parametrize("query", sorted(_DIVERSITY_QUERIES))
@pytest.mark.parametrize("name", sorted(_DIVERSITY_COUNTS))
def test_two_hop_count_across_dataset_shapes(name, query, engine) -> None:
    pl = pytest.importorskip("polars")
    out = _diversity_graph(pl, name).gfql(_DIVERSITY_QUERIES[query], engine=engine)
    assert out._nodes["n"].to_list() == [_DIVERSITY_COUNTS[name][query]]


@pytest.mark.route_engaged("cypher-fast")
@pytest.mark.parametrize("engine", _DIVERSITY_ENGINES)
@pytest.mark.parametrize("query", sorted(_DIVERSITY_QUERIES))
@pytest.mark.parametrize("name", sorted(_DIVERSITY_COUNTS))
def test_two_hop_count_engages_across_dataset_shapes(name, query, engine, monkeypatch) -> None:
    pl = pytest.importorskip("polars")
    gpu_collects = []
    original_collect, original_collect_all = pl.LazyFrame.collect, pl.collect_all

    def note(kwargs):
        if engine == "polars-gpu" and isinstance(kwargs.get("engine"), pl.GPUEngine):
            gpu_collects.append(True)

    def collect(frame, *args, **kwargs):
        note(kwargs)
        return original_collect(frame, *args, **kwargs)

    def collect_all(frames, *args, **kwargs):
        note(kwargs)
        return original_collect_all(frames, *args, **kwargs)

    monkeypatch.setattr(pl.LazyFrame, "collect", collect)
    monkeypatch.setattr(pl, "collect_all", collect_all)
    assert_fast_path(_diversity_graph(pl, name), _DIVERSITY_QUERIES[query], "two_hop_count",
                     served=True, engine=engine)
    assert bool(gpu_collects) is (engine == "polars-gpu")
