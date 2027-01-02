"""Differential parity: native polars hop() == pandas hop() (Phase 1 core BFS; pandas = oracle;
identical node-id and edge sets). See plans/gfql-polars-engine."""
import pandas as pd
import pytest

import graphistry

pl = pytest.importorskip("polars")

from graphistry.tests.compute.gfql.polars_test_utils import (  # noqa: E402
    node_id_set as _node_set,
    edge_pair_set as _edge_set,
    node_attr_map as _node_attrs_hop,
)


GRAPHS = {
    "line5": pd.DataFrame({"s": ["a", "b", "c", "d"], "d": ["b", "c", "d", "e"]}),
    "cycle4": pd.DataFrame({"s": ["a", "b", "c", "d"], "d": ["b", "c", "d", "a"]}),
    "branch": pd.DataFrame({"s": ["a", "a", "b", "c", "x"], "d": ["b", "c", "d", "d", "y"]}),
}

CASES = [
    dict(hops=1, direction="forward"),
    dict(hops=2, direction="forward"),
    dict(hops=3, direction="forward"),
    dict(hops=1, direction="reverse"),
    dict(hops=2, direction="reverse"),
    dict(hops=1, direction="undirected"),
    dict(hops=2, direction="undirected"),
    dict(to_fixed_point=True, direction="forward"),
    dict(to_fixed_point=True, direction="undirected"),
    dict(hops=1, direction="forward", return_as_wave_front=True),
    dict(hops=2, direction="forward", return_as_wave_front=True),
]

SEEDS = [None, ["a"], ["a", "c"], ["z"]]  # z = absent


@pytest.mark.parametrize("gname", list(GRAPHS))
@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("seed", SEEDS)
def test_polars_hop_parity(gname, case, seed):
    base = graphistry.edges(GRAPHS[gname], "s", "d").materialize_nodes()
    nodes = None if seed is None else pd.DataFrame({base._node: seed})

    gp = base.hop(nodes=nodes, engine="pandas", **case)
    gl = base.hop(nodes=nodes, engine="polars", **case)

    assert "polars" in type(gl._nodes).__module__
    assert _node_set(gp) == _node_set(gl), f"node mismatch {gname} {case} seed={seed}"
    assert _edge_set(gp) == _edge_set(gl), f"edge mismatch {gname} {case} seed={seed}"


@pytest.mark.parametrize("kw", [
    # label_node_hops / label_seeds are NATIVE on the plain BFS as of #1741 — see
    # TestHopLabelsDifferential; only label_edge_hops and min_hops>1 labeling still decline.
    {"label_edge_hops": "h"},
    # min_hops>1 is native in chain()/gfql() only; a DIRECT hop() stays NIE.
    # #1918 F6: max_hops=3 added. This case used to be a bare {"min_hops": 2} against the
    # shared `hops=1` below, i.e. min 2 > max 1 -- CONTRADICTORY bounds, which pandas has
    # always rejected with ValueError. polars validated no bounds at all, so the NIE gate
    # fired first and the case silently tested the wrong thing. With bound validation now
    # shared, that spelling correctly raises ValueError; widening max_hops keeps the case
    # testing what it was written to test (the min_hops>1 decline) on a SATISFIABLE window.
    {"min_hops": 2, "max_hops": 3},
    {"output_min_hops": 1},
    {"output_max_hops": 2},
    {"source_node_query": "s == 'a'"},
    {"destination_node_query": "s == 'a'"},
    {"edge_query": "s == 'a'"},
    {"include_zero_hop_seed": True},
])
def test_polars_hop_unsupported_raises(kw):
    base = graphistry.edges(GRAPHS["line5"], "s", "d").materialize_nodes()
    with pytest.raises(NotImplementedError):
        base.hop(hops=1, engine="polars", **kw)


def test_polars_hop_min_hops_1_allowed():
    # min_hops=1 is the default and must NOT raise (boundary guard)
    base = graphistry.edges(GRAPHS["line5"], "s", "d").materialize_nodes()
    base.hop(hops=1, min_hops=1, engine="polars")


@pytest.mark.parametrize("direction", ["forward", "reverse"])
@pytest.mark.parametrize("seed_sel", [["a"], ["c"], ["a", "d"]])
def test_polars_hop_min_hops_labeled_policy_unit_parity(direction, seed_sel):
    # CHAIN-CONTEXT min_hops node-policy unit test: drive the internal polars hop with
    # min_hops_label_policy=True; compare the FULL node frame (non-id attrs, null-aware) to pandas'
    # LABELED hop (label_node_hops=..., the track_node_hops path ASTEdge.execute takes) — asserts
    # the null-attr/seed-strip/endpoint contract (seed-48 class) without a chain. Direct
    # base.hop(min_hops>1) stays NIE (test_polars_hop_unsupported_raises); only chain wires this.
    from graphistry.compute.gfql.lazy.engine.polars.hop_eager import hop_polars
    from graphistry.Engine import Engine, df_to_engine
    nodes = pd.DataFrame({"id": ["a", "b", "c", "d", "e"],
                          "kind": ["x", "y", "y", "z", "x"], "score": [1, 2, 3, 4, 5]})
    edges = pd.DataFrame({"s": ["a", "b", "c", "d", "a", "c"], "d": ["b", "c", "d", "e", "c", "a"]})
    base = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    sel = base._nodes[base._nodes["id"].isin(seed_sel)]
    gp = base.hop(nodes=sel, min_hops=2, max_hops=3, direction=direction, return_as_wave_front=True,
                  label_node_hops="__gfql_output_node_hop__", label_edge_hops="__gfql_output_edge_hop__",
                  engine="pandas")
    gpol = base.nodes(df_to_engine(base._nodes, Engine.POLARS), "id").edges(
        df_to_engine(base._edges, Engine.POLARS), "s", "d")
    gl = hop_polars(gpol, nodes=df_to_engine(sel, Engine.POLARS), min_hops=2, max_hops=3,
                    direction=direction, return_as_wave_front=True, min_hops_label_policy=True)
    assert _node_set(gp) == _node_set(gl)
    assert _node_attrs_hop(gp) == _node_attrs_hop(gl), f"labeled-policy attr divergence {direction} {seed_sel}"


def test_polars_hop_edges_only_parity():
    g = graphistry.edges(pd.DataFrame({"s": [0, 1, 2], "d": [1, 2, 0]}), "s", "d")
    gp = g.hop(hops=1, engine="pandas")
    gl = g.hop(hops=1, engine="polars")
    assert _node_set(gp) == _node_set(gl)
    assert _edge_set(gp) == _edge_set(gl)


def test_polars_hop_dtype_mismatch_parity():
    # float node ids (with a null) vs int edge endpoints — pandas coerces; polars must align
    # join-key dtypes rather than crash
    nodes = pd.DataFrame({"id": [0.0, 1.0, 2.0, None], "k": ["x", "y", "z", "x"]})
    edges = pd.DataFrame({"s": [0, 1, 2], "d": [1, 2, 0]})
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    gp = g.hop(hops=1, engine="pandas")
    gl = g.hop(hops=1, engine="polars")
    assert _node_set(gp) == _node_set(gl)
    assert _edge_set(gp) == _edge_set(gl)


def test_polars_hop_predicate_matches_parity():
    nodes = pd.DataFrame({"id": ["a", "b", "c", "d"], "score": [10, 20, 30, 40]})
    edges = pd.DataFrame({"s": ["a", "b", "c"], "d": ["b", "c", "d"], "rel": ["r1", "r2", "r1"]})
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    from graphistry import gt
    # all-nodes hop (no custom seed) so node-match resolves against the full table on both engines
    for kw in (
        {"edge_match": {"rel": "r1"}},
        {"source_node_match": {"score": gt(15)}},
        {"destination_node_match": {"score": gt(15)}},
    ):
        gp = g.hop(hops=1, engine="pandas", **kw)
        gl = g.hop(hops=1, engine="polars", **kw)
        assert _node_set(gp) == _node_set(gl), kw
        assert _edge_set(gp) == _edge_set(gl), kw


def test_polars_filter_by_dict_exotic_predicate_declines():
    # NO-CHEATING: an exotic predicate with no native lowering must NIE, NOT silently evaluate
    # via pandas (the old bridge misrepresented pandas semantics as polars)
    from graphistry.compute.predicates.ASTPredicate import ASTPredicate
    from graphistry.compute.gfql.lazy.engine.polars.predicates import filter_by_dict_polars, predicate_to_expr

    class IsOdd(ASTPredicate):
        def __call__(self, s):
            return (s % 2) == 1

    df = pl.DataFrame({"id": [1, 2, 3, 4, 5], "v": [1, 2, 3, 4, 5]})
    assert predicate_to_expr("v", IsOdd()) is None  # not lowered
    with pytest.raises(NotImplementedError):
        filter_by_dict_polars(df, {"v": IsOdd()})


class TestHopLabelsDifferential:
    """#1741 — native polars ``label_node_hops`` on the plain (shortest-path) BFS, pandas as oracle.

    pandas' labeling rule is direction-dependent and that asymmetry is the whole reason the
    polars chain used to alias a backtracked-to seed that pandas leaves unaliased:
      * forward/reverse — EVERY destination of a hop is labeled, first-wins, so a seed re-entered
        at hop 1 IS labeled 1;
      * undirected — destinations MINUS everything already visited, so a seed re-reached by
        walking back along the edge it arrived on stays NULL.
    """

    LABEL_GRAPHS = {
        # p0 -> p1 -> p2, plus p1 -> p0: undirected hop 2 backtracks into the seed.
        "backtrack": pd.DataFrame({"s": ["p0", "p1", "p2", "p1"], "d": ["p1", "p2", "p4", "p0"]}),
        "line5": GRAPHS["line5"],
        "cycle4": GRAPHS["cycle4"],
        "branch": GRAPHS["branch"],
    }

    @pytest.mark.parametrize("graph_name", sorted(LABEL_GRAPHS))
    @pytest.mark.parametrize("direction", ["forward", "reverse", "undirected"])
    @pytest.mark.parametrize("hops", [1, 2, 3])
    @pytest.mark.parametrize("label_seeds", [False, True])
    def test_node_hop_labels_match_pandas(self, graph_name, direction, hops, label_seeds):
        edf = self.LABEL_GRAPHS[graph_name]
        seed_id = edf["s"].iloc[0]
        g_pd = graphistry.edges(edf, "s", "d").materialize_nodes()
        seeds_pd = g_pd._nodes[g_pd._nodes["id"] == seed_id]
        expected = g_pd.hop(
            nodes=seeds_pd, direction=direction, hops=hops,
            label_node_hops="_h", label_seeds=label_seeds,
        )._nodes[["id", "_h"]].sort_values("id").reset_index(drop=True)

        g_pl = graphistry.edges(pl.from_pandas(edf), "s", "d").materialize_nodes(engine="polars")
        actual = g_pl.hop(
            nodes=pl.from_pandas(seeds_pd[["id"]]), direction=direction, hops=hops,
            label_node_hops="_h", label_seeds=label_seeds, engine="polars",
        )._nodes.select(["id", "_h"]).sort("id").to_pandas()

        assert list(actual["id"]) == list(expected["id"])
        assert (
            actual["_h"].astype("float").fillna(-1).tolist()
            == expected["_h"].astype("float").fillna(-1).tolist()
        )

    def test_undirected_backtracked_seed_stays_unlabeled(self):
        """The #1741 shape, pinned explicitly: p0 is re-reached at hop 2 yet keeps a NULL label."""
        edf = self.LABEL_GRAPHS["backtrack"]
        g_pl = graphistry.edges(pl.from_pandas(edf), "s", "d").materialize_nodes(engine="polars")
        out = g_pl.hop(
            nodes=pl.DataFrame({"id": ["p0"]}), direction="undirected", hops=2,
            label_node_hops="_h", engine="polars",
        )._nodes.sort("id")
        assert dict(zip(out["id"].to_list(), out["_h"].to_list())) == {"p0": None, "p1": 1, "p2": 2}

    def test_forward_reentered_seed_is_labeled(self):
        """Same seed re-entry, forward: pandas DOES label it, so polars must too."""
        edf = pd.DataFrame({"s": ["a", "b"], "d": ["b", "a"]})
        g_pl = graphistry.edges(pl.from_pandas(edf), "s", "d").materialize_nodes(engine="polars")
        out = g_pl.hop(
            nodes=pl.DataFrame({"id": ["a"]}), direction="forward", hops=2,
            label_node_hops="_h", engine="polars",
        )._nodes.sort("id")
        assert dict(zip(out["id"].to_list(), out["_h"].to_list())) == {"a": 2, "b": 1}

    def test_direction_dependent_seed_labeling_is_asymmetric(self):
        """The crux of the #1746 hop_eager fix, pinned on ONE graph so the asymmetry is legible:
        a 2-cycle a<->b, seed a, hops=2. FORWARD labels every hop destination first-wins, so the
        seed re-entered at hop 2 IS labeled 2 (pandas hop.py:540 new_node_ids). UNDIRECTED labels
        destinations MINUS everything already visited, and the seed is pre-seeded as visited, so
        the backtracked-to seed stays NULL. Same graph, same seed, opposite label — the exact
        direction-dependent rule the fix bakes in."""
        edf = pd.DataFrame({"s": ["a", "b"], "d": ["b", "a"]})
        g_pl = graphistry.edges(pl.from_pandas(edf), "s", "d").materialize_nodes(engine="polars")
        fwd = g_pl.hop(nodes=pl.DataFrame({"id": ["a"]}), direction="forward", hops=2,
                       label_node_hops="_h", engine="polars")._nodes
        und = g_pl.hop(nodes=pl.DataFrame({"id": ["a"]}), direction="undirected", hops=2,
                       label_node_hops="_h", engine="polars")._nodes
        assert dict(zip(fwd["id"].to_list(), fwd["_h"].to_list()))["a"] == 2   # forward: labeled
        assert dict(zip(und["id"].to_list(), und["_h"].to_list()))["a"] is None  # undirected: null

    def test_label_seeds_writes_hop_zero(self):
        edf = self.LABEL_GRAPHS["line5"]
        g_pl = graphistry.edges(pl.from_pandas(edf), "s", "d").materialize_nodes(engine="polars")
        out = g_pl.hop(
            nodes=pl.DataFrame({"id": ["a"]}), direction="forward", hops=2,
            label_node_hops="_h", label_seeds=True, engine="polars",
        )._nodes.sort("id")
        assert dict(zip(out["id"].to_list(), out["_h"].to_list())) == {"a": 0, "b": 1, "c": 2}

    def test_edge_hop_labels_still_decline(self):
        """label_edge_hops stays an honest NIE: with labels on, pandas DUPLICATES an undirected
        edge traversed in both directions, and reproducing that artifact is not parity worth
        having. Node labels are what #1741 needs."""
        edf = self.LABEL_GRAPHS["line5"]
        g_pl = graphistry.edges(pl.from_pandas(edf), "s", "d").materialize_nodes(engine="polars")
        with pytest.raises(NotImplementedError, match="label_edge_hops"):
            g_pl.hop(nodes=pl.DataFrame({"id": ["a"]}), direction="forward", hops=2,
                     label_edge_hops="_eh", engine="polars")

    def test_min_hops_above_one_still_declines_labels(self):
        edf = self.LABEL_GRAPHS["line5"]
        g_pl = graphistry.edges(pl.from_pandas(edf), "s", "d").materialize_nodes(engine="polars")
        with pytest.raises(NotImplementedError, match="label_node_hops"):
            g_pl.hop(nodes=pl.DataFrame({"id": ["a"]}), direction="forward",
                     min_hops=2, max_hops=3, label_node_hops="_h", engine="polars")

    # --- Amplified axes (#1746 review): these combinations regressed before the undirected
    # seed pre-seed fix — the node/edge SET matched pandas but the LABELS diverged, because a
    # seed filtered out of the frontier (source_node_match / return_as_wave_front) was not
    # counted as "seen" and got re-labeled. The chain drives the polars hop in wavefront mode and
    # keys its alias gate off these labels, so a wrong label is a wrong query result.
    SEED_FILTER_GRAPHS = {
        "tri": (pd.DataFrame({"s": ["a", "b", "c"], "d": ["b", "c", "a"]}),
                pd.DataFrame({"id": ["a", "b", "c"], "k": [0, 1, 1]}), ["a"]),
        "selfloop2": (pd.DataFrame({"s": ["n0", "n1", "n4"], "d": ["n1", "n0", "n4"]}),
                      pd.DataFrame({"id": ["n0", "n1", "n4"], "k": [0, 0, 1]}), ["n0", "n4"]),
    }

    @pytest.mark.parametrize("graph_name", sorted(SEED_FILTER_GRAPHS))
    @pytest.mark.parametrize("direction", ["forward", "reverse", "undirected"])
    @pytest.mark.parametrize("hops", [1, 2])
    @pytest.mark.parametrize("rwf", [True, False])
    @pytest.mark.parametrize("snm", [None, {"k": 0}])
    @pytest.mark.parametrize("dnm", [None, {"k": 1}])
    def test_node_hop_labels_match_pandas_with_seed_filters(
            self, graph_name, direction, hops, rwf, snm, dnm):
        edf, ndf, seeds = self.SEED_FILTER_GRAPHS[graph_name]

        g_pd = graphistry.nodes(ndf, "id").edges(edf, "s", "d")
        seeds_pd = g_pd._nodes[g_pd._nodes["id"].isin(seeds)]
        exp = g_pd.hop(
            nodes=seeds_pd, direction=direction, hops=hops, return_as_wave_front=rwf,
            label_node_hops="_h", source_node_match=snm, destination_node_match=dnm,
            engine="pandas",
        )._nodes[["id", "_h"]].sort_values("id").reset_index(drop=True)

        g_pl = graphistry.nodes(pl.from_pandas(ndf), "id").edges(pl.from_pandas(edf), "s", "d")
        act = g_pl.hop(
            # full-column seed (carries "k") so source_node_match can filter it at hops=1, exactly
            # as the pandas oracle above receives seeds_pd with its columns.
            nodes=pl.from_pandas(seeds_pd), direction=direction, hops=hops,
            return_as_wave_front=rwf, label_node_hops="_h",
            source_node_match=snm, destination_node_match=dnm, engine="polars",
        )._nodes.select(["id", "_h"]).sort("id").to_pandas()

        assert list(act["id"]) == list(exp["id"])
        assert (act["_h"].astype("float").fillna(-1).tolist()
                == exp["_h"].astype("float").fillna(-1).tolist())

    def test_requested_label_column_collision_redirects_like_pandas(self):
        """#1746 review IMPORTANT-1: a label_node_hops name that already exists on the node table
        must be redirected to `<name>_1` (pandas resolve_label_col), not clobbered/`_right`-ed."""
        edf = self.LABEL_GRAPHS["line5"]
        ndf = pd.DataFrame({"id": ["a", "b", "c", "d", "e"], "_h": ["u0", "u1", "u2", "u3", "u4"]})
        g_pd = graphistry.nodes(ndf, "id").edges(edf, "s", "d")
        exp = g_pd.hop(nodes=g_pd._nodes[g_pd._nodes["id"] == "a"], direction="forward", hops=2,
                       label_node_hops="_h", engine="pandas")._nodes
        g_pl = graphistry.nodes(pl.from_pandas(ndf), "id").edges(pl.from_pandas(edf), "s", "d")
        act = g_pl.hop(nodes=pl.DataFrame({"id": ["a"]}), direction="forward", hops=2,
                       label_node_hops="_h", engine="polars")._nodes
        # pandas redirected the label to a non-clobbering name and kept the user's "_h" strings.
        assert "_h_1" in exp.columns and "_h_1" in act.columns
        assert set(act["_h"].to_list()) <= {"u0", "u1", "u2", "u3", "u4"}


class TestHopLazyInputEagernessMatrix:
    """Direct ``g.hop(engine='polars')`` on LazyFrame inputs (#1740 class): the chain entry
    normalizes eagerness but this route bypasses chain_polars, so the hop entry must too.
    Values equal the pandas oracle on the same graph."""

    CASES = [
        dict(hops=2, direction="forward"),
        dict(to_fixed_point=True, direction="forward"),
        dict(hops=2, direction="undirected"),
    ]

    def _oracle(self, case):
        base_pd = graphistry.edges(GRAPHS["branch"], "s", "d").materialize_nodes()
        return base_pd.hop(nodes=pd.DataFrame({base_pd._node: ["a"]}), engine="pandas", **case)

    def _polars_graph(self, nodes_lazy, edges_lazy):
        base_pd = graphistry.edges(GRAPHS["branch"], "s", "d").materialize_nodes()
        npl = pl.from_pandas(base_pd._nodes)
        epl = pl.from_pandas(GRAPHS["branch"])
        return graphistry.nodes(npl.lazy() if nodes_lazy else npl, base_pd._node).edges(
            epl.lazy() if edges_lazy else epl, "s", "d")

    @pytest.mark.parametrize("case", CASES)
    @pytest.mark.parametrize("nodes_lazy", [False, True])
    @pytest.mark.parametrize("edges_lazy", [False, True])
    def test_lazy_eagerness_matrix_matches_pandas(self, case, nodes_lazy, edges_lazy):
        oracle = self._oracle(case)
        got = self._polars_graph(nodes_lazy, edges_lazy).hop(
            nodes=pd.DataFrame({"id": ["a"]}), engine="polars", **case)
        assert "polars" in type(got._nodes).__module__
        assert not isinstance(got._nodes, pl.LazyFrame)
        assert not isinstance(got._edges, pl.LazyFrame)
        assert _node_set(oracle) == _node_set(got), f"node mismatch {case}"
        assert _edge_set(oracle) == _edge_set(got), f"edge mismatch {case}"

    @pytest.mark.parametrize("case", CASES)
    def test_lazy_seed_parameter_matches_pandas(self, case):
        got = self._polars_graph(nodes_lazy=True, edges_lazy=True).hop(
            nodes=pl.DataFrame({"id": ["a"]}).lazy(), engine="polars", **case)
        oracle = self._oracle(case)
        assert _node_set(oracle) == _node_set(got), f"node mismatch {case}"
        assert _edge_set(oracle) == _edge_set(got), f"edge mismatch {case}"

    @pytest.mark.parametrize("case", CASES)
    def test_edges_only_lazy_graph_matches_pandas(self, case):
        # No node table: ensure_nodes_polars must synthesize an EAGER one from lazy edges.
        oracle = self._oracle(case)
        got = graphistry.edges(pl.from_pandas(GRAPHS["branch"]).lazy(), "s", "d").hop(
            nodes=pd.DataFrame({"id": ["a"]}), engine="polars", **case)
        assert _node_set(oracle) == _node_set(got), f"node mismatch {case}"
        assert _edge_set(oracle) == _edge_set(got), f"edge mismatch {case}"


@pytest.mark.parametrize("engine", ["polars", "polars-gpu"])
@pytest.mark.parametrize("unit", ["ms", "us", "ns"])
@pytest.mark.parametrize("policy", ["off", "use", "force"])
@pytest.mark.parametrize("matches", [False, True])
def test_temporal_text_traversal_matches_direct_filter(engine, unit, policy, matches):
    from datetime import datetime
    from graphistry import e_forward
    from graphistry.compute.gfql.index import with_index_policy

    if engine == "polars-gpu":
        pytest.importorskip("cudf_polars")
        from graphistry.compute.gfql.lazy import polars_gpu_available
        if not polars_gpu_available():
            pytest.skip("Installed cudf-polars cannot execute the configured GPU engine")
    nodes = pl.DataFrame({"id": [0, 1, 2]})
    stamp = datetime(2026, 1, 1, 12, 30, 1, 123000)
    other = datetime(2026, 1, 2, 0, 0, 0)
    if unit == "ns":
        base_times = pl.Series([stamp, stamp, other], dtype=pl.Datetime("ns"))
        ns_neighbor = (base_times.slice(0, 1).cast(pl.Int64) + 1).cast(pl.Datetime("ns"))
        edges = pl.DataFrame({
            "s": [0, 1, 0, 1],
            "d": [1, 2, 2, 0],
            "eid": [7, 9, 11, 13],
            "time": pl.concat([base_times, ns_neighbor]),
        })
    else:
        edges = pl.DataFrame({
            "s": [0, 1, 0],
            "d": [1, 2, 2],
            "eid": [7, 9, 11],
            "time": pl.Series([stamp, stamp, other], dtype=pl.Datetime(unit)),
        })
    base = graphistry.nodes(nodes, "id").edges(edges, "s", "d").bind(edge="eid")
    indexed = base.create_index("edge_prop", column="time", engine=engine)
    indexed = with_index_policy(indexed, policy)
    text = stamp.isoformat() if matches else "2099-01-01T00:00:00"
    direct = indexed.filter_edges_by_dict({"time": text}, engine=engine)
    native = indexed.gfql([e_forward({"time": text})], engine=engine, index_policy=policy)
    rows = indexed.gfql(
        "MATCH (a)-[e {time:'" + text + "'}]->(b) RETURN e.eid AS eid",
        engine=engine, index_policy=policy,
    )._nodes
    expected = [7, 9] if matches else []
    assert {
        "direct": direct._edges.get_column("eid").to_list(),
        "native": native._edges.get_column("eid").to_list(),
        "cypher": rows.get_column("eid").to_list(),
    } == {
        "direct": expected,
        "native": expected,
        "cypher": expected,
    }
    assert native._edges.schema["time"] == edges.schema["time"]
    assert native._edges.schema["eid"] == edges.schema["eid"]
    assert native._nodes.schema == nodes.schema
    assert rows.schema == {"eid": pl.Int64}
    assert nodes.equals(base._nodes)
    assert edges.equals(base._edges)
    assert edges.equals(indexed._edges)


@pytest.mark.parametrize("engine", ["polars", "polars-gpu"])
def test_temporal_text_traversal_where_row_pipeline(engine):
    from datetime import datetime

    if engine == "polars-gpu":
        pytest.importorskip("cudf_polars")
        from graphistry.compute.gfql.lazy import polars_gpu_available
        if not polars_gpu_available():
            pytest.skip("Installed cudf-polars cannot execute the configured GPU engine")
    nodes = pl.DataFrame({"id": [0, 1, 2]})
    stamp = datetime(2026, 1, 1, 12, 30, 1, 123000)
    other = datetime(2026, 1, 2, 0, 0, 0)
    base_times = pl.Series([stamp, stamp, other], dtype=pl.Datetime("ns"))
    ns_neighbor = (base_times.slice(0, 1).cast(pl.Int64) + 1).cast(pl.Datetime("ns"))
    edges = pl.DataFrame({
        "s": [0, 1, 0, 1],
        "d": [1, 2, 2, 0],
        "eid": [7, 9, 11, 13],
        "time": pl.concat([base_times, ns_neighbor]),
    })
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d").bind(edge="eid")
    text = stamp.isoformat()
    eq_rows = g.gfql(
        f"MATCH (a)-[e]->(b) WHERE a.id >= 0 AND (e.time = '{text}' OR e.eid = 999) RETURN e.eid AS eid",
        engine=engine,
    )._nodes
    inv_ge_rows = g.gfql(
        f"MATCH (a)-[e]->(b) WHERE a.id >= 0 AND ('{text}' >= e.time OR e.eid = 999) RETURN e.eid AS eid",
        engine=engine,
    )._nodes
    inv_le_rows = g.gfql(
        f"MATCH (a)-[e]->(b) WHERE a.id >= 0 AND ('{text}' <= e.time OR e.eid = 999) RETURN e.eid AS eid",
        engine=engine,
    )._nodes
    assert {
        "eq": sorted(eq_rows.get_column("eid").to_list()),
        "inv_ge": sorted(inv_ge_rows.get_column("eid").to_list()),
        "inv_le": sorted(inv_le_rows.get_column("eid").to_list()),
    } == {
        "eq": [7, 9],
        "inv_ge": [7, 9],
        "inv_le": [7, 9, 11, 13],
    }


@pytest.mark.parametrize("engine", ["polars", "polars-gpu"])
@pytest.mark.parametrize("policy", ["off", "use", "force"])
def test_temporal_text_traversal_preserves_malformed_error(engine, policy):
    from datetime import datetime
    from graphistry import e_forward
    from graphistry.compute.exceptions import ErrorCode, GFQLSchemaError
    from graphistry.compute.gfql.index import with_index_policy

    if engine == "polars-gpu":
        pytest.importorskip("cudf_polars")
    base = graphistry.nodes(pl.DataFrame({"id": [0, 1]}), "id").edges(
        pl.DataFrame({"s": [0], "d": [1], "time": [datetime(2026, 1, 1)]}), "s", "d",
    )
    indexed = with_index_policy(base.create_index("edge_prop", column="time", engine=engine), policy)
    for query in [
        [e_forward({"time": "invalid-temporal"})],
        "MATCH (a)-[e {time:'invalid-temporal'}]->(b) RETURN e.s AS s",
    ]:
        with pytest.raises(GFQLSchemaError) as caught:
            indexed.gfql(query, engine=engine, index_policy=policy)
        assert caught.value.code == ErrorCode.E302
        assert caught.value.context["field"] == "time"
        assert caught.value.context["value"] == "invalid-temporal"


def _object_column_graph(ids, cells):
    nodes = pl.DataFrame({"id": pl.Series(ids, dtype=pl.Int64), "obj": pl.Series(cells, dtype=pl.Object)})
    return graphistry.nodes(nodes, "id").edges(pl.DataFrame({"s": [1], "d": [2]}), "s", "d")


@pytest.mark.parametrize("value", ["a", True, 1, 1.5])
@pytest.mark.parametrize("shape", ["node", "source", "destination"])
def test_scalar_filter_on_object_column_raises_typed_error(shape, value):
    from graphistry import e_forward, n
    from graphistry.compute.exceptions import ErrorCode, GFQLSchemaError

    query = {
        "node": [n({"obj": value})],
        "source": [n({"obj": value}), e_forward(), n()],
        "destination": [n(), e_forward(), n({"obj": value})],
    }[shape]
    g = _object_column_graph([1, 2], [object(), "a"])

    with pytest.raises(GFQLSchemaError) as caught:
        g.gfql(query, engine="polars")
    assert caught.value.code == ErrorCode.E302
    assert caught.value.context["field"] == "obj"
    assert "Object" in caught.value.context["column_type"]


def test_none_filter_on_object_column_matches_no_rows():
    """`== None` is all-null, so no row matches, as in pandas; no error."""
    from graphistry import n

    g = _object_column_graph([1, 2], [object(), "a"])

    assert g.gfql([n({"obj": None})], engine="polars")._nodes.height == 0


@pytest.mark.parametrize("value", ["a", None, 1])
def test_scalar_filter_on_empty_object_column_matches_no_rows(value):
    """An empty frame (e.g. an empty wavefront) keeps the empty result."""
    from graphistry import n

    g = _object_column_graph([], [])

    assert g.gfql([n({"obj": value})], engine="polars")._nodes.height == 0


def test_contains_predicate_on_object_column_raises_typed_error():
    from graphistry import contains, n
    from graphistry.compute.exceptions import ErrorCode, GFQLSchemaError

    g = _object_column_graph([1, 2], [object(), "a"])

    with pytest.raises(GFQLSchemaError) as caught:
        g.gfql([n({"obj": contains("a")})], engine="polars")

    assert caught.value.code == ErrorCode.E302
    assert caught.value.context["field"] == "obj"
    assert "Object" in caught.value.context["column_type"]


@pytest.mark.parametrize("predicate", [
    pytest.param(lambda: graphistry.gt(1), id="gt"),
    pytest.param(lambda: graphistry.lt(1), id="lt"),
    pytest.param(lambda: graphistry.between(1, 3), id="between"),
])
@pytest.mark.parametrize("empty", [False, True])
def test_comparison_predicate_on_object_column(predicate, empty):
    from graphistry import n
    from graphistry.compute.exceptions import ErrorCode, GFQLSchemaError

    g = _object_column_graph([], []) if empty else _object_column_graph(
        [1, 2], [object(), "a"]
    )

    if empty:
        assert g.gfql(
            [n({"obj": predicate()})], engine="polars"
        )._nodes.height == 0
    else:
        with pytest.raises(GFQLSchemaError) as caught:
            g.gfql([n({"obj": predicate()})], engine="polars")

        assert caught.value.code == ErrorCode.E302
        assert caught.value.context["field"] == "obj"
        assert "Object" in caught.value.context["column_type"]


@pytest.mark.parametrize("empty", [False, True])
def test_membership_on_object_column(empty):
    from graphistry import n, is_in
    from graphistry.compute.exceptions import ErrorCode, GFQLSchemaError

    g = _object_column_graph([], []) if empty else _object_column_graph(
        [1, 2], [object(), "a"]
    )

    if empty:
        assert g.gfql([n({"obj": ["a"]})], engine="polars")._nodes.height == 0
        assert g.gfql([n({"obj": is_in(["a"])})], engine="polars")._nodes.height == 0
    else:
        for value in (["a"], [1], is_in(["a"])):
            with pytest.raises(GFQLSchemaError) as caught:
                g.gfql([n({"obj": value})], engine="polars")
            assert caught.value.code == ErrorCode.E302
            assert caught.value.context["field"] == "obj"
            assert "Object" in caught.value.context["column_type"]


@pytest.mark.parametrize("empty", [False, True])
def test_all_of_comparison_on_object_column(empty):
    """An all_of() that wraps a comparison follows the same rule as the bare comparison."""
    from graphistry import n
    from graphistry.compute.exceptions import ErrorCode, GFQLSchemaError
    from graphistry.compute.predicates.logical import all_of

    g = _object_column_graph([], []) if empty else _object_column_graph(
        [1, 2], [object(), "a"]
    )
    predicate = all_of(graphistry.gt(1), graphistry.lt(3))

    if empty:
        assert g.gfql([n({"obj": predicate})], engine="polars")._nodes.height == 0
    else:
        with pytest.raises(GFQLSchemaError) as caught:
            g.gfql([n({"obj": predicate})], engine="polars")
        assert caught.value.code == ErrorCode.E302
        assert caught.value.context["field"] == "obj"
        assert "Object" in caught.value.context["column_type"]


@pytest.mark.parametrize("direction,seed", [
    ("forward", 1),
    ("reverse", 2),
    ("undirected", 1),
])
@pytest.mark.parametrize("max_hops", [1, 2])
def test_polars_hop_min_hops_zero_wavefront_keeps_start_node(direction, seed, max_hops):
    """#3059: min_hops=0 wavefront keeps unreached start nodes as null-attribute stubs like pandas."""
    nodes = pd.DataFrame({"id": [0, 1, 2], "k": ["x", "y", "z"]})
    edges = pd.DataFrame({"s": [1, 0], "d": [0, 2]})
    g_pd = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    g_pl = graphistry.nodes(pl.from_pandas(nodes), "id").edges(pl.from_pandas(edges), "s", "d")
    seed_pd = nodes[nodes["id"] == seed]
    seed_pl = pl.from_pandas(seed_pd)

    gp = g_pd.hop(seed_pd, min_hops=0, max_hops=max_hops, direction=direction,
                  return_as_wave_front=True, engine="pandas")
    gl = g_pl.hop(seed_pl, min_hops=0, max_hops=max_hops, direction=direction,
                  return_as_wave_front=True, engine="polars")

    assert _node_set(gp) == _node_set(gl)
    assert seed in _node_set(gl)
    assert _edge_set(gp) == _edge_set(gl)
    assert _node_attrs_hop(gp) == _node_attrs_hop(gl)


@pytest.mark.parametrize("direction", ["forward", "reverse", "undirected"])
@pytest.mark.parametrize("max_hops", [1, 2])
def test_polars_hop_min_hops_zero_cycle_seed_attrs_match_pandas(direction, max_hops):
    """#3059: on 1<->0, max_hops=1 leaves seed unreached (null attrs) while max_hops=2 re-enters (full attrs)."""
    nodes = pd.DataFrame({"id": [0, 1], "k": ["x", "y"]})
    edges = pd.DataFrame({"s": [1, 0], "d": [0, 1]})
    g_pd = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    g_pl = graphistry.nodes(pl.from_pandas(nodes), "id").edges(pl.from_pandas(edges), "s", "d")
    seed_pd = nodes[nodes["id"] == 1]
    seed_pl = pl.from_pandas(seed_pd)

    gp = g_pd.hop(seed_pd, min_hops=0, max_hops=max_hops, direction=direction,
                  return_as_wave_front=True, engine="pandas")
    gl = g_pl.hop(seed_pl, min_hops=0, max_hops=max_hops, direction=direction,
                  return_as_wave_front=True, engine="polars")

    assert _node_set(gp) == _node_set(gl)
    assert _edge_set(gp) == _edge_set(gl)
    assert _node_attrs_hop(gp) == _node_attrs_hop(gl)
    expected_seed_k = "y" if max_hops == 2 else None
    assert _node_attrs_hop(gl)[1] == (expected_seed_k,)
