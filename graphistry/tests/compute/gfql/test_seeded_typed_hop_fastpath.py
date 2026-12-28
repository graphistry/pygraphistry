"""Parity + gating tests for the #1755 seeded typed-hop fast path.

Two layers close the seeded-Cypher abstraction tax on pandas:
  * native  — `_try_chain_fast_path` / `_seeded_typed_hop_pandas_cudf` accelerate
    a seeded typed 1-hop chain [n({id}), e(edge_match), n({type})];
  * cypher   — `_execute_seeded_typed_hop_fast_path` accelerates the lowered
    MATCH (m {id})-[:T]->(p) RETURN p string surface.

Both are value-identical to the full path by construction (same rows/columns;
row order and index may differ — comparisons canonicalize); these tests pin that
(fast-on vs fast-off, differential) and that the fast path actually ENGAGES for
the accelerated shapes and DECLINES (falls through) for everything else,
including full-path side-channels (policy hooks, same-path WHERE, OPTIONAL
null rows, WITH..MATCH carried seeds, list-`labels` columns, null ids).
"""
import numpy as np
import pandas as pd
import pytest

import graphistry
from graphistry.compute.ast import n, e_forward, e_reverse
import graphistry.compute.chain as chain_mod
import graphistry.compute.chain_specializations.hotpaths as hot
import graphistry.compute.gfql_unified as gfql_unified



def _patch_index_rows(monkeypatch, name, fn):
    """Patch a chain_fast_paths index helper everywhere the lanes bind it."""
    import graphistry.compute.chain_fast_paths as cfp
    import graphistry.compute.chain_specializations.hotpaths as eager_hot
    import graphistry.compute.gfql.lazy.engine.polars.chain_specializations.hotpaths as polars_hot
    for mod in (cfp, eager_hot, polars_hot):
        monkeypatch.setattr(mod, name, fn)

def _graph(n_persons=1500, n_messages=6000, seed=0):
    """Message -> Person HAS_CREATOR graph (the #1755 probe shape). `age` is only
    on Person rows, so the concatenated node frame carries a float `age` column
    with NaN on Messages — exercising mixed dtypes through the projection."""
    rng = np.random.default_rng(seed)
    persons = pd.DataFrame({
        "id": np.arange(n_persons), "type": "Person",
        "age": rng.integers(20, 60, n_persons),
    })
    messages = pd.DataFrame({"id": np.arange(n_persons, n_persons + n_messages), "type": "Message"})
    ndf = pd.concat([persons, messages], ignore_index=True)
    edf = pd.DataFrame({
        "src": np.arange(n_persons, n_persons + n_messages),
        "dst": rng.integers(0, n_persons, n_messages),
        "type": "HAS_CREATOR",
    })
    return graphistry.nodes(ndf, "id").edges(edf, "src", "dst"), n_persons


def _canon_nodes(res):
    nodes = res._nodes
    df = nodes.to_pandas() if hasattr(nodes, "to_pandas") else pd.DataFrame(nodes)
    cols = sorted(str(c) for c in df.columns)
    df.columns = [str(c) for c in df.columns]
    return df.sort_values(cols).reset_index(drop=True)[cols] if cols else df


def _engine_graph(engine):
    """Build the probe graph in the requested engine (cuDF skips if unavailable)."""
    g, P = _graph()
    if engine == "pandas":
        return g, P
    if engine == "cudf":
        cudf = pytest.importorskip("cudf")
        return graphistry.nodes(
            cudf.from_pandas(pd.DataFrame(g._nodes)), "id"
        ).edges(cudf.from_pandas(pd.DataFrame(g._edges)), "src", "dst"), P
    raise ValueError(engine)


def _run_diff(g, engine, query, fast):
    """Run `query` with BOTH seeded fast paths (native + cypher) either live or
    forced-off, so a single differential asserts fast==full for any shape/engine."""
    real_native = chain_mod._try_chain_fast_path
    real_cyp = gfql_unified._execute_seeded_typed_hop_fast_path
    try:
        if not fast:
            chain_mod._try_chain_fast_path = lambda *a, **k: None
            gfql_unified._execute_seeded_typed_hop_fast_path = lambda *a, **k: None
        return g.gfql(query, engine=engine)
    finally:
        chain_mod._try_chain_fast_path = real_native
        gfql_unified._execute_seeded_typed_hop_fast_path = real_cyp


def _oracle_creators(g, seed):
    """INDEPENDENT ground truth (NOT via the query engine): the Person ids that
    are HAS_CREATOR destinations of the seeded Message. Computed directly from
    the raw edge/node frames with plain pandas boolean masks, so it cannot share
    a bug with either the fast path or the full chain path."""
    edf = g._edges
    ndf = g._nodes
    creator_ids = edf.loc[
        (edf["src"] == seed) & (edf["type"] == "HAS_CREATOR"), "dst"
    ].tolist()
    # restrict to Person-typed endpoints (the typed n({type:Person}) filter)
    person_ids = set(ndf.loc[ndf["type"] == "Person", "id"].tolist())
    return sorted(cid for cid in creator_ids if cid in person_ids)


# ---------------------------------------------------------------------------
# native seeded typed hop  ([n({id}), e(edge_match), n({type})])
# ---------------------------------------------------------------------------

class TestNativeSeededTypedHop:
    def _run(self, g, ops, force_full):
        real = chain_mod._try_chain_fast_path
        try:
            if force_full:
                chain_mod._try_chain_fast_path = lambda *a, **k: None
            return g.gfql(ops, engine="pandas")
        finally:
            chain_mod._try_chain_fast_path = real

    @pytest.mark.parametrize("ops_name", ["typed_creator", "typed_person", "typed_reverse"])
    def test_parity_fast_vs_full(self, ops_name):
        g, P = _graph()
        seed = P + 42
        ops = {
            "typed_creator": [n({"id": seed}), e_forward(edge_match={"type": "HAS_CREATOR"}), n()],
            "typed_person": [n({"id": seed}), e_forward(edge_match={"type": "HAS_CREATOR"}), n({"type": "Person"})],
            "typed_reverse": [n({"type": "Person"}), e_reverse(edge_match={"type": "HAS_CREATOR"}), n({"id": seed})],
        }[ops_name]
        fast = self._run(g, ops, force_full=False)
        full = self._run(g, ops, force_full=True)
        pd.testing.assert_frame_equal(_canon_nodes(fast), _canon_nodes(full))

    @pytest.mark.route_engaged("native-fast")
    def test_fast_path_engages_on_typed_hop(self, monkeypatch):
        g, P = _graph()
        seed = P + 42
        hits = {"n": 0}
        real = hot._seeded_typed_hop_pandas_cudf

        def spy(*a, **k):
            r = real(*a, **k)
            if r is not None:
                hits["n"] += 1
            return r

        monkeypatch.setattr(hot, "_seeded_typed_hop_pandas_cudf", spy)
        g.gfql([n({"id": seed}), e_forward(edge_match={"type": "HAS_CREATOR"}), n({"type": "Person"})], engine="pandas")
        assert hits["n"] >= 1

    def test_independent_oracle_values(self):
        """Falsifiability (a): the returned Person must be the ACTUAL creator,
        hand-computed from raw frames — not merely fast==full (both could share
        a bug). Pins VALUES, not just self-consistency."""
        g, P = _graph()
        seed = P + 42
        oracle = _oracle_creators(g, seed)
        assert len(oracle) >= 1, "probe seed must have >=1 Person creator"
        res = g.gfql(
            [n({"id": seed}), e_forward(edge_match={"type": "HAS_CREATOR"}), n({"type": "Person"})],
            engine="pandas",
        )
        got = sorted(pd.DataFrame(res._nodes)["id"].tolist())
        # native chain _nodes = the UNION of all bound path endpoints: the seed
        # Message (n0) AND its Person creators (n2). The oracle is that union.
        expected = sorted(set(oracle) | {seed})
        assert got == expected, f"fast path returned {got}, oracle says {expected}"

    def test_numpy_helper_declines_predicate_and_undirected(self):
        from graphistry.compute.predicates.numeric import gt
        g, P = _graph()
        node, src, dst = "id", "src", "dst"
        # predicate (non-scalar) edge filter -> decline
        assert hot._seeded_typed_hop_pandas_cudf(
            g.materialize_nodes(), n({"id": P + 1}), n(), e_forward(edge_match={"type": gt(0)}),
            src, dst, node, "forward") is None
        # undirected -> decline
        assert hot._seeded_typed_hop_pandas_cudf(
            g.materialize_nodes(), n({"id": P + 1}), n(), e_forward(),
            src, dst, node, "undirected") is None

    @pytest.mark.parametrize("ops_name,reason", [
        ("two_hop", "multi-hop chain, not a single hop"),
        ("node_predicate", "non-scalar (predicate) node filter"),
    ])
    def test_native_declines_and_stays_correct(self, ops_name, reason, monkeypatch):
        from graphistry.compute.predicates.numeric import gt
        g, P = _graph()
        seed = P + 42
        ops = {
            "two_hop": [n({"id": seed}), e_forward(edge_match={"type": "HAS_CREATOR"}), n(), e_reverse(), n()],
            "node_predicate": [n({"id": seed}), e_forward(edge_match={"type": "HAS_CREATOR"}), n({"age": gt(0)})],
        }[ops_name]
        hits = {"n": 0}
        real = hot._seeded_typed_hop_pandas_cudf

        def spy(*a, **k):
            r = real(*a, **k)
            if r is not None:
                hits["n"] += 1
            return r

        monkeypatch.setattr(hot, "_seeded_typed_hop_pandas_cudf", spy)
        fast = g.gfql(ops, engine="pandas")
        monkeypatch.undo()
        chain_mod._try_chain_fast_path, saved = (lambda *a, **k: None), chain_mod._try_chain_fast_path
        try:
            full = g.gfql(ops, engine="pandas")
        finally:
            chain_mod._try_chain_fast_path = saved
        assert hits["n"] == 0, f"numpy fast path must decline {reason}"
        pd.testing.assert_frame_equal(_canon_nodes(fast), _canon_nodes(full))


# ---------------------------------------------------------------------------
# cypher surface  (MATCH (m {id})-[:T]->(p) RETURN p)
# ---------------------------------------------------------------------------

class TestCypherSeededTypedHop:
    def _run(self, g, cy, force_full):
        real = gfql_unified._execute_seeded_typed_hop_fast_path
        try:
            if force_full:
                gfql_unified._execute_seeded_typed_hop_fast_path = lambda *a, **k: None
            return g.gfql(cy, engine="pandas")
        finally:
            gfql_unified._execute_seeded_typed_hop_fast_path = real

    @pytest.mark.parametrize("label", ["p:Person", "p"])
    def test_parity_return_p(self, label):
        g, P = _graph()
        seed = P + 42
        cy = f"MATCH (m:Message {{id: {seed}}})-[:HAS_CREATOR]->({label}) RETURN p"
        fast = self._run(g, cy, force_full=False)
        full = self._run(g, cy, force_full=True)
        pd.testing.assert_frame_equal(_canon_nodes(fast), _canon_nodes(full))

    def test_parity_no_match(self):
        g, P = _graph()
        cy = "MATCH (m:Message {id: 999999})-[:HAS_CREATOR]->(p:Person) RETURN p"
        fast = self._run(g, cy, force_full=False)
        full = self._run(g, cy, force_full=True)
        pd.testing.assert_frame_equal(_canon_nodes(fast), _canon_nodes(full))

    def test_independent_oracle_values(self):
        """Falsifiability (a) on the cypher surface: the p-rows returned by the
        lowered MATCH ... RETURN p must be exactly the hand-computed creators."""
        g, P = _graph()
        seed = P + 42
        oracle = _oracle_creators(g, seed)
        assert len(oracle) >= 1
        res = g.gfql(
            f"MATCH (m:Message {{id: {seed}}})-[:HAS_CREATOR]->(p:Person) RETURN p",
            engine="pandas",
        )
        df = pd.DataFrame(res._nodes)
        # RETURN p prefixes projected columns with the alias; find the id column.
        id_col = "p.id" if "p.id" in df.columns else "id"
        got = sorted(df[id_col].tolist())
        assert got == oracle, f"cypher fast path returned {got}, oracle says {oracle}"

    @pytest.mark.route_engaged("cypher-fast")
    def test_fast_path_engages_on_seeded_return(self, monkeypatch):
        g, P = _graph()
        seed = P + 42
        hits = {"n": 0}
        real = gfql_unified._execute_seeded_typed_hop_fast_path

        def spy(*a, **k):
            r = real(*a, **k)
            if r is not None:
                hits["n"] += 1
            return r

        monkeypatch.setattr(gfql_unified, "_execute_seeded_typed_hop_fast_path", spy)
        g.gfql(f"MATCH (m:Message {{id: {seed}}})-[:HAS_CREATOR]->(p:Person) RETURN p", engine="pandas")
        assert hits["n"] >= 1

    @pytest.mark.route_engaged("cypher-fast")
    def test_fast_path_engages_on_the_bag_lowering_of_a_property_return(self, monkeypatch):
        """A property RETURN lowers to the multiplicity-preserving ``rows(binding_ops=...)``
        form. The fast path must still engage there: declining would be value-correct but
        would drop this shape (LDBC IS5) back onto the general lane."""
        g, P = _graph()
        seed = P + 42
        hits = {"n": 0}
        real = gfql_unified._execute_seeded_typed_hop_fast_path

        def spy(*a, **k):
            r = real(*a, **k)
            if r is not None:
                hits["n"] += 1
            return r

        monkeypatch.setattr(gfql_unified, "_execute_seeded_typed_hop_fast_path", spy)
        g.gfql(
            f"MATCH (m:Message {{id: {seed}}})-[:HAS_CREATOR]->(p:Person) RETURN p.age AS age",
            engine="pandas",
        )
        assert hits["n"] >= 1

    @pytest.mark.parametrize("engine", ["pandas", "polars", "cudf"])
    def test_parallel_edges_keep_their_row_through_the_fast_path(self, engine):
        """Two parallel seed->dest edges are two openCypher rows. The reduction's
        destination-node dedup must not eat one, on either the property lowering or
        the whole-entity one."""
        pytest.importorskip(engine) if engine != "pandas" else None
        nodes = pd.DataFrame({"id": [0, 1], "type": ["Message", "Person"]})
        edges = pd.DataFrame({"src": [0, 0], "dst": [1, 1], "type": ["HAS_CREATOR"] * 2})
        if engine == "polars":
            import polars as pl
            g = graphistry.nodes(pl.from_pandas(nodes), "id").edges(pl.from_pandas(edges), "src", "dst")
        elif engine == "cudf":
            import cudf
            g = graphistry.nodes(cudf.from_pandas(nodes), "id").edges(cudf.from_pandas(edges), "src", "dst")
        else:
            g = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
        q = "MATCH (m {id: 0})-[:HAS_CREATOR]->(p) RETURN p.id AS pid"
        got = _canon_nodes(g.gfql(q, engine=engine))
        assert got["pid"].tolist() == [1, 1]

    @pytest.mark.route_engaged("cypher-fast")
    def test_cross_alias_field_projection_engages_with_parity(self):
        """RETURN m.id, p.age projects from BOTH aliases: one row per matched edge, the
        seed side looked up from the seed rows the reduction already holds."""
        g, P = _graph()
        seed = P + 42
        cy = f"MATCH (m:Message {{id: {seed}}})-[:HAS_CREATOR]->(p:Person) RETURN m.id AS mid, p.age AS age"
        real = gfql_unified._execute_seeded_typed_hop_fast_path
        hits = {"n": 0}

        def spy(*a, **k):
            r = real(*a, **k)
            if r is not None:
                hits["n"] += 1
            return r

        gfql_unified._execute_seeded_typed_hop_fast_path = spy
        try:
            fast = g.gfql(cy, engine="pandas")
        finally:
            gfql_unified._execute_seeded_typed_hop_fast_path = real
        full = self._run(g, cy, force_full=True)
        assert hits["n"] == 1, "fast path must engage for a two-alias property projection"
        pd.testing.assert_frame_equal(_canon_nodes(fast), _canon_nodes(full))
        assert _canon_nodes(fast)["mid"].tolist() == [seed] * len(_oracle_creators(g, seed))

    @pytest.mark.parametrize("cy_tmpl,reason", [
        ("MATCH (m:Message {{id: {s}}})-[:HAS_CREATOR]->(p:Person) RETURN m, p", "multi-alias"),
        ("MATCH (m:Message {{id: {s}}})-[:HAS_CREATOR]->(p:Person) RETURN m", "return source"),
        ("MATCH (p:Person)<-[:HAS_CREATOR]-(m:Message {{id: {s}}}) RETURN p", "reverse (seed on return node)"),
        # variable-length edges are one ASTEdge but multiple hops — must decline or
        # the 1-hop reduction silently truncates (regressed polars varlen parity).
        ("MATCH (m:Message {{id: {s}}})-[:HAS_CREATOR*1..2]->(p) RETURN p", "varlen range hop"),
        ("MATCH (m:Message {{id: {s}}})-[*1..2]->(p) RETURN p", "varlen untyped hop"),
    ])
    def test_declines_and_stays_correct(self, cy_tmpl, reason):
        g, P = _graph()
        seed = P + 42
        cy = cy_tmpl.format(s=seed)
        real = gfql_unified._execute_seeded_typed_hop_fast_path
        hits = {"n": 0}

        def spy(*a, **k):
            r = real(*a, **k)
            if r is not None:
                hits["n"] += 1
            return r

        gfql_unified._execute_seeded_typed_hop_fast_path = spy
        try:
            fast = g.gfql(cy, engine="pandas")
        finally:
            gfql_unified._execute_seeded_typed_hop_fast_path = real
        full = self._run(g, cy, force_full=True)
        assert hits["n"] == 0, f"fast path must decline {reason}"
        pd.testing.assert_frame_equal(_canon_nodes(fast), _canon_nodes(full))


# ---------------------------------------------------------------------------
# Differential fast-vs-full sweep across shapes × engines
# ---------------------------------------------------------------------------

class TestSeededFastPathDifferentialSweep:
    """Broad fast-vs-full byte-parity across a matrix of seeded shapes × engines.

    Answers the coverage question: is every ENGAGED shape verified through BOTH
    the fast path and the full path, on every supported engine (pandas + cuDF)?
    This complements the ~1114 implicit DECLINE-path exercises the cypher
    conformance suite already drives through `_execute_seeded_typed_hop_fast_path`
    (real queries that fall through and still return correct values). Here we pin
    the ENGAGED shapes byte-identical fast-vs-full so the specialization can never
    silently diverge from the general path on any covered engine."""

    SHAPES = {
        "native_typed": lambda s: [n({"id": s}), e_forward(edge_match={"type": "HAS_CREATOR"}), n({"type": "Person"})],
        "native_untyped": lambda s: [n({"id": s}), e_forward(), n()],
        "native_reverse": lambda s: [n({"type": "Person"}), e_reverse(edge_match={"type": "HAS_CREATOR"}), n({"id": s})],
        "native_type_src": lambda s: [n({"type": "Message"}), e_forward(edge_match={"type": "HAS_CREATOR"}), n({"type": "Person"})],
        "cypher_p_labelled": lambda s: f"MATCH (m:Message {{id: {s}}})-[:HAS_CREATOR]->(p:Person) RETURN p",
        "cypher_p_unlabelled": lambda s: f"MATCH (m:Message {{id: {s}}})-[:HAS_CREATOR]->(p) RETURN p",
        "cypher_no_match": lambda s: "MATCH (m:Message {id: 9999999})-[:HAS_CREATOR]->(p:Person) RETURN p",
    }

    @pytest.mark.parametrize("engine", ["pandas", "cudf"])
    @pytest.mark.parametrize("shape", list(SHAPES))
    def test_fast_vs_full_parity(self, engine, shape):
        g, P = _engine_graph(engine)
        query = self.SHAPES[shape](P + 42)
        fast = _run_diff(g, engine, query, fast=True)
        full = _run_diff(g, engine, query, fast=False)
        pd.testing.assert_frame_equal(_canon_nodes(fast), _canon_nodes(full))

    @pytest.mark.parametrize("engine", ["pandas", "cudf"])
    def test_engaged_shapes_match_independent_oracle(self, engine):
        """The two headline engaged shapes must equal the hand-computed creator set
        (native = {seed} ∪ creators; cypher RETURN p = creators) on each engine —
        not merely fast==full, since the full path could share a bug."""
        g, P = _engine_graph(engine)
        pd_g, _ = _graph()  # pandas twin for the independent oracle
        seed = P + 42
        oracle = _oracle_creators(pd_g, seed)
        assert len(oracle) >= 1
        native = _run_diff(g, engine, self.SHAPES["native_typed"](seed), fast=True)
        got_native = sorted(_canon_nodes(native)["id"].tolist())
        assert got_native == sorted(set(oracle) | {seed})
        cyp = _run_diff(g, engine, self.SHAPES["cypher_p_labelled"](seed), fast=True)
        cdf = _canon_nodes(cyp)
        idc = "p.id" if "p.id" in cdf.columns else "id"
        assert sorted(cdf[idc].tolist()) == oracle


# ---------------------------------------------------------------------------
# side-channel decline gates + semantics parity (review-skill blockers, wave 2026-07-21)
# ---------------------------------------------------------------------------

class TestFastPathSideChannelGates:
    """Each test pins a shape where ENGAGING the fast path was empirically proven
    to diverge from the full path (probes in plans/review-pr-1759/): the fix is
    to decline (or match semantics exactly), and these lock that in."""

    def _canon_edges(self, res):
        edges = res._edges
        df = edges.to_pandas() if hasattr(edges, "to_pandas") else pd.DataFrame(edges)
        cols = sorted(str(c) for c in df.columns)
        df.columns = [str(c) for c in df.columns]
        return df.sort_values(cols).reset_index(drop=True)[cols] if cols else df

    def test_labels_column_precedence(self):
        """label__X must follow resolve_filter_column: `labels` (list containment)
        wins over `type` — the fast path's type-equality shortcut must decline."""
        ndf = pd.DataFrame({
            "id": [0, 1],
            "type": ["Person", "Person"],
            "labels": [["Admin"], ["Person"]],  # containment says only id=1 is a Person
        })
        edf = pd.DataFrame({"src": [0], "dst": [1], "type": ["KNOWS"]})
        g = graphistry.nodes(ndf, "id").edges(edf, "src", "dst")
        q = "MATCH (m {id: 0})-[{type:'KNOWS'}]->(p:Person) RETURN p"
        fast = _canon_nodes(_run_diff(g, "pandas", q, fast=True))
        full = _canon_nodes(_run_diff(g, "pandas", q, fast=False))
        pd.testing.assert_frame_equal(fast, full)

    def test_null_ids_never_link(self):
        """NaN node id + NaN edge endpoint: pandas .isin matches NaN<->NaN but the
        full pipeline's joins never link null keys — nodes AND edges must agree."""
        ndf = pd.DataFrame({"id": [0.0, 1.0, np.nan],
                            "type": ["Person", "Message", "Message"]})
        edf = pd.DataFrame({"src": [1.0, np.nan], "dst": [0.0, 0.0],
                            "type": ["HAS_CREATOR", "HAS_CREATOR"]})
        g = graphistry.nodes(ndf, "id").edges(edf, "src", "dst")
        ops = [n({"type": "Message"}), e_forward(edge_match={"type": "HAS_CREATOR"}),
               n({"type": "Person"})]
        fast_r = _run_diff(g, "pandas", ops, fast=True)
        full_r = _run_diff(g, "pandas", ops, fast=False)
        pd.testing.assert_frame_equal(_canon_nodes(fast_r), _canon_nodes(full_r))
        pd.testing.assert_frame_equal(self._canon_edges(fast_r), self._canon_edges(full_r))

    def test_policy_hooks_not_skipped(self):
        """A policy dict must force the full path so pre/post hooks fire."""
        g, P = _graph()
        seed = P + 7
        fired = []

        def hook(ctx):
            fired.append(ctx.get("phase", "?"))
            return None
        q = f"MATCH (m {{id: {seed}}})-[{{type:'HAS_CREATOR'}}]->(p {{type:'Person'}}) RETURN p"
        policy = {"prechain": hook, "postchain": hook}
        r_pol = g.gfql(q, engine="pandas", policy=policy)
        assert fired, "policy hooks must fire (fast path must decline under policy)"
        r_nopol = g.gfql(q, engine="pandas")
        pd.testing.assert_frame_equal(_canon_nodes(r_pol), _canon_nodes(r_nopol))

    def test_same_path_where_not_dropped(self):
        """WHERE p.id < m.id (same-path cross-alias) must not be silently dropped."""
        ndf = pd.DataFrame({"id": [0, 1, 2], "type": ["Message", "Person", "Person"],
                            "age": [np.nan, 31.0, 32.0]})
        edf = pd.DataFrame({"src": [0, 0], "dst": [1, 2], "type": ["T", "T"]})
        g = graphistry.nodes(ndf, "id").edges(edf, "src", "dst")
        q = "MATCH (m {id: 0})-[{type:'T'}]->(p {type:'Person'}) WHERE p.id > m.id + 1 RETURN p"
        fast = _canon_nodes(_run_diff(g, "pandas", q, fast=True))
        full = _canon_nodes(_run_diff(g, "pandas", q, fast=False))
        pd.testing.assert_frame_equal(fast, full)

    def test_optional_match_null_row(self):
        """No-match OPTIONAL MATCH returns the openCypher null row, not empty."""
        ndf = pd.DataFrame({"id": [0, 1], "type": ["Message", "Person"]})
        edf = pd.DataFrame({"src": [0], "dst": [1], "type": ["OTHER"]})
        g = graphistry.nodes(ndf, "id").edges(edf, "src", "dst")
        q = "OPTIONAL MATCH (m {id: 0})-[{type:'MISSING'}]->(p {type:'Person'}) RETURN p"
        fast = _canon_nodes(_run_diff(g, "pandas", q, fast=True))
        full = _canon_nodes(_run_diff(g, "pandas", q, fast=False))
        pd.testing.assert_frame_equal(fast, full)

    def test_with_match_reentry_carried_seeds(self):
        """WITH..MATCH reentry hands carried seeds via start_nodes; the fast path
        deriving its seed from the filter alone would silently widen the seed set.
        Node 0 is excluded by the WITH but matches the reentry filter and has a
        LIKES edge -> divergence unless the fast path declines."""
        ndf = pd.DataFrame({"id": [0, 1, 2, 10, 11, 13],
                            "kind": ["person"] * 3 + ["post"] * 3})
        edf = pd.DataFrame({"src": [0, 0, 1, 2, 0], "dst": [1, 2, 10, 11, 13],
                            "type": ["KNOWS", "KNOWS", "LIKES", "LIKES", "LIKES"]})
        g = graphistry.nodes(ndf, "id").edges(edf, "src", "dst")
        q = ("MATCH (p {id:0})-[{type:'KNOWS'}]->(a) WITH a "
             "MATCH (a {kind:'person'})-[{type:'LIKES'}]->(b) RETURN b")
        fast = _canon_nodes(_run_diff(g, "pandas", q, fast=True))
        full = _canon_nodes(_run_diff(g, "pandas", q, fast=False))
        pd.testing.assert_frame_equal(fast, full)
        assert sorted(fast["b.id"].tolist()) == [10, 11]


# ---------------------------------------------------------------------------
# polars cypher surface  (#1755 generalization: MATCH (m {id})-[:T]->(p) RETURN p)
# ---------------------------------------------------------------------------

class TestCypherSeededTypedHopPolars:
    """The seeded cypher fast path also covers polars via _seeded_typed_return_dst_polars
    (dispatched from _execute_seeded_typed_hop_fast_path for Engine.POLARS/POLARS_GPU).
    Same differential-parity + independent-oracle + decline bar as the pandas class."""

    def _pl_graph(self):
        pl = pytest.importorskip("polars")
        g, P = _graph()
        gp = graphistry.nodes(pl.from_pandas(pd.DataFrame(g._nodes)), "id").edges(
            pl.from_pandas(pd.DataFrame(g._edges)), "src", "dst")
        return gp, P, g  # g (pandas) reused for the independent oracle

    def _run(self, g, cy, force_full):
        real = gfql_unified._execute_seeded_typed_hop_fast_path
        try:
            if force_full:
                gfql_unified._execute_seeded_typed_hop_fast_path = lambda *a, **k: None
            return g.gfql(cy, engine="polars")
        finally:
            gfql_unified._execute_seeded_typed_hop_fast_path = real

    @pytest.mark.parametrize("label", ["p:Person", "p"])
    def test_parity_return_p(self, label):
        gp, P, _ = self._pl_graph()
        seed = P + 42
        cy = f"MATCH (m:Message {{id: {seed}}})-[:HAS_CREATOR]->({label}) RETURN p"
        fast = self._run(gp, cy, force_full=False)
        full = self._run(gp, cy, force_full=True)
        pd.testing.assert_frame_equal(_canon_nodes(fast), _canon_nodes(full))

    def test_independent_oracle_values(self):
        gp, P, g_pd = self._pl_graph()
        seed = P + 42
        oracle = _oracle_creators(g_pd, seed)
        assert len(oracle) >= 1
        res = self._run(gp, f"MATCH (m:Message {{id: {seed}}})-[:HAS_CREATOR]->(p:Person) RETURN p", force_full=False)
        df = _canon_nodes(res)
        id_col = "p.id" if "p.id" in df.columns else "id"
        assert sorted(df[id_col].tolist()) == oracle

    @pytest.mark.route_engaged("cypher-fast")
    def test_fast_path_engages(self, monkeypatch):
        gp, P, _ = self._pl_graph()
        seed = P + 42
        hits = {"n": 0}
        real = gfql_unified._execute_seeded_typed_hop_fast_path

        def spy(*a, **k):
            r = real(*a, **k)
            if r is not None:
                hits["n"] += 1
            return r

        monkeypatch.setattr(gfql_unified, "_execute_seeded_typed_hop_fast_path", spy)
        gp.gfql(f"MATCH (m:Message {{id: {seed}}})-[:HAS_CREATOR]->(p:Person) RETURN p", engine="polars")
        assert hits["n"] >= 1

    # Only shapes the full polars path can itself render (polars declines
    # multi-entity/field whole-row RETURN by design — those aren't a parity
    # target). Variable-length is the shape the fast path must decline (the bug
    # this generalization inherited from the pandas path).
    @pytest.mark.parametrize("cy_tmpl,reason", [
        ("MATCH (m:Message {{id: {s}}})-[:HAS_CREATOR*1..2]->(p) RETURN p", "varlen range hop"),
        ("MATCH (m:Message {{id: {s}}})-[*1..2]->(p) RETURN p", "varlen untyped hop"),
    ])
    def test_declines_and_stays_correct(self, cy_tmpl, reason):
        gp, P, _ = self._pl_graph()
        seed = P + 42
        cy = cy_tmpl.format(s=seed)
        real = gfql_unified._execute_seeded_typed_hop_fast_path
        hits = {"n": 0}

        def spy(*a, **k):
            r = real(*a, **k)
            if r is not None:
                hits["n"] += 1
            return r

        gfql_unified._execute_seeded_typed_hop_fast_path = spy
        try:
            fast = gp.gfql(cy, engine="polars")
        finally:
            gfql_unified._execute_seeded_typed_hop_fast_path = real
        full = self._run(gp, cy, force_full=True)
        assert hits["n"] == 0, f"polars fast path must decline {reason}"
        pd.testing.assert_frame_equal(_canon_nodes(fast), _canon_nodes(full))


# ---------------------------------------------------------------------------
# polars-specific decline gates (review-skill wave 2026-07-21, #1760)
# ---------------------------------------------------------------------------

class TestPolarsFastPathGates:
    def _q(self, seed):
        return f"MATCH (m {{id: {seed}}})-[{{type:'HAS_CREATOR'}}]->(p {{type:'Person'}}) RETURN p"

    def test_lazyframe_declines_not_crashes(self):
        """A LazyFrame-backed graph must decline (full path), not AttributeError."""
        pl = pytest.importorskip("polars")
        from graphistry.compute.gfql.lazy.engine.polars.chain_specializations.hotpaths import _seeded_typed_return_dst_polars
        from graphistry.compute.ast import ASTNode, ASTEdge
        g, P = _graph()
        lazy_g = graphistry.nodes(
            pl.from_pandas(pd.DataFrame(g._nodes)).lazy(), "id"
        ).edges(pl.from_pandas(pd.DataFrame(g._edges)).lazy(), "src", "dst")
        r = _seeded_typed_return_dst_polars(
            lazy_g, n({"id": P + 1}), n({"type": "Person"}),
            e_forward(edge_match={"type": "HAS_CREATOR"}),
            "src", "dst", "id", "forward")
        assert r is None

    def test_mixed_engine_frames_decline(self):
        """polars nodes + pandas edges (or vice versa) must decline at dispatch."""
        pl = pytest.importorskip("polars")
        g, P = _graph()
        mixed = graphistry.nodes(
            pl.from_pandas(pd.DataFrame(g._nodes)), "id"
        ).edges(pd.DataFrame(g._edges), "src", "dst")
        hits = {"n": 0}
        real = gfql_unified._execute_seeded_typed_hop_fast_path

        def spy(*a, **k):
            r = real(*a, **k)
            hits["n"] += 1 if r is not None else 0
            return r
        gfql_unified._execute_seeded_typed_hop_fast_path = spy
        try:
            mixed.gfql(self._q(P + 1), engine="polars")
        except Exception:
            pass  # full path may or may not support mixed frames; no crash IN the fast path
        finally:
            gfql_unified._execute_seeded_typed_hop_fast_path = real
        assert hits["n"] == 0, "fast path must not engage on mixed-engine frames"

    def test_polars_labels_column_precedence(self):
        """label__X on a polars graph with BOTH labels+type columns: decline to the
        full path (labels list-containment wins over type equality)."""
        pl = pytest.importorskip("polars")
        ndf = pd.DataFrame({
            "id": [0, 1], "type": ["Person", "Person"],
            "labels": [["Admin"], ["Person"]],
        })
        edf = pd.DataFrame({"src": [0], "dst": [1], "type": ["KNOWS"]})
        gp = graphistry.nodes(pl.from_pandas(ndf), "id").edges(pl.from_pandas(edf), "src", "dst")
        gpd = graphistry.nodes(ndf, "id").edges(edf, "src", "dst")
        q = "MATCH (m {id: 0})-[{type:'KNOWS'}]->(p:Person) RETURN p"
        got = _canon_nodes(_run_diff(gp, "polars", q, fast=True))
        oracle = _canon_nodes(_run_diff(gpd, "pandas", q, fast=False))
        assert got["p.id"].tolist() == oracle["p.id"].tolist()

    def test_polars_null_ids_never_link(self):
        """Null seed/node ids must not link via is_in membership on polars."""
        pl = pytest.importorskip("polars")
        ndf = pl.DataFrame({"id": [0, 1, None], "kind": ["person", "post", "post"]})
        edf = pl.DataFrame({"src": [0, None], "dst": [1, 1], "type": ["T", "T"]})
        gp = graphistry.nodes(ndf, "id").edges(edf, "src", "dst")
        q = "MATCH (m {kind:'person'})-[{type:'T'}]->(p {kind:'post'}) RETURN p"
        fast = _canon_nodes(_run_diff(gp, "polars", q, fast=True))
        full = _canon_nodes(_run_diff(gp, "polars", q, fast=False))
        pd.testing.assert_frame_equal(fast, full)
        assert fast["p.id"].tolist() == [1]


# ---------------------------------------------------------------------------
# single-alias property projection (IS5 shape): RETURN p.a AS x, p.b (#1755)
# ---------------------------------------------------------------------------

class TestSeededPropertyProjection:
    """Property RETURNs lower to rows(source=alias)+select(items); the fast path
    covers the pure single-alias case and must decline everything else."""

    def _rich_graph(self):
        ndf = pd.DataFrame({
            "id": [0, 1, 2, 10, 11],
            "type": ["Person"] * 3 + ["Message"] * 2,
            "firstName": ["A", "B", "C", None, None],
            "age": [30.0, 40.0, 50.0, None, None],
        })
        edf = pd.DataFrame({"src": [10, 10, 11], "dst": [0, 1, 2],
                            "type": ["HAS_CREATOR"] * 3})
        return graphistry.nodes(ndf, "id").edges(edf, "src", "dst")

    def _diff(self, g, engine, q, expect_engage):
        hits = {"n": 0}
        real = gfql_unified._execute_seeded_typed_hop_fast_path

        def spy(*a, **k):
            r = real(*a, **k)
            hits["n"] += r is not None
            return r
        gfql_unified._execute_seeded_typed_hop_fast_path = spy
        try:
            fast = _canon_nodes(g.gfql(q, engine=engine))
        finally:
            gfql_unified._execute_seeded_typed_hop_fast_path = real
        full = _canon_nodes(_run_diff(g, engine, q, fast=False))
        pd.testing.assert_frame_equal(fast, full)
        assert bool(hits["n"]) == expect_engage, f"engaged={hits['n']} expected={expect_engage}"
        return fast

    @pytest.mark.route_engaged("cypher-fast")
    @pytest.mark.parametrize("engine", ["pandas", "polars"])
    def test_is5_shape_engages_and_matches(self, engine):
        if engine == "polars":
            pytest.importorskip("polars")
        g = self._rich_graph()
        if engine == "polars":
            import polars as pl
            g = graphistry.nodes(pl.from_pandas(pd.DataFrame(g._nodes)), "id").edges(
                pl.from_pandas(pd.DataFrame(g._edges)), "src", "dst")
        out = self._diff(
            g, engine,
            "MATCH (m:Message {id:10})-[{type:'HAS_CREATOR'}]->(p:Person) "
            "RETURN p.id AS personId, p.firstName AS firstName", True)
        assert sorted(out["personId"].tolist()) == [0, 1]

    @pytest.mark.parametrize("q,label", [
        ("MATCH (m:Message {id:10})-[{type:'HAS_CREATOR'}]->(p:Person) RETURN p, p.age", "mixed whole+prop"),
        ("MATCH (m:Message {id:10})-[{type:'HAS_CREATOR'}]->(p:Person) RETURN p.nosuch", "absent property"),
    ])
    def test_out_of_shape_declines_with_parity(self, q, label):
        g = self._rich_graph()
        try:
            self._diff(g, "pandas", q, False)
        except AssertionError:
            raise
        except Exception:
            # some shapes raise on BOTH paths (e.g. absent property) — parity of the
            # raise is asserted inside _diff via matching failures; a raise before
            # _diff's compare means fast-off also raises: verify explicitly
            import pytest as _pt
            with _pt.raises(Exception):
                _run_diff(g, "pandas", q, fast=False)


    @pytest.mark.parametrize("q,label", [
        ("MATCH (m:Message {id:10})-[{type:'HAS_CREATOR'}]->(p:Person) RETURN DISTINCT p.age", "distinct"),
        ("MATCH (m:Message {id:10})-[{type:'HAS_CREATOR'}]->(p:Person) RETURN p.age ORDER BY p.age LIMIT 1", "order/limit"),
        ("MATCH (m:Message {id:10})-[{type:'HAS_CREATOR'}]->(p:Person) RETURN m.id AS mid, p.id AS pid", "cross-alias ids"),
        ("MATCH (m:Message {id:10})-[{type:'HAS_CREATOR'}]->(p:Person) RETURN m.type AS mt, p.firstName AS f, p.age AS age", "cross-alias mixed dtypes"),
        ("MATCH (m:Message {id:10})-[{type:'HAS_CREATOR'}]->(p:Person) RETURN p.age AS age, m.id AS mid ORDER BY age LIMIT 1", "cross-alias order/limit"),
        ("MATCH (m:Message {id:10})-[{type:'HAS_CREATOR'}]->(p:Person) RETURN p.id AS a, p.id AS b", "same column twice"),
    ])
    @pytest.mark.route_engaged("cypher-fast")
    def test_canonical_projection_suffix_engages_with_parity(self, q, label):
        """DISTINCT / ORDER BY / SKIP / LIMIT after the lean projection are plain
        row-frame ops: the fast path now keeps the seeded gather and delegates the
        suffix to the canonical chain, so these shapes engage AND stay exact."""
        self._diff(self._rich_graph(), "pandas", q, True)


class TestSeededProjectionDtypeAndEdgesParity:
    """Review pins (plans/review-pr-1766/review.md): B1 int-property dtype parity
    (the full pandas path's rows-pivot upcasts non-id int/float props to float64
    and bool to object; the id prop keeps its dtype), M1 res._edges is an EMPTY
    edges frame (never None), M2 requested-vs-actual engine mismatch declines."""

    Q = ("MATCH (m:Message {id:10})-[{type:'HAS_CREATOR'}]->(p:Person) "
         "RETURN p.id AS pid, p.age AS a, p.flag AS f")

    def _typed_graph(self):
        ndf = pd.DataFrame({
            "id": [0, 1, 2, 10, 11],
            "type": ["Person"] * 3 + ["Message"] * 2,
            "age": [30, 40, 50, 0, 0],              # int64: pivot upcasts to float64
            "flag": [True, False, True, False, False],  # bool: pivot upcasts to object
            "ts": pd.to_datetime(["2020-01-01"] * 5),   # datetime: fast path declines
        })
        edf = pd.DataFrame({"src": [10, 10, 11], "dst": [0, 1, 2],
                            "type": ["HAS_CREATOR"] * 3})
        return graphistry.nodes(ndf, "id").edges(edf, "src", "dst")

    def _pl_graph(self):
        pl = pytest.importorskip("polars")
        g = self._typed_graph()
        return graphistry.nodes(pl.from_pandas(g._nodes), "id").edges(
            pl.from_pandas(g._edges), "src", "dst")

    # ------------------------------------------------------------------
    # THE PANDAS FULL PATH'S int64->float64 / bool->object UPCAST IS AN ARTIFACT.
    #
    # It comes from the rows-pivot's merges, not from Cypher. Evidence, three independent
    # sources (this is a DELIBERATE rule, not a test "fix"):
    #   1. openCypher TCK `tck/features/clauses/return/Return2.feature` scenario [2]
    #      "Returning a node property value": `CREATE ({num: 1})` / `MATCH (a) RETURN a.num`
    #      expects `1`. The TCK value grammar (`tck/README.adoc`) writes an Integer as a
    #      bare string of decimal digits and a Float "in decimal form with all present
    #      decimals", so `1.0` would be a DIFFERENT expected value.
    #   2. Neo4j (reference engine) Cypher manual: INTEGER and FLOAT are distinct property
    #      types and an INTEGER property read back is INTEGER
    #      (`valueType(n.prop)` -> "INTEGER NOT NULL").
    #   3. This repo's own POLARS full path already returns int64/bool for this exact
    #      query — only the pandas merge upcasts. So the upcast is engine-local, which is
    #      what an artifact looks like and what a semantic does not.
    # => int64/bool is the CONFORMANT result. NOT YET ALIGNED anywhere on the Cypher
    # surface (deliberately out of scope, tracked as follow-up): the pandas full path,
    # the Cypher-layer projection pinned by `test_pandas_int_bool_dtype_parity` below,
    # and (since the seeded property RETURN lowers to binding rows) the shapes the
    # Cypher fast path declines all emit the artifact, so every pandas lane agrees.

    def _fast_and_full(self, g, engine, q, expect_engage=True):
        hits = {"n": 0}
        real = gfql_unified._execute_seeded_typed_hop_fast_path

        def spy(*a, **k):
            r = real(*a, **k)
            hits["n"] += r is not None
            return r
        gfql_unified._execute_seeded_typed_hop_fast_path = spy
        try:
            fast = g.gfql(q, engine=engine)
        finally:
            gfql_unified._execute_seeded_typed_hop_fast_path = real
        full = _run_diff(g, engine, q, fast=False)
        assert bool(hits["n"]) == expect_engage, f"engaged={hits['n']} expected={expect_engage}"
        return fast, full

    @pytest.mark.route_engaged("cypher-fast")
    def test_pandas_int_bool_dtype_parity(self):
        fast, full = self._fast_and_full(self._typed_graph(), "pandas", self.Q)
        pd.testing.assert_frame_equal(_canon_nodes(fast), _canon_nodes(full))
        dt = dict(zip(fast._nodes.columns, map(str, fast._nodes.dtypes)))
        assert dt == {"pid": "int64", "a": "int64", "f": "bool"}  # source dtypes on every route (#2058)

    @pytest.mark.route_engaged("cypher-fast")
    def test_polars_int_bool_dtype_parity(self):
        pytest.importorskip("polars")
        fast, full = self._fast_and_full(self._pl_graph(), "polars", self.Q)
        assert dict(fast._nodes.schema) == dict(full._nodes.schema)
        pd.testing.assert_frame_equal(_canon_nodes(fast), _canon_nodes(full))

    def test_pandas_datetime_property_declines(self):
        """M2/dtype pin: the CYPHER seeded projection still DECLINES a datetime property,
        and the answer is still right. The declined shape no longer reaches the NATIVE
        chain fast path either — a seeded property RETURN now lowers to the
        multiplicity-preserving binding-rows form, whose kernel the native seeded reduction
        does not serve — so both sides land on the same lane and carry the same source dtypes
        (test_pandas_int_bool_dtype_parity)."""
        q = self.Q.replace("p.flag AS f", "p.ts AS t")
        fast, full = self._fast_and_full(self._typed_graph(), "pandas", q, expect_engage=False)
        pd.testing.assert_frame_equal(_canon_nodes(fast), _canon_nodes(full))

    @pytest.mark.route_engaged("cypher-fast")
    @pytest.mark.parametrize("engine", ["pandas", "polars"])
    def test_edges_empty_frame_not_none(self, engine):
        g = self._typed_graph() if engine == "pandas" else self._pl_graph()
        if engine == "polars":
            pytest.importorskip("polars")
        fast, full = self._fast_and_full(g, engine, self.Q)
        assert fast._edges is not None
        assert fast._edges.shape[0] == 0
        assert sorted(map(str, fast._edges.columns)) == sorted(map(str, full._edges.columns))
        assert full._edges.shape[0] == 0

    def test_engine_mismatch_declines(self):
        """M2 pin: a requested-vs-actual engine mismatch DECLINES the Cypher seeded
        projection, and the answer is still right. Same lane note as
        test_pandas_datetime_property_declines: the declined shape no longer reaches the
        native chain fast path, so both sides land on the binding-rows lane."""
        pytest.importorskip("polars")
        # polars frames + engine='pandas': full converts to pandas; fast must decline
        fast, full = self._fast_and_full(self._pl_graph(), "pandas", self.Q, expect_engage=False)
        assert type(fast._nodes).__module__.startswith("pandas")
        pd.testing.assert_frame_equal(_canon_nodes(fast), _canon_nodes(full))
        # pandas frames + engine='polars' (reentry direction): also declines
        fast2, full2 = self._fast_and_full(self._typed_graph(), "polars", self.Q, expect_engage=False)
        assert type(fast2._nodes).__module__ == type(full2._nodes).__module__
        pd.testing.assert_frame_equal(_canon_nodes(fast2), _canon_nodes(full2))

    @pytest.mark.route_engaged("cypher-fast")
    def test_string_dtype_property_engages_and_matches(self):
        """pandas StringDtype (explicit 'string' on pandas 2; the DEFAULT str dtype
        on pandas>=3) passes through the pivot unchanged on both versions —
        passthrough, engaged, exact dtype parity (CI py3.12/3.14 lanes run pandas 3,
        where declining str props would disengage the whole IS5 shape)."""
        g = self._typed_graph()
        ndf = g._nodes.copy()
        ndf["nm"] = pd.array(["a", "b", "c", "d", "e"], dtype="string")
        g = graphistry.nodes(ndf, "id").edges(g._edges, "src", "dst")
        q = ("MATCH (m:Message {id:10})-[{type:'HAS_CREATOR'}]->(p:Person) "
             "RETURN p.id AS pid, p.nm AS nm")
        fast, full = self._fast_and_full(g, "pandas", q)
        assert str(fast._nodes["nm"].dtype) == str(full._nodes["nm"].dtype)
        pd.testing.assert_frame_equal(_canon_nodes(fast), _canon_nodes(full))
class TestResidentIndexSeededFastPath:
    """#1658 x #1755: when node-id + adjacency indexes are resident and valid, the
    seeded helpers replace their O(N)/O(E) scans with positional lookups. Results
    must be identical to the un-indexed scan path (which stays the fallback for
    every decline: absent/stale index, non-numeric ids)."""

    def _frames(self):
        rng = np.random.default_rng(0)
        N, E = 5000, 30000
        ndf = pd.DataFrame({
            "id": np.arange(N),
            "type": np.where(np.arange(N) % 3 == 0, "Person", "Message"),
            "age": rng.integers(20, 60, N).astype(float),
        })
        edf = pd.DataFrame({
            "src": rng.integers(0, N, E).astype(float),
            "dst": rng.integers(0, N, E).astype(float),
            "type": np.where(np.arange(E) % 2 == 0, "KNOWS", "LIKES"),
        })
        edf.loc[5, "dst"] = np.nan   # null endpoint must not link
        edf.loc[9, "dst"] = N + 999  # dangling endpoint
        return ndf, edf

    def _canon(self, res):
        df = res._nodes
        df = df.to_pandas() if hasattr(df, "to_pandas") else pd.DataFrame(df)
        cols = sorted(map(str, df.columns))
        df.columns = list(map(str, df.columns))
        return df[cols].sort_values(cols).reset_index(drop=True)

    def _spied(self, g, q, engine, monkeypatch):
        # counts SERVES (non-None returns), not calls: a gate regression that
        # declines everything must fail these tests, not silently pass them
        import graphistry.compute.chain_fast_paths as cfp
        counts = {"n": 0}
        on = cfp._index_node_rows

        def spy(*a, **k):
            out = on(*a, **k)
            counts["n"] += out is not None
            return out
        _patch_index_rows(monkeypatch, "_index_node_rows", spy)
        res = g.gfql(q, engine=engine)
        _patch_index_rows(monkeypatch, "_index_node_rows", on)
        return res, counts["n"]

    Q = "MATCH (m {id: 33})-[:KNOWS]->(p) RETURN p"

    @pytest.mark.route_engaged("cypher-fast")
    @pytest.mark.parametrize("engine", ["pandas", "polars"])
    def test_indexed_parity_and_engagement(self, engine, monkeypatch):
        if engine == "polars":
            pytest.importorskip("polars")
        ndf, edf = self._frames()
        if engine == "polars":
            import polars as pl
            mk = lambda: graphistry.nodes(pl.from_pandas(ndf), "id").edges(pl.from_pandas(edf), "src", "dst")  # noqa: E731
        else:
            mk = lambda: graphistry.nodes(ndf, "id").edges(edf, "src", "dst")  # noqa: E731
        plain = mk().gfql(self.Q, engine=engine)
        # explicit engine: on master, gfql_index_all(AUTO) on polars frames still
        # swaps them to pandas (resolve_engine legacy input-format policy), so the
        # polars index must be requested explicitly; #1767 (separate PR) makes
        # AUTO preserve polars frames, at which point bare gfql_index_all() also works.
        indexed, hits = self._spied(mk().gfql_index_all(engine=engine), self.Q, engine, monkeypatch)
        assert hits > 0, "resident index did not serve the seeded fast path"
        pd.testing.assert_frame_equal(self._canon(indexed), self._canon(plain))

    def test_string_ids_decline_to_scan(self, monkeypatch):
        # numeric-only gate: object/str ids keep the scan path (null-object semantics)
        ndf, edf = self._frames()
        ndf = ndf.assign(id="n" + ndf["id"].astype(str))
        edf = edf.dropna(subset=["src", "dst"]).astype({"src": int, "dst": int})
        edf = edf.assign(src="n" + edf["src"].astype(str), dst="n" + edf["dst"].astype(str))
        g = graphistry.nodes(ndf, "id").edges(edf, "src", "dst").gfql_index_all()
        q = "MATCH (m {id: 'n33'})-[:KNOWS]->(p) RETURN p"
        plain = graphistry.nodes(ndf, "id").edges(edf, "src", "dst").gfql(q, engine="pandas")
        got = g.gfql(q, engine="pandas")
        pd.testing.assert_frame_equal(self._canon(got), self._canon(plain))

    def test_stale_index_declines_to_scan(self, monkeypatch):
        # rebinding edges invalidates the fingerprint: results must stay correct
        import graphistry.compute.chain_fast_paths as cfp
        ndf, edf = self._frames()
        g = graphistry.nodes(ndf, "id").edges(edf, "src", "dst").gfql_index_all()
        edf2 = pd.DataFrame(edf).copy()
        edf2 = edf2[edf2["type"] == "KNOWS"]
        g2 = g.edges(edf2, "src", "dst")  # stale registry rides along
        counts = {"n": 0}
        oe = cfp._index_edge_rows
        _patch_index_rows(monkeypatch, "_index_edge_rows",
                            lambda *a, **k: (counts.__setitem__("n", counts["n"] + 1), oe(*a, **k))[1])
        got = g2.gfql(self.Q, engine="pandas")
        plain = graphistry.nodes(ndf, "id").edges(edf2, "src", "dst").gfql(self.Q, engine="pandas")
        assert counts["n"] == 0, "stale index must not serve"
        pd.testing.assert_frame_equal(self._canon(got), self._canon(plain))


    @pytest.mark.route_engaged("native-fast")
    def test_native_chain_hop_indexed_parity_forward_and_reverse(self, monkeypatch):
        """M1 pin: the native-chain hop helper's indexed branch (only reachable via
        chain ops, never Cypher) — forward (EDGE_OUT_ADJ) and reverse (EDGE_IN_ADJ),
        serve-asserted, parity vs the un-indexed graph."""
        from graphistry.compute.ast import n, e_forward, e_reverse
        import graphistry.compute.chain_fast_paths as cfp
        ndf, edf = self._frames()
        mk = lambda: graphistry.nodes(ndf, "id").edges(edf, "src", "dst")  # noqa: E731
        for ops in (
            [n({"id": 33}), e_forward(edge_match={"type": "KNOWS"}), n({"type": "Person"})],
            [n({"id": 33}), e_reverse(edge_match={"type": "KNOWS"}), n({"type": "Person"})],
        ):
            serves = {"n": 0}
            oe = cfp._index_edge_rows

            def spy(*a, **k):
                out = oe(*a, **k)
                serves["n"] += out is not None
                return out
            _patch_index_rows(monkeypatch, "_index_edge_rows", spy)
            got = mk().gfql_index_all().gfql(ops, engine="pandas")
            _patch_index_rows(monkeypatch, "_index_edge_rows", oe)
            assert serves["n"] > 0, f"indexed hop branch did not serve for {ops[1].direction}"
            plain = mk().gfql(ops, engine="pandas")
            pd.testing.assert_frame_equal(self._canon(got), self._canon(plain))

    @pytest.mark.route_engaged("cypher-fast")
    def test_uint64_int64_id_mix_declines_not_collapses(self, monkeypatch):
        """B1 pin: int64<->uint64 promotes to float64, which collapses ids >= 2**53
        into false matches; the gate must DECLINE (scan path compares exactly)."""
        import graphistry.compute.chain_fast_paths as cfp
        big = np.uint64(2**62)
        ndf = pd.DataFrame({"id": np.array([big, big + np.uint64(1), np.uint64(7)], dtype=np.uint64),
                            "type": ["Person"] * 3})
        edf = pd.DataFrame({"src": np.array([int(big) + 1], dtype=np.int64),
                            "dst": np.array([7], dtype=np.int64), "type": ["KNOWS"]})
        g = graphistry.nodes(ndf, "id").edges(edf, "src", "dst").gfql_index_all()
        q = f"MATCH (m {{id: {int(big) + 1}}})-[:KNOWS]->(p) RETURN p"
        serves = {"n": 0}
        on = cfp._index_node_rows

        def spy(*a, **k):
            out = on(*a, **k)
            serves["n"] += out is not None
            return out
        _patch_index_rows(monkeypatch, "_index_node_rows", spy)
        got = g.gfql(q, engine="pandas")
        _patch_index_rows(monkeypatch, "_index_node_rows", on)
        plain = graphistry.nodes(ndf, "id").edges(edf, "src", "dst").gfql(q, engine="pandas")
        pd.testing.assert_frame_equal(self._canon(got), self._canon(plain))

    @pytest.mark.skipif("GFQL_PERF_TESTS" not in __import__("os").environ,
                        reason="wall-clock perf gate: opt-in (GFQL_PERF_TESTS=1) — run on the "
                               "benchmarking rig, not CI runners (noisy shared hardware)")
    def test_perf_indexed_beats_scan_at_scale(self):
        """Perf regression gate for the resident-index path: at 500k edges the
        indexed covered-shape query must beat the scan fast path by >=1.5x
        (measured margin is ~2-20x engine/scale dependent; 1.5x is the alarm
        threshold, not the claim). Deterministic engagement is asserted by the
        functional tests; this catches a silently-slow index path."""
        import time, statistics
        rng = np.random.default_rng(0)
        N, E = 125_000, 500_000
        ndf = pd.DataFrame({"id": np.arange(N), "type": np.where(np.arange(N) % 3 == 0, "Person", "Message")})
        edf = pd.DataFrame({"src": rng.integers(0, N, E), "dst": rng.integers(0, N, E), "type": "KNOWS"})
        q = "MATCH (m {id: 33})-[:KNOWS]->(p) RETURN p"

        def med(g):
            g.gfql(q, engine="pandas")
            ts = []
            for _ in range(15):
                t0 = time.perf_counter()
                g.gfql(q, engine="pandas")
                ts.append(time.perf_counter() - t0)
            return statistics.median(ts)

        scan = med(graphistry.nodes(ndf, "id").edges(edf, "src", "dst"))
        indexed = med(graphistry.nodes(ndf, "id").edges(edf, "src", "dst").gfql_index_all())
        assert indexed * 1.5 < scan, f"indexed {indexed*1e3:.2f}ms not >=1.5x faster than scan {scan*1e3:.2f}ms"

    @pytest.mark.route_engaged("cypher-fast")
    @pytest.mark.parametrize("engine", ["pandas", "polars"])
    def test_property_seeded_engages_adjacency_index(self, engine, monkeypatch):
        """Decoupled-index pin (the SF1-harness/LDBC pattern): the graph binds a
        synthetic key column while the seed filter hits the `id` PROPERTY. The
        node-id index can't serve the seed row, but the CSR adjacency + node-id
        gathers must still engage — binding-column values are the key domain
        regardless of how the seed rows were found."""
        if engine == "polars":
            pytest.importorskip("polars")
        import graphistry.compute.chain_fast_paths as cfp
        ndf, edf = self._frames()
        # rebind: __key__ is the node/edge key domain; `id` becomes a plain property
        ndf = ndf.rename(columns={"id": "prop_id"}).assign(__key__=lambda d: d.index.to_numpy())
        key_of = dict(zip(ndf["prop_id"], ndf["__key__"]))
        edf = edf.dropna(subset=["src", "dst"])
        edf = edf[edf["src"].isin(key_of) & edf["dst"].isin(key_of)]
        edf = edf.assign(src=edf["src"].map(key_of), dst=edf["dst"].map(key_of))
        ndf = ndf.rename(columns={"prop_id": "id"})
        if engine == "polars":
            import polars as pl
            mk = lambda: graphistry.nodes(pl.from_pandas(ndf), "__key__").edges(pl.from_pandas(edf), "src", "dst")  # noqa: E731
        else:
            mk = lambda: graphistry.nodes(ndf, "__key__").edges(edf, "src", "dst")  # noqa: E731
        q = "MATCH (m {id: 33.0})-[:KNOWS]->(p) RETURN p"
        plain = mk().gfql(q, engine=engine)
        serves = {"e": 0}
        oe = cfp._index_edge_rows

        def spy(*a, **k):
            out = oe(*a, **k)
            serves["e"] += out is not None
            return out
        _patch_index_rows(monkeypatch, "_index_edge_rows", spy)
        indexed = mk().gfql_index_all(engine=engine).gfql(q, engine=engine)
        _patch_index_rows(monkeypatch, "_index_edge_rows", oe)
        assert serves["e"] > 0, "adjacency index did not serve the property-seeded lookup"
        pd.testing.assert_frame_equal(self._canon(indexed), self._canon(plain))


@pytest.mark.parametrize("indexed", [False, True])
@pytest.mark.parametrize("direction", ["forward", "reverse"])
@pytest.mark.parametrize("duplicate_tail", [False, True])
def test_polars_tail_reduction_retains_only_linked_filtered_nodes(indexed, direction, duplicate_tail):
    pl = pytest.importorskip("polars")
    from graphistry.compute.gfql.lazy.engine.polars.chain_specializations.hotpaths import _seeded_typed_return_dst_polars
    nodes = pl.DataFrame({"id": [0, 1, 2, 3], "keep": [False, True, False, True]})
    if duplicate_tail:
        nodes = pl.concat([nodes, nodes.filter(pl.col("id") == 1)])
    edges = pl.DataFrame({"src": [0, 0, 0, 0, 0, 3], "dst": [1, 1, 2, 99, None, 1], "order": list(range(6))})
    if direction == "reverse":
        edges = edges.rename({"src": "dst", "dst": "src"})
    g = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    if indexed:
        g = g.gfql_index_all(engine="polars")
    edge = e_forward() if direction == "forward" else e_reverse()
    result = _seeded_typed_return_dst_polars(g, n({"id": 0}), n({"keep": True}), edge, "src", "dst", "id", direction)
    assert result is not None
    tails, kept_edges, _, _ = result
    assert tails.rows() == [(1, True)]
    assert sorted(kept_edges.get_column("order").to_list()) == [0, 1]

@pytest.mark.route_engaged("cypher-fast")
@pytest.mark.parametrize("query,seam", [
    ("MATCH (p {id: 1}) RETURN p.v AS v", "seeded_node_lookup"),
    ("MATCH (a {id: 0})-[:T]->(p) RETURN p.v AS v", "seeded_typed_hop"),
])
@pytest.mark.parametrize("value,expected", [(float("nan"), None), (2.0, 2.0)])
def test_polars_fast_routes_return_nan_as_null(query, seam, value, expected):
    """#2989: the fast routes read NaN as missing, like the general Polars path."""
    pl = pytest.importorskip("polars")
    from graphistry.compute.gfql.index import index_trace

    nodes = pl.DataFrame({"id": [0, 1], "v": [1.0, value]})
    edges = pl.DataFrame({"s": [0], "d": [1], "type": ["T"]})
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")

    with index_trace() as trace:
        rows = g.gfql(query, engine="polars")._nodes.rows()

    assert rows == [(expected,)]
    assert seam in [dict(step).get("seam") for step in trace if dict(step).get("served")]


def test_read_returned_nan_as_null_keeps_a_clean_frame():
    pl = pytest.importorskip("polars")
    from graphistry.compute.gfql_unified import _read_returned_nan_as_null

    result = graphistry.nodes(pl.DataFrame({"v": [1.0]}))

    assert _read_returned_nan_as_null(result) is result
