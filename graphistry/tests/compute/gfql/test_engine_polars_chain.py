"""Differential parity: native polars chain() == pandas chain() (Phase 1; pandas = oracle;
identical node/edge sets + alias columns). See plans/gfql-polars-engine."""
import random

import pandas as pd
import pytest

import graphistry
from graphistry.tests.gpu_lanes import POLARS_GPU_LANE
from graphistry import gt, lt, ge, le, eq, ne, between, is_in, contains, startswith, endswith, match, fullmatch
from graphistry.compute.ast import n, e, e_forward, e_reverse, e_undirected

pl = pytest.importorskip("polars")

from graphistry.tests.compute.gfql.polars_test_utils import (  # noqa: E402
    node_id_set as _nset,
    edge_pair_set as _eset,
    edge_pair_multiset as _emult,
    node_attr_map as _node_attrs,
    named_flag_set as _named,
)


def _assert_chain_parity(g, ch, label, nie_skip=None, native=False, edge_count=False,
                         multiplicity=False, attrs=False, aliases=False):
    """Chain parity vs the pandas oracle: node/edge id-sets always; opt-in stricter dims — multiplicity
    (Counter) + attrs (null-aware cells) are where the min_hops bugs (fuzz seeds 24/404/48) lived and
    set-equality missed; native = frame-type silent-bridge probe; edge_count guards dropped parallel/
    self-loop copies; aliases compares each named op's flag column; nie_skip = skip-reason for
    surfaces that may still honestly NIE."""
    gp = g.chain(ch, engine="pandas")
    if nie_skip is not None:
        try:
            gl = g.chain(ch, engine="polars")
        except NotImplementedError:
            pytest.skip(nie_skip)
    else:
        gl = g.chain(ch, engine="polars")
    if native:
        assert "polars" in type(gl._nodes).__module__, f"[{label}] not native polars (silent bridge!)"
    assert _nset(gp) == _nset(gl), f"node mismatch [{label}]"
    assert _eset(gp) == _eset(gl), f"edge mismatch [{label}]"
    if edge_count:
        gpe, gle = gp._edges, gl._edges
        assert (0 if gpe is None else len(gpe)) == (0 if gle is None else len(gle)), f"edge-count [{label}]"
    if multiplicity:
        assert _emult(gp) == _emult(gl), f"edge-multiplicity mismatch [{label}]"
    if attrs:
        assert _node_attrs(gp) == _node_attrs(gl), f"node-attr mismatch [{label}]"
    if aliases:
        for op in ch:
            nm = getattr(op, "_name", None)
            if nm:
                assert _named(gp, nm) == _named(gl, nm), f"alias[{nm}] mismatch [{label}]"


NODES = pd.DataFrame({
    "id": ["a", "b", "c", "d", "e", "f", "g"],
    "kind": ["x", "y", "y", "z", "x", "z", "y"],
    "name": ["alice", "bob", "carol", "dave", "erin", "frank", "grace"],
    "score": [10, 20, 30, 40, 50, 60, 70],
})
EDGES = pd.DataFrame({
    "s": ["a", "a", "b", "c", "d", "e", "b", "g", "c"],
    "d": ["b", "c", "c", "d", "e", "f", "d", "a", "g"],
    "rel": ["r1", "r2", "r1", "r2", "r1", "r2", "r1", "r2", "r1"],
    "w": [1, 2, 3, 4, 5, 6, 7, 8, 9],
})
BASE = graphistry.nodes(NODES, "id").edges(EDGES, "s", "d")

CHAINS = {
    "n-e-n": [n(), e_forward(), n()],
    "filter src": [n({"kind": "x"}), e_forward(), n()],
    "filter dst": [n(), e_forward(), n({"kind": "z"})],
    "edge_match": [n(), e_forward({"rel": "r1"}), n()],
    "pred gt": [n({"score": gt(15)}), e_forward(), n()],
    "pred lt": [n(), e_forward(), n({"score": lt(45)})],
    "pred ge": [n({"score": ge(30)}), e_forward(), n()],
    "pred le": [n(), e_forward(), n({"score": le(30)})],
    "pred eq": [n({"score": eq(30)}), e_forward(), n()],
    "pred ne": [n({"score": ne(30)}), e_forward(), n()],
    "pred between": [n({"score": between(20, 50)}), e_forward(), n()],
    "pred is_in": [n({"kind": is_in(["x", "z"])}), e_forward(), n()],
    "pred contains": [n({"name": contains("a")}), e_forward(), n()],
    "pred startswith": [n({"name": startswith("a")}), e_forward(), n()],
    "pred endswith": [n({"name": endswith("e")}), e_forward(), n()],
    "reverse": [n(), e_reverse(), n()],
    "undirected": [n({"kind": "y"}), e_undirected(), n()],
    "two-hop": [n({"kind": "x"}), e_forward(), n(), e_forward(), n()],
    "three-hop": [n({"kind": "x"}), e_forward(), n(), e_forward(), n(), e_forward(), n()],
    "edge+dst": [n(), e_forward({"rel": "r1"}), n({"kind": "y"})],
    "src+edge+dst": [n({"kind": "x"}), e_forward({"rel": "r2"}), n({"kind": "y"})],
    "named nodes": [n({"kind": "x"}, name="srcs"), e_forward(), n(name="dsts")],
    "named edge": [n(), e_forward(name="hop1"), n()],
    "named both": [n({"kind": "y"}, name="ys"), e_forward(name="h"), n(name="tgt")],
    "named reverse mid-filter": [n(name="a"), e_reverse(name="e1"), n({"kind": "y"}, name="b")],
    "node only": [n({"kind": "y"})],
    "reverse two-hop": [n({"kind": "z"}), e_reverse(), n(), e_reverse(), n()],
    "undirected filter": [n(), e_undirected({"rel": "r1"}), n({"score": gt(25)})],
    "empty result": [n({"kind": "x"}), e_forward({"rel": "nope"}), n()],
}


@pytest.mark.parametrize("cname", list(CHAINS))
def test_polars_chain_parity(cname):
    _assert_chain_parity(BASE, CHAINS[cname], cname, native=True, aliases=True)


@pytest.mark.parametrize("label,pred", [
    ("match start",     match("a.c")),                 # start-anchored: 'a.c','a.c.d'  (not 'xa.c')
    ("match ci",        match("A.C", case=False)),
    ("match alt",       match("ab|zz")),               # top-level alternation anchors as a whole
    ("fullmatch",       fullmatch("a.c")),             # full: only 'a.c'  (not 'a.c.d')
    ("fullmatch ci",    fullmatch("A.C", case=False)),
    ("fullmatch alt",   fullmatch("abc|zzz")),
])
def test_polars_match_fullmatch_parity(label, pred):
    """I1 (B2): polars Match/Fullmatch native lowering — start-anchored vs fully anchored
    regex, matching the pandas oracle (the surface Cypher ``=~`` lowers to)."""
    nodes = pd.DataFrame({"id": ["p", "q", "r", "s", "t", "u"],
                          "name": ["a.c", "xa.c", "AxC", "a.c.d", "abc", "zzz"]})
    edges = pd.DataFrame({"s": ["p", "q", "r", "s", "t"], "d": ["q", "r", "s", "t", "u"]})
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    gp = g.chain([n({"name": pred})], engine="pandas")
    gl = g.chain([n({"name": pred})], engine="polars")
    assert "polars" in type(gl._nodes).__module__
    assert _nset(gp) == _nset(gl), f"[{label}] pandas {_nset(gp)} != polars {_nset(gl)}"


@pytest.mark.parametrize("label,pred", [
    ("literal dot",    contains("a.c", regex=False)),               # literal: no metachar
    ("regex dot",      contains("a.c", regex=True)),                # '.' is a wildcard
    ("ci literal",     contains("A.C", regex=False, case=False)),   # literal + case-insensitive
    ("ci regex",       contains("A.C", regex=True, case=False)),    # regex + case-insensitive
])
def test_polars_contains_regex_and_case_parity(label, pred):
    """B1: polars Contains honors regex=/flags=/case= like pandas — a literal pattern with a regex
    metachar must NOT over-match (old lowering hardcoded literal=False: contains('a.c', regex=False)
    matched 'abc')."""
    nodes = pd.DataFrame({"id": ["p", "q", "r", "s", "t"],
                          "name": ["a.c", "abc", "AxC", "a.c.d", "zzz"]})
    edges = pd.DataFrame({"s": ["p", "q", "r", "s"], "d": ["q", "r", "s", "t"]})
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    ch = [n({"name": pred})]
    gp = g.chain(ch, engine="pandas")
    gl = g.chain(ch, engine="polars")
    assert "polars" in type(gl._nodes).__module__
    assert _nset(gp) == _nset(gl), f"[{label}] pandas {_nset(gp)} != polars {_nset(gl)}"


# ---- Randomized differential fuzzer (the CHANGELOG-advertised fuzzer) ----

def _rand_node(rng):
    r = rng.random()
    if r < 0.4:
        return n()
    if r < 0.6:
        return n({"kind": rng.choice(["x", "y", "z"])})
    if r < 0.8:
        return n({"score": gt(rng.randint(0, 80))})
    return n({"score": lt(rng.randint(20, 100))})


def _rand_edge(rng):
    ctor = rng.choice([e_forward, e_reverse, e_undirected])
    match = {"rel": rng.choice(["r1", "r2", "r3"])} if rng.random() < 0.5 else None
    # Multi-hop for DIRECTED only; e_undirected stays single-hop on purpose (undirected-in-a-
    # multi-edge-chain is a SEPARATE deferred defect at the chain.py guard, and a multi-HOP
    # undirected edge would skip-mask it). Fwd/rev multi-hop NIEs at the guard today
    # (is_simple_single_hop) -> fuzz SKIPs via the except; Stage 1 makes these live, no test edit.
    if rng.random() < 0.4:
        r = rng.random()
        if r < 0.3:
            hops = rng.randint(2, 3)                       # exact count: hops in {2,3}
            return ctor(match, hops=hops) if match else ctor(hops=hops)
        if r < 0.55:
            mx = rng.randint(2, 4)                         # variable-length 1..max_hops
            return ctor(match, max_hops=mx) if match else ctor(max_hops=mx)
        if r < 0.75 and ctor is not e_undirected:
            # min_hops>1: DIRECTED + finite max_hops only (undirected min_hops and
            # min_hops+to_fixed_point stay NIE -> skip-masked via the except)
            lo = rng.randint(2, 3)
            hi = lo + rng.randint(0, 2)
            return ctor(match, min_hops=lo, max_hops=hi) if match else ctor(min_hops=lo, max_hops=hi)
        # to_fixed_point (unbounded) — forward/reverse only. UNDIRECTED to_fixed_point stays NIE.
        if ctor is e_undirected:
            return ctor(match, hops=2) if match else ctor(hops=2)
        return ctor(match, to_fixed_point=True) if match else ctor(to_fixed_point=True)
    return ctor(match) if match else ctor()


def _rand_chain(rng):
    ops = [_rand_node(rng)]
    for _ in range(rng.randint(1, 3)):
        ops.append(_rand_edge(rng))
        ops.append(_rand_node(rng))
    return ops


def _rand_graph(rng):
    # Dense (|E| >> |V|) so multi-hop chains actually traverse: backbone DIRECTED CYCLE
    # (guaranteed multi-hop reachability), self-loop (hops>=2 self-reach + multiplicity),
    # parallel DUPLICATE edge (multiplicity), random chords. Deterministic per seed.
    nn = rng.randint(4, 8)                                  # fewer nodes => denser
    ids = [f"n{i}" for i in range(nn)]
    nodes = pd.DataFrame({
        "id": ids,
        "kind": [rng.choice(["x", "y", "z"]) for _ in ids],
        "score": [rng.randint(0, 100) for _ in ids],
    })
    es = []                                                # (src, dst, rel) tuples
    for i in range(nn):                                    # backbone cycle n0->n1->...->n0
        es.append((ids[i], ids[(i + 1) % nn], "r1"))
    sl = rng.choice(ids)                                   # self-loop
    es.append((sl, sl, "r2"))
    es.append((ids[0], ids[1 % nn], "r1"))                 # parallel dup of n0->n1
    for _ in range(rng.randint(nn, 3 * nn)):               # random chords; |E| >> |V|
        es.append((rng.choice(ids), rng.choice(ids), rng.choice(["r1", "r2", "r3"])))
    edges = pd.DataFrame({"s": [e[0] for e in es], "d": [e[1] for e in es], "rel": [e[2] for e in es]})
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


@pytest.mark.parametrize("seed", range(0, 500))
def test_polars_chain_fuzz_parity(seed):
    rng = random.Random(seed)
    g = _rand_graph(rng)
    ch = _rand_chain(rng)
    _assert_chain_parity(g, ch, f"seed={seed} chain={ch}", nie_skip="deferred surface",
                         multiplicity=True, attrs=True)


# ---- AMPLIFIED min_hops fuzz (base fuzz hits this shape only ~3% of seeds): every min_hops>1
# edge followed by an attribute filter (seed-48 shape), multiple min_hops steps (the recompute-all
# combine that broke seeds 24/48), plus a sparse-graph variant (the max_reached<min empty gate
# the always-dense _rand_graph under-tests) ----

def _rand_node_attr(rng):
    """Always attribute-bearing (never bare n()) so a min_hops null-attr carry is CONSUMED downstream —
    the only way the seed-48 class is observable through the chain. Only NULL-agreeing predicates
    (eq/gt/between all EXCLUDE a null cell); ne() deliberately excluded: pandas `!= x` KEEPS NaN, polars
    3VL (`null<>x`→null) drops it — separate divergence (test_ne_on_null_is_three_valued_logic)."""
    r = rng.random()
    if r < 0.45:
        return n({"kind": rng.choice(["x", "y", "z"])})
    if r < 0.75:
        return n({"score": gt(rng.randint(0, 80))})
    return n({"score": between(rng.randint(0, 40), rng.randint(50, 100))})


def _rand_minhops_edge(rng):
    ctor = rng.choice([e_forward, e_reverse])                      # directed only (undirected = NIE)
    match = {"rel": rng.choice(["r1", "r2", "r3"])} if rng.random() < 0.4 else None
    lo = rng.randint(2, 3)
    hi = lo + rng.randint(0, 2)
    return ctor(match, min_hops=lo, max_hops=hi) if match else ctor(min_hops=lo, max_hops=hi)


def _rand_graph_sparse(rng):
    nn = rng.randint(4, 9)
    ids = [f"n{i}" for i in range(nn)]
    nodes = pd.DataFrame({
        "id": ids,
        "kind": [rng.choice(["x", "y", "z"]) for _ in ids],
        "score": [rng.randint(0, 100) for _ in ids],
    })
    es = [(ids[i], ids[i + 1], "r1") for i in range(nn - 1)]        # path: NO backbone cycle
    for _ in range(rng.randint(0, nn // 2)):                        # few chords, stays sparse
        es.append((rng.choice(ids), rng.choice(ids), rng.choice(["r1", "r2"])))
    edges = pd.DataFrame({"s": [e[0] for e in es], "d": [e[1] for e in es], "rel": [e[2] for e in es]})
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


@pytest.mark.parametrize("seed", range(0, 400))
def test_polars_chain_fuzz_minhops_attrfilter_parity(seed):
    rng = random.Random(seed)
    g = _rand_graph_sparse(rng) if rng.random() < 0.35 else _rand_graph(rng)
    ops = [_rand_node(rng)]
    for _ in range(rng.randint(1, 3)):
        ops.append(_rand_minhops_edge(rng))
        ops.append(_rand_node_attr(rng))
    _assert_chain_parity(g, ops, f"seed={seed} chain={ops}", nie_skip="deferred surface",
                         multiplicity=True, attrs=True)


@pytest.mark.parametrize("k", [1, 2, 3])
def test_polars_chain_minhops1_equiv_default(k):
    # Metamorphic (no oracle): min_hops=1 is the default bound, so e(min_hops=1, max_hops=k)
    # must equal e(max_hops=k) on the SAME engine
    rng = random.Random(900 + k)
    g = _rand_graph(rng)
    a = g.chain([n(), e_forward(min_hops=1, max_hops=k), n()], engine="polars")
    b = g.chain([n(), e_forward(max_hops=k), n()], engine="polars")
    assert _nset(a) == _nset(b) and _emult(a) == _emult(b), f"min_hops=1 != default @k={k}"


def test_ne_on_null_is_three_valued_logic():
    # openCypher/SQL 3VL: `null <> x` is NULL -> a null cell is EXCLUDED by ne(), same as eq/gt
    # and `NOT a.kind = x`. pandas used to KEEP it (NaN != x -> True); now fixed to match cudf +
    # polars. n2 (kind=NULL) must be absent from BOTH engines' results.
    nodes = pd.DataFrame({"id": ["n0", "n1", "n2", "n3"], "kind": ["x", "y", None, "z"]})
    edges = pd.DataFrame({"s": ["n0", "n1", "n2", "n3"], "d": ["n1", "n2", "n3", "n0"]})
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    gp = g.chain([n({"kind": ne("y")})], engine="pandas")
    gl = g.chain([n({"kind": ne("y")})], engine="polars")
    assert _nset(gp) == {"n0", "n3"} == _nset(gl)   # n1 fails eq, n2 (null) excluded by 3VL


def test_membership_on_null_is_three_valued_logic():
    # 3VL: `null IN [...]` is null -> a NULL cell is never a member, even with None IN the list.
    # n2 (kind=NULL) excluded on BOTH engines (cuDF used to keep it; fixed in filter_by_dict).
    nodes = pd.DataFrame({"id": ["n0", "n1", "n2", "n3"], "kind": ["x", "y", None, "z"]})
    edges = pd.DataFrame({"s": ["n0", "n1", "n2", "n3"], "d": ["n1", "n2", "n3", "n0"]})
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    gp = g.chain([n({"kind": ["x", "z", None]})], engine="pandas")
    gl = g.chain([n({"kind": ["x", "z", None]})], engine="polars")
    assert _nset(gp) == {"n0", "n3"} == _nset(gl)   # x,z match; null excluded despite None in list


@pytest.mark.parametrize("k", [2, 3, 4])
def test_polars_chain_maxhops_monotone(k):
    # Metamorphic (no oracle): the forward-reachable node set is non-decreasing in max_hops.
    rng = random.Random(950 + k)
    g = _rand_graph(rng)
    lo = g.chain([n(), e_forward(max_hops=k), n()], engine="polars")
    hi = g.chain([n(), e_forward(max_hops=k + 1), n()], engine="polars")
    assert _nset(lo) <= _nset(hi), f"max_hops node set not monotone @k={k}"


# ---- Deferred-surface guards (must raise, never silently wrong) ----

@pytest.mark.parametrize("ch", [
    [n(), e(to_fixed_point=True), n()],          # undirected to_fixed_point (components/2-core)
])
def test_polars_chain_deferred_raises(ch):
    with pytest.raises(NotImplementedError):
        BASE.chain(ch, engine="polars")


@pytest.mark.parametrize("ch", [
    [n(), e_undirected(to_fixed_point=True), n()],         # undirected to_fixed_point (components/2-core)
    [n(), e_undirected(min_hops=2, max_hops=3), n()],      # UNDIRECTED min_hops>1 (stays NIE)
])
def test_polars_chain_multihop_deferred_raises(ch):
    # STILL NIE after Stages 1 (fixed hops=N), 3 (undirected single-hop + fixed multi-hop), 4
    # (fwd/rev to_fixed_point), 5 (fwd/rev min_hops>1 layered backward-tree walk + endpoint/label/
    # seed-strip rule): only UNDIRECTED min_hops>1 + undirected to_fixed_point remain — both need
    # pandas connected-components + 2-core seed retention (hop.py:817-887), no vectorized analogue.
    with pytest.raises(NotImplementedError):
        BASE.chain(ch, engine="polars")


def test_polars_chain_node_query_raises():
    with pytest.raises(NotImplementedError):
        BASE.chain([n(query="score > 10"), e_forward(), n()], engine="polars")


# ---- Adversarial multi-hop parity (explicit oracle cases; NIE-skip until Stage 1) ----
# Small deterministic graph: a<->b 2-cycle, b->c->d path, d->d self-loop, a->b dup, f isolated.
ADV_NODES = pd.DataFrame({
    "id":   ["a", "b", "c", "d", "e", "f"],
    "kind": ["x", "y", "y", "z", "x", "z"],
    "score": [1, 2, 3, 4, 5, 6],
})
ADV_EDGES = pd.DataFrame({
    "s":   ["a", "b", "b", "c", "d", "a"],
    "d":   ["b", "a", "c", "d", "d", "b"],
    "rel": ["r1", "r1", "r2", "r1", "r2", "r1"],
})
ADV = graphistry.nodes(ADV_NODES, "id").edges(ADV_EDGES, "s", "d")

ADV_CHAINS = {
    # 1. A->B->A cycle @hops2: from a, depth-2 forward reaches a (a->b->a) and c (a->b->c)
    "cycle-hops2":        [n({"id": ["a"]}), e_forward(hops=2), n()],
    # 2. self-loop @hops2: d->d->d stays {d}; edge (d,d) retained
    "selfloop-hops2":     [n({"id": ["d"]}), e_forward(hops=2), n()],
    # 3. parallel dup multiplicity: a->b exists twice; depth-2 must keep BOTH copies (count, not set)
    "parallel-dup-hops2": [n({"id": ["a"]}), e_forward(hops=2), n()],
    # 4. unreachable-within-N -> empty: isolated f has no out-edges; any depth -> empty result
    "isolated-empty":     [n({"id": ["f"]}), e_forward(hops=3), n()],
    # 5. reverse multi-hop: predecessors of d within 2 hops back = {c (c->d), b (b->c->d), d (self)}
    "reverse-hops2":      [n({"id": ["d"]}), e_reverse(hops=2), n()],
    # 6. both-endpoint-filtered multi-hop: x-seed {a,e} -> depth<=3 -> z-end {d,f}; only a->b->c->d reaches d
    "both-filtered-hops3": [n({"kind": "x"}), e_forward(max_hops=3), n({"kind": "z"})],
    # 7. hops > diameter: bounded BFS depth 10 == forward closure of a = {a,b,c,d}
    "hops-gt-diameter":   [n({"id": ["a"]}), e_forward(hops=10), n()],
    # 8. sandwiched single+multi+single: 1-hop, then 2-hop, then 1-hop
    "sandwiched":         [n({"id": ["a"]}), e_forward(), n(), e_forward(hops=2), n(), e_forward(), n()],
}


@pytest.mark.parametrize("cname", list(ADV_CHAINS))
def test_polars_chain_adversarial_multihop_parity(cname):
    # edge_count: the parallel-dup / self-loop cases must not silently drop a duplicate edge
    _assert_chain_parity(ADV, ADV_CHAINS[cname], cname, edge_count=True,
                         nie_skip="multi-hop deferred (chain guard) — activates after Stage 1")


# ---- Adversarial UNDIRECTED-multi-edge parity (Stage 3: native single-hop undirected in
# multi-edge chains; the seed-18 defect class — intermediate node filters between undirected edges) ----
UND_CHAINS = {
    # seed-18 class: >1 undirected edge + intermediate node filter (the original drop-a-node bug)
    "und-und-midfilter":  [n({"id": ["a"]}), e_undirected(), n({"kind": "y"}), e_undirected(), n()],
    "und-und-und":        [n({"id": ["a"]}), e_undirected(), n(), e_undirected(), n(), e_undirected(), n()],
    "und-alt-filter":     [n(), e_undirected(), n({"kind": "z"}), e_undirected(), n({"kind": "x"})],
    # mixed directed + undirected single-hop (newly enabled by Stage 3)
    "fwd-then-und":       [n({"id": ["a"]}), e_forward(), n(), e_undirected(), n()],
    "und-then-rev":       [n({"id": ["d"]}), e_undirected(), n(), e_reverse(), n()],
    # named node/edge across an undirected boundary (exercises _apply_node_names + named edge combine)
    "und-named":          [n(name="s"), e_undirected(name="ue"), n({"kind": "y"}, name="m"), e_undirected(), n(name="t")],
    # self-loop / parallel-dup adjacent to undirected edges (multiplicity)
    "und-selfloop":       [n({"id": ["d"]}), e_undirected(), n(), e_undirected(), n()],
    # fixed-length UNDIRECTED multi-hop (uses generic backward hop + path-aware recompute)
    "und-hops2":          [n({"id": ["a"]}), e_undirected(hops=2), n()],
    "und-maxhops3":       [n({"id": ["a"]}), e_undirected(max_hops=3), n()],
    "und-hops2-midfilter": [n({"id": ["a"]}), e_undirected(hops=2), n({"kind": "z"}), e_undirected(), n()],
    "und-hops2-mixed":    [n({"id": ["a"]}), e_undirected(hops=2), n(), e_forward(), n()],
    # undirected SINGLE-hop + directed FIXED multi-hop (the recompute must not collide with the
    # undirected backward wavefront shared with the middle node step)
    "und-then-fwdhops2":  [n({"id": ["a"]}), e_undirected(), n(), e_forward(hops=2), n()],
    "fwdhops2-then-und":  [n({"id": ["a"]}), e_forward(hops=2), n(), e_undirected(), n()],
    "und-mid-fwdhops2":   [n({"id": ["a"]}), e_undirected(), n({"kind": "y"}), e_forward(hops=2), n({"kind": "z"})],
}


# ---- Adversarial to_fixed_point parity (Stage 4: unbounded variable-length forward/reverse;
# the cyclic ADV graph stresses termination — a<->b cycle, d->d self-loop, parallel a->b) ----
TOFP_CHAINS = {
    "tofp-fwd-from-a":   [n({"id": ["a"]}), e_forward(to_fixed_point=True), n()],
    "tofp-rev-from-d":   [n({"id": ["d"]}), e_reverse(to_fixed_point=True), n()],
    "tofp-fwd-selfloop": [n({"id": ["d"]}), e_forward(to_fixed_point=True), n()],
    "tofp-midfilter":    [n({"id": ["a"]}), e_forward(to_fixed_point=True), n({"kind": "z"})],
    "tofp-isolated":     [n({"id": ["f"]}), e_forward(to_fixed_point=True), n()],
    "tofp-sandwiched":   [n({"id": ["a"]}), e_forward(), n(), e_forward(to_fixed_point=True), n()],
    "tofp-named":        [n({"id": ["a"]}, name="s"), e_forward(to_fixed_point=True, name="te"), n(name="t")],
}


@pytest.mark.parametrize("cname", list(TOFP_CHAINS))
def test_polars_chain_to_fixed_point_parity(cname):
    # Stage 4: native, must NOT raise nor hang (no nie_skip — a decline here is a regression)
    _assert_chain_parity(ADV, TOFP_CHAINS[cname], cname, native=True, edge_count=True, aliases=True)


@pytest.mark.parametrize("cname", list(UND_CHAINS))
def test_polars_chain_undirected_multiedge_parity(cname):
    # Stage 3: native, must NOT raise (no nie_skip — a decline here is a regression)
    _assert_chain_parity(ADV, UND_CHAINS[cname], cname, native=True, edge_count=True, aliases=True)


# ---- Edge cases: empty graph, duplicate edges (multiplicity), edges-only ----

def test_polars_chain_empty_graph():
    g = graphistry.nodes(pd.DataFrame({"id": []}), "id").edges(
        pd.DataFrame({"s": [], "d": []}), "s", "d")
    gp = g.chain([n(), e_forward(), n()], engine="pandas")
    gl = g.chain([n(), e_forward(), n()], engine="polars")
    assert _nset(gp) == _nset(gl) == set()
    assert _eset(gp) == _eset(gl) == set()


def test_polars_chain_duplicate_edges_multiplicity():
    edges = pd.DataFrame({"s": ["a", "a", "a", "b"], "d": ["b", "b", "c", "c"]})  # (a,b) x2
    g = graphistry.nodes(pd.DataFrame({"id": ["a", "b", "c"]}), "id").edges(edges, "s", "d")
    gp = g.chain([n(), e_forward(), n()], engine="pandas")
    gl = g.chain([n(), e_forward(), n()], engine="polars")
    # assert on edge COUNT (set(zip) would hide a dropped parallel edge)
    assert len(gl._edges) == len(gp._edges)


def test_polars_chain_edges_only_runs():
    # No node table/binding used to CRASH the polars engine (the prior BLOCKER). The pandas
    # engine is itself degenerate here (raises in concat internals on newer pandas, or returns a
    # nan node), so no oracle compare — just assert polars runs and materializes sensibly.
    g = graphistry.edges(pd.DataFrame({"s": [0, 1, 2], "d": [1, 2, 0]}), "s", "d")
    gl = g.chain([n(), e_forward(), n()], engine="polars")
    assert _nset(gl) == {0, 1, 2}
    assert _eset(gl) == {(0, 1), (1, 2), (2, 0)}


def test_polars_chain_pandas_start_nodes():
    sn = pd.DataFrame({"id": ["a"]})
    gp = BASE.chain([n(), e_forward(), n()], engine="pandas", start_nodes=sn)
    gl = BASE.chain([n(), e_forward(), n()], engine="polars", start_nodes=sn)
    assert _nset(gp) == _nset(gl)
    assert _eset(gp) == _eset(gl)


def test_lazy_collect_cpu_and_engine_polars_helpers():
    """Cover the CPU lazy-collect path + the POLARS branches of df_concat/df_cons/s_cons/df_to_engine
    (not otherwise hit); GPU-target collect branches are pragma-no-cover (need a device CI lacks)."""
    import polars as pl
    from graphistry.compute.gfql.lazy import collect, collect_all
    from graphistry.Engine import Engine, df_concat, df_cons, s_cons, df_to_engine

    lf = pl.DataFrame({"a": [1, 2, 3]}).lazy()
    assert collect(lf).shape[0] == 3                 # CPU target -> eng is None -> collect() CPU branch
    out = collect_all([lf, lf])                       # collect_all CPU branch
    assert len(out) == 2 and all(o.shape[0] == 3 for o in out)

    assert df_cons(Engine.POLARS) is pl.DataFrame     # df_cons POLARS branch
    assert s_cons(Engine.POLARS) is pl.Series         # s_cons POLARS branch
    pdf = pl.DataFrame({"x": [1, 2]})
    assert df_concat(Engine.POLARS)([pdf, pdf]).shape[0] == 4   # df_concat POLARS branch
    assert df_to_engine(pdf, Engine.POLARS).shape[0] == 2       # df_to_engine POLARS branch


def test_cpu_collect_site_policy_tracks_verified_polars_versions(monkeypatch):
    from graphistry.compute.gfql import lazy

    expected = {
        lazy.CpuCollectSite.DEFAULT: None,
        lazy.CpuCollectSite.CHAIN: "in-memory",
        lazy.CpuCollectSite.VARIABLE_LENGTH: "in-memory",
        lazy.CpuCollectSite.ROW_FINISH: "in-memory",
    }
    assert tuple(site for site in lazy.CpuCollectSite) == tuple(expected)
    assert all(isinstance(row, lazy.CpuCollectSitePolicy) for row in lazy.CPU_COLLECT_SITE_POLICIES)
    assert tuple(row.profile for row in lazy.CPU_COLLECT_SITE_POLICIES) == (
        lazy.CollectProfile.RESIDENT,
        lazy.CollectProfile.RESIDENT,
        lazy.CollectProfile.RESIDENT,
    )
    assert tuple(row.site for row in lazy.CPU_COLLECT_SITE_POLICIES) == (
        lazy.CpuCollectSite.CHAIN,
        lazy.CpuCollectSite.VARIABLE_LENGTH,
        lazy.CpuCollectSite.ROW_FINISH,
    )
    assert all(row.min_version == (2, 0) and row.max_version is None for row in lazy.CPU_COLLECT_SITE_POLICIES)
    assert all(row.engine == "in-memory" and row.verified_versions == ("2.0.0",) and row.issue_ref == "#2472"
               for row in lazy.CPU_COLLECT_SITE_POLICIES)

    monkeypatch.delenv("GFQL_POLARS_CPU_STREAMING", raising=False)
    try:
        lazy.set_cpu_streaming(False)
        for version, should_select in [((1, 44), False), ((2, 0), True), ((2, 1), True), (None, False)]:
            monkeypatch.setattr(lazy, "_polars_major_minor", lambda version=version: version)
            for site, engine in expected.items():
                actual = lazy._cpu_collect_engine(site)
                assert actual == (engine if should_select else None)

        lazy.set_cpu_streaming(True)
        for site in expected:
            assert lazy._cpu_collect_engine(site) == "streaming"
            assert lazy._cpu_collect_engine(site, "auto") == "auto"
        lazy.set_cpu_streaming(None)
        monkeypatch.setenv("GFQL_POLARS_CPU_STREAMING", "1")
        for site in expected:
            assert lazy._cpu_collect_engine(site) == "streaming"
    finally:
        lazy.set_cpu_streaming(None)


def test_out_of_core_profile_overrides_site_policy_without_changing_resident(monkeypatch):
    from graphistry.compute.gfql import lazy

    monkeypatch.delenv("GFQL_POLARS_CPU_STREAMING", raising=False)
    lazy.set_cpu_streaming(False)
    expected_resident = {
        (1, 44): {site: None for site in lazy.CpuCollectSite},
        (2, 0): {
            site: ("in-memory" if site in {
                lazy.CpuCollectSite.CHAIN,
                lazy.CpuCollectSite.VARIABLE_LENGTH,
                lazy.CpuCollectSite.ROW_FINISH,
            } else None)
            for site in lazy.CpuCollectSite
        },
    }
    try:
        for version, expected in expected_resident.items():
            monkeypatch.setattr(lazy, "_polars_major_minor", lambda version=version: version)
            for site in lazy.CpuCollectSite:
                assert lazy._collect_engine(lazy.ExecutionTarget.CPU, site, None) == expected[site]
            with lazy.collect_profile_mode(lazy.CollectProfile.OUT_OF_CORE):
                for site in lazy.CpuCollectSite:
                    assert lazy.collect_profile() is lazy.CollectProfile.OUT_OF_CORE
                    assert lazy._collect_engine(lazy.ExecutionTarget.CPU, site, None) == "streaming"
                    assert lazy._collect_engine(lazy.ExecutionTarget.CPU, site, "auto") == "auto"
            assert lazy.collect_profile() is lazy.CollectProfile.RESIDENT
            for site in lazy.CpuCollectSite:
                assert lazy._collect_engine(lazy.ExecutionTarget.CPU, site, None) == expected[site]
    finally:
        lazy.set_cpu_streaming(None)


def test_out_of_core_profile_honors_matching_policy_row(monkeypatch):
    from graphistry.compute.gfql import lazy

    monkeypatch.setattr(lazy, "_polars_major_minor", lambda: (2, 0))
    monkeypatch.delenv("GFQL_POLARS_CPU_STREAMING", raising=False)
    monkeypatch.setattr(lazy, "_cpu_streaming_override", False)
    resident_policies = lazy.CPU_COLLECT_SITE_POLICIES
    out_of_core_chain = lazy.CpuCollectSitePolicy(
        lazy.CollectProfile.OUT_OF_CORE,
        lazy.CpuCollectSite.CHAIN,
        (2, 0),
        None,
        "in-memory",
        ("2.0.0",),
        "test",
    )
    monkeypatch.setattr(lazy, "CPU_COLLECT_SITE_POLICIES", resident_policies + (out_of_core_chain,))
    expected_resident = {
        lazy.CpuCollectSite.DEFAULT: None,
        lazy.CpuCollectSite.CHAIN: "in-memory",
        lazy.CpuCollectSite.VARIABLE_LENGTH: "in-memory",
        lazy.CpuCollectSite.ROW_FINISH: "in-memory",
    }

    for site, expected in expected_resident.items():
        assert lazy._cpu_collect_engine(site) == expected
    with lazy.collect_profile_mode(lazy.CollectProfile.OUT_OF_CORE):
        for site in lazy.CpuCollectSite:
            expected = "in-memory" if site is lazy.CpuCollectSite.CHAIN else "streaming"
            assert lazy._cpu_collect_engine(site) == expected
    for site, expected in expected_resident.items():
        assert lazy._cpu_collect_engine(site) == expected


def test_out_of_core_profile_resets_on_exception_and_is_context_local(monkeypatch):
    import contextvars
    from graphistry.compute.gfql import lazy

    monkeypatch.setattr(lazy, "_polars_major_minor", lambda: (2, 0))
    monkeypatch.delenv("GFQL_POLARS_CPU_STREAMING", raising=False)
    lazy.set_cpu_streaming(False)
    try:
        with lazy.collect_profile_mode(lazy.CollectProfile.OUT_OF_CORE):
            out_of_core_context = contextvars.copy_context()
        assert lazy.collect_profile() is lazy.CollectProfile.RESIDENT
        assert lazy._cpu_collect_engine(lazy.CpuCollectSite.CHAIN) == "in-memory"
        assert out_of_core_context.run(lazy.collect_profile) is lazy.CollectProfile.OUT_OF_CORE
        assert out_of_core_context.run(
            lambda: lazy._cpu_collect_engine(lazy.CpuCollectSite.CHAIN)
        ) == "streaming"
        assert lazy._cpu_collect_engine(lazy.CpuCollectSite.CHAIN) == "in-memory"

        with pytest.raises(RuntimeError, match="scope body failed"):
            with lazy.collect_profile_mode(lazy.CollectProfile.OUT_OF_CORE):
                assert lazy._cpu_collect_engine(lazy.CpuCollectSite.DEFAULT) == "streaming"
                raise RuntimeError("scope body failed")
        assert lazy.collect_profile() is lazy.CollectProfile.RESIDENT
        assert lazy._cpu_collect_engine(lazy.CpuCollectSite.CHAIN) == "in-memory"
    finally:
        lazy.set_cpu_streaming(None)


def test_installed_polars_version_selects_only_matching_policy():
    import polars as pl
    from graphistry.compute.gfql import lazy

    version = lazy._polars_major_minor()
    selected = "in-memory" if version is not None and version >= (2, 0) else None
    lazy.set_cpu_streaming(False)
    try:
        for site in lazy.CpuCollectSite:
            expected = selected if site in {
                lazy.CpuCollectSite.CHAIN,
                lazy.CpuCollectSite.VARIABLE_LENGTH,
                lazy.CpuCollectSite.ROW_FINISH,
            } else None
            assert lazy._cpu_collect_engine(site) == expected, (pl.__version__, site)
    finally:
        lazy.set_cpu_streaming(None)


def test_polars_version_parser_reads_leading_major_minor(monkeypatch):
    import polars as pl
    from graphistry.compute.gfql import lazy

    monkeypatch.setattr(pl, "__version__", "2.1.0rc1")
    lazy._polars_major_minor.cache_clear()
    assert lazy._polars_major_minor() == (2, 1)
    monkeypatch.setattr(pl, "__version__", "not-a-version")
    lazy._polars_major_minor.cache_clear()
    assert lazy._polars_major_minor() is None
    lazy._polars_major_minor.cache_clear()


def _tiny_polars_one_hop_graph(edge_count):
    nodes = pl.DataFrame({"id": list(range(edge_count + 1))})
    edges = pl.DataFrame({
        "s": list(range(edge_count)),
        "d": list(range(1, edge_count + 1)),
    })
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


def _installed_polars_at_least(major, minor):
    """Installed-Polars version predicate (the product's own major/minor shape)."""
    import re

    match = re.match(r"^(\d+)\.(\d+)", pl.__version__)
    if match is None:
        return False
    return (int(match.group(1)), int(match.group(2))) >= (major, minor)


def _row_finish_policy_spy(monkeypatch, seen):
    from graphistry.compute.gfql import lazy

    original_impl = lazy._cpu_collect_engine_impl

    def impl_spy(site=lazy.CpuCollectSite.DEFAULT, engine=None, *, known_rows=None, shape_key=None):
        resolved = original_impl(site, engine, known_rows=known_rows, shape_key=shape_key)
        if site is lazy.CpuCollectSite.ROW_FINISH:
            seen.append(resolved)
        return resolved

    monkeypatch.setattr(lazy, "_cpu_collect_engine_impl", impl_spy)


def _collect_engine_spy(monkeypatch, engines):
    original = pl.LazyFrame.collect

    def spy(self, *args, **kwargs):
        engines.append(kwargs.get("engine", "<polars-default>"))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(pl.LazyFrame, "collect", spy)


POLARS2_ENGINE_KWARG = _installed_polars_at_least(2, 0)
POLARS_AT_LEAST_FLOOR = _installed_polars_at_least(1, 29)


def _below_polars_floor():
    return pytest.mark.skipif(
        not POLARS_AT_LEAST_FLOOR, reason="Polars below the declared floor (polars>=1.29)"
    )


@_below_polars_floor()
def test_cpu_row_finish_streaming_threshold_below_at_above(monkeypatch):
    from graphistry.compute.gfql import lazy
    from graphistry.tests.compute.gfql.routes.switch import routes_off

    monkeypatch.setattr(lazy, "_polars_major_minor", lambda: (2, 2))
    monkeypatch.setattr(lazy, "_polars_thread_pool_size", lambda: 8)
    monkeypatch.delenv("GFQL_POLARS_CPU_STREAMING", raising=False)
    engines = []
    seen = []
    _collect_engine_spy(monkeypatch, engines)
    _row_finish_policy_spy(monkeypatch, seen)
    lazy.set_cpu_streaming(False)
    lazy.set_cpu_row_finish_streaming_min_edge_rows("group-count", 2)
    try:
        with routes_off(["cypher-fast"]):
            for edge_count, expected in ((1, "in-memory"), (2, "streaming"), (3, "streaming")):
                engines.clear()
                seen.clear()
                out = _tiny_polars_one_hop_graph(edge_count).gfql(
                    "MATCH (a)-[e]->(b) RETURN a.id AS src, count(*) AS n ORDER BY src", engine="polars"
                )
                assert out._nodes.height == edge_count
                # The resolved policy is the product contract on every Polars version.
                assert seen and seen[-1] == expected, (edge_count, seen)
                if POLARS2_ENGINE_KWARG:
                    assert engines == [expected], (edge_count, engines)
    finally:
        lazy.set_cpu_row_finish_streaming_min_edge_rows("group-count", None)
        lazy.set_cpu_streaming(None)


@_below_polars_floor()
def test_cpu_row_finish_streaming_requires_polars_2_2(monkeypatch):
    from graphistry.compute.gfql import lazy
    from graphistry.tests.compute.gfql.routes.switch import routes_off

    monkeypatch.setattr(lazy, "_polars_thread_pool_size", lambda: 8)
    monkeypatch.delenv("GFQL_POLARS_CPU_STREAMING", raising=False)
    engines = []
    seen = []
    _collect_engine_spy(monkeypatch, engines)
    _row_finish_policy_spy(monkeypatch, seen)
    lazy.set_cpu_streaming(False)
    lazy.set_cpu_row_finish_streaming_min_edge_rows("group-count", 2)
    try:
        with routes_off(["cypher-fast"]):
            for version, expected in (((2, 1), "in-memory"), ((2, 2), "streaming")):
                monkeypatch.setattr(lazy, "_polars_major_minor", lambda version=version: version)
                engines.clear()
                seen.clear()
                out = _tiny_polars_one_hop_graph(3).gfql(
                    "MATCH (a)-[e]->(b) RETURN a.id AS src, count(*) AS n ORDER BY src", engine="polars"
                )
                assert out._nodes.height == 3
                assert seen and seen[-1] == expected, (version, seen)
                if POLARS2_ENGINE_KWARG:
                    assert engines == [expected], (version, engines)
    finally:
        lazy.set_cpu_row_finish_streaming_min_edge_rows("group-count", None)
        lazy.set_cpu_streaming(None)


@_below_polars_floor()
def test_cpu_row_finish_shape_key_keeps_keyless_and_distinct_in_memory(monkeypatch):
    from graphistry.compute.gfql import lazy
    from graphistry.tests.compute.gfql.routes.switch import routes_off

    monkeypatch.setattr(lazy, "_polars_major_minor", lambda: (2, 2))
    monkeypatch.setattr(lazy, "_polars_thread_pool_size", lambda: 8)
    monkeypatch.delenv("GFQL_POLARS_CPU_STREAMING", raising=False)
    engines = []
    _collect_engine_spy(monkeypatch, engines)
    seen = []
    original_impl = lazy._cpu_collect_engine_impl

    def impl_spy(site=lazy.CpuCollectSite.DEFAULT, engine=None, *, known_rows=None, shape_key=None):
        resolved = original_impl(site, engine, known_rows=known_rows, shape_key=shape_key)
        if site is lazy.CpuCollectSite.ROW_FINISH:
            seen.append((known_rows, shape_key, resolved))
        return resolved

    monkeypatch.setattr(lazy, "_cpu_collect_engine_impl", impl_spy)
    lazy.set_cpu_streaming(False)
    lazy.set_cpu_row_finish_streaming_min_edge_rows("group-count", 2)
    graph = _tiny_polars_one_hop_graph(3)
    cases = (
        ("MATCH (a)-[e]->(b) RETURN a.id AS src, b.id AS dst", "projection", "in-memory"),
        ("MATCH (a)-[e]->(b) RETURN a.id AS src, count(*) AS n ORDER BY src", "group-count", "streaming"),
        ("MATCH (a)-[e]->(b) RETURN count(*) AS n", "keyless", "in-memory"),
        ("MATCH (a)-[e]->(b) RETURN a.id AS src, count(DISTINCT b.id) AS n", "group-count-distinct", "in-memory"),
    )
    try:
        with routes_off(["cypher-fast"]):
            for query, expected_shape, expected_engine in cases:
                engines.clear()
                seen.clear()
                out = graph.gfql(query, engine="polars")
                assert out._nodes.height >= 1
                assert seen and seen[-1][1] == expected_shape, (query, seen)
                assert seen[-1][2] == expected_engine, (query, seen)
                if POLARS2_ENGINE_KWARG:
                    assert engines == [expected_engine], (query, engines)
    finally:
        lazy.set_cpu_row_finish_streaming_min_edge_rows("group-count", None)
        lazy.set_cpu_streaming(None)


@_below_polars_floor()
def test_cpu_row_finish_size_policy_keeps_chain_and_variable_length_in_memory(monkeypatch):
    from graphistry.compute.gfql import lazy

    monkeypatch.setattr(lazy, "_polars_major_minor", lambda: (2, 2))
    monkeypatch.setattr(lazy, "_polars_thread_pool_size", lambda: 24)
    monkeypatch.delenv("GFQL_POLARS_CPU_STREAMING", raising=False)
    lazy.set_cpu_streaming(False)
    lazy.set_cpu_row_finish_streaming_min_edge_rows("group-count", 0)
    seen = []
    original_impl = lazy._cpu_collect_engine_impl

    def impl_spy(site=lazy.CpuCollectSite.DEFAULT, engine=None, *, known_rows=None, shape_key=None):
        resolved = original_impl(site, engine, known_rows=known_rows, shape_key=shape_key)
        seen.append((site, resolved))
        return resolved

    monkeypatch.setattr(lazy, "_cpu_collect_engine_impl", impl_spy)
    try:
        assert lazy._cpu_collect_engine_impl(
            lazy.CpuCollectSite.CHAIN, known_rows=5_000_000, shape_key="group-count"
        ) == "in-memory"
        assert lazy._cpu_collect_engine_impl(
            lazy.CpuCollectSite.VARIABLE_LENGTH, known_rows=5_000_000, shape_key="group-count"
        ) == "in-memory"
        assert lazy._cpu_collect_engine_impl(
            lazy.CpuCollectSite.ROW_FINISH, known_rows=5_000_000, shape_key="group-count"
        ) == "streaming"
        seen.clear()
        graph = _tiny_polars_one_hop_graph(3)
        assert graph.gfql("MATCH (a)-[*1..2]->(b) RETURN a.id AS src, b.id AS dst", engine="polars")._nodes.height > 0
        assert any(site is lazy.CpuCollectSite.CHAIN and resolved == "in-memory" for site, resolved in seen)
        assert any(site is lazy.CpuCollectSite.ROW_FINISH and resolved == "in-memory" for site, resolved in seen)
        seen.clear()
        grouped = "MATCH (a)-[*1..2]->(b) RETURN a.id AS src, count(*) AS n ORDER BY src"
        assert graph.gfql(grouped, engine="polars")._nodes.height > 0
        assert any(site is lazy.CpuCollectSite.ROW_FINISH and resolved == "streaming" for site, resolved in seen)
    finally:
        lazy.set_cpu_row_finish_streaming_min_edge_rows("group-count", None)
        lazy.set_cpu_streaming(None)


def test_cpu_row_finish_streaming_threshold_override_validation():
    from graphistry.compute.gfql import lazy

    assert lazy.CPU_ROW_FINISH_STREAMING_MIN_EDGE_ROWS == {
        ("low", "group-count"): 3_000_000,
        ("high", "group-count"): 1_000_000,
    }
    try:
        lazy.set_cpu_row_finish_streaming_min_edge_rows("group-count", 123)
        assert lazy.cpu_row_finish_streaming_min_edge_rows("group-count", threads=8) == 123
        lazy.set_cpu_row_finish_streaming_min_edge_rows("group-count", None)
        assert lazy.cpu_row_finish_streaming_min_edge_rows("group-count", threads=8) == 3_000_000
        with pytest.raises(ValueError):
            lazy.set_cpu_row_finish_streaming_min_edge_rows("group-count", -1)
        with pytest.raises(ValueError):
            lazy.set_cpu_row_finish_streaming_min_edge_rows("group-count", True)
        for not_streaming in ("projection", "keyless"):
            with pytest.raises(ValueError):
                lazy.set_cpu_row_finish_streaming_min_edge_rows(not_streaming, 5)
            with pytest.raises(ValueError):
                lazy.cpu_row_finish_streaming_min_edge_rows(not_streaming, threads=8)
    finally:
        lazy.set_cpu_row_finish_streaming_min_edge_rows("group-count", None)


def _null_tie_duplicate_graph():
    """60 sources, null keys, tied counts and parallel edges, in scrambled row order."""
    ids = [(i * 37) % 60 for i in range(60)]
    nodes = pd.DataFrame({
        "id": ids,
        "k": [None if i % 11 == 0 else "k%02d" % (i % 13) for i in ids],
        "g": [i % 3 for i in ids],
    })
    pairs = [(i, (i * 7 + j) % 60) for i in ids for j in range(1 + i % 4)]
    pairs += pairs[::9]
    edges = pd.DataFrame({"s": [s for s, _ in pairs], "d": [d for _, d in pairs]})
    return nodes, edges


GROUPED_STREAMING_QUERIES = {
    "null-keys": "MATCH (a)-[e]->(b) RETURN a.k AS k, count(*) AS n ORDER BY k",
    "ties": "MATCH (a)-[e]->(b) RETURN a.id AS src, count(*) AS n ORDER BY n, src",
    "desc": "MATCH (a)-[e]->(b) RETURN a.id AS src, count(*) AS n ORDER BY n DESC, src DESC",
    "two-keys": "MATCH (a)-[e]->(b) RETURN a.g AS g, a.k AS k, count(*) AS n ORDER BY g DESC, k",
    "renamed-key": "MATCH (a)-[e]->(b) WITH a.id AS who, count(*) AS n RETURN who AS person, n ORDER BY person DESC",
    "duplicates": "MATCH (a)-[e]->(b) RETURN b.id AS dst, count(*) AS n ORDER BY dst",
    "empty": "MATCH (a)-[e]->(b) WHERE a.g = 7 RETURN a.id AS src, count(*) AS n ORDER BY src",
}


def _ordered_rows(frame):
    pdf = frame.to_pandas() if isinstance(frame, pl.DataFrame) else frame
    return [tuple(None if pd.isna(v) else v for v in row) for row in pdf.itertuples(index=False)], list(pdf.columns)


@_below_polars_floor()
@pytest.mark.parametrize("name", sorted(GROUPED_STREAMING_QUERIES))
def test_cpu_row_finish_streaming_keeps_grouped_values_and_order(monkeypatch, name):
    from graphistry.compute.gfql import lazy
    from graphistry.tests.compute.gfql.routes.switch import routes_off

    query = GROUPED_STREAMING_QUERIES[name]
    nodes, edges = _null_tie_duplicate_graph()
    oracle = _ordered_rows(graphistry.nodes(nodes, "id").edges(edges, "s", "d").gfql(query, engine="pandas")._nodes)
    assert (len(oracle[0]) == 0) == (name == "empty")
    graph = graphistry.nodes(pl.from_pandas(nodes), "id").edges(pl.from_pandas(edges), "s", "d")
    monkeypatch.setattr(lazy, "_polars_major_minor", lambda: (2, 2))
    monkeypatch.delenv("GFQL_POLARS_CPU_STREAMING", raising=False)
    seen = []
    _row_finish_policy_spy(monkeypatch, seen)
    lazy.set_cpu_streaming(False)
    try:
        with routes_off(["cypher-fast"]):
            for threshold, expected in ((0, "streaming"), (10_000_000, "in-memory")):
                lazy.set_cpu_row_finish_streaming_min_edge_rows("group-count", threshold)
                seen.clear()
                got = _ordered_rows(graph.gfql(query, engine="polars")._nodes)
                assert seen and seen[-1] == expected, (name, seen)
                assert got == oracle, (name, expected)
    finally:
        lazy.set_cpu_row_finish_streaming_min_edge_rows("group-count", None)
        lazy.set_cpu_streaming(None)


@_below_polars_floor()
def test_cpu_row_finish_projection_never_streams(monkeypatch):
    from graphistry.compute.gfql import lazy

    monkeypatch.setattr(lazy, "_polars_major_minor", lambda: (2, 2))
    monkeypatch.setattr(lazy, "_polars_thread_pool_size", lambda: 24)
    monkeypatch.delenv("GFQL_POLARS_CPU_STREAMING", raising=False)
    seen = []
    _row_finish_policy_spy(monkeypatch, seen)
    lazy.set_cpu_streaming(False)
    lazy.set_cpu_row_finish_streaming_min_edge_rows("group-count", 0)
    try:
        out = _tiny_polars_one_hop_graph(3).gfql("MATCH (a)-[e]->(b) RETURN a.id AS src, b.id AS dst", engine="polars")
        assert out._nodes.height == 3
        assert seen and seen[-1] == "in-memory", seen
    finally:
        lazy.set_cpu_row_finish_streaming_min_edge_rows("group-count", None)
        lazy.set_cpu_streaming(None)


@pytest.mark.parametrize(
    "threads,shape,threshold",
    [
        (1, "group-count", 3_000_000),
        (8, "group-count", 3_000_000),
        (16, "group-count", 3_000_000),
        (23, "group-count", 3_000_000),
        (24, "group-count", 1_000_000),
        (64, "group-count", 1_000_000),
    ],
)
def test_cpu_row_finish_thread_band_table_below_at_above(monkeypatch, threads, shape, threshold):
    from graphistry.compute.gfql import lazy

    monkeypatch.setattr(lazy, "_polars_major_minor", lambda: (2, 2))
    monkeypatch.setattr(lazy, "_polars_thread_pool_size", lambda: threads)
    site = lazy.CpuCollectSite.ROW_FINISH
    profile = lazy.CollectProfile.RESIDENT
    assert lazy.cpu_row_finish_streaming_min_edge_rows(shape) == threshold
    assert lazy._row_finish_streams(site, profile, threshold - 1, shape) is False
    assert lazy._row_finish_streams(site, profile, threshold, shape) is True
    assert lazy._row_finish_streams(site, profile, threshold + 1, shape) is True


def test_cpu_row_finish_thread_band_boundary():
    from graphistry.compute.gfql import lazy

    assert lazy.cpu_row_finish_thread_band(1) == "low"
    assert lazy.cpu_row_finish_thread_band(8) == "low"
    assert lazy.cpu_row_finish_thread_band(23) == "low"
    assert lazy.cpu_row_finish_thread_band(24) == "high"
    assert lazy.cpu_row_finish_thread_band(64) == "high"


def test_cpu_row_finish_streams_reads_thread_pool_size_once(monkeypatch):
    from graphistry.compute.gfql import lazy

    monkeypatch.setattr(lazy, "_polars_major_minor", lambda: (2, 2))
    calls = []

    def size():
        calls.append(1)
        return 8

    monkeypatch.setattr(lazy, "_polars_thread_pool_size", size)
    site = lazy.CpuCollectSite.ROW_FINISH
    profile = lazy.CollectProfile.RESIDENT
    assert lazy._row_finish_streams(site, profile, 3_000_000, "group-count") is True
    assert calls == [1]
    calls.clear()
    assert lazy._row_finish_streams(site, profile, None, "group-count") is False
    assert lazy._row_finish_streams(site, profile, 10**9, "projection") is False
    assert lazy._row_finish_streams(site, profile, 5, "keyless") is False
    assert calls == []


def test_cpu_row_finish_shape_key_uses_constant_projection_for_keyless():
    from graphistry.compute.ast import ASTCall
    from graphistry.compute.gfql.lazy.engine.polars.chain import _row_finish_shape_key

    def calls_for(items, aggregations):
        return [
            ASTCall("rows", {"binding_ops": []}),
            ASTCall("with_", {"items": [list(item) for item in items]}),
            ASTCall(
                "group_by",
                {
                    "keys": [item[0] for item in items],
                    "aggregations": aggregations,
                },
            ),
        ]

    assert _row_finish_shape_key(calls_for([("g", 1)], [["n", "count"]]), 0) == "keyless"
    assert _row_finish_shape_key(calls_for([("g", "a.id")], [["n", "count"]]), 0) == "group-count"
    assert _row_finish_shape_key(
        calls_for([("g", "a.id")], [["n", "count_distinct", "a.tail"]]), 0
    ) == "group-count-distinct"
    assert _row_finish_shape_key(
        calls_for([("g", "a.id")], [["n", "collect_distinct", "a.tail"]]), 0
    ) == "group-count-distinct"
    assert _row_finish_shape_key(
        calls_for([("g", "a.id"), ("k", 1)], [["n", "count"]]), 0
    ) == "group-count"


def test_collect_choice_precedence_and_single_debug_log(monkeypatch, caplog):
    import logging
    from graphistry.compute.gfql import lazy

    gpu_engine = object()
    monkeypatch.setattr(lazy, "_engine_for", lambda target: gpu_engine)
    monkeypatch.setattr(lazy, "_polars_major_minor", lambda: (2, 0))
    monkeypatch.delenv("GFQL_POLARS_CPU_STREAMING", raising=False)
    site = lazy.CpuCollectSite.CHAIN
    try:
        lazy.set_cpu_streaming(False)
        assert lazy._collect_engine(lazy.ExecutionTarget.CPU, site, "auto") == "auto"
        lazy.set_cpu_streaming(True)
        assert lazy._collect_engine(lazy.ExecutionTarget.CPU, site, None) == "streaming"
        assert lazy._collect_engine(lazy.ExecutionTarget.GPU, site, "auto") == "auto"
        assert lazy._collect_engine(lazy.ExecutionTarget.GPU, site, None) is gpu_engine
        lazy.set_cpu_streaming(False)
        assert lazy._collect_engine(lazy.ExecutionTarget.GPU, site, None) is gpu_engine
        lazy._logged_collect_choices.clear()
        caplog.clear()
        with caplog.at_level(logging.DEBUG, logger=lazy.__name__):
            lazy._log_collect_choice(site, None)
            lazy._log_collect_choice(site, None)
        messages = [record.getMessage() for record in caplog.records if "GFQL Polars collect profile=" in record.getMessage()]
        assert len(messages) == 1
        assert "profile=resident" in messages[0] and "site=chain" in messages[0]
        assert "version=2.0" in messages[0] and "engine=polars-default" in messages[0]
    finally:
        lazy.set_cpu_streaming(None)


def test_gfql_product_collects_use_central_helper():
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parents[4] / "graphistry" / "compute" / "gfql"
    helper = Path("lazy/__init__.py")
    allowlist = {}
    violations = []
    for path in root.rglob("*.py"):
        relative = path.relative_to(root)
        if relative == helper:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            direct_collect = node.func.attr == "collect"
            collect_all = node.func.attr == "collect_all" and isinstance(node.func.value, ast.Name) and node.func.value.id == "pl"
            if direct_collect or collect_all:
                key = relative.as_posix()
                if key not in allowlist:
                    violations.append("%s:%s" % (key, node.lineno))
    assert not violations, (
        "GFQL collect calls must use lazy.collect(), lazy.collect_cpu(), or lazy.collect_all(); "
        "bounded Parquet paths must enter lazy.collect_profile_mode(CollectProfile.OUT_OF_CORE): "
        + ", ".join(violations)
    )


def test_gpu_collect_helpers_keep_the_gpu_engine(monkeypatch):
    """The CPU engine default must not replace the explicit active GPU engine."""
    import polars as pl
    from graphistry.compute.gfql import lazy
    from graphistry.compute.gfql.lazy import (
        CollectProfile, ExecutionTarget, collect, collect_all,
        collect_profile_mode, target_mode,
    )

    gpu_engine = object()
    captured = []
    monkeypatch.setattr(lazy, "_engine_for", lambda target: gpu_engine)

    class FakeLazyFrame:
        def collect(self, engine=None):
            captured.append(engine)
            return "collected"

    collect_all_calls = []

    def collect_all_with_engine(frames, engine=None):
        collect_all_calls.append(engine)
        return ["collected"] * len(frames)

    monkeypatch.setattr(pl, "collect_all", collect_all_with_engine)
    frame = FakeLazyFrame()
    lazy.set_cpu_streaming(True)
    try:
        with target_mode(ExecutionTarget.GPU):
            assert collect(frame, site=lazy.CpuCollectSite.CHAIN) == "collected"
            assert collect_all([frame], site=lazy.CpuCollectSite.CHAIN) == ["collected"]
            with collect_profile_mode(CollectProfile.OUT_OF_CORE):
                assert collect(frame, site=lazy.CpuCollectSite.CHAIN) == "collected"
                assert collect_all([frame], site=lazy.CpuCollectSite.CHAIN) == ["collected"]
    finally:
        lazy.set_cpu_streaming(None)
    assert captured == [gpu_engine, gpu_engine, gpu_engine, gpu_engine]
    assert collect_all_calls == []


def test_gpu_chain_combine_uses_central_collect_all(monkeypatch):
    from graphistry.compute.gfql import lazy
    from graphistry.compute.gfql.lazy import ExecutionTarget, target_mode

    collect_all_calls = []

    def collect_all_spy(lazy_frames, *args, **kwargs):
        collect_all_calls.append(len(lazy_frames))
        return [frame.collect(engine="cpu") for frame in lazy_frames]

    monkeypatch.setattr(lazy, "collect_all", collect_all_spy)
    graph = graphistry.nodes(pl.from_pandas(NODES), "id").edges(pl.from_pandas(EDGES), "s", "d")
    traversal = [n({"id": "a"}), e_forward(hops=2), n()]
    expected = graph.gfql(traversal, engine="pandas")
    with target_mode(ExecutionTarget.GPU):
        actual = graph.gfql(traversal, engine="polars")
    assert collect_all_calls
    assert actual._nodes is not None and expected._nodes is not None
    assert sorted(actual._nodes["id"].to_list()) == sorted(expected._nodes["id"].to_list())


def test_chain_alias_restore_gpu_boundaries(monkeypatch):
    from graphistry.compute.gfql import lazy
    from graphistry.compute.gfql.lazy import ExecutionTarget, target_mode
    from graphistry.compute.gfql.lazy.engine.polars.chain import (
        _step_edges_with_source_columns, _with_source_column_instead_of_marker,
    )

    calls = []

    def collect_spy(lazy_frame, **kwargs):
        calls.append(lazy_frame)
        return lazy_frame.collect(engine="cpu")

    monkeypatch.setattr(lazy, "collect", collect_spy)
    graph = graphistry.nodes(pl.from_pandas(NODES), "id").edges(
        pl.from_pandas(EDGES).with_row_index("index"), "s", "d")
    step = graphistry.edges(pl.from_pandas(EDGES).with_row_index("index"), "s", "d")
    marked = pl.from_pandas(NODES).with_columns(pl.lit(True).alias("kind"))
    with target_mode(ExecutionTarget.GPU):
        step_edges = _step_edges_with_source_columns(graph, step, "index")
        restored = _with_source_column_instead_of_marker(marked, graph, "id", "kind")
        restored_lazy = _with_source_column_instead_of_marker(marked.lazy(), graph, "id", "kind")
    assert len(calls) == 2
    assert isinstance(step_edges, pl.DataFrame)
    assert isinstance(restored, pl.DataFrame)
    assert isinstance(restored_lazy, pl.LazyFrame)
    assert step_edges["index"].to_list() == list(range(len(EDGES)))
    assert restored["kind"].to_list() == NODES["kind"].tolist()


@pytest.mark.skipif(not POLARS_GPU_LANE, reason="requires TEST_POLARS_GPU=1 and cudf-polars")
def test_chain_alias_restore_rapids_parity():
    from graphistry.compute.gfql.lazy import ExecutionTarget, target_mode
    from graphistry.compute.gfql.lazy.engine.polars.chain import (
        _step_edges_with_source_columns, _with_source_column_instead_of_marker,
    )

    graph = graphistry.nodes(pl.from_pandas(NODES), "id").edges(
        pl.from_pandas(EDGES).with_row_index("index"), "s", "d")
    step = graphistry.edges(pl.from_pandas(EDGES).with_row_index("index"), "s", "d")
    marked = pl.from_pandas(NODES).with_columns(pl.lit(True).alias("kind"))
    with target_mode(ExecutionTarget.GPU):
        actual_edges = _step_edges_with_source_columns(graph, step, "index")
        actual_nodes = _with_source_column_instead_of_marker(marked, graph, "id", "kind")
    assert actual_edges["index"].to_list() == list(range(len(EDGES)))
    assert actual_nodes["kind"].to_list() == NODES["kind"].tolist()


def test_gpu_seed_carry_propagation_uses_central_collect(monkeypatch):
    from graphistry.compute.gfql import lazy
    from graphistry.compute.gfql.lazy import ExecutionTarget, target_mode

    calls = []

    def collect_spy(lazy_frame, **kwargs):
        calls.append(lazy_frame)
        return lazy_frame.collect(engine="cpu")

    monkeypatch.setattr(lazy, "collect", collect_spy)
    nodes = pl.DataFrame({"id": ["a", "b", "c"], "num": [1, 2, 3]})
    edges = pl.DataFrame({"src": ["a", "b"], "dst": ["b", "c"]})
    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    query = (
        "MATCH (a) WITH a, a.num AS property "
        "MATCH (a)-[]->(b) "
        "RETURN a.id AS aid, property, b.id AS bid ORDER BY aid"
    )
    expected = graph.gfql(query, engine="pandas")._nodes.to_dict(orient="records")
    with target_mode(ExecutionTarget.GPU):
        actual = graph.gfql(query, engine="polars")._nodes
    assert calls
    assert actual.to_dicts() == expected


@pytest.mark.skipif(not POLARS_GPU_LANE, reason="requires TEST_POLARS_GPU=1 and cudf-polars")
def test_gpu_seed_carry_propagation_rapids_parity():
    from graphistry.compute.gfql.lazy import ExecutionTarget, target_mode

    nodes = pl.DataFrame({"id": ["a", "b", "c"], "num": [1, 2, 3]})
    edges = pl.DataFrame({"src": ["a", "b"], "dst": ["b", "c"]})
    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    query = (
        "MATCH (a) WITH a, a.num AS property "
        "MATCH (a)-[]->(b) "
        "RETURN a.id AS aid, property, b.id AS bid ORDER BY aid"
    )
    expected = graph.gfql(query, engine="pandas")._nodes.to_dict(orient="records")
    with target_mode(ExecutionTarget.GPU):
        actual = graph.gfql(query, engine="polars-gpu")._nodes
    assert actual.to_dicts() == expected


@pytest.mark.skipif(not POLARS_GPU_LANE, reason="requires TEST_POLARS_GPU=1 and cudf-polars")
def test_gpu_chain_combine_rapids_parity():
    from graphistry.compute.gfql.lazy import ExecutionTarget, target_mode

    graph = graphistry.nodes(pl.from_pandas(NODES), "id").edges(pl.from_pandas(EDGES), "s", "d")
    traversal = [n({"id": "a"}), e_forward(hops=2), n()]
    expected = graph.gfql(traversal, engine="pandas")
    with target_mode(ExecutionTarget.GPU):
        actual = graph.gfql(traversal, engine="polars-gpu")
    assert actual._nodes is not None and expected._nodes is not None
    assert sorted(actual._nodes["id"].to_list()) == sorted(expected._nodes["id"].to_list())


def test_gpu_predicate_filter_dispatches_and_cpu_stays_lazy(monkeypatch):
    import polars as pl
    from graphistry.compute.gfql.lazy import ExecutionTarget, target_mode
    from graphistry.compute.gfql import lazy
    from graphistry.compute.gfql.lazy.engine.polars.predicates import filter_by_dict_polars

    frame = pl.DataFrame({
        "id": [0, 1, 2, 3], "number": [0.0, 1.5, None, 3.0],
        "text": ["x", "", None, "xy"], "flag": [False, True, None, True],
    })
    calls = []

    def collect_active_spy(lazy_frame, **kwargs):
        calls.append(lazy_frame)
        return lazy_frame.collect()

    monkeypatch.setattr(lazy, "collect_active", collect_active_spy)
    filters = [
        None,
        {},
        {"id": 1},
        {"number": 1.5, "flag": True},
        {"text": "xy"},
        {"id": [1, 3]},
        {"number": between(1, 3)},
        {"id": None},
    ]
    for filter_dict in filters:
        eager = filter_by_dict_polars(frame, filter_dict)
        lazy_result = filter_by_dict_polars(frame.lazy(), filter_dict)
        assert isinstance(eager, pl.DataFrame)
        assert isinstance(lazy_result, pl.LazyFrame)
        assert eager.to_dicts() == lazy_result.collect().to_dicts()
    assert calls == []
    with target_mode(ExecutionTarget.GPU):
        for filter_dict in (None, {}):
            assert filter_by_dict_polars(frame, filter_dict) is frame
            lazy_result = filter_by_dict_polars(frame.lazy(), filter_dict)
            assert isinstance(lazy_result, pl.LazyFrame)
            assert lazy_result is not frame
    with target_mode(ExecutionTarget.GPU):
        gpu = filter_by_dict_polars(frame, {"id": [1, 3]})
    assert len(calls) == 1
    assert gpu["id"].to_list() == [1, 3]
    eager_gpu_calls = len(calls)
    with target_mode(ExecutionTarget.GPU):
        lazy_gpu = filter_by_dict_polars(frame.lazy(), {"id": [1, 3]})
    assert isinstance(lazy_gpu, pl.LazyFrame)
    assert len(calls) == eager_gpu_calls


@pytest.mark.skipif(not POLARS_GPU_LANE, reason="requires TEST_POLARS_GPU=1 and cudf-polars")
def test_gpu_predicate_filter_real_rapids_parity():
    from graphistry.compute.gfql.lazy import ExecutionTarget, target_mode
    from graphistry.compute.gfql.lazy.engine.polars.predicates import filter_by_dict_polars

    frame = pl.DataFrame({"id": [0, 1, 2, 3], "kind": ["x", "y", None, "y"]})
    with target_mode(ExecutionTarget.GPU):
        lazy_actual = filter_by_dict_polars(frame.lazy(), {"kind": "y"})
        assert isinstance(lazy_actual, pl.LazyFrame)
        actual = lazy_actual.collect(engine="gpu")
    assert actual["id"].to_list() == [1, 3]


def test_gpu_collect_all_uses_individual_collects(monkeypatch):
    import polars as pl
    from graphistry.compute.gfql import lazy
    from graphistry.compute.gfql.lazy import ExecutionTarget, collect_all, target_mode

    gpu_engine = object()
    collect_all_calls = []
    collect_calls = []
    monkeypatch.setattr(lazy, "_engine_for", lambda target: gpu_engine)
    monkeypatch.setattr(pl, "collect_all", lambda *args, **kwargs: collect_all_calls.append(args))

    class FakeLazyFrame:
        def collect(self, engine=None):
            collect_calls.append(engine)
            return "collected"

    with target_mode(ExecutionTarget.GPU):
        assert collect_all([FakeLazyFrame(), FakeLazyFrame()]) == ["collected", "collected"]

    assert collect_all_calls == []
    assert collect_calls == [gpu_engine, gpu_engine]


def test_collect_all_falls_back_when_engine_keyword_is_unsupported(monkeypatch):
    import polars as pl
    from graphistry.compute.gfql import lazy
    from graphistry.compute.gfql.lazy import ExecutionTarget, collect_all, target_mode

    attempted = []
    collected = []

    def unsupported_collect_all(frames, **kwargs):
        attempted.append((frames, kwargs))
        raise TypeError("unexpected keyword argument 'engine'")

    class FakeLazyFrame:
        def collect(self, engine=None):
            collected.append(engine)
            return "collected"

    monkeypatch.setattr(lazy, "named_collect_engines_supported_here", lambda: True)
    monkeypatch.setattr(pl, "collect_all", unsupported_collect_all)
    with target_mode(ExecutionTarget.CPU):
        frames = [FakeLazyFrame(), FakeLazyFrame()]
        assert collect_all(frames, engine="streaming") == ["collected", "collected"]

    assert attempted == [(frames, {"engine": "streaming"})]
    assert collected == ["streaming", "streaming"]


def test_former_direct_collect_stays_cpu_under_gpu_target(monkeypatch):
    """Former direct CPU input materialization must not inherit the GPU engine."""
    import polars as pl
    from graphistry.compute.gfql import lazy
    from graphistry.compute.gfql.lazy import ExecutionTarget, target_mode
    from graphistry.compute.gfql.lazy.engine.polars.hop import _with_every_lazy_input_collected

    gpu_engine = object()
    captured = []
    monkeypatch.setattr(lazy, "_engine_for", lambda target: gpu_engine)
    original_collect = pl.LazyFrame.collect

    def collect_spy(frame, *args, **kwargs):
        engine = kwargs.get("engine")
        captured.append(engine)
        if engine is gpu_engine:
            return original_collect(frame)
        return original_collect(frame, *args, **kwargs)

    monkeypatch.setattr(pl.LazyFrame, "collect", collect_spy)
    graph = graphistry.nodes(pl.DataFrame({"id": [0, 1]}).lazy(), "id").edges(
        pl.DataFrame({"src": [0], "dst": [1]}).lazy(), "src", "dst",
    )
    start_nodes = pl.DataFrame({"id": [0]}).lazy()
    lazy.set_cpu_streaming(True)
    try:
        with target_mode(ExecutionTarget.GPU):
            normalized, normalized_seeds = _with_every_lazy_input_collected(graph, start_nodes)
    finally:
        lazy.set_cpu_streaming(None)

    assert isinstance(normalized._nodes, pl.DataFrame)
    assert isinstance(normalized._edges, pl.DataFrame)
    assert isinstance(normalized_seeds, pl.DataFrame)
    assert captured == ["streaming" if lazy.named_collect_engines_supported_here() else None] * 3


def test_cpu_collect_is_used_for_lazy_reentry_and_count_table():
    """Lazy reentry tables and row counts use the shared CPU collect helper."""
    from graphistry.Engine import Engine
    from graphistry.compute.gfql.cypher.reentry.execution import _serving_engine_base_graph
    from graphistry.compute.gfql.row.frame_ops import count_table

    nodes = pl.DataFrame({"id": [0, 1]}).lazy()
    edges = pl.DataFrame({"src": [0], "dst": [1]}).lazy()
    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")

    served = _serving_engine_base_graph(graph, Engine.POLARS)
    assert isinstance(served._nodes, pl.DataFrame)
    assert isinstance(served._edges, pl.DataFrame)

    counted = count_table(graph, table="nodes", alias="n")
    assert counted._nodes.to_dicts() == [{"n": 2}]


def test_cpu_collect_covers_remaining_lazy_polars_paths():
    """The shared CPU collector handles lazy degrees, row seeds, and empty-row filling."""
    from graphistry.compute.ast import n as node
    from graphistry.compute.chain import serialize_binding_ops
    from graphistry.compute.gfql.lazy.engine.polars.degrees import get_indegrees_polars
    from graphistry.compute.gfql.lazy.engine.polars.pattern_apply import rows_binding_ops_polars
    from graphistry.compute.gfql.lazy.engine.polars.row_pipeline import fill_empty_row_polars

    empty_edges = pl.DataFrame(
        schema={"src": pl.Int64, "dst": pl.Int64},
    ).lazy()
    degree_graph = graphistry.nodes(pl.DataFrame({"id": [0, 1]}), "id").edges(
        empty_edges, "src", "dst",
    )
    degree_graph = get_indegrees_polars(degree_graph)
    assert degree_graph._nodes.get_column("degree_in").to_list() == [0, 0]

    seed_graph = graphistry.nodes(pl.DataFrame({"id": [0, 1]}), "id")
    seed_graph._gfql_start_nodes = pl.DataFrame({"id": [1]}).lazy()
    seeded_rows = rows_binding_ops_polars(
        seed_graph, serialize_binding_ops([node(name="a")]),
    )
    assert seeded_rows._nodes.get_column("id").to_list() == [1]

    empty_nodes = graphistry.nodes(pl.DataFrame(schema={"id": pl.Int64}).lazy(), "id")
    filled = fill_empty_row_polars(empty_nodes, {"id": 0, "count": 0})
    assert filled._nodes.to_dicts() == [{"id": 0, "count": 0}]


def test_gpu_target_raises_not_silent_cpu_fallback():
    """NO-CHEATING: a non-GPU-executable plan node must RAISE (NIE naming engine='polars'),
    never silently run on CPU as a "GPU result". No real GPU in CI, so a fake LazyFrame whose
    collect() fails drives the path; the failure must be translated, not swallowed."""
    import pytest
    import polars as pl
    from graphistry.compute.gfql.lazy import (
        collect, target_mode, ExecutionTarget, _gpu_raise,
    )

    # pure translation: any GPU-exec failure -> NotImplementedError naming the CPU escape hatch
    err = _gpu_raise(ValueError("node X has no GPU implementation"))
    assert isinstance(err, NotImplementedError)
    assert "polars-gpu" in str(err) and "engine='polars'" in str(err)
    assert "node X has no GPU implementation" in str(err)

    if not hasattr(pl, "GPUEngine"):
        pytest.skip("polars build lacks GPUEngine; collect() GPU-target path needs it")

    class _FakeLF:
        def collect(self, engine=None):  # signature matches pl.LazyFrame.collect(engine=...)
            assert engine is not None     # GPU target must pass a GPUEngine, not None
            raise RuntimeError("GPU executor cannot run this node")

    with target_mode(ExecutionTarget.GPU):
        with pytest.raises(NotImplementedError) as ei:
            collect(_FakeLF())
    assert "engine='polars'" in str(ei.value)


def test_engine_polars_clean_dependency_errors():
    """Missing polars / cudf_polars -> a CLEAN actionable install error, not a cryptic deep ImportError
    nor mislabeled not-GPU-capable; guards live at the chain dispatch (compute/chain.py), pre-coercion."""
    import builtins
    import importlib.util
    import pytest
    import pandas as pd
    import graphistry
    from graphistry.compute.ast import n

    g = (graphistry.nodes(pd.DataFrame({"id": [0, 1]}), "id")
         .edges(pd.DataFrame({"s": [0], "d": [1]}), "s", "d"))

    # (1) polars not installed -> clean "requires the 'polars' package" (simulate the import failing)
    _orig_import = builtins.__import__

    def _block_polars(name, *a, **k):
        if name == "polars" or name.startswith("polars."):
            raise ImportError("No module named 'polars'")
        return _orig_import(name, *a, **k)

    builtins.__import__ = _block_polars
    try:
        with pytest.raises(ImportError, match=r"requires the 'polars' package"):
            g.gfql([n()], engine="polars")
    finally:
        builtins.__import__ = _orig_import

    # (2) polars-gpu without the RAPIDS cudf_polars stack -> clean RAPIDS install message
    # (distinct from the genuine not-GPU-capable signal). Skip where cudf_polars IS present.
    if importlib.util.find_spec("cudf_polars") is None:
        with pytest.raises(ImportError, match=r"cudf_polars"):
            g.gfql([n()], engine="polars-gpu")


def test_gpu_executor_mode_flag(monkeypatch):
    """GFQL_POLARS_GPU_EXECUTOR selects the cudf-polars executor: default 'in-memory', opt-in
    'streaming' (larger-than-device escape hatch), invalid -> in-memory; raise_on_fail stays True
    (NO-CHEATING) regardless. Mocks pl.GPUEngine so no GPU is needed."""
    import polars as pl
    from graphistry.compute.gfql import lazy
    from graphistry.compute.gfql.lazy import _engine_for, ExecutionTarget

    captured = {}

    class _FakeGPUEngine:
        def __init__(self, **kw):
            captured.clear()
            captured.update(kw)

    monkeypatch.setattr(pl, "GPUEngine", _FakeGPUEngine)

    try:
        lazy.set_gpu_executor("in-memory")
        _engine_for(ExecutionTarget.GPU)
        assert captured == {"executor": "in-memory", "raise_on_fail": True}

        lazy.set_gpu_executor("streaming")
        _engine_for(ExecutionTarget.GPU)
        assert captured["executor"] == "streaming" and captured["raise_on_fail"] is True

        # the Python setter is strict; the env path falls back to in-memory on invalid
        with pytest.raises(ValueError):
            lazy.set_gpu_executor("bogus")
        lazy.set_gpu_executor(None)
        monkeypatch.setenv("GFQL_POLARS_GPU_EXECUTOR", "bogus")
        _engine_for(ExecutionTarget.GPU)
        assert captured["executor"] == "in-memory"  # invalid env value falls back
    finally:
        lazy.set_gpu_executor(None)

    # CPU target unaffected (returns None, no engine)
    assert _engine_for(ExecutionTarget.CPU) is None


def test_polars_config_python_settable_and_live(monkeypatch):
    """Polars execution knobs are Python-settable (not env-only) and read LIVE (not frozen at
    import): Python override > env var > default."""
    from graphistry.compute.gfql import lazy
    try:
        # defaults
        monkeypatch.delenv("GFQL_POLARS_CPU_STREAMING", raising=False)
        lazy.set_cpu_streaming(None)
        assert lazy.cpu_streaming() is False
        # Python override
        lazy.set_cpu_streaming(True)
        assert lazy.cpu_streaming() is True
        # None resets to env; env is read LIVE (the bug: it used to be frozen at import)
        lazy.set_cpu_streaming(None)
        monkeypatch.setenv("GFQL_POLARS_CPU_STREAMING", "1")
        assert lazy.cpu_streaming() is True
        # Python override beats env
        lazy.set_cpu_streaming(False)
        assert lazy.cpu_streaming() is False
        # gpu_executor default + override + strict setter
        lazy.set_gpu_executor(None)
        monkeypatch.delenv("GFQL_POLARS_GPU_EXECUTOR", raising=False)
        assert lazy.gpu_executor() == "in-memory"
        lazy.set_gpu_executor("streaming")
        assert lazy.gpu_executor() == "streaming"
        with pytest.raises(ValueError):
            lazy.set_gpu_executor("nonsense")
    finally:
        lazy.set_cpu_streaming(None)
        lazy.set_gpu_executor(None)


def test_engine_polars_call_offengine_modality_gated():
    """PHASE 12: an analytic with no native polars impl runs OFF-ENGINE as a MODE-GATED modality
    switch, not a silent bridge: call_mode='auto' (default) runs on pandas and coerces back to
    polars on BOTH chain and DAG surfaces; 'strict' declines (NIE) on both; engine='pandas'
    unaffected. (Degrees lower natively; hypergraph stands in as the pandas-only analytic.)"""
    import warnings
    import pytest
    import pandas as pd
    import graphistry
    from graphistry.compute.ast import call, let
    from graphistry.compute.gfql.lazy import set_call_mode

    events = pd.DataFrame({"user": ["a", "b", "a"], "product": ["x", "y", "z"]})
    g = graphistry.nodes(events)
    hg = call("hypergraph", {"entity_types": ["user", "product"], "direct": True})
    try:
        # auto (default): bridges off-engine and returns polars on BOTH surfaces (consistent).
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            chain_out = g.gfql([hg], engine="polars")
            dag_out = g.gfql(let({"d": hg}), engine="polars")
        assert "polars" in type(chain_out._nodes).__module__
        assert "polars" in type(dag_out._nodes).__module__
        # strict: honest decline on both surfaces (no hidden modality switch).
        set_call_mode("strict")
        with pytest.raises(NotImplementedError):
            g.gfql([hg], engine="polars")
        with pytest.raises(NotImplementedError):
            g.gfql(let({"d": hg}), engine="polars")
    finally:
        set_call_mode(None)
    # pandas DAG path always works.
    assert g.gfql(let({"d": hg}), engine="pandas") is not None


def test_engine_polars_predicate_correctness_fixes():
    """Contains honors the regex flag (a literal pattern with regex metachars matches literally,
    not as a regex); temporal comparison declines cleanly (no broken expr leak)."""
    import datetime
    import operator
    import polars as pl
    import pandas as pd
    import graphistry
    from graphistry.compute.ast import n
    from graphistry.compute.predicates.str import Contains
    from graphistry.compute.gfql.lazy.engine.polars.predicates import _cmp_expr

    nd = pd.DataFrame({"id": [0, 1, 2, 3], "name": ["a.b", "axb", "a.bxx", "zz"]})
    g = graphistry.nodes(nd, "id").edges(pd.DataFrame({"s": [0], "d": [1]}), "s", "d")

    def ids(gg):
        no = gg._nodes
        no = no.to_pandas() if "polars" in type(no).__module__ else no
        return sorted(no["id"].tolist())

    for regex in (False, True):
        q = [n({"name": Contains(pat="a.b", regex=regex)})]
        assert ids(g.gfql(q, engine="pandas")) == ids(g.gfql(q, engine="polars")), f"regex={regex}"
    # literal 'a.b' matches 'a.b' + 'a.bxx' but NOT 'axb' (the metachar bug)
    assert ids(g.gfql([n({"name": Contains(pat="a.b", regex=False)})], engine="polars")) == [0, 2]

    # temporal val -> _cmp_expr declines (None) so upstream raises honest NIE; numeric still lowers.
    assert _cmp_expr(None, operator.gt, datetime.date(2020, 1, 1)) is None
    assert _cmp_expr(pl.col("x"), operator.gt, 5) is not None


class TestVarlenAliasHopGate:
    """#1741 — a node named after a variable-length edge carries its alias only if its hop
    distance falls inside the edge's [min_hop, max_hop] window (pandas chain.py:456-501).

    Before this gate the polars chain over-flagged the seed of an undirected `*1..2` walk that
    backtracked into it — silently wrong rows, not an error.
    """

    BACKTRACK = pd.DataFrame({"s": ["p0", "p1", "p2", "p1"], "d": ["p1", "p2", "p4", "p0"]})

    def _pair(self, edf):
        g_pd = graphistry.edges(edf, "s", "d").materialize_nodes()
        g_pl = graphistry.edges(pl.from_pandas(edf), "s", "d").materialize_nodes(engine="polars")
        return g_pd, g_pl

    def test_undirected_varlen_alias_matches_pandas(self):
        q = "MATCH (a {id: 'p0'})-[*1..2]-(b) RETURN b"
        g_pd, g_pl = self._pair(self.BACKTRACK)
        expected = sorted(g_pd.gfql(q, engine="pandas")._nodes["b.id"].tolist())
        actual = sorted(g_pl.gfql(q, engine="polars")._nodes["b.id"].to_list())
        assert actual == expected == ["p1", "p2"]

    def test_backtracked_seed_loses_the_alias(self):
        """The seed is reachable at distance 2, but its hop label is null, so it is NOT aliased."""
        _, g_pl = self._pair(self.BACKTRACK)
        out = g_pl.gfql("MATCH (a {id: 'p0'})-[*1..2]-(b) RETURN b", engine="polars")
        assert "p0" not in out._nodes["b.id"].to_list()

    @pytest.mark.parametrize("pattern", ["-[*1..2]->", "<-[*1..2]-", "-[*1..2]-", "-[*1..3]-"])
    def test_varlen_alias_parity_across_directions(self, pattern):
        q = f"MATCH (a {{id: 'p0'}}){pattern}(b) RETURN b"
        g_pd, g_pl = self._pair(self.BACKTRACK)
        expected = sorted(g_pd.gfql(q, engine="pandas")._nodes["b.id"].tolist())
        actual = sorted(g_pl.gfql(q, engine="polars")._nodes["b.id"].to_list())
        assert actual == expected

    @pytest.mark.route_engaged("cypher-fast")
    def test_fixed_length_hop_is_not_gated(self):
        """A plain single-hop edge sets no min_hops, so no labels are requested and no gate runs —
        the guard must not silently start filtering ordinary chains."""
        q = "MATCH (a {id: 'p0'})-->(b) RETURN b"
        g_pd, g_pl = self._pair(self.BACKTRACK)
        expected = sorted(g_pd.gfql(q, engine="pandas")._nodes["b.id"].tolist())
        actual = sorted(g_pl.gfql(q, engine="polars")._nodes["b.id"].to_list())
        assert actual == expected == ["p1"]

    def test_auto_hop_label_does_not_leak_into_output(self):
        _, g_pl = self._pair(self.BACKTRACK)
        out = g_pl.gfql("MATCH (a {id: 'p0'})-[*1..2]-(b) RETURN b", engine="polars")
        assert not any("__gfql_chain_node_hop__" in c for c in out._nodes.columns)

    def test_user_column_named_like_the_auto_label_is_not_clobbered(self):
        """#1747 finding 2: the auto hop-label column is resolved against the user's node columns
        via generate_safe_column_name, so a user column literally named `__gfql_chain_node_hop__`
        neither corrupts the polars gate (an int/str compare crash) nor is overwritten.

        NB: the pandas engine has the SAME collision via its `'hop' in c.lower()` heuristic and
        crashes on this input — tracked separately as shared debt — so the oracle here is the
        clean-graph answer, not a pandas run over the colliding frame.
        """
        edf = self.BACKTRACK
        ndf = pd.DataFrame({"id": ["p0", "p1", "p2", "p4"],
                            "__gfql_chain_node_hop__": ["keep0", "keep1", "keep2", "keep4"]})
        g_pl = graphistry.nodes(pl.from_pandas(ndf), "id").edges(pl.from_pandas(edf), "s", "d")
        # Before the fix this raised polars ComputeError (compare str col vs int hop bound); the
        # correct answer is the un-collided one, with the backtracked-to seed p0 excluded.
        got = g_pl.gfql("MATCH (a {id: 'p0'})-[*1..2]-(b) RETURN b", engine="polars")
        assert sorted(got._nodes["b.id"].to_list()) == ["p1", "p2"]

    # --- #1748: forward/reverse min_hops>1 alias can't be hop-gated yet (label not ported), so
    # rather than silently return nodes OUTSIDE the [min_hop, max_hop] window, the chain DECLINES
    # that shape (honest NIE). Adapted from the retired #1742 decline pattern. When #1748 is fully
    # fixed (label ported + gate applied) these should flip to a pandas-parity assertion.
    @pytest.mark.parametrize("pattern", ["-[*2..3]->", "<-[*2..3]-"])
    def test_fwd_rev_min_hops_gt_one_alias_declines_not_silently_wrong(self, pattern):
        q = f"MATCH (a {{id: 'p0'}}){pattern}(b) RETURN b"
        _, g_pl = self._pair(self.BACKTRACK)
        with pytest.raises(NotImplementedError, match="1748"):
            g_pl.gfql(q, engine="polars")

    def test_fwd_min_hops_gt_one_without_alias_still_runs(self):
        """The decline is narrow: min_hops>1 fwd/rev with NO node alias after the edge is correct
        (only the SET is needed, no alias to mis-gate) and must keep running natively."""
        g_pd, g_pl = self._pair(self.BACKTRACK)
        # unnamed terminal node -> no alias projected -> node/edge sets, which are correct
        from graphistry.compute.ast import n, e_forward
        ch = [n({"id": "p0"}), e_forward(min_hops=2, max_hops=3), n()]
        gp = g_pd.chain(ch, engine="pandas")
        gl = g_pl.chain(ch, engine="polars")
        assert set(gp._nodes["id"].tolist()) == set(gl._nodes["id"].to_list())


def test_consecutive_forward_steps_keep_all_edges_polars():
    edges = pl.DataFrame({'s': [1, 2], 'd': [2, 3], 'eid': [10, 11]})
    nodes = pl.DataFrame({'id': [1, 2, 3]})
    g = graphistry.edges(edges, 's', 'd').nodes(nodes, 'id')
    out = g.gfql([n({'id': 1}), e_forward(), e_forward()], engine='polars')
    assert sorted(out._edges['eid'].to_list()) == [10, 11]


def _graph_with_id_beyond_node_dtype(node_dtype, endpoint_dtype, missing, wraps_to):
    """10 -> an id no node can have, and 10 -> 12. What a wrapping cast makes of that id is a real
    node here, so a wrapped match cannot pass as a miss."""
    nodes = pl.DataFrame({"id": pl.Series([10, 12, wraps_to], dtype=node_dtype)})
    edges = pl.DataFrame({"s": pl.Series([10, 10], dtype=endpoint_dtype),
                          "d": pl.Series([missing, 12], dtype=endpoint_dtype), "eid": [1, 2]})
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


_IDS_BEYOND_NODE_DTYPE = pytest.mark.parametrize("ids", [
    (pl.UInt32, pl.UInt64, 2**32, 0),
    (pl.UInt32, pl.Int64, -1, 2**32 - 1),
    (pl.Int64, pl.UInt64, 2**64 - 1, -1),
    (pl.UInt64, pl.Int64, -1, 2**64 - 1),
], ids=["u32-u64", "u32-i64", "i64-u64", "u64-i64"])
_ON_BOTH_POLARS_ENGINES = pytest.mark.parametrize("engine", ["polars", pytest.param("polars-gpu", marks=pytest.mark.skipif(
    not POLARS_GPU_LANE, reason="requires TEST_POLARS_GPU=1 and cudf-polars"))])


@_ON_BOTH_POLARS_ENGINES
@_IDS_BEYOND_NODE_DTYPE
@pytest.mark.parametrize("ch", [
    [n({"id": 10}), e_forward(), n()],
    [n({"id": 12}), e_reverse(), n()],
    [n({"id": 10}), e_undirected(), n()],
    [n({"id": 10}), e_forward(max_hops=2), n()],
], ids=["forward", "reverse", "undirected", "two-hops"])
def test_chain_edge_to_id_beyond_node_dtype_matches_no_node_polars(ids, ch, engine):
    """Endpoints wider than the node ids: an id they cannot hold is a miss, as on pandas."""
    g = _graph_with_id_beyond_node_dtype(*ids)
    out = g.gfql(ch, engine=engine)
    assert _nset(out) == _nset(g.gfql(ch, engine="pandas")) == {10, 12}
    assert out._edges["eid"].to_list() == [2]
    assert out._edges.select("s", "d").schema == g._edges.select("s", "d").schema


@_ON_BOTH_POLARS_ENGINES
@_IDS_BEYOND_NODE_DTYPE
def test_chain_start_node_beyond_node_dtype_starts_nowhere_polars(ids, engine):
    g = _graph_with_id_beyond_node_dtype(*ids)
    start_nodes = pl.DataFrame({"id": pl.Series([10, ids[2]], dtype=ids[1])})
    out = g.chain([n(), e_forward(), n()], start_nodes=start_nodes, engine=engine)
    assert _nset(out) == {10, 12}
    assert out._edges["eid"].to_list() == [2]


@_IDS_BEYOND_NODE_DTYPE
@pytest.mark.parametrize("selection", [n(), n(query="id > 0")], ids=["plain", "query"])
def test_node_selection_never_returns_a_start_node_as_null_polars(ids, selection):
    """A node selection returns the start nodes themselves, so there an id that does not fit still raises."""
    start_nodes = pl.DataFrame({"id": pl.Series([10, ids[2]], dtype=ids[1])})
    with pytest.raises(pl.exceptions.InvalidOperationError):
        _graph_with_id_beyond_node_dtype(*ids).chain([selection], start_nodes=start_nodes, engine="polars")


def test_chain_text_endpoint_still_raises_for_integer_node_ids_polars():
    """Only an integer the node-id dtype cannot hold is a miss; any other bad id is an error."""
    nodes = pl.DataFrame({"id": [10, 12]})
    edges = pl.DataFrame({"s": ["10"], "d": ["twelve"]})
    with pytest.raises(pl.exceptions.InvalidOperationError):
        graphistry.nodes(nodes, "id").edges(edges, "s", "d").gfql([n(), e_forward(), n()], engine="polars")
