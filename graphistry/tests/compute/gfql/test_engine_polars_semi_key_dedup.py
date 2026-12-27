"""Semi-join key sides carry duplicates on purpose — pin the invariant that makes that safe.

The polars chain used to `.unique()` every frame it fed into a `how="semi"` join. That is a
no-op for the RESULT (a semi-join emits a left row iff >=1 match exists; duplicates neither
change which rows come back nor multiply them) but a full hash pass over the key column — and
on an unfiltered hop the key side IS the node table, i.e. O(N) work inside an O(degree) query.

These tests pin the boundary rather than the speed:
  * duplicate keys reaching a SEMI key side must not change results or multiply rows, and
  * the one frame that still needs `.unique()` — the alias frame feeding a how="left" join —
    must keep it, because THERE duplicates do multiply.
Pandas is the oracle throughout, so a divergence fails as a parity break, not a guess.
"""
import pandas as pd
import pytest

import graphistry
from graphistry.compute.ast import n, e_forward, e_reverse, e_undirected

pl = pytest.importorskip("polars")

from graphistry.compute.gfql.lazy.engine.polars import chain as chain_mod  # noqa: E402
from graphistry.tests.compute.gfql.polars_test_utils import graph_sig  # noqa: E402


def _pair(nodes_pd, edges_pd):
    """Same graph as pandas frames and as polars frames."""
    g_pd = graphistry.edges(edges_pd, "s", "d").nodes(nodes_pd, "key")
    g_pl = graphistry.edges(pl.from_pandas(edges_pd), "s", "d").nodes(
        pl.from_pandas(nodes_pd), "key")
    return g_pd, g_pl


def _clean_frames():
    nodes = pd.DataFrame({"key": [0, 1, 2, 3, 4],
                          "id": ["a", "b", "c", "d", "e"],
                          "grp": [1, 2, 2, 1, 2]})
    edges = pd.DataFrame({"s": [0, 0, 1, 2, 3],
                          "d": [1, 2, 3, 3, 4],
                          "type": ["K", "K", "L", "K", "K"]})
    return nodes, edges


def _dup_key_frames():
    """A node table with the SAME key twice — the row that reaches a semi key side twice."""
    nodes, edges = _clean_frames()
    nodes = pd.concat([nodes, nodes[nodes["key"].isin([1, 3])]], ignore_index=True)
    return nodes, edges


def _dangling_frames():
    """An edge whose destination is absent from the node table: the endpoint gate must still
    exclude it, so this is the case where the semi-join is NOT vacuous."""
    nodes, edges = _clean_frames()
    edges = pd.concat([edges, pd.DataFrame({"s": [0], "d": [999], "type": ["K"]})],
                      ignore_index=True)
    return nodes, edges


SHAPES = {
    "fwd_typed": [n({"id": "a"}, name="m"), e_forward({"type": "K"}, name="r"), n(name="p")],
    "rev_typed": [n({"id": "d"}, name="m"), e_reverse({"type": "K"}, name="r"), n(name="p")],
    "undirected": [n({"id": "a"}, name="m"), e_undirected({"type": "K"}, name="r"), n(name="p")],
    "two_hop": [n({"id": "a"}, name="m"), e_forward({"type": "K"}, hops=2, name="r"), n(name="p")],
    "dest_filter": [n({"id": "a"}, name="m"), e_forward({"type": "K"}, name="r"),
                    n({"grp": 1}, name="p")],
    "src_and_dest_filter": [n({"grp": 1}, name="m"), e_forward({"type": "K"}, name="r"),
                            n({"grp": 2}, name="p")],
    "untyped": [n({"id": "a"}, name="m"), e_forward(name="r"), n(name="p")],
    "fixed_point": [n({"id": "a"}, name="m"),
                    e_forward({"type": "K"}, to_fixed_point=True, name="r"), n(name="p")],
}

BUILDERS = {"clean": _clean_frames, "dup_keys": _dup_key_frames, "dangling": _dangling_frames}


@pytest.mark.parametrize("frames", sorted(BUILDERS))
@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_polars_matches_pandas_when_semi_key_sides_carry_duplicates(frames, shape):
    """Duplicate / dangling keys flow into the semi key sides; polars must still match pandas."""
    g_pd, g_pl = _pair(*BUILDERS[frames]())
    chain = list(SHAPES[shape])
    assert graph_sig(g_pd.chain(chain, engine="pandas")) == \
        graph_sig(g_pl.chain(chain, engine="polars")), \
        f"polars diverged from the pandas oracle [{frames}/{shape}]"


@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_duplicate_node_keys_do_not_multiply_result_rows(shape):
    """The regression a missing `.unique()` on a how="left" key side would cause.

    Duplicating node rows must not duplicate OUTPUT rows beyond what the duplicated input
    itself accounts for: the alias-flag join is a left join, so an undeduplicated alias frame
    would multiply every matching node. Bound the output by the input duplication instead of
    hardcoding a count, so the test survives changes to the fixture.
    """
    chain = list(SHAPES[shape])
    g_pd_dup, g_pl_dup = _pair(*_dup_key_frames())
    _, g_clean = _pair(*_clean_frames())
    out_dup = g_pl_dup.chain(chain, engine="polars")

    # Compare against the PANDAS ORACLE, exactly. An earlier version of this test bounded
    # per-key multiplicity at <=2 (the fixture duplicates each of two keys once), which reads
    # like it catches row multiplication but does NOT: mutation-checked, dropping the kept
    # `.unique()` on the alias frame left all 8 parameterizations green, because the bound
    # absorbs precisely the duplication it was meant to detect. Exact oracle equality is the
    # real contract and it does fail on that mutation.
    assert graph_sig(g_pd_dup.chain(chain, engine="pandas")) == graph_sig(out_dup), \
        f"[{shape}] polars diverged from the pandas oracle on a duplicate-key graph"
    assert set(g_clean.chain(chain, engine="polars")._nodes["key"].to_list()) == \
        set(out_dup._nodes["key"].to_list()), \
        f"[{shape}] duplicating node rows changed WHICH nodes matched"


def test_dangling_endpoint_is_still_excluded():
    """The semi-join is load-bearing, not vacuous: an endpoint missing from the node table
    must not appear in the output. A 'the gate accepts everything, drop it' optimization
    would break exactly here."""
    g_pd, g_pl = _pair(*_dangling_frames())
    chain = [n({"id": "a"}, name="m"), e_forward({"type": "K"}, name="r"), n(name="p")]
    out = g_pl.chain(chain, engine="polars")
    assert 999 not in out._nodes["key"].to_list(), "dangling endpoint leaked into the nodes"
    assert graph_sig(g_pd.chain(chain, engine="pandas")) == graph_sig(out)


@pytest.mark.parametrize("shape", ["fwd_typed", "undirected", "two_hop"])
def test_duplicate_start_nodes_do_not_change_the_result(shape):
    """Repeating rows in `start_nodes` must be inert — this is the one key side a CALLER
    controls, so it can carry duplicates on any schema, not just a malformed graph.

    Scope correction: this exercises `chain.py`'s `_semi` / node-only fast path, NOT
    `pattern_apply.py:70` — instrumenting shows `rows_binding_ops_polars` is called zero
    times from this file. pattern_apply's own start_nodes gate is covered separately."""
    _, g_pl = _pair(*_clean_frames())
    chain = list(SHAPES[shape])
    # Full node rows, not a bare key column: start_nodes stands in for the node frame, so
    # a key-only frame would make the seed's own `id` predicate fail before reaching the
    # semi-join this test is about.
    uniq = g_pl._nodes.filter(pl.col("key").is_in([0, 1, 2]))
    dup = pl.concat([uniq, uniq.head(2), uniq.head(2)], how="vertical")
    try:
        a = g_pl.chain(chain, engine="polars", start_nodes=uniq)
        b = g_pl.chain(chain, engine="polars", start_nodes=dup)
    except TypeError:
        pytest.skip("this chain surface does not accept start_nodes")
    assert graph_sig(a) == graph_sig(b), \
        f"[{shape}] duplicate start_nodes changed the result"


# The results above are the same with or without a dedup on a key side, so these read the plan.

def _semi_key_sides(lf):
    """(join column, key-side subplan) of every semi-join in the plan as written. Unoptimized, so
    a dedup the optimizer would drop still shows."""
    lines = lf.explain(optimized=False).splitlines()
    sides = []
    for i, line in enumerate(lines):
        if not line.lstrip().startswith("RIGHT PLAN ON"):
            continue
        indent = line[:len(line) - len(line.lstrip())]
        end = next(j for j in range(i + 1, len(lines)) if lines[j].startswith(indent + "END "))
        if lines[end].strip() == "END SEMI JOIN":
            sides.append((line.strip(), "\n".join(lines[i + 1:end])))
    return sides


def test_semi_does_not_dedup_its_key_side():
    left = pl.LazyFrame({"s": [0, 1, 2]})
    keys = pl.LazyFrame({"key": [1, 1, 2]})

    # control: a dedup on the key side is visible to the helper
    [(_, deduped)] = _semi_key_sides(chain_mod._semi(left, keys.unique(), "s", "key"))
    assert "UNIQUE" in deduped

    [(_, side)] = _semi_key_sides(chain_mod._semi(left, keys, "s", "key"))
    assert "UNIQUE" not in side, side


@pytest.mark.parametrize("gate", ["hop_window", "next_forward", "next_reverse", "next_undirected"])
def test_node_alias_gates_do_not_dedup_their_key_side(gate):
    """Only the alias frame keeps its dedup: it feeds a how="left" join. The hop-window and
    next-edge gates that narrow it are semi-joins."""
    hop_col = "hop"
    nodes = pl.DataFrame({"key": [0, 1, 2]})
    edges = pl.DataFrame({"eid": [0, 1, 2], "s": [0, 0, 1], "d": [1, 1, 0]})
    named = pl.DataFrame({"key": [0, 1, 1, 2], "p": [True] * 4})
    g_lz = chain_mod._LazyShim(nodes.lazy(), edges.lazy(), "key", "s", "d", "eid")

    def step(nodes_df, edges_df):
        return chain_mod._LazyShim.step(
            graphistry.edges(edges_df, "s", "d", edge="eid").nodes(nodes_df, "key"))

    if gate == "hop_window":
        named = named.with_columns(pl.Series(hop_col, [None, 1, 1, 3], dtype=pl.Int64))
        steps = [(e_forward(min_hops=1, max_hops=2), step(nodes, edges)),
                 (n(name="p"), step(named, edges.clear()))]
        expected = [1]
    else:
        edge_op = {"next_forward": e_forward, "next_reverse": e_reverse,
                   "next_undirected": e_undirected}[gate]
        steps = [(n(name="p"), step(named, edges.clear())), (edge_op(), step(nodes, edges))]
        expected = [0, 1]

    out = chain_mod._apply_node_names(nodes.lazy(), g_lz, steps, auto_hop_col=hop_col)
    [(_, side)] = _semi_key_sides(out)
    assert "UNIQUE" not in side, side
    assert out.collect().filter(pl.col("p"))["key"].sort().to_list() == expected


@pytest.mark.parametrize("direction", ["forward", "reverse", "undirected"])
def test_single_hop_gates_do_not_dedup_their_key_sides(direction, monkeypatch):
    """The seed, source, destination and target gates of a one-hop plan. The edge-id semi-join is
    left out: its key side is the hop's own set of matched edges, which is deduplicated."""
    import graphistry.compute.gfql.lazy as lazy_mod

    _, edges = _clean_frames()
    edges["eid"] = range(len(edges))
    nodes = pl.from_pandas(_clean_frames()[0])
    g = graphistry.edges(pl.from_pandas(edges), "s", "d", edge="eid").nodes(nodes, "key")

    captured = []
    orig = lazy_mod.collect_all

    def spy(frames, *a, **k):
        captured.append(list(frames))
        return orig(frames, *a, **k)

    monkeypatch.setattr(lazy_mod, "collect_all", spy)
    g.hop(nodes=nodes, hops=1, direction=direction, source_node_match={"grp": 1},
          destination_node_match={"grp": 2}, target_wave_front=nodes,
          return_as_wave_front=True, engine="polars")

    [(edges_plan, _)] = captured
    sides = [(on, side) for on, side in _semi_key_sides(edges_plan) if '"eid"' not in on]
    # seed on the FROM column; target and destination on the TO column
    assert sum("_from_" in on for on, _ in sides) == 1, sides
    assert sum("_to_" in on for on, _ in sides) == 2, sides
    for on, side in sides:
        assert "UNIQUE" not in side, f"{on}\n{side}"
