import random

import pytest

import graphistry
import graphistry.compute.gfql_fast_paths as fast_paths
from graphistry.compute.gfql.index import index_trace, with_index_policy

pl = pytest.importorskip("polars")

ARROWS = {"f": "-[]->", "r": "<-[]-", "u": "-[]-"}
DIRECTED = ["ff", "fr", "rf", "rr"]
REUSE = "graphistry/pygraphistry#3205: general count(DISTINCT) path can reuse one relationship"


def graphs(count=60, seed=1511):
    rng = random.Random(seed)
    for _ in range(count):
        ids = list(range(rng.randint(2, 5)))
        yield ids, [(rng.choice(ids), rng.choice(ids)) for _ in range(rng.randint(1, 8))]


def steps(edges, direction):
    for row, (s, d) in enumerate(edges):
        if direction in "fu":
            yield row, s, d
        if direction == "r" or (direction == "u" and s != d):
            yield row, d, s


def paths(edges, directions, seed_id=0):
    first, second = directions
    return [(b, c) for i, a, b in steps(edges, first) if a == seed_id
            for j, m, c in steps(edges, second) if m == b and i != j]


def run(ids, edges, query, policy=None):
    g = graphistry.nodes(pl.DataFrame({"id": ids}), "id").edges(
        pl.DataFrame({"s": [s for s, _ in edges], "d": [d for _, d in edges], "type": ["R"] * len(edges)}), "s", "d")
    if policy is not None:
        g = with_index_policy(g.gfql_index_all(engine="polars"), policy)
    return g.gfql(query, engine="polars")._nodes


def pattern(directions):
    return f"MATCH (a {{id: 0}}){ARROWS[directions[0]]}(b){ARROWS[directions[1]]}(c)"


def grouped_query(directions):
    """The grouped lane admits named, type-filtered hops with a total order and a LIMIT."""
    first, second = (ARROWS[d].replace("[]", f"[r{i}]") for i, d in enumerate(directions, 1))
    return (
        f"MATCH (p {{id: 0}}){first}(c1){second}(c2) WHERE r1.type = 'R' AND r2.type = 'R' "
        "RETURN c2.id AS target, count(*) AS paths ORDER BY paths DESC, target ASC LIMIT 20"
    )


# The general path still reuses a relationship for count(DISTINCT), so the directed forms are
# right only while the fused lane serves them: engaged, and skipped by the routes-off replay.
@pytest.mark.parametrize("directions", [
    *(pytest.param(d, marks=pytest.mark.route_engaged("cypher-fast")) for d in DIRECTED),
    *(pytest.param(d, marks=pytest.mark.xfail(strict=False, reason=REUSE)) for d in ("uf", "fu")),
])
def test_distinct_count_matches_enumeration(directions):
    query = pattern(directions) + " RETURN count(DISTINCT c.id) AS n"
    wrong = []
    for number, (ids, edges) in enumerate(graphs()):
        want = len({c for _, c in paths(edges, directions)})
        got = run(ids, edges, query)["n"].to_list()
        if got != [want]:
            wrong.append((number, edges, want, got))
    assert not wrong, wrong[:3]


@pytest.mark.parametrize("directions", DIRECTED + ["uf", "fu"])
def test_grouped_count_matches_enumeration(directions):
    query = grouped_query(directions)
    wrong = []
    for number, (ids, edges) in enumerate(graphs()):
        targets = [c for _, c in paths(edges, directions)]
        want = sorted(((k, targets.count(k)) for k in set(targets)), key=lambda row: (-row[1], row[0]))
        got = run(ids, edges, query)
        got_rows = list(zip(got["target"].to_list(), got["paths"].to_list())) if got.height else []
        if got_rows != want:
            wrong.append((number, edges, want, got_rows))
    assert not wrong, wrong[:3]


@pytest.mark.route_engaged("cypher-fast")
@pytest.mark.parametrize("directions", DIRECTED)
@pytest.mark.parametrize("lane,tail", [
    ("_seeded_two_hop_distinct_count_polars", " RETURN count(DISTINCT c.id) AS n"),
    ("_seeded_two_hop_grouped_aggregate_polars", None),
], ids=["distinct", "grouped"])
def test_directed_forms_reach_their_lane(directions, lane, tail, monkeypatch):
    served = []
    real = getattr(fast_paths, lane)

    def spy(*args, **kwargs):
        out = real(*args, **kwargs)
        served.append(out is not None)
        return out

    monkeypatch.setattr(fast_paths, lane, spy)
    query = grouped_query(directions) if tail is None else pattern(directions) + tail
    run([0, 1, 2], [(0, 1), (1, 2), (2, 0), (1, 0)], query)
    assert any(served)


@pytest.mark.route_engaged("cypher-fast")
@pytest.mark.parametrize("policy", ["use", "off"])
@pytest.mark.parametrize("directions", DIRECTED)
def test_resident_index_preserves_two_hop_trails(policy, directions, monkeypatch):
    fused = fast_paths._seeded_two_hop_grouped_aggregate_polars
    answered = []

    def track(*args, **kwargs):
        result = fused(*args, **kwargs)
        answered.append(result is not None)
        return result

    monkeypatch.setattr(fast_paths, "_seeded_two_hop_grouped_aggregate_polars", track)
    ids = [0, 1, 2, 3]
    edges = [(0, 1), (0, 1), (1, 0), (1, 1), (1, 2), (2, 0), (0, 0)]
    targets = [c for _, c in paths(edges, directions)]
    expected = sorted(((k, targets.count(k)) for k in set(targets)), key=lambda row: (-row[1], row[0]))
    with index_trace() as trace:
        grouped = run(ids, edges, grouped_query(directions), policy)
    assert grouped.columns == ["target", "paths"]
    assert grouped.rows() == expected
    deferred = any(step.get("reason") == "deferred to the index policy" for step in trace)
    assert deferred == (policy == "use")
    assert answered and any(answered) == (policy == "off")
    query = pattern(directions) + " RETURN count(DISTINCT c.id) AS n"
    assert run(ids, edges, query, policy).to_dicts() == [{"n": len(set(targets))}]
