"""Cypher aggregates over relationship-pattern rows.

``MATCH (a)-[r]->(b)`` yields one row per matched path, so a node bound by several
edges appears several times. Aggregates whose group key and arguments reference any
node or edge alias run on those per-path binding rows. Each case is checked against
a brute-force path enumeration on seeded random multigraphs with parallel edges,
self-loops and null properties, using Cypher null rules (sum/avg/min/max/count(expr)
and collect skip nulls).
"""
from graphistry.tests.gpu_lanes import CUDF_LANE
import math
import os
import random
from collections import defaultdict
from typing import Any, Callable, Dict, List, Sequence, Tuple

import pandas as pd
import pytest

import graphistry
from graphistry.compute.exceptions import GFQLValidationError

try:
    import polars as pl
    HAS_POLARS = True
except ImportError:
    HAS_POLARS = False

ENGINES = ["pandas", pytest.param("polars", marks=pytest.mark.skipif(not HAS_POLARS, reason="polars"))]
Path = Dict[str, Dict[Any, Any]]


def _graph(seed: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rng = random.Random(seed)
    ids = [f"n{i}" for i in range(rng.randint(1, 6))]
    nodes = pd.DataFrame({
        "id": ids,
        "kind": [rng.choice(["A", "B"]) for _ in ids],
        "score": pd.Series([rng.choice([1.0, 2.0, 5.0, None]) for _ in ids], dtype="float64"),
    })
    m = rng.randint(0, 9)
    edges = pd.DataFrame({  # explicit dtypes so an edgeless graph keeps string endpoints
        "s": pd.Series([rng.choice(ids) for _ in range(m)], dtype="object"),
        "d": pd.Series([rng.choice(ids) for _ in range(m)], dtype="object"),
        "w": pd.Series([rng.choice([1.0, 2.0, 4.0, None]) for _ in range(m)], dtype="float64"),
        "eid": pd.Series(list(range(m)), dtype="int64"),
    })
    return nodes, edges


def _paths(nodes: pd.DataFrame, edges: pd.DataFrame, undirected: bool = False) -> List[Path]:
    by_id = {r["id"]: r for r in nodes.to_dict("records")}
    out: List[Path] = []
    for e in edges.to_dict("records"):
        out.append({"a": by_id[e["s"]], "r": e, "b": by_id[e["d"]]})
        if undirected and e["s"] != e["d"]:
            out.append({"a": by_id[e["d"]], "r": e, "b": by_id[e["s"]]})
    return out


def _vals(rows: Sequence[Path], alias: str, prop: str) -> List[Any]:
    return [p[alias][prop] for p in rows if not _is_null(p[alias][prop])]


def _is_null(v: Any) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v))


def _sum(xs: List[Any]) -> Any:
    return sum(xs) if xs else 0


def _avg(xs: List[Any]) -> Any:
    return sum(xs) / len(xs) if xs else None


def _grouped(paths: List[Path], key: Callable[[Path], Any], aggs: Sequence[Callable[[List[Path]], Any]]) -> List[tuple]:
    groups: Dict[Any, List[Path]] = defaultdict(list)
    for p in paths:
        groups[key(p)].append(p)
    rows = []
    for k, v in groups.items():
        rows.append((k if isinstance(k, tuple) else (k,)) + tuple(f(v) for f in aggs))
    return rows


A_ID: Callable[[Path], Any] = lambda p: p["a"]["id"]  # noqa: E731

CASES: List[Tuple[str, Callable[[pd.DataFrame, pd.DataFrame], List[tuple]], bool]] = [
    # (query, oracle, polars_may_decline)
    ("MATCH (a)-[r]->(b) RETURN a.id AS k, count(*) AS c",
     lambda n, e: _grouped(_paths(n, e), A_ID, [len]), False),
    ("MATCH (a)-[r]->(b) RETURN a.id AS k, count(r) AS c",
     lambda n, e: _grouped(_paths(n, e), A_ID, [len]), False),
    ("MATCH (a)-[r]->(b) RETURN a.id AS k, count(r.w) AS c",
     lambda n, e: _grouped(_paths(n, e), A_ID, [lambda v: len(_vals(v, "r", "w"))]), False),
    ("MATCH (a)-[r]->(b) RETURN a.id AS k, sum(r.w) AS s, min(r.w) AS lo, max(r.w) AS hi, avg(r.w) AS m",
     lambda n, e: _grouped(_paths(n, e), A_ID, [
         lambda v: _sum(_vals(v, "r", "w")),
         lambda v: min(_vals(v, "r", "w"), default=None),
         lambda v: max(_vals(v, "r", "w"), default=None),
         lambda v: _avg(_vals(v, "r", "w"))]), False),
    ("MATCH (a)-[r]->(b) RETURN a.id AS k, collect(b.id) AS xs, collect(r.w) AS ws",
     lambda n, e: _grouped(_paths(n, e), A_ID, [
         lambda v: sorted(_vals(v, "b", "id")), lambda v: sorted(_vals(v, "r", "w"))]), False),
    ("MATCH (a)-[r]->(b) RETURN a.id AS k, count(DISTINCT b) AS c, collect(DISTINCT b.kind) AS ks",
     lambda n, e: _grouped(_paths(n, e), A_ID, [
         lambda v: len({p["b"]["id"] for p in v}), lambda v: sorted(set(_vals(v, "b", "kind")))]), False),
    ("MATCH (a)-[r]->(b) RETURN a.id AS k, count(DISTINCT r) AS c",
     lambda n, e: _grouped(_paths(n, e), A_ID, [lambda v: len({p["r"]["eid"] for p in v})]), False),
    ("MATCH (a)-[r]->(b) RETURN a.id AS k, b.id AS k2, count(*) AS c, sum(r.w) AS s",
     lambda n, e: _grouped(_paths(n, e), lambda p: (p["a"]["id"], p["b"]["id"]),
                           [len, lambda v: _sum(_vals(v, "r", "w"))]), False),
    ("MATCH (a)-[r]->(b) RETURN b.kind AS k, sum(a.score) AS s, count(*) + 1 AS c1",
     lambda n, e: _grouped(_paths(n, e), lambda p: p["b"]["kind"],
                           [lambda v: _sum(_vals(v, "a", "score")), lambda v: len(v) + 1]), False),
    ("MATCH (a)-[r]-(b) RETURN a.id AS k, count(*) AS c, sum(r.w) AS s",
     lambda n, e: _grouped(_paths(n, e, undirected=True), A_ID,
                           [len, lambda v: _sum(_vals(v, "r", "w"))]), False),
    ("MATCH (a)-[r]->(b) WHERE r.w >= 2 RETURN a.id AS k, sum(r.w) AS s",
     lambda n, e: _grouped([p for p in _paths(n, e) if not _is_null(p["r"]["w"]) and p["r"]["w"] >= 2],
                           A_ID, [lambda v: _sum(_vals(v, "r", "w"))]), False),
    ("MATCH (a)-[r]->(b) WITH a, count(DISTINCT b) AS c RETURN a.id AS k, c",
     lambda n, e: _grouped(_paths(n, e), A_ID, [lambda v: len({p["b"]["id"] for p in v})]), False),
]


def _cell(v: Any) -> Any:
    if hasattr(v, "tolist") and not isinstance(v, (str, bytes)):
        v = v.tolist()
    if isinstance(v, (list, tuple)):
        return tuple(sorted((_cell(x) for x in v), key=repr))
    if _is_null(v):
        return None
    if isinstance(v, float) and v.is_integer():
        return int(v)
    return v


def _rows(df: Any) -> List[tuple]:
    if not hasattr(df, "iloc"):
        df = df.to_pandas()
    return sorted((tuple(_cell(v) for v in r) for r in df.itertuples(index=False)), key=repr)


def _run(nodes: pd.DataFrame, edges: pd.DataFrame, query: str, engine: str) -> Any:
    g: Any
    if engine == "polars":
        g = graphistry.nodes(pl.from_pandas(nodes), "id").edges(pl.from_pandas(edges), "s", "d")
    else:
        g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    return g.gfql(query, engine=engine)._nodes


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("query, oracle, polars_may_decline", CASES, ids=[c[0] for c in CASES])
def test_relationship_row_aggregate_matches_path_oracle(engine: str, query: str, oracle: Any, polars_may_decline: bool) -> None:
    for seed in range(25):
        nodes, edges = _graph(seed)
        expected = sorted((tuple(_cell(v) for v in r) for r in oracle(nodes, edges)), key=repr)
        try:
            got = _rows(_run(nodes, edges, query, engine))
        except NotImplementedError:
            assert engine == "polars" and polars_may_decline, f"unexpected decline seed={seed}"
            continue
        assert got == expected, f"seed={seed}\nnodes={nodes.to_dict('records')}\nedges={edges.to_dict('records')}"


def test_whole_row_group_counts_paths_on_pandas() -> None:
    nodes = pd.DataFrame({"id": ["a", "b", "c"], "kind": ["A", "B", "B"]})
    edges = pd.DataFrame({"s": ["a", "a", "a", "b"], "d": ["b", "b", "c", "c"]})
    out = _run(nodes, edges, "MATCH (a)-[r]->(b) RETURN a, count(*) AS c", "pandas")
    assert out.sort_values("a.id").to_dict("records") == [
        {"a.id": "a", "a.kind": "A", "c": 3},
        {"a.id": "b", "a.kind": "B", "c": 1},
    ]


@pytest.mark.parametrize("engine", [
    "pandas",
    pytest.param("cudf", marks=pytest.mark.skipif(not CUDF_LANE, reason="TEST_CUDF GPU test lane")),
])
def test_relationship_row_aggregate_combined_aliases_matches_path_oracle(engine: str) -> None:
    nodes = pd.DataFrame({"id": ["a", "b", "c"]})
    edges = pd.DataFrame({"s": ["a", "a", "a", "b"], "d": ["b", "b", "c", "b"], "w": [1.0, 2.0, 3.0, 5.0]})
    expected = _grouped(_paths(nodes, edges), A_ID, [
        len,
        lambda rows: len({row["b"]["id"] for row in rows}),
        lambda rows: _sum(_vals(rows, "r", "w")),
    ])
    if engine == "cudf":
        cudf = pytest.importorskip("cudf")
        g = graphistry.nodes(cudf.from_pandas(nodes), "id").edges(cudf.from_pandas(edges), "s", "d")
    else:
        g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    out = g.gfql(
        "MATCH (a)-[r]->(b) RETURN a.id AS k, count(*) AS paths, "
        "count(DISTINCT b) AS unique_b, sum(r.w) AS total",
        engine=engine,
    )._nodes
    assert _rows(out.to_pandas() if engine == "cudf" else out) == sorted(expected, key=repr)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("query", [
    "MATCH (a)-[r]->(b) RETURN a.id AS k, a.kind + count(b) AS c",
    "OPTIONAL MATCH (a)-[r]->(b) RETURN a.id AS k, sum(r.w) AS s",
    "MATCH (a)-[r]->(b) RETURN a.id AS k, collect(b) AS xs",
])
def test_ambiguous_or_optional_shapes_keep_structured_errors(engine: str, query: str) -> None:
    nodes, edges = _graph(3)
    with pytest.raises(GFQLValidationError):
        _run(nodes, edges, query, engine)




# ---- unit pins for the per-path route's decline branches (each keeps the older lowering) ----

def _gate_inputs(text: str = "a.id", agg_text: Any = None, agg_func: str = "count") -> Any:
    from dataclasses import replace

    from graphistry.compute.ast import e_forward, n
    from graphistry.compute.gfql.cypher.ast import CypherQuery, ExpressionText, ReturnItem
    from graphistry.compute.gfql.cypher.lowering import _AggregateSpec
    from graphistry.compute.gfql.cypher.parser import parse_cypher

    query = parse_cypher("MATCH (a)-[r]->(b) RETURN a.id AS k, count(*) AS c")
    assert isinstance(query, CypherQuery)
    span = query.return_.items[0].span
    item = ReturnItem(ExpressionText(text, span), "k", span)
    query = replace(query, return_=replace(query.return_, items=(item,) + query.return_.items[1:]))
    spec = _AggregateSpec("agg", "c", agg_func, agg_text, False, 1, 1)
    targets = {"a": n(name="a"), "r": e_forward(name="r"), "b": n(name="b")}
    return query, [spec], [item], targets


def _gate(text: str = "a.id", agg_text: Any = None, agg_func: str = "count") -> bool:
    from graphistry.compute.gfql.cypher.aggregate_bindings import per_path_aggregate_bindings_apply

    query, specs, items, targets = _gate_inputs(text, agg_text, agg_func)
    return per_path_aggregate_bindings_apply(
        query, aggregate_specs=specs, non_aggregate_items=items, alias_targets=targets, params=None,
    )


def test_gate_engages_for_a_clean_relationship_aggregate() -> None:
    assert _gate("a.id", "r.w", "sum") is True


@pytest.mark.parametrize("text, agg_text, agg_func", [
    ("r", None, "count"),            # whole-row group on an edge alias
    ("a.id ~~ b.x", None, "count"),  # unanalyzable group key
    ("a.id", "r.w ~~ 1", "sum"),     # unanalyzable aggregate argument
    ("a.id", "b", "collect"),        # whole-entity collect keeps the entity path
])
def test_gate_declines_shapes_it_does_not_own(text: str, agg_text: Any, agg_func: str) -> None:
    assert _gate(text, agg_text, agg_func) is False


@pytest.mark.parametrize("func, kind", [
    ("count", "count"), ("count_distinct", "distinct"), ("collect_distinct", "distinct"),
    ("collect", "other"), ("sum", "other"),
])
def test_aggregate_runtime_kind_classifies_lowered_functions(func: str, kind: str) -> None:
    from graphistry.compute.gfql.cypher.aggregate_bindings import aggregate_runtime_kind

    assert aggregate_runtime_kind(func) == kind


def test_mixed_ref_check_treats_unparseable_items_as_mixed() -> None:
    from graphistry.compute.gfql.cypher.aggregate_bindings import _clause_mixes_group_and_aggregate_refs

    query, _, _, targets = _gate_inputs("a.id ~~ b.x")
    assert _clause_mixes_group_and_aggregate_refs(query, alias_targets=targets, params=None) is True


@pytest.mark.parametrize("query, expected", [
    # variable-length 1..2 trails: a->b (2 parallel edges), a->b->c (x2), b->c, b->c->d, b->c->a, c->d, c->a, c->a->b (x2)
    ("MATCH (a)-[*1..2]->(b) RETURN a.id AS k, count(*) AS c", [("a", 4), ("b", 3), ("c", 4)]),
    ("MATCH (a)-[*1..2]->(b) RETURN a.id AS k, count(DISTINCT b) AS c", [("a", 2), ("b", 3), ("c", 3)]),
    ("MATCH (a)-[*1..2]->(b) RETURN a.id AS k, collect(b.id) AS xs",
     [("a", ("b", "b", "c", "c")), ("b", ("a", "c", "d")), ("c", ("a", "b", "b", "d"))]),
    ("MATCH (a {k:'X'})-[r]->(b) RETURN a.id AS k, sum(r.w) AS s", [("a", 3), ("c", 24)]),
])
def test_variable_length_and_filtered_relationship_aggregates(query: str, expected: List[tuple]) -> None:
    nodes = pd.DataFrame({"id": ["a", "b", "c", "d"], "k": ["X", "Y", "X", "Y"]})
    edges = pd.DataFrame({"s": ["a", "a", "b", "c", "c"], "d": ["b", "b", "c", "d", "a"], "w": [1.0, 2.0, 4.0, 8.0, 16.0]})
    assert _rows(_run(nodes, edges, query, "pandas")) == sorted(expected, key=repr)


TWO_HOP_DIRECTIONS: List[Tuple[str, str, str, str]] = [
    ("fwd_fwd", "-[r1]->", "-[r2]->", "MATCH (a)-[]->(b)-[]->(c)"),
    ("rev_rev", "<-[r1]-", "<-[r2]-", "MATCH (a)<-[]-(b)<-[]-(c)"),
    ("fwd_rev", "-[r1]->", "<-[r2]-", "MATCH (a)-[]->(b)<-[]-(c)"),
    ("rev_fwd", "<-[r1]-", "-[r2]->", "MATCH (a)<-[]-(b)-[]->(c)"),
    ("fwd_undir", "-[r1]->", "-[r2]-", "MATCH (a)-[]->(b)-[]-(c)"),
    ("rev_undir", "<-[r1]-", "-[r2]-", "MATCH (a)<-[]-(b)-[]-(c)"),
    ("undir_undir", "-[r1]-", "-[r2]-", "MATCH (a)-[]-(b)-[]-(c)"),
]


def _hop_steps(edges: pd.DataFrame, direction: str) -> List[Tuple[Any, Any, Dict[Any, Any]]]:
    steps: List[Tuple[Any, Any, Dict[Any, Any]]] = []
    for e in edges.to_dict("records"):
        if "->" in direction:
            steps.append((e["s"], e["d"], e))
        elif "<-" in direction:
            steps.append((e["d"], e["s"], e))
        else:
            steps.append((e["s"], e["d"], e))
            if e["s"] != e["d"]:
                steps.append((e["d"], e["s"], e))
    return steps


def _two_hop_trails(
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    dir1: str,
    dir2: str,
) -> List[Path]:
    by_id = {r["id"]: r for r in nodes.to_dict("records")}
    first = _hop_steps(edges, dir1)
    second_by_src: Dict[Any, List[Tuple[Any, Dict[Any, Any]]]] = defaultdict(list)
    for u, v, e in _hop_steps(edges, dir2):
        second_by_src[u].append((v, e))
    out: List[Path] = []
    for a_id, b_id, e1 in first:
        for c_id, e2 in second_by_src.get(b_id, ()):
            if e1["eid"] == e2["eid"]:
                continue
            out.append({"a": by_id[a_id], "r1": e1, "b": by_id[b_id], "r2": e2, "c": by_id[c_id]})
    return out


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("name, dir1, dir2, match_clause", TWO_HOP_DIRECTIONS, ids=[d[0] for d in TWO_HOP_DIRECTIONS])
def test_multihop_insensitive_aggregates_exclude_reused_edge_all_directions(
    engine: str,
    name: str,
    dir1: str,
    dir2: str,
    match_clause: str,
) -> None:
    if name in ("fwd_fwd", "rev_rev"):
        nodes = pd.DataFrame({"id": ["a"], "score": pd.Series([10.0], dtype="float64")})
        edges = pd.DataFrame({"s": ["a"], "d": ["a"], "eid": [0]})
    else:
        nodes = pd.DataFrame({"id": ["a", "b"], "score": pd.Series([10.0, 20.0], dtype="float64")})
        edges = pd.DataFrame({"s": ["a"], "d": ["b"], "eid": [0]})
    assert _two_hop_trails(nodes, edges, dir1, dir2) == []
    agg = _run(
        nodes,
        edges,
        f"{match_clause} RETURN count(DISTINCT c.id) AS cnt, min(c.score) AS lo, max(c.score) AS hi",
        engine,
    )
    distinct_rows = _run(nodes, edges, f"{match_clause} RETURN DISTINCT c.id AS cid", engine)
    assert _rows(agg) == [(0, None, None)]
    assert int(_rows(agg)[0][0]) == len(distinct_rows) == 0


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("name, dir1, dir2, match_clause", TWO_HOP_DIRECTIONS, ids=[d[0] for d in TWO_HOP_DIRECTIONS])
def test_multihop_insensitive_aggregates_match_trail_oracle_and_return_distinct(
    engine: str,
    name: str,
    dir1: str,
    dir2: str,
    match_clause: str,
) -> None:
    for seed in (3, 11, 29):
        nodes, edges = _graph(seed)
        trails = _two_hop_trails(nodes, edges, dir1, dir2)
        c_ids = {p["c"]["id"] for p in trails}
        c_scores = _vals(trails, "c", "score")
        expected = [(len(c_ids), min(c_scores) if c_scores else None, max(c_scores) if c_scores else None)]
        agg = _run(
            nodes,
            edges,
            f"{match_clause} RETURN count(DISTINCT c.id) AS cnt, min(c.score) AS lo, max(c.score) AS hi",
            engine,
        )
        distinct_rows = _run(nodes, edges, f"{match_clause} RETURN DISTINCT c.id AS cid", engine)
        assert _rows(agg) == expected
        assert int(_rows(agg)[0][0]) == len(distinct_rows)


@pytest.mark.parametrize("engine", ENGINES)
def test_multihop_insensitive_aggregates_edge_props_anonymous_with_and_separate_match(engine: str) -> None:
    nodes = pd.DataFrame({"id": ["a", "b"], "score": pd.Series([10.0, 20.0], dtype="float64")})
    edges = pd.DataFrame({"s": ["a"], "d": ["b"], "w": pd.Series([7.0], dtype="float64"), "eid": [0]})
    assert _rows(_run(nodes, edges, "MATCH ()-[]->()-[]-(c) RETURN count(DISTINCT c.id) AS cnt", engine)) == [(0,)]
    assert _rows(_run(
        nodes, edges,
        "MATCH (a)-[r1]->(b)<-[r2]-(c) RETURN count(DISTINCT r2.w) AS cnt, min(r2.w) AS lo, max(r2.w) AS hi",
        engine,
    )) == [(0, None, None)]
    assert _rows(_run(
        nodes, edges,
        "MATCH (a {id: 'b'}) MATCH (a)<-[r1]-(b)-[r2]->(c) RETURN min(r2.w) AS lo",
        engine,
    )) == [(None,)]
    assert _rows(_run(
        nodes, edges,
        "MATCH (a)-[]->(b)<-[]-(c) WITH count(DISTINCT c.id) AS n RETURN n",
        engine,
    )) == [(0,)]
    assert _rows(_run(
        nodes, edges,
        "MATCH (a)-[]->(b)<-[]-(c) WITH count(DISTINCT c.id) AS n WITH n RETURN n",
        engine,
    )) == [(0,)]
    assert _rows(_run(
        nodes, edges,
        "MATCH (a)-[]->(b)<-[]-(c) WITH c.id AS a, count(DISTINCT c.id) AS n RETURN a, n",
        engine,
    )) == []
    # Separate single-hop MATCH clauses may bind the same relationship independently.
    assert _rows(_run(
        nodes, edges,
        "MATCH (a)-[]->(b) MATCH (b)<-[]-(c) RETURN count(DISTINCT c.id) AS cnt",
        engine,
    )) == [(1,)]


@pytest.mark.parametrize("engine", ENGINES)
def test_multihop_insensitive_aggregates_fixed_point_and_whole_row_failfast(engine: str) -> None:
    nodes = pd.DataFrame({"id": ["a", "b", "d"], "score": pd.Series([10.0, 20.0, 30.0], dtype="float64")})
    edges = pd.DataFrame({"s": ["b", "b"], "d": ["a", "d"], "w": pd.Series([1.0, 2.0], dtype="float64"), "eid": [0, 1]})
    out = _run(
        nodes,
        edges,
        "MATCH (a {id: 'a'})<-[*]-(b)-[]->(c) RETURN count(DISTINCT c.id) AS cnt, min(c.score) AS lo",
        engine,
    )
    assert _rows(out) == [(1, 30.0)]
    with pytest.raises(GFQLValidationError):
        _run(nodes, edges, "MATCH (a)-[]->(b)<-[]-(c) WITH a, count(DISTINCT c.id) AS n RETURN a, n", engine)
    with pytest.raises(GFQLValidationError):
        _run(nodes, edges, "MATCH (a)-[r1]->(b)<-[r2]-(c) RETURN r2, min(r2.w) AS lo", engine)


def test_requires_aggregate_bindings_pins_max_clause_relationships() -> None:
    from graphistry.compute.gfql.cypher.aggregate_bindings import requires_aggregate_bindings

    query, specs, _, targets = _gate_inputs("a.id", "a.id", "min")
    assert requires_aggregate_bindings(
        aggregate_specs=specs,
        relationship_count=2,
        clause=query.return_,
        alias_targets=targets,
        params=None,
        max_clause_relationships=1,
    ) is False
    assert requires_aggregate_bindings(
        aggregate_specs=specs,
        relationship_count=2,
        clause=query.return_,
        alias_targets=targets,
        params=None,
        max_clause_relationships=2,
    ) is True
    assert requires_aggregate_bindings(
        aggregate_specs=specs,
        relationship_count=1,
        clause=query.return_,
        alias_targets={"a": targets["a"]},
        params=None,
        max_clause_relationships=1,
    ) is False
    nodes = pd.DataFrame({"id": ["a", "b", "c", "d"]})
    edges = pd.DataFrame({"s": ["a", "b", "c"], "d": ["b", "c", "d"]})
    out = _run(nodes, edges, "MATCH (a)-[r*1..2]->(b) MATCH (b)-[]->(c) RETURN count(DISTINCT c.id) AS cnt", "pandas")
    assert _rows(out) == [(2,)]


def test_unsound_relationship_aggregate_error_covers_all_branches() -> None:
    from graphistry.compute.gfql.cypher.aggregate_bindings import unsound_relationship_aggregate_error

    _, count_specs, _, targets = _gate_inputs("a.id", None, "count")
    _, min_specs, _, _ = _gate_inputs("a.id", "a.id", "min")
    assert unsound_relationship_aggregate_error(
        aggregate_specs=count_specs, alias_targets=targets, active_match_alias="a", relationship_count=0,
    ) is None
    assert unsound_relationship_aggregate_error(
        aggregate_specs=count_specs, alias_targets=targets, active_match_alias="r", relationship_count=1,
    ) is None
    assert unsound_relationship_aggregate_error(
        aggregate_specs=count_specs, alias_targets=targets, active_match_alias="a", relationship_count=1,
    ) is not None
    assert unsound_relationship_aggregate_error(
        aggregate_specs=min_specs, alias_targets=targets, active_match_alias="a",
        relationship_count=1, max_clause_relationships=1,
    ) is None
    assert unsound_relationship_aggregate_error(
        aggregate_specs=min_specs, alias_targets=targets, active_match_alias="a",
        relationship_count=2, max_clause_relationships=2,
    ) is not None


@pytest.mark.parametrize("engine", ENGINES)
def test_multihop_insensitive_aggregates_preserve_int64_precision_and_nan_null_rules(engine: str) -> None:
    big1 = 9007199254740993
    big2 = 9007199254740995
    nodes = pd.DataFrame({
        "id": pd.Series([1, 2, big1, big2], dtype="int64"),
        "score": pd.Series([1.0, float("nan"), float("nan"), 4.5], dtype="float64"),
    })
    edges = pd.DataFrame({
        "s": pd.Series([1, 2, 2], dtype="int64"),
        "d": pd.Series([2, big1, big2], dtype="int64"),
    })
    out = _run(
        nodes,
        edges,
        "MATCH (a)-[]->(b)-[]->(c) RETURN count(DISTINCT c.id) AS cnt, min(c.score) AS lo, max(c.score) AS hi",
        engine,
    )
    assert _rows(out) == [(2, 4.5, 4.5)]

