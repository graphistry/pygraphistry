"""``WHERE alias.prop IN [scalar literals]`` seeds the MATCH pattern as an ``is_in`` filter, the way
``alias.prop = literal`` already does, so the seeded hop lanes and the resident index see the seed
instead of a post-join row filter. Lists carrying null (three-valued verdict) and predicates under
OR / NOT stay in the row WHERE.
"""
from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import pytest

import graphistry
from graphistry.compute.ast import ASTCall, ASTEdge, ASTNode
from graphistry.compute.predicates.is_in import IsIn


def _lowered(query: str, params: Optional[Dict[str, Any]] = None) -> List[Any]:
    from graphistry.compute.gfql.cypher import compile_cypher

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return list(compile_cypher(query, params=params).chain.chain)


def _where_rows_exprs(ops: List[Any]) -> List[str]:
    return [op.params["expr"] for op in ops if isinstance(op, ASTCall) and op.function == "where_rows"]


def _is_in_values(predicate: Any) -> List[Any]:
    assert isinstance(predicate, IsIn)
    return [getattr(option, "value", option) for option in predicate.options]


def test_a_literal_list_on_the_seed_alias_becomes_the_pattern_filter() -> None:
    ops = _lowered("MATCH (a)-[e]->(b) WHERE a.id IN [1, 2] RETURN b")
    seed = ops[0]
    assert isinstance(seed, ASTNode) and seed.filter_dict is not None
    assert _is_in_values(seed.filter_dict["id"]) == [1, 2]
    assert _where_rows_exprs(ops) == []
    rows = [op for op in ops if isinstance(op, ASTCall) and op.function == "rows"][0]
    assert not rows.params.get("alias_prefilters")


def test_a_parameter_list_is_a_literal_list() -> None:
    ops = _lowered("MATCH (a)-[e]->(b) WHERE a.id IN $ids RETURN b", params={"ids": ["x", "y"]})
    assert _is_in_values(ops[0].filter_dict["id"]) == ["x", "y"]
    assert _where_rows_exprs(ops) == []


def test_only_the_membership_conjunct_moves_out_of_an_and() -> None:
    ops = _lowered("MATCH (a)-[e]->(b) WHERE a.id IN [1, 2] AND b.kind = 'person' RETURN b")
    assert _is_in_values(ops[0].filter_dict["id"]) == [1, 2]
    exprs = _where_rows_exprs(ops)
    assert len(exprs) == 1 and "a.id" not in exprs[0] and "b.kind" in exprs[0]


@pytest.mark.parametrize(
    "where,expected",
    [("a.score IN [0.5, 0.7]", [0.5, 0.7]), ("a.id IN [5, 5, 77]", [5, 5, 77]), ("a.id IN ['5']", ["5"])],
    ids=["float list", "duplicate ids", "text ids"],
)
def test_plain_scalar_lists_of_one_kind_seed_the_pattern(where: str, expected: List[Any]) -> None:
    ops = _lowered(f"MATCH (a)-[e]->(b) WHERE {where} RETURN b")
    key = where.split(" IN ")[0].split(".")[1]
    assert _is_in_values(ops[0].filter_dict[key]) == expected
    assert _where_rows_exprs(ops) == []


def test_an_empty_list_stays_in_the_row_where_and_matches_nothing() -> None:
    ops = _lowered("MATCH (a)-[e]->(b) WHERE a.id IN [] RETURN b")
    assert not ops[0].filter_dict
    assert _where_rows_exprs(ops) == ["(a.id IN [])"]
    g, _ = _graph(list(range(200)))
    assert g.gfql("MATCH (a)-[e]->(b) WHERE a.id IN [] RETURN b")._nodes["b.id"].tolist() == []


def test_an_edge_alias_list_becomes_the_edge_match() -> None:
    ops = _lowered("MATCH (a)-[e]->(b) WHERE e.w IN [1, 3] RETURN b")
    edge = ops[1]
    assert isinstance(edge, ASTEdge) and edge.edge_match is not None
    assert _is_in_values(edge.edge_match["w"]) == [1, 3]


@pytest.mark.parametrize(
    "where",
    [
        "a.id IN [1, null]",
        "a.id IN [1] OR b.id IN [2]",
        "NOT a.id IN [1]",
        "a.id IN [[1, 2]]",
        "[a.id] IN [[1]]",
        "a.id IN b.tags",
        "a.ts IN [datetime('2020-03-04T00:00:00')]",
        "a.ts IN ['2020-03-04T00:00:00Z', '2020-01-01T00:00:00+02:00']",
        "a.flag IN [true]",
        "a.id IN [1, 'x']",
    ],
    ids=["null element", "under OR", "under NOT", "nested list", "list-valued left side", "list held by another alias",
         "temporal constructor (lowers to zoned ISO text, compared as an instant)", "zoned ISO text",
         "bool element (true == 1 in the row path, not in every engine's isin)", "text mixed with numbers"],
)
def test_three_valued_and_structural_forms_stay_in_the_row_where(where: str) -> None:
    ops = _lowered(f"MATCH (a)-[e]->(b) WHERE {where} RETURN b")
    assert all(not op.filter_dict for op in ops if isinstance(op, ASTNode))
    assert all(not op.edge_match for op in ops if isinstance(op, ASTEdge))
    exprs = _where_rows_exprs(ops)
    assert len(exprs) == 1 and " IN " in exprs[0]


def _graph(ids: List[Any]) -> tuple:
    rng = np.random.default_rng(11)
    n = len(ids)
    nodes = pd.DataFrame({"id": ids, "kind": rng.choice(["person", "company"], n), "w": rng.integers(0, 4, n)})
    edges = pd.DataFrame({
        "src": [ids[i] for i in rng.integers(0, n, 12 * n)],
        "dst": [ids[i] for i in rng.integers(0, n, 12 * n)],
        "w": rng.integers(0, 4, 12 * n),
    })
    g = graphistry.edges(edges, "src", "dst").nodes(nodes, "id")
    joined = (edges.merge(nodes.add_prefix("a_"), left_on="src", right_on="a_id")
              .merge(nodes.add_prefix("b_"), left_on="dst", right_on="b_id"))
    return g, joined


ENGINES = ["pandas", "polars", "cudf"]


def _require(engine: str) -> None:
    """Per-test gate, like test_indexed_bindings.py: polars is installed only in the polars lane, and a
    CPU-only box can import cuDF yet not run the index kernels (they JIT through cupy)."""
    if engine == "polars":
        pytest.importorskip("polars")
    if engine == "cudf":
        cudf = pytest.importorskip("cudf")
        cupy = pytest.importorskip("cupy")
        try:
            cudf.Series([1]).sum()
            cupy.arange(3).sum().item()
        except Exception:
            pytest.skip("cudf not runnable here")


def _b_ids(result: Any) -> List[Any]:
    frame = result._nodes
    frame = frame.to_pandas() if hasattr(frame, "to_pandas") else frame
    return sorted(frame["b.id"].tolist())


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("ids", [list(range(1_000)), [f"v{i}" for i in range(1_000)]], ids=["int ids", "str ids"])
def test_seeded_results_equal_the_row_filter_results(ids: List[Any], engine: str) -> None:
    _require(engine)
    g, m = _graph(ids)
    seeds = [ids[i] for i in (4, 42, 420, 999)]

    def rows(mask: Any) -> List[Any]:
        return sorted(m[mask]["b_id"].tolist())

    cases = [
        (f"MATCH (a)-[e]->(b) WHERE a.id IN {seeds!r} RETURN b", rows(m["src"].isin(seeds))),
        (f"MATCH (a)-[e]->(b) WHERE a.id IN {seeds!r} AND b.kind = 'person' RETURN b",
         rows(m["src"].isin(seeds) & (m["b_kind"] == "person"))),
        (f"MATCH (a {{id: {seeds[0]!r}}})-[e]->(b) WHERE e.w IN [1, 3] RETURN b",
         rows((m["src"] == seeds[0]) & m["w"].isin([1, 3]))),
        (f"MATCH (a {{id: {seeds[0]!r}}})-[e]->(b) WHERE a.id IN {seeds[:2]!r} RETURN b", rows(m["src"] == seeds[0])),
        (f"MATCH (a {{id: {seeds[0]!r}}})-[e]->(b) WHERE a.id IN {seeds[1:3]!r} RETURN b", []),
        (f"MATCH (a)-[e]->(b) WHERE a.id IN {seeds[:2]!r} OR b.id IN {seeds[2:]!r} RETURN b",
         rows(m["src"].isin(seeds[:2]) | m["dst"].isin(seeds[2:]))),
        (f"MATCH (a)-[e]->(b) WHERE a.id IN {[seeds[0], seeds[0], seeds[1]]!r} RETURN b", rows(m["src"].isin(seeds[:2]))),
        ("MATCH (a)-[e]->(b) WHERE a.w IN [1, 3] RETURN b", rows(m["a_w"].isin([1, 3]))),
    ]
    for query, expected in cases:
        assert _b_ids(g.gfql(query, engine=engine)) == expected, query
    assert _b_ids(g.gfql("MATCH (a)-[e]->(b) WHERE a.id IN $ids RETURN b", params={"ids": seeds}, engine=engine)) \
        == rows(m["src"].isin(seeds))


def test_optional_match_keeps_its_null_row_with_a_seeded_list() -> None:
    nodes = pd.DataFrame({"id": [1, 2, 3]})
    edges = pd.DataFrame({"src": [1], "dst": [2]})
    g = graphistry.edges(edges, "src", "dst").nodes(nodes, "id")
    out = g.gfql("MATCH (a) WHERE a.id IN [1, 3] OPTIONAL MATCH (a)-[e]->(b) RETURN a.id AS a, b.id AS b ORDER BY a")._nodes
    assert out["a"].tolist() == [1, 3]
    assert out["b"].tolist()[0] == 2 and pd.isna(out["b"].tolist()[1])


def test_an_alias_outside_the_pattern_is_left_for_the_where_to_report() -> None:
    from graphistry.compute.ast import e_forward, n
    from graphistry.compute.gfql.cypher.ast import SourceSpan
    from graphistry.compute.gfql.cypher.where_membership import _literal_membership_seed

    targets = {"a": n(name="a"), "e": e_forward(name="e"), "b": n(name="b")}
    span = SourceSpan(line=1, column=1, end_line=1, end_column=1, start_pos=0, end_pos=0)
    assert _literal_membership_seed("z.id IN [1]", span=span, alias_targets=targets, params=None) is None
    assert _literal_membership_seed("a.id IN [1]", span=span, alias_targets=targets, params=None) is not None


_TYPE_TESTS = [
    "type(r) IN ['R', 'S']",
    "type(r) = 'R' OR type(r) = 'S'",
    "r:R OR r:S",
    "r:S OR type(r) = 'R' OR r.type IN ['S']",
]


@pytest.mark.parametrize("where", _TYPE_TESTS)
def test_relationship_type_alternatives_become_the_edge_match(where: str) -> None:
    ops = _lowered(f"MATCH (a)-[r]->(b) WHERE {where} RETURN b")
    edge = ops[1]
    assert isinstance(edge, ASTEdge) and edge.edge_match is not None
    assert sorted(_is_in_values(edge.edge_match["type"])) == ["R", "S"]
    assert _where_rows_exprs(ops) == []


@pytest.mark.parametrize(
    "query",
    [
        "MATCH (a)-[r:R]->(b) WHERE type(r) IN ['R', 'S'] RETURN b",
        "MATCH (a)-[r*1..2]->(b) WHERE type(r) IN ['R', 'S'] RETURN b",
        "MATCH (a)-[r]->(b)-[q]->(c) WHERE type(r) = 'R' OR type(q) = 'S' RETURN c",
    ],
)
def test_relationship_type_alternatives_outside_the_safe_shape_are_not_folded(query: str) -> None:
    from graphistry.compute.exceptions import GFQLValidationError

    try:
        ops = _lowered(query)
    except GFQLValidationError:
        return
    edges = [op for op in ops if isinstance(op, ASTEdge)]
    assert not any(isinstance((edge.edge_match or {}).get("type"), IsIn) for edge in edges)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("where", _TYPE_TESTS)
def test_relationship_type_alternatives_return_the_typed_rows(where: str, engine: str) -> None:
    nodes = pd.DataFrame({"id": [1, 2, 3, 4]})
    edges = pd.DataFrame({
        "s": [1, 2, 3, 1, 2], "d": [2, 3, 1, 3, 2],
        "type": ["R", "S", "R", "Q", None],
    })
    if engine == "polars":
        pl = pytest.importorskip("polars")
        g = graphistry.nodes(pl.from_pandas(nodes), "id").edges(pl.from_pandas(edges), "s", "d")
    else:
        g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    out = g.gfql(f"MATCH (a)-[r]->(b) WHERE {where} RETURN a.id AS x, b.id AS y ORDER BY x, y", engine=engine)._nodes
    assert list(zip(out["x"].to_list(), out["y"].to_list())) == [(1, 2), (2, 3), (3, 1)]


@pytest.mark.parametrize(
    "second",
    ["type(r) <> 'Z'", "type(`r`) <> 'Z'", "type((r)) <> 'Z'", "NOT r.type = 'Z'", "(r.w > 1 OR type(r) = 'Q')",
     "r['type'] <> 'Z'", "properties(r).type <> 'Z'"],
)
def test_a_second_type_condition_keeps_the_type_alternatives_in_the_where(second: str) -> None:
    from graphistry.compute.exceptions import GFQLValidationError

    try:
        ops = _lowered(f"MATCH (a)-[r]->(b) WHERE type(r) IN ['R', 'S'] AND {second} RETURN b")
    except GFQLValidationError:
        return
    edge = ops[1]
    assert isinstance(edge, ASTEdge)
    assert not isinstance((edge.edge_match or {}).get("type"), IsIn)


def test_type_text_inside_a_string_does_not_block_the_fold() -> None:
    ops = _lowered("MATCH (a)-[r]->(b) WHERE type(r) IN ['R', 'S'] AND r.note = 'type(r)' RETURN b")
    edge = ops[1]
    assert isinstance(edge, ASTEdge) and edge.edge_match is not None
    assert sorted(_is_in_values(edge.edge_match["type"])) == ["R", "S"]


@pytest.mark.parametrize("where", ["r.type = 'R' AND (r.w > 1 OR r.w < 0)", "type(r) = 'R' AND (r.w > 1 OR r.w < 0)"])
def test_a_single_type_test_beside_another_condition_becomes_the_edge_match(where: str) -> None:
    ops = _lowered(f"MATCH (a)-[r]->(b) WHERE {where} RETURN b")
    edge = ops[1]
    assert isinstance(edge, ASTEdge) and edge.edge_match is not None
    assert _is_in_values(edge.edge_match["type"]) == ["R"]


def test_relationship_type_test_declines_shapes_it_cannot_fold() -> None:
    from graphistry.compute.gfql.cypher.where_membership import _relationship_type_test
    from graphistry.compute.gfql.expr_parser import (
        BinaryOp, FunctionCall, Identifier, ListLiteral, Literal, PropertyAccessExpr,
    )

    r = Identifier("r")
    nested = PropertyAccessExpr(PropertyAccessExpr(r, "x"), "type")
    assert _relationship_type_test(BinaryOp("=", nested, Literal("R"))) is None
    assert _relationship_type_test(BinaryOp("in", FunctionCall("type", (r,)), PropertyAccessExpr(r, "kinds"))) is None
    assert _relationship_type_test(BinaryOp("in", FunctionCall("type", (r,)), ListLiteral((Literal(1), Literal(2))))) is None
    assert _relationship_type_test(BinaryOp("=", FunctionCall("type", (r,)), Literal("R"))) == ("r", ["R"])


def test_an_unparseable_sibling_condition_keeps_the_type_test_in_the_where() -> None:
    from graphistry.compute.gfql.cypher.ast import SourceSpan
    from graphistry.compute.gfql.cypher.where_membership import _literal_membership_seed

    ops = _lowered("MATCH (a)-[r]->(b) RETURN b")
    targets = {"a": ops[0], "r": ops[1], "b": ops[2]}
    span = SourceSpan(line=1, column=1, end_line=1, end_column=1, start_pos=0, end_pos=0)
    seed = _literal_membership_seed(
        "type(r) IN ['R', 'S']", span=span, alias_targets=targets, params=None, other_conjuncts=["r.w >"],
    )
    assert seed is None


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("where, expected", [
    ("r.type IN ['R', 'S'] AND type(r) = 'S'", [(2, 3)]),
    ("type(r) = 'S' AND r.type IN ['R', 'S']", [(2, 3)]),
    ("r.type IN ['R', 'S'] AND r.type IN ['S', 'Q']", [(2, 3)]),
])
def test_a_property_type_list_beside_a_second_type_condition_keeps_working(where: str, expected: List[Any], engine: str) -> None:
    nodes = pd.DataFrame({"id": [1, 2, 3, 4]})
    edges = pd.DataFrame({"s": [1, 2, 3, 1, 2, 4], "d": [2, 3, 1, 3, 2, 1], "type": ["R", "S", "R", "Q", None, "r"]})
    if engine == "polars":
        pl = pytest.importorskip("polars")
        g = graphistry.nodes(pl.from_pandas(nodes), "id").edges(pl.from_pandas(edges), "s", "d")
    else:
        g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    out = g.gfql(f"MATCH (a)-[r]->(b) WHERE {where} RETURN a.id AS x, b.id AS y ORDER BY x, y", engine=engine)._nodes
    assert list(zip(out["x"].to_list(), out["y"].to_list())) == expected


def _make_type_graph(mode: str, kind: str) -> Any:
    nodes = pd.DataFrame({"id": [1, 2, 3, 4], "k": [1, 2, 3, 1]})
    base_edges: Dict[str, Any] = {
        "s": [1, 2, 3, 1, 2, 4],
        "d": [2, 3, 1, 3, 2, 1],
        "w": [0, 2, 5, 7, 1, 3],
    }
    if kind == "str":
        base_edges["type"] = ["R", "S", "R", "Q", None, "r"]
    elif kind == "cat":
        base_edges["type"] = pd.Categorical(["R", "S", "R", "Q", None, "r"])
    elif kind == "int":
        base_edges["type"] = [1, 2, 1, 3, 4, 5]
    elif kind == "flag":
        base_edges["label__R"] = pd.array([True, False, True, False, False, True], dtype="boolean")
        base_edges["label__S"] = pd.array([False, True, False, False, False, True], dtype="boolean")
        base_edges["label__Q"] = pd.array([False, False, False, True, False, False], dtype="boolean")
    else:
        raise ValueError(kind)
    edges = pd.DataFrame(base_edges)
    if mode == "pandas":
        return graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    pl = pytest.importorskip("polars")
    nf, ef = pl.from_pandas(nodes), pl.from_pandas(edges)
    return graphistry.nodes(nf.lazy() if mode == "lazy" else nf, "id").edges(
        ef.lazy() if mode == "lazy" else ef, "s", "d"
    )


def _collect_nodes(frame: Any, mode: str) -> Any:
    if mode == "lazy":
        pl = pytest.importorskip("polars")
        if isinstance(frame, pl.LazyFrame):
            return frame.collect()
    return frame


@pytest.mark.parametrize("mode", ["pandas", "polars", "lazy"])
@pytest.mark.parametrize(
    "query, expected",
    [
        ("MATCH (a)-[r]->(b) WHERE r.type IN ['R', 'S'] AND type(r) = 'S' RETURN b.id AS y", [3]),
        ("MATCH (a)-[r]->(b) WHERE type(r) = 'S' AND r.type IN ['R', 'S'] RETURN b.id AS y", [3]),
        ("MATCH (a)-[r]->(b) WHERE r.type IN ['S'] AND type(r) = 'S' RETURN b.id AS y", [3]),
        ("MATCH (a)-[r]->(b) WHERE r.w IN [2, 5] AND r.type IN ['R', 'S'] AND type(r) = 'S' RETURN b.id AS y", [3]),
        ("MATCH (a)-[r]->(b) WHERE r.type IN ['R', 'S'] AND type(r) = 'S' RETURN count(*) AS c", [1]),
        ("MATCH (a)-[r]->(b) WHERE r.type IN ['R', 'S'] AND type(r) = 'S' RETURN a.id AS x, b.id AS y", [(2, 3)]),
        ("MATCH (a)-[r]->(b) WHERE r.type IN ['R', 'S'] AND r.type IN ['S', 'Q'] RETURN a.id AS x, b.id AS y", [(2, 3)]),
        ("MATCH (a)-[r]->(b) WHERE a.id IN [2, 3] AND r.type IN ['R', 'S'] AND r.type IN ['S'] RETURN a.id AS x, b.id AS y", [(2, 3)]),
    ],
)
def test_blocker1_full_regression_matrix_across_engines(mode: str, query: str, expected: List[Any]) -> None:
    engine = "pandas" if mode == "pandas" else "polars"
    g = _make_type_graph(mode, "str")
    out = _collect_nodes(g.gfql(query, engine=engine)._nodes, mode)
    if "c" in out.columns:
        assert out["c"].to_list() == expected
    elif "x" in out.columns:
        assert sorted(zip(out["x"].to_list(), out["y"].to_list())) == expected
    else:
        assert sorted(out["y"].to_list()) == expected


@pytest.mark.parametrize("mode", ["pandas", "polars", "lazy"])
@pytest.mark.parametrize(
    "where",
    [
        "type(r) IN ['R', 'S']",
        "type(r) = 'R' OR type(r) = 'S'",
        "r:R OR r:S",
        "r.type = 'R' OR r.type = 'S'",
        "type(r) = 'R' AND r.w > 1",
        "r.type = 'R' AND (r.w > 1 OR r.w < 0)",
        "r.type IN ['R', 'S']",
    ],
)
def test_integer_type_column_raises_schema_error_not_raw_polars_error(mode: str, where: str) -> None:
    from graphistry.compute.exceptions import GFQLSchemaError

    engine = "pandas" if mode == "pandas" else "polars"
    g_int = _make_type_graph(mode, "int")
    with pytest.raises(GFQLSchemaError) as exc_info:
        g_int.gfql(f"MATCH (a)-[r]->(b) WHERE {where} RETURN b.id AS y", engine=engine)
    assert "numeric" in str(exc_info.value).lower()

    # Categorical type column matches text rows cleanly across all folded spellings.
    g_cat = _make_type_graph(mode, "cat")
    g_str = _make_type_graph(mode, "str")
    q = f"MATCH (a)-[r]->(b) WHERE {where} RETURN b.id AS y ORDER BY y"
    out_cat = _collect_nodes(g_cat.gfql(q, engine=engine)._nodes, mode)["y"].to_list()
    out_str = _collect_nodes(g_str.gfql(q, engine=engine)._nodes, mode)["y"].to_list()
    assert out_cat == out_str


@pytest.mark.parametrize("mode", ["pandas", "polars", "lazy"])
@pytest.mark.parametrize(
    "where, expected",
    [
        ("type(r) IN ['R', 'S']", [1, 1, 2, 3]),
        ("type(r) = 'R' OR type(r) = 'S'", [1, 1, 2, 3]),
        ("r:R OR r:S", [1, 1, 2, 3]),
        ("r.type = 'R' OR r.type = 'S'", [1, 1, 2, 3]),
        ("r.type = 'R' AND (r.w > 1 OR r.w < 0)", [1, 1]),
        ("(r.type = 'R' OR r.type = 'S') AND b.k > 1", [2, 3]),
    ],
)
def test_flag_table_folded_type_spellings(mode: str, where: str, expected: List[int]) -> None:
    engine = "pandas" if mode == "pandas" else "polars"
    g = _make_type_graph(mode, "flag")
    out = _collect_nodes(
        g.gfql(f"MATCH (a)-[r]->(b) WHERE {where} RETURN b.id AS y ORDER BY y", engine=engine)._nodes,
        mode,
    )
    assert out["y"].to_list() == expected


def test_foldable_edge_guards_are_mutation_pinned() -> None:
    from graphistry.compute.ast import e_forward, n
    from graphistry.compute.gfql.cypher.ast import SourceSpan
    from graphistry.compute.gfql.cypher.where_membership import _foldable_edge, _literal_membership_seed

    span = SourceSpan(line=1, column=1, end_line=1, end_column=1, start_pos=0, end_pos=0)

    # Guard 1: already-typed edge in pattern must NOT be folded into AllOf/IsIn; edge_match['type'] stays exact 'R'.
    typed_edge = e_forward(name="r", edge_match={"type": "R"})
    assert not _foldable_edge(typed_edge)
    targets_typed = {"a": n(name="a"), "r": typed_edge, "b": n(name="b")}
    assert _literal_membership_seed("type(r) IN ['R', 'S']", span=span, alias_targets=targets_typed, params=None) is None
    ops_typed = _lowered("MATCH (a)-[r:R]->(b) WHERE type(r) IN ['R', 'S'] RETURN b")
    assert isinstance(ops_typed[1], ASTEdge) and ops_typed[1].edge_match == {"type": "R"}
    assert _where_rows_exprs(ops_typed), "unfolded type(r) predicate must stay in where_rows"

    # Flag-table mutation pin: pattern-typed [r:R] is NOT folded, so WHERE (r:R OR r:S) stays in where_rows,
    # where absent r.type evaluates to null -> [] on flag-only tables (mutating _foldable_edge would fold/change this).
    for mode in ("pandas", "polars", "lazy"):
        engine = "pandas" if mode == "pandas" else "polars"
        g_flag = _make_type_graph(mode, "flag")
        out_flag = _collect_nodes(
            g_flag.gfql("MATCH (a)-[r:R]->(b) WHERE r:R OR r:S RETURN b.id AS y ORDER BY y", engine=engine)._nodes,
            mode,
        )
        assert out_flag["y"].to_list() == []

    # Guard 2: variable-length edges (min_hops/max_hops/to_fixed_point) must NOT be folded.
    for var_edge in (
        e_forward(name="r", min_hops=1, max_hops=2),
        e_forward(name="r", to_fixed_point=True),
    ):
        assert not _foldable_edge(var_edge)
        targets_var = {"a": n(name="a"), "r": var_edge, "b": n(name="b")}
        assert _literal_membership_seed("type(r) IN ['R', 'S']", span=span, alias_targets=targets_var, params=None) is None


def test_direct_e302_paths_and_numeric_dtype_agreement() -> None:
    from graphistry.compute.ast import e_forward, is_in, n
    from graphistry.compute.exceptions import GFQLSchemaError
    from graphistry.compute.filter_by_dict import _is_numeric_dtype_safe, filter_by_dict
    from graphistry.compute.gfql.lazy.engine.polars.dtypes import is_numeric as _dtype_numeric
    from graphistry.compute.gfql.lazy.engine.polars.predicates import filter_expr_by_dict_polars
    from graphistry.compute.validate.validate_schema import validate_chain_schema

    pl = pytest.importorskip("polars")
    g_int = _make_type_graph("pandas", "int")
    for pred in (is_in(["R", "S"]), is_in(["R"]), "R"):
        ops = [n(), e_forward(edge_match={"type": pred}), n()]
        with pytest.raises(GFQLSchemaError) as exc_v:
            validate_chain_schema(g_int, ops, collect_all=False)
        assert "numeric" in str(exc_v.value).lower()
        assert exc_v.value.context.get("column_type")
        errs = validate_chain_schema(g_int, ops, collect_all=True)
        assert errs is not None and len(errs) == 1 and "numeric" in str(errs[0]).lower()
        assert errs[0].context.get("column_type")

        with pytest.raises(GFQLSchemaError) as exc_f:
            filter_by_dict(g_int._edges, {"type": pred}, engine="pandas")
        assert "numeric" in str(exc_f.value).lower()
        assert exc_f.value.context.get("column_type")

        edges_pl = pl.from_pandas(g_int._edges)
        for frame in (edges_pl, edges_pl.lazy()):
            with pytest.raises(GFQLSchemaError) as exc_p:
                filter_expr_by_dict_polars(frame, {"type": pred})
            assert "numeric" in str(exc_p.value).lower()
            assert exc_p.value.context.get("column_type")

    # Scalar r.type = 'R' and type(r) = 'R' controls also raise GFQLSchemaError on numeric type column.
    for mode in ("pandas", "polars", "lazy"):
        engine = "pandas" if mode == "pandas" else "polars"
        g_m = _make_type_graph(mode, "int")
        for where in ("r.type = 'R'", "type(r) = 'R'"):
            with pytest.raises(GFQLSchemaError) as exc_s:
                g_m.gfql(f"MATCH (a)-[r]->(b) WHERE {where} RETURN b.id AS y", engine=engine)
            assert "numeric" in str(exc_s.value).lower()

    # Verify pandas/Polars numeric dtype helpers agree across core dtypes.
    for dt in (pl.Int64, pl.UInt32, pl.Float64, pl.Boolean, pl.String, pl.Categorical):
        assert _is_numeric_dtype_safe(dt) == _dtype_numeric(dt), dt


def test_flag_table_consistency_union_and_edge_variants() -> None:
    from graphistry.compute.ast import e_reverse, e_undirected, n
    from graphistry.compute.gfql.cypher.ast import SourceSpan
    from graphistry.compute.gfql.cypher.where_membership import _foldable_edge, _literal_membership_seed

    g_pd = _make_type_graph("pandas", "flag")
    # RETURN r.type remains null on flag tables while folded r.type OR matches flag rows.
    ret = g_pd.gfql("MATCH (a)-[r]->(b) WHERE r.type = 'R' OR r.type = 'S' RETURN r.type AS t, count(*) AS c", engine="pandas")._nodes
    assert ret["c"].tolist() == [4] and pd.isna(ret["t"].tolist()[0])
    assert len(g_pd.gfql("MATCH (a)-[r]->(b) WHERE r.type IS NULL RETURN b.id AS y", engine="pandas")._nodes) == 6
    assert len(g_pd.gfql("MATCH (a)-[r]->(b) WHERE r.type <> 'R' RETURN b.id AS y", engine="pandas")._nodes) == 0

    # Empty-result family on flag fixture when residual r.type predicate stays unfolded (absent column -> null).
    for where_empty in (
        "r.type IN ['R', 'S'] AND r.type <> 'S'",
        "r.type IN ['R', 'S'] AND r.type = 'S'",
        "r.type IN ['R', 'S'] AND r.type IS NOT NULL",
        "r.type IN ['R', 'S'] AND NOT r.type = 'S'",
        "r.type IN ['R', 'S'] AND r.type STARTS WITH 'S'",
    ):
        assert len(g_pd.gfql(f"MATCH (a)-[r]->(b) WHERE {where_empty} RETURN b.id AS y", engine="pandas")._nodes) == 0, where_empty

    for mode in ("pandas", "polars", "lazy"):
        engine = "pandas" if mode == "pandas" else "polars"
        g = _make_type_graph(mode, "flag")
        out_w0 = _collect_nodes(
            g.gfql("MATCH (a)-[r {w: 0}]->(b) WHERE r.type = 'R' OR r.type = 'S' RETURN b.id AS y", engine=engine)._nodes,
            mode,
        )
        assert out_w0["y"].to_list() == [2]
        out_union = _collect_nodes(
            g.gfql(
                "MATCH (a)-[r]->(b) WHERE r.type = 'R' OR r.type = 'S' RETURN b.id AS y "
                "UNION MATCH (a)-[r]->(b) WHERE r.type = 'Q' RETURN b.id AS y",
                engine=engine,
            )._nodes,
            mode,
        )
        assert sorted(out_union["y"].to_list()) == [1, 2, 3]

        # Secondary flag cases: r.type IN folds while residual r.type = 'S' is null -> r.w = 0 matches [2];
        # (r:R OR r:S) AND r:S has a second type condition so neither folds and absent r.type yields [].
        out_sec1 = _collect_nodes(
            g.gfql(
                "MATCH (a)-[r]->(b) WHERE r.type IN ['R', 'S'] AND (r.type = 'S' OR r.w = 0) RETURN b.id AS y ORDER BY y",
                engine=engine,
            )._nodes,
            mode,
        )
        assert out_sec1["y"].to_list() == [2]
        out_sec2 = _collect_nodes(
            g.gfql(
                "MATCH (a)-[r]->(b) WHERE (r:R OR r:S) AND r:S RETURN b.id AS y ORDER BY y",
                engine=engine,
            )._nodes,
            mode,
        )
        assert out_sec2["y"].to_list() == []

        # Flag-fixture Blocker-1 regression matrix: a second type condition stays in where_rows where absent r.type -> null (0 rows / count 0).
        for q_flag, want_flag in (
            ("MATCH (a)-[r]->(b) WHERE r.type IN ['R', 'S'] AND type(r) = 'S' RETURN b.id AS y", []),
            ("MATCH (a)-[r]->(b) WHERE type(r) = 'S' AND r.type IN ['R', 'S'] RETURN b.id AS y", []),
            ("MATCH (a)-[r]->(b) WHERE r.type IN ['S'] AND type(r) = 'S' RETURN b.id AS y", []),
            ("MATCH (a)-[r]->(b) WHERE r.w IN [2, 3] AND r.type IN ['R', 'S'] AND type(r) = 'S' RETURN b.id AS y", []),
            ("MATCH (a)-[r]->(b) WHERE r.type IN ['R', 'S'] AND type(r) = 'S' RETURN count(*) AS c", [0]),
            ("MATCH (a)-[r]->(b) WHERE r.type IN ['R', 'S'] AND type(r) = 'S' RETURN a.id AS x, b.id AS y", []),
            ("MATCH (a)-[r]->(b) WHERE r.type IN ['R', 'S'] AND r.type IN ['S', 'Q'] RETURN a.id AS x, b.id AS y", []),
            ("MATCH (a)-[r]->(b) WHERE a.id IN [2, 4] AND r.type IN ['R', 'S'] AND r.type IN ['S'] RETURN a.id AS x, b.id AS y", []),
        ):
            out_b1 = _collect_nodes(g.gfql(q_flag, engine=engine)._nodes, mode)
            if "c" in out_b1.columns:
                assert out_b1["c"].to_list() == want_flag, (mode, q_flag)
            elif "x" in out_b1.columns:
                assert sorted(zip(out_b1["x"].to_list(), out_b1["y"].to_list())) == want_flag, (mode, q_flag)
            else:
                assert sorted(out_b1["y"].to_list()) == want_flag, (mode, q_flag)

    # Reverse and undirected variable-length edges are also rejected by _foldable_edge.
    span = SourceSpan(line=1, column=1, end_line=1, end_column=1, start_pos=0, end_pos=0)
    for var_edge in (
        e_reverse(name="r", min_hops=1, max_hops=2),
        e_undirected(name="r", min_hops=1, max_hops=2),
    ):
        assert not _foldable_edge(var_edge)
        targets = {"a": n(name="a"), "r": var_edge, "b": n(name="b")}
        assert _literal_membership_seed("type(r) IN ['R', 'S']", span=span, alias_targets=targets, params=None) is None
