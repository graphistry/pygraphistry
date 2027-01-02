"""#3265 native same-path two-hop WHERE keeps only edges on complete matching paths.

The expected nodes and each edge role's physical edge identities come from a small
independent walk oracle over the input rows, not from the graph executor.
"""
import pandas as pd
import pytest

import graphistry
from graphistry import e_forward, n
from graphistry.compute.gfql.same_path_types import col, compare

ENGINES = ["pandas", "cudf"]

_OPS = {
    "==": lambda left, right: left == right,
    "!=": lambda left, right: left != right,
    "<": lambda left, right: left < right,
    "<=": lambda left, right: left <= right,
    ">": lambda left, right: left > right,
    ">=": lambda left, right: left >= right,
}


def _require_engine(engine: str) -> None:
    if engine == "cudf":
        pytest.importorskip("cudf", reason="cudf engine lane requires a GPU box")


def _frame(pdf: pd.DataFrame, engine: str):
    if engine == "cudf":
        import cudf
        return cudf.from_pandas(pdf)
    return pdf


def _to_pandas(frame):
    if hasattr(frame, "to_pandas"):
        return frame.to_pandas()
    return frame


def _walk_oracle(nodes: pd.DataFrame, edges: pd.DataFrame, clauses, *, eid_col=None):
    node_rows = {row["id"]: row for row in nodes.to_dict("records")}
    edge_rows = list(edges.to_dict("records"))

    def edge_key(row):
        return row[eid_col] if eid_col else (row["s"], row["d"])

    def value_for(bindings, alias, column):
        _, row = bindings[alias]
        return row.get(column)

    def compare_values(left, op, right):
        if left is None or right is None:
            return False
        try:
            return _OPS[op](left, right)
        except TypeError:
            return False

    out_nodes = set()
    out_role_r = set()
    out_role_t = set()
    for first in edge_rows:
        mid = first["d"]
        for second in edge_rows:
            if second["s"] != mid:
                continue
            start = first["s"]
            end = second["d"]
            if start not in node_rows or mid not in node_rows or end not in node_rows:
                continue
            bindings = {
                "a": ("node", node_rows[start]),
                "r": ("edge", first),
                "b": ("node", node_rows[mid]),
                "t": ("edge", second),
                "c": ("node", node_rows[end]),
            }
            if not all(
                compare_values(
                    value_for(bindings, clause.left.alias, clause.left.column),
                    clause.op,
                    value_for(bindings, clause.right.alias, clause.right.column),
                )
                for clause in clauses
            ):
                continue
            out_nodes.update((start, mid, end))
            out_role_r.add(edge_key(first))
            out_role_t.add(edge_key(second))
    return out_nodes, out_role_r, out_role_t


def _native_result(g, clauses, engine: str, eid_col=None):
    chain = [n(name="a"), e_forward(name="r"), n(name="b"), e_forward(name="t"), n(name="c")]
    out = g.gfql(chain, where=clauses, engine=engine)
    nodes = _to_pandas(out._nodes)
    edges = _to_pandas(out._edges)
    out_nodes = set(nodes["id"].tolist())
    if eid_col is None:
        out_role_r = set(
            zip(edges.loc[edges["r"].notna(), "s"], edges.loc[edges["r"].notna(), "d"])
        )
        out_role_t = set(
            zip(edges.loc[edges["t"].notna(), "s"], edges.loc[edges["t"].notna(), "d"])
        )
    else:
        out_role_r = set(edges.loc[edges["r"].notna(), eid_col].tolist())
        out_role_t = set(edges.loc[edges["t"].notna(), eid_col].tolist())
    return out_nodes, out_role_r, out_role_t


def _assert_matches_oracle(
    engine, nodes, edges, clauses, expected, *, eid_col=None, use_index=False
):
    _require_engine(engine)
    oracle = _walk_oracle(nodes, edges, clauses, eid_col=eid_col)
    assert oracle == expected
    g = graphistry.nodes(_frame(nodes, engine), "id")
    if eid_col is None:
        g = g.edges(_frame(edges, engine), "s", "d")
    else:
        g = g.edges(_frame(edges, engine), "s", "d", eid_col)
    if use_index:
        g = g.gfql_index_all()
    assert _native_result(g, clauses, engine, eid_col=eid_col) == expected


FAIL_NODES = pd.DataFrame({"id": [0, 1, 8, 9, 10], "k": [0, 1, 8, 9, 0]})
FAIL_EDGES = pd.DataFrame({"s": [0, 1, 8, 9], "d": [1, 10, 9, 10]})


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("later_alias_first", [False, True])
def test_failing_graph_prunes_edge_on_no_matching_path(engine, later_alias_first):
    clauses = (
        [compare(col("c", "k"), "==", col("a", "k"))]
        if later_alias_first
        else [compare(col("a", "k"), "==", col("c", "k"))]
    )
    expected = ({0, 1, 10}, {(0, 1)}, {(1, 10)})
    _assert_matches_oracle(engine, FAIL_NODES, FAIL_EDGES, clauses, expected)


@pytest.mark.parametrize("engine", ENGINES)
def test_passing_control(engine):
    nodes = pd.DataFrame({"id": [0, 1, 10], "k": [0, 1, 0]})
    edges = pd.DataFrame({"s": [0, 1], "d": [1, 10]})
    clauses = [compare(col("a", "k"), "==", col("c", "k"))]
    expected = ({0, 1, 10}, {(0, 1)}, {(1, 10)})
    _assert_matches_oracle(engine, nodes, edges, clauses, expected)


@pytest.mark.parametrize("engine", ENGINES)
def test_second_valid_path_keeps_both_and_drops_invalid_branches(engine):
    nodes = pd.DataFrame(
        {
            "id": [0, 1, 8, 9, 10, 20, 21, 30, 31, 32],
            "k": [0, 1, 8, 9, 0, 0, 2, 0, 1, 3],
        }
    )
    edges = pd.DataFrame(
        {
            "s": [0, 1, 8, 9, 20, 21, 30, 31],
            "d": [1, 10, 9, 10, 21, 10, 31, 32],
        }
    )
    clauses = [compare(col("a", "k"), "==", col("c", "k"))]
    expected = (
        {0, 1, 10, 20, 21},
        {(0, 1), (20, 21)},
        {(1, 10), (21, 10)},
    )
    _assert_matches_oracle(engine, nodes, edges, clauses, expected)


@pytest.mark.parametrize("engine", ENGINES)
def test_parallel_edges_are_preserved_per_role(engine):
    nodes = pd.DataFrame({"id": [0, 1, 8, 9, 10], "k": [0, 1, 8, 9, 0]})
    edges = pd.DataFrame(
        {
            "s": [0, 0, 1, 1, 8, 9],
            "d": [1, 1, 10, 10, 9, 10],
            "eid": ["a1", "a2", "b1", "b2", "c1", "d1"],
        }
    )
    clauses = [compare(col("a", "k"), "==", col("c", "k"))]
    expected = ({0, 1, 10}, {"a1", "a2"}, {"b1", "b2"})
    _assert_matches_oracle(engine, nodes, edges, clauses, expected, eid_col="eid")


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("later_alias_first", [False, True])
def test_multiple_predicates_keep_only_paths_matching_every_clause(engine, later_alias_first):
    nodes = pd.DataFrame(
        {
            "id": [0, 1, 8, 9, 10, 20, 21],
            "k": [0, 1, 8, 9, 0, 0, 2],
            "g": [0, 9, 0, 9, 0, 1, 9],
        }
    )
    edges = pd.DataFrame(
        {
            "s": [0, 1, 8, 9, 20, 21],
            "d": [1, 10, 9, 10, 21, 10],
        }
    )
    clauses = (
        [
            compare(col("c", "g"), "==", col("a", "g")),
            compare(col("c", "k"), "==", col("a", "k")),
        ]
        if later_alias_first
        else [
            compare(col("a", "k"), "==", col("c", "k")),
            compare(col("a", "g"), "==", col("c", "g")),
        ]
    )
    expected = ({0, 1, 10}, {(0, 1)}, {(1, 10)})
    _assert_matches_oracle(engine, nodes, edges, clauses, expected)


@pytest.mark.parametrize("engine", ENGINES)
def test_edge_legitimately_used_in_both_roles_is_preserved(engine):
    nodes = pd.DataFrame({"id": [0, 1, 2, 3], "k": [0, 0, 0, 0]})
    edges = pd.DataFrame(
        {
            "s": [0, 1, 2],
            "d": [1, 2, 3],
            "eid": ["e01", "e12", "e23"],
        }
    )
    clauses = [compare(col("a", "k"), "==", col("c", "k"))]
    expected = ({0, 1, 2, 3}, {"e01", "e12"}, {"e12", "e23"})
    _assert_matches_oracle(engine, nodes, edges, clauses, expected, eid_col="eid")


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("two_clauses", [False, True])
def test_cross_edges_between_allowed_nodes_are_dropped(engine, two_clauses):
    nodes = pd.DataFrame(
        {
            "id": [0, 1, 20, 21, 10, 30],
            "k": [0, 9, 1, 8, 0, 1],
            "g": [0, 9, 1, 8, 0, 1],
        }
    )
    edges = pd.DataFrame(
        {
            "s": [0, 1, 20, 21, 0, 1],
            "d": [1, 10, 21, 30, 21, 30],
        }
    )
    clauses = [compare(col("a", "k"), "==", col("c", "k"))]
    if two_clauses:
        clauses.append(compare(col("a", "g"), "==", col("c", "g")))
    expected = (
        {0, 1, 10, 20, 21, 30},
        {(0, 1), (20, 21)},
        {(1, 10), (21, 30)},
    )
    _assert_matches_oracle(engine, nodes, edges, clauses, expected)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("use_index", [False, True])
@pytest.mark.parametrize(
    "j4, expected",
    [
        (8, (set(), set(), set())),
        (7, ({1, 2, 4}, {(1, 2)}, {(2, 4)})),
    ],
)
def test_two_predicates_must_hold_on_the_same_path(engine, use_index, j4, expected):
    nodes = pd.DataFrame(
        {
            "id": [0, 1, 2, 3, 4],
            "k": [1, 2, 0, 1, 2],
            "j": [7, 8, 0, 7, j4],
        }
    )
    edges = pd.DataFrame({"s": [0, 1, 2, 2], "d": [2, 2, 3, 4]})
    clauses = [
        compare(col("a", "k"), "==", col("c", "k")),
        compare(col("a", "j"), "!=", col("c", "j")),
    ]
    _assert_matches_oracle(engine, nodes, edges, clauses, expected, use_index=use_index)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize(
    "j4, expected",
    [
        (8, []),
        (7, [(1, 2, 4)]),
    ],
)
def test_two_predicate_cypher_control(engine, j4, expected):
    _require_engine(engine)
    nodes = pd.DataFrame(
        {
            "id": [0, 1, 2, 3, 4],
            "k": [1, 2, 0, 1, 2],
            "j": [7, 8, 0, 7, j4],
        }
    )
    edges = pd.DataFrame({"s": [0, 1, 2, 2], "d": [2, 2, 3, 4]})
    g = graphistry.nodes(_frame(nodes, engine), "id").edges(_frame(edges, engine), "s", "d")
    query = (
        "MATCH (a)-->(b)-->(c) "
        "WHERE a.k = c.k AND a.j <> c.j "
        "RETURN a.id AS aa, b.id AS bb, c.id AS cc "
        "ORDER BY aa, bb, cc"
    )
    out = g.gfql(query, engine=engine)
    frame = _to_pandas(out._nodes)
    rows = [
        (int(row["aa"]), int(row["bb"]), int(row["cc"]))
        for row in frame.to_dict("records")
    ]
    assert rows == expected


@pytest.mark.parametrize("engine", ENGINES)
def test_low_cardinality_line_workload(engine):
    nodes = pd.DataFrame({"id": list(range(100)), "k": [i % 10 for i in range(100)]})
    line_edges = pd.DataFrame({"s": list(range(99)), "d": list(range(1, 100))})
    clauses = [compare(col("a", "k"), "==", col("c", "k"))]
    _assert_matches_oracle(engine, nodes, line_edges, clauses, (set(), set(), set()))

    shortcut_edges = pd.concat(
        [line_edges, pd.DataFrame({"s": [1], "d": [10]})],
        ignore_index=True,
    )
    expected = (
        {0, 1, 10, 11},
        {(0, 1), (1, 10)},
        {(1, 10), (10, 11)},
    )
    _assert_matches_oracle(engine, nodes, shortcut_edges, clauses, expected)
