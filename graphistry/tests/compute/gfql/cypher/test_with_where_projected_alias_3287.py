"""``WITH n, <value> AS name WHERE ...`` filters on the value, not on a column called ``name`` (#3287)."""
import pandas as pd
import pytest

import graphistry
from graphistry.compute.gfql.cypher.lowering import _rewrite_expr_identifiers, _render_expr_node
from graphistry.compute.gfql.expr_parser import collect_identifiers, parse_expr

NODES = pd.DataFrame({"id": ["a", "b", "c"], "score": [1, 5, 9], "rank": [9, 5, 1], "first name": ["u", "v", "w"]})
EDGES = pd.DataFrame({"s": ["a", "b"], "d": ["b", "c"], "w": [1, 7], "v": [7, 1]})

# (query, ids); every value is easy to read off NODES and EDGES.
BOTH_ENGINES = [
    # The name is also a property of the node.
    ("MATCH (n) WITH n, n.rank AS score WHERE score > 5 RETURN n.id AS id", ["a"]),
    ("MATCH (n) WITH n, n.score + 1 AS score WHERE score > 5 RETURN n.id AS id", ["b", "c"]),
    ("MATCH (n) WITH DISTINCT n, n.score AS rank WHERE rank > 5 RETURN n.id AS id", ["c"]),
    ("MATCH (n) WITH n, n.score AS rank WHERE n.rank > 5 RETURN n.id AS id", ["a"]),
    ("MATCH (n) WITH n, n.score AS rank WHERE rank > 5 AND n.rank < 5 RETURN n.id AS id", ["c"]),
    # The name is new.
    ("MATCH (n) WITH n, n.score AS s WHERE s > 5 RETURN n.id AS id", ["c"]),
    ("MATCH (n) WITH n, 5 AS s WHERE n.score = s RETURN n.id AS id", ["b"]),
    ("MATCH (n) WITH n, n.score AS `my s` WHERE `my s` > 5 RETURN n.id AS id", ["c"]),
    ("MATCH (n) WITH n, n.`first name` AS f WHERE f = 'v' RETURN n.id AS id", ["b"]),
    ("MATCH (n) WITH n, n.missing AS m WHERE m IS NULL RETURN n.id AS id", ["a", "b", "c"]),
    # Through a second WITH.
    ("MATCH (n) WITH n, n.score AS s WITH n, s WHERE s > 5 RETURN n.id AS id", ["c"]),
    ("MATCH (n) WITH n, n.score AS s WITH n, s AS rank WHERE rank > 5 RETURN n.id AS id", ["c"]),
    # After a relationship: one alias kept, both kept, the relationship kept.
    ("MATCH (n)-[r]->(m) WITH n, n.score AS rank WHERE rank > 1 RETURN n.id AS id", ["b"]),
    ("MATCH (n)-[r]->(m) WITH n, m, n.rank AS score WHERE score > 5 RETURN n.id AS id", ["a"]),
    ("MATCH (n)-[r]->(m) WITH r, r.v AS w WHERE w > 5 RETURN r.s AS id", ["a"]),
]
# Native Polars declines loops in a row filter.
PANDAS_ONLY = [
    ("MATCH (n) WITH n, n.score AS s WHERE any(x IN [5] WHERE x = s) RETURN n.id AS id", ["b"]),
    ("MATCH (n) WITH n, n.score AS s WHERE any(s IN [5] WHERE s = 5) RETURN n.id AS id", ["a", "b", "c"]),
    ("MATCH (n) WITH n, n.score AS s WHERE any(s IN [s] WHERE s = 5) RETURN n.id AS id", ["b"]),
    ("MATCH (n) WITH n, n.score AS s WHERE any(score IN [5] WHERE score = s) RETURN n.id AS id", ["b"]),
    ("MATCH (n) WITH n, n.score + 1 AS s WHERE any(n IN [6] WHERE n = s) RETURN n.id AS id", ["b"]),
    ("MATCH (n) WITH n, n.score AS s WHERE any(n IN [{x: 5}] WHERE n.x = s) RETURN n.id AS id", ["b"]),
    ("MATCH (n) WITH n, n.score AS s WHERE size([score IN [1, 5] WHERE score = s | score]) = 1 RETURN n.id AS id", ["a", "b"]),
    ("MATCH (n) WITH n, n.score AS rank WHERE rank > 5 AND any(rank IN [1] WHERE rank = 1) RETURN n.id AS id", ["c"]),
]


def _ids(query, engine):
    nodes, edges = NODES, EDGES
    if engine == "polars":
        pl = pytest.importorskip("polars")
        nodes, edges = pl.from_pandas(NODES), pl.from_pandas(EDGES)
    result = graphistry.nodes(nodes, "id").edges(edges, "s", "d").gfql(query, engine=engine)
    return sorted(result._nodes["id"].to_list())


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("query, ids", BOTH_ENGINES)
def test_with_where_reads_the_projected_value(query, ids, engine):
    assert _ids(query, engine) == ids


@pytest.mark.parametrize("query, ids", PANDAS_ONLY)
def test_with_where_keeps_loop_variables_apart(query, ids):
    assert _ids(query, "pandas") == ids


@pytest.mark.parametrize(
    "text, names",
    [
        ("s > 5 AND any(s IN [1] WHERE s = 1)", {"s"}),
        ("any(s IN s WHERE s = 1)", {"s"}),
        ("any(s IN [1] WHERE s = t)", {"t"}),
    ],
)
def test_a_loop_variable_only_hides_names_in_its_body(text, names):
    assert collect_identifiers(parse_expr(text)) == names


def test_a_renamed_loop_variable_avoids_names_in_use():
    node = parse_expr("any(n IN [1] WHERE n = s AND n.x = n_)")
    text = _render_expr_node(_rewrite_expr_identifiers(node, {"s": "n.score"}))
    assert text == _render_expr_node(parse_expr("any(n__ IN [1] WHERE n__ = n.score AND n__.x = n_)"))
