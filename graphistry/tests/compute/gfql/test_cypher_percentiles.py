from __future__ import annotations

import pandas as pd
import pytest

import graphistry
from graphistry.compute.exceptions import GFQLValidationError

ENGINE = "pandas"

NODES = pd.DataFrame({
    "id": [1, 2, 3, 4, 5, 6, 7, 8, 9],
    "city": ["NY", "NY", "NY", "NY", "SF", "SF", "SF", "LA", "LA"],
    "age": [10, 20, 30, 40, 5, None, 15, 7, 7],
})


def _graph():
    return graphistry.nodes(NODES, "id")


def _rows(query: str, params=None):
    graph = _graph()
    if params is None:
        out = graph.gfql(query, engine=ENGINE)
    else:
        out = graph.gfql(query, engine=ENGINE, params=params)
    frame = out._nodes
    return frame.to_dict("records")


def _one(query: str, params=None):
    rows = _rows(query, params)
    assert len(rows) == 1, rows
    return rows[0]


def test_ungrouped_percentile_cont_interpolates_linear():
    # sorted ages: 5, 7, 7, 10, 15, 20, 30, 40 (null ignored; n=8)
    assert _one("MATCH (n) RETURN percentileCont(n.age, 0.0) AS p")["p"] == pytest.approx(5.0)
    assert _one("MATCH (n) RETURN percentileCont(n.age, 0.25) AS p")["p"] == pytest.approx(7.0)
    assert _one("MATCH (n) RETURN percentileCont(n.age, 0.5) AS p")["p"] == pytest.approx(10.0 + 0.5 * 5.0)
    assert _one("MATCH (n) RETURN percentileCont(n.age, 0.75) AS p")["p"] == pytest.approx(20.0 + 0.25 * 10.0)
    assert _one("MATCH (n) RETURN percentileCont(n.age, 1.0) AS p")["p"] == pytest.approx(40.0)


def test_ungrouped_percentile_disc_nearest_rank():
    # sorted ages n=8: idx = ceil(q*8)-1
    assert _one("MATCH (n) RETURN percentileDisc(n.age, 0.0) AS p")["p"] == 5
    assert _one("MATCH (n) RETURN percentileDisc(n.age, 0.125) AS p")["p"] == 5   # ceil(1)=1 -> idx0
    assert _one("MATCH (n) RETURN percentileDisc(n.age, 0.5) AS p")["p"] == 10    # ceil(4)=4 -> idx3
    assert _one("MATCH (n) RETURN percentileDisc(n.age, 0.75) AS p")["p"] == 20    # ceil(6)=6 -> idx5
    assert _one("MATCH (n) RETURN percentileDisc(n.age, 1.0) AS p")["p"] == 40


def test_ungrouped_percentile_with_small_vectors():
    assert _one("MATCH (n) WHERE n.city = 'SF' RETURN percentileCont(n.age, 0.5) AS p")["p"] == pytest.approx(10.0)
    assert _one("MATCH (n) WHERE n.city = 'SF' RETURN percentileDisc(n.age, 0.5) AS p")["p"] == 5
    assert _one("MATCH (n) WHERE n.city = 'LA' RETURN percentileCont(n.age, 0.5) AS p")["p"] == pytest.approx(7.0)
    assert _one("MATCH (n) WHERE n.city = 'LA' RETURN percentileDisc(n.age, 0.9) AS p")["p"] == 7


def test_grouped_return_percentiles():
    rows = _rows(
        "MATCH (n) RETURN n.city AS city, "
        "percentileCont(n.age, 0.5) AS cont, percentileDisc(n.age, 0.5) AS disc "
        "ORDER BY city"
    )
    assert rows == [
        {"city": "LA", "cont": pytest.approx(7.0), "disc": 7},
        {"city": "NY", "cont": pytest.approx(25.0), "disc": 20},
        {"city": "SF", "cont": pytest.approx(10.0), "disc": 5},
    ]


def test_grouped_with_then_return_percentiles():
    # WITH-stage aggregate must produce the same values as the direct RETURN form.
    rows = _rows(
        "MATCH (n) WITH n.city AS city, percentileCont(n.age, 0.5) AS med "
        "RETURN city, med ORDER BY city"
    )
    assert [r["city"] for r in rows] == ["LA", "NY", "SF"]
    assert [r["med"] for r in rows] == [pytest.approx(7.0), pytest.approx(25.0), pytest.approx(10.0)]


def test_singleton_group_returns_its_value():
    rows = _rows(
        "MATCH (n) WHERE n.id = 8 WITH percentileCont(n.age, 0.0) AS c, "
        "percentileDisc(n.age, 1.0) AS d, n.city AS city RETURN city, c, d ORDER BY city"
    )
    assert rows == [{"city": "LA", "c": pytest.approx(7.0), "d": 7}]


def test_nulls_are_ignored_and_all_null_group_is_null():
    rows = _rows(
        "MATCH (n) WITH n.city AS city, percentileCont(n.age, 0.5) AS c, "
        "percentileDisc(n.age, 0.5) AS d ORDER BY city RETURN city, c, d"
    )
    by_city = {r["city"]: r for r in rows}
    assert by_city["SF"]["c"] == pytest.approx(10.0) and by_city["SF"]["d"] == 5
    null_rows = _rows(
        "UNWIND [$x] AS v RETURN percentileCont(v, 0.5) AS c, percentileDisc(v, 0.5) AS d",
        params={"x": None},
    )
    assert null_rows == [{"c": None, "d": None}]


def test_empty_input_ungrouped_returns_single_null_row():
    rows = _rows("MATCH (n) WHERE n.age > 1000 RETURN percentileCont(n.age, 0.5) AS c, "
                 "percentileDisc(n.age, 0.5) AS d")
    assert rows == [{"c": None, "d": None}]


def test_empty_grouped_input_returns_no_rows():
    assert _rows("MATCH (n) WHERE n.age > 1000 WITH n.city AS city, "
                 "percentileCont(n.age, 0.5) AS c RETURN city, c") == []


def test_q_literal_vs_parameter_equivalence():
    lit = _one("MATCH (n) RETURN percentileCont(n.age, 0.5) AS p")
    par = _one("MATCH (n) RETURN percentileCont(n.age, $q) AS p", params={"q": 0.5})
    assert lit["p"] == pytest.approx(par["p"])
    lit_d = _one("MATCH (n) RETURN percentileDisc(n.age, 0.75) AS p")
    par_d = _one("MATCH (n) RETURN percentileDisc(n.age, $q) AS p", params={"q": 0.75})
    assert lit_d["p"] == par_d["p"]


def test_integer_q_literals_zero_and_one():
    assert _one("MATCH (n) RETURN percentileCont(n.age, 0) AS p")["p"] == pytest.approx(5.0)
    assert _one("MATCH (n) RETURN percentileCont(n.age, 1) AS p")["p"] == pytest.approx(40.0)


@pytest.mark.parametrize("q", [-0.01, 1.01, 2, "x", None])
def test_invalid_q_value_raises(q):
    graph = _graph()
    with pytest.raises(GFQLValidationError):
        if isinstance(q, str) and q == "x":
            graph.gfql("MATCH (n) RETURN percentileCont(n.age, 'x') AS p", engine=ENGINE)
        elif q is None:
            graph.gfql("MATCH (n) RETURN percentileCont(n.age, $q) AS p", engine=ENGINE,
                       params={"q": None})
        else:
            graph.gfql("MATCH (n) RETURN percentileCont(n.age, $q) AS p", engine=ENGINE,
                       params={"q": q})


@pytest.mark.parametrize("q", [-0.01, 1.01])
def test_invalid_q_for_disc_raises(q):
    with pytest.raises(GFQLValidationError):
        _graph().gfql("MATCH (n) RETURN percentileDisc(n.age, $q) AS p", engine=ENGINE,
                      params={"q": q})


@pytest.mark.parametrize("query", [
    "MATCH (n) RETURN percentileCont(n.age) AS p",
    "MATCH (n) RETURN percentileCont(n.age, 0.5, 0.5) AS p",
    "MATCH (n) RETURN percentileDisc(n.age) AS p",
    "MATCH (n) RETURN percentileDisc(n.age, 0.5, 1) AS p",
])
def test_invalid_arity_raises(query):
    with pytest.raises(GFQLValidationError):
        _graph().gfql(query, engine=ENGINE)


def test_missing_q_parameter_raises():
    with pytest.raises(GFQLValidationError):
        _graph().gfql("MATCH (n) RETURN percentileCont(n.age, $q) AS p", engine=ENGINE, params={})


@pytest.mark.parametrize("expr", ["true", "null", "n.age", "-0.1", "1.1", "'0.5'"])
def test_invalid_percentile_expression(expr):
    with pytest.raises(GFQLValidationError, match="percentile"):
        _rows(f"MATCH (n) RETURN percentileDisc(n.age, {expr}) AS p")


@pytest.mark.parametrize("value", ["true", "'hello'", "[1, 2]"])
def test_non_numeric_input(value):
    from graphistry.compute.exceptions import GFQLTypeError

    with pytest.raises(GFQLTypeError, match="numeric"):
        _rows(f"UNWIND [{value}] AS v RETURN percentileCont(v, 0.5) AS p")


def test_row_stage_and_post_aggregate_expression():
    assert _one("UNWIND [1, 3, null, 5, 9] AS v WITH percentileCont(v, $q) AS p "
                "RETURN p + 1 AS result", {"q": 0.25}) == {"result": 3.5}
    assert _one("UNWIND [1, 3, 5, 9] AS v RETURN percentileDisc(v, 0.5) + 1 AS result") == {"result": 4}


def test_discrete_preserves_large_integer_beside_null_group():
    big = 2**53 + 1
    nodes = pd.DataFrame({"id": [1, 2], "k": ["a", "b"], "v": pd.array([big, None], dtype="Int64")})
    out = graphistry.nodes(nodes, "id").gfql(
        "MATCH (n) RETURN n.k AS k, percentileDisc(n.v, 0.5) AS p ORDER BY k", engine="pandas"
    )._nodes
    assert out.to_dict("records") == [{"k": "a", "p": big}, {"k": "b", "p": None}]


def test_relationship_multiplicity():
    edges = pd.DataFrame({"s": [1, 2, 3, 4], "d": [5, 5, 5, 7]})
    out = _graph().edges(edges, "s", "d").gfql(
        "MATCH (a)-[r]->(b) RETURN percentileCont(b.age, 0.5) AS c, "
        "percentileDisc(b.age, 0.75) AS d", engine="pandas"
    )._nodes
    assert out.to_dict("records") == [{"c": 5.0, "d": 5}]


@pytest.mark.parametrize("func", ["percentileCont", "percentileDisc"])
def test_polars_refuses_percentiles(func):
    pl = pytest.importorskip("polars")
    from graphistry.compute.exceptions import GFQLUnsupportedError
    from graphistry.compute.gfql import lazy
    from graphistry.compute.gfql.lazy.engine.polars.row_pipeline import group_by_polars

    graph = graphistry.nodes(pl.from_pandas(NODES), "id")
    with pytest.raises(GFQLUnsupportedError, match="pandas"):
        graph.gfql(f"MATCH (n) RETURN {func}(n.age, 0.5) AS p", engine="polars")
    with lazy.target_mode(lazy.ExecutionTarget.GPU), pytest.raises(GFQLUnsupportedError) as exc:
        group_by_polars(graph, [], [("p", func.lower(), "age", 0.5)])
    assert exc.value.context["engine"] == "polars-gpu"


@pytest.mark.parametrize("q", [True, False, "0.5", float("inf"), float("nan")])
def test_invalid_parameter_types_and_bounds(q):
    with pytest.raises(GFQLValidationError):
        _one("MATCH (n) RETURN percentileCont(n.age, $q) AS p", {"q": q})


def test_discrete_fraction_on_rank_boundary():
    nodes = pd.DataFrame({"id": range(1, 101)})
    out = graphistry.nodes(nodes, "id").gfql(
        "MATCH (n) RETURN percentileDisc(n.id, 0.07) AS exact, "
        "percentileDisc(n.id, 0.07001) AS above", engine="pandas"
    )._nodes
    assert out.to_dict("records") == [{"exact": 7, "above": 8}]


def test_percentile_wire_validation():
    from graphistry.compute.gfql.call.support import is_list_of_agg_specs

    assert is_list_of_agg_specs([["p", "percentilecont", "x", 0.25]])
    for spec in [
        ["p", "percentilecont", "x"], ["p", "percentilecont", "x", -1],
        ["p", "percentiledisc", "*", 0.5], ["p", "percentiledisc", "x", True],
        ["p", "count", "x", 0.5], ["p", "sum", "x", 0.5],
    ]:
        assert not is_list_of_agg_specs([spec])


def test_sparse_categorical_groups_and_unaliased_order():
    nodes = pd.DataFrame({
        "id": [1, 2], "city": pd.Categorical(["NY", "SF"], categories=["NY", "SF", "LA"]),
        "age": [5, 7],
    })
    graph = graphistry.nodes(nodes, "id")
    rows = graph.gfql(
        "MATCH (n) RETURN n.city AS city, n.id AS id, percentileDisc(n.age, 0.5) AS p "
        "ORDER BY id", engine="pandas"
    )._nodes
    assert rows.to_dict("records") == [{"city": "NY", "id": 1, "p": 5}, {"city": "SF", "id": 2, "p": 7}]
    ordered = graph.gfql(
        "MATCH (n) RETURN n.city AS city, percentileCont(n.age, 0.5) "
        "ORDER BY percentileCont(n.age, 0.5) DESC", engine="pandas"
    )._nodes
    assert ordered["city"].tolist() == ["SF", "NY"]


@pytest.mark.parametrize("q,index", [(0.07, 7), (0.29, 29)])
def test_continuous_exact_rank_avoids_rounding_drift(q, index):
    nodes = pd.DataFrame({"id": range(101), "v": [-10**18] * index + [0] + [10**18] * (100 - index)})
    out = graphistry.nodes(nodes, "id").gfql(
        "MATCH (n) RETURN percentileCont(n.v, $q) AS p", engine="pandas", params={"q": q}
    )._nodes
    assert out["p"].tolist() == [0.0]


@pytest.mark.parametrize("expr", [
    "percentileCont(n.age + 1, 0.5)", "percentileDisc(n.age, $q)", "percentileCont(n.age, $q)",
])
def test_unaliased_order_by_projected_percentile(expr):
    rows = _rows(f"MATCH (n) RETURN n.city AS city, {expr} ORDER BY {expr} DESC", {"q": 0.5})
    expected = ["NY", "LA", "SF"] if "Disc" in expr else ["NY", "SF", "LA"]
    assert [r["city"] for r in rows] == expected
