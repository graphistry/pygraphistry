"""#2763: date predicates must not depend on how the date column is stored.

Arrow ``date32``/``date64`` columns compared with a ``date(...)`` literal, and
``datetime64`` columns (what a Polars ``Date`` becomes under ``engine='pandas'``)
compared with a Python ``date`` parameter, used to drop every matching edge.
"""
from datetime import date, datetime, time
import json

import pandas as pd
import pytest

import graphistry
from graphistry.compute.gfql.cypher import cypher_to_gfql

from .test_endpoint_closure_matrix import ALL_ENGINES, _frame, _require_engine

pa = pytest.importorskip("pyarrow")
pl = pytest.importorskip("polars")

DAY = date(2024, 1, 5)
DAYS = [date(2024, 1, 4), DAY, date(2024, 1, 6), None]


def _graph(kind: str):
    edges = pd.DataFrame({"src": [1, 2, 3, 4], "dst": [2, 3, 4, 1]})
    nodes = pd.DataFrame({"id": [1, 2, 3, 4]})
    if kind == "datetime64":
        edges["date"] = pd.to_datetime(DAYS)
    elif kind in ("date32", "date64"):
        arrow_type = pa.date32() if kind == "date32" else pa.date64()
        edges["date"] = pd.Series(DAYS, dtype=pd.ArrowDtype(arrow_type))
    else:
        edges["date"] = pd.Series(DAYS, dtype=object)
    if kind.startswith("polars"):
        nodes_pl, edges_pl = pl.from_pandas(nodes), pl.from_pandas(edges)
        if kind == "polars-lazy":
            return graphistry.nodes(nodes_pl.lazy(), "id").edges(edges_pl.lazy(), "src", "dst")
        return graphistry.nodes(nodes_pl, "id").edges(edges_pl, "src", "dst")
    return graphistry.nodes(nodes, "id").edges(edges, "src", "dst")


# Polars input frames only make sense under engine="pandas"; the other engines
# take the same column storage converted to their own frame type.
ENGINE_KINDS = [
    (engine, kind)
    for engine in ALL_ENGINES
    for kind in (["datetime64"] if engine == "cudf" else ["object", "date32", "date64"]
                 + (["polars", "polars-lazy"] if engine == "pandas" else []))
]


def _engine_graph(engine: str, kind: str):
    g = _graph(kind)
    if engine == "pandas":
        return g
    return graphistry.nodes(_frame(g._nodes, engine), "id").edges(_frame(g._edges, engine), "src", "dst")


def _pandas(df):
    return df.to_pandas() if hasattr(df, "to_pandas") else df


def _count(kind: str, query: str, params=None, engine: str = "pandas") -> int:
    _require_engine(engine)
    g = _engine_graph(engine, kind)
    out = _pandas(g.gfql(query, engine=engine, language="cypher", params=params)._nodes)
    return int(out["n"].iloc[0]) if len(out) else 0


@pytest.mark.parametrize("engine,kind", ENGINE_KINDS)
@pytest.mark.parametrize("expr,params", [("date('2024-01-05')", None), ("$d", {"d": DAY})])
@pytest.mark.parametrize("op,expected", [("=", 1), ("<>", 2), ("<", 1), (">", 1), ("<=", 2), (">=", 2)])
def test_date_predicate_counts(engine, kind, expr, params, op, expected):
    query = f"MATCH ()-[r]->() WHERE r.date {op} {expr} RETURN count(*) AS n"
    assert _count(kind, query, params, engine=engine) == expected


@pytest.mark.parametrize("kind", ["date32", "date64", "polars", "polars-lazy"])
@pytest.mark.parametrize("expr,params", [("date('2024-01-05')", None), ("$d", {"d": DAY})])
@pytest.mark.parametrize("op,sources", [("=", [2]), ("<>", [1, 3]), ("<", [1])])
def test_date_predicate_surviving_edges(kind, expr, params, op, sources):
    query = f"MATCH ()-[r]->() WHERE r.date {op} {expr} RETURN r.src AS s, r.date AS d ORDER BY s"
    out = _graph(kind).gfql(query, engine="pandas", language="cypher", params=params)._nodes
    rows = [(int(s), pd.Timestamp(d)) for s, d in zip(out["s"], out["d"])]
    assert rows == [(src, pd.Timestamp(DAYS[src - 1])) for src in sources]


@pytest.mark.parametrize("kind", ["date32", "date64", "polars"])
@pytest.mark.parametrize("expr,params", [("date('2024-01-05')", None), ("$d", {"d": DAY})])
def test_date_equality_multi_hop(kind, expr, params):
    query = f"MATCH ()-[r]->()-[s]->() WHERE r.date = {expr} RETURN count(*) AS n"
    assert _count(kind, query, params) == 1


@pytest.mark.parametrize("kind", ["date32", "date64"])
def test_arrow_date_column_to_column_equality(kind):
    g = _graph(kind)
    g = g.edges(g._edges.assign(due=g._edges["date"].iloc[1]), "src", "dst")
    out = g.gfql(
        "MATCH ()-[r]->() WHERE r.date = r.due RETURN count(*) AS n",
        engine="pandas", language="cypher",
    )._nodes
    assert out["n"].tolist() == [1]


@pytest.mark.parametrize("op,sources", [("=", [1, 2]), ("<>", [3])])
@pytest.mark.parametrize("engine", ["pandas", "cudf"])
def test_date_parameter_compares_timestamps_by_calendar_day(engine, op, sources):
    _require_engine(engine)
    edges = pd.DataFrame({
        "src": [1, 2, 3], "dst": [2, 3, 1],
        "ts": pd.to_datetime(["2024-01-05 00:00:00", "2024-01-05 10:00:00", "2024-01-06 00:00:00"]),
    })
    g = graphistry.nodes(pd.DataFrame({"id": [1, 2, 3]}), "id").edges(edges, "src", "dst")
    out = g.gfql(
        f"MATCH ()-[r]->() WHERE r.ts {op} $d RETURN r.src AS s, r.ts AS ts ORDER BY s",
        engine=engine, language="cypher", params={"d": DAY},
    )._nodes
    out = _pandas(out)
    assert out["s"].tolist() == sources
    assert out["ts"].tolist() == [edges["ts"].iloc[src - 1] for src in sources]


@pytest.mark.parametrize("query", [
    "MATCH ()-[r]->() WHERE r.date = $d RETURN r.src AS s",
    "MATCH (n {d: $d}) RETURN n.id AS i",
])
def test_date_parameter_equality_serializes(query):
    wire = json.dumps(cypher_to_gfql(query, params={"d": DAY}).to_json())
    assert '"type": "EQ"' in wire and '"type": "date"' in wire


@pytest.mark.parametrize("engine,kind", [(e, k) for e, k in ENGINE_KINDS if k != "polars-lazy"])
@pytest.mark.parametrize("query", [
    "MATCH (n) WHERE n.d = $d RETURN n.id AS i ORDER BY i",
    "MATCH (n {d: $d}) RETURN n.id AS i ORDER BY i",
])
def test_date_parameter_node_equality(engine, kind, query):
    _require_engine(engine)
    edges = _graph(kind)._edges
    nodes = pd.DataFrame({"id": [1, 2, 3, 4], "d": edges["date"]})
    if kind == "polars":
        nodes = pl.DataFrame({"id": [1, 2, 3, 4], "d": DAYS})
    elif engine != "pandas":
        nodes, edges = _frame(nodes, engine), _frame(edges, engine)
    g = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    out = g.gfql(query, engine=engine, language="cypher", params={"d": DAY})._nodes
    assert _pandas(out)["i"].tolist() == [2]


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("values,param,expected", [
    (DAYS, DAY, [2]),
    (DAYS, datetime(2024, 1, 5), [2]),
    ([time(1), time(2), time(3), None], time(2), [2]),
    ([time(1), time(2, 0, 0, 5), time(3), None], time(2, 0, 0, 5), [2]),
    ([1, 2, 3, None], DAY, []),
    ([1, 2, 3, None], datetime(2024, 1, 5), []),
    (["a", "b", "c", None], time(2), []),
    ([None, None, None, None], DAY, []),
])
def test_temporal_parameter_equality_polars_engine(lazy, values, param, expected):
    nodes = pl.DataFrame({"id": [1, 2, 3, 4]})
    edges = pl.DataFrame({"src": [1, 2, 3, 4], "dst": [2, 3, 4, 1], "v": values})
    if lazy:
        nodes, edges = nodes.lazy(), edges.lazy()
    g = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    out = g.gfql(
        "MATCH ()-[r]->() WHERE r.v = $p RETURN r.src AS s",
        engine="polars", language="cypher", params={"p": param},
    )._nodes
    assert out["s"].to_list() == expected


@pytest.mark.parametrize("pattern", ["MATCH ()-[r]->() WHERE r.ts = $p", "MATCH ()-[r {ts: $p}]->()"])
def test_timestamp_equality_rejects_submicrosecond_truncation(pattern):
    midnight = pd.Timestamp("2024-01-05")
    later = midnight + pd.Timedelta(1, unit="ns")
    edges = pd.DataFrame({"src": [1, 2], "dst": [2, 3], "ts": [midnight, later]})
    g = graphistry.nodes(pd.DataFrame({"id": [1, 2, 3]}), "id").edges(edges, "src", "dst")
    query = pattern + " RETURN r.src AS s"
    assert g.gfql(query, params={"p": midnight})._nodes["s"].tolist() == [1]
    with pytest.raises(ValueError, match="microsecond precision"):
        g.gfql(query, params={"p": later})
