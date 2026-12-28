"""Supplement: with the default index policy a built index must not change the rows of a mixed int/float OR."""
import pytest

import graphistry
from graphistry.Engine import Engine, df_cons

BIG = 2 ** 53
QUERY = f"MATCH (m)-[r]->(p) WHERE m.id IN [{BIG + 1}, 1.0] OR p.id IN [{BIG + 11}, 101.0] RETURN r.eid AS eid"


@pytest.fixture(params=["pandas", "cudf", "polars", "polars-gpu"])
def engine(request):
    if request.param == "polars-gpu":
        pytest.importorskip("cudf_polars")
    elif request.param != "pandas":
        pytest.importorskip(request.param)
    return request.param


def plain_graph(engine):
    src = [BIG, BIG + 1, 1, 2, 3] + list(range(10_000, 12_000))
    dst = [104, 105, 101, BIG + 12, BIG + 11] + list(range(20_000, 22_000))
    nodes = df_cons(Engine(engine))({"id": src + dst})
    edges = df_cons(Engine(engine))({"s": src, "d": dst, "eid": list(range(len(src)))})
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d").bind(edge="eid")


def eids(g, engine):
    out = g.gfql(QUERY, engine=engine)._nodes["eid"]
    return sorted(out.to_arrow().to_pylist() if engine == "cudf" else out.to_list())


def test_default_policy_without_index(engine):
    assert eids(plain_graph(engine), engine) == [1, 2, 4]


def test_default_policy_with_index_returns_the_same_rows(engine):
    assert eids(plain_graph(engine).gfql_index_all(engine=engine), engine) == [1, 2, 4]


@pytest.mark.route_engaged("cross-alias-or", "indexed-kernel", "cypher-fast")
def test_default_policy_with_index_is_served_by_the_route(engine):
    g = plain_graph(engine).gfql_index_all(engine=engine)
    report = g.gfql_explain(QUERY, engine=engine)
    assert any(step.get("seam") == "cross_alias_or" and step.get("served") for step in report["steps"])
