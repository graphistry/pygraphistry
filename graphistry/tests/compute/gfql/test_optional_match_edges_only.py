"""OPTIONAL MATCH on a graph bound with edges only must equal the same graph with its node table, row for row."""
import pandas as pd
import pytest

import graphistry
from graphistry.compute.ComputeMixin import ComputeMixin

LINKS = {
    "path": [(1, 3), (3, 5)],
    "self loop and parallel": [(1, 1), (1, 3), (1, 3), (3, 5)],
    "one edge": [(1, 3)],
}
ONE = "MATCH (a) OPTIONAL MATCH (a)-[]->(b) RETURN a.id AS a, b.id AS b"
TWO = "MATCH (a) OPTIONAL MATCH (a)-[]->(b) OPTIONAL MATCH (b)-[]->(c) RETURN a.id AS a, b.id AS b, c.id AS c"


def frames(engine, links):
    edges = pd.DataFrame({"s": [s for s, _ in links], "d": [d for _, d in links]}, dtype="int64")
    if engine == "polars":
        pl = pytest.importorskip("polars")
        return pl.from_pandas(edges)
    return edges


def rows(frame):
    raw = frame.astype(object).itertuples(index=False) if isinstance(frame, pd.DataFrame) else frame.iter_rows()
    return [tuple(None if v is None or pd.isna(v) else int(v) for v in row) for row in raw]


def expected(links, two):
    ids = sorted({i for link in links for i in link})
    out = []
    for a in ids:
        for b in [d for s, d in links if s == a] or [None]:
            if not two:
                out.append((a, b))
                continue
            for c in [d for s, d in links if b is not None and s == b] or [None]:
                out.append((a, b, c))
    return sorted(out, key=repr)


@pytest.mark.parametrize("policy", [None, "off"])
@pytest.mark.parametrize("name", list(LINKS))
@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_edges_only_matches_the_bound_node_table(engine, name, policy):
    links = LINKS[name]
    g = graphistry.edges(frames(engine, links), "s", "d")
    bound = g.materialize_nodes()
    kwargs = {} if policy is None else {"index_policy": policy}
    for query, two in ((ONE, False), (TWO, True)):
        if name == "self loop and parallel" and two:
            want = None  # relationship uniqueness across arms: compare with the bound graph only
        else:
            want = expected(links, two)
        got = rows(g.gfql(query, engine=engine, **kwargs)._nodes)
        assert got == rows(bound.gfql(query, engine=engine, **kwargs)._nodes), "same rows, same order"
        if want is not None:
            assert sorted(got, key=repr) == want


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_bound_node_table_keeps_its_orphan(engine):
    nodes = pd.DataFrame({"key": [1, 3, 9]})
    if engine == "polars":
        nodes = pytest.importorskip("polars").from_pandas(nodes)
    g = graphistry.nodes(nodes, "key").edges(frames(engine, [(1, 3)]), "s", "d")
    got = rows(g.gfql("MATCH (a) OPTIONAL MATCH (a)-[]->(b) RETURN a.key AS a, b.key AS b", engine=engine)._nodes)
    assert sorted(got, key=repr) == sorted([(1, 3), (3, None), (9, None)], key=repr)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_edges_only_empty_edge_table(engine):
    g = graphistry.edges(frames(engine, []), "s", "d")
    assert rows(g.gfql(ONE, engine=engine)._nodes) == []


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_edges_only_builds_the_node_table_at_most_once(monkeypatch, engine):
    real, built = ComputeMixin.materialize_nodes, []

    def spy(self, *args, **kwargs):
        if self._nodes is None:
            built.append(1)
        return real(self, *args, **kwargs)

    g = graphistry.edges(frames(engine, [(1, 3), (3, 5)]), "s", "d")
    monkeypatch.setattr(ComputeMixin, "materialize_nodes", spy)
    g.gfql(TWO, engine=engine)
    assert len(built) == (0 if engine == "polars" else 1), built  # Polars derives the ids itself, with no pandas copy
