"""Verify the materialized edge schema and the public result independently."""
import pytest

import graphistry
from graphistry.compute.gfql import lazy

pl = pytest.importorskip("polars")

HOOKS = ("preload", "postload", "prechain", "postchain", "precall", "postcall")
QUERY = "MATCH (a {id:0})-[:X]->()-[:X*]->(d) RETURN d.id AS v ORDER BY v"


@pytest.fixture
def observed_graph(tmp_path, monkeypatch):
    edges = pl.DataFrame({
        "s": [0, 0, 1], "d": [1, 1, 2], "type": ["X"] * 3,
        "w": [5, 6, 7], "unused": ["a", "b", "c"], "other": [1.0, 2.0, 3.0],
    })
    path = tmp_path / "edges.parquet"
    edges.write_parquet(path)
    nodes = pl.DataFrame({"id": [0, 1, 2]}).lazy()
    graph = graphistry.nodes(nodes, "id").edges(pl.scan_parquet(path), "s", "d")
    scans = []
    collect = lazy.collect

    def observe(*args, **kwargs):
        frame = collect(*args, **kwargs)
        if kwargs.get("site") == lazy.CpuCollectSite.CHAIN and "s" in frame.columns:
            scans.append(frame.columns)
        return frame

    monkeypatch.setattr(lazy, "collect", observe)
    return graph, edges, scans


@pytest.mark.parametrize("query, columns, expected", [
    (QUERY, ["s", "d", "type"], [(2,), (2,)]),
    ("MATCH (a {id:0})-[r:X]->()-[:X*]->(d) RETURN r.w AS x ORDER BY x",
     ["s", "d", "type", "w"], [(5,), (6,)]),
    ("MATCH (a {id:0})-[r:X]->()-[:X*]->(d) RETURN r.w + 1 AS x ORDER BY x",
     None, [(6,), (7,)]),
])
def test_binding_columns(observed_graph, query, columns, expected):
    graph, edges, scans = observed_graph
    result = graph.gfql(query, engine="polars")
    assert result._nodes.rows() == expected
    assert scans == [columns or edges.columns]
    assert graph._edges.collect_schema() == edges.schema
    schema = dict(edges.schema)
    if "[r:" in query:
        schema["r"] = pl.Boolean
    assert result._edges.height == 0
    assert list(result._edges.schema.items()) == list(schema.items())


@pytest.mark.parametrize("hooks", [(hook,) for hook in HOOKS] + [HOOKS])
def test_policy_keeps_input_columns(observed_graph, hooks):
    graph, edges, scans = observed_graph
    seen = set()
    schemas = []

    def handler(hook):
        def record(context):
            seen.add(hook)
            if hook != "preload":
                frame = context["plottable"]._edges
                schemas.append(frame.collect_schema().names())
        return record

    policy = {hook: handler(hook) for hook in hooks}
    result = graph.gfql(QUERY, engine="polars", policy=policy)
    assert result._nodes.rows() == [(2,), (2,)]
    assert scans == [edges.columns]
    assert seen == set(hooks)
    if hooks != ("preload",):
        assert schemas and all(cols == edges.columns for cols in schemas)


@pytest.mark.parametrize("name", ["__gfql_shadow_restore__extra", "__gfql_edge_index__", "*", "^e.*$"])
def test_special_names_keep_canonical_schema(observed_graph, name):
    graph, edges, scans = observed_graph
    source = edges.rename({"unused": name})
    bound = graph.edges(source.lazy(), "s", "d")
    if name == "__gfql_edge_index__":
        with pytest.raises(pl.exceptions.DuplicateError):
            bound.gfql(QUERY, engine="polars")
    else:
        result = bound.gfql(QUERY, engine="polars")
        assert result._nodes.rows() == [(2,), (2,)]
        expected = [col for col in source.columns if not col.startswith("__gfql_shadow_restore__")]
        assert result._edges.columns == expected
    assert scans == [source.columns]


@pytest.mark.parametrize("name", ["__from__", "__to__", "__current__"])
def test_named_binding_preserves_walk_column_handling(observed_graph, name):
    from graphistry.compute.exceptions import GFQLTypeError

    graph, edges, scans = observed_graph
    source = edges.rename({"unused": name})
    bound = graph.edges(source.lazy(), "s", "d")
    query = "MATCH (a {id:0})-[r:X]->()-[:X*]->(d) RETURN r.w AS x ORDER BY x"
    if name == "__current__":
        result = bound.gfql(query, engine="polars")
        assert result._nodes.rows() == [(5,), (6,)]
        assert result._edges.columns == [*source.columns, "r"]
    else:
        with pytest.raises(GFQLTypeError, match=name):
            bound.gfql(query, engine="polars")
    assert scans == [source.columns]
