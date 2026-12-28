"""engine='polars' one-hop grouped aggregates over Categorical columns: the String answers, from the lazy plan."""
from typing import Any, List

import numpy as np
import pytest

import graphistry
from graphistry.compute import gfql_fast_paths
from graphistry.compute.gfql.lazy import ExecutionTarget, target_mode

pl = pytest.importorskip("polars")
N_NODES, N_EDGES = 400, 3000
QUERIES = {
    "seeded count by destination type": "MATCH (a {id: 0})-[]->(b) RETURN b.node_type AS t, count(*) AS c ORDER BY c DESC, t LIMIT 10",
    "count by destination type": "MATCH (a)-[]->(b) RETURN b.node_type AS t, count(*) AS c ORDER BY c DESC, t",
    "count by edge type": "MATCH (a)-[e]->(b) RETURN e.edge_type AS t, count(*) AS c ORDER BY c DESC, t",
    "min and max of a destination type": "MATCH (a)-[]->(b) RETURN a.id AS k, min(b.node_type) AS lo, max(b.node_type) AS hi ORDER BY k LIMIT 20",
    "count of a source type per destination type": "MATCH (a)-[]->(b) RETURN b.node_type AS t, count(a.node_type) AS c ORDER BY t",
}


def graph(kind: Any) -> Any:
    rng = np.random.default_rng(0)
    nodes = pl.DataFrame({"id": np.arange(N_NODES), "node_type": pl.Series(rng.choice(["user", "post", "feed"], N_NODES), dtype=pl.String).cast(kind)})
    src = rng.integers(0, N_NODES, N_EDGES)
    src[:30] = 0
    edges = pl.DataFrame({"src": src, "dst": rng.integers(0, N_NODES, N_EDGES),
                          "edge_type": pl.Series(rng.choice(["LIKES", "FOLLOWS"], N_EDGES), dtype=pl.String).cast(kind)})
    return graphistry.nodes(nodes, "id").edges(edges, "src", "dst")


def table(result: Any) -> Any:
    return result._nodes.schema, result._nodes.rows()


KINDS = [pl.Categorical, pl.Enum(["user", "post", "feed", "LIKES", "FOLLOWS"])]


@pytest.mark.parametrize("kind", KINDS, ids=["categorical", "enum"])
@pytest.mark.parametrize("query", list(QUERIES))
def test_categorical_columns_give_the_string_answer(kind: Any, query: str) -> None:
    schema, rows = table(graph(kind).gfql(QUERIES[query], engine="polars"))
    text_schema, text_rows = table(graph(pl.String).gfql(QUERIES[query], engine="polars"))
    assert rows == text_rows and schema.names() == text_schema.names()
    if query != "count by edge type":  # another route serves it and has always returned the column's own type
        assert schema == text_schema


@pytest.mark.parametrize("kind", KINDS, ids=["categorical", "enum"])
@pytest.mark.parametrize("query", list(QUERIES))
def test_categorical_columns_never_build_a_set_of_every_node(monkeypatch: Any, kind: Any, query: str) -> None:
    g = graph(kind)
    g.gfql(QUERIES[query], engine="polars")
    whole: List[str] = []
    join, unique = pl.DataFrame.join, pl.DataFrame.unique

    def counted_join(self: Any, other: Any, *args: Any, **kwargs: Any) -> Any:
        if other.height == N_NODES:
            whole.append("join against %d rows" % other.height)
        return join(self, other, *args, **kwargs)

    def counted_unique(self: Any, *args: Any, **kwargs: Any) -> Any:
        if self.height == N_NODES:
            whole.append("unique over %d rows" % self.height)
        return unique(self, *args, **kwargs)

    monkeypatch.setattr(pl.DataFrame, "join", counted_join)
    monkeypatch.setattr(pl.DataFrame, "unique", counted_unique)
    g.gfql(QUERIES[query], engine="polars")
    assert whole == []


@pytest.mark.parametrize("kind", KINDS, ids=["categorical", "enum"])
@pytest.mark.parametrize("query", [name for name in QUERIES if name != "count by edge type"])
def test_categorical_node_columns_are_served_by_the_lazy_lane(monkeypatch: Any, kind: Any, query: str) -> None:
    answers: List[bool] = []
    fused = gfql_fast_paths._single_hop_grouped_aggregate_fused_polars

    def counted(*args: Any, **kwargs: Any) -> Any:
        out = fused(*args, **kwargs)
        answers.append(out is not None)
        return out

    monkeypatch.setattr(gfql_fast_paths, "_single_hop_grouped_aggregate_fused_polars", counted)
    graph(kind).gfql(QUERIES[query], engine="polars")
    assert answers == [True]


def id_graph(kind: Any) -> Any:
    ids = pl.Series("id", [str(i) for i in range(N_NODES)], dtype=pl.String)
    rng = np.random.default_rng(1)
    src, dst = (pl.Series(name, [str(v) for v in rng.integers(0, 40, N_EDGES)], dtype=pl.String) for name in ("src", "dst"))
    return graphistry.nodes(pl.DataFrame([ids.cast(kind)]), "id").edges(pl.DataFrame([src.cast(kind), dst.cast(kind)]), "src", "dst")


@pytest.mark.parametrize("column", ["src", "dst"])
def test_categorical_endpoint_keys_stay_in_the_lazy_plan(monkeypatch: Any, column: str) -> None:
    query = "MATCH (a)-[e]->(b) RETURN e.%s AS k, count(*) AS c ORDER BY c DESC, k LIMIT 10" % column
    pl.enable_string_cache()
    try:
        expected = table(id_graph(pl.String).gfql(query, engine="polars"))
        answers: List[bool] = []
        fused = gfql_fast_paths._single_hop_grouped_aggregate_fused_polars

        def counted(*args: Any, **kwargs: Any) -> Any:
            out = fused(*args, **kwargs)
            answers.append(out is not None)
            return out

        monkeypatch.setattr(gfql_fast_paths, "_single_hop_grouped_aggregate_fused_polars", counted)
        assert table(id_graph(pl.Categorical).gfql(query, engine="polars")) == expected
        assert answers == [True]
    finally:
        pl.disable_string_cache()


@pytest.mark.parametrize("kind", KINDS, ids=["categorical", "enum"])
def test_the_gpu_target_leaves_categorical_columns_to_the_eager_steps(kind: Any) -> None:
    ids = pl.DataFrame({"id": [0, 1]})
    typed = pl.DataFrame({"id": [0, 1], "node_type": pl.Series(["user", "post"], dtype=pl.String).cast(kind)})
    shape: Any = dict(node_col="id", src_col="src", dst_col="dst", start_alias="a", end_alias="b", needed_by_alias={"a": [], "b": [("t", "node_type")]},
                      group_keys=["t"], agg_specs=[("c", "count", None)], order_keys=[("t", False)], limit_value=None)

    def lane() -> Any:
        return gfql_fast_paths._single_hop_grouped_aggregate_fused_polars(ids, typed, pl.DataFrame({"src": [0], "dst": [1]}), **shape)

    assert lane() is not None
    with target_mode(ExecutionTarget.GPU):
        assert lane() is None
