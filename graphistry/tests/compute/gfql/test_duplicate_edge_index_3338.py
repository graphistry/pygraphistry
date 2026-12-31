"""Regression tests for pandas GFQL queries on edge frames with repeated index labels (#3338)."""

import pandas as pd
import pytest

import graphistry
from graphistry import e_forward, e_reverse, e_undirected, ge, n


def _sorted_records(df, columns):
    if hasattr(df, "to_pandas"):
        df = df.to_pandas()
    if len(df) == 0:
        return []
    return df[list(columns)].sort_values(list(columns)).to_dict(orient="records")


@pytest.mark.parametrize("fast_path", ["0", "1"])
def test_cypher_graph_match_duplicate_edge_index_no_unrelated_edges(monkeypatch, fast_path):
    monkeypatch.setenv("GRAPHISTRY_HOP_FAST_PATH", fast_path)
    nodes = pd.DataFrame({"id": ["A", "B", "C", "D"], "degree": [2, 1, 1, 1]})
    edges = pd.DataFrame(
        {"src": ["A", "C"], "dst": ["B", "D"], "payload": [10, 11]},
        index=pd.Index([7, 7], name="row_key"),
    )
    query = "GRAPH { MATCH (n)-[e]-(m) WHERE n.degree >= 2 }"

    g = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    result = g.gfql(query, engine="pandas")

    assert result._edge is None
    assert not any(str(col).startswith("__gfql_edge_index_") for col in result._edges.columns)
    assert sorted(result._nodes["id"].tolist()) == ["A", "B"]
    assert len(result._nodes) == 2
    assert _sorted_records(result._edges, ("src", "dst", "payload")) == [
        {"src": "A", "dst": "B", "payload": 10},
    ]
    assert len(result._edges) == 1
    assert edges.index.tolist() == [7, 7]
    assert edges.index.name == "row_key"
    assert g._edges.index.tolist() == [7, 7]
    assert g._edges.index.name == "row_key"


@pytest.mark.parametrize("fast_path", ["0", "1"])
@pytest.mark.parametrize("direction", ["forward", "reverse", "undirected"])
def test_hop_duplicate_edge_index_all_directions(monkeypatch, fast_path, direction):
    monkeypatch.setenv("GRAPHISTRY_HOP_FAST_PATH", fast_path)
    nodes = pd.DataFrame({"id": ["A", "B", "C", "D"], "degree": [2, 1, 1, 1]})
    if direction == "reverse":
        edges = pd.DataFrame(
            {"src": ["B", "D"], "dst": ["A", "C"], "payload": [10, 11]},
            index=[7, 7],
        )
        expected_edge = {"src": "B", "dst": "A", "payload": 10}
    else:
        edges = pd.DataFrame(
            {"src": ["A", "C"], "dst": ["B", "D"], "payload": [10, 11]},
            index=[7, 7],
        )
        expected_edge = {"src": "A", "dst": "B", "payload": 10}

    g = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    seeds = nodes[nodes["degree"] >= 2]
    result = g.hop(nodes=seeds, hops=1, direction=direction, engine="pandas")

    assert result._edge is None
    assert sorted(result._nodes["id"].tolist()) == ["A", "B"]
    assert _sorted_records(result._edges, ("src", "dst", "payload")) == [expected_edge]
    assert edges.index.tolist() == [7, 7]
    assert g._edges.index.tolist() == [7, 7]


@pytest.mark.parametrize("fast_path", ["0", "1"])
def test_hop_labeled_and_multihop_duplicate_edge_index(monkeypatch, fast_path):
    monkeypatch.setenv("GRAPHISTRY_HOP_FAST_PATH", fast_path)
    nodes = pd.DataFrame({"id": ["A", "B", "C", "D", "E", "F"]})
    edges = pd.DataFrame(
        {
            "src": ["A", "B", "D", "E"],
            "dst": ["B", "C", "E", "F"],
            "payload": [10, 20, 30, 40],
        },
        index=[7, 7, 7, 7],
    )
    g = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")

    hop_labeled = g.hop(
        nodes=nodes[nodes["id"] == "A"],
        hops=2,
        direction="forward",
        label_edge_hops="hop_num",
        engine="pandas",
    )
    assert sorted(hop_labeled._nodes["id"].tolist()) == ["A", "B", "C"]
    assert _sorted_records(hop_labeled._edges, ("src", "dst", "payload", "hop_num")) == [
        {"src": "A", "dst": "B", "payload": 10, "hop_num": 1},
        {"src": "B", "dst": "C", "payload": 20, "hop_num": 2},
    ]

    chain_2hop = g.gfql([n({"id": "A"}), e_forward(hops=2), n()], engine="pandas")
    assert sorted(chain_2hop._nodes["id"].tolist()) == ["A", "B", "C"]
    assert _sorted_records(chain_2hop._edges, ("src", "dst", "payload")) == [
        {"src": "A", "dst": "B", "payload": 10},
        {"src": "B", "dst": "C", "payload": 20},
    ]

    graph_2hop = g.gfql(
        "GRAPH { MATCH (a)-[e1]-(b)-[e2]-(c) WHERE a.id = 'A' }",
        engine="pandas",
    )
    assert sorted(graph_2hop._nodes["id"].tolist()) == ["A", "B", "C"]
    assert _sorted_records(graph_2hop._edges, ("src", "dst", "payload")) == [
        {"src": "A", "dst": "B", "payload": 10},
        {"src": "B", "dst": "C", "payload": 20},
    ]


@pytest.mark.parametrize("fast_path", ["0", "1"])
def test_explicit_edge_id_binding_preserved_with_nondefault_and_duplicate_index(monkeypatch, fast_path):
    monkeypatch.setenv("GRAPHISTRY_HOP_FAST_PATH", fast_path)
    nodes = pd.DataFrame({"id": ["A", "B", "C", "D"], "degree": [2, 1, 1, 1]})
    for idx in (pd.Index([7, 7], name="dup_idx"), pd.Index([100, 200], name="custom_idx")):
        edges = pd.DataFrame(
            {"src": ["A", "C"], "dst": ["B", "D"], "payload": [10, 11]},
            index=idx,
        )
        g = graphistry.nodes(nodes, "id").edges(edges, "src", "dst", edge="payload")
        result = g.gfql("GRAPH { MATCH (n)-[e]-(m) WHERE n.degree >= 2 }", engine="pandas")

        assert result._edge == "payload"
        assert sorted(result._nodes["id"].tolist()) == ["A", "B"]
        assert _sorted_records(result._edges, ("src", "dst", "payload")) == [
            {"src": "A", "dst": "B", "payload": 10},
        ]
        assert edges.index.equals(idx)
        assert g._edges.index.equals(idx)


@pytest.mark.parametrize("fast_path", ["0", "1"])
def test_parallel_edges_distinct_payloads_with_duplicate_index(monkeypatch, fast_path):
    monkeypatch.setenv("GRAPHISTRY_HOP_FAST_PATH", fast_path)
    nodes = pd.DataFrame({"id": ["A", "B", "C", "D"], "degree": [2, 1, 1, 1]})
    edges = pd.DataFrame(
        {
            "src": ["A", "A", "C"],
            "dst": ["B", "B", "D"],
            "payload": [10, 11, 12],
            "tag": ["keep", "drop", "keep"],
        },
        index=[7, 7, 7],
    )
    g = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")

    filtered_cypher = g.gfql(
        "GRAPH { MATCH (n)-[e]-(m) WHERE n.id = 'A' AND e.tag = 'keep' }",
        engine="pandas",
    )
    assert sorted(filtered_cypher._nodes["id"].tolist()) == ["A", "B"]
    assert _sorted_records(filtered_cypher._edges, ("src", "dst", "payload", "tag")) == [
        {"src": "A", "dst": "B", "payload": 10, "tag": "keep"},
    ]

    filtered_chain = g.gfql(
        [n({"id": "A"}), e_undirected({"tag": "keep"}), n()],
        engine="pandas",
    )
    assert sorted(filtered_chain._nodes["id"].tolist()) == ["A", "B"]
    assert _sorted_records(filtered_chain._edges, ("src", "dst", "payload", "tag")) == [
        {"src": "A", "dst": "B", "payload": 10, "tag": "keep"},
    ]

    both_parallel = g.gfql(
        "GRAPH { MATCH (n)-[e]-(m) WHERE n.degree >= 2 }",
        engine="pandas",
    )
    assert sorted(both_parallel._nodes["id"].tolist()) == ["A", "B"]
    assert _sorted_records(both_parallel._edges, ("src", "dst", "payload")) == [
        {"src": "A", "dst": "B", "payload": 10},
        {"src": "A", "dst": "B", "payload": 11},
    ]
    assert len(both_parallel._edges) == 2


@pytest.mark.parametrize("fast_path", ["0", "1"])
def test_reverse_undirected_and_unmatched_endpoints_with_duplicate_index(monkeypatch, fast_path):
    monkeypatch.setenv("GRAPHISTRY_HOP_FAST_PATH", fast_path)
    nodes = pd.DataFrame({"id": ["A", "B", "C", "D"], "degree": [2, 1, 1, 1]})
    edges = pd.DataFrame(
        {
            "src": ["B", "D", "X"],
            "dst": ["A", "C", "A"],
            "payload": [10, 11, 12],
        },
        index=[7, 7, 7],
    )
    g = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")

    rev_cypher = g.gfql("GRAPH { MATCH (n)<-[e]-(m) WHERE n.degree >= 2 }", engine="pandas")
    assert sorted(rev_cypher._nodes["id"].tolist()) == ["A", "B"]
    assert _sorted_records(rev_cypher._edges, ("src", "dst", "payload")) == [
        {"src": "B", "dst": "A", "payload": 10},
    ]

    rev_chain = g.gfql([n({"degree": ge(2)}), e_reverse(), n()], engine="pandas")
    assert sorted(rev_chain._nodes["id"].tolist()) == ["A", "B"]
    assert _sorted_records(rev_chain._edges, ("src", "dst", "payload")) == [
        {"src": "B", "dst": "A", "payload": 10},
    ]

    undir_cypher = g.gfql("GRAPH { MATCH (n)-[e]-(m) WHERE n.degree >= 2 }", engine="pandas")
    assert sorted(undir_cypher._nodes["id"].tolist()) == ["A", "B"]
    assert _sorted_records(undir_cypher._edges, ("src", "dst", "payload")) == [
        {"src": "B", "dst": "A", "payload": 10},
    ]

    no_match = g.gfql("GRAPH { MATCH (n)-[e]-(m) WHERE n.degree >= 99 }", engine="pandas")
    assert len(no_match._nodes) == 0
    assert len(no_match._edges) == 0


@pytest.mark.parametrize("fast_path", ["0", "1"])
def test_same_path_where_duplicate_edge_index_no_row_duplication(monkeypatch, fast_path):
    monkeypatch.setenv("GRAPHISTRY_HOP_FAST_PATH", fast_path)
    nodes = pd.DataFrame({"id": ["A", "B", "C", "D"], "degree": [2, 1, 1, 1]})
    edges = pd.DataFrame(
        {"src": ["A", "C"], "dst": ["B", "D"], "payload": [10, 11]},
        index=[7, 7],
    )
    g = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")

    res = g.gfql("GRAPH { MATCH (n)-[e]-(m) WHERE n.degree > m.degree }", engine="pandas")
    assert sorted(res._nodes["id"].tolist()) == ["A", "B"]
    assert _sorted_records(res._edges, ("src", "dst", "payload")) == [
        {"src": "A", "dst": "B", "payload": 10},
    ]
    assert len(res._edges) == 1


@pytest.mark.parametrize(
    "edge_index",
    [
        pd.Index(["dup", "dup"], name="str_idx"),
        pd.Index([float("nan"), float("nan")]),
        pd.MultiIndex.from_tuples([(7, "x"), (7, "x")], names=["a", "b"]),
    ],
)
def test_tricky_duplicate_index_types_and_int64_precision(edge_index):
    big_keep = 2**53 + 1
    big_drop = 2**53 + 2
    nodes = pd.DataFrame({"id": ["A", "B", "C", "D"], "degree": [2, 1, 1, 1]})
    edges = pd.DataFrame(
        {"src": ["A", "C"], "dst": ["B", "D"], "payload": [big_keep, big_drop]},
        index=edge_index,
    )
    g = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")

    res = g.gfql("GRAPH { MATCH (n)-[e]-(m) WHERE n.degree >= 2 }", engine="pandas")
    assert sorted(res._nodes["id"].tolist()) == ["A", "B"]
    assert res._edges["payload"].tolist() == [big_keep]
    assert res._edges["payload"].dtype == edges["payload"].dtype
    assert edges.index.equals(edge_index)
    assert g._edges.index.equals(edge_index)


@pytest.mark.parametrize("policy", ["off", "use", "force"])
def test_resident_index_duplicate_edge_index(policy):
    nodes = pd.DataFrame({"id": ["A", "B", "C", "D"], "degree": [2, 1, 1, 1]})
    edges = pd.DataFrame(
        {"src": ["A", "C"], "dst": ["B", "D"], "payload": [10, 11]},
        index=[7, 7],
    )
    g = graphistry.nodes(nodes, "id").edges(edges, "src", "dst").gfql_index_all(engine="pandas")

    res = g.gfql("GRAPH { MATCH (n)-[e]-(m) WHERE n.degree >= 2 }", engine="pandas", index_policy=policy)
    assert sorted(res._nodes["id"].tolist()) == ["A", "B"]
    assert _sorted_records(res._edges, ("src", "dst", "payload")) == [
        {"src": "A", "dst": "B", "payload": 10},
    ]


def test_empty_edges_with_custom_index():
    nodes = pd.DataFrame({"id": ["A", "B"], "degree": [2, 1]})
    edges = pd.DataFrame(
        {"src": pd.Series([], dtype="object"), "dst": pd.Series([], dtype="object"), "payload": pd.Series([], dtype="int64")},
        index=pd.Index([], name="empty_idx"),
    )
    g = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    res = g.gfql("GRAPH { MATCH (n)-[e]-(m) WHERE n.degree >= 2 }", engine="pandas")
    assert len(res._edges) == 0
    assert len(res._nodes) == 0


def test_polars_parity_for_duplicate_edge_index():
    pytest.importorskip("polars")
    nodes = pd.DataFrame({"id": ["A", "B", "C", "D"], "degree": [2, 1, 1, 1]})
    edges = pd.DataFrame(
        {"src": ["A", "C"], "dst": ["B", "D"], "payload": [10, 11]},
        index=[7, 7],
    )
    query = "GRAPH { MATCH (n)-[e]-(m) WHERE n.degree >= 2 }"
    g = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")

    res_pd = g.gfql(query, engine="pandas")
    res_pl = g.gfql(query, engine="polars")

    assert _sorted_records(res_pd._nodes, ("id", "degree")) == _sorted_records(res_pl._nodes, ("id", "degree"))
    assert _sorted_records(res_pd._edges, ("src", "dst", "payload")) == _sorted_records(res_pl._edges, ("src", "dst", "payload"))
