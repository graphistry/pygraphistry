"""Bound identities after collapse, independent of cluster key parsing."""

import pandas as pd
import pytest

import graphistry as gr


def _check_bindings(out):
    assert (out._node, out._source, out._destination) == ("node_final", "src_final", "dst_final")
    ids = dict(zip(out._nodes["id"], out._nodes[out._node]))
    assert out._edges[out._source].tolist() == out._edges["s"].map(ids).tolist()
    assert out._edges[out._destination].tolist() == out._edges["d"].map(ids).tolist()
    return ids


@pytest.mark.parametrize("indexed", [False, True])
@pytest.mark.parametrize("unwrap", [False, True])
@pytest.mark.parametrize("literal", ["a b", "~a~ ~b~", "plain", "50% off"])
def test_cluster_and_literal(literal, unwrap, indexed):
    g = gr.nodes(pd.DataFrame({"id": ["a", "b", literal], "k": ["yes", "yes", "no"]}), "id").edges(
        pd.DataFrame({"s": ["a", literal], "d": ["b", literal]}), "s", "d"
    )
    if indexed:
        g = g.gfql_index_edges()
    out = g.collapse(node="a", attribute="yes", column="k", unwrap=unwrap)
    ids = _check_bindings(out)
    assert ids["a"] == ids["b"] != ids[literal] == literal
    label = "a b" if unwrap else "~a~ ~b~"
    if literal != label:
        assert ids["a"] == label
    again = out.collapse(node=ids["a"], attribute="yes", column="k", unwrap=unwrap)
    second = _check_bindings(again)
    assert second["a"] == second["b"] != second[literal] == literal


@pytest.mark.parametrize("unwrap", [False, True])
def test_distinct_partitions(unwrap):
    # Both wrapped keys render as "a b β" on develop. Separate paths avoid repeated traversal pairs.
    ids = ["r", "p", "q", "b β", "a", "a β", "b"]
    g = gr.nodes(pd.DataFrame({"id": ids, "k": ["no"] * 3 + ["yes"] * 4}), "id").edges(
        pd.DataFrame({"s": ["r", "r", "p", "q", "b β", "a β"], "d": ["p", "q", "b β", "a β", "a", "b"]}),
        "s", "d",
    )
    out = g.collapse(node="r", attribute="yes", column="k", unwrap=unwrap)
    for result in (out, out.collapse(node="r", attribute="yes", column="k", unwrap=unwrap)):
        bound = _check_bindings(result)
        assert bound["b β"] == bound["a"] != bound["a β"] == bound["b"]
        assert len(set(bound.values())) == 5


def test_reserved_fallback_and_percent():
    ids = ["a%", "b", "a% b", "__cluster_1", "__cluster_2"]
    g = gr.nodes(pd.DataFrame({"id": ids, "k": [1, 1, 0, 0, 0]}), "id").edges(
        pd.DataFrame({"s": ["a%", "b"], "d": ["b", "a% b"]}), "s", "d"
    )
    out = g.collapse(node="a%", attribute=1, column="k", unwrap=True)
    bound = _check_bindings(out)
    assert bound["a%"] == bound["b"]
    assert bound["a%"] not in ids[2:]
    assert all(bound[x] == x for x in ids[2:])
