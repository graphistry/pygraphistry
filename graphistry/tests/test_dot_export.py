import pandas as pd

import graphistry
from graphistry.dot_export import to_dot, to_mermaid


def _small_graph():
    nodes = pd.DataFrame({'id': ['a', 'b', 'c'], 'name': ['A', 'B', 'C']})
    edges = pd.DataFrame({'s': ['a', 'b'], 'd': ['b', 'c']})
    return graphistry.nodes(nodes, 'id').edges(edges, 's', 'd')


def test_dot_small_graph():
    out = to_dot(_small_graph())
    assert out.startswith('digraph G {')
    assert '  "a" [label="a"];' in out
    assert '  "a" -> "b";' in out
    assert '  "b" -> "c";' in out


def test_mermaid_small_graph():
    out = to_mermaid(_small_graph())
    assert out.startswith('flowchart LR')
    assert '  n0["a"]' in out
    assert '  n0 --> n1' in out
    assert '  n1 --> n2' in out


def test_max_nodes_drops_dangling_edges():
    nodes = pd.DataFrame({'id': ['a', 'b', 'c', 'd'], 'name': ['A', 'B', 'C', 'D']})
    edges = pd.DataFrame({'s': ['a', 'b', 'c'], 'd': ['b', 'c', 'd']})
    g = graphistry.nodes(nodes, 'id').edges(edges, 's', 'd')

    dot = to_dot(g, max_nodes=2)
    assert '"d"' not in dot
    assert '  "a" -> "b";' in dot
    assert '  "b" -> "c";' not in dot

    mermaid = to_mermaid(g, max_nodes=2)
    assert 'n0 --> n1' in mermaid
    assert 'n1 --> n2' not in mermaid


def test_empty_graph():
    g = graphistry.nodes(pd.DataFrame({'id': []}), 'id').edges(
        pd.DataFrame({'s': [], 'd': []}), 's', 'd'
    )
    assert to_dot(g) == 'digraph G {\n}\n'
    assert to_mermaid(g) == 'flowchart LR\n'


def test_quotes_are_escaped():
    nodes = pd.DataFrame({'id': ['a"b'], 'name': ['x']})
    edges = pd.DataFrame({'s': ['a"b'], 'd': ['a"b']})
    g = graphistry.nodes(nodes, 'id').edges(edges, 's', 'd')

    dot = to_dot(g)
    assert '"a\\"b" [label="a\\"b"];' in dot
    assert '"a\\"b" -> "a\\"b";' in dot

    mermaid = to_mermaid(g)
    assert 'n0["a\\"b"]' in mermaid
