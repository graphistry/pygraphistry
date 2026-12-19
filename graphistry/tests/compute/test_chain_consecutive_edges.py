import pandas as pd
import pytest

import graphistry
from graphistry import n, e_forward, e_reverse


def _path_graph():
    edges = pd.DataFrame({'s': [1, 2], 'd': [2, 3], 'eid': [10, 11]})
    nodes = pd.DataFrame({'id': [1, 2, 3]})
    return graphistry.edges(edges, 's', 'd').nodes(nodes, 'id')


def test_consecutive_forward_steps_keep_all_edges():
    out = _path_graph().gfql([n({'id': 1}), e_forward(), e_forward()])
    assert sorted(out._edges['eid']) == [10, 11]
    assert sorted(out._nodes['id']) == [1, 2, 3]


def test_consecutive_reverse_steps_keep_all_edges():
    out = _path_graph().gfql([n({'id': 3}), e_reverse(), e_reverse()])
    assert sorted(out._edges['eid']) == [10, 11]


def test_consecutive_named_steps_label_all_edges():
    out = _path_graph().gfql([
        n({'id': 1}), e_forward(name='a'), e_forward(name='b')
    ])
    edges = out._edges.set_index('eid')
    assert bool(edges.loc[10, 'a']) and not bool(edges.loc[10, 'b'])
    assert bool(edges.loc[11, 'b']) and not bool(edges.loc[11, 'a'])

