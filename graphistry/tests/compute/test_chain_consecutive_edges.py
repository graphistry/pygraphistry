import itertools

import pandas as pd
import pytest

import graphistry
from graphistry import n, e_forward, e_reverse, e_undirected

try:
    import polars as pl
except ImportError:  # pragma: no cover
    pl = None

_EDGE_STEPS = {'f': e_forward, 'r': e_reverse, 'u': e_undirected}

# path, path with branch/dead end, cycle, mixed with self loop and parallel edge
_GRAPHS = {
    'path': [(1, 2), (2, 3)],
    'dead_end': [(1, 2), (2, 3), (2, 4), (5, 1)],
    'cycle': [(1, 2), (2, 3), (3, 1)],
    'mixed': [(1, 2), (2, 2), (2, 3), (2, 3), (4, 1), (3, 5)],
}


def _build(edge_list, engine):
    nodes = sorted({v for e in edge_list for v in e})
    edges_df = pd.DataFrame({
        's': [s for s, _ in edge_list],
        'd': [d for _, d in edge_list],
        'eid': list(range(10, 10 + len(edge_list))),
    })
    nodes_df = pd.DataFrame({'id': nodes})
    if engine == 'polars':
        edges_df, nodes_df = pl.from_pandas(edges_df), pl.from_pandas(nodes_df)
    return graphistry.edges(edges_df, 's', 'd').nodes(nodes_df, 'id')


def _oracle(edge_list, dirs, start):
    """Enumerate complete walks; return (edge ids, node ids, per-step edge ids)."""
    eids = list(range(10, 10 + len(edge_list)))
    nodes = sorted({v for e in edge_list for v in e})
    starts = nodes if start is None else [start]
    step_eids = [set() for _ in dirs]
    walk_nodes = set()

    def moves(v, d):
        for eid, (s, t) in zip(eids, edge_list):
            if d in ('f', 'u') and s == v:
                yield eid, t
            if d in ('r', 'u') and t == v:
                yield eid, s

    def walk(v, i, used, path):
        if i == len(dirs):
            for k, eid in enumerate(used):
                step_eids[k].add(eid)
            walk_nodes.update(path)
            return
        for eid, nxt in moves(v, dirs[i]):
            walk(nxt, i + 1, used + [eid], path + [nxt])

    for s in starts:
        walk(s, 0, [], [s])
    return set().union(*step_eids), walk_nodes, step_eids


def _run(g, dirs, start, engine, named):
    ops = [n({'id': start}) if start is not None else n()]
    for i, d in enumerate(dirs):
        ops.append(_EDGE_STEPS[d](name=f'step{i}') if named else _EDGE_STEPS[d]())
    out = g.gfql(ops, engine=engine)
    edges, nodes = out._edges, out._nodes
    if engine == 'polars':
        edges, nodes = edges.to_pandas(), nodes.to_pandas()
    return edges, nodes


_ENGINES = ['pandas'] + (['polars'] if pl is not None else [])
_CASES = [
    (gname, ''.join(dirs), start)
    for gname in _GRAPHS
    for k in (2, 3)
    for dirs in itertools.product('fru', repeat=k)
    for start in (None, 1)
]


@pytest.mark.parametrize('engine', _ENGINES)
@pytest.mark.parametrize('gname,dirs,start', _CASES)
def test_consecutive_edge_steps_match_oracle(engine, gname, dirs, start):
    edge_list = _GRAPHS[gname]
    exp_edges, exp_nodes, exp_steps = _oracle(edge_list, dirs, start)
    g = _build(edge_list, engine)

    edges, nodes = _run(g, dirs, start, engine, named=False)
    assert set(edges['eid']) == exp_edges
    assert set(nodes['id']) == exp_nodes

    edges, nodes = _run(g, dirs, start, engine, named=True)
    assert set(edges['eid']) == exp_edges
    assert set(nodes['id']) == exp_nodes
    for i, expected in enumerate(exp_steps):
        col = f'step{i}'
        got = set(edges.loc[edges[col].astype(bool), 'eid']) if col in edges else set()
        assert got == expected, f'{col}: {got} != {expected}'


@pytest.mark.parametrize('engine', _ENGINES)
def test_consecutive_forward_steps_keep_all_edges(engine):
    g = _build(_GRAPHS['path'], engine)
    edges, nodes = _run(g, 'ff', 1, engine, named=False)
    assert sorted(edges['eid']) == [10, 11]
    assert sorted(nodes['id']) == [1, 2, 3]


@pytest.mark.parametrize('engine', _ENGINES)
def test_consecutive_reverse_steps_keep_all_edges(engine):
    g = _build(_GRAPHS['path'], engine)
    edges, _ = _run(g, 'rr', 3, engine, named=False)
    assert sorted(edges['eid']) == [10, 11]
