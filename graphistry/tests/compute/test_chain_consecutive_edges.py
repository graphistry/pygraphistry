"""Single-hop chains checked against a brute-force walk enumerator.

The invariant: the output nodes, the output edges and every per-step label describe
exactly the complete walks of the chain, whether intermediate nodes are explicit or omitted.
The expected values come from ``_walks``, never from another engine.
"""
import importlib.util
import itertools
import random

import pandas as pd
import pytest

import graphistry
from graphistry import n, e_forward, e_reverse, e_undirected

try:
    import polars as pl
except ImportError:  # pragma: no cover
    pl = None

_EDGE_STEPS = {'f': e_forward, 'r': e_reverse, 'u': e_undirected}
_ENGINES = ['pandas', 'polars', 'cudf', 'polars-gpu']


def _require_engine(engine):
    if engine in ('polars', 'polars-gpu') and pl is None:
        pytest.skip('polars is not installed')
    if engine in ('cudf', 'polars-gpu'):
        pytest.importorskip('cudf', reason=f'{engine} lane requires a GPU box (--gpus all)')
    if engine == 'polars-gpu' and importlib.util.find_spec('cudf_polars') is None:
        pytest.skip('polars-gpu lane requires cudf_polars (RAPIDS 26.02+ image)')


def _frame(pdf, engine):
    if engine in ('polars', 'polars-gpu'):
        return pl.from_pandas(pdf)
    if engine == 'cudf':
        import cudf
        return cudf.from_pandas(pdf)
    return pdf


def _to_pandas(df):
    if isinstance(df, pd.DataFrame):
        return df
    return df.to_pandas()


def _build(edge_list, engine, nodes=None):
    nodes = sorted({v for e in edge_list for v in e}) if nodes is None else nodes
    edges_df = pd.DataFrame({
        's': [s for s, _ in edge_list],
        'd': [d for _, d in edge_list],
        'eid': list(range(10, 10 + len(edge_list))),
    })
    nodes_df = pd.DataFrame({'id': nodes})
    return graphistry.edges(_frame(edges_df, engine), 's', 'd', edge='eid').nodes(_frame(nodes_df, engine), 'id')


# An op spec is ('n', node_id_or_None) or ('e', {'dir': 'f'|'r'|'u', optional 'src', 'dst', 'eid'}).

def _walks(edge_list, specs, nodes=None):
    """Enumerate complete walks; return (edge ids, node ids, {step index: ids on that step})."""
    eids = list(range(10, 10 + len(edge_list)))
    nodes = sorted({v for e in edge_list for v in e}) if nodes is None else nodes
    labels = {i: set() for i in range(len(specs))}
    out_edges, out_nodes = set(), set()

    def moves(v, spec):
        for eid, (s, t) in zip(eids, edge_list):
            if spec.get('eid', eid) != eid:
                continue
            targets = ([t] if spec['dir'] in 'fu' and s == v else []) + ([s] if spec['dir'] in 'ru' and t == v else [])
            for nxt in targets:
                if spec.get('src', v) == v and spec.get('dst', nxt) == nxt:
                    yield eid, nxt

    def walk(i, v, trace):
        if i == len(specs):
            for step, kind, x in trace:
                if step is not None:
                    labels[step].add(x)
                (out_edges if kind == 'e' else out_nodes).add(x)
            return
        kind, spec = specs[i]
        if kind == 'n':
            if spec is None or spec == v:
                walk(i + 1, v, trace + [(i, 'n', v)])
            return
        for eid, nxt in moves(v, spec):
            walk(i + 1, nxt, trace + [(i, 'e', eid), (None, 'n', nxt)])

    for v in nodes:
        walk(0, v, [(None, 'n', v)])
    return out_edges, out_nodes, labels


def _ops(specs, named):
    ops = []
    for i, (kind, spec) in enumerate(specs):
        kw = {'name': f'step{i}'} if named else {}
        if kind == 'n':
            ops.append(n({'id': spec}, **kw) if spec is not None else n(**kw))
            continue
        if 'src' in spec:
            kw['source_node_match'] = {'id': spec['src']}
        if 'dst' in spec:
            kw['destination_node_match'] = {'id': spec['dst']}
        if 'eid' in spec:
            kw['edge_match'] = {'eid': spec['eid']}
        ops.append(_EDGE_STEPS[spec['dir']](**kw))
    return ops


def _run(g, specs, engine, named):
    out = g.gfql(_ops(specs, named), engine=engine)
    edges, nodes = _to_pandas(out._edges), _to_pandas(out._nodes)
    labels = {}
    for i, (kind, _) in enumerate(specs):
        df, key, col = (edges, 'eid', f'step{i}') if kind == 'e' else (nodes, 'id', f'step{i}')
        if named:
            labels[i] = set(df.loc[df[col].fillna(False).astype(bool), key]) if col in df else set()
    return set(edges['eid']), set(nodes['id']), labels


def _assert_matches_walks(edge_list, specs, engine, nodes=None):
    exp_edges, exp_nodes, exp_labels = _walks(edge_list, specs, nodes)
    g = _build(edge_list, engine, nodes)
    for named in (False, True):
        edges, got_nodes, labels = _run(g, specs, engine, named)
        assert edges == exp_edges, f'named={named} edges {sorted(edges)} != {sorted(exp_edges)} for {specs}'
        assert got_nodes == exp_nodes, f'named={named} nodes {sorted(got_nodes)} != {sorted(exp_nodes)} for {specs}'
        for i, got in labels.items():
            assert got == exp_labels[i], f'step{i} {sorted(got)} != {sorted(exp_labels[i])} for {specs}'


def _e(d, **kw):
    return ('e', dict(dir=d, **kw))


# path, path with branch/dead end, cycle, mixed with self loop and parallel edge
_GRAPHS = {
    'path': [(1, 2), (2, 3)],
    'dead_end': [(1, 2), (2, 3), (2, 4), (5, 1)],
    'cycle': [(1, 2), (2, 3), (3, 1)],
    'mixed': [(1, 2), (2, 2), (2, 3), (2, 3), (4, 1), (3, 5)],
}
_DIRECTION_CASES = [
    (gname, ''.join(dirs), start)
    for gname in _GRAPHS
    for k in (2, 3)
    for dirs in itertools.product('fru', repeat=k)
    for start in (None, 1)
]


@pytest.mark.parametrize('engine', _ENGINES)
@pytest.mark.parametrize('gname,dirs,start', _DIRECTION_CASES)
def test_consecutive_edge_steps_match_walks(engine, gname, dirs, start):
    _require_engine(engine)
    _assert_matches_walks(_GRAPHS[gname], [('n', start)] + [_e(d) for d in dirs], engine)


@pytest.mark.parametrize('engine', _ENGINES)
def test_consecutive_forward_steps_keep_all_edges(engine):
    _require_engine(engine)
    edges, nodes, _ = _run(_build(_GRAPHS['path'], engine), [('n', 1), _e('f'), _e('f')], engine, named=False)
    assert sorted(edges) == [10, 11]
    assert sorted(nodes) == [1, 2, 3]


@pytest.mark.parametrize('engine', _ENGINES)
def test_consecutive_reverse_steps_keep_all_edges(engine):
    _require_engine(engine)
    edges, _, _ = _run(_build(_GRAPHS['path'], engine), [('n', 3), _e('r'), _e('r')], engine, named=False)
    assert sorted(edges) == [10, 11]


# Minimized regressions. Edge ids start at 10, in list order.

# An undirected step fed both endpoints of its surviving edges back to the step before it,
# so that step also kept edges into the far endpoint, from which no walk completes.
_UNDIRECTED_FAR_ENDPOINT = {
    'filtered_undirected_after_two_forward': (
        [('A', 'B'), ('A', 'C'), ('X', 'D'), ('D', 'A'), ('X', 'E'), ('E', 'C')],
        [('n', 'X'), _e('f'), _e('f'), _e('u', src='A'), _e('u', eid=10), ('n', None)],
        {10, 12, 13},
    ),
    'filtered_undirected_after_one_forward': (
        [('A', 'B'), ('A', 'C'), ('X', 'A'), ('X', 'C')],
        [('n', 'X'), _e('f'), _e('u', src='A'), _e('u', eid=10), ('n', None)],
        {10, 12},
    ),
    'undirected_into_filtered_node_explicit_middle': (
        [('X', 'A'), ('X', 'B'), ('A', 'B')],
        [('n', 'X'), _e('f'), ('n', None), _e('u'), ('n', 'B')],
        {10, 12},
    ),
    'undirected_into_filtered_node_omitted_middle': (
        [('X', 'A'), ('X', 'B'), ('A', 'B')],
        [('n', 'X'), _e('f'), _e('u'), ('n', 'B')],
        {10, 12},
    ),
}


@pytest.mark.parametrize('engine', _ENGINES)
@pytest.mark.parametrize('case', list(_UNDIRECTED_FAR_ENDPOINT))
def test_undirected_step_threads_only_the_entry_endpoint(engine, case):
    _require_engine(engine)
    edge_list, specs, expected_edges = _UNDIRECTED_FAR_ENDPOINT[case]
    assert _walks(edge_list, specs)[0] == expected_edges
    _assert_matches_walks(edge_list, specs, engine)


@pytest.mark.parametrize('engine', _ENGINES)
def test_undirected_source_match_holds_in_walked_orientation(engine):
    # A->C only enters the undirected step from C, so X->A cannot precede it.
    _require_engine(engine)
    edge_list = [('X', 'A'), ('X', 'C'), ('A', 'C'), ('C', 'C')]
    specs = [('n', 'X'), _e('f'), _e('u', src='C'), ('n', None)]
    assert _walks(edge_list, specs)[0] == {11, 12, 13}
    _assert_matches_walks(edge_list, specs, engine)


@pytest.mark.parametrize('engine', _ENGINES)
def test_single_undirected_hop_source_alias_is_walk_origin(engine):
    # D->C walked from C: only C can bind the first alias.
    _require_engine(engine)
    edge_list = [('D', 'C')]
    specs = [('n', None), _e('u', src='C'), ('n', None)]
    assert _walks(edge_list, specs)[2][0] == {'C'}
    _assert_matches_walks(edge_list, specs, engine)


# Seeded differential check: random small multigraphs (self-loops, parallel edges,
# dead ends) and random chains of up to four single-hop steps, with node filters,
# endpoint matches and edge matches at random positions, explicit or omitted middle nodes.

_SIZES = [(3, 4, 3), (4, 6, 4), (6, 12, 4)]  # (nodes, edges before parallels, max edge steps)
_SEEDS = range(60)
_CASES_PER_SEED = 4


def _random_case(rng, n_nodes, n_edges, max_steps):
    nodes = [chr(ord('A') + i) for i in range(n_nodes)]
    edge_list = []
    for _ in range(n_edges):
        s = rng.choice(nodes)
        edge_list.append((s, s if rng.random() < 0.1 else rng.choice(nodes)))
        if rng.random() < 0.1:
            edge_list.append(edge_list[-1])
    specs = []
    if rng.random() < 0.8:
        specs.append(('n', rng.choice(nodes) if rng.random() < 0.7 else None))
    k = rng.randint(1, max_steps)
    for i in range(k):
        spec = {'dir': rng.choice('fru')}
        r = rng.random()
        if r < 0.25:
            spec['src'] = rng.choice(nodes)
        elif r < 0.45:
            spec['dst'] = rng.choice(nodes)
        elif r < 0.6:
            spec['eid'] = rng.randrange(10, 10 + len(edge_list))
        specs.append(('e', spec))
        if i < k - 1 and rng.random() < 0.3:
            specs.append(('n', rng.choice(nodes) if rng.random() < 0.4 else None))
    if rng.random() < 0.6:
        specs.append(('n', rng.choice(nodes) if rng.random() < 0.3 else None))
    return nodes, edge_list, specs


@pytest.mark.parametrize('engine', _ENGINES)
@pytest.mark.parametrize('seed', _SEEDS)
def test_random_chains_match_walks(engine, seed):
    _require_engine(engine)
    rng = random.Random(seed)
    for i in range(_CASES_PER_SEED):
        nodes, edge_list, specs = _random_case(rng, *_SIZES[i % len(_SIZES)])
        _assert_matches_walks(edge_list, specs, engine, nodes)
