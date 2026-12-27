import os
from typing import List, Optional

import graphistry, pandas as pd, pytest
from graphistry.layout.modularity_weighted.modularity_weighted import (
    _gpu_endpoint_communities, _uint64_endpoint_communities
)
from graphistry.Plottable import Plottable
from graphistry.tests.common import NoAuthTestCase
from graphistry.tests.gpu_lanes import requires_cudf


try:
    import igraph
    has_igraph = True
except:
    has_igraph = False


test_cugraph = "TEST_CUGRAPH" in os.environ and os.environ["TEST_CUGRAPH"] == "1"


chain = [
    {'s': 'a', 'd': 'b'},
    {'s': 'b', 'd': 'c'},
    {'s': 'c', 'd': 'd'},
    {'s': 'd', 'd': 'e'}
]


engines = ['pandas', 'polars', 'lazy', pytest.param('cudf', marks=requires_cudf)]


def _graph(edges: pd.DataFrame, nodes: pd.DataFrame, engine: str) -> Plottable:
    if engine == 'cudf':
        import cudf
        edges, nodes = cudf.from_pandas(edges), cudf.from_pandas(nodes)
    elif engine in ('polars', 'lazy'):
        pl = pytest.importorskip('polars')
        edges, nodes = pl.from_pandas(edges), pl.from_pandas(nodes)
        if engine == 'lazy':
            edges, nodes = edges.lazy(), nodes.lazy()
    return graphistry.edges(edges, 's', 'd').nodes(nodes, 'id')


@pytest.mark.parametrize('engine', engines)
@pytest.mark.parametrize('source,destination,ids,error', [
    ('z', 'a', ['a', 'b'], 'source.*z'),
    ('a', 'z', ['a', 'b'], 'destination.*z'),
    ('a', 'b', ['a', 'b', 'a'], 'unique node IDs'),
    ('a', 'b', ['a', 'b', None], 'unique node IDs'),
])
def test_rejects_ambiguous_or_missing_nodes(
    engine: str, source: str, destination: str, ids: List[Optional[str]], error: str
) -> None:
    edges = pd.DataFrame({'s': ['a', 'b', source], 'd': ['b', 'a', destination]})
    nodes = pd.DataFrame({'id': ids, 'comm': range(len(ids))})
    with pytest.raises(ValueError, match=error):
        _graph(edges, nodes, engine).modularity_weighted_layout(community_col='comm')


@pytest.mark.parametrize('engine', engines)
def test_preserves_edge_ids_and_order(engine: str) -> None:
    edges = pd.DataFrame({
        's': [1, 2, 1], 'd': [2, 2, 2], 'id': [2**53 + 1, 10, 11], 'comm': [5, 6, 7],
        'weight': [0, 0, 0]
    }, index=[4, 1, 4])
    nodes = pd.DataFrame({'id': pd.Series([2, 1], dtype='int32'), 'comm': [0, 1]})
    expected = edges.assign(weight=[0.5, 3.0, 0.5], same_community=[False, True, False])
    g = _graph(edges, nodes, engine).bind(edge='id')
    out = g.modularity_weighted_layout(
        community_col='comm', same_community_weight=3.0, cross_community_weight=0.5
    )
    assert out._edge == 'id' and out._edge_weight == 'weight'
    if engine in ('polars', 'lazy'):
        expected = expected.reset_index(drop=True)
    actual = out._edges if engine == 'pandas' else out._edges.to_pandas()
    pd.testing.assert_frame_equal(actual, expected)


@pytest.mark.parametrize('source,destination,edge', [
    ('weight', 'd', 'eid'), ('s', 'same_community', 'eid'), ('s', 'd', 'weight'),
])
def test_protects_edge_bindings(source: str, destination: str, edge: str) -> None:
    edges = pd.DataFrame({source: [1], destination: [2], edge: [10]})
    nodes = pd.DataFrame({'id': [1, 2], 'comm': [0, 1]})
    g = graphistry.edges(edges, source, destination, edge).nodes(nodes, 'id')
    with pytest.raises(ValueError, match='overwrite'):
        g.modularity_weighted_layout(community_col='comm')


@pytest.mark.parametrize('engine', engines)
@pytest.mark.parametrize('side', ['s', 'd'])
@pytest.mark.parametrize('node_dtype,edge_dtype,node,missing', [
    ('uint64', 'int64', 2**53, 2**53 + 1),
    ('int64', 'uint64', 2**53, 2**53 + 1),
    ('float64', 'int64', 2**53, 2**53 + 1),
    ('int64', 'float64', 2**53 + 1, 2**53),
    ('uint64', 'int64', 2**63, 2**63 - 1),
    ('int64', 'uint64', 2**63 - 1, 2**63),
    ('uint64', 'int64', 2**64 - 1, -1),
    ('int64', 'uint64', -(2**63), 2**63),
    ('uint64', 'float64', 2**64 - 1, 2**64),
])
def test_exact_mixed_numeric_endpoints(
    engine: str, side: str, node_dtype: str, edge_dtype: str, node: int, missing: int
) -> None:
    nodes = pd.DataFrame({'id': pd.Series([node, 1, 2**52], dtype=node_dtype), 'comm': [0, 1, 0]})
    other = 'd' if side == 's' else 's'
    edges = pd.DataFrame({
        side: pd.Series([2**52, 1, 2**52], dtype=edge_dtype),
        other: pd.Series([1, 1, node], dtype=node_dtype),
        'eid': [19, 2, 8],
    })
    graph = _graph(edges, nodes, engine).bind(edge='eid')
    out = graph.modularity_weighted_layout(community_col='comm')
    actual = out._edges if engine == 'pandas' else out._edges.to_pandas()
    expected = edges.assign(weight=[0.3, 2.0, 2.0], same_community=[False, True, True])
    pd.testing.assert_frame_equal(actual, expected)
    edges[side] = pd.Series([missing, 1, missing], dtype=edge_dtype)
    with pytest.raises(ValueError, match='source' if side == 's' else 'destination'):
        _graph(edges, nodes, engine).modularity_weighted_layout(community_col='comm')


@pytest.mark.parametrize('engine', engines)
@pytest.mark.parametrize('node_dtype,edge_dtype,low,high', [
    ('uint64', 'int64', 2**53 + 1, 2**53 + 2),
    ('int64', 'uint64', 2**63 - 2, 2**63 - 1),
    ('uint64', 'uint64', 2**64 - 2, 2**64 - 1),
    ('int64', 'float64', -(2**63), 2**53 + 2),
    ('float64', 'int64', 2**53, 2**53 + 2),
])
def test_exact_numeric_weights(
    engine: str, node_dtype: str, edge_dtype: str, low: int, high: int
) -> None:
    nodes = pd.DataFrame({'id': pd.Series([high, low, 1], dtype=node_dtype), 'comm': [4, 7, 4]})
    edges = pd.DataFrame({
        's': pd.Series([low, high, 1, low], dtype=edge_dtype),
        'd': pd.Series([high, 1, low, low], dtype=edge_dtype),
        'eid': [2**53 + 3, 8, 2**53 + 2, 5],
    })
    expected = edges.assign(weight=[0.3, 2.0, 0.3, 2.0], same_community=[False, True, False, True])
    out = _graph(edges, nodes, engine).bind(edge='eid').modularity_weighted_layout(community_col='comm')
    assert (out._node, out._source, out._destination, out._edge, out._edge_weight) == (
        'id', 's', 'd', 'eid', 'weight'
    )
    actual = out._edges if engine == 'pandas' else out._edges.to_pandas()
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)


def test_join_lookup_restores_physical_order() -> None:
    # Exercise the join contract on CPU, including an out-of-order join result.
    from unittest.mock import patch
    from graphistry.layout.modularity_weighted import modularity_weighted

    endpoints = pd.Series([9, 2, 2], index=[4, 1, 4])
    lookup = pd.DataFrame({'node': [2, 9], 'community': [7, 3]})
    joined = pd.DataFrame({'index': [2, 0, 1], 'node': [2, 9, 2], 'community': [7, 3, 7]})
    with patch.object(modularity_weighted, 'safe_merge', return_value=joined):
        actual = _gpu_endpoint_communities(endpoints, lookup, 'source')
    pd.testing.assert_series_equal(actual, pd.Series([3, 7, 7], index=[4, 1, 4], name='community'))
    with pytest.raises(ValueError, match='destination.*9'):
        _gpu_endpoint_communities(endpoints, lookup.iloc[:1], 'destination')
    with pytest.raises(ValueError, match='ambiguous source'):
        _gpu_endpoint_communities(endpoints, lookup.iloc[[0, 1, 0]], 'source')


@pytest.mark.parametrize('node_dtype,edge_dtype', [('int64', 'uint64'), ('uint64', 'int64')])
def test_uint64_join_keeps_exact_large_keys(node_dtype: str, edge_dtype: str) -> None:
    high = 2**63 - 1
    endpoints = pd.Series([high, 1, high - 1], index=[4, 1, 4], dtype=edge_dtype)
    lookup = pd.DataFrame({'node': pd.Series([1, high - 1, high], dtype=node_dtype), 'community': [7, 3, 5]})
    actual = _uint64_endpoint_communities(endpoints, lookup, 'source')
    pd.testing.assert_series_equal(actual, pd.Series([5, 7, 3], index=[4, 1, 4], name='community'))
    with pytest.raises(ValueError, match='destination'):
        _uint64_endpoint_communities(endpoints, lookup.iloc[:2], 'destination')


@requires_cudf
@pytest.mark.parametrize('node_dtype,edge_dtype', [('int64', 'uint64'), ('uint64', 'int64')])
def test_cudf_nonnegative_mixed_ids_stay_on_device(
    monkeypatch: pytest.MonkeyPatch, node_dtype: str, edge_dtype: str
) -> None:
    import cudf

    def no_host_copy(self: 'cudf.Series', *args: object, **kwargs: object) -> None:
        raise AssertionError('endpoint lookup copied a device column to host')

    high = 2**62
    nodes = pd.DataFrame({'id': pd.Series([high, 1, 2], dtype=node_dtype), 'comm': [0, 1, 0]})
    edges = pd.DataFrame({
        's': pd.Series([high, 1, 2], dtype=edge_dtype), 'd': pd.Series([2, 2, 1], dtype=edge_dtype), 'eid': [9, 8, 7],
    })
    graph = _graph(edges, nodes, 'cudf').bind(edge='eid')
    monkeypatch.setattr(cudf.Series, 'to_arrow', no_host_copy)
    out = graph.modularity_weighted_layout(community_col='comm')
    monkeypatch.undo()
    expected = edges.assign(weight=[2.0, 0.3, 0.3], same_community=[True, False, False])
    pd.testing.assert_frame_equal(out._edges.to_pandas(), expected)


def test_large_integer_endpoint_does_not_match_rounded_node() -> None:
    edges = pd.DataFrame({'s': [2**53 + 1], 'd': [2**53]})
    nodes = pd.DataFrame({'id': [float(2**53)], 'comm': [0]})
    with pytest.raises(ValueError, match='source.*9007199254740993'):
        _graph(edges, nodes, 'pandas').modularity_weighted_layout(community_col='comm')


@pytest.mark.skipif(not has_igraph, reason="Requires igraph")
class Test_from_igraph(NoAuthTestCase):

    def test_minimal_edges(self):

        g = graphistry.edges(pd.DataFrame(chain), 's', 'd')
        g2 = g.modularity_weighted_layout()

        assert 'community_multilevel' in g2._nodes
        assert 'weight' in g2._edges
        assert len(g2._edges.dropna()) == len(chain)


@pytest.mark.skipif(not test_cugraph, reason="Requires cugraph")
class Test_from_cudf(NoAuthTestCase):


    def test_minimal_edges(self):

        import cudf
        g = graphistry.edges(cudf.DataFrame(chain), 's', 'd')
        g2 = g.modularity_weighted_layout()

        assert 'louvain' in g2._nodes
        assert 'weight' in g2._edges
        assert len(g2._edges.dropna()) == len(chain)
