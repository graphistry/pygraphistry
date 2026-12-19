from functools import lru_cache
from collections import Counter
import logging, os, sys
import numpy as np
import graphistry, pandas as pd, pytest
import pyarrow as pa
from graphistry.tests.common import NoAuthTestCase
from graphistry.constants import SRC, DST, NODE
from graphistry.plugins.cugraph import (
    SRC_CUGRAPH, DST_CUGRAPH, NODE_CUGRAPH,
    _restore_graph_edge_attrs, _restore_graph_return_edge_attrs,
    _preserve_graph_edge_orientation,
    from_cugraph, to_cugraph,
    compute_cugraph, layout_cugraph,
    compute_algs,
    node_compute_algs_to_attr,  # edge_compute_algs_to_attr, graph_compute_algs_to_attr
    layout_algs,
)


logger = logging.getLogger()
logger.setLevel(logging.DEBUG)


def _assert_arrow_safe_range_index(restored: pd.DataFrame) -> None:
    assert isinstance(restored.index, pd.RangeIndex)
    assert list(restored.index) == list(range(len(restored)))
    assert pa.Table.from_pandas(restored).column_names == list(restored.columns)


test_cugraph = "TEST_CUGRAPH" in os.environ and os.environ["TEST_CUGRAPH"] == "1"


@pytest.fixture(autouse=True)
def _preserve_numpy_module(monkeypatch):
    """Keep pandas' NumPy sentinels stable while tests replace optional modules."""
    monkeypatch.setitem(sys.modules, "numpy", np)


@pytest.fixture(scope="module")
def _dask_cugraph_client():
    """Provide Dask-cuGraph resources for direct pytest and wrapped runs."""
    pytest.importorskip("distributed")
    pytest.importorskip("cugraph.dask.comms")
    from distributed import Client, get_client
    from cugraph.dask.comms import comms

    try:
        client = get_client()
        owns_client = False
    except ValueError:
        client = Client(
            processes=False,
            n_workers=1,
            threads_per_worker=2,
            dashboard_address=None,
        )
        owns_client = True

    owns_comms = not comms.is_initialized()
    try:
        if owns_comms:
            comms.initialize()
        yield client
    finally:
        if owns_comms:
            comms.destroy()
        if owns_client:
            client.close()

####################

@lru_cache(maxsize=1)
def mis_edges():
    # source, target, v
    return pd.read_csv('demos/data/lesmiserables.csv')


edges = [(0, 1), (0, 2), (0, 3), (1, 2), (2, 4)]
names = ["my", "list", "of", "five", "edges"]
edges_df = pd.DataFrame({
    'a': [x for x, y in edges],
    'b': [y for x, y in edges]
})

nodes = [0, 1, 2, 3, 4]
names_v = ["eggs", "spam", "ham", "bacon", "yello"]

edges2_df = pd.DataFrame({
    'a': ['c', 'd', 'a', 'b', 'b'],
    'b': ['d', 'a', 'b', 'c', 'c'],
    'v1': ['cc', 'dd', 'aa', 'bb', 'bb2'],
    'i': [2, 4, 6, 8, 10]
})
nodes2_df = pd.DataFrame({
    'n': ['a', 'c', 'b', 'd'],
    'v': ['aa', 'cc', 'bb', 'dd'],
    'i': [2, 4, 6, 8]
})

edges3_df = pd.DataFrame({
    'a': ['c', 'd', 'a'],
    'b': ['d', 'a', 'b'],
    'v1': ['cc', 'dd', 'aa'],
    'i': [2, 4, 6],
    'f': [2.0, 4.0, 6.0]
})
nodes3_df = pd.DataFrame({
    'n': ['a', 'b', 'c', 'd'],
    't': [0, 1, 0, 1]
})

@pytest.mark.skipif(not test_cugraph, reason="Requires TEST_CUGRAPH=1")
class Test_from_cugraph(NoAuthTestCase):

    def test_minimal_edges(self):
        import cudf, cugraph
        G = cugraph.Graph()
        G.from_pandas_edgelist(edges_df, 'a', 'b')
        g = graphistry.from_cugraph(G, load_nodes=False)
        assert g._nodes is None and g._node is None
        assert g._source is not None and g._destination is not None
        assert g._source == 'a'
        assert g._destination == 'b'
        assert g._edges is not None
        assert isinstance(g._edges, cudf.DataFrame)
        assert len(g._edges) == len(edges)
        assert len(g._edges[g._source].dropna()) == len(edges)
        assert len(g._edges[g._destination].dropna()) == len(edges)
        assert g._edges[g._source].dtype == edges_df['a'].dtype
        assert g._edges[g._destination].dtype == edges_df['b'].dtype

    def test_minimal_attributed_edges(self):
        import cudf, cugraph
        G = cugraph.Graph()
        edges_w = edges_df.assign(w=1)
        G.from_pandas_edgelist(edges_w, 'a', 'b', 'w')
        g = graphistry.from_cugraph(G, load_nodes=False)
        assert g._nodes is None and g._node is None
        assert len(g._edges) == len(edges)
        assert g._source is not None and g._destination is not None
        assert g._source == 'a'
        assert g._destination == 'b'
        assert g._edges is not None
        assert isinstance(g._edges, cudf.DataFrame)
        assert len(g._edges) == len(edges)
        assert len(g._edges[g._source].dropna()) == len(edges)
        assert len(g._edges[g._destination].dropna()) == len(edges)
        assert (g._edges['w'].to_pandas() == edges_w['w']).all()

    def test_merge_existing_edges_pandas(self):

        import cudf, cugraph
        G = cugraph.Graph()
        edges_w = edges_df.assign(name=names, idx=['aa', 'bb', 'cc', 'dd', 'ee'])
        logger.debug('edges_w: %s', edges_w)
        G.from_pandas_edgelist(edges_w, 'a', 'b')

        g = (graphistry
            .nodes(pd.DataFrame({
                'i': nodes,
                'v1': [f'1_{x}' for x in names_v]
            }), 'i')
            .edges(pd.DataFrame({
                's': [x[0] for x in edges],
                'd': [x[1] for x in edges],
                'i': ['aaa','bbb','ccc','ddd','eee']
            }), 's', 'd', 'i')
        )
        g2 = g.from_cugraph(G, load_nodes=False)
        g2 = g2.materialize_nodes()  # TODO: remove this when load_nodes supported
        assert len(g._nodes) == len(g2._nodes)
        assert len(g._edges) == len(g2._edges)
        assert sorted(g2._nodes.columns) == sorted(g._nodes.columns)
        logger.debug('loaded edges: %s', g2._edges)
        assert sorted(g2._edges.columns) == sorted(['s', 'd', 'i'])

    def test_nodes_str_ids(self):
        g = (graphistry
            .nodes(
                pd.DataFrame({
                    'n': ['a', 'b', 'c']
                }), 'n')
            .edges(
                pd.DataFrame({
                    's': ['a', 'b', 'c'],
                    'd': ['b', 'c', 'a']
                }), 's', 'd')
        )
        G = g.to_cugraph()
        g2 = g.from_cugraph(G, load_nodes=False)

        assert len(g2._nodes) == len(g._nodes)
        assert g2._node == g._node
        assert sorted(g2._nodes.columns) == sorted(['n'])

        assert len(g2._edges) == len(g._edges)
        assert g2._source == g._source
        assert g2._destination == g._destination
        assert sorted(g2._edges.columns) == sorted(['s', 'd'])

    def test_edges_named(self):
        g = graphistry.edges(edges2_df, 'a', 'b').nodes(nodes2_df, 'n')
        G = g.to_cugraph()
        g2 = g.from_cugraph(G, load_nodes=False).materialize_nodes()
        assert len(g2._nodes) == len(g._nodes)
        assert len(g2._edges) == len(g._edges)
        g2n = g2._nodes.sort_values(by='n').reset_index(drop=True)
        assert g2n.equals(pd.DataFrame({
            'n': ['a', 'b', 'c', 'd'],
            'v': ['aa', 'bb', 'cc', 'dd'],
            'i': [2, 6, 4, 8]
        }))

    def test_edges_named_without_nodes(self):
        import cudf
        g = graphistry.edges(edges2_df, 'a', 'b')
        G = g.to_cugraph()
        g2 = g.from_cugraph(G)
        assert g2._nodes is None
        g2 = g2.materialize_nodes()
        assert len(g2._nodes) == len(nodes2_df)
        assert len(g2._edges) == len(g._edges)
        g2n = g2._nodes.sort_values(by=g2._node).reset_index(drop=True)
        logger.debug('g2n type :: %s', type(g2n))
        assert g2n.equals(cudf.DataFrame({
            g2._node: ['a', 'b', 'c', 'd'],
        }))

@pytest.mark.skipif(not test_cugraph, reason="Requires TEST_CUGRAPH=1")
class Test_to_cugraph(NoAuthTestCase):

    def test_minimal_edges(self):
        import cudf
        g = (graphistry
            .edges(pd.DataFrame({
                's': [x[0] for x in edges],
                'd': [x[1] for x in edges],
            }), 's', 'd')
        )
        G = g.to_cugraph()
        logger.debug('G: %s', G)
        g2 = graphistry.from_cugraph(G)
        assert g2._edges.shape == g._edges.shape
        assert g2._source == g._source
        assert g2._destination == g._destination
        assert g2._edge is None
        assert g2._nodes is None and g2._node is None
        #logger.debug('g2._nodes: %s', g2._nodes)
        #assert g2._node == NODE_CUGRAPH
        #assert g2._nodes.equals(cudf.DataFrame({
        #    NODE_CUGRAPH: nodes
        #}))

    def test_weighted(self):
        g = (graphistry
            .edges(edges3_df, 'a', 'b')
            .bind(edge_weight='f')
        )
        G = g.to_cugraph()
        assert G.is_weighted()

    def test_minimal_edges_renamed(self):
        import cudf
        g = (graphistry
            .edges(pd.DataFrame({
                's': [x[0] for x in edges],
                'd': [x[1] for x in edges],
            }), 's', 'd')
        )
        G = g.to_cugraph()
        logger.debug('G: %s', G)
        g2 = g.from_cugraph(G)
        assert g2._edges.shape == g._edges.shape
        assert g2._source == 's'
        assert g2._destination == 'd'
        assert g2._edge is None
        logger.debug('g2._edges: %s', g2._edges)
        logger.debug('g._edges gdf: %s', cudf.from_pandas(g._edges))
        assert (
            g2._edges.sort_values(by=['s', 'd']).reset_index(drop=True)
            .equals(cudf.from_pandas(g._edges).sort_values(by=['s', 'd']).reset_index(drop=True))
        )
        assert g2._nodes is None and g2._node is None
        #logger.debug('g2._nodes: %s', g2._nodes)
        #assert g2._nodes.equals(cudf.DataFrame({
        #    NODE: nodes
        #}))
        #assert g2._node == NODE

    def test_minimal_edges_str(self):
        import cudf
        g = (graphistry
            .edges(pd.DataFrame({
                's': [x[0] for x in edges],
                'd': [x[1] for x in edges],
            }).astype(str), 's', 'd')
        )
        G = g.to_cugraph()
        logger.debug('G: %s', G)
        g2 = graphistry.from_cugraph(G)
        assert g2._edges.shape == g._edges.shape
        assert g2._source == g._source
        assert g2._destination == g._destination
        assert g2._edge is None
        assert (
            g2._edges
                .rename(columns={SRC_CUGRAPH: 's', DST_CUGRAPH: 'd'})
                .sort_values(by=['s', 'd']).reset_index(drop=True)
            .equals(cudf.from_pandas(g._edges)
                .sort_values(by=['s', 'd']).reset_index(drop=True))
        )
        assert g._node is None and g._nodes is None
        #logger.debug('g2._nodes: %s', g2._nodes)
        #logger.debug('g2._nodes dtypes: %s', g2._nodes.dtypes)
        #assert g2._nodes.equals(pd.DataFrame({
        #    NODE: pd.Series(nodes).astype(str)
        #}))
        #assert g2._node == NODE

    def test_nodes(self):
        import cudf
        g = (graphistry
            .edges(pd.DataFrame({
                's': [x[0] for x in edges],
                'd': [x[1] for x in edges],
            }), 's', 'd')
            .nodes(pd.DataFrame({
                'n': nodes,
                'names': names_v
            }), 'n')
        )
        G = g.to_cugraph()
        logger.debug('ig: %s', G)
        g2 = graphistry.from_cugraph(G).materialize_nodes()
        assert g2._edges.shape == g._edges.shape
        assert g2._source == g._source
        assert g2._destination == g._destination
        assert g2._edge is None
        assert g2._node == 'id'
        logger.debug('g2._nodes: %s', g2._nodes)
        assert (
            g2._nodes.sort_values(by='id').reset_index(drop=True)
            .equals(cudf.DataFrame({'id': nodes}))
        )

    @pytest.mark.skipif(True, reason="cugraph does not yet support property graphs")
    def test_nodes_renamed(self):
        g = (graphistry
            .edges(pd.DataFrame({
                's': [x[0] for x in edges],
                'd': [x[1] for x in edges],
            }), 's', 'd')
            .nodes(pd.DataFrame({
                'n': nodes,
                'names': names_v
            }), 'n')
        )
        G = g.to_cugraph()
        logger.debug('ig: %s', G)
        g2 = g.from_cugraph(G)
        logger.debug('g2 edges: %s', g2._edges)
        assert g2._edges.shape == g._edges.shape
        assert g2._source == 's'
        assert g2._destination == 'd'
        assert g2._edge is None
        logger.debug('g2._nodes: %s', g2._nodes)
        assert g2._nodes.equals(pd.DataFrame({
            'n': nodes,
            'names': names_v
        }))
        assert g2._node == 'n'

    def test_drop_nodes(self):
        import cudf
        g = (graphistry
            .edges(pd.DataFrame({
                's': [x[0] for x in edges],
                'd': [x[1] for x in edges],
            }), 's', 'd')
            .nodes(pd.DataFrame({
                'n': nodes,
                'names': names_v
            }), 'n')
        )
        G = g.to_cugraph(include_nodes=False)
        logger.debug('G: %s', G)
        g2 = graphistry.from_cugraph(G).materialize_nodes()
        assert g2._edges.shape == g._edges.shape
        assert g2._source == g._source
        assert g2._destination == g._destination
        assert g2._edge is None
        logger.debug('g2._nodes: %s', g2._nodes)
        logger.debug('other: %s', nodes)
        assert (
            g2._nodes.sort_values(by=g2._node).reset_index(drop=True)[g2._node]
            .equals(
                cudf.DataFrame({g2._node: nodes}).sort_values(by=g2._node).reset_index(drop=True)[g2._node]
            )
        )

    def test_nodes_undirected(self):
        g = (graphistry
            .edges(pd.DataFrame({
                's': [x[0] for x in edges],
                'd': [x[1] for x in edges],
            }), 's', 'd')
            .nodes(pd.DataFrame({
                'n': nodes,
                'names': names_v
            }), 'n')
        )
        G = g.to_cugraph(directed=False)
        logger.debug('G: %s', G)
        g2 = g.from_cugraph(G, load_nodes=False)
        assert g2._edges.shape == g._edges.shape
        assert g2._source == g._source
        assert g2._destination == g._destination
        assert g2._edge is None
        logger.debug('g2._nodes: %s', g2._nodes)
        assert g2._nodes.equals(pd.DataFrame({
            'n': nodes,
            'names': names_v
        }))
        assert g2._node == 'n'

    def test_nodes_undirected_str(self):
        g = (graphistry
            .edges(pd.DataFrame({
                's': ['a', 'b', 'c'],
                'd': ['b', 'c', 'a'],
            }), 's', 'd')
            .nodes(pd.DataFrame({
                'n': ['a', 'b', 'c'],
                'names': ['x', 'y', 'z']
            }), 'n')
        )
        G = g.to_cugraph(directed=False)
        logger.debug('G: %s', G)
        #ig.vs['cluster'] = ig.community_infomap().membership
        g2 = g.from_cugraph(G, load_nodes=False)
        assert g2._edges.shape == g._edges.shape
        assert g2._source == g._source
        assert g2._destination == g._destination
        assert g2._edge is None
        logger.debug('g2._nodes: %s', g2._nodes)
        assert g2._nodes.equals(pd.DataFrame({
            'n': ['a', 'b', 'c'],
            'names': ['x', 'y', 'z'],
            #'cluster': [0, 0, 0]
        }))
        assert g2._node == 'n'

    def test_nodes_undirected_str_attributed(self):
        g = (graphistry
            .edges(pd.DataFrame({
                's': ['a', 'b', 'c'],
                'd': ['b', 'c', 'a'],
                'v': ['x', 'y', 'z']
            }), 's', 'd')
            .nodes(pd.DataFrame({
                'n': ['a', 'b', 'c'],
                'names': ['x', 'y', 'z']
            }), 'n')
        )
        G = g.to_cugraph(directed=False)
        logger.debug('G: %s', G)
        #ig.vs['cluster'] = ig.community_infomap().membership
        g2 = g.from_cugraph(G, load_nodes=False)
        assert g2._edges.shape == g._edges.shape
        assert g2._source == g._source
        assert g2._destination == g._destination
        assert g2._edge is None
        logger.debug('g2._nodes: %s', g2._nodes)
        assert g2._nodes.equals(pd.DataFrame({
            'n': ['a', 'b', 'c'],
            'names': ['x', 'y', 'z'],
            #'cluster': [0, 0, 0]
        }))
        assert g2._node == 'n'


@pytest.mark.skipif(not test_cugraph, reason="Requires TEST_CUGRAPH=1")
class Test_curaph_usage(NoAuthTestCase):

    def test_enrich_with_stat(self):
        import cugraph
        g = graphistry.edges(pd.DataFrame({
            's': [x[0] for x in edges],
            'd': [x[1] for x in edges]
        }), 's', 'd')
        G = g.to_cugraph()
        #ig.vs['spinglass'] = ig.community_spinglass(spins=3).membership
        nodes_gdf = cugraph.pagerank(G)
        assert len(nodes_gdf) == len(g.materialize_nodes()._nodes)
        assert 'pagerank' in nodes_gdf
        assert 'vertex' in nodes_gdf
        
    def test_enrich_with_stat_direct(self):
        import cudf, cugraph
        g = (
            graphistry.edges(pd.DataFrame({
                's': [x[0] for x in edges],
                'd': [x[1] for x in edges]
            }), 's', 'd')
            .materialize_nodes()
        )
        pagerank = cugraph.pagerank(g.to_cugraph())['pagerank']
        logger.debug('pagerank: %s', pagerank)
        g2 = g.nodes(cudf.from_pandas(g._nodes).assign(
            #TODO this seems unsafe: no guarantee ._nodes order is ig vertices order?
            pagerank=pagerank
        ))
        logger.debug('g2 nodes: %s', g2._nodes)
        logger.debug('g2 edges: %s', g2._edges)
        assert g2._edges.shape == g2._edges.shape
        assert len(g2._nodes) == len(nodes)
        assert sorted(g2._nodes.columns) == sorted([g2._node, 'pagerank'])


@pytest.mark.skipif(not test_cugraph, reason="Requires TEST_CUGRAPH=1")
class Test_cugraph_compute(NoAuthTestCase):

    def test_connected_components_labels_isolate_as_singleton(self):
        edges = pd.DataFrame({'src': ['a'], 'dst': ['b']})
        nodes_with_edges = pd.DataFrame({'id': ['a', 'b']})
        reference = graphistry.nodes(nodes_with_edges, 'id').edges(edges, 'src', 'dst').compute_cugraph(
            'connected_components', directed=False, out_col='component'
        )
        graph = graphistry.nodes(pd.DataFrame({'id': ['a', 'b', 'z1', 'z2']}), 'id').edges(
            edges, 'src', 'dst'
        )
        result = graph.compute_cugraph('connected_components', directed=False, out_col='component')
        labels = result._nodes.set_index('id')['component']
        reference_labels = reference._nodes.set_index('id')['component']
        assert labels['a'] == labels['b']
        assert labels['z1'] != labels['a'] and labels['z2'] != labels['a']
        assert labels['z1'] != labels['z2']
        assert labels['a'] == reference_labels['a'] and labels['b'] == reference_labels['b']
        assert labels.dtype == reference_labels.dtype

    def test_connected_components_labels_isolates_only(self):
        graph = graphistry.nodes(pd.DataFrame({'id': ['a', 'z']}), 'id').edges(
            pd.DataFrame({'src': pd.Series(dtype='object'), 'dst': pd.Series(dtype='object')}),
            'src', 'dst'
        )
        result = graph.compute_cugraph('connected_components', directed=False)
        labels = result._nodes.set_index('id')['connected_components']
        assert labels['a'] != labels['z']
        assert labels.dtype.kind in 'iu'

    def test_strongly_connected_components_labels_isolate_as_singleton(self):
        graph = graphistry.nodes(pd.DataFrame({'id': ['a', 'b', 'z']}), 'id').edges(
            pd.DataFrame({'src': ['a', 'b'], 'dst': ['b', 'a']}), 'src', 'dst'
        )
        result = graph.compute_cugraph('strongly_connected_components', directed=True)
        labels = result._nodes.set_index('id')['strongly_connected_components']
        assert labels['a'] == labels['b']
        assert labels['z'] != labels['a']
        assert labels.dtype.kind in 'iu'

    def test_connected_components_duplicate_node_ids_share_singleton_label(self):
        graph = graphistry.nodes(pd.DataFrame({'id': ['a', 'b', 'z', 'z']}), 'id').edges(
            pd.DataFrame({'src': ['a'], 'dst': ['b']}), 'src', 'dst'
        )
        result = graph.compute_cugraph('connected_components', directed=False)
        assert len(result._nodes) == 4
        labels = result._nodes.loc[result._nodes.id == 'z', 'connected_components']
        connected = result._nodes.loc[result._nodes.id == 'a', 'connected_components'].iloc[0]
        assert len(labels) == 2
        assert labels.nunique() == 1
        assert labels.iloc[0] != connected
        assert result._nodes['connected_components'].dtype.kind in 'iu'

    def test_connected_components_unsigned_label_overflow_uses_free_label(self):
        import cudf
        import cugraph
        import numpy as np
        from unittest.mock import patch

        maximum = np.iinfo(np.uint64).max

        def connected_components_with_max_label(_graph, **_kwargs):
            return cudf.DataFrame({
                'vertex': cudf.Series(['a', 'b']),
                'labels': cudf.Series([maximum, maximum], dtype='uint64'),
            })

        graph = graphistry.nodes(pd.DataFrame({'id': ['a', 'b', 'z']}), 'id').edges(
            pd.DataFrame({'src': ['a'], 'dst': ['b']}), 'src', 'dst'
        )
        with patch.object(cugraph, 'connected_components', connected_components_with_max_label):
            result = graph.compute_cugraph('connected_components', directed=False)
        labels = result._nodes.set_index('id')['connected_components']
        assert labels['a'] == labels['b'] == maximum
        assert labels['z'] != labels['a']
        assert str(labels.dtype) == 'uint64'

    def test_pagerank_graph_kinds_preserve_weighted_and_unweighted_calls(self):
        import cudf

        nodes = ["a", "b", "c"]
        edge_cases = [
            (pd.DataFrame({"s": ["a", "b", "c"], "d": ["b", "c", "a"]}), None),
            (pd.DataFrame({
                "s": ["a", "a", "b", "c"],
                "d": ["b", "b", "c", "a"],
                "weight": [1.0, 2.0, 1.0, 1.0],
            }), "weight"),
        ]
        for edges, weight in edge_cases:
            gpu_graph = graphistry.nodes(
                cudf.DataFrame({"n": nodes}), "n"
            ).edges(cudf.from_pandas(edges), "s", "d")
            reference = graphistry.nodes(
                pd.DataFrame({"n": nodes}), "n"
            ).edges(edges, "s", "d")
            if weight is not None:
                gpu_graph = gpu_graph.bind(edge_weight=weight)
                reference = reference.bind(edge_weight=weight)
            oracle_kwargs = (
                {"params": {"weights": weight}} if weight is not None else {}
            )
            expected = reference.compute_igraph(
                "pagerank", directed=False, **oracle_kwargs
            )._nodes.set_index("n")["pagerank"].sort_index()

            for kind in ("Graph", "MultiGraph", "BiPartiteGraph"):
                actual = compute_cugraph(
                    gpu_graph, "pagerank", directed=False, kind=kind
                )
                scores = (
                    actual._nodes.set_index("n")["pagerank"]
                    .to_pandas().sort_index()
                )
                assert np.isfinite(scores.to_numpy()).all()
                assert scores.sum() == pytest.approx(1.0, abs=1e-5)
                if kind != "BiPartiteGraph":
                    pd.testing.assert_series_equal(
                        scores, expected, check_names=False, check_dtype=False,
                        atol=1e-5, rtol=1e-5,
                        obj=f"PageRank kind={kind}, weighted={weight is not None}",
                    )
                else:
                    import cugraph
                    import graphistry.plugins.cugraph as cugraph_plugin

                    legacy_graph = cugraph_plugin.to_cugraph(
                        gpu_graph, directed=False, kind=kind
                    )
                    legacy_result = cugraph.pagerank(legacy_graph)
                    legacy_scores = (
                        legacy_result.set_index("vertex")["pagerank"]
                        .to_pandas().sort_index()
                    )
                    pd.testing.assert_series_equal(
                        scores, legacy_scores, check_names=False,
                        check_dtype=False, atol=1e-5, rtol=1e-5,
                    )

    def test_pagerank_isolated_and_dangling_nodes_are_finite(self):
        import cudf

        edge_rows = [
            ("a", "b"), ("b", "a"), ("a", "dangling"),
            ("a", "a"), ("a", "a"),
        ]
        nodes = ["a", "b", "dangling", "isolated"]
        for directed in (True, False):
            gpu_graph = graphistry.nodes(
                cudf.DataFrame({"n": nodes}), "n"
            ).edges(cudf.DataFrame(edge_rows, columns=["s", "d"]), "s", "d")
            original_edges = gpu_graph._edges.to_pandas().copy()
            if not directed:
                core_before = compute_cugraph(
                    gpu_graph, "core_number", directed=False
                )._nodes.set_index("n")["core_number"].to_pandas().sort_index()
            actual = compute_cugraph(gpu_graph, "pagerank", directed=directed)
            actual_scores = actual._nodes.set_index("n")["pagerank"].to_pandas().sort_index()

            reference = graphistry.nodes(
                pd.DataFrame({"n": nodes}), "n"
            ).edges(pd.DataFrame(edge_rows, columns=["s", "d"]), "s", "d")
            expected = reference.compute_igraph(
                "pagerank", directed=directed
            )._nodes.set_index("n")["pagerank"].sort_index()

            assert actual_scores.index.tolist() == sorted(nodes)
            assert actual_scores.notna().all()
            assert np.isfinite(actual_scores.to_numpy()).all()
            assert actual_scores.sum() == pytest.approx(1.0, abs=1e-5)
            assert actual._edges.to_pandas().equals(original_edges)
            if not directed:
                core_after = compute_cugraph(
                    gpu_graph, "core_number", directed=False
                )._nodes.set_index("n")["core_number"].to_pandas().sort_index()
                pd.testing.assert_series_equal(core_before, core_after)
            pd.testing.assert_series_equal(
                actual_scores,
                expected,
                check_names=False,
                check_dtype=False,
                atol=1e-5,
                rtol=1e-5,
            )

            weighted_edges = pd.DataFrame({
                "s": ["a", "a", "a", "a"],
                "d": ["b", "dangling", "a", "a"],
                "weight": [1.0, 1.0, 1.0, 2.0],
            })
            weighted_gpu_graph = graphistry.nodes(
                cudf.DataFrame({"n": nodes}), "n"
            ).edges(cudf.from_pandas(weighted_edges), "s", "d").bind(
                edge_weight="weight"
            )
            weighted_actual = compute_cugraph(
                weighted_gpu_graph, "pagerank", directed=directed
            )
            weighted_scores = (
                weighted_actual._nodes.set_index("n")["pagerank"]
                .to_pandas().sort_index()
            )
            weighted_reference = graphistry.nodes(
                pd.DataFrame({"n": nodes}), "n"
            ).edges(weighted_edges, "s", "d").bind(edge_weight="weight")
            weighted_expected = weighted_reference.compute_igraph(
                "pagerank", directed=directed, params={"weights": "weight"}
            )._nodes.set_index("n")["pagerank"].sort_index()
            assert weighted_scores.notna().all()
            assert np.isfinite(weighted_scores.to_numpy()).all()
            assert weighted_scores.sum() == pytest.approx(1.0, abs=1e-5)
            assert weighted_actual._edges.to_pandas().equals(weighted_edges)
            pd.testing.assert_series_equal(
                weighted_scores,
                weighted_expected,
                check_names=False,
                check_dtype=False,
                atol=1e-5,
                rtol=1e-5,
            )

    def test_undirected_pagerank_uses_parallel_edge_multiplicity(self):
        import cudf

        edges = cudf.DataFrame({
            "s": ["a", "a", "b", "c"],
            "d": ["b", "b", "a", "b"],
        })
        nodes = cudf.DataFrame({"n": ["a", "b", "c"]})
        g = graphistry.edges(edges, "s", "d").nodes(nodes, "n")

        gpu = compute_cugraph(g, "pagerank", directed=False)
        gpu_scores = gpu._nodes.set_index("n")["pagerank"].to_pandas().sort_index()
        igraph_scores = pd.Series({
            "a": 0.3601351351351351,
            "b": 0.48648648648648646,
            "c": 0.15337837837837837,
        }).sort_index()

        pd.testing.assert_series_equal(
            gpu_scores,
            igraph_scores,
            check_names=False,
            check_dtype=False,
            atol=1e-5,
            rtol=1e-5,
        )

    @pytest.mark.usefixtures("_dask_cugraph_client")
    def test_dask_cudf_undirected_pagerank_aggregates_multiplicity(self):
        import cudf
        dask_cudf = pytest.importorskip("dask_cudf")

        edges = dask_cudf.from_cudf(cudf.DataFrame({
            "s": ["a", "a", "b", "c"],
            "d": ["b", "b", "a", "b"],
        }), npartitions=2)
        nodes = dask_cudf.from_cudf(
            cudf.DataFrame({"n": ["a", "b", "c"]}), npartitions=2
        )
        g = graphistry.edges(edges, "s", "d").nodes(nodes, "n")
        gpu = compute_cugraph(g, "pagerank", directed=False)
        gpu_scores = gpu._nodes.compute().set_index("n")["pagerank"].to_pandas().sort_index()
        igraph_scores = pd.Series({
            "a": 0.3601351351351351,
            "b": 0.48648648648648646,
            "c": 0.15337837837837837,
        }).sort_index()

        pd.testing.assert_series_equal(
            gpu_scores,
            igraph_scores,
            check_names=False,
            check_dtype=False,
            atol=1e-5,
            rtol=1e-5,
        )

    @pytest.mark.usefixtures("_dask_cugraph_client")
    def test_dask_cudf_pagerank_preserves_isolated_nodes(self):
        import cudf
        dask_cudf = pytest.importorskip("dask_cudf")

        edges = dask_cudf.from_cudf(
            cudf.DataFrame({
                "s": ["a", "a", "b", "a", "a", "a"],
                "d": ["b", "b", "a", "dangling", "a", "a"],
            }),
            npartitions=2,
        )
        nodes = dask_cudf.from_cudf(
            cudf.DataFrame({"n": ["a", "b", "dangling", "isolated"]}), npartitions=2
        )
        graph = graphistry.edges(edges, "s", "d").nodes(nodes, "n")
        reference = graphistry.edges(
            pd.DataFrame({
                "s": ["a", "a", "b", "a", "a", "a"],
                "d": ["b", "b", "a", "dangling", "a", "a"],
            }), "s", "d"
        ).nodes(
            pd.DataFrame({"n": ["a", "b", "dangling", "isolated"]}), "n"
        )
        for directed in (True, False):
            actual = compute_cugraph(graph, "pagerank", directed=directed)
            actual_scores = (
                actual._nodes.compute().set_index("n")["pagerank"].to_pandas().sort_index()
            )
            expected_scores = reference.compute_igraph(
                "pagerank", directed=directed
            )._nodes.set_index("n")["pagerank"].sort_index()
            assert actual_scores.index.tolist() == sorted(
                ["a", "b", "dangling", "isolated"]
            )
            assert actual_scores.notna().all()
            assert np.isfinite(actual_scores.to_numpy()).all()
            assert actual_scores.sum() == pytest.approx(1.0, abs=1e-5)
            pd.testing.assert_series_equal(
                actual_scores,
                expected_scores,
                check_names=False,
                check_dtype=False,
                atol=1e-5,
                rtol=1e-5,
            )

    @pytest.mark.usefixtures("_dask_cugraph_client")
    def test_dask_cudf_weighted_pagerank_preserves_isolates_and_loop_parity(self):
        import cudf
        dask_cudf = pytest.importorskip("dask_cudf")

        weighted_edges = pd.DataFrame({
            "s": ["a", "a", "a", "a"],
            "d": ["b", "dangling", "a", "a"],
            "weight": [1.0, 1.0, 1.0, 2.0],
        })
        nodes = ["a", "b", "dangling", "isolated"]
        distributed_edges = dask_cudf.from_cudf(
            cudf.from_pandas(weighted_edges), npartitions=2
        )
        distributed_nodes = dask_cudf.from_cudf(
            cudf.DataFrame({"n": nodes}), npartitions=2
        )
        distributed_graph = graphistry.nodes(
            distributed_nodes, "n"
        ).edges(distributed_edges, "s", "d").bind(edge_weight="weight")
        reference = graphistry.nodes(
            pd.DataFrame({"n": nodes}), "n"
        ).edges(weighted_edges, "s", "d").bind(edge_weight="weight")
        import cugraph
        captured_arcs = []
        original_from_dask = cugraph.Graph.from_dask_cudf_edgelist

        def capture_arc_list(graph, edges, **kwargs):
            frame = edges.compute().to_pandas()
            captured_arcs.append(frame[
                [kwargs["source"], kwargs["destination"], kwargs["edge_attr"]]
            ])
            return original_from_dask(graph, edges, **kwargs)

        with pytest.MonkeyPatch.context() as monkeypatch:
            monkeypatch.setattr(
                cugraph.Graph, "from_dask_cudf_edgelist", capture_arc_list
            )
            for directed in (True, False):
                actual = compute_cugraph(
                    distributed_graph, "pagerank", directed=directed
                )
                actual_scores = (
                    actual._nodes.compute().set_index("n")["pagerank"]
                    .to_pandas().sort_index()
                )
                expected_scores = reference.compute_igraph(
                    "pagerank", directed=directed, params={"weights": "weight"}
                )._nodes.set_index("n")["pagerank"].sort_index()
                assert actual_scores.index.tolist() == sorted(nodes)
                assert np.isfinite(actual_scores.to_numpy()).all()
                assert actual_scores.sum() == pytest.approx(1.0, abs=1e-5)
                pd.testing.assert_series_equal(
                    actual_scores, expected_scores, check_names=False,
                    check_dtype=False, atol=1e-5, rtol=1e-5,
                )
        normalized_arc_sets = [
            {
                (str(row.s), str(row.d), float(row.weight))
                for row in frame.itertuples(index=False, name="Arc")
            }
            for frame in captured_arcs
        ]
        assert normalized_arc_sets == [
            {
                ("a", "a", 3.0), ("a", "b", 1.0),
                ("a", "dangling", 1.0), ("isolated", "isolated", 0.0),
            },
            {
                ("a", "a", 6.0), ("a", "b", 1.0), ("b", "a", 1.0),
                ("a", "dangling", 1.0), ("dangling", "a", 1.0),
                ("isolated", "isolated", 0.0),
            },
        ]

    @pytest.mark.usefixtures("_dask_cugraph_client")
    def test_dask_cudf_pagerank_uses_distributed_edge_ingestion(self):
        import cugraph
        import cudf
        dask_cudf = pytest.importorskip("dask_cudf")

        calls = []
        original = cugraph.Graph.from_dask_cudf_edgelist

        def record_distributed_ingestion(graph, edges, **kwargs):
            calls.append(type(edges).__module__)
            return original(graph, edges, **kwargs)

        with pytest.MonkeyPatch.context() as monkeypatch:
            monkeypatch.setattr(cugraph.Graph, "from_dask_cudf_edgelist", record_distributed_ingestion)
            edges = dask_cudf.from_cudf(cudf.DataFrame({
                "s": ["a", "a", "b", "b", "c"],
                "d": ["b", "b", "a", "c", "b"],
            }), npartitions=2)
            graph = graphistry.edges(edges, "s", "d")
            result = compute_cugraph(graph, "pagerank", directed=False)

        assert calls
        assert all(module.startswith("dask_cudf") for module in calls)
        assert result._nodes is not None
        assert result._nodes["pagerank"].notna().all()

    def test_directed_pagerank_uses_ordered_parallel_edge_multiplicity(self):
        import cugraph
        import cudf

        edges = cudf.DataFrame({"s": ["a", "a", "b", "c"], "d": ["b", "b", "a", "b"]})
        nodes = cudf.DataFrame({"n": ["a", "b", "c"]})
        graph = graphistry.edges(edges, "s", "d").nodes(nodes, "n")

        actual = compute_cugraph(graph, "pagerank", directed=True)
        actual_scores = actual._nodes.set_index("n")["pagerank"].to_pandas().sort_index()

        counted_edges = cudf.DataFrame({
            "s": ["a", "b", "c"], "d": ["b", "a", "b"], "multiplicity": [2, 1, 1],
        })
        expected_graph = cugraph.Graph(directed=True)
        expected_graph.from_cudf_edgelist(
            counted_edges, source="s", destination="d", edge_attr="multiplicity"
        )
        expected = cugraph.pagerank(expected_graph)
        expected_scores = expected.set_index("vertex")["pagerank"].to_pandas().sort_index()

        pd.testing.assert_series_equal(
            actual_scores,
            expected_scores,
            check_names=False,
            check_dtype=False,
            atol=1e-7,
            rtol=1e-7,
        )
        simple_scores = cugraph.pagerank(graph.to_cugraph(directed=True))
        simple_scores = simple_scores.set_index("vertex")["pagerank"].to_pandas().sort_index()
        assert not actual_scores.round(6).equals(simple_scores.round(6))

    @pytest.mark.usefixtures("_dask_cugraph_client")
    def test_dask_cudf_directed_pagerank_aggregates_multiplicity(self):
        import cudf
        dask_cudf = pytest.importorskip("dask_cudf")

        edges = dask_cudf.from_cudf(cudf.DataFrame({
            "s": ["a", "a", "b", "c"], "d": ["b", "b", "a", "b"],
        }), npartitions=2)
        nodes = dask_cudf.from_cudf(cudf.DataFrame({"n": ["a", "b", "c"]}), npartitions=2)
        graph = graphistry.edges(edges, "s", "d").nodes(nodes, "n")

        actual = compute_cugraph(graph, "pagerank", directed=True)
        scores = actual._nodes.compute().set_index("n")["pagerank"].to_pandas().sort_index()
        expected = pd.Series({"a": 0.4635135135135135, "b": 0.48648648648648646, "c": 0.05}).sort_index()
        pd.testing.assert_series_equal(
            scores,
            expected,
            check_names=False,
            check_dtype=False,
            atol=1e-5,
            rtol=1e-5,
        )

    def test_directed_and_explicit_weight_pagerank_keep_existing_graph(self):
        import cugraph
        import cudf
        import pandas as pd

        edges = cudf.DataFrame({
            "s": ["a", "a", "b", "c"],
            "d": ["b", "b", "c", "a"],
            "w": [1.0, 3.0, 2.0, 4.0],
        })
        g = graphistry.edges(edges, "s", "d").bind(edge_weight="w").materialize_nodes()
        original_edges = g._edges.to_pandas().copy(deep=True)
        for graph, directed in ((g, True), (g, False)):
            actual = compute_cugraph(graph, "pagerank", directed=directed)
            expected = graph.compute_igraph(
                "pagerank", directed=directed, params={"weights": "w"}
            )
            actual_scores = actual._nodes.set_index(actual._node)["pagerank"].to_pandas().sort_index()
            expected_scores = expected._nodes.set_index(expected._node)["pagerank"].to_pandas().sort_index()
            pd.testing.assert_series_equal(
                actual_scores,
                expected_scores,
                check_names=False,
                check_dtype=False,
                atol=1e-5,
                rtol=1e-5,
            )
            pd.testing.assert_frame_equal(graph._edges.to_pandas(), original_edges)

        bet_edges = cudf.DataFrame({
            "s": ["a", "a", "b", "c"],
            "d": ["b", "b", "c", "d"],
        })
        bet_graph = graphistry.edges(bet_edges, "s", "d").materialize_nodes()
        bet_actual = compute_cugraph(bet_graph, "betweenness_centrality", directed=False)
        bet_expected = cugraph.betweenness_centrality(bet_graph.to_cugraph(directed=False))
        pd.testing.assert_series_equal(
            bet_actual._nodes.set_index(bet_actual._node)["betweenness_centrality"].to_pandas().sort_index(),
            bet_expected.set_index("vertex")["betweenness_centrality"].to_pandas().sort_index(),
            check_names=False,
            check_dtype=False,
            atol=1e-7,
            rtol=1e-7,
        )

    def test_graph_return_endpoint_column_collision(self):
        import cudf

        for collision_columns in (("src",), ("dst",), ("src", "dst")):
            with self.subTest(collision_columns=collision_columns):
                data = {"s": ["a", "b", "c"], "d": ["b", "c", "a"]}
                for column in collision_columns:
                    data[column] = [f"{column}_0", f"{column}_1", f"{column}_2"]
                g = graphistry.edges(cudf.DataFrame(data), "s", "d")

                out1 = g.compute_cugraph("k_core", directed=False, params={"k": 2})
                out2 = out1.compute_cugraph("k_core", directed=False, params={"k": 2})

                assert out2._source == "s" and out2._destination == "d"
                result_edges = Counter(
                    frozenset(edge) for edge in zip(out2._edges["s"].to_pandas(), out2._edges["d"].to_pandas())
                )
                expected_edges = Counter(frozenset(edge) for edge in zip(data["s"], data["d"]))
                assert result_edges == expected_edges
                for column in collision_columns:
                    assert sorted(out2._edges[column].to_pandas()) == sorted(data[column])

    def test_graph_return_parallel_edges_declined(self):
        import cudf

        data = {
            "s": ["a", "a", "b"],
            "d": ["b", "b", "c"],
            "label": ["parallel_0", "parallel_1", "bc"],
        }
        g = graphistry.edges(cudf.DataFrame(data), "s", "d")

        with pytest.raises(ValueError, match="unique \\(source, destination\\) edge pairs"):
            g.compute_cugraph("k_core", directed=False, params={"k": 2})

    def test_graph_return_clean_control(self):
        import cudf

        data = {
            "s": ["a", "b", "c"],
            "d": ["b", "c", "a"],
            "source": ["source_0", "source_1", "source_2"],
            "target": ["target_0", "target_1", "target_2"],
            "__attr_source_2__": ["generated_0", "generated_1", "generated_2"],
        }
        g = graphistry.edges(cudf.DataFrame(data), "s", "d")

        out = g.compute_cugraph("k_core", directed=False, params={"k": 2})

        assert out._source == "s" and out._destination == "d"
        expected_attrs = {
            frozenset((data["s"][i], data["d"][i])): (
                data["source"][i], data["target"][i], data["__attr_source_2__"][i]
            )
            for i in range(len(data["s"]))
        }
        result_edges = {
            frozenset(edge) for edge in zip(out._edges["s"].to_pandas(), out._edges["d"].to_pandas())
        }
        result_rows = list(zip(
            out._edges["s"].to_pandas(),
            out._edges["d"].to_pandas(),
            out._edges["source"].to_pandas(),
            out._edges["target"].to_pandas(),
            out._edges["__attr_source_2__"].to_pandas(),
        ))
        result_attrs = {
            frozenset((source, destination)): (source_value, target_value, generated_value)
            for source, destination, source_value, target_value, generated_value in result_rows
        }
        assert result_attrs == {
            edge: expected_attrs[edge] for edge in expected_attrs
            if edge in result_edges
        }

    def test_graph_return_directed_ego_preserves_antiparallel_attrs(self):
        import cudf

        data = {
            "s": ["a", "b", "b", "c"],
            "d": ["b", "a", "c", "b"],
            "label": ["ab", "ba", "bc", "cb"],
        }
        g = graphistry.edges(cudf.DataFrame(data), "s", "d")

        out = g.compute_cugraph(
            "ego_graph", directed=True, params={"n": cudf.Series(["a"]), "radius": 1}
        )

        assert out._source == "s" and out._destination == "d"
        result_rows = list(zip(
            out._edges["s"].to_pandas(),
            out._edges["d"].to_pandas(),
            out._edges["label"].to_pandas(),
        ))
        assert len(result_rows) == 2
        assert set(result_rows) == {("a", "b", "ab"), ("b", "a", "ba")}

    def test_graph_return_filters_topology_and_preserves_retained_attrs(self):
        import cudf

        data = {
            "s": ["a", "b", "c", "a"],
            "d": ["b", "c", "a", "tail"],
            "label": ["triangle_ab", "triangle_bc", "triangle_ca", "tail_at"],
        }
        g = graphistry.edges(cudf.DataFrame(data), "s", "d")

        out1 = g.compute_cugraph("k_core", directed=False, params={"k": 2})
        out2 = out1.compute_cugraph("k_core", directed=False, params={"k": 2})

        assert out2._source == "s" and out2._destination == "d"
        assert len(out1._edges) == 3
        assert len(out2._edges) == 3
        expected_labels = {
            frozenset((data["s"][i], data["d"][i])): data["label"][i]
            for i in range(len(data["s"]))
        }
        result_edges = {
            frozenset(edge) for edge in zip(out2._edges["s"].to_pandas(), out2._edges["d"].to_pandas())
        }
        result_rows = list(zip(
            out2._edges["s"].to_pandas(),
            out2._edges["d"].to_pandas(),
            out2._edges["label"].to_pandas(),
        ))
        assert {
            frozenset((source, destination)): label
            for source, destination, label in result_rows
        } == {
            edge: expected_labels[edge] for edge in expected_labels
            if edge in result_edges
        }


    def test_all_calls(self):

        import cudf, cugraph

        overrides = {
            #'bipartite_projection': {
            #    'params': {'which': 0}
            #},
            'k_core': {
                'directed': False
            },
            'minimum_spanning_tree': {
                'directed': False
            },
            'leiden': {
                'directed': False
            },
            'louvain': {
                'directed': False
            },
            'connected_components': {
                'directed': False
            },
            'core_number': {
                'directed': False
            },
            #'community_multilevel': {
            #    'directed': False
            #},
            #'gomory_hu_tree': {
            #    'directed': False
            #}
            'batched_ego_graphs': {
                'params': {
                    'seeds': cudf.Series(['a', 'b'])
                }
            },
            'bfs': {
                'params': {
                    'start': 'a'
                }
            },
            'bfs_edges': {
                'params': {
                    'source': 'a'
                }
            },
            'ego_graph': {
                'params': {
                    'n': 'a'
                }  
            },
            'jaccard_w': {
                'params': {
                    'weights': cudf.DataFrame({
                        'vertex': ['a', 'b', 'c', 'd'],
                        'weight': [1, 1, 1, 2]
                    })
                }
            },
            'k_truss': {
                'params': {
                    'k': 2
                }
            },
            'ktruss_subgraph': {
                'params': {
                    'k': 2
                }
            },
            'overlap_w': {
                'params': {
                    'weights': cudf.DataFrame({
                        'vertex': ['a', 'b', 'c', 'd'],
                        'weight': [1, 1, 1, 2]
                    })
                }
            },
            'sorensen_w': {
                'params': {
                    'weights': cudf.DataFrame({
                        'vertex': ['a', 'b', 'c', 'd'],
                        'weight': [1, 1, 1, 2]
                    })
                }
            },
            'spectralBalancedCutClustering': {
                'params': {
                    'num_clusters': 2
                },
                'directed': False
            },
            'spectralModularityMaximizationClustering': {
                'params': {
                    'num_clusters': 2
                },
                'directed': False
            },
            'shortest_path': {
                'params': {
                    'source': 'a'
                }
            },
            'shortest_path_length': {
                'params': {
                    'source': 'a'
                }
            },
            'sssp': {
                'params': {
                    'source': 'a'
                }
            },
            'subgraph': {
                'params': {
                    'vertices': cudf.Series(['a'])
                }
            }
        }

        skiplist = [
            'jaccard',
            'jaccard_w',
            'overlap',
            'overlap_coefficient',
            'overlap_w',
            'sorensen',
            'sorensen_coefficient',
            'sorensen_w',
            'ego_graph'
        ]

        edges3_gdf = cudf.from_pandas(edges3_df)
        g = graphistry.edges(edges3_gdf, 'a', 'b').bind(edge_weight='f').materialize_nodes()
        assert g._source == 'a'
        assert g._destination == 'b'
        for alg in [x for x in compute_algs]:
            if alg not in skiplist:
                opts = overrides[alg] if alg in overrides else {}
                logger.debug('alg "%s", opts=(%s)', alg, opts)
                out = compute_cugraph(g, alg, **opts)
                assert out is not None
                if alg in node_compute_algs_to_attr:
                    assert out is not None
                    logger.debug('node outs: %s', out._nodes)
                    out_cols = node_compute_algs_to_attr[alg] if isinstance(node_compute_algs_to_attr[alg], list) else [node_compute_algs_to_attr[alg]]
                    out_cols[0] = alg
                    for col in out_cols:
                        assert col in out._nodes
                    assert len(out._nodes) == len(g._nodes)
                    #assert alg in out._nodes
                    assert len(out._nodes.columns) == len(g._nodes.columns) + len(out_cols)
                    assert out._edges.shape == g._edges.shape


    def test_chain(self):

        import cudf, cugraph

        overrides = { }

        skiplist = [ ]

        edges3_gdf = cudf.from_pandas(edges3_df)

        g = graphistry.edges(edges3_gdf, 'a', 'b').bind(edge_weight='f').materialize_nodes()
        for alg in [x for x in ['pagerank']]:
            if alg not in skiplist:
                opts = overrides[alg] if alg in overrides else {}
                logger.debug('alg "%s", opts=(%s)', alg, opts)
                out1 = compute_cugraph(g, alg, **opts)
                out = compute_cugraph(out1, alg, **opts)
                assert out is not None
                if alg in node_compute_algs_to_attr:
                    assert out is not None
                    logger.debug('node outs: %s', out._nodes)
                    out_cols = node_compute_algs_to_attr[alg] if isinstance(node_compute_algs_to_attr[alg], list) else [node_compute_algs_to_attr[alg]]
                    out_cols[0] = alg
                    for col in out_cols:
                        assert col in out._nodes
                    assert len(out._nodes) == len(g._nodes)
                    #assert alg in out._nodes
                    assert len(out._nodes.columns) == len(g._nodes.columns) + len(out_cols)
                    assert out._edges.shape == g._edges.shape


class Test_restore_graph_edge_attrs:
    def test_preserves_rows_and_attrs_across_directions(self):
        returned = pd.DataFrame({"s": ["a", "b"], "d": ["b", "a"]})
        original = pd.DataFrame({
            "s": ["a"], "d": ["b"], "label": ["ab"], "weight": [2.0]
        })

        restored = _restore_graph_edge_attrs(returned, original, "s", "d")

        _assert_arrow_safe_range_index(restored)
        assert restored.to_dict("records") == [
            {"s": "a", "d": "b", "label": "ab", "weight": 2.0},
            {"s": "b", "d": "a", "label": "ab", "weight": 2.0},
        ]

    def test_selects_orientation_for_opposite_edges(self):
        returned = pd.DataFrame({"s": ["a", "b"], "d": ["b", "a"]})
        original = pd.DataFrame({
            "s": ["a", "b"], "d": ["b", "a"], "label": ["ab", "ba"]
        })

        restored = _restore_graph_edge_attrs(returned, original, "s", "d")

        _assert_arrow_safe_range_index(restored)
        assert list(zip(restored["s"], restored["d"], restored["label"])) == [
            ("a", "b", "ab"), ("b", "a", "ba")
        ]

    def test_preserves_null_attrs(self):
        returned = pd.DataFrame({"s": ["a"], "d": ["b"]})
        original = pd.DataFrame({"s": ["a"], "d": ["b"], "label": [None]})

        restored = _restore_graph_edge_attrs(returned, original, "s", "d")

        assert restored["label"].tolist() == [None]

    def test_declines_parallel_edges(self):
        returned = pd.DataFrame({"s": ["a"], "d": ["b"]})
        original = pd.DataFrame({
            "s": ["a", "a"], "d": ["b", "b"], "label": ["one", "two"]
        })

        with pytest.raises(ValueError, match="unique \\(source, destination\\) edge pairs"):
            _restore_graph_edge_attrs(returned, original, "s", "d")

    def test_declines_antiparallel_attribute_conflicts(self):
        returned = pd.DataFrame({"s": ["a"], "d": ["b"]})
        original = pd.DataFrame({
            "s": ["a", "b"], "d": ["b", "a"], "label": ["ab", "ba"],
        })

        with pytest.raises(ValueError, match="antiparallel original edges"):
            _restore_graph_edge_attrs(returned, original, "s", "d")

    def test_allows_antiparallel_identical_attributes(self):
        returned = pd.DataFrame({"s": ["a"], "d": ["b"]})
        original = pd.DataFrame({
            "s": ["a", "b"], "d": ["b", "a"], "label": ["same", "same"],
        })

        restored = _restore_graph_edge_attrs(returned, original, "s", "d")

        _assert_arrow_safe_range_index(restored)
        assert restored.shape == (1, 3)
        assert restored["label"].tolist() == ["same"]

    def test_returns_edges_without_attributes(self):
        returned = pd.DataFrame({"s": ["a"], "d": ["b"]})
        original = pd.DataFrame({"s": ["a"], "d": ["b"]})

        restored = _restore_graph_edge_attrs(returned, original, "s", "d")

        assert restored.to_dict("records") == [{"s": "a", "d": "b"}]

    def test_declines_returned_attribute_collision(self):
        returned = pd.DataFrame({"s": ["a"], "d": ["b"], "label": ["new"]})
        original = pd.DataFrame({"s": ["a"], "d": ["b"], "label": ["old"]})

        with pytest.raises(ValueError, match="overlap original attributes"):
            _restore_graph_edge_attrs(returned, original, "s", "d")

    def test_avoids_reserved_row_identifiers(self):
        returned = pd.DataFrame({
            "__cugraph_returned_edge_id__": ["x"], "s": ["a"], "d": ["b"],
        })
        original = pd.DataFrame({
            "__cugraph_original_edge_id__": ["y"], "s": ["a"], "d": ["b"], "label": ["ab"],
        })

        restored = _restore_graph_edge_attrs(returned, original, "s", "d")

        assert restored["label"].tolist() == ["ab"]

    def test_avoids_cross_frame_returned_identifier(self):
        returned = pd.DataFrame({"s": ["a"], "d": ["b"]})
        original = pd.DataFrame({
            "s": ["a"], "d": ["b"],
            "__cugraph_returned_edge_id__": ["user"], "label": ["ab"],
        })

        restored = _restore_graph_edge_attrs(returned, original, "s", "d")

        assert restored.shape == (1, 4)
        assert restored[["s", "d"]].to_dict("records") == [{"s": "a", "d": "b"}]
        assert restored["__cugraph_returned_edge_id__"].tolist() == ["user"]
        assert restored["label"].tolist() == ["ab"]

    def test_avoids_cross_frame_original_identifier(self):
        returned = pd.DataFrame({
            "s": ["a"], "d": ["b"], "__cugraph_original_edge_id__": ["returned"],
        })
        original = pd.DataFrame({
            "s": ["a"], "d": ["b"],
            "__cugraph_returned_edge_id__": ["original"], "label": ["ab"],
        })

        restored = _restore_graph_edge_attrs(returned, original, "s", "d")

        assert restored.shape == (1, 5)
        assert restored[["s", "d"]].to_dict("records") == [{"s": "a", "d": "b"}]
        assert restored["__cugraph_original_edge_id__"].tolist() == ["returned"]
        assert restored["__cugraph_returned_edge_id__"].tolist() == ["original"]
        assert restored["label"].tolist() == ["ab"]

    def test_restores_graph_return_attrs(self):
        graph = graphistry.edges(pd.DataFrame({"s": ["a", "b"], "d": ["b", "a"]}), "s", "d")
        original = pd.DataFrame({"s": ["a"], "d": ["b"], "label": ["ab"]})

        restored = _restore_graph_return_edge_attrs(graph, original, "s", "d")

        assert restored._source == "s" and restored._destination == "d"
        assert restored._edges.sort_values("s")["label"].tolist() == ["ab", "ab"]

    def test_keeps_graph_return_without_attrs(self):
        graph = graphistry.edges(pd.DataFrame({"s": ["a"], "d": ["b"]}), "s", "d")

        restored = _restore_graph_return_edge_attrs(graph, None, "s", "d")

        assert restored is graph

    def test_restores_cross_frame_reserved_return_attrs(self):
        graph = graphistry.edges(pd.DataFrame({"s": ["a"], "d": ["b"]}), "s", "d")
        original = pd.DataFrame({
            "s": ["a"], "d": ["b"],
            "__cugraph_returned_edge_id__": ["user"], "label": ["ab"],
        })

        restored = _restore_graph_return_edge_attrs(graph, original, "s", "d")

        assert restored._source == "s" and restored._destination == "d"
        assert restored._edges.shape == (1, 4)
        assert restored._edges["__cugraph_returned_edge_id__"].tolist() == ["user"]
        assert restored._edges["label"].tolist() == ["ab"]


class Test_preserve_graph_edge_orientation:
    def test_returns_unchanged_on_positional_fast_path(self, monkeypatch):
        def fail_merge(*args, **kwargs):
            raise AssertionError("positionally oriented edges should not merge")

        returned = pd.DataFrame(
            {"s": ["a", "b"], "d": ["b", "c"], "weight": [1, 2]},
            index=[7, 8],
        )
        original = pd.DataFrame({"s": ["a", "b"], "d": ["b", "c"]})
        monkeypatch.setattr(pd.DataFrame, "merge", fail_merge)

        restored = _preserve_graph_edge_orientation(returned, original, "s", "d")

        assert restored is returned
        assert list(restored.columns) == ["s", "d", "weight"]

    def test_fast_path_keeps_duplicate_endpoint_pairs(self, monkeypatch):
        def fail_merge(*args, **kwargs):
            raise AssertionError("positionally oriented edges should not merge")

        returned = pd.DataFrame({"s": ["a", "a"], "d": ["b", "b"]})
        original = pd.DataFrame({"s": ["a", "a"], "d": ["b", "b"]})
        monkeypatch.setattr(pd.DataFrame, "merge", fail_merge)

        restored = _preserve_graph_edge_orientation(returned, original, "s", "d")

        assert restored is returned

    def test_restores_reverse_endpoint_pairs(self):
        returned = pd.DataFrame({"s": ["a", "c"], "d": ["b", "d"]})
        original = pd.DataFrame({"s": ["a", "d"], "d": ["b", "c"]})

        restored = _preserve_graph_edge_orientation(returned, original, "s", "d")

        _assert_arrow_safe_range_index(restored)
        assert list(zip(restored["s"], restored["d"])) == [("a", "b"), ("d", "c")]

    def test_restores_duplicate_reversed_endpoint_pairs(self):
        returned = pd.DataFrame({"s": ["b", "b"], "d": ["a", "a"]})
        original = pd.DataFrame({"s": ["a", "a"], "d": ["b", "b"]})

        restored = _preserve_graph_edge_orientation(returned, original, "s", "d")

        _assert_arrow_safe_range_index(restored)
        assert list(zip(restored["s"], restored["d"])) == [("a", "b"), ("a", "b")]

    def test_preserves_forward_endpoint_pairs(self):
        returned = pd.DataFrame({"s": ["a", "b"], "d": ["b", "c"]})
        original = pd.DataFrame({"s": ["a", "b"], "d": ["b", "c"]})

        restored = _preserve_graph_edge_orientation(returned, original, "s", "d")

        _assert_arrow_safe_range_index(restored)
        assert list(zip(restored["s"], restored["d"])) == [("a", "b"), ("b", "c")]

    def test_declines_unmatched_returned_edges(self):
        returned = pd.DataFrame({"s": ["a"], "d": ["z"]})
        original = pd.DataFrame({"s": ["a"], "d": ["b"]})

        with pytest.raises(ValueError, match="absent from the original graph"):
            _preserve_graph_edge_orientation(returned, original, "s", "d")


@pytest.mark.skipif(not test_cugraph, reason="Requires TEST_CUGRAPH=1")
class Test_preserve_graph_edge_orientation_gpu:
    def test_returns_unchanged_on_cudf_positional_fast_path(self):
        import cudf

        returned = cudf.DataFrame({"s": ["a", "b"], "d": ["b", "c"]})
        original = cudf.DataFrame({"s": ["a", "b"], "d": ["b", "c"]})

        restored = _preserve_graph_edge_orientation(returned, original, "s", "d")

        assert restored is returned

    def test_restores_cudf_reverse_endpoint_pairs(self):
        import cudf

        returned = cudf.DataFrame({"s": ["b"], "d": ["a"]})
        original = cudf.DataFrame({"s": ["a"], "d": ["b"]})

        restored = _preserve_graph_edge_orientation(returned, original, "s", "d")

        assert restored["s"].to_arrow().to_pylist() == ["a"]
        assert restored["d"].to_arrow().to_pylist() == ["b"]


@pytest.mark.skipif(not test_cugraph, reason="Requires TEST_CUGRAPH=1")
class Test_cugraph_layouts(NoAuthTestCase):

    def test_all_calls(self):

        import cudf, cugraph

        overrides = {
            #'bipartite': {
            #    'params': {'types': 't'}
            #}
        }

        g = graphistry.edges(cudf.DataFrame(edges3_df), 'a', 'b').nodes(cudf.DataFrame(nodes3_df), 'n')
        assert len(layout_algs) > 0
        for alg in layout_algs:
            opts = overrides[alg] if alg in overrides else {}
            logger.debug('alg "%s", opts=(%s)', alg, opts)
            g2 = layout_cugraph(g, alg, **opts)
            logger.debug('g._edges: %s', g._edges)
            logger.debug('2._edges: %s', g2._edges)
            assert len(g2._nodes) == len(g._nodes)
            assert 'x' in g2._nodes.columns
            assert 'y' in g2._nodes.columns
            assert len(g2._nodes[['x', 'y']].dropna()) == len(g._nodes)
            assert g2._edges.equals(g._edges)

    def test_chain(self):
        import cudf, cugraph

        g = graphistry.edges(cudf.from_pandas(mis_edges()), 'source', 'target')
        g2 = g.layout_cugraph('force_atlas2')
        g3 = g2.layout_cugraph('force_atlas2')
        assert 'x' in g3._nodes
        assert 'y' in g3._nodes
        assert len(g3._nodes.dropna()) == len(g.materialize_nodes()._nodes)

    def test_fa2_mis(self):

        import cudf, cugraph

        g = graphistry.edges(mis_edges(), 'source', 'target')
        g2 = layout_cugraph(g)
        assert 'x' in g2._nodes
        assert 'y' in g2._nodes
        assert len(g2._nodes.dropna()) == len(g.materialize_nodes()._nodes)

        g = graphistry.edges(cudf.from_pandas(mis_edges()), 'source', 'target')
        g2 = g.layout_cugraph('force_atlas2')
        assert 'x' in g2._nodes
        assert 'y' in g2._nodes
        assert len(g2._nodes.dropna()) == len(g.materialize_nodes()._nodes)


def test_multiplicity_graph_builders_without_gpu_runtime(monkeypatch):
    """Exercise graph construction on CPU with the dataframe and graph APIs stubbed."""
    from types import SimpleNamespace
    import sys
    import graphistry.plugins.cugraph as cugraph_plugin

    class FakeGraph:
        def __init__(self, directed=False):
            self.directed = directed

        def from_cudf_edgelist(
            self, frame, source, destination, edge_attr=None, store_transposed=False
        ):
            self.frame = frame.copy()
            self.source = source
            self.destination = destination
            self.edge_attr = edge_attr
            self.store_transposed = store_transposed
            self.nodes = sorted(set(frame[source]) | set(frame[destination]))

        def from_dask_cudf_edgelist(
            self, frame, source, destination, edge_attr=None, store_transposed=False
        ):
            self.from_cudf_edgelist(
                frame,
                source,
                destination,
                edge_attr=edge_attr,
                store_transposed=store_transposed,
            )

        def add_nodes_from(self, values):
            self.nodes = list(values)

        def is_multi_gpu(self):
            return False

    fake_cugraph = SimpleNamespace(
        Graph=FakeGraph,
        pagerank=lambda graph, **params: pd.DataFrame({
            "vertex": ["a", "b", "c"], "pagerank": [0.2, 0.3, 0.5],
        }),
    )
    fake_cudf = SimpleNamespace(
        DataFrame=pd.DataFrame,
        from_pandas=lambda frame: frame.copy(),
        concat=lambda frames, ignore_index=False: pd.concat(
            frames, ignore_index=ignore_index
        ),
    )
    fake_dask_cudf = SimpleNamespace(DataFrame=type("DaskDataFrame", (), {}))
    monkeypatch.setitem(sys.modules, "cugraph", fake_cugraph)
    monkeypatch.setitem(sys.modules, "cudf", fake_cudf)
    monkeypatch.setitem(sys.modules, "dask_cudf", fake_dask_cudf)
    monkeypatch.setattr(cugraph_plugin, "df_to_gdf", lambda frame: frame.copy())

    nodes_df = pd.DataFrame({"n": ["a", "b", "c"]})
    undirected_edges = pd.DataFrame({"s": ["a", "a", "b", "c", "c"], "d": ["b", "b", "a", "c", "c"]})
    directed_edges = pd.DataFrame({"s": ["a", "a", "b", "c"], "d": ["b", "b", "a", "b"]})
    undirected = graphistry.nodes(nodes_df, "n").edges(undirected_edges, "s", "d")
    directed = graphistry.nodes(nodes_df, "n").edges(directed_edges, "s", "d")

    ug = cugraph_plugin.to_cugraph_simple_graph(undirected, directed=False)
    dg = cugraph_plugin.to_cugraph_simple_graph(directed)
    assert ug.directed is False
    assert ug.store_transposed is True
    assert ug.frame.set_index(["s", "d"])[ug.edge_attr].to_dict() == {("a", "b"): 3, ("c", "c"): 2}
    assert dg.directed is True
    assert dg.store_transposed is True
    assert dg.frame.set_index(["s", "d"])[dg.edge_attr].to_dict() == {("a", "b"): 2, ("b", "a"): 1, ("c", "b"): 1}
    assert ug.nodes == ["a", "b", "c"] and dg.nodes == ["a", "b", "c"]

    pagerank_graph = cugraph_plugin.to_cugraph_arc_graph(
        undirected, directed=False
    )
    pagerank_arcs = pagerank_graph.frame.set_index(
        ["s", "d"]
    )[pagerank_graph.edge_attr].to_dict()
    assert pagerank_graph.directed is True
    assert pagerank_arcs == {
        ("a", "b"): 3, ("b", "a"): 3, ("c", "c"): 4,
    }

    weighted_edges = pd.DataFrame({
        "s": ["a", "a", "a"],
        "d": ["b", "a", "a"],
        "weight": [1.0, 1.0, 2.0],
    })
    weighted_graph = graphistry.nodes(nodes_df, "n").edges(
        weighted_edges, "s", "d"
    ).bind(edge_weight="weight")
    non_pagerank_graph = cugraph_plugin.to_cugraph(
        weighted_graph, directed=False
    )
    assert non_pagerank_graph.frame["weight"].tolist() == [1.0, 1.0, 2.0]
    weighted_pagerank_graph = cugraph_plugin.to_cugraph_arc_graph(
        weighted_graph, directed=False
    )
    assert weighted_pagerank_graph.store_transposed is False
    weighted_pagerank_arcs = weighted_pagerank_graph.frame.set_index(
        ["s", "d"]
    )[weighted_pagerank_graph.edge_attr].to_dict()
    assert weighted_pagerank_arcs == {
        ("a", "a"): 6.0, ("a", "b"): 1.0,
        ("b", "a"): 1.0, ("c", "c"): 0.0,
    }

    single_loops = cugraph_plugin.to_cugraph_simple_graph(
        undirected, directed=False, self_loops="single"
    )
    assert single_loops.frame.set_index(["s", "d"])[single_loops.edge_attr].to_dict() == {
        ("a", "b"): 3, ("c", "c"): 1,
    }
    unweighted = cugraph_plugin.to_cugraph_simple_graph(
        directed, multiplicity="drop", include_nodes=False
    )
    assert unweighted.edge_attr is None
    assert len(unweighted.frame) == 3

    monkeypatch.setattr(type(undirected), "materialize_nodes", lambda self, engine="auto", reuse=True: self)
    out = cugraph_plugin.compute_cugraph_core(undirected, "pagerank", params={}, directed=False)
    assert out._nodes.set_index("n")["pagerank"].to_dict() == {"a": 0.2, "b": 0.3, "c": 0.5}

    with pytest.raises(ValueError, match='kind="Graph"'):
        cugraph_plugin.to_cugraph_simple_graph(directed, kind="DiGraph")
    with pytest.raises(ValueError, match='self_loops'):
        cugraph_plugin.to_cugraph_simple_graph(directed, self_loops="unknown")

    class FakeDaskFrame(pd.DataFrame):
        @property
        def _constructor(self):
            return FakeDaskFrame

        def compute(self):
            return pd.DataFrame(self)

    FakeDaskFrame.__module__ = "dask_cudf.core"

    class FakeDaskGraph:
        _source = "s"
        _destination = "d"
        _node = "n"

        def __init__(self, frame):
            self._edges = FakeDaskFrame(frame)
            self._nodes = FakeDaskFrame(nodes_df)

    monkeypatch.setattr(pd.DataFrame, "compute", lambda self: self, raising=False)
    dask_cugraph = SimpleNamespace(DataFrame=FakeDaskFrame)
    monkeypatch.setitem(sys.modules, "dask_cudf", dask_cugraph)
    fake_dask = FakeDaskGraph(directed_edges)
    assert cugraph_plugin.to_cugraph_simple_graph(fake_dask).frame.shape[0] == 3
    assert cugraph_plugin.to_cugraph_simple_graph(fake_dask, directed=False).frame.shape[0] == 2

    monkeypatch.setitem(sys.modules, "dask_cudf", None)
    fallback = cugraph_plugin.to_cugraph_simple_graph(directed)
    assert fallback.frame.shape[0] == 3

    reserved = graphistry.edges(
        pd.DataFrame({
            "__graphistry_multiplicity_low__": ["a"],
            "__graphistry_multiplicity_high__": ["b"],
        }),
        "__graphistry_multiplicity_low__",
        "__graphistry_multiplicity_high__",
    )
    assert cugraph_plugin.to_cugraph_simple_graph(reserved, directed=False).frame.shape[0] == 1

    directed_out = cugraph_plugin.compute_cugraph_core(directed, "pagerank", params={}, directed=True)
    assert directed_out._nodes["pagerank"].tolist() == [0.2, 0.3, 0.5]


def _install_cpu_cugraph_fakes(monkeypatch):
    """Install pandas-backed cuGraph/cuDF/Dask doubles for wrapper contracts."""
    from types import ModuleType
    import sys
    import graphistry.plugins.cugraph as cugraph_plugin

    class FakeDaskSeries(pd.Series):
        @property
        def _constructor(self):
            return FakeDaskSeries

        def compute(self):
            return pd.Series(self)

    class FakeDaskFrame(pd.DataFrame):
        @property
        def _constructor(self):
            return FakeDaskFrame

        @property
        def _constructor_sliced(self):
            return FakeDaskSeries

        def compute(self):
            return pd.DataFrame(self)

    FakeDaskFrame.__module__ = "dask_cudf"
    FakeDaskSeries.__module__ = "dask_cudf"

    class FakeGraph:
        def __init__(self, directed=False):
            self.directed = directed
            self.frame = None
            self.edge_attr = None
            self.nodes = []

        def _capture(self, frame, source, destination, edge_attr, store_transposed):
            self.frame = frame.copy()
            self.source = source
            self.destination = destination
            self.edge_attr = edge_attr
            self.store_transposed = store_transposed

        def from_cudf_edgelist(
            self, frame, source, destination, edge_attr=None, store_transposed=False
        ):
            self._capture(frame, source, destination, edge_attr, store_transposed)

        from_pandas_edgelist = from_cudf_edgelist
        from_dask_cudf_edgelist = from_cudf_edgelist

        def add_nodes_from(self, values):
            self.nodes = list(values)

        def is_multi_gpu(self):
            return getattr(self, "multi_gpu", False)

        def view_edge_list(self):
            return self.frame

    cudf = ModuleType("cudf")
    cudf.DataFrame = pd.DataFrame
    cudf.from_pandas = lambda frame: frame.copy()
    cudf.concat = lambda frames, ignore_index=False: pd.concat(
        frames, ignore_index=ignore_index
    )
    cugraph = ModuleType("cugraph")
    cugraph.Graph = FakeGraph
    cugraph.MultiGraph = FakeGraph
    cugraph.BiPartiteGraph = FakeGraph
    cugraph.__path__ = []
    cugraph.pagerank = lambda graph, **params: pd.DataFrame(
        {"vertex": ["a", "b"], "pagerank": [0.4, 0.6]}
    )
    dask = ModuleType("dask")
    dask.__path__ = []
    dd = ModuleType("dask.dataframe")

    def dask_concat(frames, interleave_partitions=False):
        combined = pd.concat(frames, ignore_index=True)
        if isinstance(combined, pd.Series):
            return FakeDaskSeries(combined)
        return FakeDaskFrame(combined)

    dd.concat = dask_concat
    dask.dataframe = dd
    dask_cudf = ModuleType("dask_cudf")
    dask_cudf.DataFrame = FakeDaskFrame
    dask_cudf.from_cudf = lambda frame, npartitions=1: FakeDaskFrame(frame)
    monkeypatch.setitem(sys.modules, "cudf", cudf)
    monkeypatch.setitem(sys.modules, "cugraph", cugraph)
    monkeypatch.setitem(sys.modules, "dask", dask)
    monkeypatch.setitem(sys.modules, "dask.dataframe", dd)
    monkeypatch.setitem(sys.modules, "dask_cudf", dask_cudf)
    monkeypatch.setattr(cugraph_plugin, "df_to_gdf", lambda frame: frame.copy())
    return cugraph_plugin, FakeGraph, FakeDaskFrame


def test_from_cugraph_merges_pandas_attributes_and_rejects_unknown_frame(monkeypatch):
    cugraph_plugin, FakeGraph, _ = _install_cpu_cugraph_fakes(monkeypatch)
    original = graphistry.edges(
        pd.DataFrame({"s": ["a", "b"], "d": ["b", "c"], "label": ["ab", "bc"]}),
        "s",
        "d",
    )
    returned = FakeGraph()
    returned.frame = pd.DataFrame({"s": ["a", "b"], "d": ["b", "c"]})
    returned.source_columns = "s"
    returned.destination_columns = "d"

    restored = cugraph_plugin.from_cugraph(original, returned)
    assert restored._edges.to_dict("records") == [
        {"s": "a", "d": "b", "label": "ab"},
        {"s": "b", "d": "c", "label": "bc"},
    ]
    assert (restored._source, restored._destination) == ("s", "d")

    unsupported = graphistry.edges(original._edges, "s", "d")
    unsupported._edges = object()
    with pytest.raises(ValueError, match="Unsupported edge data type"):
        cugraph_plugin.from_cugraph(unsupported, returned)


def test_cpu_simple_graph_validates_options_and_normalizes_loop_and_name_collisions(monkeypatch):
    cugraph_plugin, _, _ = _install_cpu_cugraph_fakes(monkeypatch)
    graph = graphistry.edges(
        pd.DataFrame({
            "__graphistry_simple_low__": ["b", "a", "c", "c"],
            "__graphistry_simple_high__": ["a", "b", "c", "c"],
        }),
        "__graphistry_simple_low__",
        "__graphistry_simple_high__",
    )
    with pytest.raises(ValueError, match="multiplicity must"):
        cugraph_plugin.to_cugraph_simple_graph(graph, multiplicity="invalid")

    simple = cugraph_plugin.to_cugraph_simple_graph(
        graph, directed=False, self_loops="drop"
    )
    rows = simple.frame.set_index([simple.source, simple.destination])[simple.edge_attr]
    assert rows.to_dict() == {("a", "b"): 2}
    assert simple.edge_attr.startswith("__graphistry_simple_multiplicity__")

    generated_weight_collision = graphistry.edges(
        pd.DataFrame({
            "__graphistry_simple_multiplicity__": ["a", "a"],
            "d": ["b", "b"],
        }),
        "__graphistry_simple_multiplicity__",
        "d",
    )
    weighted = cugraph_plugin.to_cugraph_simple_graph(generated_weight_collision)
    assert weighted.edge_attr == "__graphistry_simple_multiplicity___"
    assert weighted.frame[weighted.edge_attr].tolist() == [2]


def test_cpu_dask_simple_graph_preserves_multiplicity_and_isolate_contract(monkeypatch):
    cugraph_plugin, _, FakeDaskFrame = _install_cpu_cugraph_fakes(monkeypatch)
    graph = graphistry.nodes(pd.DataFrame({"n": ["a", "b", "z"]}), "n").edges(
        pd.DataFrame({"s": ["a", "a"], "d": ["b", "b"]}), "s", "d"
    )
    graph._edges = FakeDaskFrame(graph._edges)
    graph._nodes = FakeDaskFrame(graph._nodes)

    with pytest.raises(ValueError, match="isolated nodes require multiplicity='weight'"):
        cugraph_plugin.to_cugraph_simple_graph(
            graph, multiplicity="drop", include_nodes=True
        )

    built = cugraph_plugin.to_cugraph_simple_graph(graph)
    rows = built.frame.compute().set_index(["s", "d"])[built.edge_attr]
    assert rows.to_dict() == {("a", "b"): 2, ("z", "z"): 0}
    assert built.store_transposed is True

    dask_edges_with_pandas_nodes = graphistry.nodes(
        pd.DataFrame({"n": ["a", "b", "z"]}), "n"
    ).edges(pd.DataFrame({"s": ["a", "a"], "d": ["b", "b"]}), "s", "d")
    dask_edges_with_pandas_nodes._edges = FakeDaskFrame(
        dask_edges_with_pandas_nodes._edges
    )
    mixed = cugraph_plugin.to_cugraph_simple_graph(dask_edges_with_pandas_nodes)
    mixed_rows = mixed.frame.compute().set_index(["s", "d"])[mixed.edge_attr]
    assert mixed_rows.to_dict() == {("a", "b"): 2, ("z", "z"): 0}

    pandas_edges_with_dask_nodes = graphistry.nodes(
        pd.DataFrame({"n": ["a", "b", "z"]}), "n"
    ).edges(pd.DataFrame({"s": ["a", "a"], "d": ["b", "b"]}), "s", "d")
    pandas_edges_with_dask_nodes._nodes = FakeDaskFrame(
        pandas_edges_with_dask_nodes._nodes
    )
    mixed = cugraph_plugin.to_cugraph_simple_graph(pandas_edges_with_dask_nodes)
    mixed_rows = mixed.frame.set_index(["s", "d"])[mixed.edge_attr]
    assert mixed_rows.to_dict() == {("a", "b"): 2, ("z", "z"): 0}

    single_machine = graphistry.nodes(
        pd.DataFrame({"n": ["a", "b", "z"]}), "n"
    ).edges(pd.DataFrame({"s": ["a"], "d": ["b"]}), "s", "d")
    single_machine._nodes = FakeDaskFrame(single_machine._nodes)
    unweighted = cugraph_plugin.to_cugraph_simple_graph(
        single_machine, multiplicity="drop"
    )
    assert unweighted.edge_attr is None
    assert unweighted.nodes == ["a", "b", "z"]


def test_cpu_pagerank_graph_builders_preserve_arcs_isolates_and_errors(monkeypatch):
    cugraph_plugin, _, FakeDaskFrame = _install_cpu_cugraph_fakes(monkeypatch)
    graph = graphistry.nodes(pd.DataFrame({"n": ["a", "b", "z"]}), "n").edges(
        pd.DataFrame({"s": ["a", "a"], "d": ["b", "b"]}), "s", "d"
    )
    pagerank = cugraph_plugin.to_cugraph_arc_graph(graph, directed=False)
    rows = pagerank.frame.set_index(["s", "d"])[pagerank.edge_attr]
    assert rows.to_dict() == {("a", "b"): 2, ("b", "a"): 2, ("z", "z"): 0}

    collision = graphistry.edges(
        pd.DataFrame({"__graphistry_arc_weight__": ["a"], "d": ["b"]}),
        "__graphistry_arc_weight__",
        "d",
    )
    assert cugraph_plugin.to_cugraph_arc_graph(collision).edge_attr == (
        "__graphistry_arc_weight___"
    )
    with pytest.raises(ValueError, match="requires source and destination"):
        unbound = graphistry.edges(graph._edges)
        cugraph_plugin.to_cugraph_arc_graph(unbound)
    with pytest.raises(ValueError, match='kind="Graph" or "MultiGraph"'):
        cugraph_plugin.to_cugraph_arc_graph(graph, kind="BiPartiteGraph")

    graph._edges = FakeDaskFrame(graph._edges)
    graph._nodes = FakeDaskFrame(graph._nodes)
    dask_graph = cugraph_plugin.to_cugraph_arc_graph(graph, directed=False)
    dask_rows = dask_graph.frame.compute().set_index(["s", "d"])[dask_graph.edge_attr]
    assert dask_rows.to_dict() == rows.to_dict()


def test_cpu_cugraph_dispatch_and_multigpu_output_contract(monkeypatch):
    cugraph_plugin, FakeGraph, FakeDaskFrame = _install_cpu_cugraph_fakes(monkeypatch)
    graph = graphistry.edges(pd.DataFrame({"s": ["a"], "d": ["b"]}), "s", "d")
    cugraph_plugin.compute_cugraph_core(
        graph, "pagerank", params={}, kind="BiPartiteGraph"
    )

    weighted = graph.bind(edge_weight="w").edges(
        pd.DataFrame({"s": ["a"], "d": ["b"], "w": [2.0]}), "s", "d"
    )
    graph_object = cugraph_plugin.to_cugraph(weighted, kind="BiPartiteGraph")
    assert graph_object.directed is True
    assert graph_object.edge_attr == "w"
    assert graph_object.frame.to_dict("records") == [{"s": "a", "d": "b", "w": 2.0}]
    weighted_result = cugraph_plugin.compute_cugraph_core(
        weighted, "pagerank", params={}, kind="BiPartiteGraph"
    )
    assert weighted_result._nodes.set_index("id")["pagerank"].to_dict() == {
        "a": 0.4, "b": 0.6,
    }

    graph._cugraph_projection_cache = {}

    selected_builders = []

    def builder_spy(name):
        def capture(current, **kwargs):
            selected_builders.append((name, current, kwargs))
            return graph_object

        return capture

    monkeypatch.setattr(
        cugraph_plugin, "to_cugraph_simple_graph", builder_spy("simple")
    )
    monkeypatch.setattr(
        cugraph_plugin,
        "to_cugraph_arc_graph",
        builder_spy("pagerank"),
    )
    monkeypatch.setattr(cugraph_plugin, "to_cugraph", builder_spy("generic"))
    cugraph_plugin.compute_cugraph_core(
        graph, "pagerank", params={}, kind="BiPartiteGraph"
    )
    assert selected_builders == [
        ("generic", graph, {"kind": "BiPartiteGraph", "directed": True})
    ]

    first_builders = list(selected_builders)
    cugraph_plugin.compute_cugraph_core(
        graph, "pagerank", params={}, kind="BiPartiteGraph"
    )
    assert selected_builders == first_builders
    graph.reset_caches()
    cugraph_plugin.compute_cugraph_core(
        graph, "pagerank", params={}, kind="BiPartiteGraph"
    )
    assert len(selected_builders) == len(first_builders) + 1

    selected_builders.clear()
    cugraph_plugin.compute_cugraph_core(
        graph, "pagerank", params={}, kind="Graph"
    )
    assert selected_builders == [("pagerank", graph, {"directed": True, "kind": "Graph"})]

    routed = {}
    def record_builder(current, **kwargs):
        routed["call"] = (current, kwargs)
        return graph_object

    import sys
    monkeypatch.setattr(cugraph_plugin, "to_cugraph", record_builder)
    def betweenness_sentinel(current, **kwargs):
        raise RuntimeError("algorithm reached")

    monkeypatch.setattr(
        sys.modules["cugraph"], "betweenness_centrality", betweenness_sentinel,
        raising=False,
    )
    with pytest.raises(RuntimeError, match="algorithm reached"):
        cugraph_plugin.compute_cugraph_core(
            graph, "betweenness_centrality", params={}, kind="MultiGraph"
        )
    assert routed["call"] == (graph, {"kind": "MultiGraph", "directed": True})

    multi_gpu = FakeGraph()
    multi_gpu.multi_gpu = True
    with pytest.raises(NotImplementedError, match="does not support betweenness"):
        cugraph_plugin.compute_cugraph_core(
            graph, "betweenness_centrality", params={}, G=multi_gpu
        )

    import sys
    from types import ModuleType

    cugraph_dask = ModuleType("cugraph.dask")
    cugraph_dask.__path__ = []
    cugraph_dask.pagerank = lambda _g, **_params: FakeDaskFrame(
        {"vertex": ["a", "b"], "pagerank": [0.25, 0.75]}
    )
    cugraph_dask.betweenness_centrality = lambda _g, **_params: FakeDaskFrame(
        {"vertex": ["a", "b"], "betweenness_centrality": [0.2, 0.8]}
    )
    sys.modules["cugraph"].dask = cugraph_dask
    monkeypatch.setitem(sys.modules, "cugraph.dask", cugraph_dask)
    multi_gpu = FakeGraph()
    multi_gpu.multi_gpu = True
    result = cugraph_plugin.compute_cugraph_core(
        graph, "pagerank", out_col="rank", params={}, G=multi_gpu
    )
    assert result._node == "id"
    assert result._nodes.set_index("id")["rank"].to_dict() == {
        "a": 0.25, "b": 0.75,
    }
    betweenness = cugraph_plugin.compute_cugraph_core(
        graph, "betweenness_centrality", out_col="bc", params={}, G=multi_gpu
    )
    assert betweenness._nodes.set_index("id")["bc"].to_dict() == {
        "a": 0.2, "b": 0.8,
    }


def test_cugraph_projection_cache_hits_and_invalidates():
    from graphistry.plugins.cugraph import _get_or_build_cugraph_projection

    edges = pd.DataFrame({"s": [0], "d": [1]})
    graph = graphistry.edges(edges, "s", "d")
    calls = []

    def builder():
        calls.append(len(calls))
        return object()

    graph._cugraph_projection_cache = {}
    first = _get_or_build_cugraph_projection(graph, "generic", "Graph", True, builder)
    assert _get_or_build_cugraph_projection(graph, "generic", "Graph", True, builder) is first
    assert calls == [0]

    rebound = graph.bind(edge_weight="w")
    assert rebound._cugraph_projection_cache is None
    assert _get_or_build_cugraph_projection(rebound, "generic", "Graph", True, builder) is not first
    assert calls == [0, 1]

    nodes = pd.DataFrame({"id": [0, 1]})
    node_changed = graph.nodes(nodes, "id")
    assert node_changed._cugraph_projection_cache is None
    assert _get_or_build_cugraph_projection(node_changed, "generic", "Graph", True, builder) is not first
    assert calls == [0, 1, 2]

    edge_changed = graph.edges(pd.DataFrame({"s": [0], "d": [1]}), "s", "d")
    assert edge_changed._cugraph_projection_cache is None
    assert _get_or_build_cugraph_projection(edge_changed, "generic", "Graph", True, builder) is not first
    assert calls == [0, 1, 2, 3]


def test_cugraph_projection_derived_copy_does_not_retain_projection():
    edges = pd.DataFrame({"s": [0], "d": [1]})
    graph = graphistry.edges(edges, "s", "d")
    projection = object()
    graph._cugraph_projection_cache = {
        ("key",): (edges, None, projection)
    }

    edge_changed = graph.edges(pd.DataFrame({"s": [0], "d": [1]}), "s", "d")

    assert edge_changed._cugraph_projection_cache is None
    assert graph._cugraph_projection_cache == {("key",): (edges, None, projection)}


def test_cugraph_projection_bypasses_dask_like_frames():
    from types import SimpleNamespace

    from graphistry.plugins.cugraph import _get_or_build_cugraph_projection

    class DaskEdges:
        def __len__(self):
            raise AssertionError("cugraph projection cache called len()")

    graph = SimpleNamespace(
        _source="s",
        _destination="d",
        _edge_weight=None,
        _edges=DaskEdges(),
        _node=None,
        _nodes=None,
        _cugraph_projection_cache={"key": "cached"},
    )
    calls = []

    def builder():
        calls.append(len(calls))
        return "projection"

    result = _get_or_build_cugraph_projection(graph, "generic", "Graph", True, builder)
    assert result == "projection"
    assert calls == [0]
    assert graph._cugraph_projection_cache == {"key": "cached"}


@pytest.mark.skipif(not test_cugraph, reason="Requires TEST_CUGRAPH=1")
def test_to_cugraph_simple_graph_preserves_parallel_edge_counts_on_gpu():
    """Verify the simple-graph builder with real cuDF/cuGraph, not only doubles."""
    cudf = pytest.importorskip("cudf")
    cugraph_plugin = pytest.importorskip("graphistry.plugins.cugraph")

    g = graphistry.edges(
        cudf.DataFrame({"s": [0, 0, 1, 2, 2], "d": [1, 1, 0, 2, 2]}),
        "s",
        "d",
    )
    directed = cugraph_plugin.to_cugraph_simple_graph(g)
    directed_rows = directed.view_edge_list().to_pandas()
    directed_weight = next(column for column in directed_rows if column not in ("s", "d"))
    assert directed_rows.set_index(["s", "d"])[directed_weight].to_dict() == {
        (0, 1): 2,
        (1, 0): 1,
        (2, 2): 2,
    }

    undirected = cugraph_plugin.to_cugraph_simple_graph(
        g, directed=False, self_loops="single"
    )
    undirected_rows = undirected.view_edge_list().to_pandas()
    undirected_weight = next(column for column in undirected_rows if column not in ("s", "d"))
    assert undirected_rows.set_index(["s", "d"])[undirected_weight].to_dict() == {
        (0, 1): 3,
        (2, 2): 1,
    }
