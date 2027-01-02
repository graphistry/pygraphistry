from graphistry.tests.gpu_lanes import CUDF_LANE
import logging, os, pandas as pd, pytest, warnings
from contextlib import contextmanager
from graphistry.compute import ComputeMixin
from graphistry.Engine import Engine
from graphistry.layout.gib.partitioned_layout import partitioned_layout
from graphistry.layout.gib.treemap import treemap
from graphistry.layouts import LayoutsMixin
from graphistry.plotter import PlotterBase
from graphistry.tests.common import NoAuthTestCase
logger = logging.getLogger()
logger.setLevel(logging.DEBUG)


test_cudf = CUDF_LANE


# nodes 0-2: connected triangle; 3-4: connected pair; 5: singleton; 6-8: edgeless partition
MIXED_SIZES_NODES = {'id': [0, 1, 2, 3, 4, 5, 6, 7, 8], 'partition': [0, 0, 0, 1, 1, 2, 3, 3, 3]}
MIXED_SIZES_EDGES = {'s': [0, 1, 2, 3], 'd': [1, 2, 0, 4]}


NA_FILL_MESSAGE = 'filling layout-returned NAs as random'


@contextmanager
def capture_gib_layout_logs():
    """Collect partitioned_layout debug records so a pin can tell which branch positioned a node"""
    messages: list = []

    class _Collect(logging.Handler):
        def emit(self, record):
            messages.append(record.getMessage())

    target = logging.getLogger('graphistry.layout.gib.partitioned_layout')
    handler = _Collect()
    prior_level = target.level
    target.setLevel(logging.DEBUG)
    target.addHandler(handler)
    try:
        yield messages
    finally:
        target.removeHandler(handler)
        target.setLevel(prior_level)


def grid_layout(g):
    """Deterministic layout callable so pins do not depend on igraph/cugraph being installed"""
    n = g._nodes
    idx = n[g._node].astype('float64')
    return g.nodes(n.assign(x=idx % 3.0, y=idx // 3.0))


def partial_layout(g):
    """Layout callable leaving one x and one y unpositioned, exercising both NA-fill branches"""
    n = g._nodes
    idx = n[g._node].astype('float64')
    out = n.assign(x=idx % 3.0, y=idx // 3.0)
    ids = out[g._node]
    out['x'] = out['x'].where(ids != ids.iloc[0], float('nan'))
    out['y'] = out['y'].where(ids != ids.iloc[-1], float('nan'))
    return g.nodes(out)


class LG(LayoutsMixin):
    def __init__(self, *args, **kwargs):
        super().__init__()
        LayoutsMixin.__init__(self, *args, **kwargs)


class LGFull(LayoutsMixin, ComputeMixin, PlotterBase):
    def __init__(self, *args, **kwargs):
        print('LGFull init')
        super(LGFull, self).__init__(*args, **kwargs)
        PlotterBase.__init__(self, *args, **kwargs)
        ComputeMixin.__init__(self, *args, **kwargs)
        LayoutsMixin.__init__(self, *args, **kwargs)


class Test_gib(NoAuthTestCase):

    def test_gib_pd(self):
        try:
            import igraph
        except:
            return
        
        lg = LGFull()
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=FutureWarning)
            g = (
                lg
                .edges(
                    pd.DataFrame({
                        's': ['a', 'b', 'c', 'd', 'm', 'd1'],
                        'd': ['b', 'c', 'd', 'd', 'm', 'd2']
                    }),
                    's', 'd')
                .group_in_a_box_layout()
            )
        assert isinstance(g._nodes, pd.DataFrame)
        assert isinstance(g._edges, pd.DataFrame)
        assert 'x' in g._nodes
        assert 'y' in g._nodes
        assert not g._nodes.x.isna().any()
        assert not g._nodes.y.isna().any()

    @pytest.mark.skipif(
        not (CUDF_LANE),
        reason="cudf tests need TEST_CUDF=1")
    def test_gib_cudf(self):
        import cudf

        lg = LGFull()
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=FutureWarning)
            g = (
                lg
                .edges(
                    cudf.DataFrame({
                        's': ['a', 'b', 'c', 'd', 'm', 'd1'],
                        'd': ['b', 'c', 'd', 'd', 'm', 'd2']
                    }),
                    's', 'd')
                .group_in_a_box_layout()
            )
        print('g ::', type(g))
        print('g._nodes ::', type(g._nodes))
        print('g._edges ::', type(g._edges))
        assert isinstance(g._nodes, cudf.DataFrame)
        assert isinstance(g._edges, cudf.DataFrame)
        assert 'x' in g._nodes
        assert 'y' in g._nodes
        assert not g._nodes.x.isna().any()
        assert not g._nodes.y.isna().any()

    def test_circle_layout_with_partition_pd(self):
        """Test circle_layout with partition_by parameter (pandas) - tests the fixed code path"""
        lg = LGFull()

        # Create nodes with partition assignments
        nodes = pd.DataFrame({
            'id': [0, 1, 2, 3, 4],
            'partition': [0, 0, 1, 1, 1],
            'x': [0.0, 1.0, 2.0, 3.0, 4.0],
            'y': [0.0, 1.0, 2.0, 3.0, 4.0]
        })

        edges = pd.DataFrame({'src': [0], 'dst': [1]})

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=FutureWarning)
            g = lg.nodes(nodes, 'id').edges(edges, 'src', 'dst')

            # Compute bounding boxes per partition
            groupby_partition = g._nodes.groupby('partition')
            min_x = groupby_partition['x'].min().reset_index()
            max_x = groupby_partition['x'].max().reset_index()
            min_y = groupby_partition['y'].min().reset_index()
            max_y = groupby_partition['y'].max().reset_index()

            bounding_boxes = pd.DataFrame({
                'partition_key': min_x['partition'],
                'cx': (min_x['x'] + max_x['x']) * 0.5,
                'cy': (min_y['y'] + max_y['y']) * 0.5,
                'w': max_x['x'] - min_x['x'],
                'h': max_y['y'] - min_y['y']
            })

            # This calls circle_layout with partition_by, which triggers the fixed code path
            result = g.circle_layout(
                bounding_box=bounding_boxes,
                partition_by='partition',
                engine='pandas'
            )

        assert isinstance(result._nodes, pd.DataFrame)
        assert 'x' in result._nodes
        assert 'y' in result._nodes
        assert not result._nodes.x.isna().any(), "circle_layout produced NaN x coordinates"
        assert not result._nodes.y.isna().any(), "circle_layout produced NaN y coordinates"
        assert len(result._nodes) == 5

    def test_gib_pd_with_partitions(self):
        """Test group_in_a_box_layout with multiple communities - tests full integration path"""
        try:
            import igraph
        except:
            return

        lg = LGFull()

        # Create a graph with distinct communities that will trigger partitioning
        # Community 0: nodes a, b, c
        # Community 1: nodes d, e, f
        edges = pd.DataFrame({
            's': ['a', 'b', 'c', 'a', 'b', 'd', 'e', 'f', 'd', 'e'],
            'd': ['b', 'c', 'a', 'c', 'a', 'e', 'f', 'd', 'f', 'd']
        })

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=FutureWarning)
            # group_in_a_box_layout uses community detection and internally calls
            # circle_layout with partition_by, triggering the fixed code path
            g = (
                lg
                .edges(edges, 's', 'd')
                .group_in_a_box_layout()
            )

        assert isinstance(g._nodes, pd.DataFrame)
        assert isinstance(g._edges, pd.DataFrame)
        assert 'x' in g._nodes
        assert 'y' in g._nodes
        assert not g._nodes.x.isna().any(), "group_in_a_box_layout produced NaN x coordinates"
        assert not g._nodes.y.isna().any(), "group_in_a_box_layout produced NaN y coordinates"
        # Should have 6 unique nodes
        assert len(g._nodes) == 6

    @pytest.mark.skipif(
        not (CUDF_LANE),
        reason="cudf tests need TEST_CUDF=1")
    def test_circle_layout_with_partition_cudf(self):
        """Test circle_layout with partition_by parameter (cuDF) - tests the fixed code path for GPU"""
        import cudf

        lg = LGFull()

        # Create nodes with partition assignments
        nodes = cudf.DataFrame({
            'id': [0, 1, 2, 3, 4],
            'partition': [0, 0, 1, 1, 1],
            'x': [0.0, 1.0, 2.0, 3.0, 4.0],
            'y': [0.0, 1.0, 2.0, 3.0, 4.0]
        })

        edges = cudf.DataFrame({'src': [0], 'dst': [1]})

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=FutureWarning)
            g = lg.nodes(nodes, 'id').edges(edges, 'src', 'dst')

            # Compute bounding boxes per partition
            groupby_partition = g._nodes.groupby('partition')
            min_x = groupby_partition['x'].min().reset_index()
            max_x = groupby_partition['x'].max().reset_index()
            min_y = groupby_partition['y'].min().reset_index()
            max_y = groupby_partition['y'].max().reset_index()

            bounding_boxes = cudf.DataFrame({
                'partition_key': min_x['partition'],
                'cx': (min_x['x'] + max_x['x']) * 0.5,
                'cy': (min_y['y'] + max_y['y']) * 0.5,
                'w': max_x['x'] - min_x['x'],
                'h': max_y['y'] - min_y['y']
            })

            # This calls circle_layout with partition_by, which triggers the fixed code path
            # The fix replaced groupby.transform('size') with groupby.size() + map()
            result = g.circle_layout(
                bounding_box=bounding_boxes,
                partition_by='partition',
                engine='cudf'
            )

        assert isinstance(result._nodes, cudf.DataFrame)
        assert 'x' in result._nodes
        assert 'y' in result._nodes
        assert not result._nodes.x.isna().any(), "circle_layout produced NaN x coordinates"
        assert not result._nodes.y.isna().any(), "circle_layout produced NaN y coordinates"
        assert len(result._nodes) == 5

    def test_gib_node_id_multiset_preserved_on_mixed_partition_sizes(self):
        lg = LGFull()
        nodes = pd.DataFrame(MIXED_SIZES_NODES)
        edges = pd.DataFrame(MIXED_SIZES_EDGES)

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=FutureWarning)
            g = (
                lg
                .nodes(nodes, 'id')
                .edges(edges, 's', 'd')
                .group_in_a_box_layout(layout_alg=grid_layout)
            )

        assert sorted(g._nodes['id'].to_numpy().tolist()) == sorted(nodes['id'].tolist())
        assert int(g._nodes['id'].duplicated().sum()) == 0
        assert not g._nodes.x.isna().any()
        assert not g._nodes.y.isna().any()

    def test_gib_node_id_multiset_preserved_on_edgeless_graph(self):
        lg = LGFull()
        nodes = pd.DataFrame({'id': [0, 1, 2, 5], 'partition': [0, 1, 2, 3]})
        edges = pd.DataFrame({'s': pd.Series([], dtype='int64'), 'd': pd.Series([], dtype='int64')})

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=FutureWarning)
            g = (
                lg
                .nodes(nodes, 'id')
                .edges(edges, 's', 'd')
                .group_in_a_box_layout(layout_alg=grid_layout)
            )

        assert sorted(g._nodes['id'].to_numpy().tolist()) == [0, 1, 2, 5]
        assert int(g._nodes['id'].duplicated().sum()) == 0

    def test_gib_node_id_multiset_preserved_with_default_layout(self):
        pytest.importorskip('igraph')
        lg = LGFull()
        nodes = pd.DataFrame({'id': [0, 1, 2, 3, 4, 5, 6, 7, 8]})
        edges = pd.DataFrame({'s': [0, 1, 2, 3, 4, 5, 6], 'd': [1, 2, 0, 4, 5, 3, 7]})

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=FutureWarning)
            g = (
                lg
                .nodes(nodes, 'id')
                .edges(edges, 's', 'd')
                .group_in_a_box_layout()
            )

        assert sorted(g._nodes['id'].to_numpy().tolist()) == sorted(nodes['id'].tolist())
        assert int(g._nodes['id'].duplicated().sum()) == 0
        assert not g._nodes.x.isna().any()
        assert not g._nodes.y.isna().any()

    def test_gib_unpositioned_nodes_filled_instead_of_asserting(self):
        lg = LGFull()
        # every partition has 3 connected nodes, so the small-partition branches stay out of this pin
        nodes = pd.DataFrame({'id': [0, 1, 2, 3, 4, 5], 'partition': [0, 0, 0, 1, 1, 1]})
        edges = pd.DataFrame({'s': [0, 1, 2, 3, 4, 5], 'd': [1, 2, 0, 4, 5, 3]})

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=FutureWarning)
            g = (
                lg
                .nodes(nodes, 'id')
                .edges(edges, 's', 'd')
                .group_in_a_box_layout(layout_alg=partial_layout)
            )

        assert len(g._nodes) == 6
        assert not g._nodes.x.isna().any()
        assert not g._nodes.y.isna().any()

    def test_gib_keeps_the_users_type_column(self):
        from graphistry.layout.gib.partitioned_layout import partitioned_layout
        from graphistry.layout.gib.treemap import treemap

        types = ["a", "a", "a", "b", "b", "c", "d", "d", "d"]
        nodes = pd.DataFrame(MIXED_SIZES_NODES).assign(type=types)
        g = LGFull().nodes(nodes, "id").edges(pd.DataFrame(MIXED_SIZES_EDGES), "s", "d")

        for key in ["type", "partition"]:
            bulk = g.group_in_a_box_layout(partition_key=key, layout_alg=grid_layout, engine="pandas")
            offsets = treemap(g, x=0, y=0, w=None, h=None, partition_key=key, engine=Engine.PANDAS)
            non_bulk = partitioned_layout(
                g, partition_offsets=offsets, layout_alg=grid_layout, partition_key=key, bulk_mode=False, engine=Engine.PANDAS,
            )
            for out in [bulk, non_bulk]:
                result = out._nodes.sort_values("id")
                assert result["type"].tolist() == types
                assert not result[["x", "y"]].isna().any().any()

    def test_partitioned_layout_non_bulk_records_the_layout_as_type(self):
        from graphistry.layout.gib.partitioned_layout import partitioned_layout
        from graphistry.layout.gib.treemap import treemap

        nodes = pd.DataFrame(MIXED_SIZES_NODES)
        g = LGFull().nodes(nodes, "id").edges(pd.DataFrame(MIXED_SIZES_EDGES), "s", "d")
        offsets = treemap(g, x=0, y=0, w=None, h=None, partition_key="partition", engine=Engine.PANDAS)
        out = partitioned_layout(
            g, partition_offsets=offsets, layout_alg=grid_layout, partition_key="partition", bulk_mode=False,
            engine=Engine.PANDAS,
        )
        types = out._nodes.set_index("id")["type"]
        assert types[0] == "custom"
        assert types[5] == "singleton"

    def test_partitioned_layout_non_bulk_positions_edgeless_partitions_on_both_axes(self):
        from graphistry.layout.gib.partitioned_layout import partitioned_layout
        from graphistry.layout.gib.treemap import treemap

        lg = LGFull()
        # partition 0 is a connected pair, partition 1 is a 3-node edgeless group
        nodes = pd.DataFrame({'id': [0, 1, 2, 3, 4], 'partition': [0, 0, 1, 1, 1]})
        edges = pd.DataFrame({'s': [0], 'd': [1]})

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=FutureWarning)
            g = lg.nodes(nodes, 'id').edges(edges, 's', 'd')
            offsets = treemap(g, x=0, y=0, w=None, h=None, partition_key='partition', engine=Engine.PANDAS)
            with capture_gib_layout_logs() as messages:
                out = partitioned_layout(
                    g,
                    partition_offsets=offsets,
                    partition_key='partition',
                    bulk_mode=False,
                    engine=Engine.PANDAS,
                )

        assert sorted(out._nodes['id'].to_numpy().tolist()) == [0, 1, 2, 3, 4]
        assert int(out._nodes['id'].duplicated().sum()) == 0
        assert not out._nodes.x.isna().any()
        assert not out._nodes.y.isna().any()
        # the edgeless branch must position both axes itself, not lean on the NA backstop
        assert [m for m in messages if 'edgeless-community' in m], messages
        assert not [m for m in messages if NA_FILL_MESSAGE in m], messages

    @pytest.mark.skipif(
        not (CUDF_LANE),
        reason="cudf tests need TEST_CUDF=1")
    def test_gib_cudf_node_id_multiset_preserved_on_mixed_partition_sizes(self):
        import cudf

        lg = LGFull()
        nodes = cudf.DataFrame(MIXED_SIZES_NODES)
        edges = cudf.DataFrame(MIXED_SIZES_EDGES)

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=FutureWarning)
            g = (
                lg
                .nodes(nodes, 'id')
                .edges(edges, 's', 'd')
                .group_in_a_box_layout(layout_alg=grid_layout, engine='cudf')
            )

        assert isinstance(g._nodes, cudf.DataFrame)
        assert sorted(g._nodes['id'].to_arrow().to_pylist()) == sorted(MIXED_SIZES_NODES['id'])
        assert int(g._nodes['id'].duplicated().sum()) == 0
        assert not g._nodes.x.isna().any()
        assert not g._nodes.y.isna().any()

    @pytest.mark.skipif(
        not (CUDF_LANE),
        reason="cudf tests need TEST_CUDF=1")
    def test_gib_cudf_unpositioned_nodes_filled_instead_of_asserting(self):
        import cudf

        lg = LGFull()
        nodes = cudf.DataFrame({'id': [0, 1, 2, 3, 4, 5], 'partition': [0, 0, 0, 1, 1, 1]})
        edges = cudf.DataFrame({'s': [0, 1, 2, 3, 4, 5], 'd': [1, 2, 0, 4, 5, 3]})

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=FutureWarning)
            g = (
                lg
                .nodes(nodes, 'id')
                .edges(edges, 's', 'd')
                .group_in_a_box_layout(layout_alg=partial_layout, engine='cudf')
            )

        assert len(g._nodes) == 6
        assert not g._nodes.x.isna().any()
        assert not g._nodes.y.isna().any()

    @pytest.mark.skipif(
        not (CUDF_LANE),
        reason="cudf tests need TEST_CUDF=1")
    def test_gib_cudf_with_partitions(self):
        """Test group_in_a_box_layout on GPU with multiple communities - tests full integration path"""
        import cudf
        try:
            import igraph
        except:
            pytest.skip("igraph not available")

        lg = LGFull()

        # Create a graph with distinct communities that will trigger partitioning
        # Community 0: nodes a, b, c
        # Community 1: nodes d, e, f
        edges = cudf.DataFrame({
            's': ['a', 'b', 'c', 'a', 'b', 'd', 'e', 'f', 'd', 'e'],
            'd': ['b', 'c', 'a', 'c', 'a', 'e', 'f', 'd', 'f', 'd']
        })

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=FutureWarning)
            # group_in_a_box_layout uses community detection and internally calls
            # circle_layout with partition_by, triggering the fixed code path
            g = (
                lg
                .edges(edges, 's', 'd')
                .group_in_a_box_layout()
            )

        assert isinstance(g._nodes, cudf.DataFrame)
        assert isinstance(g._edges, cudf.DataFrame)
        assert 'x' in g._nodes
        assert 'y' in g._nodes
        assert not g._nodes.x.isna().any(), "group_in_a_box_layout produced NaN x coordinates"
        assert not g._nodes.y.isna().any(), "group_in_a_box_layout produced NaN y coordinates"
        # Should have 6 unique nodes
        assert len(g._nodes) == 6


@pytest.mark.parametrize('keys', [
    ['p', 'p', None, None, 'q', 'q'],
    [1.0, 1.0, float('nan'), float('nan'), 2.0, 2.0],
    ['p', 'p', 'p', None, 'q', 'q'],
    [None] * 6,
    pd.array([1, 1, None, None, 2, 2], dtype='Int64'),
    pd.Categorical(['p', 'p', None, None, 'q', 'q']),
], ids=['str', 'float', 'single_missing', 'all_missing', 'nullable_int', 'category'])
def test_gib_places_nodes_with_a_missing_partition_key(keys):
    pytest.importorskip('igraph')
    nodes = pd.DataFrame({'id': list('abcdef'), 'k': keys})
    edges = pd.DataFrame({'s': list('abcde'), 'd': list('bcdef')})
    g = LGFull().nodes(nodes, 'id').edges(edges, 's', 'd')

    out = g.group_in_a_box_layout(partition_key='k', engine='cpu')

    assert sorted(out._nodes['id']) == list('abcdef')
    assert out._nodes[['x', 'y']].notna().all().all()


@pytest.mark.parametrize('bulk_mode', [True, False])
def test_partitioned_layout_keeps_nodes_with_a_missing_partition_key(bulk_mode):
    pytest.importorskip('igraph')
    nodes = pd.DataFrame({'id': range(6), 'k': ['p', 'p', 'p', None, None, None]})
    edges = pd.DataFrame({'s': [0, 1, 3, 4], 'd': [1, 2, 4, 5]})
    g = LGFull().nodes(nodes, 'id').edges(edges, 's', 'd')

    out = partitioned_layout(g, treemap(g, partition_key='k'), partition_key='k', bulk_mode=bulk_mode)

    assert sorted(out._nodes['id']) == list(range(6))
    assert out._nodes[['x', 'y']].notna().all().all()


@pytest.mark.parametrize('bulk_mode', [True, False])
def test_partitioned_layout_keeps_large_nullable_ids_apart(bulk_mode):
    big = 2**53
    nodes = pd.DataFrame({'id': range(6), 'k': pd.array([big, big + 1, None] * 2, dtype='Int64')})
    g = LGFull().nodes(nodes, 'id').edges(pd.DataFrame({'s': [0, 1, 2], 'd': [3, 4, 5]}), 's', 'd')

    def by_row(sub):
        x = (sub._nodes['id'] // 3).astype('float32')
        return sub.nodes(sub._nodes.assign(x=x, y=-x))

    offsets = treemap(g, partition_key='k')
    out = partitioned_layout(g, offsets, partition_key='k', layout_alg=by_row, bulk_mode=bulk_mode)

    assert len(offsets['x']) == 3
    placed = out._nodes.sort_values('id')
    assert placed[['x', 'y']].notna().all().all()
    for i, key in enumerate([big, big + 1, pd.NA]):
        box = {prop: by_id[key] for prop, by_id in offsets.items()}
        group = placed.iloc[[i, i + 3]]
        assert group['x'].between(box['x'] - 1e-3, box['x'] + box['dx'] + 1e-3).all()
        assert (-group['y']).between(box['y'] - 1e-3, box['y'] + box['dy'] + 1e-3).all()

