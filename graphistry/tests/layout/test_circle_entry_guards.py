"""Entry guards for circle_layout: edge-only graphs, missing positions, duplicate
bounding_box partition keys, null partition keys (#1968)."""
from graphistry.tests.gpu_lanes import CUDF_LANE

import os

import pandas as pd
import pytest

import graphistry
from graphistry.Engine import Engine
from graphistry.compute.exceptions import GFQLCallExecutionError
from graphistry.compute.gfql.call.executor import execute_call

TRIANGLE_EDGES = pd.DataFrame({'s': [0, 1, 2], 'd': [1, 2, 0]})
PARTITIONED_EDGES = pd.DataFrame({'s': [0, 1, 2, 3], 'd': [1, 2, 0, 0]})
PARTITIONED_NODES = pd.DataFrame({'id': [0, 1, 2, 3], 'p': ['a', 'a', 'b', 'b']})
BOUNDING_BOX_AB = pd.DataFrame({
    'partition_key': ['a', 'b'],
    'cx': [0., 100.],
    'cy': [0., 100.],
    'w': [10., 10.],
    'h': [10., 10.],
})


def _partitioned_graph() -> graphistry.Plottable:
    return graphistry.edges(PARTITIONED_EDGES, 's', 'd').nodes(PARTITIONED_NODES, 'id')


def test_edge_only_graph_materializes_nodes() -> None:
    g = graphistry.edges(TRIANGLE_EDGES, 's', 'd').circle_layout(bounding_box=(0, 0, 10, 10))
    assert len(g._nodes) == 3
    assert 'x' in g._nodes.columns and 'y' in g._nodes.columns
    assert not g._nodes['x'].isna().any()


def test_nodes_without_node_binding_counts_the_materialized_nodes() -> None:
    n = pd.DataFrame({'id': [0, 1]})
    g = graphistry.edges(TRIANGLE_EDGES, 's', 'd').nodes(n).circle_layout(bounding_box=(0, 0, 10, 10))
    assert len(g._nodes) == 3
    assert not g._nodes['x'].isna().any()


def test_no_bounding_box_without_positions_raises_value_error() -> None:
    n = pd.DataFrame({'id': [0, 1, 2]})
    g = graphistry.edges(TRIANGLE_EDGES, 's', 'd').nodes(n, 'id')
    with pytest.raises(ValueError, match='requires either bounding_box= or existing x/y node positions'):
        g.circle_layout()


def test_no_bounding_box_with_positions_still_works() -> None:
    n = pd.DataFrame({'id': [0, 1, 2], 'x': [0., 1., 2.], 'y': [0., 1., 2.]})
    g = graphistry.edges(TRIANGLE_EDGES, 's', 'd').nodes(n, 'id').circle_layout()
    assert len(g._nodes) == 3


def test_duplicate_bounding_box_partition_keys_raise_value_error() -> None:
    bb = pd.DataFrame({
        'partition_key': ['a', 'a', 'b', 'b'],
        'cx': [0., 5., 100., 105.],
        'cy': [0., 0., 100., 100.],
        'w': [10.] * 4,
        'h': [10.] * 4,
    })
    with pytest.raises(ValueError, match=r"duplicate partition_key values: \['a', 'b'\]"):
        _partitioned_graph().circle_layout(partition_by='p', bounding_box=bb)


def test_unique_bounding_box_partition_keys_still_work() -> None:
    g = _partitioned_graph().circle_layout(partition_by='p', bounding_box=BOUNDING_BOX_AB)
    assert len(g._nodes) == 4
    assert not g._nodes['x'].isna().any()


def test_partitioned_bounding_box_with_colliding_node_columns() -> None:
    baseline = _partitioned_graph().circle_layout(partition_by='p', bounding_box=BOUNDING_BOX_AB)
    colliding_nodes = PARTITIONED_NODES.assign(
        cx=[999., 998., 997., 996.],
        cy=[-1., -2., -3., -4.],
        w=[50., 51., 52., 53.],
        h=[60., 61., 62., 63.],
    )
    g = (
        graphistry
        .edges(PARTITIONED_EDGES, 's', 'd')
        .nodes(colliding_nodes, 'id')
        .circle_layout(partition_by='p', bounding_box=BOUNDING_BOX_AB)
    )
    assert len(g._nodes) == 4
    pd.testing.assert_series_equal(g._nodes['x'], baseline._nodes['x'])
    pd.testing.assert_series_equal(g._nodes['y'], baseline._nodes['y'])
    for col in ('cx', 'cy', 'w', 'h'):
        pd.testing.assert_series_equal(g._nodes[col], colliding_nodes[col])


@pytest.mark.parametrize('partition_col', ['cx', 'cy', 'w', 'h'])
def test_partitioned_bounding_box_with_colliding_partition_by(partition_col: str) -> None:
    baseline = _partitioned_graph().circle_layout(partition_by='p', bounding_box=BOUNDING_BOX_AB)
    nodes = PARTITIONED_NODES.rename(columns={'p': partition_col})
    g = (
        graphistry
        .edges(PARTITIONED_EDGES, 's', 'd')
        .nodes(nodes, 'id')
        .circle_layout(partition_by=partition_col, bounding_box=BOUNDING_BOX_AB)
    )
    assert len(g._nodes) == 4
    pd.testing.assert_series_equal(g._nodes['x'], baseline._nodes['x'])
    pd.testing.assert_series_equal(g._nodes['y'], baseline._nodes['y'])
    pd.testing.assert_series_equal(g._nodes[partition_col], nodes[partition_col])


def test_partitioned_bounding_box_with_colliding_index_name() -> None:
    baseline = _partitioned_graph().circle_layout(partition_by='p', bounding_box=BOUNDING_BOX_AB)
    bb = BOUNDING_BOX_AB.set_index('partition_key', drop=False)
    g = _partitioned_graph().circle_layout(partition_by='p', bounding_box=bb)
    assert len(g._nodes) == 4
    pd.testing.assert_series_equal(g._nodes['x'], baseline._nodes['x'])
    pd.testing.assert_series_equal(g._nodes['y'], baseline._nodes['y'])


def test_duplicate_bounding_box_partition_keys_of_mixed_sortability_still_name_the_keys() -> None:
    bb = pd.DataFrame({
        'partition_key': ['a', 'a', 1, 1],
        'cx': [0., 1., 2., 3.],
        'cy': [0.] * 4,
        'w': [1.] * 4,
        'h': [1.] * 4,
    })
    with pytest.raises(ValueError, match=r"duplicate partition_key values: \[1, 'a'\]"):
        _partitioned_graph().circle_layout(partition_by='p', bounding_box=bb)


def test_bounding_box_frame_without_partition_by_raises_value_error() -> None:
    with pytest.raises(ValueError, match='requires partition_by='):
        _partitioned_graph().circle_layout(bounding_box=BOUNDING_BOX_AB)


def test_null_partition_key_names_the_partition_column() -> None:
    n = pd.DataFrame({'id': [0, 1, 2, 3], 'p': ['a', 'a', None, 'b']})
    g = graphistry.edges(PARTITIONED_EDGES, 's', 'd').nodes(n, 'id')
    with pytest.raises(ValueError, match=r"partition_by columns with nulls: \['p'\]"):
        g.circle_layout(partition_by='p', bounding_box=BOUNDING_BOX_AB)


def test_bounding_box_without_partition_key_column_raises_value_error() -> None:
    bb = pd.DataFrame({'cx': [0.], 'cy': [0.], 'w': [1.], 'h': [1.]})
    with pytest.raises(ValueError, match=r"missing columns \['partition_key'\]"):
        _partitioned_graph().circle_layout(partition_by='p', bounding_box=bb)


def test_bounding_box_without_extent_columns_raises_value_error() -> None:
    bb = pd.DataFrame({'partition_key': ['a', 'b'], 'cy': [0., 1.], 'w': [1., 1.], 'h': [1., 1.]})
    with pytest.raises(ValueError, match=r"missing columns \['cx'\]"):
        _partitioned_graph().circle_layout(partition_by='p', bounding_box=bb)


@pytest.mark.skipif(
    not (CUDF_LANE),
    reason="cudf tests need TEST_CUDF=1")
@pytest.mark.parametrize('partitioned', [False, True])
def test_cudf_positions_match_pandas(partitioned: bool) -> None:
    import cudf

    kwargs: dict = (
        {'partition_by': 'p', 'bounding_box': BOUNDING_BOX_AB} if partitioned
        else {'bounding_box': (0., 0., 10., 10.)}
    )
    g_pd = _partitioned_graph().circle_layout(**kwargs)

    gpu_kwargs = dict(kwargs)
    if partitioned:
        gpu_kwargs['bounding_box'] = cudf.from_pandas(BOUNDING_BOX_AB)
    g_gdf = (
        graphistry
        .edges(cudf.from_pandas(PARTITIONED_EDGES), 's', 'd')
        .nodes(cudf.from_pandas(PARTITIONED_NODES), 'id')
        .circle_layout(**gpu_kwargs)
    )

    assert isinstance(g_gdf._nodes, cudf.DataFrame)
    got = g_gdf._nodes.to_pandas().sort_values('id').reset_index(drop=True)
    want = g_pd._nodes.sort_values('id').reset_index(drop=True)
    pd.testing.assert_series_equal(got['x'], want['x'], check_dtype=False, rtol=1e-9)
    pd.testing.assert_series_equal(got['y'], want['y'], check_dtype=False, rtol=1e-9)


@pytest.mark.skipif(
    not (CUDF_LANE),
    reason="cudf tests need TEST_CUDF=1")
def test_cudf_duplicate_bounding_box_partition_keys_raise_value_error() -> None:
    import cudf

    bb = cudf.DataFrame({
        'partition_key': ['a', 'a', 'b', 'b'],
        'cx': [0., 5., 100., 105.],
        'cy': [0., 0., 100., 100.],
        'w': [10.] * 4,
        'h': [10.] * 4,
    })
    g = (
        graphistry
        .edges(cudf.from_pandas(PARTITIONED_EDGES), 's', 'd')
        .nodes(cudf.from_pandas(PARTITIONED_NODES), 'id')
    )
    with pytest.raises(ValueError, match=r"duplicate partition_key values: \['a', 'b'\]"):
        g.circle_layout(partition_by='p', bounding_box=bb)


@pytest.mark.skipif(
    not (CUDF_LANE),
    reason="cudf tests need TEST_CUDF=1")
def test_cudf_duplicate_bounding_box_partition_keys_of_mixed_sortability_still_name_the_keys() -> None:
    import cudf

    bb = cudf.DataFrame({
        'partition_key': ['a', 'a', None, None],
        'cx': [0., 1., 2., 3.],
        'cy': [0.] * 4,
        'w': [1.] * 4,
        'h': [1.] * 4,
    })
    g = (
        graphistry
        .edges(cudf.from_pandas(PARTITIONED_EDGES), 's', 'd')
        .nodes(cudf.from_pandas(PARTITIONED_NODES), 'id')
    )
    with pytest.raises(ValueError, match=r"duplicate partition_key values: \[None, 'a'\]"):
        g.circle_layout(partition_by='p', bounding_box=bb)


@pytest.mark.skipif(
    not (CUDF_LANE),
    reason="cudf tests need TEST_CUDF=1")
def test_cudf_edge_only_graph_materializes_nodes() -> None:
    import cudf

    g = graphistry.edges(cudf.from_pandas(TRIANGLE_EDGES), 's', 'd').circle_layout(bounding_box=(0, 0, 10, 10))
    assert isinstance(g._nodes, cudf.DataFrame)
    assert len(g._nodes) == 3
    assert not g._nodes['x'].isna().any()


@pytest.mark.skipif(
    not (CUDF_LANE),
    reason="cudf tests need TEST_CUDF=1")
def test_cudf_null_partition_key_names_the_partition_column() -> None:
    import cudf

    n = cudf.DataFrame({'id': [0, 1, 2, 3], 'p': ['a', 'a', None, 'b']})
    g = graphistry.edges(cudf.from_pandas(PARTITIONED_EDGES), 's', 'd').nodes(n, 'id')
    with pytest.raises(ValueError, match=r"partition_by columns with nulls: \['p'\]"):
        g.circle_layout(partition_by='p', bounding_box=cudf.from_pandas(BOUNDING_BOX_AB))


def test_gfql_call_surface_reports_the_missing_bounding_box() -> None:
    n = pd.DataFrame({'id': [0, 1, 2]})
    g = graphistry.edges(TRIANGLE_EDGES, 's', 'd').nodes(n, 'id')
    with pytest.raises(GFQLCallExecutionError, match='requires either bounding_box= or existing x/y node positions'):
        execute_call(g, 'circle_layout', {}, Engine.PANDAS)


def test_gfql_call_surface_lays_out_an_edge_only_graph() -> None:
    g = execute_call(
        graphistry.edges(TRIANGLE_EDGES, 's', 'd'),
        'circle_layout',
        {'bounding_box': [0, 0, 10, 10]},
        Engine.PANDAS,
    )
    assert len(g._nodes) == 3
    assert not g._nodes['x'].isna().any()
