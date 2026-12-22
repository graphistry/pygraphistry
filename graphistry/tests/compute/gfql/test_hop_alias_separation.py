import pandas as pd
import pytest

import graphistry
from graphistry import e_forward, n
from graphistry.compute.gfql.same_path_types import col, compare


def _make_chain_graph():
    nodes = pd.DataFrame({
        'id': ['a', 'b', 'c', 'd'],
        'score': [5, 0, 7, 3],
        'shop_tag': ['s0', 's1', 's2', 's3'],
    })
    edges = pd.DataFrame({
        's': ['a', 'b', 'c'],
        'd': ['b', 'c', 'd'],
        'weight': [10, 20, 30],
    })
    return graphistry.edges(edges, 's', 'd').nodes(nodes, 'id')


def _normalize_nodes(df: pd.DataFrame, alias_name: str) -> pd.DataFrame:
    out = df.rename(columns={alias_name: 'alias'}).sort_values('id').reset_index(drop=True)
    return out[sorted(out.columns)]


def _normalize_edges(df: pd.DataFrame, alias_name: str) -> pd.DataFrame:
    out = df.rename(columns={alias_name: 'alias'}).sort_values(['s', 'd']).reset_index(drop=True)
    return out[sorted(out.columns)]


@pytest.mark.parametrize('alias_name', ['hop_start', 'shop'])
def test_output_slice_invariant_to_hop_substring_node_alias(alias_name):
    g = _make_chain_graph()

    ref = g.gfql([
        n({'id': 'a'}, name='start'),
        e_forward(hops=3, output_min_hops=2, output_max_hops=3),
        n(),
    ])
    renamed = g.gfql([
        n({'id': 'a'}, name=alias_name),
        e_forward(hops=3, output_min_hops=2, output_max_hops=3),
        n(),
    ])

    ref_nodes = _normalize_nodes(ref._nodes, 'start')
    renamed_nodes = _normalize_nodes(renamed._nodes, alias_name)
    pd.testing.assert_frame_equal(renamed_nodes, ref_nodes, check_dtype=True)


@pytest.mark.parametrize('alias_name', ['hop_end', 'shop'])
def test_output_slice_invariant_to_hop_substring_end_node_alias(alias_name):
    g = _make_chain_graph()

    ref = g.gfql([
        n({'id': 'a'}, name='start'),
        e_forward(hops=3, output_min_hops=2, output_max_hops=3),
        n(name='end'),
    ])
    renamed = g.gfql([
        n({'id': 'a'}, name='start'),
        e_forward(hops=3, output_min_hops=2, output_max_hops=3),
        n(name=alias_name),
    ])

    ref_nodes = _normalize_nodes(ref._nodes, 'end')
    renamed_nodes = _normalize_nodes(renamed._nodes, alias_name)
    pd.testing.assert_frame_equal(renamed_nodes, ref_nodes, check_dtype=True)


@pytest.mark.parametrize('edge_alias', ['hop_edge', 'shop_edge'])
def test_output_slice_invariant_to_hop_substring_edge_alias(edge_alias):
    g = _make_chain_graph()

    ref = g.gfql([
        n({'id': 'a'}, name='start'),
        e_forward(hops=3, output_min_hops=2, output_max_hops=3, name='edge_role'),
        n(),
    ])
    renamed = g.gfql([
        n({'id': 'a'}, name='start'),
        e_forward(hops=3, output_min_hops=2, output_max_hops=3, name=edge_alias),
        n(),
    ])

    ref_edges = _normalize_edges(ref._edges, 'edge_role')
    renamed_edges = _normalize_edges(renamed._edges, edge_alias)
    pd.testing.assert_frame_equal(renamed_edges, ref_edges, check_dtype=True)


@pytest.mark.parametrize('alias_name', ['hop_start', 'shop'])
def test_explicit_hop_label_and_hop_substring_alias_coexist(alias_name):
    g = _make_chain_graph()

    ref = g.gfql([
        n({'id': 'a'}, name='start'),
        e_forward(
            hops=3,
            output_min_hops=2,
            output_max_hops=3,
            label_node_hops='dist',
            label_edge_hops='edge_dist',
        ),
        n(name='end'),
    ])
    renamed = g.gfql([
        n({'id': 'a'}, name=alias_name),
        e_forward(
            hops=3,
            output_min_hops=2,
            output_max_hops=3,
            label_node_hops='dist',
            label_edge_hops='edge_dist',
        ),
        n(name='end'),
    ])

    ref_nodes = _normalize_nodes(ref._nodes, 'start')
    renamed_nodes = _normalize_nodes(renamed._nodes, alias_name)
    pd.testing.assert_frame_equal(renamed_nodes, ref_nodes, check_dtype=True)
    assert 'dist' in renamed._nodes.columns
    assert 'edge_dist' in renamed._edges.columns


@pytest.mark.parametrize('alias_name', ['hop_start', 'shop'])
def test_ordinary_path_invariant_to_hop_substring_alias(alias_name):
    g = _make_chain_graph()

    ref = g.gfql([
        n({'id': 'a'}, name='start'),
        e_forward(hops=2),
        n(name='end'),
    ])
    renamed = g.gfql([
        n({'id': 'a'}, name=alias_name),
        e_forward(hops=2),
        n(name='end'),
    ])

    ref_nodes = _normalize_nodes(ref._nodes, 'start')
    renamed_nodes = _normalize_nodes(renamed._nodes, alias_name)
    pd.testing.assert_frame_equal(renamed_nodes, ref_nodes, check_dtype=True)


@pytest.mark.parametrize('alias_name', ['hop_start', 'shop'])
def test_where_output_slice_invariant_to_hop_substring_alias(alias_name):
    g = _make_chain_graph()

    ref = g.gfql(
        [
            n({'id': 'a'}, name='start'),
            e_forward(hops=3, output_min_hops=2, output_max_hops=3),
            n(name='end'),
        ],
        where=[compare(col('start', 'score'), '>', col('end', 'score'))],
    )
    renamed = g.gfql(
        [
            n({'id': 'a'}, name=alias_name),
            e_forward(hops=3, output_min_hops=2, output_max_hops=3),
            n(name='end'),
        ],
        where=[compare(col(alias_name, 'score'), '>', col('end', 'score'))],
    )

    ref_nodes = _normalize_nodes(ref._nodes, 'start')
    renamed_nodes = _normalize_nodes(renamed._nodes, alias_name)
    pd.testing.assert_frame_equal(renamed_nodes, ref_nodes, check_dtype=True)
