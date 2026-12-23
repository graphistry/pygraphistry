from typing import Optional

import pandas as pd
import pytest

import graphistry
from graphistry import e_forward, n
from graphistry.compute.gfql.same_path_types import col, compare


def _make_chain_graph(include_shop_payload: bool = False):
    node_data = {
        'id': ['a', 'b', 'c', 'd'],
        'score': pd.Series([5, 0, 7, 3], dtype='int64'),
        'note': pd.Series(['n0', None, 'n2', 'n3'], dtype='object'),
    }
    if include_shop_payload:
        node_data['shop_tag'] = pd.Series(['s0', None, 's2', 's3'], dtype='object')
    nodes = pd.DataFrame(node_data)
    edges = pd.DataFrame({
        's': ['a', 'b', 'c'],
        'd': ['b', 'c', 'd'],
        'weight': pd.Series([10, 20, 30], dtype='int64'),
    })
    return graphistry.edges(edges, 's', 'd').nodes(nodes, 'id')


def _normalize_nodes(df: pd.DataFrame, alias_name: str) -> pd.DataFrame:
    out = df.rename(columns={alias_name: 'alias'}).sort_values('id').reset_index(drop=True)
    return out[sorted(out.columns)]


def _normalize_edges(df: pd.DataFrame, alias_name: str) -> pd.DataFrame:
    out = df.rename(columns={alias_name: 'alias'}).sort_values(['s', 'd']).reset_index(drop=True)
    return out[sorted(out.columns)]


def _assert_nodes_match_input(
    result_nodes: pd.DataFrame,
    input_nodes: pd.DataFrame,
    expected_present_ids: list,
    expected_missing_ids: list,
    alias_col: Optional[str],
    expected_alias_true_ids: set,
) -> None:
    got = result_nodes.sort_values('id').reset_index(drop=True)
    expected_all_ids = sorted(expected_present_ids + expected_missing_ids)
    assert got['id'].tolist() == expected_all_ids

    by_id = got.set_index('id')
    in_by_id = input_nodes.set_index('id')
    for nid in expected_present_ids:
        for col_name in in_by_id.columns:
            assert col_name in by_id.columns
            val = by_id.loc[nid, col_name]
            exp = in_by_id.loc[nid, col_name]
            if pd.isna(exp):
                assert pd.isna(val)
            else:
                assert val == exp

    for nid in expected_missing_ids:
        for col_name in in_by_id.columns:
            assert pd.isna(by_id.loc[nid, col_name])

    if alias_col is not None:
        assert alias_col in got.columns
        actual_true = set(got.loc[got[alias_col].fillna(False).astype(bool), 'id'].tolist())
        assert actual_true == expected_alias_true_ids


def _assert_edges_match_input(
    result_edges: pd.DataFrame,
    input_edges: pd.DataFrame,
    expected_pairs: list,
    alias_col: str,
    expected_alias_true_pairs: set,
) -> None:
    got = result_edges.sort_values(['s', 'd']).reset_index(drop=True)
    expected = (
        input_edges[input_edges.apply(lambda r: (r['s'], r['d']) in expected_pairs, axis=1)]
        .sort_values(['s', 'd'])
        .reset_index(drop=True)
    )
    assert list(zip(got['s'], got['d'])) == list(zip(expected['s'], expected['d']))
    for col_name in expected.columns:
        assert col_name in got.columns
        assert got[col_name].dtype == expected[col_name].dtype
        pd.testing.assert_series_equal(got[col_name], expected[col_name], check_dtype=True)
    assert alias_col in got.columns
    actual_true = set(
        zip(
            got.loc[got[alias_col].fillna(False).astype(bool), 's'],
            got.loc[got[alias_col].fillna(False).astype(bool), 'd'],
        )
    )
    assert actual_true == expected_alias_true_pairs


@pytest.mark.parametrize('alias_name', ['hop_start', 'shop'])
def test_output_slice_invariant_to_hop_substring_node_alias(alias_name):
    g = _make_chain_graph(include_shop_payload=False)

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

    _assert_nodes_match_input(
        renamed._nodes,
        g._nodes,
        expected_present_ids=['c', 'd'],
        expected_missing_ids=['b'],
        alias_col=alias_name,
        expected_alias_true_ids=set(),
    )
    ref_nodes = _normalize_nodes(ref._nodes, 'start')
    renamed_nodes = _normalize_nodes(renamed._nodes, alias_name)
    pd.testing.assert_frame_equal(renamed_nodes, ref_nodes, check_dtype=True)


@pytest.mark.parametrize('alias_name', ['start', 'hop_start', 'shop'])
def test_output_slice_preserves_hop_substring_payload_column(alias_name):
    g = _make_chain_graph(include_shop_payload=True)

    res = g.gfql([
        n({'id': 'a'}, name=alias_name),
        e_forward(hops=3, output_min_hops=2, output_max_hops=3),
        n(),
    ])

    _assert_nodes_match_input(
        res._nodes,
        g._nodes,
        expected_present_ids=['c', 'd'],
        expected_missing_ids=['b'],
        alias_col=alias_name,
        expected_alias_true_ids=set(),
    )


@pytest.mark.parametrize('alias_name', ['hop_end', 'shop'])
def test_output_slice_invariant_to_hop_substring_end_node_alias(alias_name):
    g = _make_chain_graph(include_shop_payload=False)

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

    _assert_nodes_match_input(
        renamed._nodes,
        g._nodes,
        expected_present_ids=['c', 'd'],
        expected_missing_ids=['b'],
        alias_col=alias_name,
        expected_alias_true_ids={'c', 'd'},
    )
    ref_nodes = _normalize_nodes(ref._nodes, 'end')
    renamed_nodes = _normalize_nodes(renamed._nodes, alias_name)
    pd.testing.assert_frame_equal(renamed_nodes, ref_nodes, check_dtype=True)


@pytest.mark.parametrize('edge_alias', ['hop_edge', 'shop_edge'])
def test_output_slice_invariant_to_hop_substring_edge_alias(edge_alias):
    g = _make_chain_graph(include_shop_payload=False)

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

    _assert_edges_match_input(
        renamed._edges,
        g._edges,
        expected_pairs=[('b', 'c'), ('c', 'd')],
        alias_col=edge_alias,
        expected_alias_true_pairs={('b', 'c'), ('c', 'd')},
    )
    ref_edges = _normalize_edges(ref._edges, 'edge_role')
    renamed_edges = _normalize_edges(renamed._edges, edge_alias)
    pd.testing.assert_frame_equal(renamed_edges, ref_edges, check_dtype=True)


@pytest.mark.parametrize('alias_name', ['hop_start', 'shop'])
def test_explicit_hop_label_and_hop_substring_alias_coexist(alias_name):
    g = _make_chain_graph(include_shop_payload=False)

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

    _assert_nodes_match_input(
        renamed._nodes,
        g._nodes,
        expected_present_ids=['c', 'd'],
        expected_missing_ids=['b'],
        alias_col=alias_name,
        expected_alias_true_ids=set(),
    )
    ref_nodes = _normalize_nodes(ref._nodes, 'start')
    renamed_nodes = _normalize_nodes(renamed._nodes, alias_name)
    pd.testing.assert_frame_equal(renamed_nodes, ref_nodes, check_dtype=True)
    by_id = renamed._nodes.set_index('id')
    assert by_id.loc['c', 'dist'] == 2
    assert by_id.loc['d', 'dist'] == 3
    assert pd.isna(by_id.loc['b', 'dist'])
    assert 'edge_dist' in renamed._edges.columns


@pytest.mark.parametrize('alias_name', ['hop_start', 'shop'])
def test_ordinary_path_invariant_to_hop_substring_alias(alias_name):
    g = _make_chain_graph(include_shop_payload=False)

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

    _assert_nodes_match_input(
        renamed._nodes,
        g._nodes,
        expected_present_ids=['a', 'b', 'c'],
        expected_missing_ids=[],
        alias_col=alias_name,
        expected_alias_true_ids={'a'},
    )
    assert renamed._nodes['score'].dtype == g._nodes['score'].dtype
    ref_nodes = _normalize_nodes(ref._nodes, 'start')
    renamed_nodes = _normalize_nodes(renamed._nodes, alias_name)
    pd.testing.assert_frame_equal(renamed_nodes, ref_nodes, check_dtype=True)


@pytest.mark.parametrize('alias_name', ['hop_start', 'shop'])
def test_where_output_slice_invariant_to_hop_substring_alias(alias_name):
    g = _make_chain_graph(include_shop_payload=False)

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

    _assert_nodes_match_input(
        renamed._nodes,
        g._nodes,
        expected_present_ids=['b', 'c', 'd'],
        expected_missing_ids=[],
        alias_col=None,
        expected_alias_true_ids=set(),
    )
    assert renamed._nodes['score'].dtype == g._nodes['score'].dtype
    ref_nodes = _normalize_nodes(ref._nodes, 'start')
    renamed_nodes = _normalize_nodes(renamed._nodes, alias_name)
    pd.testing.assert_frame_equal(renamed_nodes, ref_nodes, check_dtype=True)


@pytest.mark.parametrize('alias_name', ['hop_start', 'shop'])
def test_polars_ordinary_path_invariant_to_hop_substring_alias(alias_name):
    pl = pytest.importorskip('polars')

    nodes_pl = pl.DataFrame({
        'id': ['a', 'b', 'c', 'd'],
        'score': pl.Series([5, 0, 7, 3], dtype=pl.Int64),
        'note': pl.Series(['n0', None, 'n2', 'n3'], dtype=pl.String),
        'shop_tag': pl.Series(['s0', None, 's2', 's3'], dtype=pl.String),
    })
    edges_pl = pl.DataFrame({
        's': ['a', 'b', 'c'],
        'd': ['b', 'c', 'd'],
        'weight': pl.Series([10, 20, 30], dtype=pl.Int64),
    })
    g = graphistry.edges(edges_pl, 's', 'd').nodes(nodes_pl, 'id')

    ref = g.gfql([n({'id': 'a'}, name='start'), e_forward(hops=2), n(name='end')], engine='polars')
    renamed = g.gfql([n({'id': 'a'}, name=alias_name), e_forward(hops=2), n(name='end')], engine='polars')

    assert isinstance(renamed._nodes, pl.DataFrame)
    got = renamed._nodes.sort('id')
    expected = nodes_pl.filter(pl.col('id').is_in(['a', 'b', 'c'])).sort('id')
    assert got['id'].to_list() == ['a', 'b', 'c']
    for col_name in expected.columns:
        assert got[col_name].dtype == expected[col_name].dtype
        assert got[col_name].to_list() == expected[col_name].to_list()
    assert got.filter(pl.col(alias_name))['id'].to_list() == ['a']

    ref_norm = ref._nodes.rename({'start': 'alias'}).sort('id')
    renamed_norm = renamed._nodes.rename({alias_name: 'alias'}).sort('id')
    assert renamed_norm.select(sorted(renamed_norm.columns)).equals(
        ref_norm.select(sorted(ref_norm.columns)), null_equal=True
    )


def test_polars_output_min_hops_declines():
    pl = pytest.importorskip('polars')

    nodes_pl = pl.DataFrame({'id': ['a', 'b', 'c', 'd'], 'score': [5, 0, 7, 3]})
    edges_pl = pl.DataFrame({'s': ['a', 'b', 'c'], 'd': ['b', 'c', 'd']})
    g = graphistry.edges(edges_pl, 's', 'd').nodes(nodes_pl, 'id')

    with pytest.raises(NotImplementedError):
        g.gfql(
            [n({'id': 'a'}, name='hop_start'), e_forward(hops=3, output_min_hops=2, output_max_hops=3), n()],
            engine='polars',
        )
