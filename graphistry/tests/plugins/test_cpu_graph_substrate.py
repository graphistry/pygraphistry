"""Shared dense-ID and sparse edge builders for optional CPU graph plugins."""

import numpy as np
import pandas as pd
import pytest

import graphistry
from graphistry.plugins._cpu_graph_substrate import (
    edge_multiplicity,
    prepare_dense_graph_input,
    simple_undirected_pairs,
    to_coo,
    to_csr,
)


def test_prepare_dense_graph_input_maps_ids_and_extracts_weights():
    graph = graphistry.nodes(pd.DataFrame({"id": ["z", "a", "m"]}), "id").edges(
        pd.DataFrame({"s": ["a", "z"], "d": ["m", "a"], "w": [2.5, 4.0]}),
        "s", "d",
    )
    prepared = prepare_dense_graph_input(graph, use_vids=False, params={"weights": "w"})

    assert prepared.row_vids.tolist() == [0, 1, 2]
    assert prepared.pairs.tolist() == [[1, 2], [0, 1]]
    assert prepared.pairs.flags.c_contiguous
    assert prepared.weight_values.tolist() == [2.5, 4.0]


def test_prepare_dense_graph_input_validates_vids_and_weight_lengths():
    graph = graphistry.nodes(pd.DataFrame({"id": [1, 2]}), "id").edges(
        pd.DataFrame({"s": [1], "d": [2]}), "s", "d"
    )
    with pytest.raises(ValueError, match="from 0 through N-1"):
        prepare_dense_graph_input(graph, use_vids=True, params={})
    with pytest.raises(ValueError, match="one value per edge"):
        prepare_dense_graph_input(graph, use_vids=False, params={"weights": [1, 2]})


def test_edge_multiplicity_and_simple_undirected_builders():
    pairs = np.asarray([[0, 1], [0, 1], [1, 0], [2, 2]], dtype=np.int64)
    unique, counts = edge_multiplicity(pairs)
    assert unique.tolist() == [[0, 1], [1, 0], [2, 2]]
    assert counts.tolist() == [2, 1, 1]
    assert simple_undirected_pairs(pairs).tolist() == [[0, 1], [2, 2]]


def test_scipy_coo_and_csr_builders():
    pytest.importorskip("scipy")
    pairs = np.asarray([[0, 1], [0, 1], [1, 0]], dtype=np.int64)
    coo = to_coo(pairs, 2, np.asarray([2.0, 3.0, 4.0]))
    csr = to_csr(pairs, 2, np.asarray([2.0, 3.0, 4.0]))
    assert coo.shape == (2, 2)
    assert csr.toarray().tolist() == [[0.0, 5.0], [4.0, 0.0]]
