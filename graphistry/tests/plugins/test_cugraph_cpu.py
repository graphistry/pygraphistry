import numpy as np
import pandas as pd
import pytest

from graphistry.plugins.cugraph import (
    _allocate_singleton_component_labels,
    _append_missing_component_nodes,
)

class Test_allocate_singleton_component_labels:
    def test_uses_next_labels_in_existing_dtype(self):
        dtype, labels, cast_existing = _allocate_singleton_component_labels(
            [1, None, 3], 2, np.int8
        )
        assert dtype == np.dtype('int8')
        assert list(labels) == [4, 5]
        assert not cast_existing

    def test_empty_components_start_at_zero_and_zero_count_is_empty(self):
        dtype, labels, cast_existing = _allocate_singleton_component_labels([], 2, np.int8)
        assert dtype == np.dtype('int8')
        assert list(labels) == [0, 1]
        assert not cast_existing
        dtype, labels, cast_existing = _allocate_singleton_component_labels([4], 0, np.int8)
        assert dtype == np.dtype('int8')
        assert list(labels) == []
        assert not cast_existing

    def test_widens_unsigned_dtype_when_next_labels_overflow(self):
        dtype, labels, cast_existing = _allocate_singleton_component_labels(
            [254, 255], 2, np.uint8
        )
        assert dtype == np.dtype('uint64')
        assert list(labels) == [256, 257]
        assert cast_existing

    def test_widens_signed_dtype_to_int64_when_needed(self):
        dtype, labels, cast_existing = _allocate_singleton_component_labels(
            [126, 127], 2, np.int8
        )
        assert dtype == np.dtype('int64')
        assert list(labels) == [128, 129]
        assert cast_existing

    def test_uses_free_labels_when_int64_overflows(self):
        dtype, labels, cast_existing = _allocate_singleton_component_labels(
            [0, 1, np.iinfo(np.int64).max], 1, np.int64
        )
        assert dtype == np.dtype('int64')
        assert labels == [2]
        assert cast_existing

    def test_rejects_negative_count(self):
        with pytest.raises(ValueError, match='count must be non-negative'):
            _allocate_singleton_component_labels([], -1, np.int8)


class Test_append_missing_component_nodes:
    def _append(self, out, nodes):
        component_col = 'component'
        component_labels = out[component_col].dropna().tolist()
        return _append_missing_component_nodes(
            out,
            nodes,
            'id',
            component_col,
            component_labels,
            pd.Series,
            pd.concat,
        )

    def test_assigns_distinct_labels_and_deduplicates_missing_nodes(self):
        out = pd.DataFrame({'id': ['a', 'b'], 'component': [4, 4]})
        nodes = pd.DataFrame({'id': ['a', 'b', 'z1', 'z2', 'z2']})
        result = self._append(out, nodes)
        labels = result.set_index('id')['component']
        assert labels['a'] == labels['b'] == 4
        assert labels['z1'] == 5
        assert labels['z2'] == 6
        assert result['component'].dtype == out['component'].dtype

    def test_returns_original_when_every_node_is_labeled(self):
        out = pd.DataFrame({'id': ['a', 'b'], 'component': [0, 1]})
        assert self._append(out, pd.DataFrame({'id': ['a', 'b']})) is out

    def test_requires_node_column(self):
        out = pd.DataFrame({'id': ['a'], 'component': [0]})
        with pytest.raises(ValueError, match='node column must be provided'):
            _append_missing_component_nodes(
                out, pd.DataFrame({'id': ['a']}), None, 'component', [0], pd.Series, pd.concat
            )

    def test_casts_existing_labels_when_singleton_range_needs_widening(self):
        out = pd.DataFrame({
            'id': ['a'], 'component': pd.Series([255], dtype='uint8')
        })
        result = self._append(out, pd.DataFrame({'id': ['a', 'z1', 'z2']}))
        labels = result.set_index('id')['component']
        assert labels['z1'] == 256
        assert labels['z2'] == 257
        assert labels.dtype == np.dtype('uint64')
