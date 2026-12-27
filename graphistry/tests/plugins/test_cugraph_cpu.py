import numpy as np
import pandas as pd
import pytest

from graphistry.plugins.cugraph import (
    _allocate_singleton_component_labels,
    _allocate_singleton_component_labels_after,
    _append_missing_component_nodes,
    _component_label_max,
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


class Test_component_label_max:
    def test_reads_max_and_skips_nulls(self):
        assert _component_label_max(pd.Series([1, None, 3])) == 3
        assert _component_label_max(pd.Series([255], dtype='uint8')) == 255
        assert _component_label_max(pd.Series([255, None], dtype='Int64')) == 255

    def test_returns_none_without_labels(self):
        assert _component_label_max(pd.Series([], dtype='int64')) is None
        assert _component_label_max(pd.Series([None, None], dtype='Int64')) is None
        assert _component_label_max(pd.Series([np.nan, np.nan])) is None


class Test_allocate_singleton_component_labels_after:
    def test_starts_after_the_max_and_handles_no_labels_and_zero_count(self):
        dtype, labels, cast_existing = _allocate_singleton_component_labels_after(3, 2, np.int8)
        assert dtype == np.dtype('int8')
        assert list(labels) == [4, 5]
        assert not cast_existing
        dtype, labels, cast_existing = _allocate_singleton_component_labels_after(None, 2, np.int8)
        assert list(labels) == [0, 1]
        assert not cast_existing
        dtype, labels, cast_existing = _allocate_singleton_component_labels_after(4, 0, np.int8)
        assert list(labels) == []
        assert not cast_existing

    def test_widens_unsigned_and_signed_dtypes(self):
        dtype, labels, cast_existing = _allocate_singleton_component_labels_after(255, 2, np.uint8)
        assert dtype == np.dtype('uint64')
        assert list(labels) == [256, 257]
        assert cast_existing
        dtype, labels, cast_existing = _allocate_singleton_component_labels_after(127, 2, np.int8)
        assert dtype == np.dtype('int64')
        assert list(labels) == [128, 129]
        assert cast_existing

    def test_int64_overflow_uses_supplied_used_labels_or_raises(self):
        with pytest.raises(OverflowError):
            _allocate_singleton_component_labels_after(np.iinfo(np.int64).max, 1, np.int64)
        dtype, labels, cast_existing = _allocate_singleton_component_labels_after(
            np.iinfo(np.int64).max, 1, np.int64, used_labels=[0, 1, np.iinfo(np.int64).max]
        )
        assert dtype == np.dtype('int64')
        assert labels == [2]
        assert cast_existing

    def test_rejects_negative_count(self):
        with pytest.raises(ValueError, match='count must be non-negative'):
            _allocate_singleton_component_labels_after(None, -1, np.int8)


class Test_append_missing_component_nodes_device_path:
    def _host(self, out, nodes):
        labels = out['component'].dropna().tolist()
        return _append_missing_component_nodes(
            out, nodes, 'id', 'component', labels, pd.Series, pd.concat
        )

    def _device(self, out, nodes):
        return _append_missing_component_nodes(
            out, nodes, 'id', 'component', None, pd.Series, pd.concat,
            component_label_max=_component_label_max(out['component'])
        )

    def _assert_same(self, left, right):
        assert list(left.columns) == list(right.columns)
        assert list(left.index) == list(right.index)
        assert list(left.dtypes) == list(right.dtypes)
        for column in left.columns:
            assert list(left[column]) == list(right[column])

    def test_matches_the_host_path_with_and_without_isolates(self):
        cases = [
            (pd.DataFrame({'id': ['a', 'b'], 'component': [4, 4]}),
             pd.DataFrame({'id': ['a', 'b', 'z1', 'z2', 'z2']})),
            (pd.DataFrame({'id': ['a', 'b'], 'component': [0, 1]}),
             pd.DataFrame({'id': ['a', 'b']})),
            (pd.DataFrame({'id': ['a', 'b'], 'component': pd.Series([255, 255], dtype='uint8')}),
             pd.DataFrame({'id': ['a', 'b', 'z1', 'z2']})),
            (pd.DataFrame({'id': ['a', 'b'], 'component': pd.Series([7, 7], dtype='int32')}),
             pd.DataFrame({'id': ['a', 'b', 'z1', 'z2', 'z3']})),
        ]
        for out, nodes in cases:
            self._assert_same(
                self._device(out.copy(), nodes.copy()),
                self._host(out.copy(), nodes.copy()),
            )

    def test_device_path_raises_overflow_for_the_caller_to_supply_host_labels(self):
        out = pd.DataFrame({'id': ['a', 'b'], 'component': [0, np.iinfo(np.int64).max]})
        nodes = pd.DataFrame({'id': ['a', 'b', 'z1']})
        with pytest.raises(OverflowError):
            self._device(out.copy(), nodes.copy())
        host = self._host(out.copy(), nodes.copy()).set_index('id')['component']
        # labels 0 and int64 max are taken, so the next free label is 1
        assert host.loc['z1'] == 1
