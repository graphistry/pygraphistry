import concurrent.futures as cf
import base64
import itertools
import json
import time
import types
from unittest import mock

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from graphistry.ArrowFileUploader import (
    ArrowFileUploader,
    _CACHE,
    _CACHE_LOCK,
    _hash_metadata,
    _hash_full_table,
)


@pytest.fixture(autouse=True)
def clear_upload_cache():
    with _CACHE_LOCK:
        _CACHE.clear()
    yield
    with _CACHE_LOCK:
        _CACHE.clear()


# Fixture – ArrowFileUploader stubbed for deterministic behaviour
# ------------------------------------------------------------------ #

@pytest.fixture
def afu():
    counter = itertools.count(1)

    stub = types.SimpleNamespace(
        token=_jwt(user_id=1),
        server_base_path="https://example",
        org_name="org-a",
        certificate_validation=False,
        post_arrow_generic=lambda *a, **k: None,
    )

    obj = ArrowFileUploader(stub)
    obj.create_file = mock.Mock(side_effect=lambda *_, **__: f"file-{next(counter)}")
    obj.post_arrow = mock.Mock(return_value={"mock": "resp"})
    yield obj

    # clean global cache after each test
    with _CACHE_LOCK:
        _CACHE.clear()


def _jwt(user_id=None, username=None, exp=None):
    payload = {}
    if user_id is not None:
        payload["user_id"] = user_id
    if username is not None:
        payload["username"] = username
    if exp is not None:
        payload["exp"] = exp
    encoded = base64.urlsafe_b64encode(json.dumps(payload).encode()).rstrip(b"=").decode()
    return f"header.{encoded}.signature"


def _afu_for_scope(token, server="https://example", org="org-a", response=None):
    stub = types.SimpleNamespace(
        token=token,
        server_base_path=server,
        org_name=org,
        certificate_validation=False,
        post_arrow_generic=lambda *a, **k: None,
    )
    obj = ArrowFileUploader(stub)
    obj.create_file = mock.Mock(return_value="file-id")
    obj.post_arrow = mock.Mock(return_value=response or {"mock": "resp"})
    return obj


# Functional behaviour
# ------------------------------------------------------------------ #

def test_first_upload_returns_new_id_and_response(afu):
    arr = pa.Table.from_pandas(pd.DataFrame({"x": [1, 2, 3]}))
    fid, resp = afu.create_and_post_file(arr)
    assert fid.startswith("file-") and resp == {"mock": "resp"}
    afu.create_file.assert_called_once()
    afu.post_arrow.assert_called_once_with(arr, fid, "erase=true")


def test_second_equal_upload_hits_cache(afu):
    df = pd.DataFrame({"x": [1, 2, 3]})
    arr1 = pa.Table.from_pandas(df)
    arr2 = pa.Table.from_pandas(df)

    # shallow hashes identical
    assert _hash_metadata(arr1) == _hash_metadata(arr2)
    # deep hashes also identical for identical data
    assert _hash_full_table(arr1) == _hash_full_table(arr2)

    r1 = afu.create_and_post_file(arr1)
    r2 = afu.create_and_post_file(arr2)

    assert r1 == r2                         # cache hit
    assert afu.create_file.call_count == 1
    assert afu.post_arrow.call_count == 1


def test_metadata_collision_triggers_second_upload(afu):
    arr_a = pa.Table.from_pandas(pd.DataFrame({"x": np.arange(3)}))
    arr_b = pa.Table.from_pandas(pd.DataFrame({"x": np.arange(3) + 10}))

    (fid_a, _), (fid_b, _) = afu.create_and_post_file(arr_a), afu.create_and_post_file(arr_b)
    assert fid_a != fid_b                   # full-hash differs
    assert afu.post_arrow.call_count == 2


# Concurrency – warmed cache fan‑out
# ------------------------------------------------------------------ #

def test_parallel_hits_warmed_cache(afu):
    arr = pa.Table.from_pandas(pd.DataFrame({"x": list(range(1000))}))
    warm = afu.create_and_post_file(arr)    # tuple (fid, resp)
    assert afu.post_arrow.call_count == 1

    with cf.ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(afu.create_and_post_file, [arr] * 40))

    assert all(r == warm for r in results)
    assert afu.post_arrow.call_count == 1   # still only one upload


# Deep‑vs‑shallow hash check
# ------------------------------------------------------------------ #

def test_midrow_change_bypasses_shallow_hash(afu):
    base = pd.DataFrame({"x": [0, 1, 2, 3, 4]})
    arr1 = pa.Table.from_pandas(base)
    fid1, _ = afu.create_and_post_file(arr1)

    mod = base.copy()
    mod.loc[2, "x"] = 99                    # change middle row
    arr2 = pa.Table.from_pandas(mod)

    assert _hash_metadata(arr1) == _hash_metadata(arr2)   # same metadata hash
    assert _hash_full_table(arr1) != _hash_full_table(arr2)

    fid2, _ = afu.create_and_post_file(arr2)
    assert fid2 != fid1
    assert afu.post_arrow.call_count == 2


# Hash helper idempotence
# ------------------------------------------------------------------ #

def test_hash_stability():
    arr = pa.Table.from_pandas(pd.DataFrame({"x": [1, 2, 3]}))
    assert _hash_metadata(arr) == _hash_metadata(arr)
    assert _hash_full_table(arr) == _hash_full_table(arr)


@pytest.mark.parametrize(
    "values",
    [
        pa.array([1, 2, 1, 3, 1]),
        pa.array(["a", "b", "a", "c", "a"]),
        pa.array([[1], [2], [1], [3], [1]]),
        pa.array([{"v": 1}, {"v": 2}, {"v": 1}, {"v": 3}, {"v": 1}]),
        pa.array(["a", None, "a", "c", "a"]),
        pa.array(["a", "b", "a", "c", "a"]).dictionary_encode(),
    ],
)
def test_slice_hash_tracks_logical_view_and_upload_does_not_mis_hit(afu, values):
    base = pa.table({"x": values})
    first = base.slice(0, 3)
    second = base.slice(2, 3)

    assert _hash_full_table(first) != _hash_full_table(second)

    first_id, _ = afu.create_and_post_file(first)
    second_id, _ = afu.create_and_post_file(second)

    assert first_id != second_id
    assert afu.create_file.call_count == 2
    assert afu.post_arrow.call_count == 2


def test_cache_hit_returns_independent_response_copy(afu):
    arr = pa.table({"x": [1, 2]})
    afu.post_arrow.return_value = {"data": {"items": [1, 2]}}

    first = afu.create_and_post_file(arr)
    first[1]["data"]["items"].append(3)
    second = afu.create_and_post_file(arr)

    assert second == (first[0], {"data": {"items": [1, 2]}})
    assert second[1] is not first[1]
    assert second[1]["data"] is not first[1]["data"]
    assert afu.create_file.call_count == 1
    assert afu.post_arrow.call_count == 1


def test_different_chunking_does_not_hide_different_content(afu):
    first = pa.table({
        "x": pa.chunked_array([pa.array([1, 2]), pa.array([3, 4])]),
    })
    second = pa.table({
        "x": pa.chunked_array([pa.array([1, 2]), pa.array([9, 4])]),
    })

    assert _hash_metadata(first) == _hash_metadata(second)
    assert _hash_full_table(first) != _hash_full_table(second)
    assert afu.create_and_post_file(first)[0] != afu.create_and_post_file(second)[0]


def test_equal_logical_tables_with_same_chunking_hit(afu):
    first = pa.table({
        "x": pa.chunked_array([pa.array([1, 2]), pa.array([3, 4])]),
    })
    second = pa.table({
        "x": pa.chunked_array([pa.array([1, 2]), pa.array([3, 4])]),
    })

    assert _hash_full_table(first) == _hash_full_table(second)
    assert afu.create_and_post_file(first) == afu.create_and_post_file(second)
    assert afu.create_file.call_count == 1


def test_dictionary_hash_includes_dictionary_values(afu):
    first_values = pa.DictionaryArray.from_arrays(
        pa.array([0, 1, 0], type=pa.int8()), pa.array(["a", "b"])
    )
    second_values = pa.DictionaryArray.from_arrays(
        pa.array([0, 1, 0], type=pa.int8()), pa.array(["a", "c"])
    )
    first = pa.table({"x": first_values})
    second = pa.table({"x": second_values})

    assert _hash_metadata(first) == _hash_metadata(second)
    assert _hash_full_table(first) != _hash_full_table(second)
    assert afu.create_and_post_file(first)[0] != afu.create_and_post_file(second)[0]


def test_nested_child_slices_do_not_mis_hit(afu):
    values = pa.array([1, 2, 1, 3, 1])
    pairs = [
        (
            pa.StructArray.from_arrays([values.slice(0, 3)], ["x"]),
            pa.StructArray.from_arrays([values.slice(2, 3)], ["x"]),
        ),
        (
            pa.ListArray.from_arrays(pa.array([0, 1, 3]), values.slice(0, 3)),
            pa.ListArray.from_arrays(pa.array([0, 1, 3]), values.slice(2, 3)),
        ),
        (
            pa.DictionaryArray.from_arrays(pa.array([0, 1, 0]), values.slice(0, 3)),
            pa.DictionaryArray.from_arrays(pa.array([0, 1, 0]), values.slice(2, 3)),
        ),
    ]

    for left, right in pairs:
        first, second = pa.table({"x": left}), pa.table({"x": right})
        assert _hash_full_table(first) != _hash_full_table(second)
        assert afu.create_and_post_file(first)[0] != afu.create_and_post_file(second)[0]
        with _CACHE_LOCK:
            _CACHE.clear()


class _Int64Extension(pa.ExtensionType):
    def __init__(self):
        super().__init__(pa.int64(), "graphistry.test.int64")

    def __arrow_ext_serialize__(self):
        return b""

    @classmethod
    def __arrow_ext_deserialize__(cls, storage_type, serialized):
        return cls()


def test_ipc_hash_covers_extension_large_string_and_fixed_size_list(afu):
    values = pa.array([1, 2, 1, 3, 1, 2, 1, 3, 1, 2])
    extension = _Int64Extension()
    ext_values = pa.ExtensionArray.from_storage(extension, values)
    large_strings = pa.array(
        ["a", "b", "a", "c", "a"], type=pa.large_string()
    )
    fixed_left = pa.FixedSizeListArray.from_arrays(values.slice(0, 8), list_size=2)
    fixed_right = pa.FixedSizeListArray.from_arrays(values.slice(2, 8), list_size=2)
    pairs = [
        (ext_values.slice(0, 3), ext_values.slice(2, 3)),
        (large_strings.slice(0, 3), large_strings.slice(2, 3)),
        (fixed_left, fixed_right),
    ]

    for left, right in pairs:
        first, second = pa.table({"x": left}), pa.table({"x": right})
        assert _hash_full_table(first) != _hash_full_table(second)
        assert afu.create_and_post_file(first)[0] != afu.create_and_post_file(second)[0]
        with _CACHE_LOCK:
            _CACHE.clear()


def test_same_principal_hits_across_new_token_and_registration():
    arr = pa.Table.from_pandas(pd.DataFrame({"x": [1, 2]}))
    first = _afu_for_scope(_jwt(user_id=7))
    refreshed = _afu_for_scope(_jwt(user_id=7, username="renamed"))

    one = first.create_and_post_file(arr)
    two = refreshed.create_and_post_file(arr)

    assert two == one
    first.create_file.assert_called_once()
    refreshed.create_file.assert_not_called()


def test_register_reset_and_refresh_rotation_preserve_upload_hit(monkeypatch):
    import graphistry
    from graphistry.arrow_uploader import ArrowUploader as AuthUploader

    client = graphistry.client()
    first_token = _jwt(user_id=8, username="alice")
    second_token = _jwt(user_id=8, username="alice", exp=2)
    refreshed_token = _jwt(user_id=8, username="alice", exp=3)
    client.register(api=3, token=first_token, verify_token=False)
    arr = pa.Table.from_pandas(pd.DataFrame({"x": [8]}))
    first = ArrowFileUploader(AuthUploader(
        server_base_path="https://example", token=client.session.api_token,
        client_session=client.session,
    ))
    first.create_file = mock.Mock(return_value="f1")
    first.post_arrow = mock.Mock(return_value={"mock": "resp"})
    assert first.create_and_post_file(arr)[0] == "f1"

    client.register(api=3, token=second_token, verify_token=False)
    after_register = ArrowFileUploader(AuthUploader(
        server_base_path="https://example", token=client.session.api_token,
        client_session=client.session,
    ))
    after_register.create_file = mock.Mock(return_value="f2")
    after_register.post_arrow = mock.Mock(return_value={"mock": "resp"})
    assert after_register.create_and_post_file(arr)[0] == "f1"

    def fake_refresh(self, token=None):
        self.token = refreshed_token
        return self

    monkeypatch.setattr(AuthUploader, "refresh", fake_refresh)
    client.refresh()
    after_refresh = ArrowFileUploader(AuthUploader(
        server_base_path="https://example", token=client.session.api_token,
        client_session=client.session,
    ))
    after_refresh.create_file = mock.Mock(return_value="f3")
    after_refresh.post_arrow = mock.Mock(return_value={"mock": "resp"})
    assert after_refresh.create_and_post_file(arr)[0] == "f1"
    assert first.create_file.call_count == 1
    after_register.create_file.assert_not_called()
    after_refresh.create_file.assert_not_called()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"token": _jwt(user_id=2)},
        {"org": "org-b"},
        {"server": "https://other.example"},
    ],
)
def test_different_user_org_or_server_misses(kwargs):
    arr = pa.Table.from_pandas(pd.DataFrame({"x": [1, 2]}))
    first = _afu_for_scope(_jwt(user_id=1))
    second_scope = {"token": _jwt(user_id=1), **kwargs}
    second = _afu_for_scope(**second_scope)

    first_id, _ = first.create_and_post_file(arr)
    second_id, _ = second.create_and_post_file(arr)

    assert first_id == second_id == "file-id"
    assert first.create_file.call_count == second.create_file.call_count == 1


@pytest.mark.parametrize("token", [None, "opaque", "one.two", "header.e30.signature", "header.!!!.sig"])
def test_missing_or_unusable_principal_bypasses_without_cache_entry(token):
    arr = pa.Table.from_pandas(pd.DataFrame({"x": [1]}))
    first = _afu_for_scope(token)
    second = _afu_for_scope(token)

    first.create_and_post_file(arr)
    second.create_and_post_file(arr)

    assert first.create_file.call_count == second.create_file.call_count == 1
    assert len(_CACHE) == 0


def test_username_fallback_is_namespaced_from_user_id():
    arr = pa.Table.from_pandas(pd.DataFrame({"x": [1]}))
    by_id = _afu_for_scope(_jwt(user_id=1, username="1"))
    by_name = _afu_for_scope(_jwt(username="1"))
    by_id.create_and_post_file(arr)
    by_name.create_and_post_file(arr)
    assert by_id.create_file.call_count == by_name.create_file.call_count == 1


def test_global_module_and_client_same_principal_share_cache():
    import graphistry
    from graphistry.arrow_uploader import ArrowUploader

    arr = pa.Table.from_pandas(pd.DataFrame({"x": [9]}))
    global_uploader = ArrowUploader(
        server_base_path="https://example/", token=_jwt(user_id=42), org_name="org-a"
    )
    client = graphistry.client()
    client_uploader = ArrowUploader(
        server_base_path="https://example", token=_jwt(user_id=42), org_name="org-a",
        client_session=client.session,
    )
    first = ArrowFileUploader(global_uploader)
    second = ArrowFileUploader(client_uploader)
    first.create_file = mock.Mock(return_value="shared-file")
    second.create_file = mock.Mock(return_value="unused-file")
    first.post_arrow = mock.Mock(return_value={"mock": "resp"})
    second.post_arrow = mock.Mock(return_value={"mock": "other"})

    assert first.create_and_post_file(arr) == second.create_and_post_file(arr)
    first.create_file.assert_called_once()
    second.create_file.assert_not_called()


def test_two_clients_interleaved_and_threaded_never_cross_user():
    arr = pa.Table.from_pandas(pd.DataFrame({"x": [4]}))
    alice = _afu_for_scope(_jwt(user_id=11))
    bob = _afu_for_scope(_jwt(user_id=22))
    alice_again = _afu_for_scope(_jwt(user_id=11, username="alice"))
    alice.create_file.return_value = "alice-file"
    bob.create_file.return_value = "bob-file"
    alice_again.create_file.return_value = "unused-alice-file"

    alice_result = alice.create_and_post_file(arr)
    bob_result = bob.create_and_post_file(arr)
    alice_again_result = alice_again.create_and_post_file(arr)

    assert alice_result == alice_again_result
    assert bob_result != alice_result
    assert alice.create_file.call_count == bob.create_file.call_count == 1
    assert alice_again.create_file.call_count == 0

    with cf.ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda pair: pair[0].create_and_post_file(arr), [(alice, 0), (bob, 1)] * 20))
    assert all(results[i] == alice_result for i in range(0, len(results), 2))
    assert all(results[i] == bob_result for i in range(1, len(results), 2))

    with _CACHE_LOCK:
        _CACHE.clear()
    thread_alice = _afu_for_scope(_jwt(user_id=31))
    thread_bob = _afu_for_scope(_jwt(user_id=32))
    thread_alice.create_file.side_effect = lambda *args: (time.sleep(0.005), "thread-alice")[1]
    thread_bob.create_file.side_effect = lambda *args: (time.sleep(0.005), "thread-bob")[1]
    calls = [(thread_alice, "thread-alice"), (thread_bob, "thread-bob")] * 8
    with cf.ThreadPoolExecutor(max_workers=8) as pool:
        threaded_results = list(pool.map(lambda item: item[0].create_and_post_file(arr), calls))
    assert all(result[0] == expected for result, (_, expected) in zip(threaded_results, calls))


def test_cache_is_bounded_and_contains_no_token_text(monkeypatch):
    from importlib import import_module
    module = import_module("graphistry.ArrowFileUploader")

    monkeypatch.setattr(module, "_MAX_CACHE_ENTRIES", 2)
    arr = pa.Table.from_pandas(pd.DataFrame({"x": [1]}))
    tokens = [_jwt(user_id=user_id) for user_id in (1, 2, 3)]
    for token in tokens:
        _afu_for_scope(token).create_and_post_file(arr)

    assert sum(len(bucket) for bucket in _CACHE.values()) == 2
    assert all(token not in repr(_CACHE) for token in tokens)
    assert all(
        token not in repr(key) and token not in repr(value)
        for token in tokens for key, value in _CACHE.items()
    )


def test_response_containing_token_is_not_retained():
    token = _jwt(user_id=88)
    arr = pa.Table.from_pandas(pd.DataFrame({"x": [88]}))
    obj = _afu_for_scope(token, response={"echo": token})

    obj.create_and_post_file(arr)

    assert len(_CACHE) == 0
    assert token not in repr(_CACHE)


def test_memoize_false_skips_scope_reads_and_cache():
    class ScopeMustNotBeRead:
        @property
        def token(self):
            raise AssertionError("token read with memoize=False")

        @property
        def server_base_path(self):
            raise AssertionError("server read with memoize=False")

        @property
        def org_name(self):
            raise AssertionError("org read with memoize=False")

    obj = ArrowFileUploader(ScopeMustNotBeRead())
    obj.create_file = mock.Mock(return_value="explicit-file")
    obj.post_arrow = mock.Mock(return_value={"mock": "resp"})
    arr = pa.Table.from_pandas(pd.DataFrame({"x": [1]}))

    obj.create_and_post_file(arr, memoize=False)

    assert len(_CACHE) == 0
