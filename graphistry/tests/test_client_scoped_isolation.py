"""Fail-closed regressions for client-scoped upload and configuration state."""

from unittest.mock import Mock

import pandas as pd
import pyarrow as pa
import pytest
import requests

from graphistry.ArrowFileUploader import ArrowFileUploader, _CACHE, _CACHE_LOCK
from graphistry.arrow_uploader import ArrowUploader
from graphistry.client_session import ClientSession
from graphistry.hyper import Hypergraph
from graphistry.pygraphistry import GraphistryClient


@pytest.fixture(autouse=True)
def block_unexpected_http(monkeypatch):
    calls = []

    def unexpected_http(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("Unexpected outbound HTTP call in offline test")

    monkeypatch.setattr(requests.Session, "request", unexpected_http)
    with _CACHE_LOCK:
        _CACHE.clear()
    yield
    assert calls == [], "Offline isolation test attempted unmocked HTTP"
    with _CACHE_LOCK:
        _CACHE.clear()


def _file_uploader(session, org_name, server, file_id):
    uploader = ArrowUploader(
        server_base_path=server,
        token="test-token",
        org_name=org_name,
        client_session=session,
    )
    file_uploader = ArrowFileUploader(uploader)
    file_uploader.create_file = Mock(return_value=file_id)
    file_uploader.post_arrow = Mock(return_value={"file_id": file_id})
    return file_uploader


@pytest.mark.parametrize("scope", ["session", "org", "server"])
def test_upload_cache_is_scoped_to_session_org_and_server(scope):
    session = ClientSession()
    other_session = ClientSession() if scope == "session" else session
    org_a = "tenant-a"
    org_b = "tenant-b" if scope == "org" else org_a
    server_a = "https://one.example"
    server_b = "https://two.example" if scope == "server" else server_a
    table = pa.Table.from_pydict({"value": [1, 2, 3]})
    first = _file_uploader(session, org_a, server_a, "file-a")
    second = _file_uploader(other_session, org_b, server_b, "file-b")

    first_result = first.create_and_post_file(table)
    second_result = second.create_and_post_file(table)

    assert first_result[0] == "file-a"
    assert second_result[0] == "file-b"
    second.create_file.assert_called_once()
    second.post_arrow.assert_called_once_with(table, "file-b", "erase=true")


def test_client_hypergraph_uses_bound_client_session(monkeypatch):
    client = GraphistryClient()
    received = []

    def capture_client(self, graph, raw_events, **kwargs):
        received.append(graph)
        return {"graph": graph}

    monkeypatch.setattr(Hypergraph, "hypergraph", capture_client)
    events = pd.DataFrame({"person": ["alice"]})
    result = client.hypergraph(events, verbose=False)

    assert received == [client]
    assert result["graph"] is client


def test_inherited_config_tracks_independent_child_session():
    parent = GraphistryClient()
    parent.session.api_token = "inherit-parent-token"

    child = parent.client(inherit=True)

    assert child._config["api_token"] == "inherit-parent-token"
    child._config["api_token"] = "inherit-child-token"
    assert child.session.api_token == "inherit-child-token"
    assert parent.session.api_token == "inherit-parent-token"
