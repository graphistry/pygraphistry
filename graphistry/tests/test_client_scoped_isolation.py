"""Fail-closed regressions for client-bound hypergraph and inherited configuration."""

import pandas as pd
import pytest
import requests

from graphistry.hyper import Hypergraph
from graphistry.pygraphistry import GraphistryClient


@pytest.fixture(autouse=True)
def block_unexpected_http(monkeypatch):
    calls = []

    def unexpected_http(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("Unexpected outbound HTTP call in offline test")

    monkeypatch.setattr(requests.Session, "request", unexpected_http)
    yield
    assert calls == [], "Offline isolation test attempted unmocked HTTP"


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


def test_client_hypergraph_result_is_bound_to_client():
    client = GraphistryClient()
    events = pd.DataFrame({"person": ["alice"], "place": ["x"]})

    result = client.hypergraph(events, verbose=False)

    assert result["graph"].session is client.session
