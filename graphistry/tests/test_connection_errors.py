"""Direct server calls outside ArrowUploader raise GraphistryConnectionError (#2588)."""

from typing import Any, Callable
from unittest import mock

import pytest
import requests

import graphistry
from graphistry.ArrowFileUploader import ArrowFileUploader
from graphistry.arrow_uploader import ArrowUploader
from graphistry.exceptions import GraphistryConnectionError

SERVER = "https://graphistry.invalid"
TIGER = "https://tg.invalid"
TIGER_PWD = "tiger-secret"


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Any:
    client = graphistry.client()
    monkeypatch.setattr(client.session, "hostname", "graphistry.invalid")
    monkeypatch.setattr(client.session, "protocol", "https")
    monkeypatch.setattr(client.session, "api_token", "tok")
    return client


def _tigergraph(client: Any) -> Any:
    return client.tigergraph(protocol="https", server="tg.invalid", db="g", pwd=TIGER_PWD)


CALLS = [
    pytest.param(
        "post",
        f"{SERVER}/api/v2/files/",
        lambda _: ArrowFileUploader(ArrowUploader(server_base_path=SERVER, token="tok")).create_file(),
        id="ArrowFileUploader.create_file",
    ),
    pytest.param(
        "post",
        f"{SERVER}/api/v2/datasets/ds-1/python",
        lambda c: c.bind().python_remote_g("def task(g):\n    return g", dataset_id="ds-1", api_token="tok"),
        id="python_remote",
    ),
    pytest.param(
        "post",
        f"{SERVER}/api/v2/etl/datasets/ds-1/gfql/all",
        lambda c: c.bind().gfql_remote([], dataset_id="ds-1", api_token="tok"),
        id="gfql_remote",
    ),
    pytest.param(
        "get",
        f"{SERVER}/api/v2/upload/datasets/ds-1",
        lambda c: c.from_dataset_id("ds-1", api_token="tok"),
        id="from_dataset_id",
    ),
    pytest.param(
        "post",
        f"{SERVER}/api/v2/o/my-org/switch/",
        lambda c: c.switch_org("my-org"),
        id="switch_org",
    ),
    pytest.param(
        "get",
        f"{TIGER}:9000/query/g/my_query",
        lambda c: _tigergraph(c).gsql_endpoint("my_query"),
        id="tigergraph_gsql_endpoint",
    ),
    pytest.param(
        "post",
        f"{TIGER}:14240/gsqlserver/interpreted_query",
        lambda c: _tigergraph(c).gsql("INTERPRET QUERY () FOR GRAPH g { PRINT 1; }"),
        id="tigergraph_gsql",
    ),
]


@pytest.mark.parametrize("method, url, call", CALLS)
def test_unreachable_server_names_url(method: str, url: str, call: Callable[[Any], Any], client: Any) -> None:
    original = requests.exceptions.ConnectionError("Failed to establish a new connection: getaddrinfo failed")
    with mock.patch(f"requests.{method}", side_effect=original):
        with pytest.raises(GraphistryConnectionError) as exc_info:
            call(client)

    err = exc_info.value
    assert err.url == url
    assert url in str(err)
    assert TIGER_PWD not in str(err)
    assert err.__cause__ is original
    assert isinstance(err, requests.exceptions.ConnectionError)
