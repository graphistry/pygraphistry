"""An unreachable server raises an error that names the URL and the register() settings (#378)."""

from pathlib import Path
from typing import Any, Callable
from unittest import mock

import pyarrow as pa
import pytest
import requests

import graphistry
from graphistry.arrow_uploader import ArrowUploader
from graphistry.exceptions import GraphistryConnectionError

SERVER = "https://graphistry.invalid"
ENCODINGS = {"bindings": {}}


def _post_file(au: ArrowUploader, tmp_path: Path) -> Any:
    edges_csv = tmp_path / "edges.csv"
    edges_csv.write_text("s,d\n1,2\n")
    return au.post_file(str(edges_csv))


def _create_dataset(au: ArrowUploader, tmp_path: Path) -> Any:
    return au.create_dataset({"node_encodings": ENCODINGS, "edge_encodings": ENCODINGS}, warn=False)


CALLS = [
    pytest.param("post", "/api-token-auth/", lambda au, _: au.login("u", "p"), id="login"),
    pytest.param("get", "/api/v2/auth/pkey/jwt/", lambda au, _: au.pkey_login("key-id", "key-secret"), id="pkey_login"),
    pytest.param("post", "/api/v2/g/sso/oidc/login/", lambda au, _: au.sso_login(), id="sso_login"),
    pytest.param("get", "/api/v2/o/sso/oidc/jwt/mock-state/", lambda au, _: au.sso_get_token("mock-state"), id="sso_get_token"),
    pytest.param("post", "/api/v2/auth/token/refresh", lambda au, _: au.refresh("tok"), id="refresh"),
    pytest.param("post", "/api-token-verify/", lambda au, _: au.verify("tok"), id="verify"),
    pytest.param("post", "/api/v2/upload/datasets/", _create_dataset, id="create_dataset"),
    pytest.param("post", "/api/v2/share/link/", lambda au, _: au.post_share_link("ds-1"), id="post_share_link"),
    pytest.param(
        "post",
        "/api/v2/upload/datasets/ds-1/edges/arrow?erase=true",
        lambda au, _: au.post_arrow_generic("api/v2/upload/datasets/ds-1/edges/arrow", "tok", pa.table({"s": [1]}), "erase=true"),
        id="post_arrow_generic",
    ),
    pytest.param("post", "/api/v2/upload/datasets/ds-1/edges/csv", _post_file, id="post_file"),
]


@pytest.mark.parametrize("method, path, call", CALLS)
def test_unreachable_server_names_url_and_register_settings(
    method: str,
    path: str,
    call: Callable[[ArrowUploader, Path], Any],
    tmp_path: Path,
) -> None:
    au = ArrowUploader(server_base_path=SERVER, token="tok", dataset_id="ds-1")
    original = requests.exceptions.ConnectionError("Failed to establish a new connection: getaddrinfo failed")
    with mock.patch(f"graphistry.arrow_uploader.requests.{method}", side_effect=original):
        with pytest.raises(GraphistryConnectionError) as exc_info:
            call(au, tmp_path)

    err = exc_info.value
    message = str(err)
    assert f"{SERVER}{path}" in message
    assert "graphistry.register(server=..., protocol=...)" in message
    assert str(original) in message
    assert err.url == f"{SERVER}{path}"
    assert err.__cause__ is original
    assert isinstance(err, requests.exceptions.ConnectionError)


def test_connect_timeout_is_explained() -> None:
    au = ArrowUploader(server_base_path=SERVER)
    original = requests.exceptions.ConnectTimeout("Connection to graphistry.invalid timed out")
    with mock.patch("graphistry.arrow_uploader.requests.post", side_effect=original):
        with pytest.raises(GraphistryConnectionError, match="/api-token-auth/") as exc_info:
            au.login("u", "p")
    assert exc_info.value.__cause__ is original


def test_register_reports_unreachable_server() -> None:
    client = graphistry.client()
    original = requests.exceptions.ConnectionError("getaddrinfo failed")
    with mock.patch("graphistry.arrow_uploader.requests.post", side_effect=original):
        with pytest.raises(GraphistryConnectionError, match="https://graphistry.invalid/api-token-auth/"):
            client.register(api=3, username="u", password="p", server="graphistry.invalid", protocol="https")


def test_other_request_errors_are_not_rewrapped() -> None:
    au = ArrowUploader(server_base_path=SERVER)
    original = requests.exceptions.ReadTimeout("read timed out")
    with mock.patch("graphistry.arrow_uploader.requests.post", side_effect=original):
        with pytest.raises(requests.exceptions.ReadTimeout) as exc_info:
            au.login("u", "p")
    assert exc_info.value is original


def test_sso_login_idp_without_org_raises_value_error() -> None:
    au = ArrowUploader(server_base_path=SERVER)
    with mock.patch("graphistry.arrow_uploader.requests.post") as post:
        with pytest.raises(ValueError, match="idp_name requires org_name"):
            au.sso_login(idp_name="mock-idp")
    post.assert_not_called()
