"""An unreachable server raises an error that names the URL and the register() settings (#378)."""

from typing import Any, Callable
from unittest import mock

import pytest
import requests

import graphistry
from graphistry.arrow_uploader import ArrowUploader
from graphistry.exceptions import GraphistryConnectionError

SERVER = "https://graphistry.invalid"

CALLS = [
    ("post", "/api-token-auth/", lambda au: au.login("u", "p")),
    ("get", "/api/v2/auth/pkey/jwt/", lambda au: au.pkey_login("key-id", "key-secret")),
    ("post", "/api/v2/g/sso/oidc/login/", lambda au: au.sso_login()),
    ("post", "/api/v2/auth/token/refresh", lambda au: au.refresh("tok")),
    ("post", "/api-token-verify/", lambda au: au.verify("tok")),
]


@pytest.mark.parametrize("method, path, call", CALLS, ids=["login", "pkey_login", "sso_login", "refresh", "verify"])
@pytest.mark.parametrize(
    "original",
    [
        requests.exceptions.ConnectionError("Failed to establish a new connection: getaddrinfo failed"),
        requests.exceptions.ConnectTimeout("Connection to graphistry.invalid timed out"),
    ],
    ids=["connection_error", "connect_timeout"],
)
def test_unreachable_server_names_url_and_register_settings(
    method: str,
    path: str,
    call: Callable[[ArrowUploader], Any],
    original: requests.exceptions.ConnectionError,
) -> None:
    au = ArrowUploader(server_base_path=SERVER)
    with mock.patch(f"graphistry.arrow_uploader.requests.{method}", side_effect=original):
        with pytest.raises(GraphistryConnectionError) as exc_info:
            call(au)

    err = exc_info.value
    message = str(err)
    assert f"{SERVER}{path}" in message
    assert "graphistry.register(server=..., protocol=...)" in message
    assert str(original) in message
    assert err.url == f"{SERVER}{path}"
    assert err.__cause__ is original
    assert isinstance(err, requests.exceptions.ConnectionError)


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
