"""SSO login keeps waiting for the sign-in until ``sso_timeout``; only HTTP calls and the clock are stubbed."""

import json
import logging
from typing import Dict, List, Optional, Type, Union
from unittest import mock

import pytest
import requests

from graphistry import pygraphistry as pygraphistry_module
from graphistry.exceptions import GraphistryConnectionError, SsoException
from graphistry.pygraphistry import GraphistryClient

_AUTH_URL = "https://idp.example.com/login"
_Answer = Union[requests.Response, Exception]


def _response(body: Union[Dict[str, object], str], status_code: int = 200) -> requests.Response:
    """Build a real ``requests`` response with a JSON body, or with raw text when ``body`` is a string."""
    response = requests.Response()
    response.status_code = status_code
    response._content = (body if isinstance(body, str) else json.dumps(body)).encode()
    return response


def _signed_in(org: str = "my-org") -> requests.Response:
    """The server's answer once the user has signed in."""
    return _response({"status": "OK", "data": {"token": "new-token", "active_organization": {"slug": org}}})


# These answers meant "no token yet" before 0.45.10; which one a real server sends is not confirmed.
_PENDING = {
    "err-200": _response({"status": "ERR", "message": "not signed in yet"}),
    "err-404": _response({"status": "ERR", "message": "not signed in yet"}, 404),
    "ok-without-token": _response({"status": "OK", "message": "not signed in yet", "data": {}}),
    "ok-null-data": _response({"status": "OK", "message": "not signed in yet", "data": None}),
}


class _Server:
    """Stands in for the Graphistry server: answers each token check in turn, repeating the last answer."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.answers: List[_Answer] = []
        self.checks = 0
        self.sleep = mock.Mock()
        monkeypatch.setattr(requests, "get", self._get)
        monkeypatch.setattr(requests, "post", self._post)
        monkeypatch.setattr(pygraphistry_module.time, "sleep", self.sleep)
        monkeypatch.setattr(pygraphistry_module, "in_ipython", lambda: False)
        monkeypatch.setattr(pygraphistry_module, "in_databricks", lambda: False)

    def _get(self, url: str, **kwargs: object) -> requests.Response:
        assert url.endswith("/sso/oidc/jwt/my-state/")
        answer = self.answers[min(self.checks, len(self.answers) - 1)]
        self.checks += 1
        if isinstance(answer, Exception):
            raise answer
        return answer

    def _post(self, url: str, **kwargs: object) -> requests.Response:
        if "/sso/oidc/login/" in url:
            return _response({"status": "OK", "data": {"state": "my-state", "auth_url": _AUTH_URL}})
        assert url.endswith("/switch/")
        return _response({"status": "OK", "data": {}})


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> _Server:
    """A stub server, with no token taken from the environment."""
    monkeypatch.delenv("GRAPHISTRY_API_TOKEN", raising=False)
    return _Server(monkeypatch)


def _register(client: GraphistryClient, sso_timeout: Optional[int]) -> None:
    client.register(api=3, protocol="https", server="example.com", org_name="my-org", idp_name="my-idp",
                    sso_timeout=sso_timeout)  # type: ignore[arg-type]


@pytest.mark.parametrize("pending", list(_PENDING.values()), ids=list(_PENDING))
def test_register_waits_until_the_user_has_signed_in(
    server: _Server, capsys: pytest.CaptureFixture, pending: requests.Response
) -> None:
    server.answers = [pending, pending, _signed_in()]
    client = GraphistryClient()

    _register(client, 50)

    assert server.checks == 3
    assert server.sleep.call_args_list == [mock.call(1)] * 3
    assert (client.api_token(), client.org_name(), client.session.sso_state) == ("new-token", "my-org", None)
    assert client.session._is_authenticated
    assert capsys.readouterr().out.splitlines()[-1] == "Successfully logged in"


@pytest.mark.parametrize("pending", list(_PENDING.values()), ids=list(_PENDING))
def test_the_wait_ends_at_the_timeout_and_the_login_can_be_finished_later(
    server: _Server, capsys: pytest.CaptureFixture, pending: requests.Response
) -> None:
    server.answers = [pending]
    client = GraphistryClient()

    _register(client, 5)

    assert server.checks == 5
    assert client.api_token() is None and not client.session._is_authenticated
    answer = "not signed in yet" if pending.json()["status"] == "ERR" else "SSO response missing JWT token; cannot complete login"
    assert capsys.readouterr().out.splitlines()[-2:] == [
        f"No login after 5 seconds. Last answer from the server: {answer}",
        "Please run graphistry.sso_get_token() to complete the authentication after you have authenticated via SSO",
    ]

    server.answers = [_signed_in()]
    assert client.sso_get_token() == "new-token"
    assert client.session._is_authenticated


@pytest.mark.parametrize("pending", list(_PENDING.values()), ids=list(_PENDING))
def test_a_token_from_an_earlier_login_does_not_end_the_wait(server: _Server, pending: requests.Response) -> None:
    server.answers = [pending, _signed_in()]
    client = GraphistryClient()
    client.api_token("old-token")

    client.sso_login("my-org", "my-idp", sso_timeout=5)

    assert server.checks == 2
    assert client.api_token() == "new-token"


def test_an_old_token_is_not_a_login_when_the_user_never_signs_in(
    server: _Server, capsys: pytest.CaptureFixture
) -> None:
    server.answers = [_PENDING["err-200"]]
    client = GraphistryClient()
    client.api_token("old-token")

    client.sso_login("my-org", "my-idp", sso_timeout=3)

    assert not client.session._is_authenticated
    assert "Successfully logged in" not in capsys.readouterr().out


@pytest.mark.parametrize("answer, error, message", [
    (_response({"detail": "server error"}, 500), Exception, "server error"),
    (_response("<html>bad gateway</html>", 502), ValueError, "Expecting value"),
    (requests.exceptions.ConnectionError("refused"), GraphistryConnectionError, "example.com"),
], ids=["no-status", "not-json", "connection-error"])
def test_other_failures_are_raised_at_the_first_check(
    server: _Server, answer: _Answer, error: Type[Exception], message: str
) -> None:
    server.answers = [answer]

    with pytest.raises(error, match=message) as raised:
        _register(GraphistryClient(), 5)

    assert server.checks == 1
    assert not isinstance(raised.value, SsoException)


def test_a_login_to_another_org_is_raised_at_the_first_check(server: _Server) -> None:
    server.answers = [_signed_in("other-org")]
    client = GraphistryClient()
    client.session.org_name = "my-org"

    with pytest.raises(Exception, match="other-org") as raised:
        client.sso_login("my-org", "my-idp", sso_timeout=5)

    assert server.checks == 1
    assert not isinstance(raised.value, SsoException)


@pytest.mark.parametrize("pending", list(_PENDING.values()), ids=list(_PENDING))
def test_waiting_writes_no_error_logs(
    server: _Server, caplog: pytest.LogCaptureFixture, pending: requests.Response
) -> None:
    server.answers = [pending]

    with caplog.at_level(logging.INFO):
        _register(GraphistryClient(), 3)

    assert server.checks == 3
    assert [record.getMessage() for record in caplog.records if record.levelno >= logging.WARNING] == []


def test_a_server_failure_is_still_logged(server: _Server, caplog: pytest.LogCaptureFixture) -> None:
    server.answers = [_response({"detail": "server error"}, 500)]

    with caplog.at_level(logging.ERROR), pytest.raises(Exception, match="server error"):
        _register(GraphistryClient(), 3)

    assert any("HTTP 500" in record.getMessage() for record in caplog.records)


def test_sso_get_token_says_that_the_sign_in_is_not_finished(server: _Server) -> None:
    server.answers = [_PENDING["err-200"], _signed_in()]
    client = GraphistryClient()

    _register(client, None)

    assert server.checks == 0
    server.sleep.assert_not_called()
    with pytest.raises(SsoException, match="not signed in yet"):
        client.sso_get_token()
    assert client.sso_get_token() == "new-token"
