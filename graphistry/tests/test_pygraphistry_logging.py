"""GraphistryClient reports through the module logger, not print() (#2534)."""

import logging
import sys
import types
from typing import List
from unittest import mock

import pytest

from graphistry import pygraphistry as pygraphistry_module
from graphistry.exceptions import TokenExpireException
from graphistry.messages import MSG_REGISTER_ENTER_SSO_LOGIN
from graphistry.pygraphistry import GraphistryClient

LOGGER = "graphistry.pygraphistry"


def _messages(caplog: pytest.LogCaptureFixture, level: int) -> List[str]:
    return [r.getMessage() for r in caplog.records if r.name == LOGGER and r.levelno == level]


def _client() -> GraphistryClient:
    return GraphistryClient.__new__(GraphistryClient)


def _install_fake_ipython(monkeypatch: pytest.MonkeyPatch) -> mock.Mock:
    display = mock.Mock()
    core_display = types.SimpleNamespace(HTML=mock.Mock(side_effect=lambda value: value))
    monkeypatch.setitem(sys.modules, "IPython", types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "IPython.core", types.SimpleNamespace(display=core_display))
    monkeypatch.setitem(sys.modules, "IPython.core.display", core_display)
    monkeypatch.setitem(sys.modules, "IPython.display", types.SimpleNamespace(display=display))
    return display


def _plain_client(monkeypatch: pytest.MonkeyPatch) -> GraphistryClient:
    monkeypatch.setattr(pygraphistry_module, "in_ipython", lambda: False)
    monkeypatch.setattr(pygraphistry_module, "in_databricks", lambda: False)
    return _client()


def test_nodexl_engine_warning_is_logged_not_printed(
    caplog: pytest.LogCaptureFixture, capsys: pytest.CaptureFixture
) -> None:
    client = _client()
    plotter = mock.Mock()
    plotter.nodexl.return_value = "plotter"
    client._plotter = mock.Mock(return_value=plotter)  # type: ignore[method-assign]

    with caplog.at_level(logging.WARNING, logger=LOGGER):
        result = client.nodexl("book.xlsx", engine="openpyxl")

    assert result == "plotter"
    plotter.nodexl.assert_called_once_with("book.xlsx", "default", "openpyxl", False)
    assert _messages(caplog, logging.WARNING) == [
        "Engine currently ignored, please contact if critical"
    ]
    assert capsys.readouterr().out == ""


def test_sso_display_instructions_are_logged(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    display = _install_fake_ipython(monkeypatch)
    client = _client()

    with caplog.at_level(logging.INFO, logger=LOGGER):
        result = client._handle_auth_url("https://example.com/sso", None, "display")

    assert result is None
    display.assert_called_once()
    assert _messages(caplog, logging.INFO) == [
        "Please click the above URL to open browser to login",
        "If you cannot see the URL, please open browser, browse to this URL: https://example.com/sso",
        "Please close browser tab after SSO login to back to notebook",
        "Please run graphistry.sso_get_token() to complete the authentication",
    ]


def test_sso_browser_instructions_are_logged(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _plain_client(monkeypatch)
    open_browser = mock.Mock()
    monkeypatch.setitem(sys.modules, "webbrowser", types.SimpleNamespace(open=open_browser))
    monkeypatch.setattr("builtins.input", lambda prompt="": "")

    with caplog.at_level(logging.INFO, logger=LOGGER):
        result = client._handle_auth_url("https://example.com/sso", None, "browser")

    assert result is None
    open_browser.assert_called_once_with("https://example.com/sso")
    assert _messages(caplog, logging.INFO) == [
        "Please minimize browser after your SSO login and go back to pygraphistry",
        "Please run graphistry.sso_get_token() to complete the authentication",
    ]


def test_sso_plain_instructions_are_logged(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _plain_client(monkeypatch)

    with caplog.at_level(logging.INFO, logger=LOGGER):
        result = client._handle_auth_url("https://example.com/sso", None, None)

    assert result is None
    assert _messages(caplog, logging.INFO) == [
        "Please open a browser, browse to this URL, and sign in: https://example.com/sso",
        "After, if you get timeout error, run graphistry.sso_get_token() to complete the authentication",
        "Please run graphistry.sso_get_token() to complete the authentication",
    ]


def test_sso_countdown_and_success_are_logged(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_fake_ipython(monkeypatch)
    client = _plain_client(monkeypatch)
    monkeypatch.setattr(pygraphistry_module.time, "sleep", lambda seconds: None)
    client.session = types.SimpleNamespace(org_name=None, sso_state="state")  # type: ignore[assignment]
    client._sso_get_token = mock.Mock(  # type: ignore[method-assign]
        side_effect=[(None, None), ("token", "org-name")]
    )
    client._maybe_switch_org = mock.Mock()  # type: ignore[method-assign]
    client.api_token = mock.Mock(return_value="token")  # type: ignore[method-assign]

    with caplog.at_level(logging.INFO, logger=LOGGER):
        result = client._handle_auth_url("https://example.com/sso", 5, None)

    assert result == "token"
    assert client.session.org_name == "org-name"
    assert client.session.sso_state is None
    assert _messages(caplog, logging.INFO) == [
        "Please open a browser, browse to this URL, and sign in: https://example.com/sso",
        "After, if you get timeout error, run graphistry.sso_get_token() to complete the authentication",
        "Waiting for token : 5 seconds ...",
        "Successfully logged in",
    ]


def test_sso_timeout_is_logged(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_fake_ipython(monkeypatch)
    client = _plain_client(monkeypatch)
    monkeypatch.setattr(pygraphistry_module.time, "sleep", lambda seconds: None)
    client.session = types.SimpleNamespace(org_name=None, sso_state="state")  # type: ignore[assignment]
    client._sso_get_token = mock.Mock(return_value=(None, None))  # type: ignore[method-assign]

    with caplog.at_level(logging.INFO, logger=LOGGER):
        result = client._handle_auth_url("https://example.com/sso", 1, None)

    assert result is None
    assert _messages(caplog, logging.INFO)[-1] == (
        "Please run graphistry.sso_get_token() to complete the authentication "
        "after you have authenticated via SSO"
    )


def test_register_sso_entry_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    client = GraphistryClient()
    client.sso_login = mock.Mock(return_value=None)  # type: ignore[method-assign]

    with caplog.at_level(logging.INFO, logger=LOGGER):
        result = client.register(org_name="org-name")

    assert result is client
    client.sso_login.assert_called_once_with(
        "org-name", None, sso_timeout=50, sso_opt_into_type=None
    )
    assert _messages(caplog, logging.INFO) == [MSG_REGISTER_ENTER_SSO_LOGIN]


def test_refresh_expired_token_warning_is_logged(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _client()
    client.session = types.SimpleNamespace(  # type: ignore[assignment]
        _is_authenticated=True, org_name="org-name"
    )
    client.org_name = mock.Mock(return_value="org-name")  # type: ignore[method-assign]
    client.protocol = mock.Mock(return_value="https")  # type: ignore[method-assign]
    client.server = mock.Mock(return_value="example.com")  # type: ignore[method-assign]
    client.certificate_validation = mock.Mock(return_value=True)  # type: ignore[method-assign]
    client.store_token_creds_in_memory = mock.Mock(return_value=True)  # type: ignore[method-assign]
    client.relogin = mock.Mock(return_value="fresh-token")  # type: ignore[method-assign]
    monkeypatch.setattr(
        pygraphistry_module,
        "ArrowUploader",
        mock.Mock(side_effect=TokenExpireException("expired")),
    )

    with caplog.at_level(logging.WARNING, logger=LOGGER):
        result = client.refresh(token="old-token")

    assert result == "fresh-token"
    assert _messages(caplog, logging.WARNING) == ["Token is expired, you need to relogin"]
