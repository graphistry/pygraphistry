"""GraphistryClient reports through the module logger (#2534); SSO login prompts are printed."""

import logging
import os
import subprocess
import sys
import types
from typing import List, Optional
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


_URL = "https://example.com/sso"
_COMPLETE = "Please run graphistry.sso_get_token() to complete the authentication"
_TERMINAL = [
    f"Please open a browser, browse to this URL, and sign in: {_URL}",
    "After, if you get timeout error, run graphistry.sso_get_token() to complete the authentication",
]
_NOTEBOOK = [
    "Please click the above URL to open browser to login",
    f"If you cannot see the URL, please open browser, browse to this URL: {_URL}",
    "Please close browser tab after SSO login to back to notebook",
]


def _login(
    client: GraphistryClient, capsys: pytest.CaptureFixture,
    timeout: Optional[int], opt_into: Optional[str], token: Optional[str] = None,
) -> List[str]:
    """The lines a user sees."""
    assert client._handle_auth_url(_URL, timeout, opt_into) == token  # type: ignore[arg-type]
    return capsys.readouterr().out.splitlines()


def _waiting_client(monkeypatch: pytest.MonkeyPatch, client: GraphistryClient, answers: List[Optional[str]]) -> mock.Mock:
    sleep = mock.Mock()
    monkeypatch.setattr(pygraphistry_module.time, "sleep", sleep)
    client.session = types.SimpleNamespace(org_name=None, sso_state="state")  # type: ignore[assignment]
    client._sso_get_token = mock.Mock(  # type: ignore[method-assign]
        side_effect=[(token, "org-name" if token else None) for token in answers])
    client._maybe_switch_org = mock.Mock()  # type: ignore[method-assign]
    client.api_token = mock.Mock(return_value="token")  # type: ignore[method-assign]
    return sleep


def _break_ipython_display(monkeypatch: pytest.MonkeyPatch, error: Exception) -> None:
    failing = mock.Mock(side_effect=error)
    monkeypatch.setitem(sys.modules, "IPython.core.display", types.SimpleNamespace(HTML=failing))
    monkeypatch.setitem(sys.modules, "IPython.display", types.SimpleNamespace(display=failing))


def test_sso_notebook_shows_the_link_and_the_address(
    capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    display = _install_fake_ipython(monkeypatch)

    assert _login(_client(), capsys, None, "display") == [*_NOTEBOOK, _COMPLETE]
    display.assert_called_once_with(f'<a href="{_URL}" target="_blank">Login SSO</a>')


def test_sso_browser_opens_it_and_shows_the_address(
    capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    open_browser = mock.Mock()
    monkeypatch.setitem(sys.modules, "webbrowser", types.SimpleNamespace(open=open_browser))
    monkeypatch.setattr("builtins.input", lambda prompt="": "")

    assert _login(_plain_client(monkeypatch), capsys, None, "browser") == [
        "Please minimize browser after your SSO login and go back to pygraphistry",
        f"If no browser opens, browse to this URL, and sign in: {_URL}",
        _COMPLETE,
    ]
    open_browser.assert_called_once_with(_URL)


def test_sso_terminal_shows_the_address(
    capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _login(_plain_client(monkeypatch), capsys, None, None) == [*_TERMINAL, _COMPLETE]


def test_sso_countdown_and_success_are_shown(
    capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _plain_client(monkeypatch)
    sleep = _waiting_client(monkeypatch, client, [None, "token"])

    assert _login(client, capsys, 5, None, "token") == [
        *_TERMINAL, "Waiting for token : 5 seconds ...", "Successfully logged in"]
    assert (client.session.org_name, client.session.sso_state) == ("org-name", None)
    client._maybe_switch_org.assert_called_once_with("org-name")  # type: ignore[attr-defined]
    assert sleep.call_args_list == [mock.call(1)] * 2


@pytest.mark.parametrize("opt_into", [None, "display"])
@pytest.mark.parametrize("error", [ImportError("missing"), RuntimeError("binary mismatch"), ValueError("numpy.dtype size changed")],
                         ids=lambda error: type(error).__name__)
def test_the_wait_pauses_and_ends_without_a_working_ipython(
    capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch,
    error: Exception, opt_into: Optional[str],
) -> None:
    client = _plain_client(monkeypatch)
    _break_ipython_display(monkeypatch, error)
    sleep = _waiting_client(monkeypatch, client, [None] * 3)

    assert _login(client, capsys, 3, opt_into) == [
        *_TERMINAL, "Waiting for token : 3 seconds ...", f"{_COMPLETE} after you have authenticated via SSO"]
    assert client._sso_get_token.call_count == 3  # type: ignore[attr-defined]
    assert client.session.sso_state == "state"  # kept, so that sso_get_token() can finish the login
    assert sleep.call_args_list == [mock.call(1)] * 4


def test_the_notebook_countdown_is_displayed_every_ten_seconds(
    capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    display = _install_fake_ipython(monkeypatch)
    client = _client()
    _waiting_client(monkeypatch, client, [None] * 11)

    lines = _login(client, capsys, 11, "display")

    assert lines == [*_NOTEBOOK, f"{_COMPLETE} after you have authenticated via SSO"]
    assert [call.args[0] for call in display.call_args_list][1:] == [
        "<strong>Waiting for token : 11 seconds ...</strong>", "<strong>Waiting for token : 1 seconds ...</strong>"]


@pytest.mark.parametrize("where", ["in_ipython", "in_databricks"])
def test_a_notebook_or_databricks_gets_the_link(
    capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch, where: str
) -> None:
    display = _install_fake_ipython(monkeypatch)
    client = _plain_client(monkeypatch)
    monkeypatch.setattr(pygraphistry_module, where, lambda: True)

    assert _login(client, capsys, None, None) == [*_NOTEBOOK, _COMPLETE]
    display.assert_called_once()


@pytest.mark.parametrize("error", [ValueError("no login"), ConnectionError("server gone")], ids=lambda error: type(error).__name__)
def test_an_error_from_the_token_request_reaches_the_caller(monkeypatch: pytest.MonkeyPatch, error: Exception) -> None:
    client = _plain_client(monkeypatch)
    _waiting_client(monkeypatch, client, [])
    client._sso_get_token = mock.Mock(side_effect=error)  # type: ignore[method-assign]

    with pytest.raises(type(error), match=str(error)):
        client._handle_auth_url(_URL, 3, None)


_SCRIPT = """
import sys
import graphistry

if {broken}:
    class Broken:
        def find_spec(self, name, path=None, target=None):
            if name.split(".")[0] == "IPython":
                raise RuntimeError("mismatched install")
    sys.meta_path.insert(0, Broken())
graphistry.client()._handle_auth_url({url!r}, None, {opt_into!r})
"""


@pytest.mark.parametrize("log_level", [None, "ERROR"])
@pytest.mark.parametrize("broken", [False, True])
@pytest.mark.parametrize("opt_into", [None, "display"])
def test_a_script_shows_the_address_whatever_the_log_level(
    log_level: Optional[str], broken: bool, opt_into: Optional[str]
) -> None:
    env = {name: value for name, value in os.environ.items() if name != "LOG_LEVEL"}
    if log_level:
        env["LOG_LEVEL"] = log_level

    done = subprocess.run(
        [sys.executable, "-c", _SCRIPT.format(broken=broken, url=_URL, opt_into=opt_into)],
        env=env, capture_output=True, text=True, timeout=120, check=True)

    assert _URL in done.stdout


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
