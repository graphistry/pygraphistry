"""GraphistryClient reports through the module logger, not print() (#2534)."""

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


_ADDRESS = [
    "Please open a browser, browse to this URL, and sign in: https://example.com/sso",
    "After, if you get timeout error, run graphistry.sso_get_token() to complete the authentication",
]
_COMPLETE = "Please run graphistry.sso_get_token() to complete the authentication"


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
    ]
    assert _messages(caplog, logging.WARNING) == [_COMPLETE]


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
    ]
    assert _messages(caplog, logging.WARNING) == [_COMPLETE]


def test_sso_plain_instructions_are_logged(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _plain_client(monkeypatch)

    with caplog.at_level(logging.INFO, logger=LOGGER):
        result = client._handle_auth_url("https://example.com/sso", None, None)

    assert result is None
    assert _messages(caplog, logging.WARNING) == [*_ADDRESS, _COMPLETE]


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
    assert _messages(caplog, logging.WARNING) == _ADDRESS
    assert _messages(caplog, logging.INFO) == [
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
    assert _messages(caplog, logging.WARNING)[-1] == (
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


_LOGIN = """
import sys
import graphistry
from graphistry import pygraphistry as module

if {broken}:
    class Broken:
        def find_spec(self, name, path=None, target=None):
            if name.split(".")[0] == "IPython":
                raise RuntimeError("mismatched install")
    sys.meta_path.insert(0, Broken())
module.time.sleep = lambda seconds: None
client = graphistry.client()
client._sso_get_token = lambda: (None, None)
assert client._handle_auth_url("https://example.com/sso", {timeout}, {opt_into!r}) is None
"""


@pytest.mark.parametrize("broken, opt_into", [(False, None), (True, None), (True, "display")])
@pytest.mark.parametrize("timeout", [None, 2])
def test_the_login_address_is_shown_at_the_default_log_level(
    broken: bool, opt_into: Optional[str], timeout: Optional[int]
) -> None:
    env = {name: value for name, value in os.environ.items() if name != "LOG_LEVEL"}

    done = subprocess.run(
        [sys.executable, "-c", _LOGIN.format(broken=broken, timeout=timeout, opt_into=opt_into)],
        env=env, capture_output=True, text=True, timeout=120, check=True)

    assert "browse to this URL, and sign in: https://example.com/sso" in done.stderr
    assert "graphistry.sso_get_token()" in done.stderr
    assert "HTML object" not in done.stdout


@pytest.mark.parametrize("error", [ImportError("missing"), RuntimeError("binary mismatch"), ValueError("numpy.dtype size changed")],
                         ids=lambda error: type(error).__name__)
@pytest.mark.parametrize("opt_into", [None, "display"])
def test_the_wait_for_a_token_pauses_and_ends_without_a_working_ipython(
    monkeypatch: pytest.MonkeyPatch, error: Exception, opt_into: Optional[str]
) -> None:
    client = _plain_client(monkeypatch)
    failing = mock.Mock(side_effect=error)
    monkeypatch.setitem(sys.modules, "IPython.core.display", types.SimpleNamespace(HTML=failing))
    monkeypatch.setitem(sys.modules, "IPython.display", types.SimpleNamespace(display=failing))
    sleep = mock.Mock()
    monkeypatch.setattr(pygraphistry_module.time, "sleep", sleep)
    client._sso_get_token = mock.Mock(side_effect=[(None, None)] * 3)  # type: ignore[method-assign]

    assert client._handle_auth_url("https://example.com/sso", 3, opt_into) is None
    assert client._sso_get_token.call_count == 3
    assert sleep.call_args_list == [mock.call(1)] * 4


def test_the_notebook_link_and_countdown_are_displayed(monkeypatch: pytest.MonkeyPatch) -> None:
    display = _install_fake_ipython(monkeypatch)
    client = _client()
    monkeypatch.setattr(pygraphistry_module.time, "sleep", lambda seconds: None)
    client._sso_get_token = mock.Mock(return_value=(None, None))  # type: ignore[method-assign]

    client._handle_auth_url("https://example.com/sso", 11, "display")

    assert [call.args[0] for call in display.call_args_list] == [
        '<a href="https://example.com/sso" target="_blank">Login SSO</a>',
        "<strong>Waiting for token : 11 seconds ...</strong>",
        "<strong>Waiting for token : 1 seconds ...</strong>",
    ]


def test_an_error_from_the_token_request_reaches_the_caller(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _plain_client(monkeypatch)
    monkeypatch.setattr(pygraphistry_module.time, "sleep", lambda seconds: None)
    client._sso_get_token = mock.Mock(side_effect=ConnectionError("server gone"))  # type: ignore[method-assign]

    with pytest.raises(ConnectionError):
        client._handle_auth_url("https://example.com/sso", 3, None)
