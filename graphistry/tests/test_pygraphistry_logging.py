"""GraphistryClient reports through the module logger (#2534); SSO login prompts are printed."""

import logging
import os
import subprocess
import sys
import threading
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

    assert lines == [*_NOTEBOOK, "Waiting for token : 11 seconds ...", "Waiting for token : 1 seconds ...",
                     f"{_COMPLETE} after you have authenticated via SSO"]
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


def test_a_timeout_that_is_not_a_number_is_an_error_not_an_endless_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _plain_client(monkeypatch)
    _waiting_client(monkeypatch, client, [None])

    with pytest.raises(TypeError):
        client._handle_auth_url(_URL, "3", None)  # type: ignore[arg-type]


@pytest.mark.parametrize("opt_into, shown", [(None, _TERMINAL), ("display", _NOTEBOOK)])
def test_register_shows_the_login_prompts(
    capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch, opt_into: Optional[str], shown: List[str]
) -> None:
    _install_fake_ipython(monkeypatch)
    monkeypatch.setattr(pygraphistry_module, "in_ipython", lambda: False)
    monkeypatch.setattr(pygraphistry_module, "in_databricks", lambda: False)
    answer = types.SimpleNamespace(token=None, sso_state="state", sso_auth_url=_URL)
    login = mock.Mock(return_value=answer)
    monkeypatch.setattr(pygraphistry_module.ArrowUploader, "sso_login", login)
    client = pygraphistry_module.GraphistryClient()

    client.register(api=3, protocol="https", server="example.com", org_name="my-org", idp_name="my-idp",
                    sso_timeout=None, sso_opt_into_type=opt_into)  # type: ignore[arg-type]

    login.assert_called_once_with("my-org", "my-idp")
    assert capsys.readouterr().out.splitlines() == [*shown, _COMPLETE]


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


_WAITING_SCRIPT = """
import logging, sys
import graphistry
if {configured}:
    logging.basicConfig(level=logging.INFO, stream=sys.stdout)
client = graphistry.client()
client._sso_get_token = lambda: (sys.stdin.readline().strip() or None, "org-name")
client._maybe_switch_org = lambda org: None
client.api_token = lambda *args: "token"
client._handle_auth_url({url!r}, 5, None)
sys.stderr.write("LOGIN-FINISHED")
"""


def _start_waiting_login(configured: bool = False) -> "subprocess.Popen[str]":
    env = {name: value for name, value in os.environ.items() if name not in ("LOG_LEVEL", "PYTHONUNBUFFERED")}
    return subprocess.Popen(
        [sys.executable, "-c", _WAITING_SCRIPT.format(url=_URL, configured=configured)],
        env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


@pytest.mark.parametrize("configured", [False, True], ids=["no-logging", "logging-configured"])
def test_a_piped_script_shows_the_address_while_it_still_waits(configured: bool) -> None:
    process = _start_waiting_login(configured)
    assert process.stdin is not None and process.stdout is not None
    seen: List[str] = []
    reader = threading.Thread(target=lambda: seen.append(process.stdout.readline()), daemon=True)
    try:
        reader.start()
        reader.join(timeout=60)
        assert not reader.is_alive() and process.poll() is None, "nothing shown while the login waits"
        assert seen == [_TERMINAL[0] + "\n"]
        out, err = process.communicate("token\n", timeout=60)
    finally:
        process.kill()
    assert _URL not in out and "LOGIN-FINISHED" in err


def test_a_closed_pipe_does_not_fail_the_login() -> None:
    process = _start_waiting_login()
    assert process.stdin is not None and process.stdout is not None and process.stderr is not None
    try:
        process.stdout.close()
        process.stdin.write("token\n")
        process.stdin.close()
        err = process.stderr.read()
        process.wait(timeout=60)
    finally:
        process.kill()
    assert "LOGIN-FINISHED" in err, err


def test_browser_login_shows_the_address_before_it_waits_for_enter(
    capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _plain_client(monkeypatch)
    order: List[str] = []
    monkeypatch.setattr("builtins.input", lambda prompt="": order.append("enter:" + capsys.readouterr().out))
    monkeypatch.setattr("webbrowser.open", lambda url: order.append("open:" + url))

    client._handle_auth_url(_URL, None, "browser")

    assert len(order) == 2 and _URL in order[0] and order[0].startswith("enter:") and order[1] == "open:" + _URL


def test_the_timeout_exception_stays_importable_from_pygraphistry() -> None:
    assert pygraphistry_module.SsoRetrieveTokenTimeoutException.__name__ == "SsoRetrieveTokenTimeoutException"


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


@pytest.fixture
def real_shell(monkeypatch: pytest.MonkeyPatch, tmp_path):
    """A real in-process IPython shell; ``kernel=True`` gives it the config a notebook kernel has."""
    pytest.importorskip("IPython")
    from IPython.core.interactiveshell import InteractiveShell
    from traitlets.config import Config

    monkeypatch.setenv("IPYTHONDIR", str(tmp_path))
    monkeypatch.delenv("DATABRICKS_RUNTIME_VERSION", raising=False)
    InteractiveShell.clear_instance()

    def make(kernel: bool):
        config = Config()
        config.HistoryManager.enabled = False
        if kernel:
            config.IPKernelApp.parent_appname = "ipython-notebook"
        return InteractiveShell.instance(config=config)

    yield make
    InteractiveShell.clear_instance()


def _login_in_cell(shell, client: GraphistryClient):
    """(printed lines, displayed HTML) of one login run as a cell."""
    from IPython.utils.capture import capture_output

    shell.user_ns.update(client=client, url=_URL)
    with capture_output() as captured:
        shell.run_cell("token = client._handle_auth_url(url, 5, None)").raise_error()
    assert shell.user_ns["token"] == "token"
    return captured.stdout.splitlines(), [out.data["text/html"] for out in captured.outputs]


def test_sso_in_a_real_notebook_shell_displays_the_link_and_prints_the_address(
    real_shell, monkeypatch: pytest.MonkeyPatch
) -> None:
    shell = real_shell(kernel=True)
    client = _client()
    _waiting_client(monkeypatch, client, [None, "token"])

    printed, displayed = _login_in_cell(shell, client)

    assert printed == [*_NOTEBOOK, "Waiting for token : 5 seconds ...", "Successfully logged in"]
    assert displayed == [
        f'<a href="{_URL}" target="_blank">Login SSO</a>', "<strong>Waiting for token : 5 seconds ...</strong>"]


def test_sso_in_a_real_terminal_shell_prints_the_address_and_displays_nothing(
    real_shell, monkeypatch: pytest.MonkeyPatch
) -> None:
    shell = real_shell(kernel=False)
    client = _client()
    _waiting_client(monkeypatch, client, [None, "token"])

    printed, displayed = _login_in_cell(shell, client)

    assert printed == [*_TERMINAL, "Waiting for token : 5 seconds ...", "Successfully logged in"]
    assert displayed == []
