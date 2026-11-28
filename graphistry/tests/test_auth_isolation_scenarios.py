"""Offline regressions for credential and organization isolation."""

from unittest.mock import Mock

import pytest
import requests

import graphistry
from graphistry.arrow_uploader import ArrowUploader
from graphistry.pygraphistry import GraphistryClient, PyGraphistry


_REAL_ARROW_REFRESH = ArrowUploader.refresh


@pytest.fixture(autouse=True)
def block_unexpected_http(monkeypatch):
    calls = []

    def unexpected_http(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("Unexpected outbound HTTP call in offline test")

    monkeypatch.setattr(requests.Session, "request", unexpected_http)
    monkeypatch.setattr(ArrowUploader, "refresh", _refresh_without_http)
    yield
    assert calls == [], "Offline auth scenario attempted unmocked HTTP"


def _refresh_without_http(uploader, token=None):
    uploader.token = token or uploader.token
    return uploader


@pytest.fixture
def isolated_global():
    old_session = PyGraphistry.session
    had_instance_relogin = "relogin" in PyGraphistry.__dict__
    old_relogin = PyGraphistry.relogin
    old_client_mode = graphistry.pygraphistry._client_mode_enabled
    old_warned = graphistry.pygraphistry._is_client_mode_warned
    PyGraphistry.session = old_session.copy()
    PyGraphistry._config = PyGraphistry.session.as_proxy()
    PyGraphistry.relogin = GraphistryClient.not_implemented_thunk
    yield
    PyGraphistry.session = old_session
    PyGraphistry._config = old_session.as_proxy()
    if had_instance_relogin:
        PyGraphistry.relogin = old_relogin
    elif "relogin" in PyGraphistry.__dict__:
        delattr(PyGraphistry, "relogin")
    graphistry.pygraphistry._client_mode_enabled = old_client_mode
    graphistry.pygraphistry._is_client_mode_warned = old_warned


def _response(token, org=None):
    active_org = {"slug": org, "is_found": True, "is_member": True} if org else {}
    return Mock(
        status_code=200,
        text="ok",
        raise_for_status=lambda: None,
        json=lambda: {"token": token, "active_organization": active_org},
    )


def _set_token(uploader, token):
    uploader.token = token
    return uploader


def test_opt_out_and_direct_login_drop_previous_credentials(isolated_global, monkeypatch):
    client = GraphistryClient()
    monkeypatch.setattr(ArrowUploader, "login", lambda self, u, p, org=None: _set_token(self, f"{u}-token"))
    client.register(api=3, username="alice", password="pw", store_token_creds_in_memory=True)
    assert "alice" in [cell.cell_contents for cell in client.relogin.__closure__]

    client.store_token_creds_in_memory(False)
    assert client.relogin is GraphistryClient.not_implemented_thunk
    assert client.relogin.__closure__ is None
    assert client.login("bob", "pw-b") == "bob-token"
    assert client.relogin is GraphistryClient.not_implemented_thunk

    client.store_token_creds_in_memory(True)
    monkeypatch.setattr(ArrowUploader, "login", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("401")))
    with pytest.raises(RuntimeError, match="401"):
        client.login("bob", "bad")
    assert client.relogin is GraphistryClient.not_implemented_thunk


def test_failed_register_and_token_registration_clear_prior_relogin(isolated_global, monkeypatch):
    client = GraphistryClient()
    monkeypatch.setattr("graphistry.arrow_uploader.requests.post", lambda *a, **k: _response("alice-token"))
    client.register(api=3, username="alice", password="pw", store_token_creds_in_memory=True)

    monkeypatch.setattr(
        "graphistry.arrow_uploader.requests.post",
        lambda *a, **k: Mock(status_code=401, text="unauthorized", json=lambda: {}),
    )
    with pytest.raises(Exception, match="HTTP 401"):
        client.register(api=3, username="bob", password="bad", store_token_creds_in_memory=True)
    assert client.relogin is GraphistryClient.not_implemented_thunk

    monkeypatch.setattr(client, "verify_token", lambda *a, **k: True)
    client.register(api=3, token="tok-b", verify_token=True, store_token_creds_in_memory=True)
    assert client.session.api_token == "tok-b"
    assert client.relogin is GraphistryClient.not_implemented_thunk


def test_early_register_validation_failure_clears_previous_relogin(isolated_global, monkeypatch):
    client = GraphistryClient()
    monkeypatch.setattr(ArrowUploader, "login", lambda self, u, p, org=None: _set_token(self, "alice-token"))
    client.register(api=3, username="alice", password="pw", store_token_creds_in_memory=True)
    with pytest.raises(ValueError, match="Expected API version to be 3"):
        client.register(api=1)
    assert client.relogin is GraphistryClient.not_implemented_thunk
    monkeypatch.setattr(ArrowUploader, "refresh", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("expired")))
    with pytest.raises(Exception, match=r"Must call login\(\) first"):
        client.refresh()


def test_failed_token_refresh_after_token_register_does_not_use_alice(isolated_global, monkeypatch):
    client = GraphistryClient()
    monkeypatch.setattr(ArrowUploader, "login", lambda self, u, p, org=None: _set_token(self, "alice-token"))
    client.register(api=3, username="alice", password="pw", store_token_creds_in_memory=True)
    client.register(api=3, token="tok-b", verify_token=False, store_token_creds_in_memory=True)
    monkeypatch.setattr(ArrowUploader, "refresh", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("expired")))
    with pytest.raises(Exception, match=r"Must call login\(\) first"):
        client.refresh()


def test_register_opt_out_and_bare_reset_clear_all_auth_state(isolated_global, monkeypatch):
    client = GraphistryClient()
    monkeypatch.setattr(ArrowUploader, "login", lambda self, u, p, org=None: _set_token(self, "alice-token"))
    client.register(api=3, username="alice", password="pw", store_token_creds_in_memory=True)
    client.register(api=3, store_token_creds_in_memory=False)
    assert client.relogin is GraphistryClient.not_implemented_thunk
    assert client.relogin.__closure__ is None

    client.session.org_name = "org-a"
    client.session._last_switched_org_token = ("org-a", "old")
    client.session.login_type = "password"
    client.register(api=3, verify_token=False)
    assert client.session.api_token is None
    assert client.session.org_name is None
    assert client.session._last_switched_org_token is None
    assert client.session._is_authenticated is False
    assert client.session.login_type is None
    assert client.relogin is GraphistryClient.not_implemented_thunk


def test_sso_auth_url_and_completed_token_callback_semantics(isolated_global, monkeypatch):
    client = GraphistryClient()
    client.session.store_token_creds_in_memory = True
    monkeypatch.setattr(client, "_maybe_switch_org", lambda *a, **k: None)
    url_result = Mock(token=None, sso_auth_url="https://idp.example/auth", sso_state="state")
    monkeypatch.setattr(ArrowUploader, "sso_login", lambda *a, **k: url_result)
    monkeypatch.setattr(client, "_handle_auth_url", lambda *a, **k: None)
    assert client.sso_login("org-a") == "https://idp.example/auth"
    assert client.relogin is GraphistryClient.not_implemented_thunk

    token_result = Mock(token="sso-token", sso_auth_url=None, sso_state=None)
    monkeypatch.setattr(ArrowUploader, "sso_login", lambda *a, **k: token_result)
    assert client.sso_login("org-a") == "sso-token"
    assert client.relogin is not GraphistryClient.not_implemented_thunk


def test_failed_pkey_and_sso_login_clear_old_callback(isolated_global, monkeypatch):
    client = GraphistryClient()
    client.session.store_token_creds_in_memory = True
    monkeypatch.setattr(ArrowUploader, "login", lambda self, u, p, org=None: _set_token(self, "alice-token"))
    client.login("alice", "pw")
    monkeypatch.setattr(ArrowUploader, "pkey_login", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("pkey failed")))
    with pytest.raises(RuntimeError, match="pkey failed"):
        client.pkey_login("bob", "secret")
    assert client.relogin is GraphistryClient.not_implemented_thunk

    client.login("alice", "pw")
    monkeypatch.setattr(ArrowUploader, "sso_login", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("sso failed")))
    with pytest.raises(RuntimeError, match="sso failed"):
        client.sso_login("org-a")
    assert client.relogin is GraphistryClient.not_implemented_thunk


def test_register_credential_precedence_and_token_validation(isolated_global, monkeypatch):
    client = GraphistryClient()
    called = []
    monkeypatch.setattr(client, "login", lambda *a, **k: called.append("password"))
    monkeypatch.setattr(client, "pkey_login", lambda *a, **k: called.append("pkey"))
    client.register(api=3, username="alice", password="pw", personal_key_id="id", personal_key_secret="secret")
    assert called == ["password"]

    pkey = GraphistryClient()
    pkey_calls = []
    monkeypatch.setattr(pkey, "pkey_login", lambda *a, **k: pkey_calls.append("pkey"))
    monkeypatch.setattr(pkey, "authenticate", lambda: None)
    pkey.register(api=3, username="alice", personal_key_id="id", personal_key_secret="secret", token="override", verify_token=False)
    assert pkey_calls == ["pkey"]
    assert pkey.session.api_token == "override"

    with pytest.raises(Exception, match="username"):
        GraphistryClient().register(api=3, password="pw", personal_key_id="id", personal_key_secret="secret")
    with pytest.raises(ValueError, match="non-empty token"):
        client.register(api=3, token="  ", verify_token=False)
    monkeypatch.setattr(client, "verify_token", lambda *a, **k: False)
    with pytest.raises(ValueError, match="failed verification"):
        client.register(api=3, token="bad", verify_token=True)


def test_inherited_client_refresh_cannot_call_parent_callback(isolated_global, monkeypatch):
    parent = GraphistryClient()
    monkeypatch.setattr(ArrowUploader, "login", lambda self, u, p, org=None: _set_token(self, "parent-token"))
    parent.register(api=3, username="parent", password="pw", store_token_creds_in_memory=True)
    child = parent.client(inherit=True)
    assert child.session is not parent.session
    assert child.session.api_token == parent.session.api_token
    assert child.relogin is GraphistryClient.not_implemented_thunk
    parent.store_token_creds_in_memory(False)
    assert child.session.store_token_creds_in_memory is True
    monkeypatch.setattr(ArrowUploader, "refresh", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("expired")))
    with pytest.raises(Exception, match=r"Must call login\(\) first"):
        child.refresh()


def test_interleaved_clients_and_global_login_are_isolated(isolated_global, monkeypatch):
    PyGraphistry.session.org_name = "global-org"
    a, b, c = (graphistry.client() for _ in range(3))
    clients = [a, b, c]

    def post(url, **kwargs):
        if "/switch/" in url:
            return Mock(status_code=200, text="ok", raise_for_status=lambda: None, json=lambda: {"status": "OK"})
        if "token/refresh" in url:
            return _response(f"{kwargs['json']['token']}-refreshed")
        username = kwargs.get("json", {}).get("username")
        tokens = {"alice": ("a-token", "org-a"), "carol": ("c-token", None), "dana": ("d-token", "org-d"), "global-user": ("global-token", "global-org-2")}
        token, org = tokens.get(username, ("c-token", None))
        return _response(token, org)

    monkeypatch.setattr("graphistry.arrow_uploader.requests.post", post)
    monkeypatch.setattr("graphistry.arrow_uploader.requests.get", lambda *a, **k: _response("b-token", "org-b"))
    for client in clients:
        client.session.store_token_creds_in_memory = True
    a.login("alice", "pw", org_name="org-a")
    b.pkey_login("id", "secret", org_name="org-b")
    c.login("carol", "pw")
    assert PyGraphistry.session.org_name == "global-org"
    assert [x.session.org_name for x in clients] == ["org-a", "org-b", None]
    assert [x.session.api_token for x in clients] == ["a-token", "b-token", "c-token"]
    assert a.session._last_switched_org_token == ("org-a", "a-token")
    assert b.session._last_switched_org_token == ("org-b", "b-token")
    assert c.session._last_switched_org_token is None
    assert a.relogin is not b.relogin and b.relogin is not c.relogin

    monkeypatch.setattr(ArrowUploader, "refresh", _REAL_ARROW_REFRESH)
    assert a.refresh() == "a-token-refreshed"
    assert b.refresh() == "b-token-refreshed"
    assert c.refresh() == "c-token-refreshed"
    monkeypatch.setattr(ArrowUploader, "refresh", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("expired")))
    assert a.refresh() == "a-token"
    assert b.refresh() == "b-token"
    assert c.refresh() == "c-token"
    assert PyGraphistry.session.org_name == "global-org"

    PyGraphistry.session.org_name = None
    d = graphistry.client()
    d.session.store_token_creds_in_memory = True
    d.login("dana", "pw", org_name="org-d")
    clients.append(d)
    assert PyGraphistry.session.org_name is None

    callbacks = [client.relogin for client in clients]
    monkeypatch.setattr(ArrowUploader, "refresh", _REAL_ARROW_REFRESH)
    with pytest.warns(UserWarning, match=r"Using global register\(\)"):
        PyGraphistry.register(api=3, username="global-user", password="pw", org_name="global-org-2")
    assert PyGraphistry.session.api_token == "global-token-refreshed"
    assert PyGraphistry.session.org_name == "global-org-2"
    assert [x.session.api_token for x in clients] == ["a-token", "b-token", "c-token", "d-token"]
    assert [x.session.org_name for x in clients] == ["org-a", "org-b", None, "org-d"]
    assert [x.relogin for x in clients] == callbacks


def test_interleaved_refresh_failure_uses_each_clients_credentials(isolated_global, monkeypatch):
    a, b = GraphistryClient(), GraphistryClient()
    monkeypatch.setattr(ArrowUploader, "login", lambda self, u, p, org=None: _set_token(self, f"{u}-token"))
    monkeypatch.setattr(ArrowUploader, "pkey_login", lambda self, key, secret, org=None: _set_token(self, f"{key}-token"))
    a.register(api=3, username="alice", password="pw", store_token_creds_in_memory=True)
    b.register(api=3, personal_key_id="bob-key", personal_key_secret="secret", store_token_creds_in_memory=True)
    monkeypatch.setattr(ArrowUploader, "refresh", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("expired")))
    assert a.refresh() == "alice-token"
    assert b.refresh() == "bob-key-token"
