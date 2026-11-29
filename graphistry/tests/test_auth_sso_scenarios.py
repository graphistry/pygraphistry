"""End-to-end SSO client flows over mocked HTTP boundaries."""

import base64
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Lock, local
from unittest.mock import Mock

import pytest
import requests

import graphistry
from graphistry.arrow_uploader import ArrowUploader
from graphistry.pygraphistry import GraphistryClient, PyGraphistry


@pytest.fixture(autouse=True)
def block_unexpected_http(monkeypatch):
    calls = []

    def unexpected_http(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("Unexpected outbound HTTP call in SSO scenario")

    monkeypatch.setattr(requests.Session, "request", unexpected_http)
    yield
    assert calls == [], "SSO scenario attempted unmocked HTTP"


@pytest.fixture
def isolated_global():
    old_session = PyGraphistry.session
    had_relogin = "relogin" in PyGraphistry.__dict__
    old_relogin = PyGraphistry.relogin
    old_pending_sso_relogin = PyGraphistry._pending_sso_relogin
    old_mode = graphistry.pygraphistry._client_mode_enabled
    old_warned = graphistry.pygraphistry._is_client_mode_warned
    PyGraphistry.session = old_session.copy()
    PyGraphistry._config = PyGraphistry.session.as_proxy()
    PyGraphistry.relogin = GraphistryClient.not_implemented_thunk
    graphistry.pygraphistry._client_mode_enabled = False
    graphistry.pygraphistry._is_client_mode_warned = False
    yield
    PyGraphistry.session = old_session
    PyGraphistry._config = old_session.as_proxy()
    if had_relogin:
        PyGraphistry.relogin = old_relogin
    elif "relogin" in PyGraphistry.__dict__:
        delattr(PyGraphistry, "relogin")
    PyGraphistry._pending_sso_relogin = old_pending_sso_relogin
    graphistry.pygraphistry._client_mode_enabled = old_mode
    graphistry.pygraphistry._is_client_mode_warned = old_warned


def response(body, status=200):
    return Mock(status_code=status, text="response", json=lambda: body)


class Router:
    def __init__(self):
        self.posts = []
        self.gets = []
        self.tokens = {}
        self.fail_refresh = False

    def post(self, url, **kwargs):
        self.posts.append((url, kwargs))
        if "/sso/oidc/login" in url:
            key = len(self.tokens) + 1
            token = "sso-token-{}".format(key)
            self.tokens[token] = token + "-refreshed"
            return response({"status": "OK", "data": {"token": token}})
        if url.endswith("/switch/"):
            return response({"status": "OK"})
        if url.endswith("/api/v2/auth/token/refresh"):
            if self.fail_refresh:
                return response({"detail": "expired"}, status=401)
            token = kwargs["json"]["token"]
            return response({"token": self.tokens.get(token, token + "-refreshed")})
        raise AssertionError("Unexpected POST {}".format(url))

    def get(self, url, **kwargs):
        self.gets.append((url, kwargs))
        if "/sso/oidc/jwt/" in url:
            return response({"status": "OK", "data": {"token": "jwt-token"}})
        raise AssertionError("Unexpected GET {}".format(url))

    def install(self, monkeypatch):
        monkeypatch.setattr("graphistry.arrow_uploader.requests.post", self.post)
        monkeypatch.setattr("graphistry.arrow_uploader.requests.get", self.get)


@pytest.mark.parametrize(
    "org,idp,login_url",
    [
        (None, None, "/api/v2/g/sso/oidc/login/"),
        ("org-a", None, "/api/v2/o/org-a/sso/oidc/login/"),
        ("org-a", "okta", "/api/v2/o/org-a/sso/oidc/login/okta/"),
    ],
)
def test_immediate_token_sso_routes_switches_and_relogin(
    isolated_global, monkeypatch, org, idp, login_url
):
    router = Router()
    router.install(monkeypatch)
    client = GraphistryClient()
    client.register(api=3, org_name=org, idp_name=idp, is_sso_login=True,
                    store_token_creds_in_memory=True)
    assert router.posts[0][0].endswith(login_url)
    switch_urls = [url for url, _ in router.posts if url.endswith("/switch/")]
    assert bool(switch_urls) is bool(org)
    if org:
        assert switch_urls == ["https://hub.graphistry.com/api/v2/o/{}/switch/".format(org)]
        assert router.posts[1][1]["headers"]["Authorization"].startswith("Bearer sso-token-")
    prior = client.api_token()
    router.fail_refresh = True
    client.refresh()
    assert any(url.endswith(login_url) for url, _ in router.posts[2:])
    assert client.api_token() != prior


def test_sso_opt_out_fails_closed_after_expiry(isolated_global, monkeypatch):
    router = Router()
    router.install(monkeypatch)
    client = GraphistryClient()
    client.register(api=3, org_name="org-a", is_sso_login=True,
                    store_token_creds_in_memory=True)
    client.store_token_creds_in_memory(False)
    router.fail_refresh = True
    with pytest.raises(Exception):
        client.refresh()
    assert len([url for url, _ in router.posts if "/sso/oidc/login" in url]) == 1


def test_nonblocking_completion_restores_callback_and_preserves_org_until_token(
    isolated_global, monkeypatch
):
    router = Router()
    router.install(monkeypatch)
    client = GraphistryClient()
    client.store_token_creds_in_memory(True)
    auth_url = "https://idp.example/auth"

    def pending_login(url, **kwargs):
        router.posts.append((url, kwargs))
        return response({"status": "OK", "data": {"state": "state-a", "auth_url": auth_url}})

    monkeypatch.setattr("graphistry.arrow_uploader.requests.post", pending_login)
    monkeypatch.setattr("graphistry.pygraphistry.in_ipython", lambda: False)
    monkeypatch.setattr("graphistry.pygraphistry.in_databricks", lambda: False)
    assert client.sso_login("org-a", "okta", sso_timeout=None) == auth_url
    assert client.session.org_name == "org-a"
    assert client.session.sso_state == "state-a"
    assert client._pending_sso_relogin == ("org-a", "okta", None, None)
    assert client.relogin is GraphistryClient.not_implemented_thunk

    monkeypatch.setattr("graphistry.arrow_uploader.requests.get", lambda *a, **k: (_ for _ in ()).throw(requests.Timeout()))
    assert client.sso_get_token() is None
    assert client.session.org_name == "org-a"
    assert client.session.sso_state == "state-a"
    assert client._pending_sso_relogin is not None

    router.install(monkeypatch)
    assert client.sso_get_token() == "jwt-token"
    assert client.session.org_name == "org-a"
    assert client.session.sso_state is None
    assert client._pending_sso_relogin is None
    assert client.relogin is not GraphistryClient.not_implemented_thunk
    child = client.client(inherit=True)
    assert child._pending_sso_relogin is None


def test_blocking_timeout_preserves_state_and_later_poll_completes(
    isolated_global, monkeypatch
):
    router = Router()
    router.install(monkeypatch)
    client = GraphistryClient()
    client.store_token_creds_in_memory(True)
    monkeypatch.setattr("graphistry.pygraphistry.in_ipython", lambda: False)
    monkeypatch.setattr("graphistry.pygraphistry.in_databricks", lambda: False)
    sleeps = []
    monkeypatch.setattr("graphistry.pygraphistry.time.sleep", lambda seconds: sleeps.append(seconds))
    monkeypatch.setattr("graphistry.arrow_uploader.requests.get", lambda *a, **k: (_ for _ in ()).throw(requests.Timeout()))

    def pending_login(url, **kwargs):
        return response({"status": "OK", "data": {"state": "state-timeout", "auth_url": "https://idp.example/auth"}})

    monkeypatch.setattr("graphistry.arrow_uploader.requests.post", pending_login)
    client.sso_login("org-timeout", sso_timeout=2)
    assert sleeps == [1, 1, 1]
    assert client.api_token() is None
    assert client.session._is_authenticated is False
    assert client.session.sso_state == "state-timeout"
    assert client.session.org_name == "org-timeout"
    assert client._pending_sso_relogin == ("org-timeout", None, 2, None)
    assert client.relogin is GraphistryClient.not_implemented_thunk

    router.install(monkeypatch)
    assert client.sso_get_token() == "jwt-token"
    assert client.session.sso_state is None
    assert client.relogin is not GraphistryClient.not_implemented_thunk


@pytest.mark.parametrize(
    "requested_org,active_org,username,expected_org",
    [
        ("org-a", "org-a", None, "org-a"),
        ("org-b", None, "personal-user", "org-b"),
        (None, None, "personal-user", "personal-user"),
        (None, None, None, None),
    ],
)
def test_blocking_jwt_completion_preserves_all_four_org_layers(
    isolated_global, monkeypatch, requested_org, active_org, username, expected_org
):
    router = Router()
    router.install(monkeypatch)
    relogin_token = [None]
    switch_urls = []

    def pending_login(url, **kwargs):
        if url.endswith("/switch/"):
            switch_urls.append(url)
            return response({"status": "OK"})
        router.posts.append((url, kwargs))
        if len([item for item in router.posts if "/sso/oidc/login" in item[0]]) > 1:
            return response({"status": "OK", "data": {"token": relogin_token[0]}})
        return response({"status": "OK", "data": {
            "state": "layer-state", "auth_url": "https://idp.example/layer"
        }})

    def jwt_response(url, **kwargs):
        router.gets.append((url, kwargs))
        payload = {"token": "layer-token"}
        if active_org:
            payload["active_organization"] = {
                "slug": active_org, "is_found": True, "is_member": True
            }
        if username:
            encoded = base64.urlsafe_b64encode(json.dumps({"username": username}).encode())
            payload["token"] = "header.{}.signature".format(encoded.decode().rstrip("="))
        return response({"status": "OK", "data": payload})

    monkeypatch.setattr("graphistry.arrow_uploader.requests.post", pending_login)
    monkeypatch.setattr("graphistry.arrow_uploader.requests.get", jwt_response)
    monkeypatch.setattr("graphistry.pygraphistry.in_ipython", lambda: False)
    monkeypatch.setattr("graphistry.pygraphistry.in_databricks", lambda: False)
    monkeypatch.setattr("graphistry.pygraphistry.time.sleep", lambda seconds: None)
    client = GraphistryClient()
    client.register(api=3, is_sso_login=True, org_name=requested_org,
                    sso_timeout=3, store_token_creds_in_memory=True)
    assert client.api_token() == ("header.{}.signature".format(
        base64.urlsafe_b64encode(json.dumps({"username": username}).encode()).decode().rstrip("=")
    ) if username else "layer-token")
    assert client.session.org_name == expected_org
    assert client.session.sso_state is None
    assert client.session._is_authenticated is True
    assert client.relogin is not GraphistryClient.not_implemented_thunk
    assert router.gets[0][0].endswith("/api/v2/o/sso/oidc/jwt/layer-state/")
    assert len(switch_urls) == bool(expected_org)
    prior_token = client.api_token()
    relogin_token[0] = prior_token
    router.fail_refresh = True
    client.refresh()
    expected_login = "/api/v2/g/sso/oidc/login/" if requested_org is None else (
        "/api/v2/o/{}/sso/oidc/login/".format(requested_org)
    )
    assert router.posts[-1][0].endswith(expected_login)


def test_immediate_empty_token_clears_auth_and_idp_without_org_is_value_error(
    isolated_global, monkeypatch
):
    client = GraphistryClient()
    client.session.org_name = "stale-org"
    monkeypatch.setattr(
        "graphistry.arrow_uploader.requests.post",
        lambda *a, **k: response({"status": "OK", "data": {"token": ""}}),
    )
    with pytest.raises(ValueError, match="returned no token"):
        client.sso_login("org-a")
    assert client.session.org_name is None
    with pytest.raises(ValueError, match="idp_name requires org_name"):
        client.sso_login(None, "okta")
    assert client.session.org_name is None


def test_failed_sso_without_state_clears_prior_auth(isolated_global, monkeypatch):
    client = GraphistryClient()
    client.api_token("stale-token")
    client.session.org_name = "stale-org"
    client.session._is_authenticated = True
    monkeypatch.setattr(
        "graphistry.arrow_uploader.requests.post",
        lambda *a, **k: response({"status": "ERR", "message": "bad config"}),
    )
    with pytest.raises(Exception, match="bad config"):
        client.sso_login("org-a")
    assert client.session.api_token is None
    assert client.session.org_name is None
    assert client.session.sso_state is None
    assert client.session._is_authenticated is False


@pytest.mark.parametrize("failure", ["missing_status", "http_500", "jwt_error", "jwt_missing_token", "org_mismatch"])
def test_sso_failure_boundaries_clear_credentials_and_never_restore_old_login(
    isolated_global, monkeypatch, failure
):
    client = GraphistryClient()
    client.api_token("alice-token")
    client.session.org_name = "alice-org"
    client.session.sso_state = "alice-state"
    client.session._last_switched_org_token = ("alice-org", "alice-token")
    client.session._is_authenticated = True
    client.store_token_creds_in_memory(True)
    def alice_relogin():
        return "alice-relogin"

    client.relogin = alice_relogin
    client._pending_sso_relogin = ("alice-org", None, None, None)
    global_before = (
        PyGraphistry.session.api_token, PyGraphistry.session.org_name,
        PyGraphistry.session.sso_state, PyGraphistry.relogin,
    )
    oidc_urls = []

    def post(url, **kwargs):
        if url.endswith("/api/v2/auth/token/refresh"):
            return response({"detail": "expired"}, status=401)
        oidc_urls.append(url)
        if failure == "missing_status":
            return response({"data": {"token": ""}})
        if failure == "http_500":
            return response({"status": "ERR", "message": "server failure"}, status=500)
        return response({"status": "OK", "data": {
            "state": "failure-state", "auth_url": "https://idp.example/failure"
        }})

    def get(url, **kwargs):
        if failure == "jwt_error":
            return response({"status": "ERR", "message": "jwt denied"})
        if failure == "jwt_missing_token":
            return response({"status": "OK", "data": {}})
        return response({"status": "OK", "data": {
            "token": "bob-token",
            "active_organization": {
                "slug": "other-org", "is_found": True, "is_member": True
            },
        }})

    monkeypatch.setattr("graphistry.arrow_uploader.requests.post", post)
    monkeypatch.setattr("graphistry.arrow_uploader.requests.get", get)
    monkeypatch.setattr("graphistry.pygraphistry.in_ipython", lambda: False)
    monkeypatch.setattr("graphistry.pygraphistry.in_databricks", lambda: False)
    monkeypatch.setattr("graphistry.pygraphistry.time.sleep", lambda seconds: None)
    with pytest.raises(Exception):
        client.sso_login("org-a", sso_timeout=2)
    assert client.session.api_token is None
    assert client.session.org_name is None
    assert client.session.sso_state is None
    assert client.session._last_switched_org_token is None
    assert client.session._is_authenticated is False
    assert client.relogin is GraphistryClient.not_implemented_thunk
    assert client._pending_sso_relogin is None
    assert (PyGraphistry.session.api_token, PyGraphistry.session.org_name,
            PyGraphistry.session.sso_state, PyGraphistry.relogin) == global_before
    with pytest.raises(Exception):
        client.refresh()
    assert len(oidc_urls) == 1


def test_empty_jwt_poll_does_not_mutate_existing_token_or_auth_flag(
    isolated_global, monkeypatch
):
    client = GraphistryClient()
    client.api_token("existing-token")
    client.session._is_authenticated = True
    client.sso_state("poll-state")
    monkeypatch.setattr(
        "graphistry.arrow_uploader.requests.get",
        lambda *a, **k: (_ for _ in ()).throw(requests.Timeout()),
    )
    assert client._sso_get_token() == (None, None)
    assert client.api_token() == "existing-token"
    assert client.session._is_authenticated is True
    assert client.session.sso_state == "poll-state"


@pytest.mark.parametrize("token_result", ["whitespace", "raises"])
@pytest.mark.parametrize("authenticated", [False, True])
def test_sso_token_property_empty_or_raising_does_not_mutate_auth(
    isolated_global, monkeypatch, token_result, authenticated
):
    client = GraphistryClient()
    if authenticated:
        client.api_token("existing-token")
    client.session._is_authenticated = authenticated
    client.session.sso_state = "st-f2"
    monkeypatch.setattr(
        "graphistry.arrow_uploader.requests.get",
        lambda *a, **k: response({"status": "OK", "data": {
            "token": "   " if token_result == "whitespace" else "wire-token"
        }}),
    )
    if token_result == "raises":
        token_property = ArrowUploader.token

        def get_token(uploader):
            raise ValueError("token property unavailable")

        monkeypatch.setattr(
            ArrowUploader, "token", property(get_token, token_property.fset)
        )
    assert client._sso_get_token() == (None, None)
    assert client.api_token() == ("existing-token" if authenticated else None)
    assert client.session._is_authenticated is authenticated
    assert client.session.sso_state == "st-f2"


def test_missing_sso_state_is_reported(isolated_global):
    from graphistry.pygraphistry import SsoStateInvalidException

    client = GraphistryClient()
    with pytest.raises(SsoStateInvalidException):
        client.sso_get_token()


def test_pending_sso_opt_out_clears_callback_but_completes_auth(
    isolated_global, monkeypatch
):
    client = GraphistryClient()
    client.store_token_creds_in_memory(True)
    monkeypatch.setattr("graphistry.pygraphistry.in_ipython", lambda: False)
    monkeypatch.setattr("graphistry.pygraphistry.in_databricks", lambda: False)
    monkeypatch.setattr(
        "graphistry.arrow_uploader.requests.post",
        lambda *a, **k: response({"status": "OK", "data": {
            "state": "optout-state", "auth_url": "https://idp.example/optout"
        }}),
    )
    assert client.sso_login("org-optout", sso_timeout=None)
    assert client._pending_sso_relogin is not None
    child = client.client(inherit=True)
    assert child.relogin is GraphistryClient.not_implemented_thunk
    assert child._pending_sso_relogin is None
    client.store_token_creds_in_memory(False)
    assert client._pending_sso_relogin is None
    monkeypatch.setattr(
        "graphistry.arrow_uploader.requests.get",
        lambda *a, **k: response({"status": "OK", "data": {"token": "optout-token"}}),
    )
    monkeypatch.setattr(
        "graphistry.arrow_uploader.requests.post",
        lambda *a, **k: response({"status": "OK"}),
    )
    assert client.sso_get_token() == "optout-token"
    assert client.session.sso_state is None
    assert client.relogin is GraphistryClient.not_implemented_thunk


@pytest.mark.parametrize("databricks_display", [False, True])
def test_missing_ipython_display_does_not_skip_sleep_or_timeout(
    isolated_global, monkeypatch, databricks_display
):
    router = Router()
    router.install(monkeypatch)
    client = GraphistryClient()
    client.store_token_creds_in_memory(True)
    databricks_calls = [0]

    def in_databricks():
        databricks_calls[0] += 1
        return databricks_display and databricks_calls[0] > 1

    monkeypatch.setattr("graphistry.pygraphistry.in_ipython", lambda: False)
    monkeypatch.setattr("graphistry.pygraphistry.in_databricks", in_databricks)
    for module in ("IPython", "IPython.core", "IPython.core.display", "IPython.display"):
        monkeypatch.setitem(sys.modules, module, None)
    sleeps = []
    monkeypatch.setattr("graphistry.pygraphistry.time.sleep", lambda seconds: sleeps.append(seconds))
    monkeypatch.setattr("graphistry.arrow_uploader.requests.get", lambda *a, **k: (_ for _ in ()).throw(requests.Timeout()))
    monkeypatch.setattr(
        "graphistry.arrow_uploader.requests.post",
        lambda *a, **k: response({"status": "OK", "data": {"state": "s", "auth_url": "https://idp.example"}}),
    )
    assert client.sso_login("org-a", sso_timeout=2) == "https://idp.example"
    assert sleeps == [1, 1, 1]
    assert client.session.sso_state == "s"
    assert client.session.org_name == "org-a"
    assert client.api_token() is None
    assert client.session._is_authenticated is False
    assert client.relogin is GraphistryClient.not_implemented_thunk
    assert client._pending_sso_relogin == ("org-a", None, 2, None)


def test_blocking_poll_retries_timeouts_then_authenticates(isolated_global, monkeypatch):
    client = GraphistryClient()
    client.store_token_creds_in_memory(True)
    poll_count = [0]
    login_count = [0]
    sleeps = []

    def post(url, **kwargs):
        if url.endswith("/switch/"):
            return response({"status": "OK"})
        if "/sso/oidc/login/" in url:
            login_count[0] += 1
            if login_count[0] > 1:
                return response({"status": "OK", "data": {"token": "poll-relogin-token"}})
            return response({"status": "OK", "data": {
                "state": "multi-poll", "auth_url": "https://idp.example/multi-poll"
            }})
        raise AssertionError("Unexpected POST {}".format(url))

    def get(url, **kwargs):
        poll_count[0] += 1
        if poll_count[0] < 3:
            raise requests.Timeout()
        return response({"status": "OK", "data": {
            "token": "poll-token",
            "active_organization": {
                "slug": "org-a", "is_found": True, "is_member": True
            },
        }})

    monkeypatch.setattr("graphistry.arrow_uploader.requests.post", post)
    monkeypatch.setattr("graphistry.arrow_uploader.requests.get", get)
    monkeypatch.setattr("graphistry.pygraphistry.in_ipython", lambda: False)
    monkeypatch.setattr("graphistry.pygraphistry.in_databricks", lambda: False)
    monkeypatch.setattr("graphistry.pygraphistry.time.sleep", lambda seconds: sleeps.append(seconds))
    assert client.sso_login("org-a", sso_timeout=5) == "https://idp.example/multi-poll"
    assert poll_count[0] == 3
    assert sleeps == [1, 1, 1]
    assert client.api_token() == "poll-token"
    assert client.session.sso_state is None
    assert client.session.org_name == "org-a"
    assert client.relogin is not GraphistryClient.not_implemented_thunk
    client.relogin()
    assert client.api_token() == "poll-relogin-token"
    assert login_count[0] == 2


def test_six_client_interleaved_auth_modes_keep_tokens_and_orgs_isolated(
    isolated_global, monkeypatch
):
    context = local()
    barrier = Barrier(6)
    calls = []
    calls_lock = Lock()

    def record_call(row):
        with calls_lock:
            calls.append(row)

    modes = [
        ("site", "sso-site", "personal-site"),
        ("org", "sso-org", "org-a"),
        ("async", "sso-async", "org-b"),
        ("immediate", "sso-immediate", "org-c"),
        ("password", "alice", "org-d"),
        ("pkey", "key-e", "org-e"),
    ]

    def post(url, **kwargs):
        mode, principal, org = context.mode
        phase = context.phase
        record_call((mode, phase, url, kwargs))
        if "/sso/oidc/login" in url:
            if phase == 1 and mode in ("site", "org", "async"):
                return response({"status": "OK", "data": {
                    "state": "state-{}".format(mode),
                    "auth_url": "https://idp.example/{}".format(mode),
                }})
            token = "{}-phase{}-token".format(principal, phase)
            context.last_token = token
            return response({"status": "OK", "data": {"token": token}})
        if url.endswith("/switch/"):
            token = kwargs["headers"]["Authorization"].split(" ", 1)[1]
            assert token == context.last_token
            assert url.endswith("/api/v2/o/{}/switch/".format(org))
            return response({"status": "OK"})
        if url.endswith("/api/v2/auth/token/refresh"):
            return response({"detail": "expired"}, status=401)
        if url.endswith("/api-token-auth/"):
            token = "{}-phase{}-token".format(principal, phase)
            context.last_token = token
            return response({"token": token, "active_organization": {
                "slug": org, "is_found": True, "is_member": True
            }})
        raise AssertionError("Unexpected POST {}".format(url))

    def get(url, **kwargs):
        mode, principal, org = context.mode
        phase = context.phase
        record_call((mode, phase, url, kwargs))
        if "/sso/oidc/jwt/" in url:
            assert url.endswith("/state-{}/".format(mode))
            token = "{}-phase{}-token".format(principal, phase)
            data = {"token": token}
            if mode == "site":
                encoded = base64.urlsafe_b64encode(json.dumps({"username": org}).encode())
                token = "header.{}.sig".format(encoded.decode().rstrip("="))
                data["token"] = token
            elif mode == "org":
                data["active_organization"] = {
                    "slug": org, "is_found": True, "is_member": True
                }
            context.last_token = token
            return response({"status": "OK", "data": data})
        if "/api/v2/auth/pkey/jwt/" in url:
            token = "{}-phase{}-token".format(principal, phase)
            context.last_token = token
            return response({"token": token, "active_organization": {
                "slug": org, "is_found": True, "is_member": True
            }})
        raise AssertionError("Unexpected GET {}".format(url))

    monkeypatch.setattr("graphistry.arrow_uploader.requests.post", post)
    monkeypatch.setattr("graphistry.arrow_uploader.requests.get", get)
    monkeypatch.setattr("graphistry.pygraphistry.in_ipython", lambda: False)
    monkeypatch.setattr("graphistry.pygraphistry.in_databricks", lambda: False)
    monkeypatch.setattr("graphistry.pygraphistry.time.sleep", lambda seconds: None)
    PyGraphistry.session.api_token = "global-token"
    PyGraphistry.session.org_name = "global-org"
    PyGraphistry.session.sso_state = "global-state"
    def global_relogin():
        return "global-relogin"

    PyGraphistry.relogin = global_relogin
    global_before = (
        PyGraphistry.session.api_token, PyGraphistry.session.org_name,
        PyGraphistry.session.sso_state, PyGraphistry.relogin,
    )

    def authenticate(mode_spec):
        mode, principal, org = mode_spec
        context.mode = mode_spec
        context.phase = 1
        client = graphistry.client()
        if mode in ("site", "org", "async", "immediate"):
            if mode == "site":
                client.register(api=3, is_sso_login=True, sso_timeout=3,
                                store_token_creds_in_memory=True)
            elif mode == "async":
                client.register(api=3, org_name=org, idp_name="okta", is_sso_login=True,
                                sso_timeout=None, store_token_creds_in_memory=True)
            elif mode == "immediate":
                client.register(api=3, org_name=org, is_sso_login=True,
                                store_token_creds_in_memory=True)
            else:
                client.register(api=3, org_name=org, is_sso_login=True, sso_timeout=3,
                                store_token_creds_in_memory=True)
        elif mode == "password":
            client.register(api=3, username=principal, password="pw", org_name=org,
                            store_token_creds_in_memory=True)
        else:
            client.register(api=3, personal_key_id=principal, personal_key_secret="secret",
                            org_name=org, store_token_creds_in_memory=True)
        if mode == "async":
            assert client.sso_get_token() == principal + "-phase1-token"
        if mode == "site":
            context.last_token = client.api_token()
        barrier.wait(timeout=30)
        assert client.session.org_name == org
        assert (PyGraphistry.session.api_token, PyGraphistry.session.org_name,
                PyGraphistry.session.sso_state, PyGraphistry.relogin) == global_before

        original_token = client.api_token()
        context.phase = 2
        client.refresh()
        assert client.api_token() == "{}-phase2-token".format(principal)
        with calls_lock:
            phase2_rows = list(calls)
        phase2_auth = [row for row in phase2_rows if row[0] == mode and row[1] == 2
                       and ("sso/oidc/login" in row[2] or "api-token-auth/" in row[2]
                            or "pkey/jwt" in row[2])]
        assert phase2_auth
        if mode == "site":
            assert any(row[2].endswith("/api/v2/g/sso/oidc/login/") for row in phase2_auth)
        if mode == "async":
            assert any(row[2].endswith("/api/v2/o/org-b/sso/oidc/login/okta/") for row in phase2_auth)
        assert original_token != client.api_token()
        barrier.wait(timeout=30)

        client.store_token_creds_in_memory(False)
        context.phase = 3
        with calls_lock:
            before = len(calls)
        with pytest.raises(Exception):
            client.refresh()
        with calls_lock:
            after = [row for row in calls[before:] if row[0] == mode]
        assert not any("sso/oidc/login" in row[2] or "api-token-auth/" in row[2]
                       or "pkey/jwt" in row[2] for row in after)
        assert (PyGraphistry.session.api_token, PyGraphistry.session.org_name,
                PyGraphistry.session.sso_state, PyGraphistry.relogin) == global_before
        barrier.wait(timeout=30)
        return client.api_token(), client.session.org_name

    def guarded(mode_spec):
        try:
            return authenticate(mode_spec)
        except BaseException:
            barrier.abort()
            raise

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(guarded, modes))

    assert results == [
        ("{}-phase2-token".format(principal), None if mode == "site" else org)
        for mode, principal, org in modes
    ]
    with calls_lock:
        modes_called = {mode for mode, _, _, _ in calls}
    assert modes_called == {mode for mode, _, _ in modes}
    assert (PyGraphistry.session.api_token, PyGraphistry.session.org_name,
            PyGraphistry.session.sso_state, PyGraphistry.relogin) == global_before
