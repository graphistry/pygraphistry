"""TigerGraph credentials stay out of URLs and use requests auth."""

from unittest.mock import Mock, patch

import pytest
import requests

import graphistry
from graphistry.exceptions import GraphistryConnectionError
from graphistry.tigeristry import Tigeristry

USER = "alice"
PASSWORDS = ("plain", "p@ss", "pa:ss", "pa/ss", "pa#ss", "pa?ss", "pa%2Fss")
CALLS = ("gsql_endpoint", "gsql")


def _client(user=USER, pwd="secret"):
    return graphistry.tigergraph(
        protocol="https",
        server="tg.invalid",
        web_port=14240,
        api_port=9000,
        db="g",
        user=user,
        pwd=pwd,
    )


def _invoke(client, call):
    if call == "gsql_endpoint":
        return client.gsql_endpoint("my_query")
    return client.gsql("INTERPRET QUERY () FOR GRAPH g { PRINT 1; }")


def _request_path(call):
    return "get" if call == "gsql_endpoint" else "post"


def _successful_response():
    response = Mock()
    response.status_code = 200
    response.json.return_value = {"error": False, "results": []}
    return response


@pytest.mark.parametrize("call", CALLS)
@pytest.mark.parametrize("pwd", PASSWORDS)
def test_tigergraph_requests_send_credentials_as_auth_not_url(call, pwd):
    client = _client(pwd=pwd)
    with patch.object(Tigeristry, "_Tigeristry__json_to_graphistry", return_value="result"):
        with patch(
            f"graphistry.tigeristry.requests.{_request_path(call)}",
            return_value=_successful_response(),
        ) as request:
            assert _invoke(client, call) == "result"

    url = request.call_args.args[0]
    assert url.startswith("https://tg.invalid:")
    assert USER not in url
    assert pwd not in url
    assert request.call_args.kwargs["auth"] == (USER, pwd)


@pytest.mark.parametrize("call", CALLS)
@pytest.mark.parametrize("pwd", PASSWORDS)
def test_tigergraph_connection_error_does_not_include_password(call, pwd):
    client = _client(pwd=pwd)
    with patch(
        f"graphistry.tigeristry.requests.{_request_path(call)}",
        side_effect=requests.ConnectionError("connection refused"),
    ):
        with pytest.raises(GraphistryConnectionError) as exc_info:
            _invoke(client, call)

    assert pwd not in str(exc_info.value)
    assert USER not in str(exc_info.value)


@pytest.mark.parametrize("call", CALLS)
@pytest.mark.parametrize("pwd", PASSWORDS)
def test_tigergraph_dry_run_url_does_not_include_password(call, pwd):
    client = _client(pwd=pwd)
    with patch(f"graphistry.tigeristry.requests.{_request_path(call)}") as request:
        if call == "gsql_endpoint":
            url = client.gsql_endpoint("my_query", dry_run=True)
        else:
            url = client.gsql("query", dry_run=True)

    request.assert_not_called()
    assert USER not in url
    assert pwd not in url


@pytest.mark.parametrize("call", CALLS)
@pytest.mark.parametrize("user,pwd", ((None, "secret"), (USER, None)))
def test_tigergraph_omits_auth_when_either_credential_is_missing(call, user, pwd):
    client = _client(user=user, pwd=pwd)
    with patch.object(Tigeristry, "_Tigeristry__json_to_graphistry", return_value="result"):
        with patch(
            f"graphistry.tigeristry.requests.{_request_path(call)}",
            return_value=_successful_response(),
        ) as request:
            assert _invoke(client, call) == "result"

    assert "auth" not in request.call_args.kwargs
    assert USER not in request.call_args.args[0]
    assert "secret" not in request.call_args.args[0]
