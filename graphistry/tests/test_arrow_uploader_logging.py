"""ArrowUploader.sso_login reports through the module logger, not print() (#2534)."""

import logging
from typing import Any, Dict, List, Optional
from unittest import mock

import pytest

from graphistry.arrow_uploader import ArrowUploader

LOGGER = "graphistry.arrow_uploader"


def _response(json_data: Dict[str, Any]) -> mock.Mock:
    resp = mock.Mock()
    resp.status_code = 200
    resp.text = "{}"
    resp.json = mock.Mock(return_value=json_data)
    return resp


def _messages(caplog: pytest.LogCaptureFixture, level: int) -> List[str]:
    return [r.getMessage() for r in caplog.records if r.name == LOGGER and r.levelno == level]


@pytest.mark.parametrize(
    "org_name, idp_name, expected",
    [
        (None, None, "Login to site wide SSO"),
        ("mock-org", None, "Login to mock-org organization level SSO"),
        ("mock-org", "mock-idp", "Login to mock-org idp mock-idp SSO"),
    ],
)
def test_sso_login_target_is_logged_not_printed(
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture,
    org_name: Optional[str],
    idp_name: Optional[str],
    expected: str,
) -> None:
    ok = _response({"status": "OK", "data": {"token": "123"}})
    with mock.patch("requests.post", return_value=ok), caplog.at_level(logging.INFO, logger=LOGGER):
        au = ArrowUploader().sso_login(org_name=org_name, idp_name=idp_name)
    assert au.token == "123"
    assert _messages(caplog, logging.INFO) == [expected]
    assert capsys.readouterr().out == ""


def test_sso_login_error_hint_is_logged_not_printed(
    caplog: pytest.LogCaptureFixture, capsys: pytest.CaptureFixture
) -> None:
    err = _response({"status": "ERR", "message": "bad idp"})
    with mock.patch("requests.post", return_value=err), caplog.at_level(logging.INFO, logger=LOGGER):
        with pytest.raises(Exception, match="bad idp"):
            ArrowUploader().sso_login()
    assert (
        "There is error with the SSO login, please check your SSO and IDP configuration"
        in _messages(caplog, logging.ERROR)
    )
    assert capsys.readouterr().out == ""
