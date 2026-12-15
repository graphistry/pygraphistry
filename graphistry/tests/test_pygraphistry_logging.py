"""GraphistryClient.nodexl reports through the module logger, not print() (#2534)."""

import logging
from typing import List
from unittest import mock

import pytest

from graphistry.pygraphistry import GraphistryClient

LOGGER = "graphistry.pygraphistry"


def _messages(caplog: pytest.LogCaptureFixture, level: int) -> List[str]:
    return [r.getMessage() for r in caplog.records if r.name == LOGGER and r.levelno == level]


def test_nodexl_engine_warning_is_logged_not_printed(
    caplog: pytest.LogCaptureFixture, capsys: pytest.CaptureFixture
) -> None:
    client = GraphistryClient.__new__(GraphistryClient)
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
