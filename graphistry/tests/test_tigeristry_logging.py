"""Tigeristry's verbose log reports through the module logger (#2534)."""

import logging

from graphistry.tigeristry import Tigeristry


def test_tigeristry_log_uses_the_module_logger(caplog):
    tiger = Tigeristry.__new__(Tigeristry)
    tiger.tiger_config = {"verbose": True}
    with caplog.at_level(logging.DEBUG, logger="graphistry.tigeristry"):
        tiger._Tigeristry__log("hello")
    assert [r.getMessage() for r in caplog.records if r.name == "graphistry.tigeristry"] == ["hello"]
