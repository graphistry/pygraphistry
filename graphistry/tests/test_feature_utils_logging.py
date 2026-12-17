import logging
from unittest.mock import Mock

import pandas as pd
import pytest

import graphistry
from graphistry import feature_utils


def test_find_bad_set_columns_logs_matches_without_printing(caplog, capsys):
    df = pd.DataFrame({"labels": [[], ["ok"]], "other": [["keep"], ["keep"]]})

    with caplog.at_level(logging.DEBUG, logger=feature_utils.__name__):
        assert feature_utils.find_bad_set_columns(df) == ["labels"]

    assert capsys.readouterr().out == ""
    assert (feature_utils.__name__, logging.DEBUG, "Found bad set column labels (dtype: object)") in caplog.record_tuples


@pytest.mark.parametrize("verbose", [True, False])
def test_featurize_edges_logs_progress_only_when_verbose(verbose, caplog, capsys, monkeypatch):
    monkeypatch.setattr(feature_utils, "FastEncoder", Mock())
    graph = graphistry.edges(pd.DataFrame({"src": [0], "dst": [1]}), "src", "dst")

    with caplog.at_level(logging.DEBUG, logger=feature_utils.__name__):
        graph._featurize_edges(memoize=False, verbose=verbose)

    assert capsys.readouterr().out == ""
    progress = (feature_utils.__name__, logging.DEBUG, "** Featuring edges")
    assert (progress in caplog.record_tuples) is verbose
