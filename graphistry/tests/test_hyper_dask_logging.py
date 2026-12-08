"""hypergraph's verbose summary reports through the module logger (#2534)."""

import logging

import pandas as pd
import pytest

import graphistry
from graphistry import hyper_dask


@pytest.mark.parametrize("verbose", [True, False])
def test_hypergraph_logs_summary_only_when_verbose(verbose, caplog, capsys):
    df = pd.DataFrame({"a": ["x", "y"], "b": ["p", "q"]})

    with caplog.at_level(logging.DEBUG, logger=hyper_dask.__name__):
        hyper_dask.hypergraph(graphistry.bind(), df, engine="pandas", verbose=verbose)

    assert capsys.readouterr().out == ""
    summary = [
        r.getMessage() for r in caplog.records
        if r.name == hyper_dask.__name__ and r.getMessage().startswith("# ")
    ]
    if verbose:
        assert summary == ["# links 4", "# events 2", "# attrib entities 4"]
    else:
        assert summary == []
