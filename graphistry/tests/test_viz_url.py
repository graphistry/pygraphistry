from unittest.mock import MagicMock, patch
from urllib.parse import parse_qs, urlsplit

import pandas as pd
import pytest

import graphistry
from graphistry.PlotterBase import PlotterBase


def plot_query(url_params, render):
    """Plot with a stubbed upload and return the resulting URL's query parameters."""
    g = graphistry.edges(pd.DataFrame({"s": [0], "d": [1]}), "s", "d").settings(url_params=url_params)
    with patch.object(PlotterBase, "_plot_dispatch", return_value=MagicMock(dataset_id="ds")), \
            patch.object(g._pygraphistry, "refresh"):
        out = g.plot(render=render)
    return parse_qs(urlsplit(out._url if render == "g" else out).query)


@pytest.mark.parametrize("render", [False, "url", "g"])
def test_unrendered_plot_url_keeps_url_params(render):
    query = plot_query({"play": 0, "lockedX": True}, render)
    assert query["play"] == ["0"]
    assert query["lockedX"] == ["True"]


@pytest.mark.parametrize("render", [False, "url", "g"])
def test_splash_after_setting_replaces_default(render):
    assert plot_query({"splashAfter": "false"}, render)["splashAfter"] == ["false"]


def test_splash_after_defaults_to_timestamp():
    (value,) = plot_query({}, False)["splashAfter"]
    assert value.isdigit()
