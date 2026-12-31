from urllib.parse import parse_qs, urlsplit

import pytest
import requests

import graphistry


@pytest.mark.parametrize("value", ["R&D", "#1", "a+b", "x=y", "50% off", "two words", "a/b?c"])
def test_gsql_endpoint_args_reach_the_server_unchanged(value: str) -> None:
    g = graphistry.tigergraph(db="g", server="tg.invalid")

    url = g.gsql_endpoint("my_query", {"name": value, "k": 2}, dry_run=True)

    sent = requests.Request("GET", url).prepare().url
    assert sent is not None
    assert parse_qs(urlsplit(sent).query) == {"name": [value], "k": ["2"]}
    assert urlsplit(sent).fragment == ""
