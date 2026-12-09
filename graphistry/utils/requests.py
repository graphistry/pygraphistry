import json
from contextlib import contextmanager
from typing import Iterator

import requests

from graphistry.exceptions import GraphistryConnectionError
from graphistry.util import setup_logger
logger = setup_logger(__name__)


def log_requests_error(resp: requests.Response) -> None:

    if not (200 <= resp.status_code < 300):

        try:
            error_content = resp.json()
            logger.error("HTTP %s error - response content (JSON): %s", resp.status_code, json.dumps(error_content, indent=2))
        except json.JSONDecodeError:
            logger.error("HTTP %s error - response content (text): %s", resp.status_code, resp.text)


@contextmanager
def explain_connection_error(url: str) -> Iterator[None]:
    """Re-raise a failed connection to ``url`` as :class:`GraphistryConnectionError`."""
    try:
        yield
    except requests.exceptions.ConnectionError as e:
        raise GraphistryConnectionError(url, e) from e
