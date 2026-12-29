import logging

import pandas as pd
import pytest

import graphistry
from graphistry.ai_utils import infer_graph, infer_self_graph


class StrictFormattingHandler(logging.Handler):
    def __init__(self):
        super().__init__()
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


def _inputs():
    nodes = pd.DataFrame({"id": [0, 1]})
    edges = pd.DataFrame({"src": [0], "dst": [1]})
    graph = graphistry.bind().nodes(nodes, "id").edges(edges, "src", "dst")
    graph._node_features = pd.DataFrame({"feature": [0.0, 1.0]}, index=[0, 1])
    graph._node_embedding = pd.DataFrame({"embedding": [0.0, 1.0]}, index=[0, 1])
    graph._node_target = None
    batch = pd.DataFrame({"id": [2, 3]})
    features = pd.DataFrame({"feature": [0.1, 0.9]})
    return graph, features, batch


@pytest.mark.parametrize(
    "inference,extra_kwargs",
    [(infer_graph, {"sample": 1}), (infer_self_graph, {})],
    ids=["infer-graph", "infer-self-graph"],
)
def test_verbose_inference_logs_format_without_errors(inference, extra_kwargs, caplog):
    graph, features, batch = _inputs()
    logger = logging.getLogger("graphistry.ai_utils")
    handler = StrictFormattingHandler()
    original_level = logger.level
    logger.setLevel(logging.DEBUG)
    logger.addHandler(handler)
    try:
        with caplog.at_level(logging.DEBUG, logger="graphistry.ai_utils"):
            inference(
                graph, None, features, None, batch,
                eps=10.0, n_neighbors=2, verbose=True, **extra_kwargs,
            )
    finally:
        logger.removeHandler(handler)
        logger.setLevel(original_level)

    assert any("total edges after dropping duplicates" in m for m in handler.messages)
    assert any("Final graph has" in m for m in handler.messages)
    assert any("total edges after dropping duplicates" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize(
    "use_umap,expected_msg",
    [
        (False, "Infering edges over features embedding"),
        (True, "Infering edges over UMAP embedding"),
    ],
    ids=["features-embedding", "umap-embedding"],
)
def test_infer_self_graph_verbose_logs_embedding_mode_without_printing(
    use_umap, expected_msg, caplog, capsys
):
    graph, features, batch = _inputs()
    emb = pd.DataFrame({"x": [0.2, 0.8], "y": [0.3, 0.7]}) if use_umap else None
    if use_umap:
        graph._node_embedding = pd.DataFrame(
            {"x": [0.0, 1.0], "y": [0.0, 1.0]}, index=[0, 1]
        )
    with caplog.at_level(logging.DEBUG, logger="graphistry.ai_utils"):
        infer_self_graph(
            graph,
            emb,
            features,
            None,
            batch,
            infer_on_umap_embedding=use_umap,
            eps=10.0,
            n_neighbors=2,
            verbose=True,
        )

    assert any(expected_msg in r.getMessage() for r in caplog.records)
    assert capsys.readouterr().out == ""
