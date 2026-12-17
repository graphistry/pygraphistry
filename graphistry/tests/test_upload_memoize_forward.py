import pandas as pd
import requests

import graphistry
from graphistry.ArrowFileUploader import ArrowFileUploader
from graphistry.arrow_uploader import ArrowUploader


def test_plot_memoize_false_disables_file_upload_cache(monkeypatch):
    graph = (
        graphistry.bind(source="src", destination="dst", node="id")
        .edges(pd.DataFrame({"src": [1], "dst": [2]}))
        .nodes(pd.DataFrame({"id": [1, 2]}))
    )
    graph.session.api_token = "test-token"
    monkeypatch.setattr(graph._pygraphistry, "refresh", lambda: None)
    monkeypatch.setattr(requests, "post", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("HTTP")))
    monkeypatch.setattr(requests, "get", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("HTTP")))

    memoize_values = []

    def record_upload(self, arr, file_id=None, file_opts=None, upload_url_opts="erase=true", memoize=True):
        memoize_values.append(memoize)
        return "file-id", {"is_valid": True}

    def record_dataset(self, payload, validate="autofix", warn=True):
        self.dataset_id = "dataset-id"
        return {"success": True, "data": {"dataset_id": self.dataset_id}}

    monkeypatch.setattr(ArrowFileUploader, "create_and_post_file", record_upload)
    monkeypatch.setattr(ArrowUploader, "create_dataset", record_dataset)

    graph.plot(render="g", as_files=True, memoize=False, validate=False, warn=False)

    assert memoize_values == [False, False]
