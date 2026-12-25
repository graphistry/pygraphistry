"""Migrated print() calls in cluster, features, and networks use logging (#2534)."""

import logging
import runpy
import sys
from types import SimpleNamespace
from typing import Any, List, Tuple, Union

import numpy as np
import pandas as pd

import graphistry.compute.cluster as cluster
import graphistry.networks as networks


class _FakeClusterGraph(cluster.ClusterMixin):
    def __init__(self, engine: str) -> None:
        self._dbscan_params = {"cols": None, "fit_umap_embedding": False, "target": False}
        self._dbscan_nodes = object()
        self._dbscan_engine = engine

    def bind(self) -> "_FakeClusterGraph":
        return self

    def transform(
        self, df: pd.DataFrame, ydf: Any, kind: str, return_graph: bool = False
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        return df, df


class _FakeTensor:
    def __init__(self, data: Any) -> None:
        self.arr = np.asarray(data)

    @property
    def shape(self) -> Tuple[int, ...]:
        return self.arr.shape

    def float(self) -> "_FakeTensor":
        return _FakeTensor(self.arr.astype(float))

    def argmax(self, axis: int) -> "_FakeTensor":
        return _FakeTensor(self.arr.argmax(axis=axis))

    def __getitem__(self, item: Any) -> "_FakeTensor":
        return _FakeTensor(self.arr[item])

    def __sub__(self, other: "_FakeTensor") -> "_FakeTensor":
        return _FakeTensor(self.arr - other.arr)

    def __pow__(self, power: Union[int, float]) -> "_FakeTensor":
        return _FakeTensor(self.arr**power)

    def mean(self) -> "_FakeTensor":
        return _FakeTensor(self.arr.mean())

    def __eq__(self, other: object) -> Any:
        if isinstance(other, _FakeTensor):
            return self.arr == other.arr
        return False

    def __len__(self) -> int:
        return len(self.arr)

    def backward(self) -> None:
        return None

    def item(self) -> float:
        return float(self.arr)


class _FakeModel:
    def __init__(self, logits: _FakeTensor) -> None:
        self._logits = logits

    def parameters(self) -> List[Any]:
        return []

    def __call__(self, _graph: Any, _node_features: _FakeTensor) -> _FakeTensor:
        return self._logits


def test_cluster_transform_dbscan_cuml_logs_warning(caplog, capsys) -> None:
    df = pd.DataFrame({"x": [1.0, 2.0]})
    g = _FakeClusterGraph("cuml")

    with caplog.at_level(logging.WARNING, logger="compute.cluster"):
        g._transform_dbscan(df, None, "nodes", True)

    assert capsys.readouterr().out == ""
    assert [
        (r.name, r.levelno, r.getMessage())
        for r in caplog.records
        if r.name == "compute.cluster"
    ] == [
        (
            "compute.cluster",
            logging.WARNING,
            "Transform DBSCAN not yet supported for engine_dbscan=`cuml`, use engine=`umap_learn`, `pandas` or `sklearn` instead",
        )
    ]


def test_cluster_transform_dbscan_verbose_logs_info(caplog, capsys, monkeypatch) -> None:
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
    g = _FakeClusterGraph("sklearn")
    monkeypatch.setattr(cluster, "make_safe_gpu_dataframes", lambda x, emb, _engine: (x, emb))
    monkeypatch.setattr(cluster, "dbscan_predict_cuml", lambda _x, _dbscan: [0, 0, 1])

    with caplog.at_level(logging.INFO, logger="compute.cluster"):
        _, _, _, out_df = g._transform_dbscan(df, None, "nodes", True)

    assert capsys.readouterr().out == ""
    assert list(out_df["_dbscan"]) == [0, 0, 1]
    assert [
        (r.name, r.levelno, r.getMessage())
        for r in caplog.records
        if r.name == "compute.cluster"
    ] == [("compute.cluster", logging.INFO, "Transformed DBSCAN: 2 clusters")]


def test_features_main_logs_params_and_model(caplog, capsys, monkeypatch) -> None:
    monkeypatch.delitem(sys.modules, "graphistry.features", raising=False)
    monkeypatch.setattr(sys, "argv", ["graphistry.features", "-m", "test model", "-p", '{"kind": "edges"}'])

    with caplog.at_level(logging.INFO):
        runpy.run_module("graphistry.features", run_name="__main__")

    assert capsys.readouterr().out == ""
    msgs = [
        (r.levelno, r.getMessage())
        for r in caplog.records
        if r.name == "__main__" and r.levelno == logging.INFO
    ]
    assert len(msgs) == 3
    assert msgs[0] == (logging.INFO, "----------- params -----------")
    assert msgs[1] == (logging.INFO, "{'kind': 'edges'}")
    assert "'kind': 'edges'" in msgs[2][1]


def _run_link_pred_case(monkeypatch: Any, n_targets: int, use_cross_entropy: bool) -> None:
    target_rows = [[0.2, 0.8], [0.9, 0.1]] if n_targets > 1 else [[0.5], [1.0]]
    logit_rows = [[0.1, 0.9], [0.8, 0.2]] if n_targets > 1 else [[0.2], [0.8]]
    mask = slice(None)
    fake_graph = SimpleNamespace(
        ndata={"feature": _FakeTensor([[1, 2], [3, 4]])},
        edata={"target": _FakeTensor(target_rows), "train_mask": mask, "test_mask": mask},
    )
    fake_torch = SimpleNamespace(
        optim=SimpleNamespace(Adam=lambda _params: SimpleNamespace(zero_grad=lambda: None, step=lambda: None))
    )
    fake_f = SimpleNamespace(cross_entropy=lambda _logits, _targets: _FakeTensor(0.25))
    monkeypatch.setattr(
        networks,
        "lazy_networks_import",
        lambda: (None, None, None, None, fake_torch, fake_f, object),
    )
    networks.train_link_pred(
        _FakeModel(_FakeTensor(logit_rows)),
        fake_graph,
        epochs=1,
        use_cross_entropy_loss=use_cross_entropy,
    )


def test_networks_train_link_pred_logs_multi_output(caplog, capsys, monkeypatch) -> None:
    with caplog.at_level(logging.INFO, logger=networks.__name__):
        _run_link_pred_case(monkeypatch, n_targets=2, use_cross_entropy=False)

    assert capsys.readouterr().out == ""
    msgs = [r.getMessage() for r in caplog.records if r.name == networks.__name__]
    assert msgs[0] == "Predicting 2 target multiOutput"
    assert len(msgs) == 2
    assert "epoch: 0 --------" in msgs[1]
    assert "across 2 targets" in msgs[1]


def test_networks_train_link_pred_logs_single_target(caplog, capsys, monkeypatch) -> None:
    with caplog.at_level(logging.INFO, logger=networks.__name__):
        _run_link_pred_case(monkeypatch, n_targets=1, use_cross_entropy=True)

    assert capsys.readouterr().out == ""
    msgs = [r.getMessage() for r in caplog.records if r.name == networks.__name__]
    assert msgs[0] == "Predicting 1 target"
    assert len(msgs) == 2
    assert "epoch: 0 --------" in msgs[1]
    assert "loss: 0.2500" in msgs[1]
    assert "across 1 targets" in msgs[1]
