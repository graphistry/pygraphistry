"""The migrated print() calls report through the module loggers (#2534).

Changed-line coverage needs the moved lines exercised: the nodexl engine
warning and the GPU memory note.
"""

import logging
import sys
from types import SimpleNamespace

from graphistry.PlotterBase import PlotterBase
from graphistry.layout import circle


def test_nodexl_warns_through_the_logger(caplog, monkeypatch):
    import graphistry.PlotterBase as plotter_base

    calls = {}

    class FakeNodeXL:
        def __init__(self, graph, engine):
            calls["engine"] = engine

        def xls(self, xls_or_url, source, verbose):
            calls["xls"] = (xls_or_url, source, verbose)
            return "bound"

    monkeypatch.setattr(plotter_base, "NodeXLGraphistry", FakeNodeXL)
    with caplog.at_level(logging.WARNING, logger="graphistry.PlotterBase"):
        assert PlotterBase().nodexl("book.xlsx", engine="pandas") == "bound"
    assert calls == {"engine": "pandas", "xls": ("book.xlsx", "default", False)}
    assert [r.getMessage() for r in caplog.records if r.name == "graphistry.PlotterBase"] == [
        "Engine currently ignored, please contact if critical"
    ]


def test_gpu_memory_usage_logs_through_the_logger(caplog, monkeypatch):
    fake_cupy = SimpleNamespace(
        get_default_memory_pool=lambda: SimpleNamespace(used_bytes=lambda: 2 * 1024**3),
        cuda=SimpleNamespace(Device=lambda: SimpleNamespace(mem_info=(None, 8 * 1024**3))),
    )
    monkeypatch.setitem(sys.modules, "cupy", fake_cupy)
    with caplog.at_level(logging.DEBUG, logger="graphistry.layout.circle"):
        circle.print_gpu_memory_usage("gpu")
    assert [r.getMessage() for r in caplog.records if r.name == "graphistry.layout.circle"] == [
        "gpu GPU Memory Usage: Used: 2.00 GB, Free: 6.00 GB, Total: 8.00 GB"
    ]
