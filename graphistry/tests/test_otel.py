"""Each `@otel_traced` function opens its own span."""
import importlib

import pytest

from graphistry.PlotterBase import PlotterBase
from graphistry.compute.chain import chain
from graphistry.compute.gfql_unified import gfql
from graphistry.compute.hop import hop
from graphistry.feature_utils import FeatureMixin
from graphistry.umap_utils import UMAPMixin

# `graphistry.otel` as an attribute is the client function, not the module.
otel_mod = importlib.import_module("graphistry.otel")


class _SpanOpened(Exception):
    pass


@pytest.mark.parametrize("func, span_name", [
    (hop, "gfql.hop"),
    (chain, "gfql.chain"),
    (gfql, "gfql.run"),
    (PlotterBase.upload, "graphistry.upload"),
    (PlotterBase.plot, "graphistry.plot"),
    (FeatureMixin.featurize, "graphistry.featurize"),
    (UMAPMixin.umap, "graphistry.umap"),
], ids=["hop", "chain", "gfql", "upload", "plot", "featurize", "umap"])
def test_traced_function_opens_its_span(monkeypatch, func, span_name):
    """A helper inserted between the decorator and its function takes the span, and the function goes untraced."""
    def open_span(name, attrs=None):
        raise _SpanOpened(name)

    # Tracing off skips attrs_fn, which would need real arguments; the wrapper calls otel_span either way.
    monkeypatch.setattr(otel_mod, "otel_enabled", lambda: False)
    monkeypatch.setattr(otel_mod, "otel_span", open_span)

    # The span opens before the body runs, so no arguments are needed; an untraced function raises TypeError.
    with pytest.raises(_SpanOpened) as exc_info:
        func()
    assert exc_info.value.args == (span_name,)
