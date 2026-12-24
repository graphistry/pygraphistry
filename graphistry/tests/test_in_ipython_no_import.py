"""in_ipython() answers from an already-imported IPython and never imports IPython itself."""
import builtins
import sys
import types
import warnings

import pandas as pd
import pytest

import graphistry
from graphistry.render.resolve_render_mode import resolve_cascaded
from graphistry.util import display_html, in_ipython, warn


def _record_ipython_imports(monkeypatch):
    """Attempts to import IPython, recorded so that a test also fails where IPython is not installed."""
    tried = []

    class Record:
        def find_spec(self, name, path=None, target=None):
            if name == "IPython":
                tried.append(name)

    monkeypatch.delitem(sys.modules, "IPython", raising=False)
    monkeypatch.setattr(sys, "meta_path", [Record(), *sys.meta_path])
    return tried


def test_in_ipython_does_not_import_ipython(monkeypatch):
    tried = _record_ipython_imports(monkeypatch)
    monkeypatch.delattr(builtins, "__IPYTHON__", raising=False)
    assert in_ipython() is False
    assert tried == [] and "IPython" not in sys.modules


def test_in_ipython_terminal_ipython_flag_is_not_a_kernel(monkeypatch):
    # Terminal IPython sets __IPYTHON__ in builtins but has no IPKernelApp; the old in_ipython() also returned False.
    monkeypatch.setattr(builtins, "__IPYTHON__", True, raising=False)
    monkeypatch.delitem(sys.modules, "IPython", raising=False)
    assert in_ipython() is False
    fake = types.ModuleType("IPython")
    fake.get_ipython = lambda: types.SimpleNamespace(config={})
    monkeypatch.setitem(sys.modules, "IPython", fake)
    assert in_ipython() is False


def test_in_ipython_kernel_from_an_already_imported_ipython_is_true(monkeypatch):
    monkeypatch.delattr(builtins, "__IPYTHON__", raising=False)
    fake = types.ModuleType("IPython")
    fake.get_ipython = lambda: types.SimpleNamespace(config={"IPKernelApp": {}})
    monkeypatch.setitem(sys.modules, "IPython", fake)
    assert in_ipython() is True


def test_in_ipython_kernel_when_ipython_serves_get_ipython_lazily(monkeypatch):
    """IPython 9.17+ exposes get_ipython through a module __getattr__, which attribute checks on 3.12+ do not see."""
    fake = types.ModuleType("IPython")

    def lazy(name):
        if name == "get_ipython":
            return lambda: types.SimpleNamespace(config={"IPKernelApp": {}})
        raise AttributeError(name)

    fake.__getattr__ = lazy
    monkeypatch.setitem(sys.modules, "IPython", fake)
    assert in_ipython() is True


def test_in_ipython_partial_or_unusual_ipython_is_false(monkeypatch):
    monkeypatch.delattr(builtins, "__IPYTHON__", raising=False)
    partial = types.ModuleType("IPython")
    monkeypatch.setitem(sys.modules, "IPython", partial)
    assert in_ipython() is False
    fake = types.ModuleType("IPython")
    monkeypatch.setitem(sys.modules, "IPython", fake)
    fake.get_ipython = lambda: None
    assert in_ipython() is False

    def broken_import():
        raise ImportError("broken ipython")

    fake.get_ipython = broken_import
    assert in_ipython() is False


class _ShellWithBrokenConfig:
    def __init__(self, error):
        self.error = error

    @property
    def config(self):
        raise self.error


_ERRORS = [ImportError("missing library"), RuntimeError("binary mismatch"), AttributeError("wrong traitlets"), OSError("bad file"),
           ValueError("numpy.dtype size changed")]


@pytest.mark.parametrize("where", ["import", "get_ipython", "config"])
@pytest.mark.parametrize("error", _ERRORS, ids=lambda error: type(error).__name__)
def test_a_broken_ipython_install_is_not_a_notebook_and_does_not_raise(monkeypatch, where, error):
    def fail(*_):
        raise error

    fake = types.ModuleType("IPython")
    if where == "import":
        fake.__getattr__ = fail
    elif where == "get_ipython":
        fake.get_ipython = fail
    else:
        fake.get_ipython = lambda: _ShellWithBrokenConfig(error)
    monkeypatch.setitem(sys.modules, "IPython", fake)

    assert in_ipython() is False


@pytest.mark.parametrize("shell", [object(), types.SimpleNamespace(config=None)], ids=["no-config", "config-is-none"])
def test_a_shell_without_a_usable_config_is_not_a_notebook(monkeypatch, shell):
    fake = types.ModuleType("IPython")
    fake.get_ipython = lambda: shell
    monkeypatch.setitem(sys.modules, "IPython", fake)

    assert in_ipython() is False


def test_a_configured_shell_that_is_not_a_kernel_is_not_a_notebook(monkeypatch):
    fake = types.ModuleType("IPython")
    fake.get_ipython = lambda: types.SimpleNamespace(config={"TerminalIPythonApp": {}})
    monkeypatch.setitem(sys.modules, "IPython", fake)

    assert in_ipython() is False


def test_an_exit_request_is_not_swallowed(monkeypatch):
    fake = types.ModuleType("IPython")
    fake.get_ipython = lambda: (_ for _ in ()).throw(KeyboardInterrupt())
    monkeypatch.setitem(sys.modules, "IPython", fake)

    with pytest.raises(KeyboardInterrupt):
        in_ipython()


class _BrokenIPythonFinder:
    """Every import of IPython, or of a part of it, raises ``error``."""

    def __init__(self, error):
        self.error = error

    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] == "IPython":
            raise self.error


def _break_ipython(monkeypatch, error):
    for name in [name for name in sys.modules if name.split(".")[0] == "IPython"]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "meta_path", [_BrokenIPythonFinder(error), *sys.meta_path])


@pytest.mark.parametrize("error", _ERRORS, ids=lambda error: type(error).__name__)
def test_html_that_cannot_be_displayed_is_reported_not_raised(monkeypatch, error):
    _break_ipython(monkeypatch, error)

    assert display_html("<b>x</b>") is False


@pytest.mark.parametrize("error", _ERRORS, ids=lambda error: type(error).__name__)
def test_a_static_plot_returns_its_bytes_when_ipython_is_broken(monkeypatch, error):
    monkeypatch.setattr("graphistry.PlotterBase.render_graphviz", lambda *_, **__: b"<svg/>")
    g = graphistry.edges(pd.DataFrame({"s": ["a"], "d": ["b"]}), "s", "d")
    _break_ipython(monkeypatch, error)

    assert g.plot_static(format="svg", engine="graphviz-svg") == b"<svg/>"


def test_a_static_plot_still_reports_bad_svg(monkeypatch):
    pytest.importorskip("IPython")
    monkeypatch.setattr("graphistry.PlotterBase.render_graphviz", lambda *_, **__: b"<svg")
    g = graphistry.edges(pd.DataFrame({"s": ["a"], "d": ["b"]}), "s", "d")

    with pytest.raises(Exception, match="no element found|unclosed|not well-formed"):
        g.plot_static(format="svg", engine="graphviz-svg")


@pytest.mark.parametrize("error", _ERRORS, ids=lambda error: type(error).__name__)
def test_a_graph_is_built_while_ipython_is_broken(monkeypatch, error):
    fake = types.ModuleType("IPython")
    fake.__getattr__ = lambda name: (_ for _ in ()).throw(error)
    monkeypatch.setitem(sys.modules, "IPython", fake)
    resolve_cascaded.cache_clear()
    try:
        g = graphistry.edges(pd.DataFrame({"s": ["a"], "d": ["b"]}), "s", "d")
        assert len(g._edges) == 1
    finally:
        resolve_cascaded.cache_clear()


def test_warn_outside_ipython_does_not_import_ipython(monkeypatch):
    tried = _record_ipython_imports(monkeypatch)
    monkeypatch.delattr(builtins, "__IPYTHON__", raising=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warn("hello")
    assert any("hello" in str(w.message) for w in caught)
    assert tried == [] and "IPython" not in sys.modules
