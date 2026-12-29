"""`GFQL_ROUTES_OFF=polars-khop` must really keep the two-hop body from running. UNRUN. With `P3245_switch.patch`.

Product test for ``graphistry/tests/compute/gfql/routes/test_route_switch_khop.py``.
"""
import pytest

import graphistry

pl = pytest.importorskip("polars")

from graphistry.compute.ast import e_undirected, n  # noqa: E402
from graphistry.compute.gfql.lazy.engine.polars.chain_specializations import khop_ball  # noqa: E402
from graphistry.compute.predicates.is_in import is_in  # noqa: E402
from graphistry.tests.compute.gfql.routes import switch  # noqa: E402


def _ask():
    g = graphistry.nodes(pl.DataFrame({"id": [0, 1, 2, 3]}), "id").edges(
        pl.DataFrame({"s": [0, 1, 2], "d": [1, 2, 3]}), "s", "d")
    out = g.gfql([n({"id": is_in([0])}), e_undirected(hops=2), n()], engine="polars")
    return sorted(out._nodes["id"].to_list()), sorted(out._edges.rows())


@pytest.fixture
def body_runs(monkeypatch):
    """Counts entries into the route's body, whatever name the dispatcher holds."""
    seen = []
    real = khop_ball._admitted_seed_step

    def spy(ops):
        seen.append(1)
        return real(ops)

    monkeypatch.setattr(khop_ball, "_admitted_seed_step", spy)
    return seen


@pytest.mark.route_engaged("polars-khop")
def test_the_route_runs_when_on(body_runs):
    _ask()
    assert body_runs


def test_off_keeps_the_body_out_and_the_answer_the_same(body_runs):
    on = _ask()
    del body_runs[:]
    with switch.routes_off(["polars-khop"]):
        off = _ask()
    assert body_runs == [] and off == on == ([0, 1, 2], [(0, 1), (1, 2)])


@pytest.mark.route_engaged("polars-khop")
def test_a_switch_aimed_at_the_wrong_module_is_caught(body_runs, monkeypatch):
    """The dispatcher holds its own name for the route: patching the defining module switches nothing off."""
    monkeypatch.setattr(switch, "_targets", lambda routes: [(khop_ball, "try_khop_ball")])
    with switch.routes_off(["polars-khop"]):
        _ask()
    assert body_runs, "this mutation would have silently left the route on"
