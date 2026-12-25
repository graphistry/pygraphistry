"""Policy hooks match the pandas chain on every engine, and a denial stops the work; cudf and polars-gpu need their GPU lanes.

pandas is the reference. pandas and polars params run anywhere and are the CPU controls. Every answer must come back as
the requested engine's own frame. Spies are checked against an allowed run first, so a zero count means something.
"""
from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd
import pytest

import graphistry
from graphistry.compute import ast as gfql_ast
from graphistry.compute.ast import ASTLet, call, e_forward, n
from graphistry.compute.ASTSerializable import ASTSerializable
from graphistry.compute.gfql.policy import PolicyException
from graphistry.tests.gpu_lanes import CUDF_LANE, POLARS_GPU_LANE

_CUDF = pytest.param("cudf", marks=pytest.mark.skipif(not CUDF_LANE, reason="cudf tests need TEST_CUDF=1"))
_POLARS_GPU = pytest.param("polars-gpu", marks=pytest.mark.skipif(not POLARS_GPU_LANE, reason="requires actual polars-gpu"))
ENGINES = ["pandas", "polars", _CUDF, _POLARS_GPU]
FRAME_LIBRARY = {"pandas": "pandas", "polars": "polars", "cudf": "cudf", "polars-gpu": "polars"}
POLARS = ("polars", "polars-gpu")
HOOKS = ("preload", "postload", "precompile", "postcompile", "prechain", "postchain", "precall", "postcall",
         "prelet", "postlet", "preletbinding", "postletbinding")

NAMED = [n(name="a"), e_forward(name="r"), n(name="b")]
SHAPES = {
    "chain-hop": ([n(), e_forward(), n()], {}),
    "chain-seeded": ([n({"id": 1}), e_forward(), n()], {}),
    "chain-edge-first": ([e_forward()], {}),
    "chain-rows": (NAMED + [call("rows", {"table": "nodes", "source": "b"})], {}),
    "named-rows": (NAMED + [call("rows")], {}),
    "rows-limit": ([n(), call("rows", {"table": "nodes"}), call("limit", {"value": 2})], {}),
    "call-only": ([call("get_degrees")], {}),
    "cypher-match": ("MATCH (a)-[r]->(b) RETURN a.id AS a, b.id AS b", {}),
    "cypher-count": ("MATCH (a)-[r]->(b) RETURN count(*) AS c", {}),
    "cypher-group": ("MATCH (a)-[r]->(b) RETURN a.id AS a, count(*) AS c ORDER BY a", {}),
    "cypher-optional": ("MATCH (a) OPTIONAL MATCH (a)-[r]->(b) RETURN a.id AS a, b.id AS b", {}),
    "cypher-union": ("MATCH (a) RETURN a.id AS a UNION MATCH (b) RETURN b.id AS a", {}),
    "let-chain": (ASTLet({"one": n({"p": 1}), "two": n()}), {"output": "two"}),
    "let-call": (ASTLet({"deg": call("get_degrees")}), {}),
}
# every shape but the let() of a bare call, which runs no chain
CHAINED = [name for name in SHAPES if name != "let-call"]


def _graph(engine: str, lazy: bool = False) -> Any:
    nodes = pd.DataFrame({"id": [1, 2, 3], "p": [1, 2, 3]})
    edges = pd.DataFrame({"src": [1, 2, 3], "dst": [2, 3, 1]})
    if engine == "cudf":
        import cudf

        nodes, edges = cudf.from_pandas(nodes), cudf.from_pandas(edges)
    elif engine in POLARS:
        pl = pytest.importorskip("polars")
        nodes, edges = pl.from_pandas(nodes), pl.from_pandas(edges)
        if lazy:
            nodes, edges = nodes.lazy(), edges.lazy()
    return graphistry.edges(edges, "src", "dst").nodes(nodes, "id")


def _serialized(value: Any) -> Any:
    if isinstance(value, list):
        return [_serialized(item) for item in value]
    return value.to_json(validate=False) if isinstance(value, ASTSerializable) else value


def _run(engine: str, name: str, lazy: bool = False, deny: str = "") -> Any:
    """(outcome, what each hook was handed). ``deny`` raises the first time it runs."""
    query, extra = SHAPES[name]
    # Polars runs OPTIONAL MATCH by seeding the optional arm with node ids, which its hooks see in query and call_params
    show_query = name != "cypher-optional"
    seen: List[Any] = []

    def handler(hook: str) -> Any:
        def run(context: Dict[str, Any]) -> None:
            stats = context.get("graph_stats") or {}
            seen.append((hook, context.get("query_type"), context.get("operation_path"), context.get("execution_depth"),
                         context.get("success"), context.get("call_op"),
                         repr(context.get("call_params")) if show_query else None,
                         repr(_serialized(context.get("query"))) if show_query else None,
                         stats.get("nodes"), stats.get("edges"), context.get("error_type"), sorted(context)))
            if hook == deny and sum(1 for event in seen if event[0] == hook) == 1:
                raise PolicyException(context["phase"], f"no {hook}")
        return run

    try:
        _graph(engine, lazy).gfql(query, engine=engine, policy={hook: handler(hook) for hook in HOOKS}, **extra)
    except PolicyException as error:
        return (error.phase, error.reason, type(error.__cause__).__name__), seen
    except Exception as error:  # noqa: BLE001
        return (type(error).__name__,), seen
    return ("answered",), seen


def _answer(engine: str, name: str, policy: Any) -> List[Any]:
    query, extra = SHAPES[name]
    out = _graph(engine).gfql(query, engine=engine, policy=policy, **extra)
    frames: List[Any] = []
    for frame, is_edges in ((out._nodes, False), (out._edges, True)):
        if frame is None:
            frames.append(None)
            continue
        assert type(frame).__module__.split(".")[0] == FRAME_LIBRARY[engine]
        local = frame if isinstance(frame, pd.DataFrame) else frame.to_pandas()
        # which columns an empty edge frame keeps depends on the route that answered, with pandas too
        columns = None if is_edges and len(local) == 0 else sorted(local.columns)
        frames.append((columns, sorted(map(repr, local[sorted(local.columns)].values.tolist()))))
    return frames


def _spy_collects_besides_hook_statistics(monkeypatch: pytest.MonkeyPatch, work: List[str]) -> None:
    """Every collect except the per-frame row counts behind the graph statistics that hooks receive on lazy input."""
    import polars as pl

    from graphistry.compute.gfql.policy import stats

    counting: List[bool] = []
    count, collect = stats.frame_row_count, pl.LazyFrame.collect

    def count_rows(frame: Any) -> int:
        counting.append(True)
        try:
            return count(frame)
        finally:
            counting.pop()

    def spied(self: Any, *args: Any, **kwargs: Any) -> Any:
        if not counting:
            work.append("collect")
        return collect(self, *args, **kwargs)

    monkeypatch.setattr(stats, "frame_row_count", count_rows)
    monkeypatch.setattr(pl.LazyFrame, "collect", spied)


def _spy_work(monkeypatch: pytest.MonkeyPatch, engine: str) -> List[str]:
    work: List[str] = []

    def spy(owner: Any, name: str) -> None:
        real = getattr(owner, name)

        def run(*args: Any, **kwargs: Any) -> Any:
            work.append(name)
            return real(*args, **kwargs)

        monkeypatch.setattr(owner, name, run)

    for owner in (gfql_ast.ASTNode, gfql_ast.ASTEdge, gfql_ast.ASTCall):
        spy(owner, "execute")
    if engine in POLARS:
        import polars as pl

        from graphistry.compute.gfql.lazy.engine.polars import chain as polars_chain

        spy(polars_chain, "chain_polars")
        spy(polars_chain, "get_degrees_polars")
        _spy_collects_besides_hook_statistics(monkeypatch, work)
    from graphistry.compute.gfql.call import executor

    spy(executor, "_execute_validated_call")
    return work


INPUTS = [(engine, False) for engine in ("pandas", "polars")] + [("polars", True)]
CASES = [pytest.param(engine, lazy, id=f"{engine}-{'lazy' if lazy else 'eager'}") for engine, lazy in INPUTS] + [
    pytest.param("cudf", False, id="cudf-eager", marks=_CUDF.marks),
    pytest.param("polars-gpu", False, id="polars-gpu-eager", marks=_POLARS_GPU.marks),
    pytest.param("polars-gpu", True, id="polars-gpu-lazy", marks=_POLARS_GPU.marks),
]


@pytest.mark.parametrize("name", list(SHAPES))
@pytest.mark.parametrize("engine,lazy", CASES)
def test_hooks_match_pandas(engine: str, lazy: bool, name: str) -> None:
    expected = _run("pandas", name)
    assert expected[0] == ("answered",) and expected[1]
    assert _run(engine, name, lazy) == expected


@pytest.mark.parametrize("name", list(SHAPES))
@pytest.mark.parametrize("engine", ENGINES)
def test_each_denial_matches_pandas(engine: str, name: str) -> None:
    for hook in sorted({event[0] for event in _run("pandas", name)[1]}):
        expected = _run("pandas", name, deny=hook)
        assert expected[0][0] != "answered", hook
        assert _run(engine, name, deny=hook) == expected, hook


@pytest.mark.parametrize("name", CHAINED)
@pytest.mark.parametrize("engine,lazy", CASES)
def test_prechain_denial_computes_nothing(monkeypatch: pytest.MonkeyPatch, engine: str, lazy: bool, name: str) -> None:
    query, extra = SHAPES[name]
    g = _graph(engine, lazy)
    work = _spy_work(monkeypatch, engine)
    g.gfql(query, engine=engine, policy={hook: lambda context: None for hook in HOOKS}, **extra)
    assert work, "the spies must see an allowed query work"
    work.clear()

    def deny(context: Dict[str, Any]) -> None:
        raise PolicyException(context["phase"], "no")

    with pytest.raises((PolicyException, RuntimeError), match="no"):  # let() wraps in RuntimeError, as on pandas
        g.gfql(query, engine=engine, policy={"prechain": deny}, **extra)
    assert work == []


@pytest.mark.parametrize("name", ["call-only", "let-call"])
@pytest.mark.parametrize("engine", ENGINES)
def test_precall_denial_stops_before_the_call_runs(monkeypatch: pytest.MonkeyPatch, engine: str, name: str) -> None:
    query, extra = SHAPES[name]
    g = _graph(engine)
    work = _spy_work(monkeypatch, engine)
    kernels = {"get_degrees_polars", "_execute_validated_call"}
    g.gfql(query, engine=engine, policy={"precall": lambda context: None}, **extra)
    assert kernels & set(work), "the spies must see the call run"
    work.clear()

    def deny(context: Dict[str, Any]) -> None:
        raise PolicyException(context["phase"], "no")

    with pytest.raises((PolicyException, RuntimeError), match="no"):
        g.gfql(query, engine=engine, policy={"precall": deny}, **extra)
    assert not kernels & set(work)


@pytest.mark.parametrize("name", list(SHAPES))
@pytest.mark.parametrize("engine", ENGINES)
def test_a_policy_does_not_change_the_answer(engine: str, name: str) -> None:
    plain = _answer(engine, name, None)
    assert any(frame is not None and frame[1] for frame in plain)
    assert _answer(engine, name, {hook: lambda context: None for hook in HOOKS}) == plain


@pytest.mark.parametrize("name", list(SHAPES))
@pytest.mark.parametrize("engine", [_POLARS_GPU])
def test_a_policied_query_still_collects_on_the_gpu(monkeypatch: pytest.MonkeyPatch, engine: str, name: str) -> None:
    import polars as pl

    on_gpu: List[bool] = []
    collect = pl.LazyFrame.collect

    def spy(self: Any, *args: Any, **kwargs: Any) -> Any:
        on_gpu.append(isinstance(kwargs.get("engine"), pl.GPUEngine))
        return collect(self, *args, **kwargs)

    monkeypatch.setattr(pl.LazyFrame, "collect", spy)
    _answer(engine, name, None)
    plain = any(on_gpu)
    on_gpu.clear()
    _answer(engine, name, {hook: lambda context: None for hook in HOOKS})
    assert any(on_gpu) or not plain
