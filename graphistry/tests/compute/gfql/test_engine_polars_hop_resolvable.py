"""Single-hop dangling-endpoint check: cutting the resolvable ids to the keys in play changes no rows."""
import pandas as pd
import pytest

import graphistry
from graphistry.compute.gfql.index.api import index_trace
from graphistry.tests.gpu_lanes import CUDF_LANE, POLARS_GPU_LANE

pl = pytest.importorskip("polars")

import graphistry.compute.gfql.lazy.engine.polars.hop_eager as hop_eager  # noqa: E402

ROUTE = "polars-hop-resolvable"
SEAM = "hop_restricted_resolvable"


def _frames():
    """300 nodes with a duplicate and a null id; edges with dangling ends on both sides and a duplicate."""
    nodes = pd.DataFrame({"id": [float(i) for i in range(300)] + [7.0, None]})
    nodes["seed"] = (nodes["id"] < 3).astype("int64")
    edges = pd.DataFrame({
        "s": [0.0, 0.0, 0.0, 1.0, 1.0, 2.0, 5.0, 6.0, 900.0, 7.0, None, 2.0, 8.0],
        "d": [5.0, 5.0, 901.0, 6.0, None, 7.0, 8.0, 0.0, 5.0, 1.0, 5.0, 2.0, 902.0],
    })
    edges["payload"] = range(len(edges))
    return nodes, edges


def _graph(engine, node_dtype):
    nodes, edges = _frames()
    if node_dtype == "str":
        nodes["id"] = nodes["id"].map(lambda v: None if pd.isna(v) else str(int(v)))
        for col in ("s", "d"):
            edges[col] = edges[col].map(lambda v: None if pd.isna(v) else str(int(v)))
    if engine == "polars":
        nodes, edges = pl.from_pandas(nodes), pl.from_pandas(edges)
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


def _ids(seeds, node_dtype):
    return [str(s) for s in seeds] if node_dtype == "str" else [float(s) for s in seeds]


def _rows(frame):
    frame = frame.to_pandas() if hasattr(frame, "to_pandas") else frame
    cols = sorted(frame.columns)
    return cols, sorted((tuple(None if pd.isna(v) else v for v in row) for row in frame[cols].itertuples(index=False)),
                        key=repr)


@pytest.mark.parametrize("node_dtype", ["float", "str"])
@pytest.mark.parametrize("hops", [1, 2])
@pytest.mark.parametrize("wave_front", [False, True], ids=["all-nodes", "wave-front"])
@pytest.mark.parametrize("direction", ["forward", "reverse", "undirected"])
@pytest.mark.parametrize("seeds", [[0, 1, 2], [900, 7], [999]], ids=["dense", "with-unknown-seed", "no-match"])
def test_small_frontier_hop_matches_pandas(seeds, direction, wave_front, hops, node_dtype):
    results = {}
    for engine in ("pandas", "polars"):
        seed_frame = pd.DataFrame({"id": _ids(seeds, node_dtype)})
        if engine == "polars":
            seed_frame = pl.from_pandas(seed_frame)
        out = _graph(engine, node_dtype).hop(
            nodes=seed_frame, hops=hops, direction=direction,
            return_as_wave_front=wave_front, engine=engine)
        results[engine] = (_rows(out._edges)[1], sorted(map(str, _rows(out._nodes)[1])))
    edges_pd, nodes_pd = results["pandas"]
    edges_pl, nodes_pl = results["polars"]
    assert edges_pl == edges_pd
    assert [n.split(",")[0] for n in nodes_pl] == [n.split(",")[0] for n in nodes_pd]


TWO_HOP = "MATCH (a {seed: 1})-[r1]->(b)-[r2]->(c) RETURN count(DISTINCT c.id) AS n"


def _decisions(query):
    """``served`` for every single hop the query ran, in order (one record per hop)."""
    with index_trace() as steps:
        _graph("polars", "float").gfql(query, engine="polars")
    return [step["served"] for step in steps if step.get("op") == "fast_path" and step.get("seam") == SEAM]


@pytest.mark.route_engaged(ROUTE)
def test_seeded_two_hop_restricts_every_hop_and_matches_pandas():
    decisions = _decisions(TWO_HOP)
    assert len(decisions) >= 2 and all(decisions), decisions
    expected = _graph("pandas", "float").gfql(TWO_HOP, engine="pandas")._nodes
    actual = _graph("polars", "float").gfql(TWO_HOP, engine="polars")._nodes
    assert actual["n"].to_list() == expected["n"].tolist()
    assert dict(actual.schema) == {"n": pl.Int64}


@pytest.mark.route_engaged(ROUTE)
def test_broad_frontier_keeps_the_whole_id_set_on_its_first_hop():
    decisions = _decisions(TWO_HOP.replace("seed: 1", "seed: 0"))
    assert decisions and decisions[0] is False, decisions


@pytest.mark.route_engaged(ROUTE)
@pytest.mark.parametrize("seed_rows, node_rows, restricts", [
    (10, 160, True), (10, 159, False), (0, 0, True),
], ids=["at-threshold", "below-threshold", "empty"])
def test_restriction_threshold(seed_rows, node_rows, restricts):
    assert hop_eager.RESTRICT_RESOLVABLE_MIN_NODES_PER_SEED == 16
    assert hop_eager._restrict_resolvable(seed_rows, node_rows) is restricts


@pytest.mark.route_engaged(ROUTE)
def test_gpu_target_keeps_the_whole_id_set(monkeypatch):
    from graphistry.compute.gfql import lazy

    monkeypatch.setattr(lazy, "active_target", lambda: lazy.ExecutionTarget.GPU)
    assert hop_eager._restrict_resolvable(1, 10_000) is False


@pytest.mark.parametrize("engine", [
    pytest.param("cudf", marks=pytest.mark.skipif(not CUDF_LANE, reason="requires TEST_CUDF=1")),
    pytest.param("polars-gpu", marks=pytest.mark.skipif(not POLARS_GPU_LANE, reason="requires TEST_POLARS_GPU=1")),
])
def test_seeded_two_hop_on_gpu_engines_matches_pandas(engine):
    nodes, edges = _frames()
    if engine == "cudf":
        cudf = pytest.importorskip("cudf")
        graph = graphistry.nodes(cudf.from_pandas(nodes), "id").edges(cudf.from_pandas(edges), "s", "d")
    else:
        graph = _graph("polars", "float")
    with index_trace() as steps:
        actual = graph.gfql(TWO_HOP, engine=engine)._nodes
    expected = _graph("pandas", "float").gfql(TWO_HOP, engine="pandas")._nodes
    actual = actual.to_pandas() if hasattr(actual, "to_pandas") else actual
    assert actual["n"].tolist() == expected["n"].tolist()
    assert str(actual["n"].dtype) == str(expected["n"].dtype)
    assert not [s for s in steps if s.get("seam") == SEAM and s.get("served")], "GPU engines keep the whole id set"
