"""Configured relationship endpoint columns resolve as edge properties (#2687)."""
import pandas as pd
import pytest

from graphistry.tests.gpu_lanes import CUDF_LANE, POLARS_GPU_LANE

try:
    import polars as pl
except ImportError:
    pl = None


ALL_ENGINES = [
    pytest.param("pandas"),
    pytest.param("polars", marks=pytest.mark.skipif(pl is None, reason="polars is not installed")),
    pytest.param("cudf", marks=pytest.mark.skipif(not CUDF_LANE, reason="requires the cuDF test lane")),
    pytest.param(
        "polars-gpu",
        marks=pytest.mark.skipif(not POLARS_GPU_LANE, reason="requires the Polars-GPU test lane"),
    ),
]


def _graph(engine: str, source: str = "s", destination: str = "d", payload: bool = False):
    nodes = pd.DataFrame({"id": [0, 1, 2]})
    edges = pd.DataFrame({
        source: [0, 0, 1],
        destination: [1, 2, 2],
        "edge_type": ["FOLLOWS"] * 3,
        "eid": ["e0", "e1", "e2"],
    })
    if payload:
        edges["src"] = [99, 99, 98]
        edges["dst"] = [88, 88, 87]
    if engine in {"polars", "polars-gpu"}:
        nodes, edges = pl.from_pandas(nodes), pl.from_pandas(edges)
    elif engine == "cudf":
        import cudf

        nodes, edges = cudf.from_pandas(nodes), cudf.from_pandas(edges)
    import graphistry

    return graphistry.nodes(nodes, "id").edges(edges, source, destination)


def _records(frame):
    if engine_has_pandas_conversion(frame):
        frame = frame.to_pandas()
    return frame.to_dict("records")


def engine_has_pandas_conversion(frame) -> bool:
    return hasattr(frame, "to_pandas")


@pytest.mark.parametrize("source,destination", [("s", "d"), ("src", "dst")])
@pytest.mark.parametrize("engine", ALL_ENGINES)
def test_endpoint_property_grouping_matches_source_node(engine, source, destination):
    query = (
        f"MATCH (a)-[e {{edge_type: 'FOLLOWS'}}]->(b) "
        f"RETURN e.{source} AS actor_id, count(e) AS c ORDER BY c DESC LIMIT 10"
    )
    records = _records(_graph(engine, source, destination).gfql(query, engine=engine)._nodes)
    assert records == [{"actor_id": 0, "c": 2}, {"actor_id": 1, "c": 1}]


@pytest.mark.parametrize("column", ["s", "d"])
@pytest.mark.parametrize("engine", ALL_ENGINES)
def test_endpoint_property_ungrouped_projection(engine, column):
    graph = _graph(engine)
    query = f"MATCH (a)-[e {{edge_type: 'FOLLOWS'}}]->(b) RETURN e.{column} AS value ORDER BY value"
    values = [record["value"] for record in _records(graph.gfql(query, engine=engine)._nodes)]
    assert values == [0, 0, 1] if column == "s" else [1, 2, 2]


@pytest.mark.parametrize("engine", ALL_ENGINES)
def test_endpoint_payload_columns_keep_precedence_over_bindings(engine):
    graph = _graph(engine, "s", "d", payload=True)
    query = (
        "MATCH (a)-[e {edge_type: 'FOLLOWS'}]->(b) "
        "RETURN e.src AS src, e.dst AS dst ORDER BY src"
    )
    records = _records(graph.gfql(query, engine=engine)._nodes)
    assert records == [
        {"src": 98, "dst": 87},
        {"src": 99, "dst": 88},
        {"src": 99, "dst": 88},
    ]


@pytest.mark.parametrize("engine", ALL_ENGINES)
def test_endpoint_property_where_and_directions_parity(engine):
    graph = _graph(engine)
    queries = [
        "MATCH (a)-[e]->(b) WHERE e.s = 0 RETURN e.d AS value ORDER BY value",
        "MATCH (a)<-[e]-(b) RETURN e.s AS value, e.d AS dst ORDER BY value, dst",
        "MATCH (a)-[e]-(b) RETURN e.s AS value, e.d AS dst ORDER BY value, dst",
    ]
    for query in queries:
        assert _records(graph.gfql(query, engine=engine)._nodes) == _records(
            graph.gfql(query, engine="pandas")._nodes
        )
        assert all(
            record["value"] is not None
            for record in _records(graph.gfql(query, engine=engine)._nodes)
        )
