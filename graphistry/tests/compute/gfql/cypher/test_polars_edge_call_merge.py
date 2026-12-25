"""NetworkX write calls merge computed properties back into the graph on every engine."""

import datetime
from typing import Dict, List
from unittest.mock import patch

import pandas as pd
import pytest

import graphistry
from graphistry.Engine import is_polars_df
from graphistry.compute.exceptions import ErrorCode, GFQLValidationError
from graphistry.compute.gfql.cypher.procedures.common import (
    _left_join_property_rows,
    merge_edge_property_rows,
    merge_node_property_columns,
    merge_node_property_rows,
)
from graphistry.tests.gpu_lanes import POLARS_GPU_LANE, skip_unless_cudf

FRAME_ENGINES = ["pandas", "polars", "cudf"]


def _frame(pdf: pd.DataFrame, engine: str):
    if engine == "polars":
        pl = pytest.importorskip("polars")
        return pl.from_pandas(pdf)
    if engine == "cudf":
        skip_unless_cudf()
        import cudf

        return cudf.from_pandas(pdf)
    return pdf


def _assert_frame_engine(frame: object, engine: str) -> None:
    assert is_polars_df(frame) == (engine == "polars")
    assert isinstance(frame, pd.DataFrame) == (engine == "pandas")


def _records(frame: object, engine: str) -> List[Dict[str, object]]:
    if is_polars_df(frame):
        import polars as pl

        if isinstance(frame, pl.LazyFrame):
            frame = frame.collect()
        return frame.to_dicts()
    if engine == "cudf":
        skip_unless_cudf()
        import cudf

        if not isinstance(frame, cudf.DataFrame):
            pytest.fail(f"expected cuDF output, got {type(frame)}")
        return frame.to_pandas().to_dict(orient="records")
    if isinstance(frame, pd.DataFrame):
        return frame.to_dict(orient="records")
    pytest.fail(f"unsupported output frame: {type(frame)}")


def _assert_polars_result_frames(result, engine: str) -> None:
    if engine in {"polars", "polars-gpu"}:
        assert is_polars_df(result._nodes)
        assert is_polars_df(result._edges)


@pytest.mark.parametrize(
    "engine",
    [
        "pandas",
        "polars",
        pytest.param("polars-gpu", marks=pytest.mark.skipif(not POLARS_GPU_LANE, reason="requires TEST_POLARS_GPU=1")),
        "cudf",
    ],
)
def test_edge_betweenness_write_call_merges_properties_on_engine(engine):
    pytest.importorskip("networkx")
    if engine == "cudf":
        skip_unless_cudf()
        import cudf

    nodes = pd.DataFrame({"id": ["a", "b", "c"]})
    edges = pd.DataFrame(
        {
            "eid": [10, 11],
            "src": ["a", "b"],
            "dst": ["b", "c"],
            "weight": [7, 8],
        }
    )
    if engine in {"polars", "polars-gpu"}:
        pl = pytest.importorskip("polars")
        nodes, edges = pl.from_pandas(nodes), pl.from_pandas(edges)
    elif engine == "cudf":
        nodes, edges = cudf.from_pandas(nodes), cudf.from_pandas(edges)

    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    result = graph.gfql(
        "CALL graphistry.nx.edge_betweenness_centrality.write({directed: false})",
        engine=engine,
    )

    _assert_polars_result_frames(result, engine)
    actual = sorted(_records(result._edges, engine), key=lambda row: row["eid"])
    assert [row["eid"] for row in actual] == [10, 11]
    assert [row["weight"] for row in actual] == [7, 8]
    assert [row["edge_betweenness_centrality"] for row in actual] == pytest.approx([2 / 3, 2 / 3])


@pytest.mark.parametrize(
    "engine",
    [
        "polars",
        pytest.param("polars-gpu", marks=pytest.mark.skipif(not POLARS_GPU_LANE, reason="requires TEST_POLARS_GPU=1")),
    ],
)
def test_pagerank_write_call_merges_node_properties_on_engine(engine):
    pytest.importorskip("networkx")
    pl = pytest.importorskip("polars")
    nodes = pl.DataFrame({"id": ["a", "b", "c"], "label": ["A", "B", "C"]})
    edges = pl.DataFrame({"src": ["a", "b", "c"], "dst": ["b", "c", "a"]})
    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")

    result = graph.gfql(
        "CALL graphistry.nx.pagerank.write({alpha: 0.85, out_col: 'rank'})",
        engine=engine,
    )

    _assert_polars_result_frames(result, engine)
    actual = sorted(_records(result._nodes, engine), key=lambda row: row["id"])
    assert [row["id"] for row in actual] == ["a", "b", "c"]
    assert [row["label"] for row in actual] == ["A", "B", "C"]
    assert sum(row["rank"] for row in actual) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "engine",
    [
        "pandas",
        "polars",
        pytest.param("polars-gpu", marks=pytest.mark.skipif(not POLARS_GPU_LANE, reason="requires TEST_POLARS_GPU=1")),
    ],
)
def test_pagerank_write_call_overwrites_existing_output_column_like_pandas(engine):
    pytest.importorskip("networkx")
    nodes_pdf = pd.DataFrame(
        {"id": ["a", "b", "c"], "rank": [99.0, 98.0, 97.0], "label": ["A", "B", "C"]}
    )
    edges_pdf = pd.DataFrame({"src": ["a", "b", "c"], "dst": ["b", "c", "a"]})
    nodes, edges = nodes_pdf, edges_pdf
    if engine in {"polars", "polars-gpu"}:
        pl = pytest.importorskip("polars")
        nodes, edges = pl.from_pandas(nodes), pl.from_pandas(edges)

    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    result = graph.gfql(
        "CALL graphistry.nx.pagerank.write({alpha: 0.85, out_col: 'rank'})",
        engine=engine,
    )
    _assert_polars_result_frames(result, engine)

    actual = sorted(_records(result._nodes, engine), key=lambda row: row["id"])
    pandas_graph = graphistry.nodes(nodes_pdf, "id").edges(edges_pdf, "src", "dst")
    pandas_result = pandas_graph.gfql(
        "CALL graphistry.nx.pagerank.write({alpha: 0.85, out_col: 'rank'})",
        engine="pandas",
    )
    expected = sorted(_records(pandas_result._nodes, "pandas"), key=lambda row: row["id"])
    assert [row["id"] for row in actual] == [row["id"] for row in expected]
    assert [row["label"] for row in actual] == [row["label"] for row in expected]
    assert [row["label"] for row in actual] == ["A", "B", "C"]
    assert [row["rank"] for row in actual] == pytest.approx([row["rank"] for row in expected])


@pytest.mark.parametrize(
    "engine",
    [
        "pandas",
        "polars",
        pytest.param("polars-gpu", marks=pytest.mark.skipif(not POLARS_GPU_LANE, reason="requires TEST_POLARS_GPU=1")),
    ],
)
def test_pagerank_write_call_handles_empty_graph_like_pandas(engine):
    pytest.importorskip("networkx")
    nodes_pdf = pd.DataFrame({"id": pd.Series([], dtype="object"), "label": pd.Series([], dtype="object")})
    edges_pdf = pd.DataFrame(
        {"src": pd.Series([], dtype="object"), "dst": pd.Series([], dtype="object")}
    )
    nodes, edges = nodes_pdf, edges_pdf
    if engine in {"polars", "polars-gpu"}:
        pl = pytest.importorskip("polars")
        nodes, edges = pl.from_pandas(nodes), pl.from_pandas(edges)

    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    result = graph.gfql(
        "CALL graphistry.nx.pagerank.write({alpha: 0.85, out_col: 'rank'})",
        engine=engine,
    )
    _assert_polars_result_frames(result, engine)

    pandas_graph = graphistry.nodes(nodes_pdf, "id").edges(edges_pdf, "src", "dst")
    pandas_result = pandas_graph.gfql(
        "CALL graphistry.nx.pagerank.write({alpha: 0.85, out_col: 'rank'})",
        engine="pandas",
    )
    assert _records(result._nodes, engine) == _records(pandas_result._nodes, "pandas")
    assert _records(result._edges, engine) == _records(pandas_result._edges, "pandas")


@pytest.mark.parametrize("engine", FRAME_ENGINES)
def test_merge_edge_property_rows_keeps_edge_rows_and_order(engine):
    edges = pd.DataFrame(
        {"eid": [10, 11, 12, 13], "src": ["c", "a", "a", "b"], "dst": ["a", "b", "b", "c"], "weight": [7, 8, 9, 6]}
    )
    rows = pd.DataFrame({"source": ["b", "a"], "destination": ["c", "b"], "score": [0.25, 0.5]})
    graph = graphistry.edges(_frame(edges, engine), "src", "dst")

    result = merge_edge_property_rows(graph, rows, source_value_col="score", output_value_col="score")

    _assert_frame_engine(result._edges, engine)
    actual = _records(result._edges, engine)
    if engine == "cudf":
        # cuDF merge does not keep left row order.
        actual = sorted(actual, key=lambda row: row["eid"])
    assert [row["eid"] for row in actual] == [10, 11, 12, 13]
    assert [row["weight"] for row in actual] == [7, 8, 9, 6]
    assert pd.isna(actual[0]["score"])
    assert [row["score"] for row in actual[1:]] == [0.5, 0.5, 0.25]


@pytest.mark.parametrize("engine", FRAME_ENGINES)
def test_merge_edge_property_rows_replaces_existing_output_column(engine):
    edges = pd.DataFrame({"src": ["a", "b"], "dst": ["b", "c"], "score": [99.0, 98.0]})
    rows = pd.DataFrame({"source": ["a", "b"], "destination": ["b", "c"], "raw": [0.5, 0.25]})
    graph = graphistry.edges(_frame(edges, engine), "src", "dst")

    result = merge_edge_property_rows(graph, rows, source_value_col="raw", output_value_col="score")

    _assert_frame_engine(result._edges, engine)
    assert _records(result._edges, engine) == [
        {"src": "a", "dst": "b", "score": 0.5},
        {"src": "b", "dst": "c", "score": 0.25},
    ]


@pytest.mark.parametrize("engine", FRAME_ENGINES)
def test_merge_edge_property_rows_declines_graph_without_edges(engine):
    graph = graphistry.nodes(_frame(pd.DataFrame({"id": ["a"]}), engine), "id")
    rows = pd.DataFrame({"source": ["a"], "destination": ["a"], "score": [1.0]})

    with pytest.raises(GFQLValidationError) as exc_info:
        merge_edge_property_rows(graph, rows, source_value_col="score", output_value_col="score")

    assert exc_info.value.code == ErrorCode.E108


@pytest.mark.parametrize("engine", FRAME_ENGINES)
def test_merge_node_property_rows_keeps_node_rows_and_order(engine):
    nodes = pd.DataFrame({"id": ["c", "a", "b"], "label": ["C", "A", "B"], "rank": [99.0, 98.0, 97.0]})
    rows = pd.DataFrame({"nodeId": ["a", "c"], "raw": [0.5, 0.25]})
    graph = graphistry.nodes(_frame(nodes, engine), "id")

    result = merge_node_property_rows(graph, rows, source_value_col="raw", output_value_col="rank")

    actual = _records(result._nodes, engine)
    assert [row["id"] for row in actual] == ["c", "a", "b"]
    assert [row["label"] for row in actual] == ["C", "A", "B"]
    assert [row["rank"] for row in actual[:2]] == [0.25, 0.5]
    assert pd.isna(actual[2]["rank"])


@pytest.mark.parametrize("engine", FRAME_ENGINES)
def test_merge_node_property_columns_replaces_each_value_column(engine):
    nodes = pd.DataFrame({"id": ["b", "a"], "hub": [9.0, 9.0], "label": ["B", "A"]})
    rows = pd.DataFrame({"nodeId": ["a", "b"], "hub": [0.1, 0.2], "authority": [0.3, 0.4]})
    graph = graphistry.nodes(_frame(nodes, engine), "id")

    result = merge_node_property_columns(graph, rows, value_columns=("hub", "authority"))

    assert _records(result._nodes, engine) == [
        {"id": "b", "label": "B", "hub": 0.2, "authority": 0.4},
        {"id": "a", "label": "A", "hub": 0.1, "authority": 0.3},
    ]


_DAYS = pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04"])
_BIG = 2 ** 60
_EDGE_KEY_SHAPES = {
    "str": (list("abca"), list("bcdd"), list("abcd")),
    "int": ([1, 2, 3, 1], [2, 3, 4, 4], [1, 2, 3, 4]),
    "uint64_above_2_53": (
        pd.array([_BIG + 1, _BIG + 2, _BIG + 3, _BIG + 1], dtype="uint64"),
        pd.array([_BIG + 2, _BIG + 3, _BIG + 4, _BIG + 4], dtype="uint64"),
        pd.array([_BIG + 1, _BIG + 2, _BIG + 3, _BIG + 4], dtype="uint64"),
    ),
    "datetime": (_DAYS[[0, 1, 2, 0]], _DAYS[[1, 2, 3, 3]], _DAYS),
    "parallel_edges": (list("aabc"), list("bbcd"), list("abcd")),
    "self_loop": (list("aabc"), list("abcd"), list("abcd")),
}
_EDGE_SCORE_CALL = "CALL graphistry.nx.edge_betweenness_centrality.write({out_col: 'score'})"


def _key_shape_frames(shape: str):
    src, dst, ids = _EDGE_KEY_SHAPES[shape]
    return pd.DataFrame({"id": ids}), pd.DataFrame({"src": src, "dst": dst, "w": [0, 1, 2, 3]})


@pytest.mark.parametrize("shape", sorted(_EDGE_KEY_SHAPES))
def test_edge_write_call_on_polars_matches_pandas_for_edge_key_shape(shape):
    pytest.importorskip("networkx")
    pl = pytest.importorskip("polars")
    nodes, edges = _key_shape_frames(shape)
    expected = graphistry.nodes(nodes, "id").edges(edges, "src", "dst").gfql(_EDGE_SCORE_CALL, engine="pandas")
    result = graphistry.nodes(pl.from_pandas(nodes), "id").edges(pl.from_pandas(edges), "src", "dst").gfql(
        _EDGE_SCORE_CALL, engine="polars"
    )

    assert is_polars_df(result._edges)
    assert result._edges["w"].to_list() == [0, 1, 2, 3]
    assert result._edges["score"].to_list() == pytest.approx(expected._edges["score"].tolist())


def test_edge_write_call_on_polars_categorical_keys_matches_string_keys():
    pytest.importorskip("networkx")
    pl = pytest.importorskip("polars")
    nodes, edges = _key_shape_frames("str")
    expected = graphistry.nodes(nodes, "id").edges(edges, "src", "dst").gfql(_EDGE_SCORE_CALL, engine="pandas")
    result = graphistry.nodes(pl.from_pandas(nodes).cast({"id": pl.Categorical}), "id").edges(
        pl.from_pandas(edges).cast({"src": pl.Categorical, "dst": pl.Categorical}), "src", "dst"
    ).gfql(_EDGE_SCORE_CALL, engine="polars")

    assert result._edges["w"].to_list() == [0, 1, 2, 3]
    assert result._edges["score"].to_list() == pytest.approx(expected._edges["score"].tolist())


@pytest.mark.parametrize("key_kind", ["enum", "date"])
def test_edge_write_call_on_polars_enum_and_date_keys_match_pandas(key_kind):
    pytest.importorskip("networkx")
    pl = pytest.importorskip("polars")
    nodes_pdf, edges_pdf = _key_shape_frames("datetime" if key_kind == "date" else "str")
    expected = graphistry.nodes(nodes_pdf, "id").edges(edges_pdf, "src", "dst").gfql(
        _EDGE_SCORE_CALL, engine="pandas"
    )
    nodes, edges = pl.from_pandas(nodes_pdf), pl.from_pandas(edges_pdf)
    expected_dtype = pl.Enum(list("abcd")) if key_kind == "enum" else pl.Date
    nodes = nodes.cast({"id": expected_dtype})
    edges = edges.cast({"src": expected_dtype, "dst": expected_dtype})

    result = graphistry.nodes(nodes, "id").edges(edges, "src", "dst").gfql(_EDGE_SCORE_CALL, engine="polars")

    assert is_polars_df(result._edges)
    assert result._edges.schema["src"] == expected_dtype
    assert result._edges.schema["dst"] == expected_dtype
    assert result._edges["w"].to_list() == [0, 1, 2, 3]
    assert result._edges["score"].to_list() == pytest.approx(expected._edges["score"].tolist())


def test_edge_write_call_on_polars_empty_enum_edges_preserves_dtype():
    pytest.importorskip("networkx")
    pl = pytest.importorskip("polars")
    letters = pl.Enum(list("abcd"))
    nodes = pl.DataFrame({"id": pl.Series("id", ["a", "b"], dtype=letters)})
    edges = pl.DataFrame(
        {
            "src": pl.Series("src", [], dtype=letters),
            "dst": pl.Series("dst", [], dtype=letters),
            "w": pl.Series("w", [], dtype=pl.Int64),
        }
    )

    result = graphistry.nodes(nodes, "id").edges(edges, "src", "dst").gfql(_EDGE_SCORE_CALL, engine="polars")

    assert is_polars_df(result._edges)
    assert result._edges.height == 0
    assert result._edges.schema["src"] == letters
    assert result._edges.schema["dst"] == letters


def test_edge_write_call_on_polars_lazy_frames_matches_pandas():
    pytest.importorskip("networkx")
    pl = pytest.importorskip("polars")
    nodes, edges = _key_shape_frames("str")
    expected = graphistry.nodes(nodes, "id").edges(edges, "src", "dst").gfql(_EDGE_SCORE_CALL, engine="pandas")
    lazy_edges = pl.from_pandas(edges).lazy()
    result = graphistry.nodes(pl.from_pandas(nodes).lazy(), "id").edges(lazy_edges, "src", "dst").gfql(
        _EDGE_SCORE_CALL, engine="polars"
    )

    assert isinstance(result._edges, pl.DataFrame)
    assert result._edges.columns == ["src", "dst", "w", "score"]
    assert result._edges["w"].to_list() == [0, 1, 2, 3]
    assert result._edges["score"].to_list() == pytest.approx(expected._edges["score"].tolist())
    assert lazy_edges.collect_schema().names() == ["src", "dst", "w"]


def _write_path_edges(path, rows) -> None:
    path.write_text("src,dst,payload\n" + "".join(f"{s},{d},{p}\n" for s, d, p in rows))


_PATH_ROWS = [(1, 2, 10), (2, 3, 20), (3, 4, 30)]
_CHANGED_ROWS = [(1, 3, 99), (2, 3, 20), (3, 4, 30)]


def _pandas_scored_rows(rows) -> List[Dict[str, float]]:
    edges = pd.DataFrame(rows, columns=["src", "dst", "payload"])
    nodes = pd.DataFrame({"id": [1, 2, 3, 4]})
    out = graphistry.nodes(nodes, "id").edges(edges, "src", "dst").gfql(_EDGE_SCORE_CALL, engine="pandas")
    return out._edges.to_dict("records")


def _assert_same_scored_edges(actual, expected) -> None:
    assert [{k: v for k, v in r.items() if k != "score"} for r in actual] == [
        {k: v for k, v in r.items() if k != "score"} for r in expected
    ]
    assert [r["score"] for r in actual] == pytest.approx([r["score"] for r in expected])


@pytest.mark.parametrize("lazy_nodes", [False, True])
def test_edge_write_call_scores_and_writes_back_one_read_of_lazy_edges(tmp_path, monkeypatch, lazy_nodes):
    nx = pytest.importorskip("networkx")
    pl = pytest.importorskip("polars")
    expected = _pandas_scored_rows(_PATH_ROWS)
    csv = tmp_path / "edges.csv"
    _write_path_edges(csv, _PATH_ROWS)
    real_scores = nx.edge_betweenness_centrality

    def score_then_change_source(*args, **kwargs):
        scores = real_scores(*args, **kwargs)
        _write_path_edges(csv, _CHANGED_ROWS)
        return scores

    monkeypatch.setattr(nx, "edge_betweenness_centrality", score_then_change_source)
    nodes = pl.DataFrame({"id": [1, 2, 3, 4]})
    lazy_edges = pl.scan_csv(csv)
    g = graphistry.nodes(nodes.lazy() if lazy_nodes else nodes, "id").edges(lazy_edges, "src", "dst")
    result = g.gfql(_EDGE_SCORE_CALL, engine="polars")

    _assert_same_scored_edges(result._edges.to_dicts(), expected)
    assert isinstance(g._edges, pl.LazyFrame)


def test_edge_write_call_on_stable_lazy_edges_matches_eager_and_rereads_on_next_call(tmp_path):
    pytest.importorskip("networkx")
    pl = pytest.importorskip("polars")
    csv = tmp_path / "edges.csv"
    _write_path_edges(csv, _PATH_ROWS)
    g = graphistry.nodes(pl.DataFrame({"id": [1, 2, 3, 4]}), "id").edges(pl.scan_csv(csv), "src", "dst")

    first = g.gfql(_EDGE_SCORE_CALL, engine="polars")
    _write_path_edges(csv, _CHANGED_ROWS)
    second = g.gfql(_EDGE_SCORE_CALL, engine="polars")

    _assert_same_scored_edges(first._edges.to_dicts(), _pandas_scored_rows(_PATH_ROWS))
    _assert_same_scored_edges(second._edges.to_dicts(), _pandas_scored_rows(_CHANGED_ROWS))


@pytest.mark.parametrize(
    "rows",
    [
        # Collision: both fractional sources truncate to node 1.
        pd.DataFrame({"source": [1.1, 1.9], "destination": [2, 2], "score": [0.25, 0.75]}),
        # Single false match: 1.5 truncates onto edge 1 -> 2.
        pd.DataFrame({"source": [1.5], "destination": [2], "score": [0.5]}),
        # Destination-side mismatch.
        pd.DataFrame({"source": [1], "destination": [2.5], "score": [0.5]}),
    ],
)
def test_merge_edge_property_rows_rejects_incompatible_endpoint_keys(rows):
    pl = pytest.importorskip("polars")
    graph = graphistry.nodes(pl.DataFrame({"id": [1, 2]}), "id").edges(pl.DataFrame({"s": [1], "d": [2]}), "s", "d")
    with pytest.raises(pl.exceptions.SchemaError):
        merge_edge_property_rows(graph, rows, source_value_col="score", output_value_col="score")


def test_edge_write_call_on_polars_rejects_fractional_procedure_keys():
    pytest.importorskip("networkx")
    pl = pytest.importorskip("polars")
    graph = graphistry.nodes(pl.DataFrame({"id": [1, 2]}), "id").edges(pl.DataFrame({"s": [1], "d": [2]}), "s", "d")
    rows = pd.DataFrame({"source": [1.1, 1.9], "destination": [2, 2], "score": [0.25, 0.75]})
    with patch(
        "graphistry.compute.gfql.cypher.procedures.networkx.networkx_edge_rows",
        return_value=rows,
    ), pytest.raises(pl.exceptions.SchemaError):
        graph.gfql(_EDGE_SCORE_CALL, engine="polars")


@pytest.mark.parametrize("engine", ["pandas", "polars", "cudf"])
def test_edge_write_call_keeps_one_row_per_parallel_edge_on_engine(engine):
    pytest.importorskip("networkx")
    nodes, edges = _key_shape_frames("parallel_edges")
    if engine == "polars":
        pl = pytest.importorskip("polars")
        nodes, edges = pl.from_pandas(nodes), pl.from_pandas(edges)
    elif engine == "cudf":
        skip_unless_cudf()
        import cudf

        nodes, edges = cudf.from_pandas(nodes), cudf.from_pandas(edges)

    result = graphistry.nodes(nodes, "id").edges(edges, "src", "dst").gfql(_EDGE_SCORE_CALL, engine=engine)

    rows = sorted(_records(result._edges, engine), key=lambda row: row["w"])
    assert [row["w"] for row in rows] == [0, 1, 2, 3]
    assert rows[0]["score"] == rows[1]["score"]


def _date_edges(left_dtype):
    pl = pytest.importorskip("polars")
    edges = pl.DataFrame(
        {
            "src": pl.Series("src", [datetime.date(2026, 1, 1)], dtype=left_dtype),
            "dst": pl.Series("dst", [datetime.date(2026, 1, 2)], dtype=left_dtype),
        }
    )
    return graphistry.nodes(pl.DataFrame({"id": [1, 2]}), "id").edges(edges, "src", "dst")


@pytest.mark.parametrize(
    ("timestamps", "aligns"),
    [
        ((datetime.datetime(2026, 1, 1), datetime.datetime(2026, 1, 2)), True),
        ((datetime.datetime(2026, 1, 1, 12), datetime.datetime(2026, 1, 2)), False),
    ],
)
def test_merge_edge_property_rows_aligns_only_midnight_datetime_to_date(timestamps, aligns):
    pl = pytest.importorskip("polars")
    graph = _date_edges(pl.Date)
    rows = pd.DataFrame(
        {"source": [timestamps[0]], "destination": [timestamps[1]], "score": [0.5]}
    )

    if aligns:
        result = merge_edge_property_rows(graph, rows, source_value_col="score", output_value_col="score")
        assert result._edges["score"].to_list() == [0.5]
    else:
        with pytest.raises(pl.exceptions.SchemaError):
            merge_edge_property_rows(graph, rows, source_value_col="score", output_value_col="score")


def test_merge_edge_property_rows_rejects_out_of_range_date_source_for_datetime_edges():
    # Reviewer case: the Date -> Datetime(ns) cast of 2500-01-01 overflow-wraps
    # to the 1915 edge timestamp on Polars 1.29/1.30, wrongly attaching the score.
    pl = pytest.importorskip("polars")
    edges = pl.DataFrame({"s": [-1721518473709551616], "d": [2]}).cast({"s": pl.Datetime("ns")})
    graph = graphistry.nodes(pl.DataFrame({"id": [1, 2]}), "id").edges(edges, "s", "d")
    rows = pd.DataFrame({"source": [datetime.date(2500, 1, 1)], "destination": [2], "score": [0.75]})

    with pytest.raises(pl.exceptions.SchemaError):
        merge_edge_property_rows(graph, rows, source_value_col="score", output_value_col="score")


@pytest.mark.parametrize("rows", [
    # Destination-side out-of-range Date against Datetime endpoints.
    pd.DataFrame({"source": [pd.Timestamp("2020-01-01")], "destination": [datetime.date(2500, 1, 1)], "score": [0.75]}),
    # In-range Date widening is rejected too: only Datetime -> Date is aligned.
    pd.DataFrame({"source": [datetime.date(2020, 1, 1)], "destination": [datetime.date(2020, 1, 2)], "score": [0.75]}),
])
def test_merge_edge_property_rows_rejects_date_keys_for_datetime_edges(rows):
    pl = pytest.importorskip("polars")
    edges = pl.DataFrame(
        {
            "s": pl.Series("s", [datetime.datetime(2020, 1, 1)], dtype=pl.Datetime("ns")),
            "d": pl.Series("d", [datetime.datetime(2020, 1, 2)], dtype=pl.Datetime("ns")),
        }
    )
    graph = graphistry.nodes(pl.DataFrame({"id": [1, 2]}), "id").edges(edges, "s", "d")

    with pytest.raises(pl.exceptions.SchemaError):
        merge_edge_property_rows(graph, rows, source_value_col="score", output_value_col="score")


def test_merge_edge_property_rows_aligns_categorical_to_enum():
    pl = pytest.importorskip("polars")
    letters = pl.Enum(list("abcd"))
    graph = graphistry.nodes(pl.DataFrame({"id": [1, 2]}), "id").edges(
        pl.DataFrame({"src": pl.Series(["a"], dtype=letters), "dst": pl.Series(["b"], dtype=letters)}),
        "src",
        "dst",
    )
    rows = pd.DataFrame(
        {
            "source": pd.Categorical(["a"]),
            "destination": pd.Categorical(["b"]),
            "score": [0.5],
        }
    )

    result = merge_edge_property_rows(graph, rows, source_value_col="score", output_value_col="score")

    assert result._edges["score"].to_list() == [0.5]


@pytest.mark.parametrize(
    ("sources", "destinations"),
    [
        (["z"], ["b"]),
        (["a"], ["z"]),
    ],
)
def test_merge_edge_property_rows_rejects_categorical_outside_enum(sources, destinations):
    pl = pytest.importorskip("polars")
    letters = pl.Enum(list("abcd"))
    graph = graphistry.nodes(pl.DataFrame({"id": [1, 2]}), "id").edges(
        pl.DataFrame({"src": pl.Series(["a"], dtype=letters), "dst": pl.Series(["b"], dtype=letters)}),
        "src",
        "dst",
    )
    rows = pd.DataFrame(
        {
            "source": pd.Categorical(sources),
            "destination": pd.Categorical(destinations),
            "score": [0.5],
        }
    )

    with pytest.raises(pl.exceptions.SchemaError):
        merge_edge_property_rows(graph, rows, source_value_col="score", output_value_col="score")


def test_merge_edge_property_rows_categorical_enum_preserves_nulls_unused_categories_and_parallel_order():
    pl = pytest.importorskip("polars")
    letters = pl.Enum(list("abcd"))
    edges = pl.DataFrame(
        {
            "eid": [2, 0, 1],
            "src": pl.Series(["b", "a", "a"], dtype=letters),
            "dst": pl.Series(["c", "b", "b"], dtype=letters),
        }
    )
    graph = graphistry.nodes(pl.DataFrame({"id": [1, 2, 3]}), "id").edges(edges, "src", "dst")
    rows = pd.DataFrame(
        {
            "source": pd.Categorical(["a", None, "b"], categories=list("abcz")),
            "destination": pd.Categorical(["b", "c", "c"], categories=list("abcz")),
            "score": [0.25, 0.99, 0.75],
        }
    )

    result = merge_edge_property_rows(graph, rows, source_value_col="score", output_value_col="score")

    assert result._edges.schema["src"] == letters
    assert result._edges.schema["dst"] == letters
    assert result._edges["eid"].to_list() == [2, 0, 1]
    assert result._edges["score"].to_list() == [0.75, 0.25, 0.25]


def test_merge_edge_property_rows_wide_matching_int_keys_preserves_columns_and_order():
    pl = pytest.importorskip("polars")
    extra_cols = {f"c{i}": [i + r for r in range(4)] for i in range(200)}
    edges = pl.DataFrame({"eid": [3, 1, 2, 0], "src": [1, 2, 3, 4], "dst": [2, 3, 4, 5], **extra_cols})
    graph = graphistry.edges(edges, "src", "dst")
    rows = pd.DataFrame({"source": [3, 1, 4], "destination": [4, 2, 5], "score": [0.3, 0.1, 0.4]})

    result = merge_edge_property_rows(graph, rows, source_value_col="score", output_value_col="score")

    assert result._edges.height == 4
    assert result._edges.width == 204
    assert result._edges["eid"].to_list() == [3, 1, 2, 0]
    assert result._edges["score"].to_list() == [0.1, None, 0.3, 0.4]
    assert result._edges["c199"].to_list() == [199, 200, 201, 202]


def test_left_join_property_rows_aligns_valid_and_rejects_unknown_categorical_enum():
    pl = pytest.importorskip("polars")
    letters = pl.Enum(list("abc"))
    base = pl.DataFrame({"id": pl.Series(["b", "a"], dtype=letters), "keep": [10, 20]})
    valid_rows = pd.DataFrame({"id": pd.Categorical(["a", "b"]), "score": [0.1, 0.2]})

    result = _left_join_property_rows(base, valid_rows, on="id")

    assert is_polars_df(result)
    assert result.schema["id"] == letters
    assert result["id"].to_list() == ["b", "a"]
    assert result["keep"].to_list() == [10, 20]
    assert result["score"].to_list() == [0.2, 0.1]

    invalid_rows = pd.DataFrame({"id": pd.Categorical(["z"]), "score": [0.9]})
    with pytest.raises(pl.exceptions.SchemaError):
        _left_join_property_rows(base, invalid_rows, on="id")


def test_edge_write_uses_one_snapshot_for_scoring_and_merge(monkeypatch):
    from types import SimpleNamespace

    from graphistry.compute.gfql.cypher.procedures import networkx as nx_proc

    original = pd.DataFrame({"src": [1], "dst": [3], "payload": [99]})
    snapshot = pd.DataFrame({"src": [1, 1], "dst": [2, 2], "payload": [10, 20]})
    graph = graphistry.edges(original, "src", "dst")
    reads = []

    def collect(edges):
        reads.append(edges)
        return snapshot

    def score(g, _call):
        assert g._edges is snapshot
        return pd.DataFrame({"source": [1], "destination": [2], "score": [0.25]})

    monkeypatch.setattr(nx_proc, "ensure_eager_df", collect, raising=False)
    monkeypatch.setattr(nx_proc, "networkx_edge_rows", score)
    call = SimpleNamespace(row_kind="edge", call_params={"out_col": "score"})
    result = nx_proc.execute_networkx_graph_call(graph, call)

    assert len(reads) == 1 and reads[0] is original
    assert graph._edges is original
    pd.testing.assert_frame_equal(result._edges, snapshot.assign(score=0.25))
