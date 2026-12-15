"""Native Polars Cypher WITH aggregation coverage for issue 2681."""
import time

import numpy as np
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
    pytest.param("polars-gpu", marks=pytest.mark.skipif(not POLARS_GPU_LANE, reason="requires the Polars-GPU test lane")),
]

ENGINES = [
    pytest.param("polars", marks=pytest.mark.skipif(pl is None, reason="polars is not installed")),
    pytest.param(
        "polars-gpu",
        marks=pytest.mark.skipif(not POLARS_GPU_LANE, reason="requires the Polars-GPU test lane"),
    ),
]


def _graph(engine):
    nodes = pd.DataFrame({
        "id": [1, 2, 3, 4],
        "cohort": ["A", "A", "B", None],
        "a-b": [1, 2, None, 4],
        "label__Person": [True, True, True, True],
    })
    edges = pd.DataFrame({
        "s": [1, 1, 2, 3],
        "d": [2, 3, 3, 4],
        "edge_type": ["FOLLOWS"] * 4,
        "src": [1, 1, 2, None],
        "w": [1.0, None, 3.0, 4.0],
    })
    if engine in {"polars", "polars-gpu"}:
        nodes = pl.from_pandas(nodes)
        edges = pl.from_pandas(edges)
    elif engine == "cudf":
        import cudf
        nodes = cudf.from_pandas(nodes)
        edges = cudf.from_pandas(edges)
    import graphistry
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


def _records(engine, query):
    result = _graph(engine).gfql(query, engine=engine, language="cypher")._nodes
    if engine in {"polars", "polars-gpu", "cudf"}:
        result = result.to_pandas()
    return result.to_dict("records")


def _normalized(rows, columns):
    return sorted(
        [
            tuple(None if pd.isna(row[column]) else row[column] for column in columns)
            for row in rows
        ],
        key=repr,
    )


def _assert_parity(engine, query, columns, expected):
    got = _normalized(_records(engine, query), columns)
    assert got == sorted(expected, key=repr)
    assert got == _normalized(_records("pandas", query), columns)
    if CUDF_LANE:
        assert got == _normalized(_records("cudf", query), columns)


@pytest.mark.parametrize("engine", ALL_ENGINES)
def test_issue_2681_exact_edge_count_top_k_runs_natively(engine):
    query = (
        "MATCH (a)-[e {edge_type: 'FOLLOWS'}]->(b) "
        "RETURN e.src AS actor_id, count(e) AS c ORDER BY c DESC LIMIT 10"
    )
    expected = [(1, 2), (2, 1), (None, 1)]
    _assert_parity(engine, query, ["actor_id", "c"], expected)


@pytest.mark.parametrize("engine", ENGINES)
def test_issue_2681_served_source_node_grouping_variant(engine):
    query = (
        "MATCH (a)-[e {edge_type: 'FOLLOWS'}]->(b) "
        "RETURN a.id AS actor_id, count(e) AS c ORDER BY c DESC LIMIT 10"
    )
    expected = [(1, 2), (2, 1), (3, 1)]
    _assert_parity(engine, query, ["actor_id", "c"], expected)


@pytest.mark.parametrize("engine", ALL_ENGINES)
def test_issue_2681_served_payload_subscript_grouping_variant(engine):
    query = (
        "MATCH (a)-[e {edge_type: 'FOLLOWS'}]->(b) "
        "RETURN e['w'] AS payload, count(e) AS c ORDER BY payload"
    )
    expected = [(1.0, 1), (3.0, 1), (4.0, 1), (None, 1)]
    _assert_parity(engine, query, ["payload", "c"], expected)


@pytest.mark.parametrize("engine", ENGINES)
def test_issue_2681_endpoint_column_access_fails_before_traversal(engine, monkeypatch):
    from graphistry.compute.gfql.lazy.engine.polars import chain as polars_chain

    nodes = pd.DataFrame({"id": [1, 2, 3]})
    edges = pd.DataFrame({"src": [1, 1, 2], "dst": [2, 3, 3], "edge_type": ["FOLLOWS"] * 3})
    if engine in {"polars", "polars-gpu"}:
        nodes = pl.from_pandas(nodes)
        edges = pl.from_pandas(edges)
    import graphistry
    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    traversal_calls = []

    def record_traversal(*args, **kwargs):
        traversal_calls.append((args, kwargs))
        raise AssertionError("endpoint-column access must fail before MATCH traversal")

    monkeypatch.setattr(polars_chain, "_chain_traversal_polars", record_traversal)
    query = (
        "MATCH (a)-[e {edge_type: 'FOLLOWS'}]->(b) "
        "RETURN e.src AS actor_id, count(e) AS c ORDER BY c DESC LIMIT 10"
    )
    with pytest.raises(NotImplementedError, match="endpoint column 'src'.*a.id"):
        graph.gfql(query, engine=engine, language="cypher")
    assert traversal_calls == []


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("input_lazy", [False, True], ids=["eager-input", "lazy-input"])
def test_issue_2681_ungrouped_relationship_count_declines_before_traversal(
    engine, input_lazy, monkeypatch
):
    query = "MATCH (a)-[e]->(b) RETURN count(e) AS c"
    message = "ungrouped relationship count"
    from graphistry.compute.gfql import lazy
    from graphistry.compute.gfql.lazy.engine.polars import chain as polars_chain

    traversal_calls = []

    def refuse_traversal(*args, **kwargs):
        traversal_calls.append((args, kwargs))
        raise AssertionError("unsupported aggregate must fail before MATCH traversal")

    def refuse_collect(frame):
        raise AssertionError("unsupported aggregate must fail before lazy collection")

    monkeypatch.setattr(polars_chain, "_chain_traversal_polars", refuse_traversal)
    monkeypatch.setattr(lazy, "collect_cpu", refuse_collect)
    graph = _graph(engine)
    if input_lazy:
        graph = graph.nodes(graph._nodes.lazy(), graph._node).edges(
            graph._edges.lazy(), graph._source, graph._destination
        )
    with pytest.raises(NotImplementedError, match=message):
        graph.gfql(query, engine=engine, language="cypher")
    assert traversal_calls == []


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("input_lazy", [False, True], ids=["eager-input", "lazy-input"])
def test_issue_2681_endpoint_subscript_aggregate_declines_before_traversal(
    engine, input_lazy, monkeypatch
):
    from graphistry.compute.gfql import lazy
    from graphistry.compute.gfql.lazy.engine.polars import chain as polars_chain

    traversal_calls = []

    def refuse_traversal(*args, **kwargs):
        traversal_calls.append((args, kwargs))
        raise AssertionError("unsupported aggregate must fail before MATCH traversal")

    def refuse_collect(frame):
        raise AssertionError("unsupported aggregate must fail before lazy collection")

    monkeypatch.setattr(polars_chain, "_chain_traversal_polars", refuse_traversal)
    monkeypatch.setattr(lazy, "collect_cpu", refuse_collect)
    nodes = pd.DataFrame({"id": [1, 2, 3]})
    edges = pd.DataFrame({
        "src": [1, 1, 2], "dst": [2, 3, 3], "edge_type": ["FOLLOWS"] * 3,
    })
    if engine in {"polars", "polars-gpu"}:
        nodes = pl.from_pandas(nodes)
        edges = pl.from_pandas(edges)
    import graphistry
    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    if input_lazy:
        graph = graph.nodes(graph._nodes.lazy(), graph._node).edges(
            graph._edges.lazy(), graph._source, graph._destination
        )
    query = "MATCH (a)-[e]->(b) RETURN e['src'] AS actor_id, count(e) AS c"
    with pytest.raises(NotImplementedError, match="endpoint column 'src'"):
        graph.gfql(query, engine=engine, language="cypher")
    assert traversal_calls == []


@pytest.mark.parametrize("engine", ENGINES)
def test_issue_2681_multikey_cross_cohort_group_by(engine):
    query = (
        "MATCH (a)-[e {edge_type: 'FOLLOWS'}]->(b) "
        "RETURN e.src AS actor_id, b.cohort AS cohort, count(e) AS c "
        "ORDER BY actor_id, cohort"
    )
    expected = [(1, "A", 1), (1, "B", 1), (2, "B", 1), (None, None, 1)]
    _assert_parity(engine, query, ["actor_id", "cohort", "c"], expected)


@pytest.mark.parametrize("engine", ENGINES)
def test_issue_2681_with_chaining_after_edge_count(engine):
    query = (
        "MATCH (a)-[e {edge_type: 'FOLLOWS'}]->(b) "
        "WITH e.src AS actor_id, count(e) AS c "
        "WITH actor_id, c "
        "RETURN actor_id, c ORDER BY actor_id"
    )
    expected = [(1, 2), (2, 1), (None, 1)]
    _assert_parity(engine, query, ["actor_id", "c"], expected)


@pytest.mark.parametrize("engine", ENGINES)
def test_issue_2681_empty_match_returns_no_groups(engine):
    query = (
        "MATCH (a)-[e {edge_type: 'MISSING'}]->(b) "
        "RETURN e.src AS actor_id, count(e) AS c"
    )
    assert _records(engine, query) == []
    assert _records("pandas", query) == []
    if CUDF_LANE:
        assert _records("cudf", query) == []


@pytest.mark.parametrize("engine", ENGINES)
def test_issue_2681_unsupported_post_match_row_op_fails_before_traversal(engine, monkeypatch):
    from graphistry.compute.ast import e, join_apply, n
    from graphistry.compute.gfql.lazy.engine.polars import chain as polars_chain

    traversal_calls = []

    def record_traversal(*args, **kwargs):
        traversal_calls.append((args, kwargs))
        raise AssertionError("MATCH traversal must not run for an unsupported row op")

    monkeypatch.setattr(polars_chain, "_chain_traversal_polars", record_traversal)
    graph = _graph(engine)
    operations = [
        n(name="a"),
        e(name="r"),
        n(name="b"),
        join_apply(
            binding_ops=[{"type": "Node", "filter_dict": {}, "name": "a"}],
            join_aliases=["a"],
        ),
    ]
    with pytest.raises(NotImplementedError, match="join_apply"):
        graph.gfql(operations, engine=engine)
    assert traversal_calls == []


@pytest.mark.parametrize("engine", ENGINES)
def test_issue_2681_real_cypher_unsupported_with_expression_fails_before_lazy_collect(engine, monkeypatch):
    from graphistry.compute.gfql import lazy

    graph = _graph(engine)
    graph = graph.nodes(graph._nodes.lazy(), graph._node).edges(
        graph._edges.lazy(), graph._source, graph._destination
    )
    collect_calls = []

    def refuse_collect(frame):
        collect_calls.append(frame)
        raise AssertionError("unsupported WITH must fail before lazy input collection")

    monkeypatch.setattr(lazy, "collect_cpu", refuse_collect)
    query = "MATCH (a)-[e]->(b) WITH a.id[0] AS unsupported RETURN unsupported"
    with pytest.raises(NotImplementedError, match="WITH expression"):
        graph.gfql(query, engine=engine, language="cypher")
    assert collect_calls == []


@pytest.mark.parametrize("engine", ENGINES)
def test_issue_2681_non_native_suffix_call_fails_before_lazy_collect(engine, monkeypatch):
    from graphistry.compute.ast import e, join_apply, n, rows
    from graphistry.compute.gfql import lazy

    graph = _graph(engine)
    graph = graph.nodes(graph._nodes.lazy(), graph._node).edges(
        graph._edges.lazy(), graph._source, graph._destination
    )
    collect_calls = []

    def refuse_collect(frame):
        collect_calls.append(frame)
        raise AssertionError("unsupported suffix must fail before lazy input collection")

    monkeypatch.setattr(lazy, "collect_cpu", refuse_collect)
    with pytest.raises(NotImplementedError, match="join_apply"):
        graph.gfql(
            [n(name="a"), e(name="r"), n(name="b"), rows(binding_ops=[]), join_apply(
                binding_ops=[{"type": "Node", "filter_dict": {}, "name": "a"}],
                join_aliases=["a"],
            )],
            engine=engine,
        )
    assert collect_calls == []


@pytest.mark.parametrize("engine", ALL_ENGINES)
def test_issue_2681_optional_match_count_ignores_unmatched_edges(engine):
    graph = _graph(engine)
    queries = [
        (
            "MATCH (a) OPTIONAL MATCH (a)-[e]->(b) "
            "RETURN a.id AS k, count(e) AS c",
            [(1, 2), (2, 1), (3, 1), (4, 0)],
        ),
        (
            "MATCH (a) OPTIONAL MATCH (a)-[e]->(b) "
            "RETURN a.id AS k, count(e) AS c",
            [(1, 0), (2, 0), (3, 0), (4, 0)],
        ),
    ]
    empty_edges = graph._edges.head(0) if engine in {"polars", "polars-gpu"} else graph._edges.iloc[:0]
    graphs = [graph, graph.edges(empty_edges, graph._source, graph._destination)]
    for current_graph, (query, expected) in zip(graphs, queries):
        result = current_graph.gfql(query, engine=engine, language="cypher")._nodes
        if engine in {"polars", "polars-gpu", "cudf"}:
            result = result.to_pandas()
        assert _normalized(result.to_dict("records"), ["k", "c"]) == sorted(expected, key=repr)


@pytest.mark.parametrize("engine", ALL_ENGINES)
def test_issue_2681_unbound_optional_match_declines_with_structured_error(engine):
    from graphistry.compute.exceptions import GFQLValidationError

    graph = _graph(engine)
    query = "OPTIONAL MATCH (a)-[e]->(b) RETURN a.id, count(e)"
    with pytest.raises(GFQLValidationError):
        graph.gfql(query, engine=engine, language="cypher")


@pytest.mark.parametrize("engine", ALL_ENGINES)
def test_issue_2681_with_post_aggregate_where_filter(engine):
    query = (
        "MATCH (a)-[e]->(b) WITH e.src AS k, count(e) AS c "
        "WHERE c > 1 RETURN k, c"
    )
    _assert_parity(engine, query, ["k", "c"], [(1, 2)])


@pytest.mark.parametrize("engine", ALL_ENGINES)
def test_issue_2681_multiple_edge_aliases_count_each_path_edge(engine):
    query = (
        "MATCH (a)-[e1]->(b)-[e2]->(c) "
        "RETURN a.id AS k, count(e1) AS c1, count(e2) AS c2"
    )
    _assert_parity(engine, query, ["k", "c1", "c2"], [(1, 2, 2), (2, 1, 1)])


@pytest.mark.parametrize("engine", ALL_ENGINES)
def test_issue_2681_with_edge_property_aggregates_and_distinct_count(engine):
    query = (
        "MATCH (a)-[e]->(b) "
        "WITH e.src AS k, count(e) AS c, count(DISTINCT e) AS d, "
        "sum(e.w) AS total, avg(e.w) AS mean, min(e.w) AS lo, max(e.w) AS hi "
        "RETURN k, c, d, total, mean, lo, hi ORDER BY k"
    )
    expected = [
        (1, 2, 2, 1.0, 1.0, 1.0, 1.0),
        (2, 1, 1, 3.0, 3.0, 3.0, 3.0),
        (None, 1, 1, 4.0, 4.0, 4.0, 4.0),
    ]
    _assert_parity(engine, query, ["k", "c", "d", "total", "mean", "lo", "hi"], expected)


@pytest.mark.parametrize("engine", ALL_ENGINES)
def test_issue_2681_undirected_edge_count_matches_pandas(engine):
    query = "MATCH (a)-[e]-(b) RETURN a.id AS k, count(e) AS c"
    _assert_parity(engine, query, ["k", "c"], [(1, 2), (2, 2), (3, 3), (4, 1)])


@pytest.mark.parametrize("engine", ALL_ENGINES)
def test_issue_2681_variable_length_edge_count_declines_cleanly(engine):
    from graphistry.compute.exceptions import GFQLValidationError

    graph = _graph(engine)
    query = "MATCH (a)-[e*1..2]->(b) RETURN a.id, count(e)"
    with pytest.raises((GFQLValidationError, NotImplementedError)):
        graph.gfql(query, engine=engine, language="cypher")


@pytest.mark.parametrize("engine", ENGINES)
def test_issue_2681_pure_rows_call_chain_rejects_unsupported_suffix_before_collect(engine, monkeypatch):
    from graphistry.compute.ast import join_apply, rows
    from graphistry.compute.gfql import lazy

    graph = _graph(engine)
    graph = graph.nodes(graph._nodes.lazy(), graph._node).edges(
        graph._edges.lazy(), graph._source, graph._destination
    )
    collect_calls = []

    def refuse_collect(frame):
        collect_calls.append(frame)
        raise AssertionError("unsupported pure rows suffix must fail before collection")

    monkeypatch.setattr(lazy, "collect_cpu", refuse_collect)
    with pytest.raises(NotImplementedError, match="join_apply"):
        graph.gfql(
            [rows(binding_ops=[{"type": "Node", "filter_dict": {}, "name": "a"}]),
             join_apply(binding_ops=[{"type": "Node", "filter_dict": {}, "name": "a"}],
                        join_aliases=["a"])],
            engine=engine,
        )
    assert collect_calls == []


POST_TRAVERSAL_CALLS = [
    pytest.param("materialize_nodes", {}, id="materialize_nodes"),
    pytest.param("prune_self_edges", {}, id="prune_self_edges"),
    pytest.param("drop_nodes", {"nodes": [4]}, id="drop_nodes"),
    pytest.param("get_topological_levels", {}, id="get_topological_levels"),
    pytest.param("filter_edges_by_dict", {"filter_dict": {"edge_type": "FOLLOWS"}}, id="filter_edges_by_dict"),
    pytest.param("hop", {"hops": 1}, id="hop"),
    pytest.param("encode_point_color", {"column": "cohort"}, id="encode_point_color"),
    pytest.param("name", {"name": "after traversal"}, id="name"),
    pytest.param("get_degrees", {}, id="get_degrees"),
]


def _frame_rows(frame, *, drop_index=False):
    if frame is None:
        return None
    if isinstance(frame, pl.LazyFrame):
        frame = frame.collect()
    if isinstance(frame, pl.DataFrame):
        frame = frame.to_pandas()
    if drop_index and "index" in frame.columns:
        frame = frame.drop(columns="index")
    return _normalized(frame.to_dict("records"), sorted(frame.columns))


@pytest.mark.parametrize("engine", ["polars"])
@pytest.mark.parametrize("input_lazy", [False, True], ids=["eager-input", "lazy-input"])
@pytest.mark.parametrize(("function", "params"), POST_TRAVERSAL_CALLS)
@pytest.mark.skipif(pl is None, reason="requires polars")
def test_issue_2681_post_traversal_non_row_calls_match_pandas(
    engine, input_lazy, function, params, request
):
    from graphistry.compute.ast import ASTCall, e_forward, n

    operations = [
        n(name="a"),
        e_forward(name="r"),
        n(name="b"),
        ASTCall(function, params),
    ]
    pandas_result = _graph("pandas").gfql(operations, engine="pandas")
    graph = _graph(engine)
    if input_lazy:
        graph = graph.nodes(graph._nodes.lazy(), graph._node).edges(
            graph._edges.lazy(), graph._source, graph._destination
        )
    result = graph.gfql(operations, engine=engine)

    assert _frame_rows(result._nodes, drop_index=True) == _frame_rows(
        pandas_result._nodes, drop_index=True
    )
    assert _frame_rows(result._edges, drop_index=True) == _frame_rows(
        pandas_result._edges, drop_index=True
    )
    if engine == "polars-gpu" and function in {
        "prune_self_edges", "drop_nodes", "filter_edges_by_dict", "hop",
    }:
        request.applymarker(pytest.mark.xfail(reason="#2691 stray index column", strict=True))
        assert list(result._nodes.columns) == list(pandas_result._nodes.columns)
        assert list(result._edges.columns) == list(pandas_result._edges.columns)


def test_issue_2681_post_match_preflight_sweeps_every_safelisted_call():
    from graphistry.compute.ast import ASTCall, e_forward, n
    from graphistry.compute.chain import _get_boundary_calls
    from graphistry.compute.gfql.call.validation import SAFELIST_V1
    from graphistry.compute.gfql.lazy.engine.polars.chain import (
        _POLARS_NATIVE_ROW_OPS,
        _validate_polars_post_match_calls,
    )
    from graphistry.compute.gfql.row.pipeline import is_row_pipeline_call

    for function in SAFELIST_V1:
        params = {"items": []} if function == "with_" else {}
        operations = [n(), e_forward(), n(), ASTCall(function, params)]
        _, _, suffix = _get_boundary_calls(operations)
        should_decline = (
            is_row_pipeline_call(function)
            and function not in _POLARS_NATIVE_ROW_OPS
        )
        if should_decline:
            with pytest.raises(NotImplementedError, match=function):
                _validate_polars_post_match_calls(suffix, set(), set())
        else:
            _validate_polars_post_match_calls(suffix, set(), set())


@pytest.mark.parametrize(("function", "params"), POST_TRAVERSAL_CALLS)
def test_issue_2681_preflight_allows_non_row_post_match_calls(function, params):
    from graphistry.compute.ast import ASTCall
    from graphistry.compute.gfql.lazy.engine.polars.chain import (
        _validate_polars_post_match_calls,
    )

    _validate_polars_post_match_calls([ASTCall(function, params)], set(), set())


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.skipif(pl is None, reason="requires polars")
def test_issue_2681_native_topk_edge_count_ratio(engine):
    """Pin native Cypher overhead on the #2681 top-k shape.

    Measured on Polars 1.44.2: pandas 46x and Polars 7.9x versus a handwritten
    same-process group/count/sort. The thresholds leave timing headroom while still
    catching a per-row interpreter; applies to the supported Polars range >=1.29,<2.0.
    """
    import graphistry

    n_nodes, n_edges = 200_000, 1_000_000
    rng = np.random.default_rng(2682)
    edges = pd.DataFrame({
        "s": rng.integers(0, n_nodes, n_edges),
        "d": rng.integers(0, n_nodes, n_edges),
        "edge_type": "FOLLOWS",
    })
    nodes = pd.DataFrame({"id": np.arange(n_nodes)})
    query = (
        "MATCH (a)-[e {edge_type: 'FOLLOWS'}]->(b) "
        "RETURN a.id AS actor_id, count(e) AS c "
        "ORDER BY c DESC, actor_id ASC LIMIT 10"
    )

    if engine == "polars":
        graph_frames_nodes = pl.from_pandas(nodes)
        graph_frames_edges = pl.from_pandas(edges)
    else:
        graph_frames_nodes, graph_frames_edges = nodes, edges
    graph = graphistry.nodes(graph_frames_nodes, "id").edges(
        graph_frames_edges, "s", "d"
    )

    def baseline():
        if engine == "polars":
            counts = graph._edges.filter(pl.col("edge_type") == "FOLLOWS").group_by("s").len(name="c")
            return counts.sort(["c", "s"], descending=[True, False]).head(10)
        counts = graph._edges.loc[graph._edges["edge_type"] == "FOLLOWS", ["s"]].value_counts().reset_index(name="c")
        return counts.sort_values(["c", "s"], ascending=[False, True]).head(10)

    def run_query():
        graph.gfql(query, engine=engine, language="cypher")

    run_query()
    baseline()
    native_s = min(_timed(run_query) for _ in range(3))
    baseline_s = min(_timed(baseline) for _ in range(3))
    ratio = native_s / baseline_s
    maximum = 200.0 if engine == "pandas" else 20.0
    print(f"[native-topk-pin] {engine}: {native_s:.3f}s / {baseline_s:.3f}s = {ratio:.1f}x")
    assert ratio < maximum


def _timed(function):
    start = time.perf_counter()
    function()
    return time.perf_counter() - start


@pytest.mark.parametrize(
    ("query", "columns"),
    [
        ("MATCH (a)-[e]->(b) RETURN count(a['a-b']) AS value", ["value"]),
        ("MATCH (a)-[e]->(b) WITH a, count(*) AS n "
         "RETURN a.id AS id, n ORDER BY id", ["id", "n"]),
        ("MATCH (n) RETURN labels(n) AS labels", ["labels"]),
        ("MATCH (n) RETURN labels(n) AS labels, count(*) AS count", ["labels", "count"]),
    ],
)
@pytest.mark.skipif(pl is None, reason="requires polars")
def test_issue_2681_preflight_defers_frame_contextual_projection_forms(query, columns):
    expected = _normalized(_records("pandas", query), columns)
    actual = _normalized(_records("polars", query), columns)
    assert actual == expected


@pytest.mark.skipif(pl is None, reason="requires polars")
def test_issue_2681_preflight_defers_collected_entity_identity_membership():
    nodes = pd.DataFrame({
        "id": ["c1", "c2", "a", "b", "z"],
        "name": ["c1", "c2", "same", "other", "same"],
        "label__Country": [True, True, False, False, False],
        "label__City": [False, False, True, True, True],
    })
    edges = pd.DataFrame(
        [("c1", "a", "HAS_CITY"), ("c1", "a", "CAND"),
         ("c1", "z", "CAND"), ("c2", "b", "CAND")],
        columns=["s", "d", "type"],
    )
    query = (
        "MATCH (country:Country)-[:HAS_CITY]->(city:City) "
        "WITH country, collect(city) AS cities "
        "MATCH (country)-[:CAND]->(candidate:City) "
        "WHERE candidate IN cities "
        "RETURN country.id AS countryId, candidate.id AS cityId"
    )
    import graphistry
    pandas_graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    import polars as pl
    polars_graph = graphistry.nodes(pl.from_pandas(nodes), "id").edges(
        pl.from_pandas(edges), "s", "d"
    )
    expected = _normalized(
        pandas_graph.gfql(query, engine="pandas", language="cypher")._nodes.to_dict("records"),
        ["countryId", "cityId"],
    )
    actual_frame = polars_graph.gfql(query, engine="polars", language="cypher")._nodes
    actual = _normalized(actual_frame.to_dicts(), ["countryId", "cityId"])
    assert actual == expected
