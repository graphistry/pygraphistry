"""Differential parity: native polars cypher row pipeline == pandas (the oracle). Phase 2:
boundary-call dispatch (chain_polars splits traversal from trailing call() ops), native frame
ops (rows/limit/skip/distinct/drop_cols), host-bridged projection. Supported queries return an
identical polars-typed table; not-yet-ported ops raise NotImplementedError, never silently
diverge. See plans/gfql-polars-engine."""
from graphistry.tests.gpu_lanes import POLARS_GPU_LANE
from graphistry.tests.gpu_lanes import CUDF_LANE
import os

import pandas as pd
import pytest

import graphistry
from graphistry.compute.gfql.lazy.engine.polars import row_pipeline as native_row_pipeline
from graphistry.compute.exceptions import GFQLCallExecutionError, GFQLUnsupportedError, GFQLValidationError

pl = pytest.importorskip("polars")


NODES = pd.DataFrame({
    "id": [0, 1, 2, 3, 4, 5],
    "val": [10, 20, 30, 40, 50, 60],
    "kind": ["a", "b", "a", "b", "a", "c"],
    "name": ["alice", "bob", "carol", "dave", "erin", "frank"],
})
EDGES = pd.DataFrame({
    "s": [0, 1, 2, 3, 4, 0, 2],
    "d": [1, 2, 3, 4, 5, 2, 4],
    "w": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
})
BASE = graphistry.nodes(NODES, "id").edges(EDGES, "s", "d")


def _to_pandas(df):
    if df is not None and "polars" in type(df).__module__:
        return df.to_pandas()
    return df


def _assert_parity(query, *, order_sensitive=True):
    """Polars result table equals the pandas oracle (and is polars-typed)."""
    rpd = BASE.gfql(query, engine="pandas")._nodes
    rpl = BASE.gfql(query, engine="polars")._nodes
    assert "polars" in type(rpl).__module__, f"expected polars frame for {query!r}"
    a = _to_pandas(rpd).reset_index(drop=True)
    b = _to_pandas(rpl).reset_index(drop=True)
    assert list(a.columns) == list(b.columns), f"columns differ for {query!r}: {list(a.columns)} vs {list(b.columns)}"
    assert len(a) == len(b), f"row count differs for {query!r}: {len(a)} vs {len(b)}"
    if order_sensitive:
        pd.testing.assert_frame_equal(a, b, check_dtype=False)
    else:
        a_sorted = a.sort_values(list(a.columns)).reset_index(drop=True)
        b_sorted = b.sort_values(list(b.columns)).reset_index(drop=True)
        pd.testing.assert_frame_equal(a_sorted, b_sorted, check_dtype=False)


@pytest.mark.parametrize(
    "query, expected",
    [
        ("MATCH (n) RETURN labels(n) AS value", ["['Foo']", "['Bar']"]),
        ("MATCH (n:Missing) RETURN labels(n) AS value", []),
        ("OPTIONAL MATCH (n:Missing) RETURN labels(n) AS value", [None]),
    ],
)
def test_native_polars_metadata_return_preserves_read_rows_and_caller(query, expected):
    nodes = pl.DataFrame({"id": [1, 2], "name": ["left", "right"],
                          "label__Foo": [True, False], "label__Bar": [False, True]})
    source = graphistry.nodes(nodes, "id")
    result = source.gfql(query, engine="polars")

    assert isinstance(result._nodes, pl.DataFrame)
    assert sorted(result._nodes.to_dicts(), key=lambda row: repr(row["value"])) == sorted(
        [{"value": value} for value in expected], key=lambda row: repr(row["value"])
    )
    assert source._nodes.equals(nodes)


@pytest.mark.parametrize("key", ["name", "m"])
def test_polars_constant_map_subscript_cannot_read_an_unrelated_outer_column(key):
    from graphistry.compute import rows, select

    nodes = pl.DataFrame({"id": [1], "m": [{"name": "inside", "m": "self"}], "name": ["outside"]})
    source = graphistry.nodes(nodes, "id")
    with pytest.raises(NotImplementedError):
        source.gfql([rows(), select([("value", f"m['{key}']")])], engine="polars")
    assert source._nodes.equals(nodes)


@pytest.mark.parametrize("argument", ["scalar", {"property": 1}])
def test_polars_labels_non_node_column_cannot_read_unrelated_label_flags(argument):
    from graphistry.compute import rows, select

    nodes = pl.DataFrame({"id": [1], "argument": [argument], "label__Foo": [True]})
    source = graphistry.nodes(nodes, "id")
    with pytest.raises(NotImplementedError):
        source.gfql([rows(), select([("value", "labels(argument)")])], engine="polars")
    assert source._nodes.equals(nodes)


def test_labels_rejects_relationship_binding_with_node_id_named_property(engine):
    from graphistry.compute import rows, select

    nodes = pd.DataFrame({"id": [1, 2]})
    edges = pd.DataFrame({"src": [1], "dst": [2], "edge_id": [7], "id": [1],
                          "type": ["R"], "r": [True], "label__Foo": [True]})
    source = graphistry.nodes(nodes, "id").edges(edges, "src", "dst", edge="edge_id")
    with pytest.raises((GFQLValidationError, NotImplementedError)):
        source.gfql([rows(table="edges", source="r"), select([("value", "labels(r)")])], engine=engine)
    pd.testing.assert_frame_equal(source._nodes, nodes)
    pd.testing.assert_frame_equal(source._edges, edges)


LABEL_QUERIES = [
    "MATCH (n) RETURN labels(n) AS labels",
    "MATCH (n) RETURN labels(n)",
    "MATCH (n) WITH labels(n) AS labels RETURN labels",
    "MATCH (n) WHERE size(labels(n)) > 0 RETURN labels(n) AS labels",
    "OPTIONAL MATCH (n:Missing) RETURN labels(n) AS labels",
]

LABEL_AGGREGATE_QUERIES = [
    "MATCH (n) RETURN DISTINCT labels(n) AS labels",
    "MATCH (n) RETURN collect(labels(n)) AS labels",
    "MATCH (n) RETURN labels(n) AS labels, count(*) AS count",
]


@pytest.fixture(params=["pandas", "cudf", "polars", "polars-gpu"])
def engine(request):
    if request.param == "cudf":
        pytest.importorskip("cudf")
        if not CUDF_LANE:
            pytest.skip("cudf tests need TEST_CUDF=1")
    elif request.param == "polars-gpu":
        pytest.importorskip("cudf_polars")
        if not POLARS_GPU_LANE:
            pytest.skip("requires actual polars-gpu")
    return request.param


def test_labels_in_list_comprehension_remains_plan_time_declined(engine):
    """The labels projection feature must not partially enable an unsupported TCK expression."""
    nodes = pd.DataFrame({
        "id": [0, 1, 2],
        "name": ["c", None, None],
        "label__A": [True, False, False],
        "label__B": [False, True, False],
        "label__C": [False, False, True],
    })
    edges = pd.DataFrame({"src": [0, 0], "dst": [1, 2]})
    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    query = "MATCH (n)-->(b) WHERE n.name IN [x IN labels(b) | toLower(x)] RETURN b"

    with pytest.raises((GFQLValidationError, NotImplementedError)):
        graph.gfql(query, engine=engine)


def _labels_frame(engine, kind):
    import polars as pl

    if kind == "zero_labels":
        pandas_frame = pd.DataFrame({"id": [1, 2, 3], "name": ["a", "b", "c"]})
    elif kind == "null_flag_cell":
        pandas_frame = pd.DataFrame({
            "id": [1, 2, 3], "name": ["a", "b", "c"],
            "label__Foo": pd.array([True, None, False], dtype="boolean"),
        })
    elif kind == "null_dtype":
        pandas_frame = pd.DataFrame({
            "id": [1, 2, 3], "name": ["a", "b", "c"],
            "label__Foo": pd.Series([None, None, None], dtype="object"),
        })
    else:
        pandas_frame = pd.DataFrame({
            "id": [1, 2, 3], "name": ["a", "b", "c"],
            "label__O'Brien": [True, False, True],
        })
    if engine == "cudf":
        import cudf

        return cudf.from_pandas(pandas_frame)
    if not engine.startswith("polars"):
        return pandas_frame
    polars_frame = pl.from_pandas(pandas_frame)
    if kind == "null_dtype":
        polars_frame = polars_frame.with_columns(
            pl.Series("label__Foo", [None, None, None], dtype=pl.Null)
        )
    return polars_frame


def _labels_interaction_graph(engine):
    nodes = pd.DataFrame({
        "id": [1, 2],
        "name": ["a", "b"],
        "flag": [True, False],
        "label__A": [True, False],
        "label__B": [False, True],
    })
    if engine == "cudf":
        import cudf

        nodes = cudf.from_pandas(nodes)
    elif engine in {"polars", "polars-gpu"}:
        nodes = pl.from_pandas(nodes)
    return graphistry.nodes(nodes, "id")


def _normalized_label_rows(nodes):
    frame = nodes.to_pandas() if hasattr(nodes, "to_pandas") else nodes
    frame = frame.reset_index(drop=True).copy()
    for column in frame.columns:
        frame[column] = frame[column].map(lambda value: repr(value) if not isinstance(value, str) else value)
    return frame.astype(str).sort_values(list(frame.columns)).reset_index(drop=True)


def test_labels_after_renamed_with_alias_keeps_shared_validation_contract(engine):
    # The current compiler does not carry entity-valued WITH aliases through RETURN.
    # Pandas/cuDF surface the unsupported row expression as a typed call error; native
    # Polars declines the row SELECT. Every engine must reject instead of inventing labels.
    query = "MATCH (n) WITH n AS alias RETURN labels(alias) AS labels"
    with pytest.raises((GFQLCallExecutionError, NotImplementedError)) as exc_info:
        _labels_interaction_graph(engine).gfql(query, engine=engine)
    if isinstance(exc_info.value, GFQLCallExecutionError):
        assert "labels(alias)" in str(exc_info.value)
    else:
        assert "row op 'select'" in str(exc_info.value)


def test_labels_does_not_treat_shadowed_node_alias_as_entity(engine):
    query = "MATCH (n) WITH n.flag AS n RETURN labels(n) AS labels"
    with pytest.raises((GFQLCallExecutionError, GFQLUnsupportedError, GFQLValidationError, NotImplementedError)):
        _labels_interaction_graph(engine).gfql(query, engine=engine)


def test_unwind_keeps_node_alias_for_labels_projection(engine):
    if engine == "polars-gpu":
        pytest.importorskip("cudf_polars")
    graph = _labels_interaction_graph(engine)
    query = "MATCH (n) UNWIND [1, 2] AS k RETURN n.id AS id, labels(n) AS labels, k ORDER BY id, k"
    expected = graph.gfql(query, engine="pandas")._nodes
    actual = graph.gfql(query, engine=engine)._nodes
    pd.testing.assert_frame_equal(_normalized_label_rows(actual), _normalized_label_rows(expected), check_dtype=False)


def test_cartesian_node_aliases_both_project_labels(engine):
    graph = _labels_interaction_graph(engine)
    query = "MATCH (a), (b) RETURN labels(a) AS a_labels, labels(b) AS b_labels"
    expected = graph.gfql(query, engine="pandas")._nodes
    try:
        actual = graph.gfql(query, engine=engine)._nodes
    except NotImplementedError:
        # Older cuDF-Polars cannot execute this Cartesian row plan; it must decline
        # explicitly rather than silently retrying on CPU.
        assert engine == "polars-gpu"
        return
    pd.testing.assert_frame_equal(_normalized_label_rows(actual), _normalized_label_rows(expected), check_dtype=False)


@pytest.mark.parametrize("kind", ["zero_labels", "null_flag_cell", "null_dtype", "quote_label"])
def test_labels_projection_matches_pandas_in_every_lowering_chokepoint(engine, kind):
    oracle = graphistry.nodes(_labels_frame("pandas", kind), "id")
    actual_graph = graphistry.nodes(_labels_frame(engine, kind), "id")

    def normalized(nodes):
        frame = nodes.to_pandas() if hasattr(nodes, "to_pandas") else nodes
        def scalar(value):
            if hasattr(value, "tolist"):
                value = value.tolist()
            if isinstance(value, (list, tuple)):
                return repr([scalar(item) for item in value])
            return value if isinstance(value, str) else repr(value)

        normalized = frame.copy()
        for column in normalized.columns:
            normalized[column] = normalized[column].map(scalar)
        return normalized.sort_values(list(normalized.columns)).reset_index(drop=True)

    for query in LABEL_QUERIES:
        expected = normalized(oracle.gfql(query, engine="pandas")._nodes)
        actual = normalized(actual_graph.gfql(query, engine=engine)._nodes)
        assert list(actual.columns) == list(expected.columns), query
        pd.testing.assert_frame_equal(actual, expected, check_dtype=False, check_index_type=False)

    for query in LABEL_AGGREGATE_QUERIES:
        expected = normalized(oracle.gfql(query, engine="pandas")._nodes)
        try:
            actual = normalized(actual_graph.gfql(query, engine=engine)._nodes)
        except GFQLUnsupportedError as error:
            assert engine == "polars-gpu", query
            assert "cannot execute this aggregation" in str(error), query
            continue
        assert list(actual.columns) == list(expected.columns), query
        pd.testing.assert_frame_equal(actual, expected, check_dtype=False, check_index_type=False)

    alias_query = "MATCH (a), (b) WHERE a.id = 1 AND b.id = 2 RETURN labels(a) AS a_labels, labels(b) AS b_labels"
    if engine == "polars-gpu" and kind == "null_dtype":
        # This Cartesian plan scans the Null-typed source column. cuDF Polars must
        # decline explicitly rather than silently retrying the query on CPU.
        with pytest.raises((NotImplementedError, pl.exceptions.ComputeError), match="Null column dtype"):
            actual_graph.gfql(alias_query, engine=engine)
        return
    if engine == "polars-gpu":
        # cuDF-Polars 25.02 cannot execute this Cartesian SELECT+RETURN plan. The
        # 26.02 engine serves it; both versions must retain parity-or-explicit-decline.
        try:
            actual = normalized(actual_graph.gfql(alias_query, engine=engine)._nodes)
        except NotImplementedError:
            return
        expected = normalized(oracle.gfql(alias_query, engine="pandas")._nodes)
        pd.testing.assert_frame_equal(actual, expected, check_dtype=False, check_index_type=False)
        return
    expected = normalized(oracle.gfql(alias_query, engine="pandas")._nodes)
    actual = normalized(actual_graph.gfql(alias_query, engine=engine)._nodes)
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False, check_index_type=False)


SUPPORTED = [
    # whole-entity RETURN (pure projection, no row-pipeline op)
    "MATCH (n) RETURN n",
    # limit / skip / skip+limit (frame ops)
    "MATCH (n) RETURN n LIMIT 3",
    "MATCH (n) RETURN n LIMIT 0",
    "MATCH (n) RETURN n LIMIT 100",
    "MATCH (n) RETURN n SKIP 2",
    "MATCH (n) RETURN n SKIP 4",
    "MATCH (n) RETURN n SKIP 100",
    "MATCH (n) RETURN n SKIP 1 LIMIT 2",
    "MATCH (n) RETURN n SKIP 2 LIMIT 3",
    # whole-row distinct
    "MATCH (n) RETURN DISTINCT n",
    # single-entity WHERE (folds into the node matcher, handled by PR1 traversal)
    "MATCH (n) WHERE n.val > 25 RETURN n",
    "MATCH (n) WHERE n.val >= 30 RETURN n",
    'MATCH (n) WHERE n.kind = "a" RETURN n',
    "MATCH (n) WHERE n.val < 30 RETURN n LIMIT 1",
    # relationship patterns into a row return
    "MATCH (n)-[e]->(m) RETURN m",
    "MATCH (a)-[e]->(b) WHERE a.val < 30 RETURN b",
    "MATCH (a)-[e]->(b) RETURN b LIMIT 2",
    "MATCH (a)-[e]->(b) RETURN DISTINCT b",
    # whole-entity RETURN flattens to a.* columns (#1650 structured returns)
    "MATCH (n) RETURN n",
]

# Row ops lowered to NATIVE polars (no pandas): select/with_/return_ projection (property/
# arith/comparison/boolean/literal), order_by, group_by (count/sum/avg/min/max), unwind.
NATIVE_LOWERED = [
    "MATCH (n)-[e]->(m) RETURN n, m",
    "MATCH (n) RETURN n.val",
    "MATCH (n) RETURN n.val AS v, n.kind",
    "MATCH (n) RETURN n.val, n.name",
    "MATCH (n) RETURN n.val + 1 AS p",
    "MATCH (n) RETURN n.val * 2 AS d, n.kind",
    "MATCH (n) RETURN n.val - 5 AS m",
    "MATCH (n) RETURN n.val > 25 AS big",
    "MATCH (n) RETURN DISTINCT n.kind",
    "MATCH (n) RETURN n.val ORDER BY n.val DESC",
    "MATCH (n) RETURN n.val ORDER BY n.val",
    "MATCH (n) WHERE n.val > 15 RETURN n.val ORDER BY n.val DESC LIMIT 2",
    # OR / NOT WHERE doesn't fold into the matcher -> native where_rows filter
    "MATCH (n) WHERE n.val > 80 OR n.kind = 'alpha' RETURN n.val, n.kind",
    "MATCH (n) WHERE NOT n.kind = 'beta' RETURN n.kind",
    "MATCH (n) RETURN n.kind, count(n) AS c",
    "MATCH (n) RETURN count(n) AS c",
    # count(*) / keyless + literal projection (#1707: must NOT collapse to 1)
    "MATCH (n) RETURN count(*) AS c",
    "MATCH (n) WHERE n.val > 25 RETURN count(*) AS c",
    "MATCH (n) RETURN n.kind, count(*) AS c",
    "MATCH (n) RETURN n.kind, count(*) AS c ORDER BY c DESC",
    "MATCH (n) RETURN 1 AS one",
    "MATCH (n) RETURN n.kind, sum(n.val) AS s, avg(n.val) AS a",
    "MATCH (n) RETURN n.kind, min(n.val) AS mn, max(n.val) AS mx",
    "MATCH (n) RETURN n.kind, count(n) AS c ORDER BY c DESC",
    "MATCH (n) UNWIND [1, 2] AS x RETURN n.val, x",
    "MATCH (n) UNWIND [1, 2, 3] AS x RETURN x",
    # multi-entity property projection via native rows(binding_ops) (#1709)
    "MATCH (n)-[e]->(m) RETURN n.val, m.val",
    # whole-entity identity aggregation (#1709): count(DISTINCT n) lowers the agg arg to the
    # bare ``__gfql_node_id__`` identity sentinel, now resolved to the node-id column natively.
    "MATCH (n) RETURN count(DISTINCT n) AS c",
    "MATCH (n) WHERE n.val > 25 RETURN count(DISTINCT n) AS c",
    "MATCH (n) RETURN n.kind, count(DISTINCT n) AS c",
    "MATCH (n) RETURN n.kind, count(DISTINCT n) AS c ORDER BY c DESC",
    "MATCH (a)-[e]->(b) RETURN count(DISTINCT b) AS c",
    # property-arg distinct (already native; guard against regression)
    "MATCH (n) RETURN n.kind, count(DISTINCT n.val) AS c",
    "MATCH (n) RETURN collect(n) AS xs",
]

# NO-CHEATING (see plan.md): no native impl yet -> NotImplementedError, never a
# silent pandas bridge. Cross-entity same-path WHERE (DFSamePathExecutor) +
# multi-entity whole-row result rendering. Multi-entity property projections
# lowered via rows(binding_ops) are native.
DEFERRED = [
    "MATCH (n)-[e]->(m) WHERE n.val < m.val RETURN n, m",   # cross-entity WHERE
]


@pytest.mark.parametrize("query", SUPPORTED + NATIVE_LOWERED)
def test_polars_row_pipeline_parity(query):
    # ORDER BY queries are order-sensitive; the rest compare orderlessly.
    _assert_parity(query, order_sensitive="ORDER BY" in query)


@pytest.mark.parametrize("query", NATIVE_LOWERED)
def test_polars_row_pipeline_is_polars_typed(query):
    """Native row ops return polars-typed results (no pandas round-trip)."""
    assert "polars" in type(BASE.gfql(query, engine="polars")._nodes).__module__


@pytest.mark.parametrize("query", DEFERRED)
def test_polars_row_pipeline_deferred_raises(query):
    """Not-yet-native ops raise NotImplementedError (never silently bridge)."""
    with pytest.raises(NotImplementedError):
        BASE.gfql(query, engine="polars")


# Native polars UNWIND of a CARRIED list column (collect() output / carried binding), the row-
# pipeline analogue of the IC6 `WITH collect(...) AS xs UNWIND xs AS y` shape. These are literal-
# seeded (a MATCH-introduced alias before UNWIND-after-WITH is parser-gated for BOTH engines), so
# the graph is irrelevant; the collect() result is what the UNWIND explodes. Parity gate: pandas.
COLLECT_UNWIND = [
    "UNWIND [1, 2, 3] AS x WITH collect(x) AS xs UNWIND xs AS y RETURN y",
    "UNWIND [3, 1, 2, 1] AS x WITH collect(DISTINCT x) AS xs UNWIND xs AS y RETURN y",
    "UNWIND [5, 1, 9, 2] AS x WITH collect(x) AS xs UNWIND xs AS y RETURN y ORDER BY y DESC",
    "UNWIND [1, 2, 3, 4] AS x WITH x % 2 AS k, collect(x) AS xs UNWIND xs AS y RETURN k, y ORDER BY k, y",
    "UNWIND [1, 2, 3, 4] AS x WITH collect(x) AS xs UNWIND xs AS y RETURN count(y) AS c, sum(y) AS s",
    "UNWIND [1, 2, 3, 4] AS x WITH x % 2 AS k, collect(x) AS xs UNWIND xs AS y RETURN k, count(y) AS c ORDER BY k",
    # nested pipeline: collect -> unwind -> collect -> unwind
    "UNWIND [1, 1, 2, 2, 3] AS x WITH collect(DISTINCT x) AS xs UNWIND xs AS y "
    "WITH collect(y * 10) AS ys UNWIND ys AS z RETURN z ORDER BY z",
]


@pytest.mark.parametrize("query", COLLECT_UNWIND)
def test_polars_collect_unwind_parity(query):
    """collect() -> UNWIND (list-column explode) matches the pandas oracle exactly."""
    _assert_parity(query, order_sensitive="ORDER BY" in query)


@pytest.mark.parametrize("query", COLLECT_UNWIND)
def test_polars_collect_unwind_is_polars_typed(query):
    """collect() -> UNWIND stays native (polars-typed, no pandas round-trip)."""
    assert "polars" in type(BASE.gfql(query, engine="polars")._nodes).__module__


def test_polars_unwind_list_column_semantics_unit():
    """unwind_polars list-column branch == pandas oracle on empty/null/nested cells.

    These cells (empty list, null cell, null WITHIN a list) can't be produced through Cypher
    collect() — which strips nulls and yields ``[]`` for empty groups — so exercise them by
    building the list column directly and comparing the native explode to the pandas oracle
    (``RowPipelineMixin.unwind``)."""
    import pandas as _pd
    import polars as _pl
    from graphistry.compute.gfql.lazy.engine.polars.row_pipeline import unwind_polars
    from graphistry.compute.gfql.row.pipeline import RowPipelineMixin

    rows = {"k": [0, 1, 2, 3, 4], "xs": [[10, 20], [], [30, None, 40], None, [50]]}

    class _Oracle(RowPipelineMixin):
        def __init__(self, df):
            self._df = df

        def _gfql_get_active_table(self):
            return self._df

        def _gfql_row_table(self, df):
            return df

    oracle = _Oracle(_pd.DataFrame(rows)).unwind("xs", as_="v").reset_index(drop=True)

    g = graphistry.nodes(_pd.DataFrame({"id": [0]}), "id").bind()
    g._nodes = _pl.DataFrame(rows)
    native = unwind_polars(g, "xs", "v")
    assert "polars" in type(native._nodes).__module__
    got = native._nodes.to_pandas().reset_index(drop=True)

    # empty list + null cell drop out (0 rows); nulls WITHIN a list survive as real elements.
    assert list(got.columns) == list(oracle.columns)
    assert len(got) == len(oracle) == 6

    def _canon(df):
        # normalize NaN/None null representation (polars -> NaN, pandas oracle -> None) so the
        # comparison is null-representation agnostic; keep the surviving in-list null as a row.
        # Compare only the meaningful key/exploded columns (the retained ``xs`` list column
        # carries an in-list null whose NaN/None rendering differs harmlessly per engine).
        out = df.sort_values(["k", "v"], na_position="last").reset_index(drop=True)[["k", "v"]]
        out["v"] = [None if pd.isna(x) else int(x) for x in out["v"]]
        return out

    pd.testing.assert_frame_equal(_canon(got), _canon(oracle), check_dtype=False)


@pytest.mark.parametrize(
    "query, expected",
    [
        ("UNWIND [1, 2.5] AS x RETURN x AS v", [1, 2.5]),
        ("UNWIND [2.5, 1] AS x RETURN x AS v", [2.5, 1]),
        ("UNWIND [null, 1, 2.5] AS x RETURN x AS v", [None, 1, 2.5]),
        ("UNWIND [9007199254740992, 0.5] AS x RETURN x AS v", [9007199254740992, 0.5]),
        ("UNWIND [1, 2.5] AS x RETURN sum(x) AS v", [3.5]),
        ("UNWIND [1, 2.5] AS x WITH x WHERE x > 1 RETURN x AS v", [2.5]),
        ("MATCH (n) WHERE n.id < 2 UNWIND [1, 2.5] AS x RETURN n.id + x AS v ORDER BY v", [1, 2, 2.5, 3.5]),
    ],
)
def test_unwind_mixed_int_float_literals(engine, query, expected):
    """An integer first used to fix the column as Int64 and raise on the first float."""
    values = BASE.gfql(query, engine=engine)._nodes["v"]
    values = values.to_pandas() if engine == "cudf" else values
    assert [None if pd.isna(v) else v for v in values.to_list()] == expected


@pytest.mark.parametrize("items", [
    "0.5, 9007199254740993", "9007199254740993, 0.5",  # 2**53 + 1 has no exact Float64
    "2.5, true", "true, 1", "1, 'a'", "'a', 1", "true, 'a'",
])
def test_polars_unwind_declines_literals_no_dtype_holds(items):
    """Declined, not a constructor TypeError and not a changed value (``true`` as ``1.0``)."""
    with pytest.raises(NotImplementedError, match="unwind"):
        BASE.gfql(f"UNWIND [{items}] AS x RETURN x", engine="polars")


@pytest.mark.parametrize(
    "query, expected",
    [
        ("RETURN [1, 2] + [3, 4] AS v", [[1, 2, 3, 4]]),
        ("RETURN [1, 2] + [3] AS v", [[1, 2, 3]]),
        ("RETURN ['a'] + ['b'] AS v", [["a", "b"]]),
        ("RETURN [true] + [false] AS v", [[True, False]]),
        ("RETURN [1] + [2] + [3] AS v", [[1, 2, 3]]),
        ("MATCH (n) WHERE n.id < 2 RETURN [n.val] + [n.id] AS v", [[10, 0], [20, 1]]),
        ("MATCH (n) WHERE n.id < 2 RETURN size([n.val] + [3]) AS v", [2, 2]),
        # collect() types as Int64 and an integer literal as Int32
        ("UNWIND [1, 2] AS x WITH collect(x) AS xs RETURN xs + xs AS v", [[1, 2, 1, 2]]),
        ("UNWIND [1, 2] AS x WITH collect(x) AS xs RETURN xs + [3] AS v", [[1, 2, 3]]),
        ("UNWIND [1, 2] AS x WITH collect(x) AS xs RETURN xs + 3 AS v", [[1, 2, 3]]),
        ("UNWIND [1, 2] AS x WITH collect(x) AS xs RETURN 3 + xs AS v", [[3, 1, 2]]),
    ],
)
def test_list_plus_joins_and_never_adds_elementwise(engine, query, expected):
    if engine == "polars-gpu":
        pytest.importorskip("cudf_polars")
    values = BASE.gfql(query, engine=engine)._nodes["v"]
    values = values.to_arrow().to_pylist() if engine == "cudf" else values.to_list()
    assert [list(v) if hasattr(v, "__len__") else v for v in values] == expected


@pytest.mark.parametrize("expr", [
    "[1] + [2.5]", "[1] + 2.5", "[true] + [1]", "[1] + null",
    "[1, 2] - [1, 1]", "[1, 2] * [3, 4]", "2 * [1, 2]", "[1, 2] / 2", "[1, 2] % 2",
])
def test_polars_declines_other_list_arithmetic(expr):
    """Each of these used to return an elementwise result, such as ``[3.5]`` for ``[1] + [2.5]``."""
    with pytest.raises(NotImplementedError, match="select"):
        BASE.gfql(f"RETURN {expr} AS v", engine="polars")


def test_polars_unwind_declines_non_list_and_collisions():
    """Non-list column / name collision / unknown identifier UNWIND declines (None -> NIE),
    never a wrong-shape explode."""
    import pandas as _pd
    import polars as _pl
    from graphistry.compute.gfql.lazy.engine.polars.row_pipeline import unwind_polars

    g = graphistry.nodes(_pd.DataFrame({"id": [0]}), "id").bind()
    g._nodes = _pl.DataFrame({"a": [1, 2, 3], "xs": [[1], [2], [3]]})
    assert unwind_polars(g, "a", "v") is None          # scalar (non-list) column -> decline
    assert unwind_polars(g, "xs", "a") is None          # as_ collides with existing column
    assert unwind_polars(g, "nope", "v") is None        # unknown identifier
    # nested-list literal is still declined (only scalar-literal lists lowered natively)
    with pytest.raises(NotImplementedError):
        BASE.gfql("UNWIND [[1, 2], [3, 4]] AS pair UNWIND pair AS z RETURN z", engine="polars")


def test_where_rows_polars_declines_predicate_and_unloweable_values():
    """filter_dict PREDICATE objects (gt/lt/contains/...) and values polars cannot lower to a
    literal must DECLINE (None -> NIE), never leak a raw polars TypeError from ``pl.lit`` —
    the #1743 AUTO cudf->polars-gpu regression, where the leaked TypeError also broke the
    route's NIE-decline-to-legacy contract. Scalar equality and membership still serve."""
    import pandas as _pd
    import polars as _pl
    from graphistry.compute.gfql.lazy.engine.polars.row_pipeline import where_rows_polars
    from graphistry.compute.predicates.numeric import gt

    g = graphistry.nodes(_pd.DataFrame({"id": [0]}), "id").bind()
    g._nodes = _pl.DataFrame({"id": [1, 2, 3], "score": [1, 2, 5]})
    assert where_rows_polars(g, {"score": gt(1)}, None) is None  # predicate -> decline

    class _Unlowerable:
        pass

    assert where_rows_polars(g, {"score": _Unlowerable()}, None) is None  # TypeError path -> decline
    # scalar equality / membership still native
    out_eq = where_rows_polars(g, {"score": 2}, None)
    assert out_eq is not None and out_eq._nodes["id"].to_list() == [2]
    out_in = where_rows_polars(g, {"score": [1, 5]}, None)
    assert out_in is not None and out_in._nodes["id"].to_list() == [1, 3]


def test_order_by_polars_declines_list_like_sort_keys():
    """Sort keys carrying values the LEGACY row pipeline orders with list semantics must
    DECLINE (None -> NIE): stringified-list text (legacy parses the whole column, or rejects
    a mixed one — plain lexicographic order silently diverges, the #1743 cudf-route value
    regression) and real List columns (legacy element-wise list-orderability). Scalar keys
    keep serving natively."""
    import pandas as _pd
    import polars as _pl
    from graphistry.compute.gfql.lazy.engine.polars.row_pipeline import order_by_polars

    g = graphistry.nodes(_pd.DataFrame({"id": [0]}), "id").bind()
    # stringified-list text column (all list-shaped)
    g._nodes = _pl.DataFrame({"id": ["a", "b"], "list": ["[2, -2]", "[1, 2]"]})
    assert order_by_polars(g, [("list", "asc")]) is None
    # mixed list-text + plain string (legacy REJECTS; silent success would diverge)
    g._nodes = _pl.DataFrame({"id": ["a", "b"], "v": ["[1, 2]", "abc"]})
    assert order_by_polars(g, [("v", "asc")]) is None
    # real List column
    g._nodes = _pl.DataFrame({"id": ["a", "b"], "xs": [[1, 2], [3]]})
    assert order_by_polars(g, [("xs", "asc")]) is None
    # scalar keys still native (numeric + plain string)
    g._nodes = _pl.DataFrame({"id": ["a", "b", "c"], "score": [3, 1, 2], "name": ["x", "z", "y"]})
    out_num = order_by_polars(g, [("score", "asc")])
    assert out_num is not None and out_num._nodes["id"].to_list() == ["b", "c", "a"]
    out_str = order_by_polars(g, [("name", "desc")])
    assert out_str is not None and out_str._nodes["id"].to_list() == ["b", "c", "a"]


def test_row_expr_lowering_unit():
    """lower_expr_str / lower_select_items / lower_order_by_keys edge cases."""
    from graphistry.compute.gfql.lazy.engine.polars.row_pipeline import (
        lower_expr_str, lower_select_items, lower_order_by_keys,
    )
    cols = ["id", "n", "val", "kind"]
    # bare column + property resolution (single-entity bare; bindings prefixed)
    assert lower_expr_str("val", cols) is not None
    assert lower_expr_str("n.val", cols) is not None          # alias marker + bare prop
    assert lower_expr_str("n.val", ["n.val", "m.val"]) is not None  # prefixed
    # unresolvable -> None (bridge)
    assert lower_expr_str("n.missing", cols) is None
    assert lower_expr_str("nope.x", cols) is None
    # arithmetic / comparison / boolean lower; exotic (function/list) bail
    assert lower_expr_str("n.val + 1", cols) is not None
    assert lower_expr_str("n.val > 5 AND n.val < 100", cols) is not None
    assert lower_expr_str("count(n)", cols) is None
    assert lower_expr_str("[1, 2, 3]", cols) is not None      # homogeneous-int list -> native concat_list
    assert lower_expr_str("[1, 2.5]", cols) is None           # mixed int/float category -> NIE
    # select items: all-lowerable -> list; any unlowerable -> None
    assert lower_select_items([("v", "n.val"), ("k", "n.kind")], cols) is not None
    assert lower_select_items([("c", "count(n)")], cols) is None
    # order_by keys: directions + bail
    assert lower_order_by_keys([("n.val", "desc")], cols) is not None
    assert lower_order_by_keys([("count(n)", "asc")], cols) is None
    assert lower_order_by_keys(["bad-shape"], cols) is None


def test_node_identity_sentinel_resolution():
    """Bare ``__gfql_node_id__`` (whole-entity identity, #1709) resolves ONLY when the graph
    node-id column is published AND present in the frame; else declines (None -> NIE), never a
    wrong column. Mirrors pandas ``_gfql_resolve_token`` bare form."""
    from graphistry.compute.gfql.lazy.engine.polars import row_pipeline as rp
    cols = ["id", "val", "kind"]
    # no node-id published -> decline
    assert rp.lower_expr_str("__gfql_node_id__", cols) is None
    # published + present -> resolves to that column
    tok = rp._NODE_ID.set("id")
    try:
        expr = rp.lower_expr_str("__gfql_node_id__", cols)
        assert expr is not None
        assert expr.meta.root_names() == ["id"]
    finally:
        rp._NODE_ID.reset(tok)
    # published but absent from frame -> decline (never invent a column)
    tok = rp._NODE_ID.set("node_id_missing")
    try:
        assert rp.lower_expr_str("__gfql_node_id__", cols) is None
    finally:
        rp._NODE_ID.reset(tok)


def test_native_node_label_rendering_declines_non_contract_dtypes():
    import polars as pl

    from graphistry.compute.gfql.lazy.engine.polars.projection import (
        _AliasView,
        _native_node_labels_text_expr,
    )

    def view(frame):
        return _AliasView(
            frame=frame,
            columns={},
            presence_column="n",
            presence_source="n",
            node_id_column=None,
        )

    list_labels = pl.DataFrame({"n": [1], "labels": [["Legacy"]]})
    assert _native_node_labels_text_expr(view(list_labels)) is None

    non_boolean_flag = pl.DataFrame({"n": [1], "label__Legacy": ["yes"]})
    assert _native_node_labels_text_expr(view(non_boolean_flag)) is None

    numeric_type = pl.DataFrame({"n": [1], "type": [1]})
    assert _native_node_labels_text_expr(view(numeric_type)) is None

    string_type = pl.DataFrame({"n": [1], "type": ["Legacy"]})
    rendered = _native_node_labels_text_expr(view(string_type))
    assert rendered is not None
    assert string_type.select(rendered.alias("labels"))["labels"].to_list() == ["['Legacy']"]


def test_polars_frame_op_limit_matches_slice():
    """limit/skip operate on a polars active table without index artifacts."""
    g = BASE.gfql("MATCH (n) RETURN n LIMIT 4", engine="polars")
    assert g._nodes.height == 4
    assert "polars" in type(g._nodes).__module__


def test_polars_distinct_preserves_first_order():
    """Whole-row distinct keeps first occurrence in order (== pandas)."""
    nodes = pd.DataFrame({"id": [0, 1, 2, 3], "kind": ["a", "a", "b", "b"]})
    edges = pd.DataFrame({"s": [0, 1], "d": [1, 2]})
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    rpd = _to_pandas(g.gfql("MATCH (n) RETURN DISTINCT n", engine="pandas")._nodes)
    rpl = _to_pandas(g.gfql("MATCH (n) RETURN DISTINCT n", engine="polars")._nodes)
    pd.testing.assert_frame_equal(
        rpd.reset_index(drop=True), rpl.reset_index(drop=True), check_dtype=False
    )


@pytest.mark.parametrize("query,expected", [
    ("MATCH (n) RETURN count(*) AS c", 6),                    # keyless count over all rows
    ("MATCH (n) WHERE n.val > 25 RETURN count(*) AS c", 4),   # filtered count
])
def test_polars_count_star_broadcasts_not_collapses(query, expected):
    """#1707 regression: keyless ``count(*)`` lowers to a synthetic constant group
    column that must broadcast to the full row count. A collapse to 1 row made the
    downstream count return a constant ``1`` (silent wrong answer). Assert the
    absolute value (pandas oracle can't mask it) on the native polars engine."""
    rpl = BASE.gfql(query, engine="polars")._nodes
    assert "polars" in type(rpl).__module__
    assert rpl.height == 1                      # a keyless aggregate is a single row
    assert rpl["c"].to_list() == [expected]     # ...holding the TRUE count, not 1


def test_polars_literal_projection_preserves_cardinality():
    """#1707 corollary: a bare-literal projection (``RETURN 1``) is a map, not a
    reduce — it must keep every row, not collapse to one."""
    rpl = BASE.gfql("MATCH (n) RETURN 1 AS one", engine="polars")._nodes
    assert "polars" in type(rpl).__module__
    assert rpl.height == 6                       # one row per matched node
    assert rpl["one"].to_list() == [1] * 6


def test_polars_empty_result_shape():
    """A LIMIT 0 / over-skip empties to 0 rows but keeps the projected schema.
    Whole-entity RETURN n flattens to a.* columns (#1650), matching pandas."""
    g = BASE.gfql("MATCH (n) RETURN n SKIP 1000", engine="polars")
    g_pd = BASE.gfql("MATCH (n) RETURN n SKIP 1000", engine="pandas")
    assert g._nodes.height == 0
    assert list(g._nodes.columns) == list(g_pd._nodes.columns)


@pytest.mark.parametrize("query,expected", [
    ("MATCH (n) RETURN count(DISTINCT n) AS c", 6),               # 6 distinct ids
    ("MATCH (n) WHERE n.val > 25 RETURN count(DISTINCT n) AS c", 4),  # ids with val 30/40/50/60
])
def test_polars_count_distinct_entity_absolute(query, expected):
    """Explicit pin: whole-entity count(DISTINCT n) returns the TRUE distinct-identity count
    on the native polars engine (pandas oracle can't mask a wrong constant)."""
    rpl = BASE.gfql(query, engine="polars")._nodes
    assert "polars" in type(rpl).__module__
    assert rpl.height == 1
    assert rpl["c"].to_list() == [expected]


def test_polars_count_distinct_entity_grouped_values():
    """Grouped whole-entity count(DISTINCT n) matches pandas value-for-value and equals the
    per-group node count (ids unique). BASE kinds: a=3, b=2, c=1."""
    q = "MATCH (n) RETURN n.kind, count(DISTINCT n) AS c"
    rpd = _to_pandas(BASE.gfql(q, engine="pandas")._nodes)
    rpl = _to_pandas(BASE.gfql(q, engine="polars")._nodes)
    a = rpd.sort_values("n.kind").reset_index(drop=True)
    b = rpl.sort_values("n.kind").reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b, check_dtype=False)
    assert dict(zip(b["n.kind"], b["c"])) == {"a": 3, "b": 2, "c": 1}


def test_polars_count_distinct_mixed_numeric_expression_skips_nulls():
    """Grouped distinct counts handle nulls after a mixed integer/float expression."""
    from graphistry.compute.gfql.lazy.engine.polars.row_pipeline import _agg_expr

    frame = pl.DataFrame({
        "group": ["a", "a", "a", "a", "b", "b", "b"],
        "use_int": [True, False, False, True, True, False, False],
        "integer_value": pl.Series([1, 0, 0, 1, 2, 0, 0], dtype=pl.Int64),
        "float_value": pl.Series([0.0, 1.5, 1.0, 0.0, 0.0, 2.0, None], dtype=pl.Float64),
    }).with_columns(
        pl.when(pl.col("use_int")).then(pl.col("integer_value"))
        .otherwise(pl.col("float_value")).alias("mixed_value")
    )
    expression = _agg_expr(
        "count_distinct", "mixed_value", frame.columns, "distinct_count", frame.schema
    )
    assert expression is not None
    result = frame.lazy().group_by("group").agg(expression).sort("group").collect()
    assert result.to_dicts() == [
        {"group": "a", "distinct_count": 2},
        {"group": "b", "distinct_count": 1},
    ]


@pytest.mark.parametrize("seed", list(range(60)))
def test_polars_identity_aggregation_fuzz_matches_pandas(seed):
    """Bounded differential fuzz (#1709): random small graphs x whole-entity identity
    aggregation shapes; native polars MUST equal the pandas oracle value-for-value, or both
    decline. A silent divergence is the worst outcome, so any polars-ok/pandas-nie or value
    mismatch fails. Larger sweep lives in scratch (600/600 clean); this pins a deterministic
    subset into the coverage lane."""
    import random
    from .polars_test_utils import graph_sig
    import numpy as np

    def _norm(sig):
        def cell(v):
            if isinstance(v, np.ndarray):
                return tuple(v.tolist())
            if isinstance(v, list):
                return tuple(v)
            return v

        def frame(f):
            if f is None:
                return None
            c, rows = f
            return (c, tuple(tuple(cell(v) for v in r) for r in rows))
        return tuple(frame(f) for f in sig)

    rng = random.Random(seed)
    n = rng.randint(1, 7)
    ids = [f"n{i}" for i in range(n)]
    nodes = pd.DataFrame({
        "id": pd.Series(ids, dtype="object"),
        "kind": pd.Series([rng.choice(["A", "B", "C"]) for _ in ids], dtype="object"),
        "v": pd.Series([rng.choice([1, 2, 3, None]) for _ in ids], dtype="float64"),
        "grp": pd.Series([rng.choice(["x", "y", None]) for _ in ids], dtype="object"),
    })
    ne = rng.randint(0, 8)
    s = [rng.choice(ids) for _ in range(ne)]
    d = [rng.choice(ids) for _ in range(ne)]
    g = graphistry.nodes(nodes, "id").edges(
        pd.DataFrame({"s": pd.Series(s, dtype="object"), "d": pd.Series(d, dtype="object")}),
        "s", "d",
    )
    queries = [
        "MATCH (b) RETURN count(DISTINCT b) AS c",
        "MATCH (b {kind:'A'}) RETURN count(DISTINCT b) AS c",
        "MATCH (b) RETURN b.kind, count(DISTINCT b) AS c",
        "MATCH (b) RETURN b.grp, count(DISTINCT b) AS c, count(b) AS t",
        "MATCH (a)-[]->(b) RETURN count(DISTINCT b) AS c",
        "MATCH (b) RETURN b.kind, count(DISTINCT b.v) AS c",
        # binding rows: DISTINCT counts each alias's identity column
        "MATCH (a)-[e]->(b) RETURN b.kind, count(DISTINCT b) AS c, count(b) AS t",
        "MATCH (a)-[e]->(b) RETURN a.kind, count(DISTINCT b) AS c, collect(DISTINCT b.kind) AS ks",
    ]
    for q in queries:
        try:
            base = ("ok", _norm(graph_sig(g.gfql(q, engine="pandas"))))
        except NotImplementedError:
            base = ("nie",)
        try:
            got = ("ok", _norm(graph_sig(g.gfql(q, engine="polars"))))
        except NotImplementedError:
            got = ("nie",)
        # polars may decline where pandas succeeds (honest NIE); never the reverse, never a
        # value mismatch.
        if base[0] == "ok" and got[0] == "ok":
            assert base[1] == got[1], f"value divergence {q!r} seed={seed}: {base} vs {got}"
        elif got[0] == "ok":
            raise AssertionError(f"polars ok but pandas nie for {q!r} seed={seed}")


# Direct frame-op coverage: each native polars branch on a real polars-framed graph, independent
# of which cypher shapes compile to which ops — pins the engine-polymorphic frame_ops layer.
def _polars_graph():
    from graphistry.Engine import Engine, df_to_engine
    nodes = pd.DataFrame({"id": [0, 1, 2, 3], "k": ["a", "a", "b", "b"], "v": [1, 2, 3, 4]})
    edges = pd.DataFrame({"s": [0, 1], "d": [1, 2]})
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    return g.nodes(df_to_engine(g._nodes, Engine.POLARS), g._node).edges(
        df_to_engine(g._edges, Engine.POLARS), g._source, g._destination
    )


def _adapter(g):
    from graphistry.compute.gfql.row.pipeline import _RowPipelineAdapter
    return _RowPipelineAdapter(g)


def test_frame_ops_polars_limit_skip():
    from graphistry.compute.gfql.row import frame_ops as fo
    g = _polars_graph()
    assert fo.limit(_adapter(g), 2)._nodes.height == 2
    assert fo.skip(_adapter(g), 1)._nodes.height == 3
    assert "polars" in type(fo.limit(_adapter(g), 2)._nodes).__module__


def test_frame_ops_polars_distinct_drop_cols():
    from graphistry.compute.gfql.row import frame_ops as fo
    g = _polars_graph()
    assert fo.distinct(_adapter(g))._nodes.height == 4
    cols = list(fo.drop_cols(_adapter(g), ["k"])._nodes.columns)
    assert "k" not in cols and "id" in cols and "v" in cols


def test_frame_ops_polars_rows_and_empty_frame():
    from graphistry.compute.gfql.row import frame_ops as fo
    g = _polars_graph()
    # rows() with no source returns the full active table (polars-typed)
    rows_out = fo.rows(_adapter(g), table="nodes")._nodes
    assert "polars" in type(rows_out).__module__ and rows_out.height == 4
    # empty_frame with explicit columns yields a 0-row polars frame with those cols
    ef = fo.empty_frame(_adapter(g), template_df=g._nodes, columns=["x", "y"])
    assert "polars" in type(ef).__module__
    assert list(ef.columns) == ["x", "y"] and ef.height == 0


def test_polars_chain_interior_call_mix_raises():
    """call() between traversals is rejected (boundary-only), like the pandas path."""
    from graphistry.compute.ast import call, n, e_forward
    from graphistry.compute.exceptions import GFQLValidationError
    with pytest.raises(GFQLValidationError):
        BASE.chain([n(), call("limit", {"value": 2}), e_forward(), n()], engine="polars")


def test_polars_chain_prefix_call_before_traversal_defers():
    """Leading call() before a traversal is deferred on polars (not a cypher shape)."""
    from graphistry.compute.ast import call, n
    with pytest.raises(NotImplementedError):
        BASE.chain([call("limit", {"value": 3}), n()], engine="polars")


def test_polars_chain_pure_call_no_traversal():
    """A chain of only call() ops (no traversal) runs the calls on polars."""
    from graphistry.compute.ast import call
    g = BASE.chain([call("limit", {"value": 2})], engine="polars")
    assert "polars" in type(g._nodes).__module__
    assert g._nodes.height == 2


def test_chain_polars_chain_input_and_empty():
    """chain_polars accepts a Chain object and an empty op list."""
    from graphistry.compute.chain import Chain
    from graphistry.compute.ast import n
    out = BASE.chain(Chain([n()]), engine="polars")            # Chain unwrap
    assert "polars" in type(out._nodes).__module__
    empty = BASE.chain([], engine="polars")                    # empty ops -> self
    assert empty is not None


def test_call_native_on_polars_classifier():
    """_call_native_on_polars: only frame ops (single-entity rows) are native."""
    from graphistry.compute.gfql.lazy.engine.polars.chain import _call_native_on_polars
    from graphistry.compute.ast import call, n
    assert _call_native_on_polars(n()) is False
    assert _call_native_on_polars(call("limit", {"value": 1})) is True
    assert _call_native_on_polars(call("select", {"items": []})) is False
    assert _call_native_on_polars(call("rows", {"binding_ops": [{}]})) is False


def test_run_calls_polars_empty_and_native():
    """_run_calls_polars: empty-calls short circuit + native select stays polars."""
    from graphistry.compute.gfql.lazy.engine.polars.chain import _run_calls_polars
    from graphistry.compute.ast import call
    g = _polars_graph()
    assert _run_calls_polars(g, [], None, g, []) is g
    out = _run_calls_polars(g, [call("rows", {"table": "nodes"}), call("select", {"items": ["v"]})], None, g, [])
    assert "polars" in type(out._nodes).__module__


def test_select_extend_polars_preserves_and_updates_columns():
    """Bindings-path pre-aggregation projection keeps the row table while
    overwriting existing aliases and appending derived columns."""
    from graphistry.compute.gfql.lazy.engine.polars.row_pipeline import select_extend_polars

    g = _polars_graph()
    out = select_extend_polars(g, [("k", "v + 10"), ("double_v", "v * 2")])

    assert out is not None
    assert list(out._nodes.columns) == ["id", "k", "v", "double_v"]
    assert out._nodes["k"].to_list() == [11, 12, 13, 14]
    assert out._nodes["double_v"].to_list() == [2, 4, 6, 8]
    assert select_extend_polars(g, [("bad", "missing.property")]) is None


def test_try_native_row_op_handles_whole_row_group_prefixes():
    """Whole-row grouping (prefixed keys) lowers natively via group_by_polars(key_prefixes=...)
    instead of deferring; keys expand to their entity columns and results match the oracle."""
    from graphistry.compute.ast import group_by
    from graphistry.compute.gfql.lazy.engine.polars.chain import _try_native_row_op

    op = group_by(["k"], [("count", "count", "v")], key_prefixes=["node."])
    out = _try_native_row_op(_polars_graph(), op).graph
    assert out is not None
    assert sorted(out._nodes.select(["k", "count"]).rows()) == [("a", 2), ("b", 2)]


def test_group_by_polars_key_prefix_expands_and_dedups_overlap():
    """key_prefixes genuinely expands `<prefix>*` columns into the key set AND skips
    columns already present in keys (no polars DuplicateError; pandas twin:
    test_row_pipeline_ops key-overlap case)."""
    import polars as pl
    from graphistry.compute.gfql.lazy.engine.polars.row_pipeline import group_by_polars

    nodes = pl.DataFrame({
        "tag.id": [1, 1, 2, 2],
        "tag.name": ["a", "a", "b", "b"],
        "v": [10, 20, 30, 40],
    })
    g = graphistry.nodes(nodes)
    # "tag." expands to tag.id (already a key -> deduped) + tag.name (appended)
    out = group_by_polars(g, ["tag.id"], [("total", "sum", "v")], key_prefixes=["tag."])
    assert out is not None
    assert sorted(out._nodes.columns) == ["tag.id", "tag.name", "total"]
    assert sorted(out._nodes.select(["tag.id", "tag.name", "total"]).rows()) == [
        (1, "a", 30), (2, "b", 70),
    ]


def test_group_by_polars_malformed_agg_declines_not_crashes():
    """Runtime defense-in-depth: malformed AggSpec shapes and unsupported agg
    functions decline to None (caller raises honest NIE), never crash."""
    from graphistry.compute.gfql.lazy.engine.polars.row_pipeline import group_by_polars

    g = _polars_graph()
    assert group_by_polars(g, ["k"], ["not-a-spec"]) is None  # non-list/tuple item
    assert group_by_polars(g, ["k"], [("alias",)]) is None  # wrong arity
    assert group_by_polars(g, ["k"], [("alias", "stdev", "v")]) is None  # unsupported func
    assert group_by_polars(g, ["k"], [("alias", "stDevP", "v")]) is None  # unsupported func
    assert group_by_polars(g, ["k"], [("alias", "StDeVp", "v")]) is None  # mixed-case unsupported func
    assert group_by_polars(g, ["missing"], [("count", "count", "v")]) is None  # bad key


def test_group_by_polars_supports_grouped_average():
    from graphistry.compute.gfql.lazy.engine.polars.row_pipeline import group_by_polars

    out = group_by_polars(_polars_graph(), ["k"], [("mean_v", "avg", "v")])
    assert out is not None
    assert out._nodes.sort("k").to_dicts() == [
        {"k": "a", "mean_v": 1.5}, {"k": "b", "mean_v": 3.5},
    ]


@pytest.mark.parametrize("func", ["stDev", "stDevP"])
def test_cypher_return_stdev_aggregates_still_reject(func):
    with pytest.raises(GFQLValidationError, match="aggregate function is not supported"):
        _polars_graph().gfql(f"MATCH (n) RETURN {func}(n.v) AS s", engine="polars")


@pytest.mark.parametrize("func", ["stdev", "StDeVp"])
def test_group_by_polars_stdev_gpu_target_raises_e110_and_restores(func):
    from graphistry.compute.exceptions import ErrorCode
    from graphistry.compute.gfql import lazy
    from graphistry.compute.gfql.lazy.engine.polars.row_pipeline import group_by_polars

    before = lazy.active_target()
    assert before == lazy.ExecutionTarget.CPU
    with lazy.target_mode(lazy.ExecutionTarget.GPU):
        with pytest.raises(GFQLUnsupportedError) as exc:
            group_by_polars(_polars_graph(), ["k"], [("s", func, "v")])
    assert exc.value.code == ErrorCode.E110
    assert exc.value.context["value"] == "group_by"
    assert exc.value.context["engine"] == "polars-gpu"
    assert lazy.active_target() == before


def test_polars_rows_binding_ops_undirected_self_loop_multiplicity():
    """Raw undirected bindings preserve both orientations; a self-loop's flip
    twin is the SAME binding and appears once (#1903 addendum A-1)."""
    from graphistry.compute.ast import e_undirected, n, rows, serialize_binding_ops

    g = graphistry.nodes(pd.DataFrame({"id": [0, 1]}), "id").edges(
        pd.DataFrame({"s": [0, 1], "d": [1, 1]}), "s", "d"
    )
    binding_ops = serialize_binding_ops([n(name="a"), e_undirected(), n(name="b")])
    out = g.gfql([rows(binding_ops=binding_ops)], engine="polars")._nodes

    assert sorted(out.select(["a", "b"]).rows()) == [(0, 1), (1, 0), (1, 1)]


def test_run_calls_polars_binding_ops_native():
    """Named middle + bare rows() rewrites to rows(binding_ops) natively for
    fixed-length connected patterns: returns a polars bindings table."""
    from graphistry.compute.gfql.lazy.engine.polars.chain import _run_calls_polars
    from graphistry.compute.ast import call, n, e_forward
    g = _polars_graph()
    middle = [n(name="a"), e_forward(), n(name="b")]
    out = _run_calls_polars(g, [call("rows", {})], None, g, middle)
    assert "polars" in type(out._nodes).__module__
    assert {"a", "b"} <= set(out._nodes.columns)


def test_run_calls_polars_binding_ops_unbounded_multihop_defers():
    """Unbounded variable-length binding patterns: DIRECTED fixed point is native
    (#1709, LDBC IS6); the rest stay outside the subset -> NotImplementedError (NO
    pandas bridge, see plan.md NO-CHEATING)."""
    from graphistry.compute.gfql.lazy.engine.polars.chain import _run_calls_polars
    from graphistry.compute.ast import call, n, e_forward, e_undirected
    g = _polars_graph()
    native = _run_calls_polars(
        g, [call("rows", {})], None, g, [n(name="a"), e_forward(to_fixed_point=True), n(name="b")]
    )
    assert "polars" in type(native._nodes).__module__
    for middle in [
        # undirected unbounded: multiplicity + backtrack-aware termination unmodeled
        [n(name="a"), e_undirected(to_fixed_point=True), n(name="b")],
        # aliased variable-length relationship: pandas rejects it outright
        [n(name="a"), e_forward(to_fixed_point=True, name="r"), n(name="b")],
    ]:
        with pytest.raises(NotImplementedError):
            _run_calls_polars(g, [call("rows", {})], None, g, middle)


def test_frame_ops_polars_rows_empty_table():
    """rows() materializes an empty active table without index artifacts."""
    from graphistry.Engine import Engine, df_to_engine
    from graphistry.compute.gfql.row import frame_ops as fo
    nodes = pd.DataFrame({"id": [0, 1], "v": [1, 2]})
    edges = pd.DataFrame({"s": [0], "d": [1]})
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    g = g.nodes(df_to_engine(g._nodes, Engine.POLARS), g._node).edges(
        df_to_engine(g._edges, Engine.POLARS), g._source, g._destination
    )
    empty = g.nodes(g._nodes.clear(), g._node)
    out = fo.rows(_adapter(empty), table="nodes")._nodes
    assert "polars" in type(out).__module__ and out.height == 0


@pytest.mark.parametrize("values,expected", [
    ([], False), ([None], False), (["ordinary", None], False),
    (["update({year: 2020})", "my date({year: 2020})"], False),
    ([None, "date({year: 2020})"], True),
    (["  datetime({year: 2020})", None], True),
])
@pytest.mark.parametrize("column", ["first", "last"])
def test_projection_temporal_text_guard_across_columns(values, expected, column):
    from graphistry.compute.gfql.lazy.engine.polars.row_pipeline import (
        _select_emits_temporal_constructor_text, select_polars,
    )
    data = {"first": ["plain"] * len(values), "last": [None] * len(values)}
    data[column] = values
    table = pl.DataFrame(data, schema={"first": pl.String, "last": pl.String})
    assert _select_emits_temporal_constructor_text(table) is expected
    result = select_polars(graphistry.nodes(table), [("a", "first"), ("b", "last")])
    assert (result is None) is expected
    if result is not None:
        assert result._nodes.to_dicts() == table.rename({"first": "a", "last": "b"}).to_dicts()


def test_projection_temporal_text_guard_without_string_columns():
    from graphistry.compute.gfql.lazy.engine.polars.row_pipeline import _select_emits_temporal_constructor_text
    assert not _select_emits_temporal_constructor_text(pl.DataFrame({"number": [1], "flag": [True]}))


@pytest.mark.parametrize("lazy_input", [False, True])
@pytest.mark.parametrize("decline", [False, True])
def test_property_attachment_preserves_schema_error_policy(lazy_input, decline):
    from graphistry.compute import ast
    from graphistry.compute.gfql.lazy.engine.polars.row_pipeline import (
        _finish_binding_rows_polars, WALK_CURRENT_COL,
    )
    state = pl.DataFrame({WALK_CURRENT_COL: [1], "a": ["one"]})
    lookup = pl.DataFrame({"id": [1], "value": ["x"]})
    if lazy_input:
        state, lookup = state.lazy(), lookup.lazy()
    args = (graphistry.nodes(pl.DataFrame({"id": [1]}), "id"), [ast.n(name="a")], state, {"a": lookup}, "id", None)
    if decline:
        assert _finish_binding_rows_polars(*args, decline_on_schema_error=True).graph is None
    else:
        with pytest.raises(pl.exceptions.SchemaError):
            _finish_binding_rows_polars(*args, decline_on_schema_error=False)


@pytest.mark.parametrize("value", [
    None, "", "ordinary", "雪", "a\nlong string", "\u001cdate", "\u0085date", "(", ")", "a(b)",
    "date('2020-01-01')", "time('12:00:00')", "localtime('12:00:00')",
    "datetime({year: 2020})", "localdatetime({year: 2020})", "duration({days: 1})",
    "  date('2020-01-01')", "\u001cdate('2020-01-01')", "\u0085date('2020-01-01')",
    "my date({year: 2020})", "update({year: 2020})", "date(", "date({nested: (1)})",
])
@pytest.mark.parametrize("height", [1, 2])
def test_temporal_text_guard_matches_native_expression(value, height):
    from graphistry.compute.gfql.lazy.engine.polars.projection import _columns_have_temporal_constructor_text
    from graphistry.compute.gfql.temporal.constructors import TEMPORAL_CALL_EXPR_RE
    table = pl.DataFrame({"first": ["plain"] * height, "last": [value] * height}, schema={"first": pl.String, "last": pl.String})
    original = table.clone()
    pattern = r"^\s*" + TEMPORAL_CALL_EXPR_RE.pattern
    expected = bool(table.select(pl.any_horizontal([pl.col(c).str.contains(pattern).any() for c in table.columns])).item())
    assert _columns_have_temporal_constructor_text(table, table.columns) is expected
    from polars.testing import assert_frame_equal
    assert_frame_equal(table, original)


def test_temporal_text_guard_keeps_invalid_column_behavior():
    from graphistry.compute.gfql.lazy.engine.polars.projection import _columns_have_temporal_constructor_text
    table = pl.DataFrame({"text": ["date('2020-01-01')"], "number": [1]})
    assert _columns_have_temporal_constructor_text(table, ["text", "missing"]) is False
    assert _columns_have_temporal_constructor_text(table, ["text", "number"]) is False
    assert _columns_have_temporal_constructor_text(table, []) is False


def test_gpu_temporal_guard_does_not_extract_string_scalars(monkeypatch):
    from graphistry.compute.gfql.lazy import ExecutionTarget, target_mode
    from graphistry.compute.gfql.lazy.engine.polars.projection import _columns_have_temporal_constructor_text
    original_item = pl.Series.item
    def checked_item(series, *args, **kwargs):
        assert series.dtype != pl.String, "GPU guard must retain native string evaluation"
        return original_item(series, *args, **kwargs)
    monkeypatch.setattr(pl.Series, "item", checked_item)
    with target_mode(ExecutionTarget.GPU):
        assert _columns_have_temporal_constructor_text(pl.DataFrame({"s": ["plain"]}), ["s"]) is False
        assert _columns_have_temporal_constructor_text(pl.DataFrame({"s": ["date('2020-01-01')"]}), ["s"]) is True


@pytest.mark.parametrize("size", [0, 1, 2, 33])
@pytest.mark.parametrize("dtype,values", [
    ("Int64", [2**53 + 1, 2**53 + 2]),
    ("String", ["first", "second"]),
    ("Boolean", [False, True]),
    ("Float64", [0.0, float("nan")]),
])
@pytest.mark.parametrize("prefix_null", [False, True, "all"])
def test_uniform_coalesce_preserves_values_without_projection_plan(size, dtype, values, prefix_null, monkeypatch):
    import importlib
    import polars as pl
    from polars.testing import assert_frame_equal

    native = importlib.import_module("graphistry.compute.gfql.lazy.engine.polars.row_pipeline")
    selected = [None if prefix_null == "all" else values[i % 2] for i in range(size)]
    table = pl.DataFrame({
        "left": pl.Series([None] * size if prefix_null else selected, dtype=getattr(pl, dtype)),
        "right": pl.Series(selected if prefix_null else [None] * size, dtype=getattr(pl, dtype)),
        "a": [True] * size,
    })
    original = table.clone()
    expected = pl.DataFrame({"value": pl.Series(selected, dtype=getattr(pl, dtype))})
    expression_oracle = table.select(pl.coalesce("left", "right").alias("value"))
    assert_frame_equal(expected, expression_oracle)

    def unexpected_plan(*args, **kwargs):
        raise AssertionError("Uniform projection entered an expression execution plan")

    monkeypatch.setattr(native, "_project_preserving_height", unexpected_plan)
    result = native.select_polars(graphistry.nodes(table), [("value", "coalesce(a.left, a.right)")])
    assert result is not None
    assert_frame_equal(result._nodes, expected)
    assert_frame_equal(table, original)


@pytest.mark.parametrize("items,columns,expected", [
    ([("value", "coalesce(left, right)")], {"left": [None, 1], "right": [2, 3]}, [2, 1]),
    ([("value", "coalesce(left, right)")], {"left": [1, 2], "right": [2.5, 3.5]}, [1.0, 2.0]),
    ([("value", "coalesce(left + 1, right)")], {"left": [None, 1], "right": [2, 3]}, [2, 2]),
    ([("value", "7")], {"left": [1, 2], "right": [2, 3]}, [7, 7]),
])
def test_eager_projection_decline_boundaries_keep_generic_results(items, columns, expected, monkeypatch):
    import importlib
    import polars as pl

    native = importlib.import_module("graphistry.compute.gfql.lazy.engine.polars.row_pipeline")
    original = native._project_preserving_height
    calls = []

    def observe(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(native, "_project_preserving_height", observe)
    result = native.select_polars(graphistry.nodes(pl.DataFrame(columns)), items)
    assert result is not None
    assert result._nodes.to_dicts() == [{"value": value} for value in expected]
    assert calls == [True]


@pytest.mark.parametrize("size", [0, 1, 3, 33])
def test_eager_column_projection_repeats_sources_and_preserves_order(size, monkeypatch):
    import importlib
    import polars as pl
    from polars.testing import assert_frame_equal

    native = importlib.import_module("graphistry.compute.gfql.lazy.engine.polars.row_pipeline")
    values = [None if i % 2 else 2**53 + i for i in reversed(range(size))]
    table = pl.DataFrame({"x": pl.Series(values, dtype=pl.Int64)})
    def unexpected_plan(*args, **kwargs):
        raise AssertionError("Column projection entered an expression execution plan")
    monkeypatch.setattr(native, "_project_preserving_height", unexpected_plan)
    result = native.select_polars(graphistry.nodes(table), [("second", "x"), ("first", "x")])
    assert result is not None
    expected = pl.DataFrame({"second": pl.Series(values, dtype=pl.Int64), "first": pl.Series(values, dtype=pl.Int64)})
    assert_frame_equal(result._nodes, expected)


@pytest.mark.parametrize("dtype,values", [
    (pl.Categorical, ["a", "b"]),
    (pl.Enum(["a", "b"]), ["a", "b"]),
    (pl.List(pl.Int64), [[1, None], [2, 3]]),
    (pl.Struct({"x": pl.Int64}), [{"x": 1}, {"x": None}]),
])
@pytest.mark.parametrize("size", [0, 2])
def test_uniform_coalesce_preserves_nonprimitive_dtypes(dtype, values, size, monkeypatch):
    import importlib
    from polars.testing import assert_frame_equal

    native = importlib.import_module("graphistry.compute.gfql.lazy.engine.polars.row_pipeline")
    table = pl.DataFrame({"left": pl.Series([None] * size, dtype=dtype),
                          "right": pl.Series(values[:size], dtype=dtype)})
    expected = table.select(pl.coalesce("left", "right").alias("value"))
    def unexpected_plan(*args, **kwargs):
        raise AssertionError("Uniform typed coalesce entered an expression execution plan")
    monkeypatch.setattr(native, "_project_preserving_height", unexpected_plan)
    result = native.select_polars(graphistry.nodes(table), [("value", "coalesce(left, right)")])
    assert result is not None
    assert_frame_equal(result._nodes, expected)
    assert result._nodes["value"].to_list() == values[:size]


def test_extended_projection_skips_unprojected_constructor_text():
    stored = "date({year: 1910, month: 5, day: 6})"
    table = pl.DataFrame({"id": [1], "node_type": [stored], "other": ["x"]})
    graph = graphistry.nodes(table)
    extended = native_row_pipeline.select_extend_polars(graph, [("new", "'value'")])
    assert extended is not None
    assert extended._nodes["node_type"].item() == stored
    assert native_row_pipeline._project_polars(
        graph, [("new", "'value'")], extend=True
    ) is not None
    assert native_row_pipeline.select_polars(
        graph, [("node_type", "node_type")]
    ) is None


def test_temporal_constructor_projection_still_declines():
    result = native_row_pipeline._project_polars(
        graphistry.nodes(pl.DataFrame({"id": [1]})),
        [("value", "date({year: 2020})")],
        extend=False,
    )
    assert result is None


@pytest.mark.parametrize("maintain_order", [False, True])
def test_group_by_maintain_order_boundary(maintain_order):
    result = native_row_pipeline.group_by_polars(
        graphistry.nodes(pl.DataFrame({"id": [0, 1, 2], "kind": ["b", "a", "a"]})),
        ["kind"],
        [("count", "count", "id")],
        maintain_order=maintain_order,
    )
    assert result is not None
    assert result._nodes.sort("kind").to_dicts() == [
        {"kind": "a", "count": 2}, {"kind": "b", "count": 1},
    ]


@pytest.mark.parametrize("order,expected_maintain_order", [
    ("node_type", False), ("shared_count DESC", True), ("node_type LIMIT 1", False),
])
def test_group_by_parallel_hash_is_selected_only_when_order_covers_keys(order, expected_maintain_order, monkeypatch):
    calls = []
    original = native_row_pipeline.group_by_polars

    def spy(graph, keys, aggregations, key_prefixes=None, maintain_order=True):
        calls.append(maintain_order)
        return original(graph, keys, aggregations, key_prefixes=key_prefixes, maintain_order=maintain_order)

    monkeypatch.setattr(native_row_pipeline, "group_by_polars", spy)
    query = (
        "MATCH (n) WHERE n.in_p0 = true "
        "RETURN n.node_type AS node_type, count(n) AS shared_count "
        f"ORDER BY {order}"
    )
    expected = BASE.gfql(query, engine="pandas", language="cypher")._nodes
    actual = BASE.gfql(query, engine="polars", language="cypher")._nodes
    assert calls == [expected_maintain_order]
    pd.testing.assert_frame_equal(
        _to_pandas(expected).reset_index(drop=True), _to_pandas(actual).reset_index(drop=True),
        check_dtype=False,
    )


@pytest.mark.parametrize("projection,order,expected_maintain_order", [
    ("n.node_type AS node_type, n.in_p0 AS in_p0, count(n) AS shared_count",
     "node_type", True),
    ("n.node_type AS node_type, n.in_p0 AS in_p0, count(n) AS shared_count",
     "in_p0, node_type", False),
    ("n.node_type AS node_type, count(n) AS shared_count",
     "shared_count DESC, node_type ASC", False),
])
def test_group_by_parallel_hash_multi_key_and_tiebreak_boundaries(
    projection, order, expected_maintain_order, monkeypatch,
):
    nodes = pd.DataFrame({
        "id": [0, 1, 2, 3],
        "node_type": ["a", "b", "b", "a"],
        "in_p0": [True, True, False, False],
    })
    graph = graphistry.nodes(nodes, "id")
    calls = []
    original = native_row_pipeline.group_by_polars

    def spy(frame, keys, aggregations, key_prefixes=None, maintain_order=True):
        calls.append(maintain_order)
        return original(
            frame, keys, aggregations, key_prefixes=key_prefixes,
            maintain_order=maintain_order,
        )

    monkeypatch.setattr(native_row_pipeline, "group_by_polars", spy)
    query = f"MATCH (n) RETURN {projection} ORDER BY {order}"
    expected = graph.gfql(query, engine="pandas")._nodes
    actual = graph.gfql(query, engine="polars")._nodes
    assert calls == [expected_maintain_order]
    pd.testing.assert_frame_equal(
        _to_pandas(expected).reset_index(drop=True),
        _to_pandas(actual).reset_index(drop=True),
        check_dtype=False,
    )


def _schema_frames_built(monkeypatch):
    """Count the empty frames polars builds from a schema mapping."""
    import polars as pl

    built = []
    init = pl.LazyFrame.__init__

    def counting(self, data=None, schema=None, **kwargs):
        if data is None and schema is not None:
            built.append(tuple(schema))
        init(self, data, schema, **kwargs)

    monkeypatch.setattr(pl.LazyFrame, "__init__", counting)
    return built


def test_lowering_over_a_table_builds_no_probe_frame_from_the_schema(monkeypatch):
    import polars as pl
    from graphistry.compute.gfql.lazy.engine.polars import row_pipeline

    table = pl.DataFrame({"x": [1, 2], "y": [2, 1], "z": [1.5, None], "s": ["a", "b"]})
    expr = "x > y AND y > z AND x < z AND x <> y AND s = 'a'"
    built = _schema_frames_built(monkeypatch)
    lowered = row_pipeline._lower_with_schema(table, lambda: row_pipeline.lower_expr_str(expr, table.columns))
    assert lowered is not None and built == []  # the table's own empty slice serves as the probe


def test_lowering_over_a_schema_builds_its_probe_frame_once(monkeypatch):
    import polars as pl
    from graphistry.compute.gfql.lazy.engine.polars import row_pipeline

    schema = {"x": pl.Int64, "y": pl.Int64, "z": pl.Float64}
    built = _schema_frames_built(monkeypatch)
    lowered = row_pipeline._lower_with_schema_map(
        schema, lambda: row_pipeline.lower_expr_str("x > y AND y > z AND x < z AND x <> y", list(schema)))
    assert lowered is not None and len(built) == 1


def test_dtype_probe_follows_the_active_schema():
    import polars as pl
    from graphistry.compute.gfql.lazy.engine.polars import row_pipeline

    probe = lambda: row_pipeline._expr_output_dtype(pl.col("x"))  # noqa: E731
    seen = []

    def outer():
        seen.append(probe())
        seen.append(row_pipeline._lower_with_schema_map({"x": pl.String}, probe))
        seen.append(probe())

    row_pipeline._lower_with_schema_map({"x": pl.Int64}, outer)
    seen.append(row_pipeline._lower_with_schema_map({"x": pl.Boolean}, probe))
    assert seen == [pl.Int64, pl.String, pl.Int64, pl.Boolean]
    assert probe() is None

