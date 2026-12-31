"""Regression tests for 64-bit integer precision across nullable joins (#3359)."""

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import pytest

import graphistry
from graphistry.Engine import Engine
from graphistry.compute.ast import join_apply, rows, with_
from graphistry.compute import gfql_fast_paths as gfql_fast_paths_module
from graphistry.compute import gfql_unified as gfql_unified_module
from graphistry.compute.gfql.merge import (
    gfql_merge_preserve_integer_payloads,
    pandas_join_preserve_integer_payloads,
)
from graphistry.plugins.graphviz import g_with_pgv_layout

BIG_I64 = 2**53 + 3        # 9007199254740995 (rounds to 9007199254740996 in float64)
NEG_BIG_I64 = -(2**53 + 3) # -9007199254740995
MAX_I64 = 2**63 - 1
MIN_I64 = -(2**63)
BIG_U64 = 2**64 - 1        # 18446744073709551615 (rounds to 18446744073709551616 in float64)
SMALL_I64 = 2**40


class _FakeGraphvizNode(str):
    attr: Dict[str, str]

    def __new__(cls, label: str, pos: str) -> "_FakeGraphvizNode":
        obj = super().__new__(cls, label)
        obj.attr = {"pos": pos}
        return obj


class _FakeAGraph:
    def __init__(self, items: List[Tuple[str, str]]) -> None:
        self._items = items

    def nodes(self) -> List[_FakeGraphvizNode]:
        return [_FakeGraphvizNode(label, pos) for label, pos in self._items]


# ---------------------------------------------------------------------------
# 1. Shared helper: gfql_merge_preserve_integer_payloads on pandas
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "dtype", "expected_nullable_dtype"),
    [
        (BIG_I64, "int64", "Int64"),
        (NEG_BIG_I64, "int64", "Int64"),
        (MAX_I64, "int64", "Int64"),
        (MIN_I64, "int64", "Int64"),
        (BIG_U64, "uint64", "UInt64"),
    ],
)
def test_pandas_left_merge_preserves_wide_64bit_integers(
    value: int, dtype: str, expected_nullable_dtype: str
) -> None:
    left = pd.DataFrame({"eid": [1, 2, 1]})
    right = pd.DataFrame({"eid": [1], "v": pd.Series([value], dtype=dtype)})
    left_before = left.copy(deep=True)
    right_before = right.copy(deep=True)

    joined = gfql_merge_preserve_integer_payloads(
        left, right, on="eid", how="left", engine=Engine.PANDAS
    )

    assert len(joined) == 3
    assert str(joined["v"].dtype) == expected_nullable_dtype
    assert int(joined["v"].iloc[0]) == value
    assert pd.isna(joined["v"].iloc[1])
    assert int(joined["v"].iloc[2]) == value
    pd.testing.assert_frame_equal(left, left_before)
    pd.testing.assert_frame_equal(right, right_before)


def test_pandas_right_and_outer_merge_preserve_wide_64bit_integers_both_sides() -> None:
    left = pd.DataFrame(
        {
            "k": [1, 2],
            "shared": pd.Series([BIG_I64, NEG_BIG_I64], dtype="int64"),
            "lu": pd.Series([BIG_U64, 7], dtype="uint64"),
        }
    )
    right = pd.DataFrame(
        {
            "k": [1, 3],
            "shared": pd.Series([BIG_U64, BIG_U64 - 2], dtype="uint64"),
            "ri": pd.Series([MAX_I64, MIN_I64], dtype="int64"),
        }
    )
    left_before = left.copy(deep=True)
    right_before = right.copy(deep=True)

    right_joined = gfql_merge_preserve_integer_payloads(
        left, right, on="k", how="right", engine=Engine.PANDAS, suffixes=("_l", "_r")
    )
    r_by_k = right_joined.set_index("k")
    assert str(right_joined["shared_l"].dtype) == "Int64"
    assert str(right_joined["lu"].dtype) == "UInt64"
    assert int(r_by_k.loc[1, "shared_l"]) == BIG_I64
    assert int(r_by_k.loc[1, "lu"]) == BIG_U64
    assert pd.isna(r_by_k.loc[3, "shared_l"])
    assert pd.isna(r_by_k.loc[3, "lu"])
    assert int(r_by_k.loc[3, "shared_r"]) == BIG_U64 - 2

    outer_joined = gfql_merge_preserve_integer_payloads(
        left, right, on="k", how="outer", engine=Engine.PANDAS, suffixes=("_l", "_r")
    )
    o_by_k = outer_joined.set_index("k")
    assert str(outer_joined["shared_l"].dtype) == "Int64"
    assert str(outer_joined["shared_r"].dtype) == "UInt64"
    assert str(outer_joined["lu"].dtype) == "UInt64"
    assert str(outer_joined["ri"].dtype) == "Int64"
    assert int(o_by_k.loc[1, "shared_l"]) == BIG_I64
    assert int(o_by_k.loc[2, "shared_l"]) == NEG_BIG_I64
    assert pd.isna(o_by_k.loc[3, "shared_l"])
    assert int(o_by_k.loc[1, "shared_r"]) == BIG_U64
    assert pd.isna(o_by_k.loc[2, "shared_r"])
    assert int(o_by_k.loc[3, "shared_r"]) == BIG_U64 - 2
    assert int(o_by_k.loc[1, "ri"]) == MAX_I64
    assert int(o_by_k.loc[3, "ri"]) == MIN_I64
    pd.testing.assert_frame_equal(left, left_before)
    pd.testing.assert_frame_equal(right, right_before)


def test_pandas_merge_small_ints_empty_and_nullable_inputs_keep_expected_dtypes() -> None:
    left = pd.DataFrame({"k": [1, 2]})
    right_small = pd.DataFrame({"k": [1], "v": pd.Series([SMALL_I64], dtype="int64")})
    res_small = gfql_merge_preserve_integer_payloads(
        left, right_small, on="k", how="left", engine=Engine.PANDAS
    )
    assert int(res_small["v"].iloc[0]) == SMALL_I64
    assert pd.isna(res_small["v"].iloc[1])
    assert str(res_small["v"].dtype) == "float64"

    right_empty = pd.DataFrame({"k": pd.Series([], dtype="int64"), "v": pd.Series([], dtype="int64")})
    res_empty = gfql_merge_preserve_integer_payloads(
        left, right_empty, on="k", how="left", engine=Engine.PANDAS
    )
    assert len(res_empty) == 2
    assert res_empty["v"].isna().all()

    right_nullable = pd.DataFrame({"k": [1], "v": pd.array([BIG_I64], dtype="Int64")})
    res_nullable = gfql_merge_preserve_integer_payloads(
        left, right_nullable, on="k", how="left", engine=Engine.PANDAS
    )
    assert str(res_nullable["v"].dtype) == "Int64"
    assert int(res_nullable["v"].iloc[0]) == BIG_I64
    assert pd.isna(res_nullable["v"].iloc[1])


def test_pandas_merge_non_payload_exclusion_and_matched_control() -> None:
    left = pd.DataFrame({"k": [1, 2]})
    right = pd.DataFrame(
        {
            "k": [1],
            "keep": pd.Series([BIG_I64], dtype="int64"),
            "marker": pd.Series([BIG_I64], dtype="int64"),
        }
    )
    res = gfql_merge_preserve_integer_payloads(
        left,
        right,
        on="k",
        how="left",
        engine=Engine.PANDAS,
        right_non_payload_columns={"marker"},
    )
    assert str(res["keep"].dtype) == "Int64"
    assert int(res["keep"].iloc[0]) == BIG_I64
    assert str(res["marker"].dtype) == "float64"

    # Fully matched control stays native int64 without nullable promotion.
    matched = gfql_merge_preserve_integer_payloads(
        pd.DataFrame({"k": [1]}), right, on="k", how="left", engine=Engine.PANDAS
    )
    assert str(matched["keep"].dtype) == "int64"
    assert int(matched["keep"].iloc[0]) == BIG_I64


def test_pandas_join_preserve_integer_payloads_modes_and_controls() -> None:
    left = pd.DataFrame(
        {"li": np.array([BIG_I64, NEG_BIG_I64], dtype="int64")},
        index=pd.Index([0, 1]),
    )
    right = pd.DataFrame(
        {
            "ru": np.array([BIG_U64, BIG_U64 - 2], dtype="uint64"),
            "small": np.array([SMALL_I64, 5], dtype="int64"),
        },
        index=pd.Index([0, 2]),
    )

    inner = pandas_join_preserve_integer_payloads(left, right, how="inner")
    assert str(inner["li"].dtype) == "int64"
    assert str(inner["ru"].dtype) == "uint64"
    assert int(inner.loc[0, "li"]) == BIG_I64
    assert int(inner.loc[0, "ru"]) == BIG_U64

    small_only = pandas_join_preserve_integer_payloads(left, right[["small"]], how="left")
    assert str(small_only["small"].dtype) == "float64"
    assert int(small_only.loc[0, "small"]) == SMALL_I64
    assert pd.isna(small_only.loc[1, "small"])

    outer = pandas_join_preserve_integer_payloads(left, right, how="outer")
    assert str(outer["li"].dtype) == "Int64"
    assert str(outer["ru"].dtype) == "UInt64"
    assert int(outer.loc[0, "li"]) == BIG_I64
    assert int(outer.loc[1, "li"]) == NEG_BIG_I64
    assert pd.isna(outer.loc[2, "li"])
    assert int(outer.loc[0, "ru"]) == BIG_U64
    assert pd.isna(outer.loc[1, "ru"])
    assert int(outer.loc[2, "ru"]) == BIG_U64 - 2


# ---------------------------------------------------------------------------
# 2. Route 1: graphistry/plugins/igraph.py
# ---------------------------------------------------------------------------


def test_igraph_from_igraph_merge_if_existing_preserves_wide_integers() -> None:
    pytest.importorskip("igraph")

    nodes = pd.DataFrame(
        {
            "id": ["a", "b"],
            "big_i": np.array([BIG_I64, NEG_BIG_I64], dtype="int64"),
            "big_u": np.array([BIG_U64, 7], dtype="uint64"),
            "small_i": np.array([SMALL_I64, 42], dtype="int64"),
        }
    )
    assert int(nodes["big_u"].iloc[0]) == BIG_U64
    # Duplicate endpoints ("a" -> "b") disambiguated by unique edge IDs.
    edges = pd.DataFrame(
        {
            "s": ["a", "a"],
            "d": ["b", "b"],
            "eid": ["e1", "e2"],
            "ebig_i": np.array([BIG_I64, MAX_I64], dtype="int64"),
            "ebig_u": np.array([BIG_U64, BIG_U64 - 2], dtype="uint64"),
        }
    )
    nodes_before = nodes.copy(deep=True)
    edges_before = edges.copy(deep=True)

    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d", edge="eid")
    ig_g = g.to_igraph(node_attributes=[], edge_attributes=["eid"])

    # Control: matching IDs only keeps native dtypes intact.
    g_ctrl = g.from_igraph(ig_g, merge_if_existing=True)
    assert str(g_ctrl._nodes["big_i"].dtype) == "int64"
    assert str(g_ctrl._edges["ebig_u"].dtype) == "uint64"

    # Permute order by adding unmatched vertex & edge.
    ig_g.add_vertex(name="c")
    ig_g.add_edge("b", "c", eid="e3")
    g_out = g.from_igraph(ig_g, merge_if_existing=True)

    n_map = g_out._nodes.set_index("id")
    assert str(g_out._nodes["big_i"].dtype) == "Int64"
    assert str(g_out._nodes["big_u"].dtype) == "UInt64"
    assert int(n_map.loc["a", "big_i"]) == BIG_I64
    assert int(n_map.loc["b", "big_i"]) == NEG_BIG_I64
    assert pd.isna(n_map.loc["c", "big_i"])
    assert int(n_map.loc["a", "big_u"]) == BIG_U64
    assert pd.isna(n_map.loc["c", "big_u"])
    assert int(n_map.loc["a", "small_i"]) == SMALL_I64

    e_map = g_out._edges.set_index("eid")
    assert str(g_out._edges["ebig_i"].dtype) == "Int64"
    assert str(g_out._edges["ebig_u"].dtype) == "UInt64"
    assert int(e_map.loc["e1", "ebig_i"]) == BIG_I64
    assert int(e_map.loc["e2", "ebig_i"]) == MAX_I64
    assert pd.isna(e_map.loc["e3", "ebig_i"])
    assert int(e_map.loc["e1", "ebig_u"]) == BIG_U64
    assert int(e_map.loc["e2", "ebig_u"]) == BIG_U64 - 2
    assert pd.isna(e_map.loc["e3", "ebig_u"])

    pd.testing.assert_frame_equal(nodes, nodes_before)
    pd.testing.assert_frame_equal(edges, edges_before)


def test_igraph_from_igraph_named_index_and_positional_edge_fallback() -> None:
    pytest.importorskip("igraph")

    nodes = pd.DataFrame(
        {
            "id": ["a", "b"],
            "big_i": np.array([BIG_I64, NEG_BIG_I64], dtype="int64"),
        },
        index=pd.Index(["r1", "r2"], name="row_idx"),
    )
    edges = pd.DataFrame(
        {
            "s": ["a"],
            "d": ["b"],
            "ebig_i": np.array([BIG_I64], dtype="int64"),
            "ebig_u": np.array([BIG_U64], dtype="uint64"),
        }
    )
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    ig_g = g.to_igraph(node_attributes=[], edge_attributes=[])
    ig_g.add_vertex(name="c")
    ig_g.add_edge("b", "c")

    g_out = g.from_igraph(ig_g, merge_if_existing=True)
    n_map = g_out._nodes.set_index("id")
    assert int(n_map.loc["a", "big_i"]) == BIG_I64
    assert int(n_map.loc["b", "big_i"]) == NEG_BIG_I64
    assert pd.isna(n_map.loc["c", "big_i"])

    assert str(g_out._edges["ebig_i"].dtype) == "Int64"
    assert str(g_out._edges["ebig_u"].dtype) == "UInt64"
    assert int(g_out._edges["ebig_i"].iloc[0]) == BIG_I64
    assert pd.isna(g_out._edges["ebig_i"].iloc[1])
    assert int(g_out._edges["ebig_u"].iloc[0]) == BIG_U64
    assert pd.isna(g_out._edges["ebig_u"].iloc[1])


# ---------------------------------------------------------------------------
# 3. Route 2: graphistry/plugins/graphviz.py
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("node_dtype", "node_ids", "orphan_id"),
    [
        ("object", ["a", "b"], "orphan"),
        ("int64", [BIG_I64, BIG_I64 + 2], BIG_I64 + 4),
        ("uint64", [BIG_U64 - 4, BIG_U64 - 2], BIG_U64),
        ("Int64", [BIG_I64, BIG_I64 + 2], BIG_I64 + 4),
        ("UInt64", [BIG_U64 - 4, BIG_U64 - 2], BIG_U64),
    ],
)
def test_graphviz_g_with_pgv_layout_preserves_wide_integers_with_orphan_endpoint(
    node_dtype: str, node_ids: List[Any], orphan_id: Any
) -> None:
    nodes = pd.DataFrame(
        {
            "id": pd.Series(node_ids, dtype=node_dtype),
            "big_i": pd.Series([BIG_I64, NEG_BIG_I64], dtype="int64"),
            "big_u": pd.Series([BIG_U64, 9], dtype="uint64"),
            "small_i": pd.Series([SMALL_I64, 5], dtype="int64"),
        }
    )
    nodes_before = nodes.copy(deep=True)
    g = graphistry.nodes(nodes, "id")

    # Complete-table control
    complete_ag = _FakeAGraph([(str(node_ids[0]), "1.5,2.5"), (str(node_ids[1]), "3.5,4.5")])
    g_complete = g_with_pgv_layout(g, complete_ag)
    assert str(g_complete._nodes["big_i"].dtype) == "int64"
    assert str(g_complete._nodes["big_u"].dtype) == "uint64"

    # Orphan endpoint absent from node table triggers nullable left merge
    orphan_ag = _FakeAGraph(
        [
            (str(node_ids[0]), "1.5,2.5"),
            (str(node_ids[1]), "3.5,4.5"),
            (str(orphan_id), "5.5,6.5"),
        ]
    )
    g_out = g_with_pgv_layout(g, orphan_ag)

    assert len(g_out._nodes) == 3
    assert str(g_out._nodes["big_i"].dtype) == "Int64"
    assert str(g_out._nodes["big_u"].dtype) == "UInt64"
    out_by_id = g_out._nodes.set_index("id")
    assert out_by_id.loc[node_ids[0], "x"] == 1.5
    assert out_by_id.loc[node_ids[0], "y"] == 2.5
    assert out_by_id.loc[orphan_id, "x"] == 5.5
    assert out_by_id.loc[orphan_id, "y"] == 6.5
    assert int(out_by_id.loc[node_ids[0], "big_i"]) == BIG_I64
    assert int(out_by_id.loc[node_ids[1], "big_i"]) == NEG_BIG_I64
    assert pd.isna(out_by_id.loc[orphan_id, "big_i"])
    assert int(out_by_id.loc[node_ids[0], "big_u"]) == BIG_U64
    assert pd.isna(out_by_id.loc[orphan_id, "big_u"])
    assert int(out_by_id.loc[node_ids[0], "small_i"]) == SMALL_I64
    pd.testing.assert_frame_equal(nodes, nodes_before)


# ---------------------------------------------------------------------------
# 4. Route 3: graphistry/compute/gfql_fast_paths.py (group completeness proof)
# ---------------------------------------------------------------------------


def test_gfql_fast_path_grouped_min_max_preserves_wide_integers_and_matches_generic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    nodes = pd.DataFrame(
        {
            "id": ["a1", "a2", "a3", "b1", "b2", "b3"],
            "grp": ["g1", None, "g1", "x", "x", "x"],
            "val": pd.Series([0, 0, 0, BIG_I64, NEG_BIG_I64, MAX_I64], dtype="int64"),
            "uval": pd.Series([0, 0, 0, BIG_U64, BIG_U64 - 4, BIG_U64 - 2], dtype="uint64"),
            "opt_val": pd.array([pd.NA, pd.NA, pd.NA, BIG_I64, pd.NA, pd.NA], dtype="Int64"),
        }
    )
    edges = pd.DataFrame({"s": ["a1", "a2", "a3"], "d": ["b1", "b2", "b3"]})
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    query = (
        "MATCH (a)-[]->(b) "
        "RETURN a.grp AS grp, min(b.val) AS min_v, max(b.val) AS max_v, "
        "min(b.uval) AS min_u, max(b.uval) AS max_u, min(b.opt_val) AS min_opt "
        "ORDER BY grp"
    )

    hits: List[bool] = []
    orig = gfql_fast_paths_module._execute_single_hop_grouped_aggregate_fast_path

    def spy(*args: Any, **kwargs: Any) -> Any:
        out = orig(*args, **kwargs)
        hits.append(out is not None)
        return out

    monkeypatch.setattr(gfql_unified_module, "_execute_single_hop_grouped_aggregate_fast_path", spy)
    fast_res = g.gfql(query, engine="pandas")._nodes
    assert hits == [True]

    monkeypatch.setattr(
        gfql_unified_module,
        "_execute_single_hop_grouped_aggregate_fast_path",
        lambda *_a, **_kw: None,
    )
    generic_res = g.gfql(query, engine="pandas")._nodes

    pd.testing.assert_frame_equal(fast_res, generic_res)
    assert int(fast_res.loc[fast_res["grp"] == "g1", "min_v"].iloc[0]) == BIG_I64
    assert int(fast_res.loc[fast_res["grp"] == "g1", "max_v"].iloc[0]) == MAX_I64
    assert int(fast_res.loc[fast_res["grp"] == "g1", "max_u"].iloc[0]) == BIG_U64
    assert int(fast_res.loc[fast_res["grp"].isna(), "min_v"].iloc[0]) == NEG_BIG_I64
    assert pd.isna(fast_res.loc[fast_res["grp"].isna(), "min_opt"].iloc[0])


# ---------------------------------------------------------------------------
# 5. Route 4: gfql_unified.py OPTIONAL MATCH + join_apply + Polars parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("engine", ["pandas", "polars", "polars_lazy"])
def test_optional_match_with_required_filter_fanout_and_disconnected_target(engine: str) -> None:
    if engine.startswith("polars"):
        pl = pytest.importorskip("polars")

    nodes_pdf = pd.DataFrame(
        {
            "id": ["a1", "a2", "a3", "b1", "b2", "b3"],
            "kind": ["src", "src", "src", "dst", "dst", "dst"],
            "active": [True, True, False, True, True, True],
            "big_i": pd.Series([1, 2, 3, BIG_I64, NEG_BIG_I64, MAX_I64], dtype="int64"),
            "big_u": pd.Series([1, 2, 3, BIG_U64, BIG_U64 - 2, 99], dtype="uint64"),
        }
    )
    # a1 has 2 matching targets (fanout), a2 is active but disconnected, a3 rejected by required WHERE,
    # b3 is rejected by optional edge filter (keep=False).
    edges_pdf = pd.DataFrame(
        {
            "s": ["a1", "a1", "a2", "a3"],
            "d": ["b1", "b2", "b3", "b1"],
            "keep": [True, True, False, True],
        }
    )
    query = (
        "MATCH (a) WHERE a.kind = 'src' AND a.active = true "
        "OPTIONAL MATCH (a)-[e]->(b) WHERE e.keep = true "
        "RETURN a.id AS aid, b.id AS bid, b.big_i AS bi, b.big_u AS bu "
        "ORDER BY aid, bid"
    )

    if engine == "pandas":
        g = graphistry.nodes(nodes_pdf, "id").edges(edges_pdf, "s", "d")
        res_df = g.gfql(query, engine="pandas")._nodes
        rows_out = [
            (r["aid"], None if pd.isna(r["bid"]) else r["bid"], None if pd.isna(r["bi"]) else int(r["bi"]), None if pd.isna(r["bu"]) else int(r["bu"]))
            for _, r in res_df.iterrows()
        ]
    else:
        nodes_pl = pl.from_pandas(nodes_pdf)
        edges_pl = pl.from_pandas(edges_pdf)
        if engine == "polars_lazy":
            nodes_pl = nodes_pl.lazy()
            edges_pl = edges_pl.lazy()
        g = graphistry.nodes(nodes_pl, "id").edges(edges_pl, "s", "d")
        res = g.gfql(query, engine="polars")._nodes
        if isinstance(res, pl.LazyFrame):
            res = res.collect()
        rows_out = [
            (r["aid"], r["bid"], r["bi"], r["bu"])
            for r in res.iter_rows(named=True)
        ]

    assert rows_out == [
        ("a1", "b1", BIG_I64, BIG_U64),
        ("a1", "b2", NEG_BIG_I64, BIG_U64 - 2),
        ("a2", None, None, None),
    ]


def test_join_apply_left_preserves_wide_integers_on_pandas() -> None:
    nodes = pd.DataFrame(
        {
            "id": ["a", "b", "c"],
            "pay": pd.Series([BIG_I64, NEG_BIG_I64, SMALL_I64], dtype="int64"),
            "upay": pd.Series([BIG_U64, BIG_U64 - 2, 7], dtype="uint64"),
        }
    )
    g = graphistry.nodes(nodes, "id")
    res = g.gfql(
        [
            rows(),
            with_([("id", "id"), ("n", "id")], extend=True),
            join_apply(
                binding_ops=[{"type": "Node", "filter_dict": {"id": ["a", "c"]}, "name": "n"}],
                join_aliases=["n"],
                how="left",
            ),
        ],
        engine="pandas",
    )._nodes

    by_id = res.set_index("id")
    assert str(res["n.pay"].dtype) == "Int64"
    assert str(res["n.upay"].dtype) == "UInt64"
    assert int(by_id.loc["a", "n.pay"]) == BIG_I64
    assert pd.isna(by_id.loc["b", "n.pay"])
    assert int(by_id.loc["c", "n.pay"]) == SMALL_I64
    assert int(by_id.loc["a", "n.upay"]) == BIG_U64
    assert pd.isna(by_id.loc["b", "n.upay"])
