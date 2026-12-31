"""Relationship type alternation on edge tables with label flags."""
from collections import Counter
from typing import Counter as CounterT, Dict, List, Optional, Tuple

import pandas as pd
import pytest

import graphistry
from graphistry.plotter import Plotter
from graphistry.compute.exceptions import GFQLSchemaError, GFQLValidationError
from graphistry.compute.gfql_validate import gfql_validate


def _graph(mode: str, mixed: bool = False) -> Plotter:
    nodes = pd.DataFrame({"id": [1, 2, 3, 4, 5, 6]})
    edges = pd.DataFrame({
        "s": [1] * 5, "d": [2, 3, 4, 5, 6],
        "label__R": pd.array([True, False, True, None, False], dtype="boolean"),
        "label__S": pd.array([None, True, True, None, False], dtype="boolean"),
        "active": [True, True, False, True, True],
    })
    if mixed:
        edges["type"] = ["Q", "Q", "Q", "S", "R"]
    if mode == "pandas":
        graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
        assert isinstance(graph, Plotter)
        return graph
    pl = pytest.importorskip("polars")
    n, e = pl.from_pandas(nodes), pl.from_pandas(edges)
    graph = graphistry.nodes(n.lazy() if mode == "lazy" else n, "id").edges(
        e.lazy() if mode == "lazy" else e, "s", "d"
    )
    assert isinstance(graph, Plotter)
    return graph


@pytest.mark.parametrize("mode", ["pandas", "polars", "lazy"])
@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("pattern", [":R|S", ":S|R", ":R|S {active: true}"])
def test_relationship_alternation(mode: str, mixed: bool, pattern: str) -> None:
    graph = _graph(mode, mixed)
    result = graph.gfql(
        f"MATCH (a)-[{pattern}]->(b) RETURN b.id AS v ORDER BY v",
        engine="pandas" if mode == "pandas" else "polars",
    )._nodes
    if mode == "lazy" and isinstance(result, pytest.importorskip("polars").LazyFrame):
        result = result.collect()
    expected = [5, 6] if mixed else ([2, 3] if "active" in pattern else [2, 3, 4])
    assert result["v"].to_list() == expected


def test_alternation_strict_missing_label() -> None:
    graph = _graph("pandas")
    query = "MATCH (a)-[:R|Missing]->(b) RETURN b.id AS v ORDER BY v"
    assert graph.gfql(query, strict="quiet")._nodes["v"].tolist() == [2, 4]
    with pytest.raises((GFQLSchemaError, GFQLValidationError)):
        gfql_validate(graph, query, strict="strict")
    with pytest.raises((GFQLSchemaError, GFQLValidationError)):
        graph.gfql(query, strict="strict")


_N = None
_SHAPE_EDGES: Dict[str, List[Tuple[int, int, Optional[bool], Optional[bool]]]] = {
    "A": [(1, 2, True, False), (2, 3, False, True), (3, 1, True, True), (1, 3, False, False), (2, 2, True, False)],
    "B": [(1, 2, True, _N), (1, 2, _N, True), (2, 1, False, False), (3, 3, True, True)],
}
_PAIR = " RETURN a.id AS x, b.id AS y"
_A_ANY = [(1, 2), (2, 3), (3, 1), (2, 2)]
_B_ANY = [(1, 2), (1, 2), (3, 3)]
_ZEROS = [(1, 1), (2, 2), (3, 3), (4, 4)]
_Bag = List[Tuple[int, int]]
_SHAPES: Dict[str, Tuple[str, _Bag, _Bag]] = {
    "reverse": ("MATCH (a)<-[:R|S]-(b)", [(2, 1), (3, 2), (1, 3), (2, 2)], [(2, 1), (2, 1), (3, 3)]),
    "undirected": (
        "MATCH (a)-[:R|S]-(b)",
        [(1, 2), (2, 1), (2, 3), (3, 2), (3, 1), (1, 3), (2, 2)],
        [(1, 2), (2, 1), (1, 2), (2, 1), (3, 3)],
    ),
    "duplicate": ("MATCH (a)-[:R|R]->(b)", [(1, 2), (3, 1), (2, 2)], [(1, 2), (3, 3)]),
    "one_or_two": ("MATCH (a)-[:R|S*1..2]->(b)", _A_ANY + [(1, 3), (1, 2), (2, 1), (3, 2), (2, 3)], _B_ANY),
    "zero_or_one": ("MATCH (a)-[:R|S*0..1]->(b)", _ZEROS + _A_ANY, _ZEROS + _B_ANY),
    "property_in": ("MATCH (a)-[r]->(b) WHERE r.type IN ['R', 'S']", _A_ANY, _B_ANY),
}


def _shape_graph(mode: str, which: str) -> Plotter:
    rows = _SHAPE_EDGES[which]
    nodes = pd.DataFrame({"id": [1, 2, 3, 4]})
    edges = pd.DataFrame({
        "s": [r[0] for r in rows], "d": [r[1] for r in rows],
        "label__R": pd.array([r[2] for r in rows], dtype="boolean"),
        "label__S": pd.array([r[3] for r in rows], dtype="boolean"),
    })
    if mode == "pandas":
        graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    else:
        pl = pytest.importorskip("polars")
        n, e = pl.from_pandas(nodes), pl.from_pandas(edges)
        graph = graphistry.nodes(n.lazy() if mode == "lazy" else n, "id").edges(
            e.lazy() if mode == "lazy" else e, "s", "d"
        )
    assert isinstance(graph, Plotter)
    return graph


def _pairs(graph: Plotter, query: str, mode: str, **options: str) -> "CounterT[Tuple[int, int]]":
    out = graph.gfql(query + _PAIR, engine="pandas" if mode == "pandas" else "polars", **options)._nodes
    if mode != "pandas" and isinstance(out, pytest.importorskip("polars").LazyFrame):
        out = out.collect()
    return Counter(zip(out["x"].to_list(), out["y"].to_list()))


@pytest.mark.parametrize("mode", ["pandas", "polars", "lazy"])
@pytest.mark.parametrize("which", ["A", "B"])
@pytest.mark.parametrize("shape", sorted(_SHAPES))
def test_alternation_sibling_shapes(mode: str, which: str, shape: str) -> None:
    query, on_a, on_b = _SHAPES[shape]
    assert _pairs(_shape_graph(mode, which), query, mode) == Counter(on_a if which == "A" else on_b)


@pytest.mark.parametrize("mode", ["pandas", "polars", "lazy"])
def test_alternation_unknown_types_only(mode: str) -> None:
    graph = _shape_graph(mode, "A")
    assert not _pairs(graph, "MATCH (a)-[:Z|Y]->(b)", mode, strict="quiet")
    assert _pairs(graph, "MATCH (a)-[:R|S]->(b)", mode, strict="quiet") == Counter(_A_ANY)


@pytest.mark.parametrize("mode", ["pandas", "polars"])
@pytest.mark.parametrize("which", ["A", "B"])
def test_alternation_with_forced_resident_indexes(mode: str, which: str) -> None:
    graph = _shape_graph(mode, which).gfql_index_all(engine=mode)
    for seed in (1, 3):
        want = Counter(p for p in (_A_ANY if which == "A" else _B_ANY) if p[0] == seed)
        assert _pairs(graph, f"MATCH (a {{id: {seed}}})-[:R|S]->(b)", mode, index_policy="force") == want


@pytest.mark.parametrize("mode", ["pandas", "polars"])
def test_type_membership_without_flag_columns_warns_once(mode: str) -> None:
    import warnings

    nodes = pd.DataFrame({"id": [1, 2, 3]})
    edges = pd.DataFrame({"s": [1, 2], "d": [2, 3]})
    if mode == "pandas":
        graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    else:
        pl = pytest.importorskip("polars")
        graph = graphistry.nodes(pl.from_pandas(nodes), "id").edges(pl.from_pandas(edges), "s", "d")
    assert isinstance(graph, Plotter)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = graph.gfql("MATCH (a)-[:X|Y|Z]->(b) RETURN b.id AS v", engine=mode)._nodes
    assert len(out) == 0
    absent = [str(w.message) for w in caught if "absent" in str(w.message)]
    assert len(absent) <= 1, absent


@pytest.mark.parametrize("mode", ["pandas", "polars", "lazy"])
def test_strict_missing_label_error_names_missing_label(mode: str) -> None:
    graph = _graph(mode)
    engine = "pandas" if mode == "pandas" else "polars"
    with pytest.raises(GFQLSchemaError) as exc_info:
        graph.gfql("MATCH (a)-[r:R|S|Z]->(b) RETURN b.id AS v", engine=engine, strict="strict")
    msg = str(exc_info.value)
    assert "Z" in msg and "label__Z" in msg, msg
    assert 'Column "type"' not in msg and "IsIn" not in msg, msg

    # Single missing label control also reports label Z cleanly.
    with pytest.raises(GFQLSchemaError) as single_exc:
        graph.gfql("MATCH (a)-[r:Z]->(b) RETURN b.id AS v", engine=engine, strict="strict")
    assert "Z" in str(single_exc.value) and "IsIn" not in str(single_exc.value)


@pytest.mark.parametrize("mode", ["pandas", "polars", "lazy"])
@pytest.mark.parametrize("strict", ["strict", "warn", "quiet"])
def test_bound_schema_absent_label_in_alternation(mode: str, strict: str) -> None:
    from graphistry.schema import EdgeType, GraphSchema, NodeType

    nodes = pd.DataFrame({"id": [1, 2, 3, 4], "label__P": [True, True, False, False], "label__Q": [False, False, True, True]})
    edges = pd.DataFrame({
        "s": [1, 1, 2, 2],
        "d": [3, 4, 3, 4],
        "label__R": [True, False, True, False],
        "label__S": [False, True, True, False],
    })
    if mode == "pandas":
        base = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    else:
        pl = pytest.importorskip("polars")
        n, e = pl.from_pandas(nodes), pl.from_pandas(edges)
        base = graphistry.nodes(n.lazy() if mode == "lazy" else n, "id").edges(
            e.lazy() if mode == "lazy" else e, "s", "d"
        )
    schema = GraphSchema(
        node_types=[NodeType("P"), NodeType("Q")],
        edge_types=[EdgeType("R", "P", "Q"), EdgeType("S", "P", "Q")],
        strict=False,
    )
    graph = base.bind(schema=schema)
    assert isinstance(graph, Plotter)
    engine = "pandas" if mode == "pandas" else "polars"

    # Declared labels match all 3 rows.
    out = graph.gfql("MATCH (a)-[:R|S]->(b) RETURN a.id AS x, b.id AS y ORDER BY x, y", engine=engine, strict=strict)._nodes
    if mode == "lazy" and isinstance(out, pytest.importorskip("polars").LazyFrame):
        out = out.collect()
    assert list(zip(out["x"].to_list(), out["y"].to_list())) == [(1, 3), (1, 4), (2, 3)]

    # Undeclared typo raises consistently under strict/warn/quiet for single, partial, and all-unknown alternation.
    for query in (
        "MATCH (a)-[:Zz]->(b) RETURN a.id AS x, b.id AS y",
        "MATCH (a)-[:R|Zz]->(b) RETURN a.id AS x, b.id AS y",
        "MATCH (a)-[:Zz|Yy]->(b) RETURN a.id AS x, b.id AS y",
    ):
        with pytest.raises(GFQLSchemaError) as exc_info:
            graph.gfql(query, engine=engine, strict=strict)
        msg = str(exc_info.value)
        assert "Zz" in msg or "label__Zz" in msg, msg

    # Declared-in-schema but absent-in-subgraph label stays lenient under warn/quiet and raises under strict.
    wide_schema = GraphSchema(
        node_types=[NodeType("P"), NodeType("Q")],
        edge_types=[EdgeType("R", "P", "Q"), EdgeType("S", "P", "Q"), EdgeType("T", "P", "Q")],
        strict=False,
    )
    wide_graph = base.bind(schema=wide_schema)
    assert isinstance(wide_graph, Plotter)
    q_narrow = "MATCH (a)-[:R|T]->(b) RETURN a.id AS x, b.id AS y ORDER BY x, y"
    if strict == "strict":
        with pytest.raises(GFQLSchemaError) as exc_info:
            wide_graph.gfql(q_narrow, engine=engine, strict=strict)
        assert "T" in str(exc_info.value)
    else:
        out_narrow = wide_graph.gfql(q_narrow, engine=engine, strict=strict)._nodes
        if mode == "lazy" and isinstance(out_narrow, pytest.importorskip("polars").LazyFrame):
            out_narrow = out_narrow.collect()
        assert list(zip(out_narrow["x"].to_list(), out_narrow["y"].to_list())) == [(1, 3), (2, 3)]


@pytest.mark.parametrize("mode", ["pandas", "polars", "lazy"])
def test_integer_flag_columns_and_non_truthy_two(mode: str) -> None:
    nodes = pd.DataFrame({"id": [1, 2, 3, 4, 5, 6]})
    edges = pd.DataFrame({
        "s": [1, 1, 1, 1, 1],
        "d": [2, 3, 4, 5, 6],
        "label__R": [1, 0, 1, 0, 0],
        "label__S": [0, 1, 1, 0, 2],
    })
    if mode == "pandas":
        graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    else:
        pl = pytest.importorskip("polars")
        n, e = pl.from_pandas(nodes), pl.from_pandas(edges)
        graph = graphistry.nodes(n.lazy() if mode == "lazy" else n, "id").edges(
            e.lazy() if mode == "lazy" else e, "s", "d"
        )
    assert isinstance(graph, Plotter)
    out = graph.gfql(
        "MATCH (a)-[:R|S]->(b) RETURN b.id AS v ORDER BY v",
        engine="pandas" if mode == "pandas" else "polars",
    )._nodes
    if mode == "lazy" and isinstance(out, pytest.importorskip("polars").LazyFrame):
        out = out.collect()
    assert out["v"].to_list() == [2, 3, 4]


def test_cudf_boolean_with_null_and_integer_flags_parity() -> None:
    cudf = pytest.importorskip("cudf")
    pl = pytest.importorskip("polars")
    from graphistry.compute.ast import is_in, n
    from graphistry.compute.filter_by_dict import filter_by_dict

    # Integer 0/1 flags with value 2 must not raise ArrowTypeError and must not treat 2 as truthy.
    pdf_int = pd.DataFrame({
        "s": [1, 2, 3, 1, 2],
        "d": [2, 3, 1, 3, 1],
        "label__R": [1, 0, 1, 0, 0],
        "label__S": [0, 1, 1, 0, 2],
    })
    gdf_int = cudf.from_pandas(pdf_int)
    want_int = filter_by_dict(pdf_int, {"type": is_in(["R", "S"])}, engine="pandas").index.tolist()
    got_int = filter_by_dict(gdf_int, {"type": is_in(["R", "S"])}, engine="cudf").to_pandas().index.tolist()
    assert want_int == [0, 1, 2]
    assert got_int == want_int

    # End-to-end Cypher parity across bool-with-null and int 0/1/2 flags on cuDF vs pandas and Polars.
    nodes_pd = pd.DataFrame({
        "id": [1, 2, 3, 4],
        "label__P": [True, False, True, False],
        "label__Q": [False, True, True, False],
    })
    edges_bool_pd = pd.DataFrame({
        "s": [1, 2, 3, 1, 2],
        "d": [2, 3, 1, 3, 2],
        "label__R": pd.array([True, False, True, None, False], dtype="boolean"),
        "label__S": pd.array([None, True, True, None, False], dtype="boolean"),
    })
    for edges_pd in (edges_bool_pd, pdf_int):
        g_pd = graphistry.nodes(nodes_pd, "id").edges(edges_pd, "s", "d")
        g_pl = graphistry.nodes(pl.from_pandas(nodes_pd), "id").edges(pl.from_pandas(edges_pd), "s", "d")
        g_cd = graphistry.nodes(cudf.from_pandas(nodes_pd), "id").edges(cudf.from_pandas(edges_pd), "s", "d")
        assert isinstance(g_pd, Plotter) and isinstance(g_pl, Plotter) and isinstance(g_cd, Plotter)
        for query in (
            "MATCH (a)-[:R|S]->(b) RETURN a.id AS x, b.id AS y",
            "MATCH (a)-[:R|S*1..2]->(b) RETURN a.id AS x, b.id AS y",
            "MATCH (a)-[:R|S]-(b) RETURN a.id AS x, b.id AS y",
            "MATCH (a)-[:R|S]->(m)-[:R|S]->(b) RETURN a.id AS x, b.id AS y",
            "MATCH (a)-[:R|S]->(b) RETURN count(*) AS c",
        ):
            r_pd = g_pd.gfql(query, engine="pandas")._nodes
            r_pl = g_pl.gfql(query, engine="polars")._nodes
            r_cd = g_cd.gfql(query, engine="cudf")._nodes.to_pandas()
            if "c" in r_pd.columns:
                assert r_cd["c"].tolist() == r_pd["c"].tolist() == r_pl["c"].to_list(), query
            else:
                want_pairs = Counter(zip(r_pd["x"].tolist(), r_pd["y"].tolist()))
                assert Counter(zip(r_cd["x"].tolist(), r_cd["y"].tolist())) == want_pairs, query
                assert Counter(zip(r_pl["x"].to_list(), r_pl["y"].to_list())) == want_pairs, query

    # cuDF node filters and direct helpers parity (filter_nodes_by_dict, filter_edges_by_dict, hop).
    g_cd_bool = graphistry.nodes(cudf.from_pandas(nodes_pd), "id").edges(cudf.from_pandas(edges_bool_pd), "s", "d")
    assert isinstance(g_cd_bool, Plotter)
    assert sorted(
        g_cd_bool.gfql("MATCH (a) WHERE a.type IN ['P', 'Q'] RETURN a.id AS id", engine="cudf")._nodes.to_pandas()["id"].tolist()
    ) == [1, 2, 3]
    assert sorted(
        g_cd_bool.gfql([n({"type": is_in(["P", "Q"])})], engine="cudf")._nodes.to_pandas()["id"].tolist()
    ) == [1, 2, 3]
    assert sorted(
        g_cd_bool.filter_nodes_by_dict({"type": is_in(["P", "Q"])}, engine="cudf")._nodes.to_pandas()["id"].tolist()
    ) == [1, 2, 3]
    assert sorted(
        g_cd_bool.filter_edges_by_dict({"type": is_in(["R", "S"])}, engine="cudf")._edges.to_pandas()["d"].tolist()
    ) == [1, 2, 3]
    hopped_cd = g_cd_bool.hop(cudf.DataFrame({"id": [1]}), hops=1, edge_match={"type": is_in(["R", "S"])}, engine="cudf")
    assert sorted(hopped_cd._edges.to_pandas()["d"].tolist()) == [2]


@pytest.mark.parametrize("mode", ["pandas", "polars", "lazy"])
def test_node_filters_direct_helpers_and_boundary_non_goals(mode: str) -> None:
    import warnings
    from graphistry.compute.ast import is_in, n

    nodes = pd.DataFrame({
        "id": [1, 2, 3, 4],
        "label__P": [True, False, True, False],
        "label__Q": [False, True, True, False],
    })
    edges = pd.DataFrame({
        "s": [1, 1, 2, 3],
        "d": [2, 3, 4, 4],
        "label__R": [True, False, True, False],
        "label__S": [False, True, True, False],
    })
    engine = "pandas" if mode == "pandas" else "polars"
    if mode == "pandas":
        g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    else:
        pl = pytest.importorskip("polars")
        nf, ef = pl.from_pandas(nodes), pl.from_pandas(edges)
        g = graphistry.nodes(nf.lazy() if mode == "lazy" else nf, "id").edges(
            ef.lazy() if mode == "lazy" else ef, "s", "d"
        )
    assert isinstance(g, Plotter)

    def _ids(frame: object, col: str) -> List[int]:
        if mode == "lazy":
            pl = pytest.importorskip("polars")
            if isinstance(frame, pl.LazyFrame):
                frame = frame.collect()
        return sorted(frame[col].to_list())  # type: ignore[index]

    assert _ids(g.gfql("MATCH (a) WHERE a.type IN ['P', 'Q'] RETURN a.id AS id ORDER BY id", engine=engine)._nodes, "id") == [1, 2, 3]
    assert _ids(g.gfql([n({"type": is_in(["P", "Q"])})], engine=engine)._nodes, "id") == [1, 2, 3]
    assert _ids(g.filter_nodes_by_dict({"type": is_in(["P", "Q"])}, engine=engine)._nodes, "id") == [1, 2, 3]
    assert _ids(g.filter_edges_by_dict({"type": is_in(["R", "S"])}, engine=engine)._edges, "d") == [2, 3, 4]
    if mode != "lazy":
        seed_df = pd.DataFrame({"id": [1]}) if mode == "pandas" else pytest.importorskip("polars").DataFrame({"id": [1]})
        hopped = g.hop(seed_df, hops=1, edge_match={"type": is_in(["R", "S"])}, engine=engine)
        assert _ids(hopped._edges, "d") == [2, 3]

    # RETURN type(r) remains null on pandas flag-only tables and unsupported on Polars.
    if mode == "pandas":
        ret_type = g.gfql("MATCH (a)-[r:R|S]->(b) RETURN type(r) AS t", engine=engine)._nodes
        assert len(ret_type) == 3 and all(v is None or pd.isna(v) for v in ret_type["t"].to_list())
    else:
        with pytest.raises(NotImplementedError):
            g.gfql("MATCH (a)-[r:R|S]->(b) RETURN type(r) AS t", engine=engine)

    # Mixed known flag + missing label under warn emits at most one absent-label warning (no duplicate).
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        mixed_out = g.gfql("MATCH (a)-[:R|Missing]->(b) RETURN b.id AS d", engine=engine, strict="warn")._nodes
    assert _ids(mixed_out, "d") == [2, 4]
    absent_msgs = [str(w.message) for w in caught if "Missing" in str(w.message)]
    assert len(absent_msgs) == 1, absent_msgs

    # Boundary non-goals still raise E301 unscoped.
    with pytest.raises(GFQLSchemaError):
        g.filter_edges_by_dict({"type": ["R", "S"]}, engine=engine)
    with pytest.raises(GFQLSchemaError):
        g.filter_edges_by_dict({"labels": is_in(["R", "S"])}, engine=engine)
    with pytest.raises(GFQLSchemaError):
        g.filter_edges_by_dict({"type": is_in(["R", 1])}, engine=engine)


def test_type_flag_columns_accepts_non_iterable_container() -> None:
    from graphistry.compute.ast import is_in
    from graphistry.compute.filter_by_dict import type_flag_columns

    class MembershipOnlyContainer:
        def __init__(self, items: Tuple[str, ...]) -> None:
            self._items = frozenset(items)
            self.checks: List[object] = []

        def __contains__(self, item: object) -> bool:
            self.checks.append(item)
            return item in self._items

    container = MembershipOnlyContainer(("label__R", "label__S"))
    assert type_flag_columns(container, is_in(["R", "S"])) == ["label__R", "label__S"]
    assert "type" in container.checks and "label__R" in container.checks and "label__S" in container.checks


def test_indexed_property_with_alternation_and_collect_all_strict() -> None:
    from graphistry.compute.ast import e_forward, is_in, n
    from graphistry.compute.validate.validate_schema import validate_chain_schema

    graph = _graph("pandas").gfql_index_all(engine="pandas")
    assert isinstance(graph, Plotter)
    out = graph.gfql(
        "MATCH (a)-[:R|S {active: true}]->(b) RETURN b.id AS v ORDER BY v",
        engine="pandas",
        strict="strict",
    )._nodes
    assert out["v"].tolist() == [2, 3]

    errs = validate_chain_schema(
        graph,
        [n(), e_forward(edge_match={"type": is_in(["R", "S", "Z"])}), n()],
        collect_all=True,
    )
    assert errs is not None and len(errs) == 1
    assert "Z" in str(errs[0]) and "label__Z" in str(errs[0])
    assert 'Column "type"' not in str(errs[0]) and "IsIn" not in str(errs[0])
