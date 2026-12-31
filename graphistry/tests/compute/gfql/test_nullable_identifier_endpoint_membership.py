"""Exact nullable integer identifiers stay resolvable on the seeded one-hop fallback."""

import ast
import numpy as np
import pandas as pd
import pytest
from pathlib import Path

import graphistry
from graphistry.compute import e_forward, n, rows, select
from graphistry.tests.compute.gfql.routes.switch import ROUTES, routes_off


@pytest.mark.parametrize(
    "dtype,base,step",
    [
        ("Int64", 2**53, 1),
        ("UInt64", 2**63, 1),
        ("Int64", -(2**53), -1),
    ],
)
@pytest.mark.parametrize("seed_offset", [0, 1, 2])
@pytest.mark.parametrize("disable_routes", [False, True])
@pytest.mark.parametrize("node_null", [False, True])
def test_seeded_hop_preserves_exact_nullable_integer_ids(
    dtype, base, step, seed_offset, disable_routes, node_null
):
    def ids(values):
        return pd.array(np.asarray(values, dtype=object), dtype=dtype)

    neighbor = base + step
    node_ids = [None, neighbor, base] if node_null else [neighbor, base]
    node_values = [None, "neighbor", "base"] if node_null else ["neighbor", "base"]
    nodes = pd.DataFrame({"id": ids(node_ids), "value": node_values})
    edges = pd.DataFrame(
        {
            "s": ids([None, base, neighbor, base]),
            "d": ids([base, neighbor, base, None]),
        }
    )
    graph = (
        graphistry.nodes(nodes, "id")
        .edges(edges, "s", "d")
        .create_index("node_id", engine="pandas")
        .gfql_index_edges("both", engine="pandas")
    )
    seed = base + (seed_offset * step)
    query = [
        n({"id": seed}, name="a"),
        e_forward(),
        n(name="b"),
        rows(source="b"),
        select([("identifier", "b.id"), ("value", "b.value")]),
    ]

    with routes_off(ROUTES if disable_routes else ()):
        result = graph.gfql(query, engine="pandas")._nodes

    expected_value = (
        "neighbor" if seed_offset == 0 else "base" if seed_offset == 1 else None
    )
    expected_id = neighbor if seed_offset == 0 else base
    expected = (
        [] if seed_offset == 2 else [{"identifier": expected_id, "value": expected_value}]
    )
    assert result.to_dict("records") == expected
    if expected:
        assert str(result["identifier"].dtype) == dtype


@pytest.mark.parametrize("node_null", [False, True])
def test_shared_endpoint_pool_preserves_exact_ids_for_unseeded_and_multi_hop(node_null):
    base = 2**53
    neighbor = base + 1
    far = base + 2
    node_ids = [None, base, neighbor, far] if node_null else [base, neighbor, far]
    nodes = pd.DataFrame({"id": pd.array(node_ids, dtype="Int64")})
    edges = pd.DataFrame(
        {
            "s": pd.array([base, neighbor], dtype="Int64"),
            "d": pd.array([neighbor, far], dtype="Int64"),
        }
    )
    graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d")

    def edge_pairs(out):
        return set(zip(out._edges["s"].tolist(), out._edges["d"].tolist()))

    unseeded = graph.hop(hops=1, engine="pandas")
    seeded_two_hop = graph.hop(
        nodes=pd.DataFrame({"id": pd.array([base], dtype="Int64")}),
        hops=2,
        engine="pandas",
    )
    expected = {(base, neighbor), (neighbor, far)}
    assert edge_pairs(unseeded) == expected
    assert edge_pairs(seeded_two_hop) == expected
    for out in (unseeded, seeded_two_hop):
        assert str(out._edges["s"].dtype) == "Int64"
        assert str(out._edges["d"].dtype) == "Int64"


@pytest.mark.parametrize("node_null", [False, True])
@pytest.mark.parametrize(
    "direction,seed",
    [("reverse", 2**53 + 1), ("undirected", 2**53)],
)
def test_direct_hop_directions_keep_native_edge_ids_with_nullable_nodes(
    direction, seed, node_null
):
    base = 2**53
    neighbor = base + 1
    node_ids = [None, base, neighbor] if node_null else [base, neighbor]
    nodes = pd.DataFrame({"id": pd.array(node_ids, dtype="Int64")})
    edges = pd.DataFrame(
        {
            "s": pd.Series([base], dtype="int64"),
            "d": pd.Series([neighbor], dtype="int64"),
        }
    )
    graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    seed_nodes = pd.DataFrame({"id": pd.array([seed], dtype="Int64")})

    out = graph.hop(
        nodes=seed_nodes,
        hops=1,
        direction=direction,
        engine="pandas",
    )

    assert set(zip(out._edges["s"].tolist(), out._edges["d"].tolist())) == {
        (base, neighbor)
    }
    assert str(out._edges["s"].dtype) == "int64"
    assert str(out._edges["d"].dtype) == "int64"


@pytest.mark.parametrize("dtype,value", [("Int64", 2**53 + 1), ("UInt64", 2**63 + 1)])
def test_endpoint_membership_domain_accepts_abstract_cudf_engine(dtype, value):
    cudf = pytest.importorskip("cudf")
    from graphistry.Engine import Engine, EngineAbstract
    from graphistry.compute.endpoint_utils import endpoint_membership_domain
    from graphistry.compute.gfql.cudf_compat import cudf_version

    ids = cudf.Series([None, value], dtype=dtype)
    abstract = endpoint_membership_domain(ids, EngineAbstract.CUDF)
    concrete = endpoint_membership_domain(ids, Engine.CUDF)
    abstract_values = abstract.to_arrow().to_pylist()
    concrete_values = concrete.to_arrow().to_pylist()
    assert abstract_values == concrete_values
    if cudf_version() >= (26, 10):
        assert abstract_values == [value]
    else:
        assert abstract_values == [None, value]


@pytest.mark.parametrize("dtype,base", [("Int64", 2**53), ("UInt64", 2**63)])
def test_pandas_hop_rejects_dangling_nullable_integer_endpoint(dtype, base):
    # A null node ID must not let lossy coercion admit base + 2..
    def ids(values):
        return pd.array(values, dtype=dtype)

    nodes = pd.DataFrame({"id": ids([base, base + 1, None])})
    edges = pd.DataFrame({"s": ids([base, base]), "d": ids([base + 1, base + 2])})
    graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    seed = pd.DataFrame({"id": ids([base])})
    out = graph.hop(nodes=seed, hops=1, direction="forward", engine="pandas")
    assert list(zip(out._edges["s"].tolist(), out._edges["d"].tolist())) == [(base, base + 1)]
    assert sorted(out._nodes["id"].dropna().tolist()) == [base, base + 1]


def test_pandas_nullable_integer_probe_checks_absent_neighbour():
    from graphistry.compute.hop import _pandas_nullable_integer_isin_requires_null_filter

    _pandas_nullable_integer_isin_requires_null_filter.cache_clear()
    try:
        assert isinstance(_pandas_nullable_integer_isin_requires_null_filter(), bool)
    finally:
        _pandas_nullable_integer_isin_requires_null_filter.cache_clear()


def test_endpoint_isin_rhs_domains_are_sanitized_or_explicitly_safe():
    """Keep direct GFQL ``isin`` calls from bypassing endpoint null handling."""
    root = Path(__file__).resolve().parents[4]
    source_files = (
        "graphistry/compute/hop.py",
        "graphistry/compute/chain.py",
        "graphistry/compute/chain_fast_paths.py",
        "graphistry/compute/gfql_fast_paths.py",
        "graphistry/compute/chain_specializations/hotpaths.py",
    )
    # Exact RHS expressions with a documented invariant that makes null matching safe.
    safe_rhs = {
        ("graphistry/compute/hop.py", "candidates"): "pandas capability probe intentionally includes an NA RHS",
        ("graphistry/compute/hop.py", "visited"): "_domain_unique removes null IDs",
        ("graphistry/compute/hop.py", "valid_edge_series"): "edge identity membership, not endpoint IDs",
        ("graphistry/compute/hop.py", "seen_edge_ids"): "edge identity membership, not endpoint IDs",
        ("graphistry/compute/chain.py", "prev_ids"): "memoized endpoint_membership_domain result",
        ("graphistry/compute/chain.py", "next_ids"): "memoized endpoint_membership_domain result",
        ("graphistry/compute/chain.py", "step_edges[edge_id]"): "edge identity membership, not endpoint IDs",
        ("graphistry/compute/gfql_fast_paths.py", "unique_vals"): "pandas-only self-loop value probe",
        ("graphistry/compute/gfql_fast_paths.py", "present"): "pandas-only self-loop value probe",
        ("graphistry/compute/chain_specializations/hotpaths.py", "integer_column_isin_options(seed_nodes[seed_col], list(seed_val))"): "property filter values, not endpoint IDs",
    }
    safe_rhs_ast = {
        (relative, ast.dump(ast.parse(expression, mode="eval").body, include_attributes=False)): reason
        for (relative, expression), reason in safe_rhs.items()
    }
    violations = []

    def names(node):
        return {item.id for item in ast.walk(node) if isinstance(item, ast.Name)}

    def is_sanitizer(node):
        return any(
            isinstance(item, ast.Call)
            and (
                isinstance(item.func, ast.Name)
                and item.func.id in {"endpoint_membership_domain", "_endpoint_membership_domain"}
                or isinstance(item.func, ast.Attribute)
                and item.func.attr == "dropna"
            )
            for item in ast.walk(node)
        )

    def assigned_names(target):
        if isinstance(target, ast.Name):
            return {target.id}
        if isinstance(target, (ast.Tuple, ast.List)):
            return set().union(*(assigned_names(item) for item in target.elts))
        return set()

    def walk_scope(function):
        yield function
        for child in ast.iter_child_nodes(function):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            yield from walk_scope(child)

    for relative in source_files:
        source = (root / relative).read_text()
        tree = ast.parse(source)
        functions = [node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
        for function in functions:
            scope_nodes = list(walk_scope(function))
            sanitized = set()
            for item in scope_nodes:
                if isinstance(item, ast.Assign) and is_sanitizer(item.value):
                    for target in item.targets:
                        sanitized.update(assigned_names(target))
                elif isinstance(item, ast.AnnAssign) and item.value is not None and is_sanitizer(item.value):
                    sanitized.update(assigned_names(item.target))
            for call in scope_nodes:
                if not (
                    isinstance(call, ast.Call)
                    and isinstance(call.func, ast.Attribute)
                    and call.func.attr == "isin"
                    and isinstance(call.func.value, ast.expr)
                    and not (
                        isinstance(call.func.value, ast.Name)
                        and call.func.value.id in {"np", "xp"}
                    )
                    and call.args
                ):
                    continue
                rhs = call.args[0]
                expression = ast.get_source_segment(source, rhs) or ast.dump(rhs, include_attributes=False)
                rhs_names = names(rhs)
                safe = (
                    is_sanitizer(rhs)
                    or (bool(rhs_names) and rhs_names <= sanitized)
                    or isinstance(rhs, (ast.List, ast.Tuple, ast.Set))
                    or bool(safe_rhs_ast.get((relative, ast.dump(rhs, include_attributes=False))))
                )
                if not safe:
                    violations.append(f"{relative}:{call.lineno}: {expression}")

    assert not violations, "Unreviewed endpoint .isin RHS; sanitize or allowlist with a reason:\n" + "\n".join(violations)
