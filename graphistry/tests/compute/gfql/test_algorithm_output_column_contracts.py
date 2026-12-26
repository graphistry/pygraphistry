"""The backend's result, declared schema, and Cypher projection share one name."""

from importlib.metadata import PackageNotFoundError, version

import pandas as pd
import pytest

from graphistry.compute.gfql.call.validation import SAFELIST_V1, validate_call_params
from graphistry.compute.gfql.schema_effects import (
    schema_effect_for_call,
    schema_effect_for_procedure_output,
)
from graphistry.plugins.graphblas import compute_algs as graphblas_algs
from graphistry.plugins.graphblas._registry import (
    algorithm_output_columns as graphblas_output_columns,
    algorithm_result_kind as graphblas_result_kind,
)
from graphistry.plugins.igraph import compute_algs as igraph_algs
from graphistry.plugins.networkit import compute_algs as networkit_algs
from graphistry.plugins.networkit._registry import NETWORKIT_REGISTRY
from graphistry.plugins.cugraph import node_compute_algs_to_attr as cugraph_node_algs


ALGORITHM_CASES = [
    # These two igraph methods return a graph, not a node score/label column.
    *(("compute_igraph", "igraph", alg, alg) for alg in dict.fromkeys(igraph_algs) if alg not in {"spanning_tree", "gomory_hu_tree"}),
    *(("compute_cugraph", "cugraph", alg, alg) for alg in cugraph_node_algs),
    ("compute_scipy", "scipy", "pagerank", "pagerank"),
    *(
        ("compute_graphblas", "graphblas", alg, output)
        for alg in graphblas_algs
        if graphblas_result_kind(alg) in {"node", "edge"}
        for output in graphblas_output_columns(alg)
    ),
    *(
        ("compute_networkit", "networkit", alg, alg)
        for alg in networkit_algs
        if NETWORKIT_REGISTRY[alg].row_kind in {"node", "edge"}
    ),
    *(("compute_pagerank", backend, "pagerank", "pagerank") for backend in ("igraph", "scipy", "graphblas", "networkit", "cugraph")),
]
RUNTIME_CASES = [
    (backend, function, algorithm, backend)
    for function, backend, algorithm, _default_name in ALGORITHM_CASES
    if function not in {"compute_cugraph", "compute_pagerank"}
    and (
        function != "compute_networkit"
        or algorithm in {"betweenness", "connected_components", "degree_centrality", "pagerank"}
    )
    and not (
        (function == "compute_graphblas" and graphblas_result_kind(algorithm) == "edge")
        or (function == "compute_networkit" and NETWORKIT_REGISTRY[algorithm].row_kind == "edge")
    )
    and not (
        function == "compute_graphblas"
        and len(graphblas_output_columns(algorithm)) > 1
    )
]
RUNTIME_CASES.extend(
    ("dispatch", "compute_pagerank", "pagerank", backend)
    for backend in ("igraph", "scipy", "graphblas", "networkit")
)


# What each GraphBLAS algorithm needs beyond the graph, for the runtime cases below.
_SET = {"S": ["a"]}
_PAIR = {"source": "a", "target": "b"}
_COMMUNITIES = {"partition": [["a", "b"], ["c"]]}
GRAPHBLAS_REQUIRED_PARAMS = {
    "ancestors": {"source": "a"}, "bellman_ford_path": _PAIR, "bellman_ford_path_length": _PAIR, "bfs_layers": {"sources": "a"},
    "boundary_expansion": _SET, "common_neighbors": {"u": "a", "v": "b"}, "conductance": _SET, "cut_size": _SET,
    "descendants": {"source": "a"}, "descendants_at_distance": {"source": "a", "distance": 1}, "edge_expansion": _SET,
    "efficiency": {"u": "a", "v": "b"}, "has_path": _PAIR, "inter_community_edges": _COMMUNITIES,
    "intra_community_edges": _COMMUNITIES, "is_dominating_set": {"nbunch": ["a"]}, "is_isolate": {"n": "a"},
    "is_k_regular": {"k": 2}, "is_simple_path": {"nodes": ["a", "b"]}, "lowest_common_ancestor": {"node1": "b", "node2": "c"},
    "mixing_expansion": _SET, "mutual_weight": {"u": "a", "v": "b"}, "node_boundary": {"nbunch1": ["a"]},
    "node_connected_component": {"n": "a"}, "node_expansion": _SET, "normalized_cut_size": _SET,
    "personalized_pagerank": {"personalization": {"a": 1.0}}, "single_source_bellman_ford_path_length": {"source": "a"},
    "single_source_shortest_path_length": {"source": "a"}, "single_target_shortest_path_length": {"target": "a"},
    "volume": _SET,
}
GRAPHBLAS_DIRECTED_ONLY = {"lowest_common_ancestor", "overall_reciprocity", "reciprocity"}


@pytest.mark.parametrize("function,backend,algorithm,default_name", ALGORITHM_CASES)
@pytest.mark.parametrize(
    "explicit_name,include_out_col",
    [(None, False), (None, True), ("rank_custom", True)],
)
def test_algorithm_schema_and_cypher_names_match(function, backend, algorithm, default_name, explicit_name, include_out_col):
    """Cover every safelisted CPU algorithm and both default/named output columns."""
    if function == "compute_graphblas":
        output_columns = graphblas_output_columns(algorithm)
        if len(output_columns) > 1 and explicit_name is not None:
            pytest.skip("multi-output GraphBLAS algorithms reject out_col")
    params = {"out_col": explicit_name} if include_out_col else {}
    if function == "compute_pagerank":
        params["backend"] = backend
    else:
        params["alg"] = algorithm
    validate_call_params(function, params)

    expected = default_name if explicit_name is None else explicit_name
    row_kind = "edge" if (
        (function == "compute_networkit" and NETWORKIT_REGISTRY[algorithm].row_kind == "edge")
        or (function == "compute_graphblas" and graphblas_result_kind(algorithm) == "edge")
    ) else "node"
    schema_key = "adds_edge_cols" if row_kind == "edge" else "adds_node_cols"
    additions = SAFELIST_V1[function]["schema_effects"][schema_key]
    safelist_columns = additions(params) if callable(additions) else additions
    call_effect = schema_effect_for_call(function, params)
    procedure_effect = schema_effect_for_procedure_output(
        backend=backend,
        algorithm=algorithm,
        row_kind=row_kind,
        value_columns=[expected],
    )
    assert expected in safelist_columns
    assert call_effect is not None
    call_columns = call_effect.adds_edge_properties if row_kind == "edge" else call_effect.adds_node_properties
    assert expected in call_columns
    if procedure_effect is None:
        pytest.skip("GFQL procedure schema does not declare this backend algorithm output")
    assert procedure_effect is not None
    procedure_columns = (
        procedure_effect.adds_edge_properties
        if row_kind == "edge"
        else procedure_effect.adds_node_properties
    )
    assert expected in procedure_columns


@pytest.mark.parametrize(
    "backend,method,algorithm,dependency",
    RUNTIME_CASES,
)
@pytest.mark.parametrize(
    "include_out_col,out_col",
    [(False, None), (True, None), (True, "rank_custom"), (True, "")],
)
def test_runtime_output_uses_same_default_or_explicit_name(backend, method, algorithm, dependency, include_out_col, out_col):
    if method == "compute_graphblas":
        pytest.importorskip("graphblas_algorithms")
    elif dependency == "graphblas":
        module = pytest.importorskip(dependency)
        if not hasattr(module, "Matrix"):
            pytest.skip("GraphBLAS runtime tests require the graphblas Matrix API")
    elif dependency == "networkit":
        module = pytest.importorskip(dependency)
        if not hasattr(module, "Graph"):
            pytest.skip("NetworKit runtime tests require the native Graph API")
    elif dependency == "scipy":
        try:
            version("scipy")
        except PackageNotFoundError:
            pytest.skip("SciPy runtime tests require the scipy distribution")
        pytest.importorskip(dependency)
    else:
        pytest.importorskip(dependency)
    import graphistry

    edges = pd.DataFrame({"src": ["a", "b", "c"], "dst": ["b", "c", "a"]})
    if algorithm == "lowest_common_ancestor":  # needs a DAG
        edges = pd.DataFrame({"src": ["a", "a"], "dst": ["b", "c"]})
    graph = graphistry.edges(edges, "src", "dst").materialize_nodes()
    rejects_empty = backend in {"scipy", "graphblas", "networkit"} or (
        backend == "dispatch" and dependency in {"scipy", "graphblas", "networkit"}
    )
    output_args = {"out_col": out_col} if include_out_col else {}
    directed = method == "compute_graphblas" and algorithm in GRAPHBLAS_DIRECTED_ONLY
    needs = {"params": GRAPHBLAS_REQUIRED_PARAMS[algorithm]} if (
        method == "compute_graphblas" and algorithm in GRAPHBLAS_REQUIRED_PARAMS) else {}
    if include_out_col and out_col == "" and rejects_empty:
        with pytest.raises(ValueError, match="out_col"):
            if backend == "dispatch":
                graph.compute_pagerank(backend=dependency, **output_args)
            else:
                getattr(graph, method)(algorithm, directed=directed, **needs, **output_args)
        return

    if backend == "dispatch":
        result = graph.compute_pagerank(backend=dependency, **output_args)
    else:
        result = getattr(graph, method)(algorithm, directed=directed, **needs, **output_args)

    assert result._nodes is not None
    preserves_empty = backend == "igraph" or (backend == "dispatch" and dependency == "igraph")
    output_name = "" if include_out_col and out_col == "" and preserves_empty else algorithm if out_col in (None, "") else out_col
    assert output_name in result._nodes.columns
    function = "compute_pagerank" if backend == "dispatch" else method
    params = {"backend": dependency} if backend == "dispatch" else {"alg": algorithm}
    if include_out_col:
        params["out_col"] = out_col
    declared = schema_effect_for_call(function, params)
    assert declared is not None
    assert output_name in declared.adds_node_properties
    if output_name == "":
        # Igraph historically writes the empty column name. It is not a valid
        # Cypher identifier, so the procedure-output schema omits it.
        return
    procedure = schema_effect_for_procedure_output(
        backend=backend,
        algorithm=algorithm,
        row_kind="node",
        value_columns=[output_name],
    )
    assert procedure is not None
    assert list(procedure.adds_node_properties) == [output_name]


@pytest.mark.parametrize(
    "selected_backend,raises",
    [("igraph", False), ("graphblas", True)],
)
def test_auto_dispatch_empty_name_uses_one_schema_rule(monkeypatch, selected_backend, raises):
    """Auto dispatch preserves the requested empty name regardless of selection."""
    pytest.importorskip(selected_backend)
    import graphistry
    import graphistry.plugins.dispatch as dispatch

    monkeypatch.setattr(dispatch, "_available_backends", lambda: (selected_backend,))
    params = {"backend": "auto", "out_col": ""}
    validate_call_params("compute_pagerank", params)
    additions = SAFELIST_V1["compute_pagerank"]["schema_effects"]["adds_node_cols"]
    assert additions(params) == [""]
    effect = schema_effect_for_call("compute_pagerank", params)
    assert effect is not None
    assert list(effect.adds_node_properties) == [""]

    edges = pd.DataFrame({"src": ["a", "b", "c"], "dst": ["b", "c", "a"]})
    graph = graphistry.edges(edges, "src", "dst").materialize_nodes()
    if raises:
        with pytest.raises(ValueError, match="out_col"):
            graph.compute_pagerank(backend="auto", out_col="")
    else:
        result = graph.compute_pagerank(backend="auto", out_col="")
        assert result._nodes is not None
        assert "" in result._nodes.columns
