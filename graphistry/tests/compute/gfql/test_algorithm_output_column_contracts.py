"""The backend's result, declared schema, and Cypher projection share one name."""

import pandas as pd
import pytest

from graphistry.compute.gfql.call.validation import SAFELIST_V1, validate_call_params
from graphistry.compute.gfql.schema_effects import (
    schema_effect_for_call,
    schema_effect_for_procedure_output,
)
from graphistry.plugins.graphblas import compute_algs as graphblas_algs
from graphistry.plugins.igraph import compute_algs as igraph_algs
from graphistry.plugins.networkit import compute_algs as networkit_algs


ALGORITHM_CASES = [
    # These two igraph methods return a graph, not a node score/label column.
    *(("compute_igraph", "igraph", alg, alg) for alg in igraph_algs if alg not in {"spanning_tree", "gomory_hu_tree"}),
    ("compute_cugraph", "cugraph", "pagerank", "pagerank"),
    ("compute_scipy", "scipy", "pagerank", "pagerank"),
    *(("compute_graphblas", "graphblas", alg, alg) for alg in graphblas_algs),
    *(("compute_networkit", "networkit", alg, alg) for alg in networkit_algs),
    ("compute_pagerank", "dispatch", "pagerank", "pagerank"),
]


@pytest.mark.parametrize("function,backend,algorithm,default_name", ALGORITHM_CASES)
@pytest.mark.parametrize(
    "explicit_name,include_out_col",
    [(None, False), (None, True), ("rank_custom", True)],
)
def test_algorithm_schema_and_cypher_names_match(function, backend, algorithm, default_name, explicit_name, include_out_col):
    """Cover every safelisted CPU algorithm and both default/named output columns."""
    params = {"out_col": explicit_name} if include_out_col else {}
    if function == "compute_pagerank":
        params["backend"] = "igraph"
    else:
        params["alg"] = algorithm
    validate_call_params(function, params)

    expected = (
        default_name
        if explicit_name is None or (explicit_name == "" and backend not in {"igraph", "cugraph"})
        else explicit_name
    )
    additions = SAFELIST_V1[function]["schema_effects"]["adds_node_cols"]
    safelist_columns = additions(params) if callable(additions) else additions
    call_effect = schema_effect_for_call(function, params)
    procedure_effect = schema_effect_for_procedure_output(
        backend=backend,
        algorithm=algorithm,
        row_kind="node",
        value_columns=[expected],
    )

    assert safelist_columns == [expected]
    assert call_effect is not None
    assert list(call_effect.adds_node_properties) == [expected]
    assert procedure_effect is not None
    assert list(procedure_effect.adds_node_properties) == [expected]


@pytest.mark.parametrize(
    "backend,method,algorithm,dependency",
    [
        ("igraph", "compute_igraph", "pagerank", "igraph"),
        ("igraph", "compute_igraph", "betweenness", "igraph"),
        ("igraph", "compute_igraph", "coreness", "igraph"),
        ("igraph", "compute_igraph", "community_multilevel", "igraph"),
        ("scipy", "compute_scipy", "pagerank", "scipy"),
        ("graphblas", "compute_graphblas", "pagerank", "graphblas"),
        ("graphblas", "compute_graphblas", "triangles", "graphblas"),
        ("networkit", "compute_networkit", "pagerank", "networkit"),
        ("networkit", "compute_networkit", "betweenness", "networkit"),
        ("networkit", "compute_networkit", "louvain", "networkit"),
        ("networkit", "compute_networkit", "triangles", "networkit"),
        ("dispatch", "compute_pagerank", "pagerank", "igraph"),
        ("dispatch", "compute_pagerank", "pagerank", "scipy"),
        ("dispatch", "compute_pagerank", "pagerank", "graphblas"),
        ("dispatch", "compute_pagerank", "pagerank", "networkit"),
    ],
)
@pytest.mark.parametrize("out_col,expected", [(None, None), ("rank_custom", "rank_custom"), ("", "")])
def test_runtime_output_uses_same_default_or_explicit_name(backend, method, algorithm, dependency, out_col, expected):
    pytest.importorskip(dependency)
    import graphistry

    edges = pd.DataFrame({"src": ["a", "b", "c"], "dst": ["b", "c", "a"]})
    graph = graphistry.edges(edges, "src", "dst").materialize_nodes()
    rejects_empty = backend in {"scipy", "graphblas", "networkit"} or (
        backend == "dispatch" and dependency in {"scipy", "graphblas", "networkit"}
    )
    if out_col == "" and rejects_empty:
        with pytest.raises(ValueError, match="out_col"):
            if backend == "dispatch":
                graph.compute_pagerank(backend=dependency, out_col=out_col)
            else:
                getattr(graph, method)(algorithm, out_col=out_col, directed=False)
        return

    if backend == "dispatch":
        result = graph.compute_pagerank(backend=dependency, out_col=out_col)
    else:
        result = getattr(graph, method)(algorithm, out_col=out_col, directed=False)

    assert result._nodes is not None
    preserves_empty = backend == "igraph" or (backend == "dispatch" and dependency == "igraph")
    output_name = "" if out_col == "" and preserves_empty else algorithm if out_col in (None, "") else expected
    assert output_name in result._nodes.columns
    function = "compute_pagerank" if backend == "dispatch" else method
    params = {"backend": dependency} if backend == "dispatch" else {"alg": algorithm}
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
