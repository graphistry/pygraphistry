"""Schema validation for GFQL chains without execution."""

from typing import List, Optional, Union, TYPE_CHECKING, cast, Tuple, Set
from typing_extensions import Literal
import pandas as pd
from graphistry.Plottable import Plottable
from graphistry.compute.ast import ASTObject, ASTNode, ASTEdge, ASTCall
from graphistry.compute.filter_by_dict import resolve_filter_column, type_flag_columns, _is_numeric_dtype_safe, _is_string_dtype_safe

if TYPE_CHECKING:
    from graphistry.compute.chain import Chain

from graphistry.compute.exceptions import ErrorCode, GFQLSchemaError, GFQLValidationError
from graphistry.compute.predicates.ASTPredicate import ASTPredicate
from graphistry.compute.predicates.is_in import IsIn
from graphistry.compute.predicates.numeric import NumericASTPredicate, Between
from graphistry.compute.predicates.str import AlwaysNull, Contains, Startswith, Endswith, Match, Fullmatch, string_predicate_raises_on_nonstring

_ROW_TABLE_SCHEMA_CALLS = {"select", "with_", "return_", "unwind", "group_by"}


def _coerce_chain_ops(ops: Union[List[ASTObject], 'Chain']) -> List[ASTObject]:
    if hasattr(ops, 'chain'):
        return cast(List[ASTObject], getattr(ops, 'chain'))
    return cast(List[ASTObject], ops)


def _binding_rows_output_node_columns(binding_ops: object, node_columns: Set[str], edge_columns: Set[str]) -> Set[str]:
    if not isinstance(binding_ops, list):
        return set()
    out: Set[str] = set()
    edge_hidden = {"s", "d", "src", "dst"}
    for op in binding_ops:
        if not isinstance(op, dict):
            continue
        alias = op.get("name")
        if not isinstance(alias, str) or alias == "":
            continue
        out.add(alias)
        op_type = op.get("type")
        if op_type == "Node":
            for col in node_columns:
                out.add(f"{alias}.{col}")
        elif isinstance(op_type, str) and op_type.startswith("Edge"):
            for col in edge_columns:
                if col in edge_hidden:
                    continue
                out.add(f"{alias}.{col}")
    return out


def trace_chain_schema(
    g: Plottable,
    ops: Union[List[ASTObject], 'Chain'],
) -> List[Tuple[Set[str], Set[str]]]:
    """Trace visible node/edge schema at each chain operation index.

    Entry ``i`` in the returned list is the schema available when validating
    operation ``i`` (after applying schema effects of prior calls).
    """
    chain_ops = _coerce_chain_ops(ops)
    node_columns = set(g._nodes.columns) if g._nodes is not None else set()
    edge_columns = set(g._edges.columns) if g._edges is not None else set()
    snapshots: List[Tuple[Set[str], Set[str]]] = []
    active_row_table: Literal["nodes", "edges"] = "nodes"

    for op in chain_ops:
        snapshots.append((set(node_columns), set(edge_columns)))
        if isinstance(op, ASTNode):
            alias = getattr(op, "_name", None)
            if isinstance(alias, str) and alias != "":
                node_columns.add(alias)
        elif isinstance(op, ASTEdge):
            alias = getattr(op, "_name", None)
            if isinstance(alias, str) and alias != "":
                edge_columns.add(alias)
        elif isinstance(op, ASTCall):
            active_row_table = _apply_call_schema_effects(op, node_columns, edge_columns, active_row_table)

    return snapshots


def validate_graph_shape(
    g: Plottable,
    ops: Optional[Union[List[ASTObject], 'Chain']] = None,
    collect_all: bool = False,
) -> List[GFQLSchemaError]:
    """Check whether the graph shape can answer the query at all.

    Shared by the validator and the executors so both report the same verdict.
    """
    errors: List[GFQLSchemaError] = []

    if g._nodes is None and g._edges is None:
        errors.append(GFQLSchemaError(
            ErrorCode.E305,
            'Cannot query graph: neither nodes nor edges are bound',
            suggestion='Bind data with g.nodes(df, node) and/or g.edges(df, source, destination)'
        ))
    elif g._edges is None and any(isinstance(op, ASTEdge) for op in _coerce_chain_ops(ops or [])):
        errors.append(GFQLSchemaError(
            ErrorCode.E304,
            'Cannot traverse edges: graph has no edges bound',
            suggestion='Bind edges via g.edges(df, source, destination), or use a node-only pattern'
        ))

    if errors and not collect_all:
        raise errors[0]
    return errors


def validate_chain_schema(
    g: Plottable,
    ops: Union[List[ASTObject], 'Chain'],
    collect_all: bool = False
) -> Optional[List[GFQLValidationError]]:
    """Validate chain operations against graph schema without executing.

    This performs static analysis of the chain operations to detect:
    - References to non-existent columns
    - Type mismatches between filters and column types
    - Invalid predicate usage

    Args:
        g: The graph to validate against
        ops: Chain operations to validate
        collect_all: If True, collect all errors. If False, raise on first error.

    Returns:
        If collect_all=True: List of validation errors (empty if valid)
        If collect_all=False: None if valid

    Raises:
        GFQLValidationError: If collect_all=False and validation fails
    """
    chain_ops = _coerce_chain_ops(ops)

    errors: List[GFQLValidationError] = []
    errors.extend(validate_graph_shape(g, chain_ops, collect_all=collect_all))

    # Get available columns
    node_columns = set(g._nodes.columns) if g._nodes is not None else set()
    edge_columns = set(g._edges.columns) if g._edges is not None else set()
    active_row_table: Literal["nodes", "edges"] = "nodes"

    for i, op in enumerate(chain_ops):
        op_errors: List[GFQLValidationError] = []

        if isinstance(op, ASTNode):
            op_errors.extend(_validate_node_op(op, node_columns, g._nodes, collect_all))
        elif isinstance(op, ASTEdge):
            op_errors.extend(_validate_edge_op(op, node_columns, edge_columns, g._nodes, g._edges, collect_all))
        elif isinstance(op, ASTCall):
            op_errors.extend(_validate_call_op(op, node_columns, edge_columns, active_row_table, collect_all))
        else:
            # For new AST types (ASTLet, ASTRef, ASTRemoteGraph),
            # they have their own _validate_fields() methods called during construction
            # Schema validation at this level is not applicable since they don't directly
            # filter on dataframe columns like ASTNode/ASTEdge do
            # Just skip validation for these types
            pass

        # Add operation index to all errors
        for e in op_errors:
            e.context['operation_index'] = i

        if op_errors:
            if collect_all:
                errors.extend(op_errors)
            else:
                raise op_errors[0]

        if isinstance(op, ASTNode):
            alias = getattr(op, "_name", None)
            if isinstance(alias, str) and alias != "":
                node_columns.add(alias)
        elif isinstance(op, ASTEdge):
            alias = getattr(op, "_name", None)
            if isinstance(alias, str) and alias != "":
                edge_columns.add(alias)
        elif isinstance(op, ASTCall):
            active_row_table = _apply_call_schema_effects(op, node_columns, edge_columns, active_row_table)

    return errors if collect_all else None


def _validate_node_op(op: ASTNode, node_columns: set, nodes_df: Optional[pd.DataFrame], collect_all: bool) -> List[GFQLSchemaError]:
    """Validate node operation against schema."""
    errors = []
    if op.filter_dict and nodes_df is not None:
        errors.extend(_validate_filter_dict(op.filter_dict, node_columns, nodes_df, "node", collect_all))
    return errors


def _validate_edge_op(
    op: ASTEdge,
    node_columns: set,
    edge_columns: set,
    nodes_df: Optional[pd.DataFrame],
    edges_df: Optional[pd.DataFrame],
    collect_all: bool
) -> List[GFQLSchemaError]:
    """Validate edge operation against schema."""
    errors = []

    # Validate edge filters
    if op.edge_match and edges_df is not None:
        errors.extend(_validate_filter_dict(op.edge_match, edge_columns, edges_df, "edge", collect_all))

    # Validate source node filters
    if op.source_node_match and nodes_df is not None:
        errors.extend(_validate_filter_dict(op.source_node_match, node_columns, nodes_df, "source node", collect_all))

    # Validate destination node filters
    if op.destination_node_match and nodes_df is not None:
        errors.extend(_validate_filter_dict(op.destination_node_match, node_columns, nodes_df, "destination node", collect_all))

    return errors


def _validate_filter_dict(
    filter_dict: dict,
    columns: set,
    df: pd.DataFrame,
    context: str,
    collect_all: bool = False
) -> List[GFQLSchemaError]:
    """Validate filter dictionary against dataframe schema."""
    from graphistry.compute.gfql.strictness import absent_filter_key_is_lenient

    errors = []

    for col, val in filter_dict.items():
        if col == "type":
            try:
                if type_flag_columns(columns, val, context=f"{context} dataframe"):
                    continue
            except GFQLSchemaError as flag_error:
                if collect_all:
                    errors.append(flag_error)
                    continue
                raise
        try:
            try:
                resolved_col, resolved_val = resolve_filter_column(df, col, val)
            except GFQLSchemaError:
                if absent_filter_key_is_lenient(col, val, context=f"{context} dataframe"):
                    continue  # resolves to null at execution; nothing to type-check
                error = GFQLSchemaError(
                    ErrorCode.E301,
                    f'Column "{col}" does not exist in {context} dataframe',
                    field=col,
                    value=val,
                    suggestion=f'Available columns: {", ".join(sorted(columns)[:10])}{"..." if len(columns) > 10 else ""}'
                )
                if collect_all:
                    errors.append(error)
                    continue
                raise error

            # Check column exists
            if resolved_col not in columns:
                if absent_filter_key_is_lenient(col, val, context=f"{context} dataframe"):
                    continue
                error = GFQLSchemaError(
                    ErrorCode.E301,
                    f'Column "{col}" does not exist in {context} dataframe',
                    field=col,
                    value=resolved_val,
                    suggestion=f'Available columns: {", ".join(sorted(columns)[:10])}{"..." if len(columns) > 10 else ""}'
                )
                if collect_all:
                    errors.append(error)
                    continue  # Check next field
                else:
                    raise error

            # Empty frames do not carry reliable runtime dtypes for type checks.
            # Column existence above is still enforced, but value compatibility
            # should not fail solely because the dataframe has no rows.
            if len(df) == 0:
                continue

            # Check type compatibility
            col_dtype = df[resolved_col].dtype

            if not isinstance(resolved_val, ASTPredicate):
                # Check literal value type matches
                if _is_numeric_dtype_safe(col_dtype) and isinstance(resolved_val, str):
                    error = GFQLSchemaError(
                        ErrorCode.E302,
                        f'Type mismatch: {context} column "{resolved_col}" is numeric but filter value is string',
                        field=col,
                        value=resolved_val,
                        column_type=str(col_dtype),
                        suggestion=f'Use a numeric value like {col}=123'
                    )
                    if collect_all:
                        errors.append(error)
                    else:
                        raise error
                elif _is_string_dtype_safe(col_dtype) and isinstance(resolved_val, (int, float)) and not isinstance(resolved_val, bool):
                    error = GFQLSchemaError(
                        ErrorCode.E302,
                        f'Type mismatch: {context} column "{resolved_col}" is string but filter value is numeric',
                        field=col,
                        value=resolved_val,
                        column_type=str(col_dtype),
                        suggestion=f'Use a string value like {col}="value"'
                    )
                    if collect_all:
                        errors.append(error)
                    else:
                        raise error
            else:
                # Check predicate type matches column type
                if isinstance(resolved_val, (NumericASTPredicate, Between)) and not _is_numeric_dtype_safe(col_dtype):
                    error = GFQLSchemaError(
                        ErrorCode.E302,
                        f'Type mismatch: numeric predicate used on non-numeric {context} column "{resolved_col}"',
                        field=col,
                        value=f"{resolved_val.__class__.__name__}(...)",
                        column_type=str(col_dtype),
                        suggestion='Use string predicates like contains() or startswith() for string columns'
                    )
                    if collect_all:
                        errors.append(error)
                    else:
                        raise error

                if isinstance(resolved_val, AlwaysNull):
                    continue
                if (
                    isinstance(resolved_val, IsIn)
                    and _is_numeric_dtype_safe(col_dtype)
                    and resolved_val.options
                    and all(isinstance(opt, str) for opt in resolved_val.options)
                ):
                    error = GFQLSchemaError(
                        ErrorCode.E302,
                        f'Type mismatch: {context} column "{resolved_col}" is numeric but filter value is string',
                        field=col,
                        value=f"{resolved_val.__class__.__name__}(...)",
                        column_type=str(col_dtype),
                        suggestion=f'Use numeric values like {col}=123',
                    )
                    if collect_all:
                        errors.append(error)
                    else:
                        raise error
                    continue
                if string_predicate_raises_on_nonstring(resolved_val) and not _is_string_dtype_safe(col_dtype):
                    error = GFQLSchemaError(
                        ErrorCode.E302,
                        f'Type mismatch: string predicate used on non-string {context} column "{resolved_col}"',
                        field=col,
                        value=f"{resolved_val.__class__.__name__}(...)",
                        column_type=str(col_dtype),
                        suggestion='Use numeric predicates like gt() or lt() for numeric columns'
                    )
                    if collect_all:
                        errors.append(error)
                    else:
                        raise error

        except GFQLSchemaError:
            if not collect_all:
                raise

    return errors


def _validate_call_op(
    op: ASTCall,
    node_columns: set,
    edge_columns: set,
    active_row_table: Literal["nodes", "edges"],
    collect_all: bool = False
) -> List[GFQLValidationError]:
    """Validate Call operation schema requirements.

    Checks that all columns required by the called method exist in the graph.
    Uses the schema_effects metadata from the safelist to determine requirements.
    """
    errors: List[GFQLValidationError] = []

    from graphistry.compute.gfql.call.validation import SAFELIST_V1

    if op.function not in SAFELIST_V1:
        return errors

    method_info = SAFELIST_V1[op.function]
    schema_effects = method_info.get('schema_effects')
    if not schema_effects:
        return errors
    if op.function == 'hypergraph':
        from_edges = bool(op.params.get('from_edges'))
        # Preserve existing runtime E105 behavior when the selected input dataframe is missing.
        if from_edges and not edge_columns:
            return errors
        if (not from_edges) and not node_columns:
            return errors

    available_row_columns = edge_columns if active_row_table == "edges" else node_columns
    row_label = "edge" if active_row_table == "edges" else "node"

    required_node_cols = schema_effects.get('requires_node_cols')
    if required_node_cols is not None:
        if op.function == 'group_by':
            try:
                cols = required_node_cols(op.params, available_row_columns)
            except GFQLValidationError as exc:
                return [exc]
        else:
            cols = required_node_cols(op.params) if callable(required_node_cols) else required_node_cols
        for col in cols:
            if col not in available_row_columns:
                error = GFQLSchemaError(
                    ErrorCode.E301,
                    f'Call operation "{op.function}" requires {row_label} column "{col}" which does not exist',
                    field=f'{op.function}.{col}',
                    value=col,
                    suggestion=f'Available {row_label} columns: {", ".join(sorted(available_row_columns)[:10])}{"..." if len(available_row_columns) > 10 else ""}'
                )
                if collect_all:
                    errors.append(error)
                else:
                    raise error

    required_edge_cols = schema_effects.get('requires_edge_cols')
    if required_edge_cols is not None:
        cols = required_edge_cols(op.params) if callable(required_edge_cols) else required_edge_cols
        for col in cols:
            if col not in edge_columns:
                error = GFQLSchemaError(
                    ErrorCode.E301,
                    f'Call operation "{op.function}" requires edge column "{col}" which does not exist',
                    field=f'{op.function}.{col}',
                    value=col,
                    suggestion=f'Available edge columns: {", ".join(sorted(edge_columns)[:10])}{"..." if len(edge_columns) > 10 else ""}'
                )
                if collect_all:
                    errors.append(error)
                else:
                    raise error

    return errors


def _apply_call_schema_effects(
    op: ASTCall,
    node_columns: set,
    edge_columns: set,
    active_row_table: Literal["nodes", "edges"],
) -> Literal["nodes", "edges"]:
    """Apply schema effects from a call operation to tracked column sets."""
    from graphistry.compute.gfql.call.validation import SAFELIST_V1

    if op.function not in SAFELIST_V1:
        return active_row_table

    method_info = SAFELIST_V1[op.function]
    schema_effects = method_info.get('schema_effects') or {}

    replaces_rows = op.function in {"select", "return_", "group_by"} or (
        op.function == "with_" and not op.params.get("extend", False)
    )
    row_columns = edge_columns if active_row_table == "edges" else node_columns
    if op.function == "drop_cols":
        dropped = op.params.get("cols")
        if isinstance(dropped, list):
            row_columns.difference_update(dropped)
    if replaces_rows:
        prefixes = op.params.get("key_prefixes") if op.function == "group_by" else None
        preserved = {
            col for col in row_columns
            if isinstance(col, str) and isinstance(prefixes, list)
            and any(col.startswith(prefix) for prefix in prefixes)
        }
        row_columns.intersection_update(preserved)

    adds_node_cols = schema_effects.get('adds_node_cols')
    if adds_node_cols is not None:
        cols = adds_node_cols(op.params) if callable(adds_node_cols) else adds_node_cols
        if cols:
            if op.function in _ROW_TABLE_SCHEMA_CALLS and active_row_table == "edges":
                edge_columns.update(cols)
            else:
                node_columns.update(cols)

    adds_edge_cols = schema_effects.get('adds_edge_cols')
    if adds_edge_cols is not None:
        cols = adds_edge_cols(op.params) if callable(adds_edge_cols) else adds_edge_cols
        if cols:
            edge_columns.update(cols)

    if op.function == "rows":
        table = op.params.get("table")
        binding_ops = op.params.get("binding_ops")
        if binding_ops is not None:
            node_columns.update(_binding_rows_output_node_columns(binding_ops, node_columns, edge_columns))
            return "nodes"
        if table in {"nodes", "edges"}:
            return cast(Literal["nodes", "edges"], table)

    return active_row_table


# Add to Chain class
def validate_schema(self: 'Chain', g: Plottable, collect_all: bool = False) -> Optional[List[GFQLValidationError]]:
    """Validate this chain against a graph's schema without executing.

    Args:
        g: Graph to validate against
        collect_all: If True, collect all errors. If False, raise on first.

    Returns:
        If collect_all=True: List of validation errors
        If collect_all=False: None if valid

    Raises:
        GFQLValidationError: If collect_all=False and validation fails
    """
    return validate_chain_schema(g, self, collect_all)


# Monkey-patching moved to chain.py to avoid circular import
