"""Which relationships a hand-built ``rows(binding_ops=...)`` needs identity for, read from the calls after it."""
from typing import Dict, List, Optional, Sequence, Set

from graphistry.compute.ast import ASTCall, ASTEdge, ASTObject, from_json
from graphistry.compute.exceptions import GFQLValidationError

# calls that keep every column; what their expressions name decides
_KEEPS_COLUMNS = ("where_rows", "order_by", "skip", "limit")


def _expressions(call: ASTCall) -> Optional[List[str]]:
    """The expression texts ``call`` reads, or None when the call is not one this analysis understands."""
    params = call.params
    if call.function in ("skip", "limit"):
        return []
    if call.function == "where_rows":
        if params.get("filter_dict"):
            return None
        return [params["expr"]] if isinstance(params.get("expr"), str) else None
    if call.function == "order_by":
        keys = [key[0] for key in params.get("keys", [])]
        return keys if all(isinstance(key, str) for key in keys) else None
    if call.function in ("select", "return_", "with_"):
        items = params.get("items", [])
        texts = [item if isinstance(item, str) else item[1] for item in items]
        return texts if all(isinstance(text, str) for text in texts) else None
    if call.function == "group_by":
        keys = list(params.get("keys", []))
        inputs = [agg[2] for agg in params.get("aggregations", []) if len(agg) > 2]
        prefixes = [prefix.rstrip(".") for prefix in params.get("key_prefixes") or []]
        texts = keys + inputs + prefixes
        return texts if all(isinstance(text, str) for text in texts) else None
    return None


def _used_by_later_calls(calls: Sequence[ASTObject], edges: Dict[str, ASTObject]) -> Optional[Set[str]]:
    """Edge aliases the later calls use as whole values, or None when the rows table may reach the result."""
    from graphistry.compute.gfql.cypher.lowering import _parse_row_expr
    from graphistry.compute.gfql.cypher.pattern_where_properties import expr_whole_alias_uses

    used: Set[str] = set()
    for call in calls:
        if not isinstance(call, ASTCall):
            return None
        texts = _expressions(call)
        if texts is None:
            return None
        for text in texts:
            try:
                used |= expr_whole_alias_uses(
                    text, parse_row_expr=_parse_row_expr, alias_targets=edges, params=None,
                    field="rows_identity", line=1, column=1,
                )
            except (GFQLValidationError, RuntimeError):
                return None
        # a projection replaces the columns: nothing later can reach an identity it did not name
        projects = call.function in ("select", "return_", "group_by") or (
            call.function == "with_" and not call.params.get("extend"))
        if projects:
            return used
        if call.function not in _KEEPS_COLUMNS and call.function != "with_":
            return None
    return None


def with_derived_identity_aliases(ops: Sequence[ASTObject]) -> List[ASTObject]:
    """``ops`` with ``identity_aliases`` set on each ``rows(binding_ops=...)`` whose later calls decide it."""
    out = list(ops)
    for index, op in enumerate(out):
        if not isinstance(op, ASTCall) or op.function != "rows" or "identity_aliases" in op.params:
            continue
        binding_ops = op.params.get("binding_ops")
        if binding_ops is None:
            continue
        edges = {edge._name: edge for edge in (from_json(item, validate=False) for item in binding_ops)
                 if isinstance(edge, ASTEdge) and isinstance(edge._name, str)}
        used = _used_by_later_calls(out[index + 1:], dict(edges)) if edges else None
        if used is not None:
            out[index] = ASTCall("rows", {**op.params, "identity_aliases": sorted(used & set(edges))})
    return out
