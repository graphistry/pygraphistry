"""Equality-literal propagation across relationship aliases for the native polars binding pipeline.

``r1.p = <literal> AND r1.p = r2.c`` (mandatory, same scope) implies ``r2.c = <literal>``; the join already enforces it, so
deriving the filter only moves work earlier. Every function here is pure over text, schemas and specs: it never touches
frames, so a declined derivation can never change an answer. Declines are conservative (dtype allow-list, verbatim-column
ambiguity of the original or generated comparison text, collisions the caller names)."""
from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

if TYPE_CHECKING:
    import polars as pl
    from graphistry.compute.gfql.row.prefilter import AliasPrefilters, EdgeJoinPredicates


def equality_literal_prefilters(
    alias_prefilters: "Optional[AliasPrefilters]",
    sources: "Optional[Dict[Tuple[str, str], str]]" = None,
) -> Dict[Tuple[str, str], str]:
    """``{(alias, column): literal text}`` for each ``alias.column = <literal>`` expr prefilter.

    Only the literal side may be identifier-free, so the text can be re-applied to another alias. ``sources`` (optional)
    receives the EXACT original spec text per key, so the caller can check it against the actual qualified columns."""
    from graphistry.compute.gfql.cypher.expression_text import render_expr_node
    from graphistry.compute.gfql.expr_parser import (
        BinaryOp, Identifier, PropertyAccessExpr, collect_identifiers, parse_expr,
    )

    literals: Dict[Tuple[str, str], str] = {}
    for alias, specs in (alias_prefilters or {}).items():
        for spec in specs:
            text = spec.get("text")
            if spec.get("kind") != "expr" or not isinstance(text, str):
                continue
            try:
                parsed = parse_expr(text)
            except Exception:  # an unparseable prefilter is simply not a propagation source
                continue
            if not isinstance(parsed, BinaryOp) or parsed.op != "=":
                continue
            for prop, lit in ((parsed.left, parsed.right), (parsed.right, parsed.left)):
                if (
                    isinstance(prop, PropertyAccessExpr) and isinstance(prop.value, Identifier)
                    and prop.value.name == alias and not collect_identifiers(lit)
                ):
                    if (alias, prop.property) not in literals:
                        literals[(alias, prop.property)] = render_expr_node(lit)
                        if sources is not None:
                            sources[(alias, prop.property)] = text
                    break
    return literals


def edge_match_equality_literals(
    alias: str,
    edge_match: "Optional[Mapping[str, object]]",
    schema: "Callable[[], Mapping[str, pl.DataType]]",
) -> Dict[Tuple[str, str], str]:
    """Scalar ``edge_match`` equalities (``WHERE r.c = 'x'`` lowers here) whose Python type matches the column dtype."""
    import polars as pl
    from graphistry.compute.gfql.cypher.expression_text import cypher_literal_expr_text

    literals: Dict[Tuple[str, str], str] = {}
    if not edge_match:
        return literals
    columns = schema()
    for column, value in edge_match.items():
        dtype = columns.get(column)
        if dtype is None:
            continue
        if (
            (isinstance(value, bool) and dtype == pl.Boolean)
            or (isinstance(value, str) and dtype == pl.String)
            or (isinstance(value, int) and not isinstance(value, bool) and dtype.is_integer())
        ):
            literals[(alias, column)] = cypher_literal_expr_text(value)
    return literals


def equality_literal_dtype_ok(dtype: "pl.DataType") -> bool:
    """Dtypes whose ``=`` against a literal is the same function on either side of an equal-dtype join."""
    import polars as pl

    return (
        dtype == pl.Boolean or dtype in (pl.String, pl.Date, pl.Time)
        or isinstance(dtype, pl.Datetime) or bool(dtype.is_integer())
    )


def _squash(text: str) -> str:
    return "".join(text.split())


def _names_a_column(texts: "Iterable[str]", squashed_columns: "FrozenSet[str]") -> bool:
    """True when any text, exactly or ignoring whitespace, spells a qualified column.

    The prefilter lowering reads a text that equals a qualified column name verbatim as that COLUMN, not as a comparison."""
    return any(_squash(text) in squashed_columns for text in texts)


def lazy_schema(frame: "Union[pl.DataFrame, pl.LazyFrame]") -> "Callable[[], Mapping[str, pl.DataType]]":
    """Schema thunk: read once on first use, so aliases that never take part in a derivation cost no schema work."""
    import polars as pl

    cache: "List[Mapping[str, pl.DataType]]" = []

    def schema() -> "Mapping[str, pl.DataType]":
        if not cache:
            cache.append(dict(frame.collect_schema()) if isinstance(frame, pl.LazyFrame) else dict(frame.schema))
        return cache[0]

    return schema


def derive_equality_prefilters(
    alias: str,
    prior_aliases: Sequence[str],
    edge_join_predicates: "Optional[EdgeJoinPredicates]",
    literals: Dict[Tuple[str, str], str],
    edge_schemas: "Mapping[str, Callable[[], Mapping[str, pl.DataType]]]",
    sources: "Optional[Mapping[Tuple[str, str], str]]" = None,
) -> List[Tuple[str, str]]:
    """``(column, literal text)`` for ``alias`` implied by ``prior.p = <literal>`` and a mandatory ``prior.p = alias.c``.

    The join already enforces the equality, so the derived filter only moves work earlier. ``edge_schemas`` holds each processed
    relationship alias's UNPRUNED edge schema (every payload and endpoint column the alias prefilter text is evaluated against), never the
    pruned binding state. A derivation happens only when both columns have the same allow-listed dtype and neither the EXACT original
    source spec text nor the generated source/target comparison texts, exactly or ignoring whitespace, spell a qualified column of the
    alias they are evaluated on (the lowering reads such a text as that column). A declined alias records no literal, so no later alias derives from it."""
    from graphistry.compute.gfql.identifiers import render_cypher_identifier

    derived: List[Tuple[str, str]] = []
    if edge_join_predicates is None or not literals or not prior_aliases:
        return derived
    qualified: Dict[str, FrozenSet[str]] = {}

    def columns_of(owner: str) -> FrozenSet[str]:
        if owner not in qualified:
            qualified[owner] = frozenset(_squash(f"{owner}.{name}") for name in edge_schemas[owner]())
        return qualified[owner]

    for prior in prior_aliases:
        for spec in edge_join_predicates.get(f"{min(prior, alias)}|{max(prior, alias)}", []):
            if spec["kind"] != "equi":
                continue
            if spec["right_alias"] == alias and spec["left_alias"] == prior:
                prior_col, own_col = spec["left_column"], spec["right_column"]
            elif spec["left_alias"] == alias and spec["right_alias"] == prior:
                prior_col, own_col = spec["right_column"], spec["left_column"]
            else:
                continue
            literal = literals.get((prior, prior_col))
            if literal is None or (alias, own_col) in literals or prior not in edge_schemas or alias not in edge_schemas:
                continue
            prior_dtype = edge_schemas[prior]().get(prior_col)
            own_dtype = edge_schemas[alias]().get(own_col)
            if (
                prior_dtype is None or own_dtype is None or prior_dtype != own_dtype
                or not equality_literal_dtype_ok(own_dtype)
            ):
                continue
            original = (sources or {}).get((prior, prior_col))
            source_texts = [f"{prior}.{prior_col} = {literal}",
                            f"{render_cypher_identifier(prior)}.{render_cypher_identifier(prior_col)} = {literal}"]
            target_texts = [f"{alias}.{own_col} = {literal}",
                            f"{render_cypher_identifier(alias)}.{render_cypher_identifier(own_col)} = {literal}"]
            if (
                (original is not None and _names_a_column([original], columns_of(prior)))
                or _names_a_column(source_texts, columns_of(prior))
                or _names_a_column(target_texts, columns_of(alias))
            ):
                continue
            derived.append((own_col, literal))
            literals[(alias, own_col)] = literal
    return derived
