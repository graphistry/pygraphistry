"""Native polars lowering for the cypher row pipeline (Phase 2, vectorized).

NO-CHEATING contract: no pandas bridge — ``lower_expr`` returns ``None`` for anything not
provably pandas-equivalent, and ``chain._run_calls_polars`` raises NotImplementedError (NIE)
pointing at ``engine='pandas'``. Differential parity vs pandas is the correctness gate.

Lowered: property access / bare columns / literals; arithmetic/comparison/boolean BinaryOp,
UnaryOp, IsNullOp, CaseWhen (ternary); function whitelist (coalesce/abs/sqrt/sign + dtype-gated
size/substring/toInteger/toFloat/toBoolean/toString); homogeneous list literals and
``x IN [literals]``. Ops wired native: select/with_/return_ projection, order_by, where_rows,
group_by, unwind. Everything else (mixed/nested/empty list, map, subscript, other functions,
temporal arithmetic) → NIE.
"""
from __future__ import annotations

import inspect
import operator
import re
from collections import OrderedDict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Collection, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, TypeVar, Union, cast
from uuid import uuid4

from typing_extensions import Literal, Protocol, assert_never

if TYPE_CHECKING:
    import polars as pl
    from graphistry.compute.gfql.lazy import RowFinishShape
    from graphistry.compute.gfql.expr_parser import BinaryOp, ExprNode, FunctionCall
    from graphistry.compute.ast import ASTEdge, ASTNode, ASTObject
    from graphistry.compute.gfql.same_path.edge_semantics import EdgeSemantics
    from graphistry.compute.gfql.row.prefilter import AliasPrefilters
    from graphistry.compute.gfql.row.prefilter import EdgeJoinPredicateSpec, EdgeJoinPredicates
    from graphistry.compute.gfql.row.prefilter import PreCollectPredicates

    # Within ONE call the path bag and its per-alias frames are the same polars
    # flavour — the generic builder works in LazyFrames, the indexed one in eager
    # frames. A constrained TypeVar says that; a plain union does not, and then
    # `state.join(lookup)` cannot type-check.
    PolarsFrameT = TypeVar("PolarsFrameT", "pl.DataFrame", "pl.LazyFrame")

from graphistry.Plottable import Plottable
from graphistry.compute.gfql.cache_registry import register_clearable_dict, register_exempt
from graphistry.utils.json import JSONVal
_INT64_LIMIT_HIGH = 2**63
_INT64_MIN = -(2**63)
# Engine-neutral wire-format payload types (ASTCall.params). Shapes are safelist-validated
# (gfql/call/validation.py) before reaching these helpers, so the runtime isinstance/len
# checks below are defense-in-depth, not the contract.
from graphistry.compute.gfql.agg_types import (
    GFQL_NUMERIC_ONLY_AGGREGATIONS,
    numeric_agg_all_null_value,
    polars_all_null_agg_literal,
    polars_conform_agg_dtype,
    polars_non_numeric_agg_dtype,
    raise_non_numeric_aggregation,
)
from graphistry.compute.gfql.call.support import AggSpec, OrderKey, SelectItem
from graphistry.compute.gfql.edge_alias_endpoints import edge_alias_endpoint_plan
from graphistry.compute.gfql.identifiers import ROW_EDGE_IDENTITY_BASE
from graphistry.compute.gfql.polars_compat import literal_replace_many_broadcasts_here, round_mode_supported_here
from graphistry.compute.util import generate_safe_column_name_from
from .dtypes import (
    is_float as _dtype_is_float,
    is_int as _dtype_is_int,
    is_numeric as _dtype_is_numeric,
    is_stringlike as _dtype_is_stringlike,
    is_unsigned as _dtype_is_unsigned,
)
from .literal_inference import (
    admit_equi_keys as _admit_equi_keys,
    derive_equality_prefilters as _derive_equality_prefilters,
    simple_unique_binding_names as _simple_unique_binding_names,
    edge_match_equality_literals as _edge_match_equality_literals,
    equality_literal_prefilters as _equality_literal_prefilters,
    lazy_schema as _lazy_schema,
)
from .membership import is_in_ids, is_in_values
# Same-package sibling holding the var-length specializations. Safe at module scope:
# `varlen_rows` has no runtime module-level imports of its own (polars and the pandas
# mixin are both function-local there), so it cannot cycle back through this module.
from .varlen_rows import (
    _directed_varlen_reachable_polars,
    _directed_fixed_point_binding_rows_polars,
)
from .row_finish_suffix import RowFinishAggregate


# Active row-table schema (col -> dtype), set around lowering so lower_expr can infer FLOAT
# operands for the NaN guard. Lowering contextvars live in the per-engine `lowering_context`
# registry (aliased here to keep call sites terse); the whole-entity identity sentinel is the
# shared cypher-lowering constant, NOT a local literal.
from .lowering_context import (
    SCHEMA as _SCHEMA,
    SCHEMA_PROBE as _SCHEMA_PROBE,
    ALL_NULL_COLUMNS as _ALL_NULL_COLUMNS,
    NODE_ID as _NODE_ID,
    NODE_ALIASES as _NODE_ALIASES,
    COLUMNS_NAN_FREE as _COLUMNS_NAN_FREE,
    VALUE_COLUMNS as _VALUE_COLUMNS,
    ALIAS_FRAME_COLUMNS as _ALIAS_FRAME_COLUMNS,
    ValueColumnRead,
)
from graphistry.compute.gfql.same_path_types import NODE_IDENTITY_COLUMN as _NODE_ID_TOKEN
from graphistry.compute.gfql.identifiers import (
    HIDDEN_ALIAS_COLUMN_PREFIX,
    is_internal_column,
    is_shortest_path_hops_column,
    is_walk_scratch_column,
    shadow_restore_column,
    WALK_CURRENT_COL,
    WALK_FROM_COL,
    WALK_TO_COL,
    trail_column_name,
)
from graphistry.compute.gfql.row.integer_text import (
    ASCII_EXACT_INT64_PATTERN,
    POLARS_DIGIT_REPLACEMENTS,
)

SeedFirstPrefilterState = Literal["with_prefilter", "no_prefilter"]
# Smallest resident edge table at which cutting the first hop to the seed ids pays.
CPU_SEED_FIRST_MIN_EDGE_ROWS: Dict[SeedFirstPrefilterState, int] = {
    "no_prefilter": 1_000_000,
    "with_prefilter": 10_000_000,
}
# Largest share of the nodes the seeds may be: above it the cut costs a pass over the edges and removes little.
CPU_SEED_FIRST_MAX_SEED_SHARE = 0.1
# The cut takes one destination id per this many edges, up to the largest id count measured.
CPU_DESTINATION_FIRST_EDGES_PER_ID = 100
CPU_DESTINATION_FIRST_MAX_IDS = 50_000
_seed_first_min_edge_rows_override: Dict[SeedFirstPrefilterState, int] = {}
register_exempt(
    "_seed_first_min_edge_rows_override",
    "A user setting, not a memo: clearing caches must not undo it.",
)


def cpu_seed_first_min_edge_rows(prefilter: SeedFirstPrefilterState) -> int:
    """Resident edge-row threshold for the seed-first first-hop restriction."""
    if prefilter not in CPU_SEED_FIRST_MIN_EDGE_ROWS:
        raise ValueError("unknown seed-first prefilter state %r" % (prefilter,))
    override = _seed_first_min_edge_rows_override.get(prefilter)
    return override if override is not None else CPU_SEED_FIRST_MIN_EDGE_ROWS[prefilter]


def set_cpu_seed_first_min_edge_rows(prefilter: SeedFirstPrefilterState, value: Optional[int]) -> None:
    """Override one prefilter state's seed-first edge-row threshold; ``None`` restores the table."""
    if prefilter not in CPU_SEED_FIRST_MIN_EDGE_ROWS:
        raise ValueError("unknown seed-first prefilter state %r" % (prefilter,))
    if value is None:
        _seed_first_min_edge_rows_override.pop(prefilter, None)
        return
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("seed-first edge-row threshold must be a non-negative int or None")
    _seed_first_min_edge_rows_override[prefilter] = value


def _seed_first_admits(edge_rows: int, has_other_prefilter: bool) -> bool:
    """Whether resident edge rows justify restricting the first hop to the seed ids."""
    state: SeedFirstPrefilterState = "with_prefilter" if has_other_prefilter else "no_prefilter"
    return edge_rows >= cpu_seed_first_min_edge_rows(state)


# Ops needing the NaN guard: polars treats NaN as the LARGEST value (>/>=/== TRUE), but
# IEEE/Python/pandas/Cypher compare NaN as FALSE (!= TRUE; Neo4j TCK agrees). Float operands
# get masked to the IEEE answer; ``is_nan()`` is float-only, hence the dtype inference.
_NAN_GUARD_OPS = frozenset({"<", ">", "<=", ">=", "=", "==", "<>", "!="})
_NAN_NE_OPS = frozenset({"<>", "!="})
_ORDER_OPS = frozenset({"<", ">", "<=", ">="})
# ops whose numeric-vs-string operands make polars raise (compare AND arithmetic)
_ARITH_OPS = frozenset({"+", "-", "*", "/", "%"})
_NUMSTR_OPS = _NAN_GUARD_OPS | _ARITH_OPS


def _parser():
    from graphistry.compute.gfql.row.pipeline import _gfql_expr_runtime_parser_bundle
    bundle = _gfql_expr_runtime_parser_bundle()
    if bundle is None:
        return None
    parse_expr, _validate, _mod = bundle
    return parse_expr


# Cypher binary op → polars expr via operator.* (pl.Expr implements the Python arithmetic/
# rich-comparison protocol). Null-propagating semantics match pandas here (parity-verified);
# anything subtler returns None upstream.
_BINOP_FNS: Dict[str, Callable[[Any, Any], Any]] = {
    "+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv,
    "%": operator.mod,  # non-numeric fallback only: numeric % is conformed to TRUNCATED semantics in lower_expr (#1900)
    "=": operator.eq, "==": operator.eq, "<>": operator.ne, "!=": operator.ne,
    "<": operator.lt, ">": operator.gt, "<=": operator.le, ">=": operator.ge,
}


def _apply_binop(op: str, left: pl.Expr, right: pl.Expr) -> Optional[pl.Expr]:
    fn = _BINOP_FNS.get(op)
    if fn is not None:
        return fn(left, right)
    o = op.upper()
    if o in ("AND", "OR"):
        # Kleene 3VL: polars Boolean &/| already match (true|null=true, false&null=false,
        # null&null=null). Cast to Boolean so a bare null lit doesn't raise
        # `bitand not supported for dtype null`; no-op on a real Boolean column.
        import polars as pl
        lb, rb = left.cast(pl.Boolean), right.cast(pl.Boolean)
        return lb & rb if o == "AND" else lb | rb
    return None


def _resolve_property(alias: str, prop: str, columns: Sequence[str]) -> Optional[str]:
    """Resolve ``alias.prop`` to a row-table column (None if ambiguous/absent). Prefer the
    multi-entity prefixed form (``n.val``) over single-entity bare ``val`` + ``alias`` marker
    column, avoiding cross-entity collisions."""
    prefixed = f"{alias}.{prop}"
    if prefixed in columns:
        return prefixed
    if prop == alias and shadow_restore_column(alias) in columns:
        return shadow_restore_column(alias)  # the alias marker shadowed this column; rows() keeps its values here
    if prop == _NODE_ID_TOKEN and alias in columns:
        # Whole-entity identity key (#1650 lowering groups by `alias.__gfql_node_id__`).
        # pandas' bindings table carries it as a join-residue column; the polars table
        # deliberately doesn't — its value IS the bare alias id column.
        return alias
    if prop in columns and alias in columns:
        return prop
    return None


def _lower_function(node: FunctionCall, columns: Sequence[str]) -> Optional[pl.Expr]:
    """Lower a whitelisted scalar cypher function to polars, or None to defer. Only
    parity-verified mappings admitted; anything else returns None (caller NIEs, never guesses)."""
    import polars as pl  # function-local: polars is an optional dependency
    name = node.name.lower()
    if name == "__node_identity__" and len(node.args) == 1:
        from graphistry.compute.gfql.expr_parser import Identifier
        alias = node.args[0]
        if isinstance(alias, Identifier):
            node_id = _NODE_ID.get()
            alias_id = f"{alias.name}.{node_id}" if node_id is not None else None
            if alias_id is not None and alias_id in columns:
                return pl.col(alias_id)
            node_id = _NODE_ID.get()
            if (
                node_id is not None
                and node_id in columns
                and alias.name in columns
                and _SCHEMA.get().get(alias.name) == pl.Boolean
            ):
                # Direct alias markers resolve identity from the configured graph ID.
                return pl.col(node_id)
            if alias.name in columns:
                # Bare binding rows may store the graph's native ID under the alias.
                return pl.col(alias.name)
        return None
    if (name == "__node_entity__" and node.args) or (name == "labels" and len(node.args) == 1):
        from graphistry.compute.gfql.expr_parser import Identifier, Literal
        alias_node = node.args[0]
        if not isinstance(alias_node, Identifier) or alias_node.name not in columns:
            return None
        if name == "labels" and not _is_node_binding(alias_node.name, columns):
            return None
        schema = dict(_SCHEMA.get())
        if not schema:
            return None
        from .projection import _alias_view_polars, _native_node_entity_text_expr, _native_node_labels_text_expr
        view = _alias_view_polars(
            pl.DataFrame(schema=schema), alias_node.name, _NODE_ID.get()
        )
        if view is None:
            return None
        if name == "labels":
            return _native_node_labels_text_expr(view)
        excluded = []
        for arg in node.args[1:]:
            if isinstance(arg, Identifier):
                excluded.append(arg.name)
            elif isinstance(arg, Literal) and isinstance(arg.value, str):
                excluded.append(arg.value)
            else:
                return None
        return _native_node_entity_text_expr(view, alias_node.name, excluded)
    if name == "__cypher_case_eq__" and len(node.args) == 2:
        # Simple CASE compares with '=', so a null WHEN value matches nothing and falls to ELSE.
        from graphistry.compute.gfql.expr_parser import Literal as _Lit
        a_node, b_node = node.args
        if (isinstance(b_node, _Lit) and b_node.value is None) or (
            isinstance(a_node, _Lit) and a_node.value is None
        ):
            return pl.lit(False)
        return None
    args: List[pl.Expr] = []
    for arg in node.args:
        lowered = lower_expr(arg, columns)
        if lowered is None:
            return None
        args.append(lowered)
    if name == "coalesce" and args:
        # cypher coalesce = first non-null; pl.coalesce has identical semantics.
        return pl.coalesce(args)
    if name == "abs" and len(args) == 1:
        return args[0].abs()
    # neo4j/openCypher numeric fns (parity-verified vs the pandas engine).
    if name == "sqrt" and len(args) == 1:
        # sqrt of a negative -> NaN on both pandas and polars; Float64 cast so sqrt(int)
        # returns float like neo4j/pandas; parity-verified.
        return args[0].cast(pl.Float64).sqrt()
    if name == "sign" and len(args) == 1:
        # polars .sign() == np.sign (-1/0/1; null/NaN preserved); neo4j sign() returns an
        # Integer, so cast to match the pandas engine (which yields int). Parity-verified.
        return args[0].sign().cast(pl.Int64)
    if name in {"floor", "ceil", "ceiling"} and len(args) == 1:
        # Float64 cast like sqrt: neo4j floor/ceil return Float, and the pandas engine
        # astype(float)s — bare polars .floor() on an Int64 column stays Int64.
        x = args[0].cast(pl.Float64)
        return x.ceil() if name in {"ceil", "ceiling"} else x.floor()
    if name == "round" and len(args) in {1, 2}:
        from graphistry.compute.gfql.expr_parser import Literal
        ndigits = 0
        if len(args) == 2:
            arg1 = node.args[1]
            # isinstance narrowing (a bare .value probe also matched non-Literal nodes)
            if not isinstance(arg1, Literal) or not isinstance(arg1.value, int) \
                    or isinstance(arg1.value, bool):
                return None  # non-literal precision -> defer (honest NIE)
            ndigits = arg1.value
        if ndigits < 0:
            return None  # neo4j raises on negative precision; decline (honest NIE)
        # neo4j tie-breaking (matches the pandas engine): precision 0 -> ties toward
        # +inf; precision > 0 -> ties away from zero (HALF_UP). polars' .round default
        # (half-to-even) would be a wrong answer vs the spec. p=0 uses a floor+frac
        # kernel (NOT floor(x+0.5): the +0.5 rounds when x is 1 ulp below a tie —
        # round(0.49999999999999994) must be 0.0). p>0 uses the native mode= (bit-exact;
        # a manual scale/divide formula picks up 1-ulp noise from polars' reassociating
        # optimizer). Requires polars >= 1.29 for the mode kwarg (see setup.py extra;
        # the kwarg shipped in py-1.29.0, pola-rs/polars#22248 — NOT 1.5). The trailing
        # + 0.0 normalizes -0.0 like the pandas kernel's scale/divide does (polars'
        # native mode keeps -0.0: round(-0.04, 1) was 0.0 vs -0.0, dgx-repro'd).
        x = args[0].cast(pl.Float64)
        if ndigits > 308:
            # Identity, mirroring the pandas kernel's p>308 guard: polars' own
            # identity only starts at p>=326 (its [300,325] split-multiplier window
            # quantizes tiny values where pandas returns identity), and p >= 2**32
            # is a raw PyO3 OverflowError (decimals is u32) — #1677 wave-2.
            return x + 0.0
        if ndigits == 0:
            fl = x.floor()
            return fl + ((x - fl) >= 0.5).cast(pl.Float64)  # ties toward +inf
        if round_mode_supported_here():
            return x.round(ndigits, mode="half_away_from_zero") + 0.0
        return x.round(ndigits) + 0.0
    if name in {"tolower", "toupper", "lower", "upper"} and len(args) == 1:
        # toLower/toUpper + GQL-conformance aliases lower/upper (as neo4j accepts both).
        # String-only like neo4j (type error there); a non-string column must decline —
        # pandas declines too, and bare .str here raised a non-NIE SchemaError on
        # polars-gpu (dgx-repro'd).
        if _expr_output_dtype(args[0]) != pl.String:
            return None
        to_lower = name in {"tolower", "lower"}
        return args[0].str.to_lowercase() if to_lower else args[0].str.to_uppercase()
    if name == "size" and len(args) == 1:
        # size(x): #chars (String) or #elements (List) — different polars ops, so gate by output
        # dtype. str.len_chars == pandas str.len (code points); list.len parity; null/empty
        # preserved — parity-verified. Numeric/Categorical/unknown decline (NIE), matching the
        # pandas/cuDF kernel, which declines size() over a non-sequence Series; Categorical .str
        # raises in polars only.
        dt = _expr_output_dtype(args[0])
        if dt == pl.String:
            return args[0].str.len_chars()
        if isinstance(dt, pl.List):
            return args[0].list.len()
        return None
    if name == "substring" and len(args) in (2, 3):
        from graphistry.compute.gfql.expr_parser import Literal
        # substring(s, start[, length]), 0-based: pandas slices s[start:start+length]; polars
        # str.slice(offset, length). Equal ONLY for non-negative int start/length (negative start
        # + length diverges: pandas s[-2:1]=='' vs polars slice(-2,3) keeps chars — silent wrong
        # answer). Admit int literals >= 0 (negatives parse as UnaryOp, so the Literal gate also
        # declines them) over a String column (polars raises otherwise; pandas declines).
        start_node = node.args[1]
        length_node = node.args[2] if len(node.args) == 3 else None
        if not (isinstance(start_node, Literal) and isinstance(start_node.value, int)
                and not isinstance(start_node.value, bool) and 0 <= start_node.value <= 2147483647):
            return None
        length_val = None
        if length_node is not None:
            if not (isinstance(length_node, Literal) and isinstance(length_node.value, int)
                    and not isinstance(length_node.value, bool) and 0 <= length_node.value <= 2147483647):
                return None
            length_val = length_node.value
        if _expr_output_dtype(args[0]) != pl.String:
            return None
        # offset>=0, length>=0 (or None=to-end) → identical chars on pandas/polars.
        return args[0].str.slice(start_node.value, length_val)
    if name == "tointeger" and len(args) == 1:
        # Exact decimal-digit strings are normalized to ASCII, then parsed in Int64
        # without a lossy Float64 hop. Other non-integer strings use Float64, then
        # reject nonfinite/out-of-range. Unicode decimal-digit forms outside this
        # explicit translation are an inherited Polars null fallback.
        dt = _expr_output_dtype(args[0])
        if _dtype_is_int(dt) or dt == pl.Boolean:
            if dt == pl.Boolean:
                return args[0].cast(pl.Int64)
            widened = args[0].cast(pl.Int64, strict=False)
            if _dtype_is_unsigned(dt):
                return pl.when(args[0].is_null() | (args[0] >= pl.lit(_INT64_LIMIT_HIGH))).then(
                    pl.lit(None, dtype=pl.Int64)
                ).otherwise(widened)
            return widened
        if _dtype_is_float(dt):
            return pl.when(
                args[0].is_nan() | args[0].is_null()
                | (args[0] < pl.lit(float(_INT64_MIN)))
                | (args[0] >= pl.lit(float(_INT64_LIMIT_HIGH)))
            ).then(
                pl.lit(None, dtype=pl.Int64)
            ).otherwise(args[0].cast(pl.Int64, strict=False))
        # String and statically unknown scalar dtypes.
        parsed = args[0].cast(pl.Float64, strict=False)
        decimal = pl.when(
            parsed.is_null() | parsed.is_nan() | parsed.is_infinite()
            | (parsed < pl.lit(float(_INT64_MIN)))
            | (parsed >= pl.lit(float(_INT64_LIMIT_HIGH)))
        ).then(pl.lit(None, dtype=pl.Int64)).otherwise(parsed.cast(pl.Int64, strict=False))
        text = args[0].cast(pl.String, strict=False).str.strip_chars()
        normalized_text = text.str.replace_many(_UNICODE_DECIMAL_DIGIT_REPLACEMENTS)
        if not literal_replace_many_broadcasts_here() and not text.meta.root_names():
            normalized_text = normalized_text.first()
        return pl.when(
            normalized_text.str.contains(ASCII_EXACT_INT64_PATTERN)
        ).then(
            normalized_text.cast(pl.Int64, strict=False)
        ).otherwise(decimal)
    if name == "tofloat" and len(args) == 1:
        # toFloat oracle: pandas inner.astype(float) + isna() mask via .where(~mask, pd.NA).
        # CRUCIALLY no .fillna(0)/int step (contrast toInteger): float64 has no null sentinel, so
        # a masked NaN re-materializes as NaN — NaN is PRESERVED, not nulled. A plain cast
        # preserves both NaN and null, so no explicit NaN mask. Admit provable dtypes only:
        dt = _expr_output_dtype(args[0])
        if _dtype_is_int(dt) or dt == pl.Boolean or _dtype_is_float(dt):
            # Int/UInt/Bool/Float -> Float64: exact IEEE widening (True/False -> 1.0/0.0;
            # nulls + NaN preserved) == pandas inner.astype(float).
            return args[0].cast(pl.Float64)
        # String: pandas astype(float) RAISES on non-numeric (data-dependent); polars
        # strict=False would silently null -> divergence. Decline (NIE).
        return None
    if name == "toboolean" and len(args) == 1:
        # toBoolean oracle: pandas parses fixed tokens ("true"/"t"/"1"/"yes" vs "false"/"f"/"0"/
        # "no") over astype(str), ERRORING otherwise; numerics data-dependent (only exact 0/1;
        # "2"/"1.0" error). Only statically-provable case: Boolean identity (nulls preserved).
        # Strings (polars cast won't parse "yes"/"t"/...) and numerics decline (NIE).
        if _expr_output_dtype(args[0]) == pl.Boolean:
            return args[0].cast(pl.Boolean)
        return None
    if name == "tostring" and len(args) == 1:
        # toString oracle: pandas astype(str) + "True"/"False" -> "true"/"false" rewrite. Admit
        # dtypes whose text polars reproduces EXACTLY: Boolean (lowercase), Int (decimal digits),
        # String (identity). Decline Float (repr diverges: pandas str(1e20)='1e+20' vs polars
        # formatting) and temporal/Categorical/other.
        dt = _expr_output_dtype(args[0])
        if dt == pl.Boolean or _dtype_is_int(dt) or dt == pl.String:
            return args[0].cast(pl.String)
        return None
    return None


_ISO_DURATION_RE = re.compile(r"^-?P(?=[0-9T])")
_UNICODE_DECIMAL_DIGIT_REPLACEMENTS = POLARS_DIGIT_REPLACEMENTS

# ISO-8601 date/datetime/time-with-seconds-or-timezone — what cypher date()/time()/datetime()
# lower to; polars string </> compares these LEXICOGRAPHICALLY (wrong across timezones/precision).
# Bare times require seconds or a timezone so ordinary '10:00' strings don't match.
_ISO_TEMPORAL_RE = re.compile(
    r"""^(
        \d{4}-\d{2}-\d{2}([T\ ]\d{2}:\d{2}(:\d{2}(\.\d+)?)?(Z|[+-]\d{2}:?\d{2})?)?
      | \d{2}:\d{2}(:\d{2}(\.\d+)?)?(Z|[+-]\d{2}:?\d{2})
      | \d{2}:\d{2}:\d{2}(\.\d+)?
    )$""",
    re.VERBOSE,
)


def _is_int_literal(node: ExprNode) -> bool:
    """True iff integer Literal (not bool). Gates the literal/literal int-division decline (NIE):
    cypher 5/2 == 2 (truncating) vs polars 2.5; column / int is Float on both, so it matches."""
    from graphistry.compute.gfql.expr_parser import Literal
    return isinstance(node, Literal) and isinstance(node.value, int) and not isinstance(node.value, bool)


def _orders_boolean_against_number(op: str, ldt: "Optional[pl.DataType]", rdt: "Optional[pl.DataType]") -> bool:
    """Ordering a Boolean against a number is incomparable -> null (the row drops).

    Boolean-vs-boolean ordering (false < true) stays served.
    """
    import polars as pl
    if op not in _ORDER_OPS or ldt is None or rdt is None:
        return False
    return (
        (ldt == pl.Boolean and _dtype_is_numeric(rdt) and rdt != pl.Boolean)
        or (rdt == pl.Boolean and _dtype_is_numeric(ldt) and ldt != pl.Boolean)
    )


def _nonzero_int_literal(node: ExprNode) -> bool:
    """True iff the node is a NONZERO integer literal (unary +/- admitted).

    Gates the native int `/` and `%` lowering: a zero divisor must reach the pandas
    lane's typed error rather than polars' silent `// 0` null.
    """
    from graphistry.compute.gfql.expr_parser import Literal, UnaryOp as _UnaryOp
    if isinstance(node, _UnaryOp) and node.op in ("+", "-"):
        node = node.operand
    return (
        isinstance(node, Literal)
        and isinstance(node.value, int)
        and not isinstance(node.value, bool)
        and node.value != 0
    )


def _is_iso_duration_literal(node: ExprNode) -> bool:
    """True iff string Literal is an ISO-8601 duration (``PT6M``, ``P1Y``, …) — what cypher
    ``duration({...})`` lowers to. ``^-?P(?=[0-9T])`` avoids misfiring on strings like 'Prefix'."""
    from graphistry.compute.gfql.expr_parser import Literal
    return (
        isinstance(node, Literal)
        and isinstance(node.value, str)
        and _ISO_DURATION_RE.match(node.value) is not None
    )


def _is_iso_temporal_literal(node: ExprNode) -> bool:
    """True iff string Literal is ISO date/datetime/time (cypher date()/time()/datetime() output).
    Gates the temporal-comparison decline (NIE) — polars would compare lexicographically (wrong)."""
    from graphistry.compute.gfql.expr_parser import Literal
    return (
        isinstance(node, Literal)
        and isinstance(node.value, str)
        and _ISO_TEMPORAL_RE.match(node.value) is not None
    )


def _utc_z_iso_temporal_literal_text(node: ExprNode) -> Optional[str]:
    """The literal text when ``node`` is an ISO temporal literal carrying a UTC 'Z'."""
    from graphistry.compute.gfql.expr_parser import Literal
    if not (isinstance(node, Literal) and _is_iso_temporal_literal(node)):
        return None
    text = node.value
    if not isinstance(text, str):
        return None
    return text if text.endswith("Z") else None


def _strip_utc_z_expr(expr: pl.Expr) -> pl.Expr:
    return expr.str.replace("Z$", "")


def _is_utc_z_iso_temporal_text(value: object) -> bool:
    return (
        isinstance(value, str)
        and value.endswith("Z")
        and _ISO_TEMPORAL_RE.match(value) is not None
    )


def _lower_utc_z_normalized_comparison(
    node: BinaryOp,
    columns: Sequence[str],
) -> Optional[tuple[pl.Expr, pl.Expr]]:
    """Z-normalized operands for ``<String column> <cmp> <Z-suffixed ISO literal>``.

    ``datetime('2020-06-15T08:30:00')`` lowers to Z-suffixed ISO text while a String
    column of ISO text carries no 'Z', so the lexicographic compare never matched
    (``=`` returned nothing and ``>=`` silently degraded to ``>``). Under
    GFQL's text-temporal extension naive ISO text denotes UTC, so a trailing 'Z' is
    not part of the value; dropping it from BOTH sides restores equality and preserves
    lexicographic order. Only engages when one side is a Z-suffixed ISO literal and the
    other resolves to a String column, so real Datetime columns still take the decline
    above and ordinary string comparisons are untouched.
    """
    import polars as pl
    left_text = _utc_z_iso_temporal_literal_text(node.left)
    right_text = _utc_z_iso_temporal_literal_text(node.right)
    if left_text is not None and right_text is None:
        literal_text, other_node = left_text, node.right
    elif right_text is not None and left_text is None:
        literal_text, other_node = right_text, node.left
    else:
        return None
    other = lower_expr(other_node, columns)
    if other is None or _expr_output_dtype(other) != pl.String:
        return None
    stripped_literal = pl.lit(literal_text[:-1])
    stripped_other = _strip_utc_z_expr(other)
    if right_text is None:
        return (stripped_literal, stripped_other)
    return (stripped_other, stripped_literal)


def _is_temporal_column_ref(node: ExprNode, columns: Sequence[str]) -> bool:
    """True iff ``node`` references a column with TEMPORAL schema dtype (Datetime/Date/Time).
    Temporal column vs ISO temporal STRING literal makes polars raise -> decline; a String
    column holding ISO text compares lexicographically (correct) and must NOT be declined."""
    import polars as pl
    from graphistry.compute.gfql.expr_parser import Identifier, PropertyAccessExpr
    name: Optional[str] = None
    if isinstance(node, PropertyAccessExpr) and isinstance(node.value, Identifier):
        if _projected_value_read(node.value.name, node.property, columns) is not None:
            return False
        name = _resolve_property(node.value.name, node.property, columns)
    elif isinstance(node, Identifier) and node.name in columns:
        name = node.name
    if name is None:
        return False
    dt = _SCHEMA.get().get(name)
    return dt is not None and (isinstance(dt, pl.Datetime) or dt == pl.Date or dt == pl.Time)


def _lower_temporal_literal_comparison(node: BinaryOp, columns: Sequence[str]) -> Optional[pl.Expr]:
    """``<temporal column> <cmp> <ISO literal>`` (``r.ts = date('2020-03-12')``) with the literal
    parsed as pandas parses it, so both engines compare the same instant; None to decline."""
    import polars as pl
    from graphistry.compute.gfql.expr_parser import Literal
    from .predicates import _parse_temporal_filter_scalar, _temporal_ns_tick_count
    literal_on_left = _is_iso_temporal_literal(node.left) and _is_temporal_column_ref(node.right, columns)
    literal_on_right = _is_iso_temporal_literal(node.right) and _is_temporal_column_ref(node.left, columns)
    if literal_on_left == literal_on_right:
        return None
    literal, column_node = (node.left, node.right) if literal_on_left else (node.right, node.left)
    if not (isinstance(literal, Literal) and isinstance(literal.value, str)):  # pragma: no cover - _is_iso_temporal_literal already checked both
        raise TypeError(f"temporal comparison expected an ISO string literal, got {literal!r}")
    column = lower_expr(column_node, columns)
    dtype = _expr_output_dtype(column) if column is not None else None
    if column is None or dtype is None:
        return None
    parsed = _parse_temporal_filter_scalar(literal.value, dtype)
    if parsed is None:
        return None
    if isinstance(dtype, pl.Datetime):
        import datetime as _dt

        if not isinstance(parsed, _dt.datetime):
            return None
        if dtype.time_unit == "ms" and parsed.microsecond % 1000:
            return None
        if dtype.time_unit == "ns":
            ticks = _temporal_ns_tick_count(parsed)
            if ticks is None:
                return None
            col_ticks = column.cast(pl.Int64)
            lit_ticks = pl.lit(ticks, dtype=pl.Int64)
            return _apply_binop(node.op, lit_ticks, col_ticks) if literal_on_left else _apply_binop(node.op, col_ticks, lit_ticks)
    value = pl.lit(parsed, dtype=dtype)
    return _apply_binop(node.op, value, column) if literal_on_left else _apply_binop(node.op, column, value)


def _expr_output_dtype(expr: pl.Expr) -> Optional[pl.DataType]:
    """Output dtype of a lowered expr under the active schema (None if unresolvable). Schema-only
    (empty LazyFrame, no data); catches what AST inference misses — int/int → Float (NaN-capable),
    function results (abs/coalesce), Categorical/Enum. Drives the NaN + cross-type guards."""
    try:
        return _schema_probe_frame().select(expr.alias("__gfql_dt__")).collect_schema()["__gfql_dt__"]
    except Exception:
        return None


def _schema_probe_frame() -> "pl.LazyFrame":
    """The empty frame of the active schema, built once while that schema dict stays active."""
    import polars as pl
    schema = _SCHEMA.get()
    held = _SCHEMA_PROBE.get()
    if held is None or held[0] is not schema:
        held = (schema, pl.LazyFrame(schema=schema))
        _SCHEMA_PROBE.set(held)
    return held[1]


def _is_cross_type(ldt: Optional[pl.DataType], rdt: Optional[pl.DataType]) -> bool:
    """Numeric vs string-like operand: polars raises (compare + arithmetic; incl. all-null
    columns, which from_pandas types as String) where pandas/cypher return a value/null, so
    decline natively. None dtype = unknown → not flagged."""
    if ldt is None or rdt is None:
        return False
    return (_dtype_is_numeric(ldt) and _dtype_is_stringlike(rdt)) or (_dtype_is_stringlike(ldt) and _dtype_is_numeric(rdt))


def _operand_is_nan_free_column(node: Optional[ExprNode], columns: Sequence[str]) -> bool:
    """True when ``node`` is a DIRECT reference to a column of an ingest-cleaned frame.

    Two conjuncts, both required:

    1. ``COLUMNS_NAN_FREE`` is set — the caller has declared this frame's float columns NaN-free
       because it came through gfql ingest (``nan_clean._pl_nan_to_null``, applied to ``_nodes``
       and ``_edges`` in ``_coerce_input_formats``). Default False, so a caller that does not opt
       in never reaches the second conjunct.
    2. the operand is a bare column read — an ``Identifier``/``PropertyAccessExpr`` that
       ``lower_expr`` resolves to ``pl.col(...)`` and nothing else. Its values ARE the ingested
       column's values, so "the column carries no NaN" transfers to "this operand yields no NaN".

    Anything COMPUTED is excluded on purpose, including function calls and arithmetic: ``n.a/n.b``
    is NaN at 0.0/0.0 and ``sqrt(n.x)`` is NaN at x<0 even on a perfectly clean column, so
    in-query float math manufactures NaN that ingest cannot have removed and MUST stay masked.
    """
    if node is None or not _COLUMNS_NAN_FREE.get():
        return False
    from graphistry.compute.gfql.expr_parser import Identifier, PropertyAccessExpr
    if isinstance(node, PropertyAccessExpr):
        return (
            isinstance(node.value, Identifier)
            and _resolve_property(node.value.name, node.property, columns) is not None
        )
    return isinstance(node, Identifier) and node.name in columns


def _nan_guard(
    result: pl.Expr, op: str, left: pl.Expr, right: pl.Expr,
    ldt: Optional[pl.DataType], rdt: Optional[pl.DataType],
    *, left_nan_free: bool = False, right_nan_free: bool = False,
) -> pl.Expr:
    """Mask a comparison so NaN compares IEEE/pandas/Cypher-style (false; ``!=`` true), not
    polars-style (NaN = largest). ``is_nan()`` applied only to float-OUTPUT operands; no-op
    for int/string/bool comparisons.

    ``left_nan_free``/``right_nan_free`` drop that operand's ``is_nan()`` term because the operand
    provably cannot be NaN — see ``_operand_is_nan_free_column``. They default False (mask ON), so
    the mask is only ever skipped by a caller that opted in explicitly, and the mask that remains
    is exactly the mask this function would have built for the operands that can still be NaN.
    """
    nan_terms = []
    if _dtype_is_float(ldt) and not left_nan_free:
        nan_terms.append(left.is_nan())
    if _dtype_is_float(rdt) and not right_nan_free:
        nan_terms.append(right.is_nan())
    if not nan_terms:
        return result
    any_nan = nan_terms[0]
    for term in nan_terms[1:]:
        any_nan = any_nan | term
    return (result | any_nan) if op in _NAN_NE_OPS else (result & ~any_nan)


def _dtype_category(dt: Optional[pl.DataType]) -> Optional[str]:
    """Coarse dtype category for list/IN parity gating: int/float/str/bool (None if unknown/other,
    e.g. List/Struct/Null/temporal). Only same-category elements coerce to a list/``is_in``
    supertype preserving VALUE + repr vs pandas — drives the homogeneity requirement."""
    import polars as pl
    if dt is None:
        return None
    if dt == pl.Boolean:
        return "bool"
    if _dtype_is_int(dt):
        return "int"
    if _dtype_is_float(dt):
        return "float"
    if _dtype_is_stringlike(dt):
        return "str"
    return None


def _value_category(v: Any) -> Optional[str]:
    """Python-literal mirror of ``_dtype_category`` (bool checked BEFORE int — bool subclasses int)."""
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, int):
        return "int"
    if isinstance(v, float):
        return "float"
    if isinstance(v, str):
        return "str"
    return None


def _case_branch_value_kind(dt: Optional[pl.DataType]) -> Optional[str]:
    """Coarse Cypher value family for CASE branches; unknown families stay fail-open."""
    import polars as pl

    if dt is None or dt == pl.Null:
        return None
    if dt == pl.Boolean:
        return "bool"
    if _dtype_is_int(dt) or _dtype_is_float(dt):
        return "number"
    if _dtype_is_stringlike(dt):
        return "str"
    return None


def _align_list_operand_ints(
    left: pl.Expr, right: pl.Expr, ldt: Optional[pl.DataType], rdt: Optional[pl.DataType],
) -> Tuple[pl.Expr, pl.Expr]:
    """Widen signed integers of differing width to Int64; at least one operand is a list.

    An integer literal types as Int32 and a ``collect()`` output as Int64, so ``xs + 3``
    matched neither the join nor the append case."""
    import polars as pl

    dtypes = [ldt, rdt]
    scalars = [dt.inner if isinstance(dt, pl.List) else dt for dt in dtypes]
    if scalars[0] == scalars[1] or not all(dt in (pl.Int8, pl.Int16, pl.Int32, pl.Int64) for dt in scalars):
        return left, right
    wide = [pl.List(pl.Int64) if isinstance(dt, pl.List) else pl.Int64 for dt in dtypes]
    return left.cast(wide[0]), right.cast(wide[1])


def _lower_list_literal(items: Sequence[ExprNode], columns: Sequence[str]) -> Optional[pl.Expr]:
    """Lower ``[e0, e1, ...]`` to a per-row list via ``pl.concat_list``, or None to defer.

    concat_list preserves written element ORDER, matching the pandas oracle (cudf is known to
    REORDER list elements — an orthogonal cudf bug not inherited; conformance scoped
    pandas-vs-polars). SAFE subset: non-empty, all elements lower, all ONE dtype category —
    same-category coercion preserves value + repr (Int32->Int64 widening; all-float rounds
    equal). Mixed category (supertype coercion drifts value/repr or raises), nested/temporal,
    null/unknown-dtype element, or EMPTY list (no inferable dtype) -> decline (NIE)."""
    import polars as pl
    if not items:
        return None
    lowered: List[pl.Expr] = []
    cats = set()
    for item in items:
        expr = lower_expr(item, columns)
        if expr is None:
            return None
        cat = _dtype_category(_expr_output_dtype(expr))
        if cat is None:
            return None
        cats.add(cat)
        lowered.append(expr)
    if len(cats) != 1:
        return None
    return pl.concat_list(lowered)


def _lower_in(left: pl.Expr, items: Sequence[ExprNode], columns: Sequence[str]) -> Optional[pl.Expr]:
    """Lower ``x IN [literals]`` to a 3-valued membership test, or None to defer.

    SAFE subset: non-empty, non-null literals; one category matching the lhs dtype category, or
    an all-numeric (int/float mixed) list against a numeric lhs (``is_in_values`` normalizes each
    member losslessly). Cypher IN is 3-valued (NULL lhs -> NULL, not False): mask explicitly,
    independent of the polars version's ``is_in`` null handling; with no null elements the null
    lhs is the only unknown source, so the masked result is parity-equal to pandas. Null element,
    bool/string mixed with number, or non-literal element -> decline (NIE)."""
    import polars as pl
    from graphistry.compute.gfql.expr_parser import Literal
    if not items or not all(isinstance(it, Literal) and it.value is not None for it in items):
        return None
    literals: List[Literal] = [it for it in items if isinstance(it, Literal)]
    cats = {_value_category(it.value) for it in literals}
    lhs_dtype = _expr_output_dtype(left)
    lhs_cat = _dtype_category(lhs_dtype)
    cross_numeric = cats <= {"int", "float"} and lhs_cat in ("int", "float")
    if not cross_numeric and (len(cats) != 1 or None in cats or lhs_cat != next(iter(cats))):
        return None
    values = [it.value for it in literals]
    member_expr = left
    if lhs_dtype == pl.String and any(_is_utc_z_iso_temporal_text(v) for v in values):
        # Same Z-normalization as the comparison path: otherwise
        # `n.ts_txt IN [datetime('...')]` never matched what `= datetime('...')` matches.
        values = [v[:-1] if _is_utc_z_iso_temporal_text(v) else v for v in values]
        member_expr = _strip_utc_z_expr(left)
    result = pl.when(left.is_null()).then(pl.lit(None, dtype=pl.Boolean)).otherwise(
        is_in_values(member_expr, values, lhs_dtype))
    return result if left.meta.root_names() else result.first()


def _is_node_binding(alias: str, columns: Sequence[str]) -> bool:
    """Require both declared node provenance and a surviving physical identity shape."""
    import polars as pl

    node_id = _NODE_ID.get()
    return alias in _NODE_ALIASES.get() and alias in columns and node_id is not None and (
        (_SCHEMA.get().get(alias) == pl.Boolean and node_id in columns)
        or f"{alias}.{node_id}" in columns
    )


class PropertyOfValueError(ValueError):
    """A dotted property read of a projected non-entity value; the polars chain wraps it as pandas'
    ``execute_call`` wraps the same ValueError."""


def _projected_value_read(name: str, prop: str, columns: Sequence[str]) -> Optional[ValueColumnRead]:
    """How ``name.prop`` lowers when ``name`` is a projected value column; None for an alias, a binding-row
    alias (``name.*`` columns) or a hidden reentry property, which resolve as before."""
    from graphistry.compute.gfql.cypher.reentry.naming import _is_hidden_reentry_property
    value_columns = _VALUE_COLUMNS.get()
    if value_columns is None or name not in value_columns or _is_hidden_reentry_property(prop):
        return None
    if any(col.startswith(f"{name}.") for col in columns):
        return None
    return value_columns[name]


def _polars_static_property_subscript_key(key_node: ExprNode) -> Optional[str]:
    """Return the static property name admitted by the native projection lowerer."""
    from graphistry.compute.gfql.expr_parser import BinaryOp, Literal
    if isinstance(key_node, Literal) and isinstance(key_node.value, str):
        return key_node.value
    if isinstance(key_node, BinaryOp) and key_node.op == "+":
        left_operand, right_operand = key_node.left, key_node.right
        if (isinstance(left_operand, Literal) and isinstance(left_operand.value, str)
                and isinstance(right_operand, Literal) and isinstance(right_operand.value, str)):
            return left_operand.value + right_operand.value
    return None


def _has_frame_independent_polars_decline(node: ExprNode) -> bool:
    """Find expression forms the shared projection lowerer always declines."""
    from graphistry.compute.gfql.expr_parser import (
        BinaryOp, CaseWhen, FunctionCall, IsNullOp, ListComprehension, ListLiteral,
        MapLiteral, PropertyAccessExpr, QuantifierExpr, SliceExpr, SubscriptExpr, UnaryOp,
    )
    if isinstance(node, SubscriptExpr):
        if _polars_static_property_subscript_key(node.key) is None:
            return True
        return (_has_frame_independent_polars_decline(node.value)
                or _has_frame_independent_polars_decline(node.key))
    if isinstance(node, SliceExpr):
        return True
    if isinstance(node, BinaryOp):
        return (_has_frame_independent_polars_decline(node.left)
                or _has_frame_independent_polars_decline(node.right))
    if isinstance(node, UnaryOp):
        return _has_frame_independent_polars_decline(node.operand)
    if isinstance(node, IsNullOp):
        return _has_frame_independent_polars_decline(node.value)
    if isinstance(node, FunctionCall):
        return any(_has_frame_independent_polars_decline(arg) for arg in node.args)
    if isinstance(node, CaseWhen):
        return (_has_frame_independent_polars_decline(node.condition)
                or _has_frame_independent_polars_decline(node.when_true)
                or _has_frame_independent_polars_decline(node.when_false))
    if isinstance(node, ListLiteral):
        return any(_has_frame_independent_polars_decline(item) for item in node.items)
    if isinstance(node, MapLiteral):
        return any(_has_frame_independent_polars_decline(value) for _, value in node.items)
    if isinstance(node, PropertyAccessExpr):
        return _has_frame_independent_polars_decline(node.value)
    if isinstance(node, QuantifierExpr):
        return (_has_frame_independent_polars_decline(node.source)
                or _has_frame_independent_polars_decline(node.predicate))
    if isinstance(node, ListComprehension):
        return (_has_frame_independent_polars_decline(node.source)
                or (node.predicate is not None
                    and _has_frame_independent_polars_decline(node.predicate))
                or (node.projection is not None
                    and _has_frame_independent_polars_decline(node.projection)))
    return False



def preflight_polars_with_items(items: Sequence[SelectItem]) -> bool:
    """Reject only WITH items the shared expression lowerer must decline without frame data.

    Entity/label identity and column-type decisions need traversal schemas, so those items are
    deferred to the ordinary projection path instead of being guessed here.
    """
    from graphistry.compute.gfql.expr_parser import GFQLExprParseError, parse_expr
    if not isinstance(items, list):
        return False
    for item in items:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            return False
        alias, expression = item
        if not isinstance(alias, str):
            return False
        if not isinstance(expression, str):
            if isinstance(expression, (bool, int, float, type(None))):
                continue
            return False
        try:
            node = parse_expr(expression)
        except GFQLExprParseError:
            continue
        if _has_frame_independent_polars_decline(node):
            return False
    return True


def lower_expr(node: ExprNode, columns: Sequence[str]) -> Optional[pl.Expr]:
    """Lower a parsed cypher ExprNode to a polars expression, or None to defer."""
    import polars as pl
    from graphistry.compute.gfql.expr_parser import (
        Identifier, Literal, BinaryOp, UnaryOp, IsNullOp, PropertyAccessExpr, SubscriptExpr, FunctionCall, CaseWhen,
        ListLiteral,
    )

    if isinstance(node, Literal):
        return pl.lit(node.value)
    if isinstance(node, CaseWhen):
        cond = lower_expr(node.condition, columns)
        wt = lower_expr(node.when_true, columns)
        wf = lower_expr(node.when_false, columns)
        if cond is None or wt is None or wf is None:
            return None
        true_kind = _case_branch_value_kind(_expr_output_dtype(wt))
        false_kind = _case_branch_value_kind(_expr_output_dtype(wf))
        if true_kind is not None and false_kind is not None and true_kind != false_kind:
            from graphistry.compute.exceptions import ErrorCode, GFQLUnsupportedError
            raise GFQLUnsupportedError(
                ErrorCode.E110,
                "CASE branches return incompatible Cypher value types",
                field="expression",
                value=sorted([true_kind, false_kind]),
                suggestion="Use an explicit cast so both branches have the same value type.",
            )
        # cast cond to Boolean: a Null-dtype/3-valued WHEN takes the ELSE branch (Cypher,
        # matching pandas); no-op on a real Boolean.
        return pl.when(cond.cast(pl.Boolean)).then(wt).otherwise(wf)
    if isinstance(node, FunctionCall):
        return _lower_function(node, columns)
    if isinstance(node, ListLiteral):
        return _lower_list_literal(node.items, columns)
    if isinstance(node, SubscriptExpr) and isinstance(node.value, Identifier):
        key = _polars_static_property_subscript_key(node.key)
        if key is None:
            return None
        alias = node.value.name
        # Bare-property fallback is safe only for Boolean entity markers, not map columns.
        if (
            f"{alias}.{key}" not in columns
            and key != _NODE_ID_TOKEN
            and not (
                key == alias
                and (
                    shadow_restore_column(alias) in columns
                    or (alias in _NODE_ALIASES.get() and alias in columns)
                )
            )
            and _SCHEMA.get().get(alias) != pl.Boolean
        ):
            return None
        return lower_expr(PropertyAccessExpr(node.value, key), columns)
    if isinstance(node, Identifier):
        if node.name in columns:
            return pl.col(node.name)
        # Bare whole-entity identity sentinel -> the graph node-id column (pandas
        # _gfql_resolve_token bare form). Only when the id column is actually present;
        # otherwise decline (None -> NIE) rather than invent a column.
        if node.name == _NODE_ID_TOKEN:
            node_id = _NODE_ID.get()
            if node_id is not None and node_id in columns:
                return pl.col(node_id)
        return None
    if isinstance(node, PropertyAccessExpr):
        if isinstance(node.value, Identifier):
            value_read = _projected_value_read(node.value.name, node.property, columns)
            if value_read == "null":
                return pl.lit(None, dtype=pl.Null)  # a property of null is null; no property type to infer
            if value_read == "decline":
                return None
            if value_read == "type_error":
                raise PropertyOfValueError(  # same type error as the pandas row evaluator
                    "unsupported row expression: property access requires a graph element alias, entity value, "
                    f"or map in {'ast property access .' + node.property!r}"
                )
            if (
                node.value.name == node.property
                and shadow_restore_column(node.value.name) not in columns
                and node.value.name in columns
                and _SCHEMA.get().get(node.value.name) == pl.Boolean
            ):
                # ``rows(source=alias)`` keeps the Boolean alias marker under its
                # plain name. When no restored source field exists, alias.alias is
                # a missing property, not the marker's value.
                from graphistry.compute.gfql.row.pipeline import RowPipelineMixin
                RowPipelineMixin._gfql_report_absent_property(
                    f"{node.value.name}.{node.property}"
                )
                return pl.lit(None)
            src = _resolve_property(node.value.name, node.property, columns)
            if src is not None:
                return pl.col(src)
            if (_NODE_ID.get() in columns
                    and _SCHEMA.get().get(node.value.name) == pl.Boolean):
                from graphistry.compute.gfql.row.pipeline import RowPipelineMixin
                RowPipelineMixin._gfql_report_absent_property(f"{node.value.name}.{node.property}")
                return pl.lit(None)
            alias_prefix = f"{node.value.name}."
            if (node.value.quoted or "." not in node.value.name) and any(
                isinstance(col, str) and col.startswith(alias_prefix) for col in columns
            ):
                # A real property pruned from the projected state must decline; only report it absent when the source frame lacks it too.
                source_columns = _ALIAS_FRAME_COLUMNS.get()
                if source_columns is not None and node.property in source_columns.get(node.value.name, frozenset()):
                    return None
                # Known alias, absent property: same strictness report and null as the pandas row pipeline.
                from graphistry.compute.gfql.row.pipeline import RowPipelineMixin
                RowPipelineMixin._gfql_report_absent_property(f"{node.value.name}.{node.property}")
                return pl.lit(None)
        return None
    if isinstance(node, BinaryOp):
        if node.op in {"contains", "starts_with", "ends_with"}:
            left = lower_expr(node.left, columns)
            right = lower_expr(node.right, columns)
            if left is None or right is None:
                return None
            left_dtype = _expr_output_dtype(left)
            right_dtype = _expr_output_dtype(right)
            if left_dtype is None or right_dtype is None:
                return None  # unknown dtype: decline rather than answer null
            if left_dtype in (pl.Categorical, pl.Enum):  # categorical strings match like strings, as in WHERE
                left, left_dtype = left.cast(pl.String), pl.String()
            if right_dtype in (pl.Categorical, pl.Enum):
                right, right_dtype = right.cast(pl.String), pl.String()
            if left_dtype not in (pl.String, pl.Null) or right_dtype not in (pl.String, pl.Null):
                return pl.lit(None, dtype=pl.Boolean)
            if left_dtype == pl.Null or right_dtype == pl.Null:
                return pl.lit(None, dtype=pl.Boolean)
            if node.op == "contains":
                return left.str.contains(right, literal=True)
            if node.op == "starts_with":
                return left.str.starts_with(right)
            return left.str.ends_with(right)
        if node.op == "in" and isinstance(node.right, ListLiteral):
            # x IN [literals] on the row-expression surface (distinct from the WHERE/IsIn
            # predicate path); 3-valued, parity-checked. Non-literal/non-list RHS falls
            # through to the generic handler (-> None -> NIE).
            left = lower_expr(node.left, columns)
            if left is None:
                return None
            return _lower_in(left, node.right.items, columns)
        if (
            node.op == "in"
            and isinstance(node.right, PropertyAccessExpr)
            and node.right.property.startswith("__cypher_reentry___gfql_node_identity_list_")
        ):
            # Preserve null-LHS UNKNOWN semantics for collected native-identity lists.
            left = lower_expr(node.left, columns)
            right = lower_expr(node.right, columns)
            if left is None or right is None:
                return None
            right_dtype = _expr_output_dtype(right)
            if not isinstance(right_dtype, pl.List):
                return None
            left_dtype = _expr_output_dtype(left)
            if right_dtype.inner != left_dtype:
                return None
            return pl.when(left.is_null()).then(
                pl.lit(None, dtype=pl.Boolean)
            ).otherwise(right.list.contains(left))
        # decline (NIE): temporal arithmetic — duration({...}) lowers to an ISO duration STRING
        # ('PT6M'), so +/- would become string concatenation (silent wrong answer); pandas handles it.
        if node.op in ("+", "-") and (_is_iso_duration_literal(node.left) or _is_iso_duration_literal(node.right)):
            return None
        if node.op == "^":
            lhs = lower_expr(node.left, columns)
            rhs = lower_expr(node.right, columns)
            if lhs is None or rhs is None:
                return None
            ldt, rdt = _expr_output_dtype(lhs), _expr_output_dtype(rhs)
            if ldt == pl.Boolean or rdt == pl.Boolean or _is_cross_type(ldt, rdt):
                return None
            # decline (NIE) unless both operands are numeric (or a null literal): a same-type string pair would
            # otherwise be cast to Float64 and answer where pandas rejects it.
            if any(dt is not None and dt != pl.Null and not _dtype_is_numeric(dt) for dt in (ldt, rdt)):
                return None
            return lhs.cast(pl.Float64) ** rhs.cast(pl.Float64)
        # decline (NIE): ORDERING two ISO temporal constructor-string literals = lexicographic
        # (wrong across timezones). Only literal-vs-literal ordering declines: =/<> are
        # lexicographically correct, and literal-vs-real-string-column must NOT decline.
        if node.op in _ORDER_OPS and _is_iso_temporal_literal(node.left) and _is_iso_temporal_literal(node.right):
            return None
        # decline (NIE): TEMPORAL column vs ISO constructor-string literal (n.ts > date('2020-01-15'))
        # — the constructor lowers to a STRING literal, so Datetime/Date vs string makes polars raise
        # InvalidOperationError; pandas compares temporally. A String column holding ISO text is NOT
        # temporal here and still computes lexicographically. (The chain p.gt(date(...)) predicate
        # carries a typed value + schema dtype and IS lowered natively in predicates.py.)
        if node.op in _NAN_GUARD_OPS:
            temporal = _lower_temporal_literal_comparison(node, columns)
            if temporal is not None:
                return temporal
        if node.op in _NAN_GUARD_OPS and (
            (_is_iso_temporal_literal(node.left) and _is_temporal_column_ref(node.right, columns))
            or (_is_iso_temporal_literal(node.right) and _is_temporal_column_ref(node.left, columns))
        ):
            return None
        if node.op in _NAN_GUARD_OPS:
            z_normalized = _lower_utc_z_normalized_comparison(node, columns)
            if z_normalized is not None:
                return _apply_binop(node.op, z_normalized[0], z_normalized[1])
        left = lower_expr(node.left, columns)
        right = lower_expr(node.right, columns)
        if left is None or right is None:
            return None
        ldt = rdt = None
        if node.op in _ARITH_OPS:
            ldt, rdt = _expr_output_dtype(left), _expr_output_dtype(right)
            if isinstance(ldt, pl.List) or isinstance(rdt, pl.List):
                left, right = _align_list_operand_ints(left, right, ldt, rdt)
                ldt, rdt = _expr_output_dtype(left), _expr_output_dtype(right)
        if node.op == "+":
            if isinstance(ldt, pl.List) and rdt == ldt:
                return left.list.concat(right)
            if isinstance(ldt, pl.List) and rdt == ldt.inner:
                return left.list.concat(pl.concat_list(right))
            if isinstance(rdt, pl.List) and ldt == rdt.inner:
                return pl.concat_list(left).list.concat(right)
            if isinstance(ldt, pl.List) and isinstance(node.right, Identifier):
                if node.right.name in _ALL_NULL_COLUMNS.get():
                    return left.list.concat(pl.concat_list(right.cast(ldt.inner)))
            if isinstance(rdt, pl.List) and isinstance(node.left, Identifier):
                if node.left.name in _ALL_NULL_COLUMNS.get():
                    return pl.concat_list(left.cast(rdt.inner)).list.concat(right)
        # decline (NIE): polars list arithmetic is elementwise ([1] + [2] = [3]), never Cypher's join/append.
        if node.op in _ARITH_OPS and (isinstance(ldt, pl.List) or isinstance(rdt, pl.List)):
            return None
        if node.op in _NUMSTR_OPS:
            # decline (NIE): numeric-vs-string-like makes polars raise (compare AND arithmetic;
            # incl. AllOf-nested, all-null→String, Categorical). Output dtypes catch
            # int/int→Float division + function results AST inference missed.
            if node.op not in _ARITH_OPS:
                ldt, rdt = _expr_output_dtype(left), _expr_output_dtype(right)
            if _is_cross_type(ldt, rdt):
                return None
            # decline (NIE): Boolean modulo — pandas raises GFQLTypeError on n.flag % 2 while
            # polars computes it (bool→int). Verified bool +,-,*,/ are IDENTICAL on both
            # engines; only % diverges.
            if node.op == "%" and (ldt == pl.Boolean or rdt == pl.Boolean):
                return None
            if _orders_boolean_against_number(node.op, ldt, rdt):
                return pl.lit(None, dtype=pl.Boolean)
            if (
                node.op in ("/", "%")
                and ldt is not None and rdt is not None
                and _dtype_is_numeric(ldt) and _dtype_is_numeric(rdt)
                and ldt != pl.Boolean and rdt != pl.Boolean
            ):
                both_int = _dtype_is_int(ldt) and _dtype_is_int(rdt)
                if node.op == "/" and both_int:
                    if not _nonzero_int_literal(node.right):
                        return None
                    return (left.abs() // right.abs()) * left.sign() * right.sign()
                if node.op == "%":
                    if both_int:
                        if not _nonzero_int_literal(node.right):
                            return None
                        quotient = (left.abs() // right.abs()) * left.sign() * right.sign()
                        return left - quotient * right
                    true_q = left / right
                    quotient = pl.when(true_q >= 0).then(true_q.floor()).otherwise(true_q.ceil())
                    return left - quotient * right
        result = _apply_binop(node.op, left, right)
        if result is not None and node.op in _NAN_GUARD_OPS:
            result = _nan_guard(
                result, node.op, left, right, ldt, rdt,
                left_nan_free=_operand_is_nan_free_column(node.left, columns),
                right_nan_free=_operand_is_nan_free_column(node.right, columns),
            )
        return result
    if isinstance(node, UnaryOp):
        operand = lower_expr(node.operand, columns)
        if operand is None:
            return None
        if node.op == "+":
            return operand
        if node.op == "-":
            return operand if _expr_output_dtype(operand) == pl.Null else -operand
        if node.op == "not":
            # Cast to Boolean so NOT null (Null-dtype lit) yields null (Cypher 3VL: NOT null =
            # null) instead of raising `dtype Null not supported in 'not' operation`; no-op
            # on a real Boolean column.
            return ~operand.cast(pl.Boolean)
        assert_never(node.op)
    if isinstance(node, IsNullOp):
        value = lower_expr(node.value, columns)
        if value is None:
            return None
        return value.is_not_null() if node.negated else value.is_null()
    return None


def lower_expr_str(expr: str, columns: Sequence[str]) -> Optional[pl.Expr]:
    """Parse + lower an expression string; None if unparseable or not lowerable."""
    import polars as pl
    if expr in columns:
        return pl.col(expr)
    parse = _parser()
    if parse is None:
        return None
    try:
        node = parse(expr)
    except Exception:
        return None
    return lower_expr(node, columns)


def _bare_column_ast(node: ExprNode, alias: str) -> Optional[ExprNode]:
    """Rewrite ``alias.prop`` property access to the BARE column ``prop``; None to decline.

    Used by callers that hold ONE alias's own frame (bare column names) rather than the
    joined row table (``alias.col`` names). ``alias.col -> col`` is a bijection over that
    frame's columns, so lowering the rewritten tree against the bare schema builds the SAME
    polars expression the row table would build against the prefixed schema.

    Declines (returns None):
    - a property access on any OTHER alias -- that alias's columns are not in this frame, and
      the row-table route cannot resolve them either (``_resolve_property`` -> None -> NIE);
    - a BARE ``Identifier`` -- no bare name is a column of the prefixed row table, so the
      row-table route declines it and accepting it here would invent a resolution. The one
      exception is the whole-entity identity sentinel ``__gfql_node_id__``, which the
      row-table route DOES resolve through ``_NODE_ID``; this frame publishes no identity
      column, so it is declined here too. That decline costs only speed -- the caller falls
      back and the row-table route answers it -- and never changes an answer;
    - any node type outside the set ``lower_expr`` itself handles (map/subscript/slice/
      quantifier/comprehension/wildcard), which ``lower_expr`` declines anyway.
    """
    from graphistry.compute.gfql.expr_parser import (
        BinaryOp, CaseWhen, FunctionCall, Identifier, IsNullOp, ListLiteral, Literal,
        PropertyAccessExpr, UnaryOp,
    )
    if isinstance(node, PropertyAccessExpr):
        if isinstance(node.value, Identifier) and node.value.name == alias:
            return Identifier(name=node.property)
        return None
    if isinstance(node, Literal):
        return node
    if isinstance(node, BinaryOp):
        left = _bare_column_ast(node.left, alias)
        right = _bare_column_ast(node.right, alias)
        if left is None or right is None:
            return None
        return BinaryOp(op=node.op, left=left, right=right)
    if isinstance(node, UnaryOp):
        operand = _bare_column_ast(node.operand, alias)
        return None if operand is None else UnaryOp(op=node.op, operand=operand)
    if isinstance(node, IsNullOp):
        value = _bare_column_ast(node.value, alias)
        return None if value is None else IsNullOp(value=value, negated=node.negated)
    if isinstance(node, CaseWhen):
        condition = _bare_column_ast(node.condition, alias)
        when_true = _bare_column_ast(node.when_true, alias)
        when_false = _bare_column_ast(node.when_false, alias)
        if condition is None or when_true is None or when_false is None:
            return None
        return CaseWhen(condition=condition, when_true=when_true, when_false=when_false)
    if isinstance(node, ListLiteral):
        items: List[ExprNode] = []
        for item in node.items:
            rewritten_item = _bare_column_ast(item, alias)
            if rewritten_item is None:
                return None
            items.append(rewritten_item)
        return ListLiteral(items=tuple(items))
    if isinstance(node, FunctionCall):
        args: List[ExprNode] = []
        for arg in node.args:
            rewritten_arg = _bare_column_ast(arg, alias)
            if rewritten_arg is None:
                return None
            args.append(rewritten_arg)
        return FunctionCall(name=node.name, args=tuple(args), distinct=node.distinct)
    return None


# Memo for `lower_single_alias_predicate`. Its callers re-lower a handful of predicate STRINGS,
# fixed per query, once per execution -- and the lowering is NOT cheap (parse, then a
# schema-width LazyFrame probe per operand in `_expr_output_dtype`). Bounded LRU so a
# long-lived process running unboundedly many distinct queries cannot grow it without limit.
#: (expr, alias, columns_nan_free, ((col, dtype-repr), ...)) -- see `_single_alias_cache_key`.
_SingleAliasKey = Tuple[str, str, bool, Tuple[Tuple[str, str], ...]]
_SINGLE_ALIAS_CACHE: "OrderedDict[_SingleAliasKey, Optional[pl.Expr]]" = OrderedDict()
_SINGLE_ALIAS_CACHE_MAX = 512


register_clearable_dict("_SINGLE_ALIAS_CACHE", _SINGLE_ALIAS_CACHE)


def _single_alias_cache_key(
    expr: str, alias: str, schema: Mapping[str, "pl.DataType"], columns_nan_free: bool
) -> _SingleAliasKey:
    """Every input the lowered expression depends on, in one hashable key.

    A missing input serves a stale expression, i.e. a silent wrong answer, so
    completeness is pinned in ``test_single_alias_cache_key.py`` -- including the
    non-obvious one: the key holds ``str(dtype)``, not the dtype OBJECT, because
    polars equates a dtype class with its parameterized instances
    (``Datetime == Datetime('ns')``) and they would collide as dict keys.

    Parser AVAILABILITY is deliberately NOT keyed: it is a property of the process,
    not of the arguments, so the caller probes it BEFORE consulting the memo -- which
    also means no cached entry can outlive a parser that has gone away.
    """
    return (expr, alias, columns_nan_free, tuple((k, str(v)) for k, v in schema.items()))


def lower_single_alias_predicate(
    expr: str, alias: str, schema: Mapping[str, "pl.DataType"], *, columns_nan_free: bool = False
) -> Optional[pl.Expr]:
    """Lower a single-alias predicate STRING against a BARE-column frame schema; None to defer.

    The parity seam for callers that filter one alias's own frame directly instead of routing
    the predicate through ``where_rows_polars`` on a prefixed row table. Both routes run the
    SAME parser and the SAME ``lower_expr`` under the SAME ``_SCHEMA`` dtypes, and
    ``where_rows_polars`` does nothing to the lowered expression but ``table.filter(...)`` --
    so ``frame.filter(lower_single_alias_predicate(...))`` is value-identical to the where_rows
    route by construction, including every decline (a decline here is a decline there, i.e. the
    caller's fallback reaches the row op's designed NotImplementedError rather than guessing).

    ``_NODE_ID`` is pinned to None: this frame has no row-table identity column, so the bare
    ``__gfql_node_id__`` sentinel must resolve to nothing, exactly as it does on the prefixed
    row table where the sentinel is not a column either.

    ``columns_nan_free`` (default False = fully guarded) declares this frame's float COLUMNS
    already NaN-free, which lets a comparison against a bare column skip the IEEE NaN mask; see
    ``lowering_context.COLUMNS_NAN_FREE`` and ``_operand_is_nan_free_column``. Only a caller
    filtering a gfql-INGESTED frame may set it; computed float operands stay masked either way.

    MEMOIZED on ``_single_alias_cache_key`` (see there for why that key is complete). The
    returned ``pl.Expr`` is safe to hand out repeatedly: a polars expression is an immutable
    plan fragment naming columns symbolically -- ``frame.filter(e)`` builds a new plan and
    neither mutates ``e`` nor binds it to that frame -- so one expression applies to any frame
    whose schema matches the key, which is the only frame the key can be reached with.
    """
    if _parser() is None:
        return None  # not keyable (process state, not an argument) -> never memoized
    key = _single_alias_cache_key(expr, alias, schema, columns_nan_free)
    if key in _SINGLE_ALIAS_CACHE:
        try:
            _SINGLE_ALIAS_CACHE.move_to_end(key)
            # The read stays INSIDE the try: a concurrent eviction or a registry
            # clear_all() landing between move_to_end and this lookup must degrade
            # to a recompute, never surface KeyError to the caller.
            return _SINGLE_ALIAS_CACHE[key]
        except KeyError:  # concurrent eviction/clear; recompute-safe
            pass
    lowered = _lower_single_alias_predicate_uncached(expr, alias, schema, columns_nan_free)
    _SINGLE_ALIAS_CACHE[key] = lowered
    # Eviction races can only DROP an entry (a redundant recompute), never fabricate a hit.
    while len(_SINGLE_ALIAS_CACHE) > _SINGLE_ALIAS_CACHE_MAX:
        try:
            _SINGLE_ALIAS_CACHE.popitem(last=False)
        except KeyError:  # pragma: no cover - concurrent eviction
            break
    return lowered


def _lower_single_alias_predicate_uncached(
    expr: str, alias: str, schema: Mapping[str, "pl.DataType"], columns_nan_free: bool
) -> Optional[pl.Expr]:
    """``lower_single_alias_predicate`` without the memo (also the unit-test seam for it)."""
    parse = _parser()
    if parse is None:
        return None
    try:
        node = parse(expr)
    except Exception:
        return None
    bare = _bare_column_ast(node, alias)
    if bare is None:
        return None
    schema_token = _SCHEMA.set(dict(schema))
    probe_token = _SCHEMA_PROBE.set(None)
    node_id_token = _NODE_ID.set(None)
    nan_free_token = _COLUMNS_NAN_FREE.set(columns_nan_free)
    try:
        return lower_expr(bare, list(schema))
    finally:
        _SCHEMA_PROBE.reset(probe_token)
        _SCHEMA.reset(schema_token)
        _NODE_ID.reset(node_id_token)
        _COLUMNS_NAN_FREE.reset(nan_free_token)


def lower_select_items(items: Sequence[SelectItem], columns: Sequence[str]) -> Optional[List["pl.Expr"]]:
    """Lower projection items [(alias, expr) | 'col'] to polars exprs, or None."""
    out: List["pl.Expr"] = []
    for item in items:
        alias: str
        expr: JSONVal
        if isinstance(item, str):
            alias, expr = item, item
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            alias, expr = str(item[0]), item[1]
        else:
            return None
        if not isinstance(expr, str):
            # Non-string value = constant literal (e.g. synthetic __cypher_group__=1 for
            # keyless aggregation).
            import polars as pl
            out.append(pl.lit(expr).alias(alias))
            continue
        lowered = lower_expr_str(expr, columns)
        if lowered is None:
            return None
        out.append(lowered.alias(alias))
    return out


def lower_order_by_keys(keys: Sequence[OrderKey], columns: Sequence[str]) -> Optional[Tuple[List["pl.Expr"], List[bool]]]:
    """Lower order_by [(expr, direction)] to (polars exprs, descending flags)."""
    exprs: List["pl.Expr"] = []
    descending: List[bool] = []
    for key in keys:
        if not isinstance(key, (list, tuple)) or len(key) != 2:
            return None
        expr, direction = key
        if not isinstance(expr, str) or not isinstance(direction, str):
            return None
        lowered = lower_expr_str(expr, columns)
        if lowered is None:
            return None
        exprs.append(lowered)
        descending.append(direction.lower() == "desc")
    return exprs, descending


def _active_table(g: Plottable) -> Any:
    if g._nodes is not None:
        return g._nodes
    return g._edges


def _rewrap(g: Plottable, table_df: Any) -> Plottable:
    """Set the new active row table (mirrors frame_ops.row_table for polars)."""
    from graphistry.compute.gfql.row import frame_ops
    from graphistry.compute.gfql.row.pipeline import _RowPipelineAdapter
    return frame_ops.row_table(_RowPipelineAdapter(g), table_df)


@dataclass(frozen=True)
class RowFinishFusion:
    """Outcome of fusing the count-by-key suffix into the ROW_FINISH collect."""
    applied: bool
    reason: str


@dataclass(frozen=True)
class FusedRowFinishFrame:
    """The fused lazy frame (None = declined) plus the outcome reason."""
    frame: Optional["pl.LazyFrame"]
    reason: str


@dataclass(frozen=True)
class BindingRowsOutcome:
    """The bindings-row graph (None = declined) plus the frozen ROW_FINISH fusion outcome."""
    graph: Optional[Plottable]
    fusion: Optional[RowFinishFusion] = None


_BINDING_ROWS_DECLINED = BindingRowsOutcome(graph=None)


def _fused_row_finish_frame(
    joined_state: "pl.LazyFrame",
    fused: RowFinishAggregate,
    rows_graph: Plottable,
) -> FusedRowFinishFrame:
    """Apply a fused count-by-key suffix on the lazy binding rows.

    The counts conform through ``polars_conform_agg_dtype`` (Int64 like pandas and
    cuDF, not Polars' UInt32 kernel dtype) and the final sort is the suffix's own
    ORDER BY, which the shared suffix parse has already checked covers the group key.
    """
    import polars as pl
    from graphistry.compute.gfql.agg_types import polars_conform_agg_dtype

    joined_names = set(joined_state.collect_schema().names())
    aliases: Dict[str, str] = {}
    for alias, ref in fused.aliases:
        if ref.text not in joined_names:
            return FusedRowFinishFrame(None, f"with_ alias column {ref.text!r} is not a binding-rows column")
        aliases[alias] = ref.text
    source_col = aliases.get(fused.key.text, fused.key.text)
    if source_col not in joined_names:
        return FusedRowFinishFrame(None, f"group key {source_col!r} is not a binding-rows column")
    state = joined_state
    for text in fused.filters:
        lowered = _lower_row_predicate(rows_graph, _active_table(rows_graph), text, data_known=False)
        if lowered is None:
            return FusedRowFinishFrame(None, f"where_rows expression {text!r} is not lowerable")
        state = state.filter(lowered)
    state_schema = state.collect_schema()
    state_names = set(state_schema.names())
    aggs: List[pl.Expr] = []
    for agg in fused.aggregates:
        if agg.input_column is None:
            aggs.append(polars_conform_agg_dtype(pl.len().fill_null(0), agg.kind, None, agg.output))
            continue
        src = aliases.get(agg.input_column.text, agg.input_column.text)
        if src not in state_names:
            return FusedRowFinishFrame(None, f"count input column {src!r} is not a binding-rows column")
        aggs.append(polars_conform_agg_dtype(
            pl.col(src).count().fill_null(0), agg.kind, state_schema.get(src), agg.output))
    grouped = state.group_by(pl.col(source_col).alias(fused.key.text)).agg(aggs)
    grouped_names = set(grouped.collect_schema().names())
    if fused.projection is not None:
        exprs: List[pl.Expr] = []
        for alias, ref in fused.projection:
            if ref.text not in grouped_names:
                return FusedRowFinishFrame(None, f"projection column {ref.text!r} is missing after group_by")
            exprs.append(pl.col(ref.text).alias(alias))
        grouped = grouped.select(exprs)
        grouped_names = set(grouped.collect_schema().names())
    by: List[str] = []
    desc: List[bool] = []
    nulls_last: List[bool] = []
    for col_name, asc in fused.order:
        if col_name not in grouped_names:
            return FusedRowFinishFrame(None, f"order column {col_name!r} is missing after the projection")
        by.append(col_name)
        desc.append(not asc)
        nulls_last.append(asc)
    grouped = grouped.sort(by, descending=desc, nulls_last=nulls_last)
    return FusedRowFinishFrame(grouped, "count-by-key suffix fused into the ROW_FINISH lazy plan")


#: Holds the row count of a binding table with nothing to carry. Dropped by name, so no user column or alias may match it.
ROWS_HEIGHT_COL = f"__gfql_rows_height_{uuid4().hex}__"


def drop_rows_height_column(g: Plottable) -> Plottable:
    """Return ``g`` without the row-count column of an empty-schema binding table."""
    table = g._nodes
    if table is None or ROWS_HEIGHT_COL not in table.columns:
        return g
    out = g.bind()
    out._nodes = table.drop(ROWS_HEIGHT_COL)
    return out


def _apply_pre_collect_predicates(
    joined_state: "pl.LazyFrame",
    specs: "Optional[PreCollectPredicates]",
) -> "Optional[pl.LazyFrame]":
    """Filter the binding rows by the scheduled residual predicates before the ROW_FINISH collect.

    CPU-only: the GPU target declines the seam (pre-collect filtering is a host-side plan
    edit), and every decline records its own reason on the ``q2_scheduled_precollect`` seam
    so ``gfql_explain`` shows why the seam did or did not serve.
    """
    import polars as pl
    from graphistry.compute.gfql.index.api import record_fast_path_decision
    from graphistry.compute.gfql.lazy import ExecutionTarget, active_target

    def _record(served: bool, reason: str) -> None:
        record_fast_path_decision(
            path="q2_scheduled_precollect",
            served=served,
            reason=reason,
            engine="polars",
        )

    if not specs:
        return None
    if active_target() is ExecutionTarget.GPU:
        _record(False, "GPU target declines the pre-collect seam")
        return None
    schema = joined_state.collect_schema()
    names_list = schema.names()
    lowered_exprs: List[pl.Expr] = []
    for spec in specs:
        if spec.get("kind") != "expr":
            _record(False, "pre-collect predicate kind is not expr")
            return None
        text, left_col, right_col = spec.get("text"), spec.get("left_column"), spec.get("right_column")
        if text is None or left_col is None or right_col is None:
            _record(False, "pre-collect predicate spec is incomplete")
            return None
        if left_col not in names_list or right_col not in names_list:
            _record(False, "pre-collect predicate column is not in the joined state")
            return None
        if schema[left_col] != pl.Int64 or schema[right_col] != pl.Int64:
            _record(False, "pre-collect predicate columns are not Int64")
            return None
        predicate: str = text
        lowered = _lower_with_schema_map(schema, lambda: lower_expr_str(predicate, names_list))
        if lowered is None:
            _record(False, "pre-collect predicate expression is not lowerable")
            return None
        lowered_exprs.append(lowered)
    for lowered in lowered_exprs:
        joined_state = joined_state.filter(lowered)
    _record(True, "pre-collect seam applied the scheduled predicate(s)")
    return joined_state


def _finish_binding_rows_polars(
    g: Plottable,
    ops: "Sequence[ASTObject]",
    state: "PolarsFrameT",
    alias_frames: Dict[str, "PolarsFrameT"],
    node_id: str,
    attach_prop_aliases: Optional[Sequence[str]],
    *,
    decline_on_schema_error: bool,
    attach_prop_columns: Optional[Mapping[str, Sequence[str]]] = None,
    preserve_order: bool = True,
    fused_aggregate: Optional[RowFinishAggregate] = None,
    known_edge_rows: Optional[int] = None,
    row_finish_shape: Optional[RowFinishShape] = None,
    pre_collect_predicates: "Optional[PreCollectPredicates]" = None,
) -> BindingRowsOutcome:
    """Canonical property attachment/materialization for generic or indexed state.

    ``decline_on_schema_error`` reflects WHOSE state this is. The generic builder
    joins frames polars will not unify the way pandas implicitly does (int vs float
    join keys), so a ``SchemaError`` there is an honest decline. The indexed state
    comes from a helper that already checked those dtypes, so a ``SchemaError``
    there is a BUG and must surface rather than become a silent slow-path fallback.
    """
    import polars as pl
    from graphistry.compute.ast import ASTEdge, ASTNode
    from graphistry.compute.gfql.lazy import CpuCollectSite, collect as _lazy_collect
    from graphistry.compute.gfql.cypher.reentry.naming import (
        REENTRY_HIDDEN_COLUMN_PREFIX,
        REENTRY_ROW_TOKEN_OUTPUT,
        _reentry_hidden_column_name,
    )

    def names(frame: "Union[pl.DataFrame, pl.LazyFrame]") -> List[str]:
        return (
            frame.collect_schema().names()
            if isinstance(frame, pl.LazyFrame)
            else list(frame.columns)
        )

    fusion: Optional[RowFinishFusion] = None
    try:
        alias_columns = {alias: names(frame) for alias, frame in alias_frames.items()}
        property_names = [f"{alias}.{col}" for alias, columns in alias_columns.items() for col in columns]
        state_names = names(state)
        binding_order = generate_safe_column_name_from("__gfql_binding_order__", state_names + property_names)
        joined_state = state.lazy()
        if preserve_order:
            joined_state = joined_state.with_row_index(binding_order)
        attach_set = (
            None if attach_prop_aliases is None else set(attach_prop_aliases)
        )
        node_aliases: List[str] = [
            op._name
            for op in ops[::2]
            if isinstance(op, (ASTNode, ASTEdge)) and isinstance(op._name, str)
        ]
        edge_aliases = {
            op._name
            for op in ops
            if isinstance(op, ASTEdge) and isinstance(op._name, str)
        }
        node_attach_prop_columns: Optional[Mapping[str, Sequence[str]]] = None
        if attach_prop_columns is not None:
            filtered_attach = {
                alias: list(cols)
                for alias, cols in attach_prop_columns.items()
                if alias not in edge_aliases
            }
            node_attach_prop_columns = filtered_attach or None
        reentry_token_col = _reentry_hidden_column_name(REENTRY_ROW_TOKEN_OUTPUT)
        has_reentry_token = reentry_token_col in names(state)
        state_hidden_cols = [
            col for col in names(state)
            if has_reentry_token and col.startswith(REENTRY_HIDDEN_COLUMN_PREFIX)
        ]
        for alias in node_aliases:
            if attach_set is not None and alias not in attach_set:
                continue
            lookup_src = alias_frames[alias]
            if node_attach_prop_columns is None:
                attach_cols = [node_id] + [col for col in alias_columns[alias] if col != node_id]
            else:
                # projection pushdown: only the property columns the next select reads
                wanted = set(node_attach_prop_columns.get(alias) or ())
                attach_cols = [col for col in alias_columns[alias] if col in wanted]
                if not attach_cols:
                    continue
            lookup_exprs = [pl.col(node_id)] + [
                pl.col(col).alias(f"{alias}.{col}") for col in attach_cols
            ]
            tokenized_start_alias = (
                has_reentry_token
                and alias == node_aliases[0]
                and reentry_token_col in alias_columns[alias]
            )
            if tokenized_start_alias:
                lookup_exprs.append(pl.col(reentry_token_col))
            lookup = lookup_src.lazy().select(lookup_exprs)
            if has_reentry_token and not tokenized_start_alias:
                # Keep occurrence tokens on state rows; deduplicate non-start entity lookups.
                lookup_src = alias_frames[alias]
                hidden_cols = [
                    col for col in names(lookup_src)
                    if col.startswith(REENTRY_HIDDEN_COLUMN_PREFIX)
                ]
                if hidden_cols:
                    entity_attach_cols = [
                        col for col in attach_cols
                        if col not in hidden_cols
                    ]
                    lookup = lookup_src.drop(hidden_cols).lazy().select(
                        [pl.col(node_id)]
                        + [
                            pl.col(col).alias(f"{alias}.{col}")
                            for col in entity_attach_cols
                        ]
                    ).unique(subset=[node_id], keep="first", maintain_order=True)
            intentional_join_keys = {node_id, reentry_token_col} if tokenized_start_alias else {node_id}
            if (set(names(lookup)) - intentional_join_keys) & set(names(joined_state)):
                return _BINDING_ROWS_DECLINED
            if tokenized_start_alias:
                token_join_col = generate_safe_column_name_from(
                    "__gfql_reentry_token_join__", names(joined_state) + names(lookup)
                )
                lookup = lookup.with_columns(pl.col(reentry_token_col).alias(token_join_col))
                joined_state = joined_state.join(
                    lookup,
                    left_on=[alias, reentry_token_col],
                    right_on=[node_id, token_join_col],
                    how="left",
                )
            else:
                joined_state = joined_state.join(
                    lookup, left_on=alias, right_on=node_id, how="left",
                )
        if has_reentry_token and state_hidden_cols:
            joined_names = set(names(joined_state))
            for alias in node_aliases:
                if alias == node_aliases[0]:
                    continue
                alias_hidden = [
                    pl.col(col).alias(f"{alias}.{col}")
                    for col in state_hidden_cols
                    if f"{alias}.{col}" not in joined_names
                ]
                if alias_hidden:
                    joined_state = joined_state.with_columns(alias_hidden)
                    joined_names.update(
                        f"{alias}.{col}"
                        for col in state_hidden_cols
                    )
        _filtered_state = _apply_pre_collect_predicates(joined_state, pre_collect_predicates)
        if _filtered_state is not None:
            joined_state = _filtered_state
        out_df: Optional["pl.DataFrame"] = None
        if fused_aggregate is not None:
            hidden = {WALK_CURRENT_COL, binding_order}
            table_schema = {k: v for k, v in joined_state.collect_schema().items() if k not in hidden}
            rows_graph = _binding_rows_graph(g, ops, pl.DataFrame(schema=table_schema))
            fused = _fused_row_finish_frame(joined_state, fused_aggregate, rows_graph)
            fusion = RowFinishFusion(applied=fused.frame is not None, reason=fused.reason)
            if fused.frame is not None:
                try:
                    out_df = _lazy_collect(
                        fused.frame, site=CpuCollectSite.ROW_FINISH,
                        known_rows=known_edge_rows, shape_key=row_finish_shape,
                    )
                except pl.exceptions.SchemaError:  # the per-op path must raise or answer, not be declined away
                    fusion = RowFinishFusion(applied=False, reason="the fused plan raised a schema error")
        if out_df is None:
            if preserve_order:
                finished = joined_state.sort(binding_order)
                dropped = [WALK_CURRENT_COL, binding_order]
            else:
                finished = joined_state
                dropped = [WALK_CURRENT_COL]
            if all(col == WALK_CURRENT_COL for col in state_names):  # Polars 1.x: a frame without columns has no rows
                finished = finished.with_columns(pl.lit(True).alias(ROWS_HEIGHT_COL))
            out_df = _lazy_collect(
                finished.drop(dropped), site=CpuCollectSite.ROW_FINISH,
                known_rows=known_edge_rows, shape_key=row_finish_shape,
            )
    except pl.exceptions.SchemaError:
        if not decline_on_schema_error:
            raise
        return _BINDING_ROWS_DECLINED

    return BindingRowsOutcome(graph=_binding_rows_graph(g, ops, out_df), fusion=fusion)


def _binding_rows_graph(g: Plottable, ops: "Sequence[ASTObject]", table: "pl.DataFrame") -> Plottable:
    """``table`` as the active bindings-row table of ``ops``, with their declared aliases."""
    from graphistry.compute.ast import ASTNode

    out = _rewrap(g, table)
    out._gfql_rows_edge_aliases = {op._name for op in ops[1::2] if isinstance(op._name, str)}
    out._gfql_rows_node_aliases = {op._name for op in ops if isinstance(op, ASTNode) and isinstance(op._name, str)}
    return out


def _lower_row_predicate(
    g: Plottable, table: "pl.DataFrame", expr: str, *, data_known: bool = True
) -> "Optional[pl.Expr]":
    """A ``where_rows`` expression over ``table``, lowered with the row graph's identity and aliases.
    ``data_known=False``: ``table`` only carries a schema, its rows say nothing."""
    columns = list(table.columns)
    return _lower_with_schema(
        table, lambda: lower_expr_str(expr, columns), node_id=_active_node_id(g),
        node_aliases=_declared_node_aliases(g), g=g, data_known=data_known,
    )


_LowerT = TypeVar("_LowerT")
_MemoT = TypeVar("_MemoT")


def _declared_node_aliases(g: Plottable) -> Tuple[str, ...]:
    return tuple(g._gfql_rows_node_aliases or ())


def _active_node_id(g: Plottable) -> Optional[str]:
    """Use the binding base's ID identity after a row table detaches from graph nodes."""
    if g._node is not None:
        return g._node
    base_graph = g._gfql_rows_base_graph
    return None if base_graph is None else base_graph._node


def _lower_with_schema(table: "pl.DataFrame", fn: Callable[[], _LowerT],
                       node_id: Optional[str] = None, node_aliases: Sequence[str] = (),
                       g: Optional[Plottable] = None, data_known: bool = True) -> _LowerT:
    """Run a lowering callable with schema, node identity/aliases and projected value columns in context."""
    value_token = _VALUE_COLUMNS.set(_projected_value_columns(g, table, data_known) if g is not None else None)
    try:
        return _lower_with_schema_map(
            dict(table.schema), fn, node_id=node_id, node_aliases=node_aliases, source=table,
        )
    finally:
        _VALUE_COLUMNS.reset(value_token)


def _projected_value_columns(
    g: Plottable, table: "Union[pl.DataFrame, pl.LazyFrame]", data_known: bool = True
) -> Optional[Dict[str, ValueColumnRead]]:
    """Columns that are neither a carried MATCH alias (pandas ``_gfql_alias_marker_like``) nor internal,
    mapped to how pandas answers a dotted read of them: a type error for a boolean, number or list, null when
    every value is null, and a decline where the pandas answer depends on the values (strings, maps, temporals)."""
    import polars as pl
    node_aliases, edge_aliases = g._gfql_rows_node_aliases, g._gfql_rows_edge_aliases
    if node_aliases is None and edge_aliases is None:
        return None
    aliases = set(node_aliases or ()) | set(edge_aliases or ())
    schema = table.schema if isinstance(table, pl.DataFrame) else table.collect_schema()
    out: Dict[str, ValueColumnRead] = {}
    for name, dtype in schema.items():
        if name in aliases or _is_reserved_row_column(name):
            continue
        eager = isinstance(table, pl.DataFrame) and data_known
        if eager and table.get_column(name).null_count() == table.height:
            out[name] = "null"
        elif eager and (dtype == pl.Boolean or _dtype_is_numeric(dtype) or isinstance(dtype, (pl.List, pl.Array))):
            out[name] = "type_error"
        else:
            out[name] = "decline"  # value-dependent on pandas, or the nulls are not known without a collect
    return out


def _is_reserved_row_column(name: str) -> bool:
    from graphistry.compute.gfql.cypher.reentry.naming import REENTRY_HIDDEN_COLUMN_PREFIX
    return (
        is_internal_column(name) or name.startswith((REENTRY_HIDDEN_COLUMN_PREFIX, HIDDEN_ALIAS_COLUMN_PREFIX))
        or is_walk_scratch_column(name) or is_shortest_path_hops_column(name)
    )


def _lower_with_schema_map(schema: "Mapping[str, pl.DataType]", fn: Callable[[], _LowerT],
                           node_id: Optional[str] = None, node_aliases: Sequence[str] = (),
                           alias_frame_columns: Optional[Mapping[str, FrozenSet[str]]] = None,
                           source: "Optional[pl.DataFrame]" = None) -> _LowerT:
    """`_lower_with_schema` for callers holding a schema mapping rather than an eager frame
    (LazyFrame call sites resolve via ``collect_schema`` — no ``.schema`` warning/collect)."""
    schema_token = _SCHEMA.set(dict(schema))
    # an empty slice of the table being lowered is the same probe, without building it column by column
    probe_token = _SCHEMA_PROBE.set(None if source is None else (_SCHEMA.get(), source.clear().lazy()))
    node_id_token = _NODE_ID.set(node_id)
    node_aliases_token = _NODE_ALIASES.set(frozenset(node_aliases))
    frame_columns_token = _ALIAS_FRAME_COLUMNS.set(alias_frame_columns)
    try:
        return fn()
    finally:
        _ALIAS_FRAME_COLUMNS.reset(frame_columns_token)
        _NODE_ALIASES.reset(node_aliases_token)
        _SCHEMA_PROBE.reset(probe_token)
        _SCHEMA.reset(schema_token)
        _NODE_ID.reset(node_id_token)


def _source_categorical_columns(g: Plottable, entity_kind: str) -> FrozenSet[str]:
    base_graph = g._gfql_rows_base_graph if g._gfql_rows_base_graph is not None else g
    return base_graph._gfql_search_any_categorical_columns.get(entity_kind, frozenset())


def _has_label_destination_probe_col(edge_op: "ASTEdge", next_op: "ASTObject", node_columns: Collection[str], is_multihop: bool) -> Optional[str]:
    """Label column when this hop narrows an unlabeled forward ``HAS_<Label>`` destination by the endpoints its edges reach, else None."""
    from graphistry.compute.ast import ASTNode
    from graphistry.compute.gfql.row.pipeline import RowPipelineMixin

    if is_multihop or edge_op.direction != "forward" or not isinstance(next_op, ASTNode):
        return None
    if RowPipelineMixin._gfql_node_filter_has_label(next_op.filter_dict):
        return None
    return RowPipelineMixin._gfql_has_edge_destination_label_col(edge_op, node_columns)


def _memoized(thunk: "Callable[[], _MemoT]") -> "Callable[[], _MemoT]":
    """Evaluate ``thunk`` at most once."""
    cache: "List[_MemoT]" = []

    def value() -> "_MemoT":
        if not cache:
            cache.append(thunk())
        return cache[0]

    return value


def _alias_payload_renames(names: Sequence[str], edge_alias: str, src: str, dst: str, ident_col: str) -> Dict[str, str]:
    """``raw payload column -> oriented qualified name``; the alias marker's shadow-restore column is the user's ``alias.alias``."""
    restore = shadow_restore_column(edge_alias)
    shadowed = restore in names
    return {
        col: (f"{edge_alias}.{edge_alias}" if col == restore else f"{edge_alias}.{col}")
        for col in names
        if col not in (src, dst, ident_col) and not (shadowed and col == edge_alias)
    }


def _alias_column_origins(
    names: Sequence[str], edge_alias: str, src: str, dst: str, ident_col: str,
    attach_prop_columns: "Optional[Mapping[str, Sequence[str]]]",
) -> Dict[str, str]:
    """``oriented qualified name -> raw edge column`` it is copied from, by the same renames the binding join applies.

    An alias prefilter text reads the RAW column of that name, so a literal may travel only through a qualified name whose origin is that same raw column."""
    origins = {target: col for col, target in _alias_payload_renames(names, edge_alias, src, dst, ident_col).items()}
    for source_col, target in edge_alias_endpoint_plan(names, alias=edge_alias, src=src, dst=dst, attach_prop_columns=attach_prop_columns).values():
        origins[target] = source_col
    return origins


def _origins_thunk(
    frame: "PolarsFrameT", edge_alias: str, src: str, dst: str, ident_col: str,
    attach_prop_columns: "Optional[Mapping[str, Sequence[str]]]",
) -> "Callable[[], Mapping[str, str]]":
    """Memoized ``_alias_column_origins`` bound to THIS alias's frame (a function scope, so later hops cannot rebind it)."""
    return _memoized(lambda: _alias_column_origins(frame.collect_schema().names(), edge_alias, src, dst, ident_col, attach_prop_columns))


#: Node tables smaller than this keep the pre-join destination semi-join.
BINDING_OPEN_NODE_MIN_NODE_ROWS = 1 << 16


def _defers_destination_check(
    next_op: "ASTNode", label_col: Optional[str], alias_prefilters: "Optional[AliasPrefilters]",
    bound_aliases: Collection[str], seeded: bool = True,
) -> bool:
    """True when a narrow seeded walk's next node is unconstrained, so only its existence needs checking on reached ids."""
    from graphistry.compute.gfql.lazy import ExecutionTarget, active_target

    return (
        seeded
        and active_target() != ExecutionTarget.GPU
        and not next_op.filter_dict
        and label_col is None
        and not (alias_prefilters and next_op._name in alias_prefilters)
        and next_op._name not in bound_aliases
    )


def _endpoint_ids(expr: "pl.Expr", ids: "pl.Series") -> "pl.Expr":
    """The caller checked that the endpoint and ID dtypes match."""
    import polars as pl
    from graphistry.compute.gfql.lazy import ExecutionTarget, active_target

    if (
        active_target() is ExecutionTarget.CPU
        and len(ids) == 1
        and ids.dtype in (pl.Int32, pl.Int64, pl.UInt32, pl.UInt64, pl.String)
        and ids.null_count() == 0
    ):
        return expr == pl.lit(ids.item(), dtype=ids.dtype)
    return is_in_ids(expr, ids)


def _seed_first_restrict(
    edges_f: "pl.LazyFrame", state: "pl.LazyFrame", candidates: "pl.LazyFrame", from_col: str, node_count: int,
    edge_rows: int, has_other_prefilter: bool,
) -> "Optional[pl.LazyFrame]":
    """Restrict first-hop edges to the current seed ids; return None to decline."""
    import polars as pl
    from graphistry.compute.gfql.lazy import collect_cpu as _lazy_collect_cpu

    if not _seed_first_admits(edge_rows, has_other_prefilter):
        return None
    if edges_f.collect_schema().get(from_col) != state.collect_schema().get(WALK_CURRENT_COL):
        return None
    # Counted before the ids are deduplicated; a repeated id can only make this decline more.
    if _lazy_collect_cpu(candidates.select(pl.len())).item() > node_count * CPU_SEED_FIRST_MAX_SEED_SHARE:
        return None
    seeds = _lazy_collect_cpu(state.select(WALK_CURRENT_COL).unique())
    if seeds.height >= node_count:
        return None
    return edges_f.filter(_endpoint_ids(pl.col(from_col), seeds.get_column(WALK_CURRENT_COL)))


def _destination_first_id_cap(edge_rows: int) -> int:
    return min(CPU_DESTINATION_FIRST_MAX_IDS, edge_rows // CPU_DESTINATION_FIRST_EDGES_PER_ID)


def _destination_first_restrict(
    oriented: "pl.LazyFrame", next_nodes: "pl.LazyFrame", node_id: str, edge_rows: int,
) -> "Optional[pl.LazyFrame]":
    """Keep the edges ending on the filtered destination ids with a filter on that column; None to decline.

    Same rows as the semi join it replaces: a filter tests one column, where the join hashes every edge row."""
    import polars as pl
    from graphistry.compute.gfql.lazy import collect_cpu as _lazy_collect_cpu

    if edge_rows < cpu_seed_first_min_edge_rows("no_prefilter"):
        return None
    if oriented.collect_schema().get(WALK_TO_COL) != next_nodes.collect_schema().get(node_id):
        return None
    # One id past the cap shows the filter is too broad; the filter itself still runs over every node.
    cap = _destination_first_id_cap(edge_rows)
    ids = _lazy_collect_cpu(next_nodes.select(node_id).head(cap + 1))
    if ids.height > cap:
        return None
    return oriented.filter(_endpoint_ids(pl.col(WALK_TO_COL), ids.get_column(node_id).unique()))


def _orient_alias_edges(
    edges_f: "PolarsFrameT",
    edge_alias: Optional[str],
    edge_op: "ASTEdge",
    sem: "EdgeSemantics",
    src: str,
    dst: str,
    ident_col: str,
    attach_prop_columns: "Optional[Mapping[str, Sequence[str]]]",
) -> "Tuple[PolarsFrameT, PolarsFrameT]":
    """``(edges frame with endpoint copies, oriented frame)`` exactly as the binding join consumes them (qualified payload and endpoint names).

    Shared with the literal derivation, which probes it on an empty frame to learn the oriented schema without re-deriving the renames."""
    import polars as pl

    if isinstance(edge_alias, str):
        payload_renames = _alias_payload_renames(edges_f.collect_schema().names(), edge_alias, src, dst, ident_col)
        endpoint_renames: Dict[str, str] = {}
        endpoint_plan = edge_alias_endpoint_plan(
            edges_f.collect_schema().names(),
            alias=edge_alias,
            src=src,
            dst=dst,
            attach_prop_columns=attach_prop_columns,
        )
        endpoint_exprs = [
            pl.col(source_col).alias(temp_col)
            for temp_col, (source_col, _) in endpoint_plan.items()
        ]
        endpoint_renames = {
            temp_col: target
            for temp_col, (_, target) in endpoint_plan.items()
        }
        if endpoint_exprs:
            edges_f = edges_f.with_columns(endpoint_exprs)
    else:
        # Unaliased edge payload is unaddressable downstream and unprefixed carrying only risks collisions.
        edges_f = edges_f.select([src, dst, ident_col])
        payload_renames = {}
        endpoint_renames = {}
    if sem.is_undirected:
        fwd = edges_f.rename({src: WALK_FROM_COL, dst: WALK_TO_COL})
        rev = edges_f.rename({dst: WALK_FROM_COL, src: WALK_TO_COL})
        oriented = pl.concat([fwd, rev.select(fwd.collect_schema().names())], how="vertical")
        # A self-loop's two undirected orientations are the SAME binding: dedupe the flip twin.
        oriented = oriented.unique(
            subset=[WALK_FROM_COL, WALK_TO_COL, ident_col],
            keep="first",
            maintain_order=True,
        )
    else:
        join_col, result_col = (dst, src) if edge_op.direction == "reverse" else (src, dst)
        oriented = edges_f.rename({join_col: WALK_FROM_COL, result_col: WALK_TO_COL})
    if payload_renames:
        oriented = oriented.rename(payload_renames)
    if endpoint_renames:
        oriented = oriented.rename(endpoint_renames)


    return edges_f, oriented


def _apply_alias_prefilters_polars(
    frame: "PolarsFrameT",
    alias: Optional[str],
    alias_prefilters: "Optional[AliasPrefilters]",
    *,
    reserved: Sequence[str] = (),
    categorical_columns: Collection[str] = (),
) -> "PolarsFrameT":
    """Native twin of the pandas ``_gfql_apply_alias_prefilter`` (L4 single-alias predicate
    pushdown): pre-filter ONE alias's frame before the binding join. Same evaluator
    family as the post-join ops (``lower_expr_str`` / ``search_match_expr``), same validation
    errors as the pandas prefilter, and a TYPED NotImplementedError naming ``alias_prefilters``
    for any spec the polars lowering cannot serve — a dropped prefilter returns rows the
    caller filtered out, the worst silent-wrong class. ``frame`` is eager-or-lazy polars;
    returns the same flavour. ``reserved`` = edge endpoint columns excluded from the
    searchAny pool (join keys, never searched — pandas twin's ``is_edge`` arm)."""
    import polars as pl
    from graphistry.compute.exceptions import ErrorCode, GFQLValidationError

    if not alias or not alias_prefilters or frame is None:
        return frame
    specs = alias_prefilters.get(alias)
    if not specs:
        return frame

    def _decline(detail: str) -> NotImplementedError:
        return NotImplementedError(
            f"polars engine cannot natively honour rows(alias_prefilters=...) for alias "
            f"{alias!r}: {detail}; use engine='pandas' or engine='cudf' for this query "
            f"(no silent fallback; a dropped prefilter would return filtered-out rows)"
        )

    schema = dict(frame.collect_schema()) if isinstance(frame, pl.LazyFrame) else dict(frame.schema)
    names = list(schema.keys())
    for spec in specs:
        kind = spec.get("kind")
        if kind == "expr":
            # Same rename-to-qualified trick as the pandas twin: evaluate ``alias.prop``
            # against a view whose columns carry the alias-qualified names.
            mapping = {c: f"{alias}.{c}" for c in names}
            inverse = {v: k for k, v in mapping.items()}
            renamed_schema = {mapping[c]: dt for c, dt in schema.items()}
            text = spec.get("text")
            if not isinstance(text, str):
                raise _decline("expr prefilter without string text")
            lowered = _lower_with_schema_map(
                renamed_schema,
                lambda: lower_expr_str(text, list(renamed_schema.keys())),
            )
            if lowered is None:
                raise _decline(f"expr prefilter not natively lowerable: {text!r}")
            frame = frame.rename(mapping).filter(lowered).rename(inverse)
        elif kind == "search_any":
            from .search import auto_search_columns, search_match_expr
            term = spec.get("term")
            if not isinstance(term, str):
                raise GFQLValidationError(
                    ErrorCode.E108,
                    "searchAny pushdown requires a string term",
                    field="term",
                    value=term,
                    language="cypher",
                )
            columns = spec.get("columns")
            if columns is not None and not all(isinstance(col, str) for col in columns):
                raise GFQLValidationError(
                    ErrorCode.E108,
                    "searchAny pushdown columns= must be a list of strings",
                    field="columns",
                    value=columns,
                    language="cypher",
                )
            # Same pool as the pandas twin: alias property columns only (join keys and
            # internal ``__gfql_`` columns excluded).
            pool = [c for c in names if c not in reserved and not c.startswith("__gfql_")]
            if columns is not None:
                if any(c not in pool for c in columns):
                    raise GFQLValidationError(
                        ErrorCode.E108,
                        "searchAny pushdown columns= includes a column absent from the alias frame",
                        field="columns",
                        value=list(columns),
                        language="cypher",
                    )
                chosen = list(columns)
            else:
                auto = auto_search_columns(
                    schema, pool, term, categorical_columns=categorical_columns,
                )
                if auto is None:
                    raise _decline(f"searchAny prefilter spans an unrenderable dtype: {term!r}")
                chosen = auto
            if not chosen:
                # No searchable column ⇒ no row matches (pandas kernel: all-False mask).
                frame = frame.filter(pl.lit(False))
                continue
            match = search_match_expr(
                schema, chosen, term,
                case_sensitive=bool(spec.get("case_sensitive", False)),
                regex=bool(spec.get("regex", False)),
                categorical_columns=categorical_columns,
            )
            if match is None:
                raise _decline(f"searchAny prefilter not natively lowerable: {term!r}")
            frame = frame.filter(match.fill_null(False))
        else:
            raise _decline(f"unknown prefilter kind {kind!r}")
    return frame


def _project_preserving_height(table: Any, exprs: List[Any]) -> Any:
    """Project ``exprs`` while preserving the frame's row cardinality.

    Cypher ``WITH``/``RETURN`` projection is a map, not a reduce. Polars
    ``DataFrame.select`` collapses to one row when every projected expression is
    scalar, so broadcast all-scalar projections through ``with_columns`` first.
    """
    if exprs and all(len(e.meta.root_names()) == 0 for e in exprs):
        names = [e.meta.output_name() for e in exprs]
        return table.with_columns(exprs).select(names)
    return table.select(exprs)


def _project_eager_columns(
    table: "pl.DataFrame", items: Sequence[SelectItem], exprs: Sequence["Union[pl.Expr, pl.Series]"],
) -> Optional["pl.DataFrame"]:
    """Gather columns and uniform coalesce inputs without an expression execution plan.

    Column-only projections need no source items; computed expressions require them.
    """
    import polars as pl
    from graphistry.compute.gfql.expr_parser import FunctionCall, parse_expr

    if not isinstance(table, pl.DataFrame) or not exprs:
        return None
    projected: List[pl.Series] = []
    for index, expression in enumerate(exprs):
        if isinstance(expression, pl.Series):
            projected.append(expression)
            continue
        bare = expression.meta.undo_aliases()
        output = expression.meta.output_name()
        if bare.meta.is_column():
            projected.append(table.get_column(bare.meta.output_name()).alias(output))
            continue
        if index >= len(items):
            return None
        item = items[index]
        source = item if isinstance(item, str) else item[1]
        if not isinstance(source, str) or not source.lstrip().lower().startswith("coalesce"):
            return None
        parsed = parse_expr(source)
        if not isinstance(parsed, FunctionCall) or parsed.name.lower() != "coalesce" or parsed.distinct:
            return None
        operands: List[pl.Series] = []
        for argument in parsed.args:
            lowered = lower_expr(argument, table.columns)
            if lowered is None or not lowered.meta.is_column():
                return None
            operands.append(table.get_column(lowered.meta.output_name()))
        if not operands or any(series.dtype != operands[0].dtype for series in operands[1:]):
            return None
        chosen = operands[-1]
        for series in operands:
            if series.null_count() == table.height:
                continue
            if series.null_count() != 0:
                return None
            chosen = series
            break
        projected.append(chosen.alias(output))
    return pl.DataFrame(projected)


def _project_polars(g: Plottable, items: Sequence[SelectItem], extend: bool) -> Optional[Plottable]:
    """Shared body of ``select_polars`` / ``with_columns_polars``; None if any item isn't
    lowerable (honest NIE, no pandas bridge)."""
    table = _active_table(g)
    context_node_aliases = _declared_node_aliases(g)
    import polars as pl
    from graphistry.compute.gfql.lazy import ExecutionTarget, active_target

    projection_items = items
    edge_aliases = g._gfql_rows_edge_aliases or set()
    if extend and edge_aliases:
        lowered_items: List[SelectItem] = []
        for item in items:
            if (
                isinstance(item, (list, tuple))
                and len(item) == 2
                and isinstance(item[0], str)
                and item[0].startswith("__cypher_agg__")
                and isinstance(item[1], str)
                and item[1] in edge_aliases
            ):
                marker = _edge_alias_presence_column(item[1])
                if marker not in table.columns:
                    marker = item[1]
                if marker not in table.columns:
                    return None
                lowered_items.append((item[0], marker))
            else:
                lowered_items.append(item)
        projection_items = lowered_items

    all_null_columns: FrozenSet[str] = frozenset()
    if active_target() == ExecutionTarget.GPU and table.height > 0 and any(
        isinstance(dtype, (pl.List, pl.Array)) for dtype in table.schema.values()
    ):
        all_null_columns = frozenset(
            name for name, dtype in table.schema.items()
            if dtype == pl.String and table.get_column(name).null_count() == table.height
        )
    null_columns_token = _ALL_NULL_COLUMNS.set(all_null_columns)
    try:
        exprs = _lower_with_schema(
            table, lambda: lower_select_items(projection_items, list(table.columns)),
            node_id=_active_node_id(g), node_aliases=context_node_aliases, g=g,
        )
    finally:
        _ALL_NULL_COLUMNS.reset(null_columns_token)
    if exprs is None:
        return None
    out = None if extend else _lower_with_schema(
        table, lambda: _project_eager_columns(table, items, exprs),
        node_id=_active_node_id(g), node_aliases=context_node_aliases, g=g,
    )
    if out is None:
        out = table.with_columns(exprs) if extend else _project_preserving_height(table, exprs)
    if _select_emits_temporal_constructor_text(out, items):
        # decline (NIE): projected String column holds temporal-constructor text (date({...})
        # etc.) that pandas normalizes to ISO, not yet native — don't leak the raw text.
        # Only String columns are scanned, so numeric/bool projections pay nothing.
        return None
    result = _rewrap(g, out)
    projected_node_aliases, projected_edge_aliases = _projected_row_alias_sets(
        g, items, extend=extend
    )
    if projected_node_aliases is not None and projected_edge_aliases is not None:
        result._gfql_rows_node_aliases = projected_node_aliases
        result._gfql_rows_edge_aliases = projected_edge_aliases
    return result


def _edge_alias_presence_column(alias: str) -> str:
    return f"{HIDDEN_ALIAS_COLUMN_PREFIX}edge_{alias}"


def _projected_row_alias_sets(
    g: Plottable, items: Sequence[SelectItem], *, extend: bool,
) -> Tuple[Optional[Set[str]], Optional[Set[str]]]:
    """Track entity aliases that projections carry unchanged, matching pandas row projections."""
    node_aliases, edge_aliases = g._gfql_rows_node_aliases, g._gfql_rows_edge_aliases
    if node_aliases is None and edge_aliases is None:
        return None, None
    from graphistry.compute.gfql.expr_parser import GFQLExprParseError, Identifier
    parse = _parser()
    node_sources, edge_sources = set(node_aliases or ()), set(edge_aliases or ())
    projected: Dict[str, Optional[str]] = {}

    def source_identifier(expression: str) -> Optional[str]:
        if expression in node_sources or expression in edge_sources:
            return expression
        if parse is None:
            return None
        try:
            parsed = parse(expression)
        except GFQLExprParseError:
            return None
        return parsed.name if isinstance(parsed, Identifier) else None

    for item in items:
        if isinstance(item, str):
            projected[item] = source_identifier(item)
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            expression = item[1]
            projected[str(item[0])] = source_identifier(expression) if isinstance(expression, str) else None
        else:
            continue  # invalid items are rejected by lower_select_items before this helper

    kept_nodes = set(node_sources) if extend else set()
    kept_edges = set(edge_sources) if extend else set()
    for name, source in projected.items():
        kept_nodes.discard(name)
        kept_edges.discard(name)
        if source in node_sources:
            kept_nodes.add(name)
        if source in edge_sources:
            kept_edges.add(name)
    return kept_nodes, kept_edges


def _select_emits_temporal_constructor_text(
    out: PolarsFrameT, items: Optional[Sequence[SelectItem]] = None,
) -> bool:
    import polars as pl
    from graphistry.compute.gfql.lazy.engine.polars.projection import _columns_have_temporal_constructor_text

    if items is None:
        columns = [name for name, dtype in out.schema.items() if dtype == pl.String]
    else:
        projected = {
            item if isinstance(item, str) else item[0]
            for item in items if isinstance(item, (str, list, tuple))
        }
        columns = [
            name for name, dtype in out.schema.items()
            if dtype == pl.String and name in projected
        ]
    return _columns_have_temporal_constructor_text(out, columns)


def select_polars(g: Plottable, items: Sequence[SelectItem]) -> Optional[Plottable]:
    """Native polars projection (replaces the row table)."""
    return _project_polars(g, items, extend=False)


def with_columns_polars(g: Plottable, items: Sequence[SelectItem]) -> Optional[Plottable]:
    """Native polars WITH extend=True: add/overwrite columns, keep the rest. Mirrors pandas
    ``with_(extend=True)`` (``table_df.assign``): ``with_columns`` matches — an existing alias
    REPLACES in place (position kept), a new alias APPENDS at the end in item order."""
    return _project_polars(g, items, extend=True)


def fill_empty_row_polars(g: Plottable, row: Dict[str, Any]) -> Plottable:  # hygiene-ok: explicit-any -- heterogeneous Cypher identity values (0 / [] / None)
    """Native twin of ``RowPipelineMixin.fill_empty_row``: an ungrouped aggregate
    yields exactly one row, so an EMPTY aggregate output becomes the compiled
    identity row and the suffix (post-aggregate WHERE, paging) runs on it."""
    import polars as pl
    from .dtypes import is_lazy
    table = _active_table(g)
    if is_lazy(table):
        from graphistry.compute.gfql.lazy import collect_cpu
        table = collect_cpu(table)
    if table.height > 0:
        return g
    return _rewrap(g, pl.DataFrame({key: [value] for key, value in row.items()}))


def where_rows_polars(
    g: Plottable,
    filter_dict: Optional[dict] = None,
    expr: Optional[str] = None,
) -> Optional[Plottable]:
    """Native polars row-table WHERE; None if the predicate isn't lowerable.

    Cypher 3-valued WHERE keeps only TRUE rows (NULL and FALSE dropped) — polars ``filter``
    plus Kleene ``|``/``&`` match pandas/cypher NULL handling with no special-casing.
    filter_dict entries are scalar-equality conjuncts; PREDICATE values (``gt(1)`` etc. —
    the legacy path lowers them via ``filter_by_dict``) are not natively lowered here yet
    and defer (NIE) rather than reach ``pl.lit`` and leak a raw polars ``TypeError``
    (observed via the AUTO cudf->polars route, where the leak also broke the guard's
    decline-and-fall-back contract). Native predicate lowering exists for the traversal
    lane (``predicates.filter_expr_by_dict_polars``); wiring it here is a future upgrade,
    kept out of this decline-shaped fix.
    """
    import polars as pl
    from graphistry.compute.predicates.ASTPredicate import ASTPredicate
    table = _active_table(g)
    columns = list(table.columns)
    preds: List[Any] = []
    if filter_dict:
        table_schema = table.collect_schema() if isinstance(table, pl.LazyFrame) else table.schema
        for col, val in filter_dict.items():
            if col not in columns or isinstance(val, dict):
                return None  # missing column / nested-struct value -> defer (NIE)
            if isinstance(val, ASTPredicate):
                return None  # predicate object (gt/lt/contains/...) -> defer (NIE)
            if isinstance(val, (list, tuple, set)):
                # IN: `is_in` on a null cell -> null -> filter drops it, i.e. openCypher 3VL
                # (`null IN [...]` = null -> excluded), matching the filter_by_dict membership
                # fix. (Equality below also drops nulls: `null == v` -> null -> dropped.)
                preds.append(is_in_values(pl.col(col), list(val), table_schema.get(col)))
            else:
                try:
                    preds.append(pl.col(col) == val)
                except TypeError:
                    # any other value polars can't lower to a literal -> defer (NIE),
                    # never a raw third-party error
                    return None
    if expr is not None:
        if not isinstance(expr, str):
            return None
        lowered = _lower_row_predicate(g, table, expr)
        if lowered is None:
            return None
        preds.append(lowered)
    if not preds:
        return g  # empty WHERE -> identity
    combined = preds[0]
    for pred in preds[1:]:
        combined = combined & pred
    return _rewrap(g, table.filter(combined))


def _order_keys_hold_list_like_values(table: "Union[pl.DataFrame, pl.LazyFrame]", exprs: "List[pl.Expr]") -> bool:
    """Decline sniff for ``order_by_polars``: would a native polars sort diverge from
    the legacy pipeline's Cypher list-orderability semantics?

    The triggers -- nested/object dtypes, and strings carrying list-syntax text -- and
    their parity consequences are pinned in ``test_engine_polars_row_pipeline.py`` and
    ``test_row_pipeline_ops.py``.

    Deliberately BROADER than legacy engagement; do not tighten it to match. Over-
    declining re-serves those corners on the legacy path with IDENTICAL values, trading
    a native sort for a fallback; under-declining returns a silently wrong ORDER. Errors
    while resolving the schema also decline, for the same reason.
    """
    import polars as pl
    from graphistry.compute.gfql.lazy import collect as _lazy_collect
    from graphistry.compute.gfql.row.ordering import _GFQL_LIST_TEXT_RE
    aliased = [e.alias(f"__gfql_order_sniff_{i}__") for i, e in enumerate(exprs)]
    lazy = table.lazy() if isinstance(table, pl.DataFrame) else table
    try:
        keyed = lazy.select(aliased)
        schema = dict(keyed.collect_schema())
    except Exception:
        return True
    if any(isinstance(dt, (pl.List, pl.Array, pl.Struct, pl.Object)) for dt in schema.values()):
        return True
    text_cols = [name for name, dt in schema.items() if _dtype_is_stringlike(dt)]
    if not text_cols:
        return False
    try:
        flags = keyed.select([
            pl.col(name).cast(pl.String).str.strip_chars()  # hygiene-ok: explicit-cast -- pl.Expr.cast is a runtime dtype conversion (Categorical/Enum -> String for the str scan), not typing.cast
            .str.contains(_GFQL_LIST_TEXT_RE.pattern).any()
            for name in text_cols
        ])
        row = _lazy_collect(flags).row(0)
    except Exception:
        return True
    return any(bool(v) for v in row if v is not None)


def order_by_polars(g: Plottable, keys: Sequence[OrderKey]) -> Optional[Plottable]:
    """Native polars sort; None if any key isn't lowerable OR holds list-like values whose
    legacy ordering semantics a plain sort can't reproduce (see the sniff helper)."""
    table = _active_table(g)
    lowered = _lower_with_schema(
        table, lambda: lower_order_by_keys(keys, list(table.columns)), node_id=_active_node_id(g),
        node_aliases=_declared_node_aliases(g), g=g,
    )
    if lowered is None:
        return None
    # Polars cannot sort by a key that reads no column, and such a key orders nothing.
    keyed = [(expr, desc) for expr, desc in zip(*lowered) if expr.meta.root_names()]
    if not keyed:
        return _rewrap(g, table)
    exprs = [expr for expr, _ in keyed]
    descending = [desc for _, desc in keyed]
    if _order_keys_hold_list_like_values(table, exprs):
        return None  # legacy list-orderability semantics -> defer (NIE)
    # openCypher orders NULL as the LARGEST value: ASC -> nulls last, DESC -> nulls FIRST.
    # (Previously hardcoded nulls_last=True, which mis-ordered DESC keys and silently returned
    # the wrong `... DESC LIMIT k` top-k over a column containing NULLs.) `descending` is one
    # bool per key (see lower_order_by_keys), so `nulls_last` mirrors it per key.
    nulls_last = [not d for d in descending]
    return _rewrap(g, table.sort(exprs, descending=descending, nulls_last=nulls_last))


# Native aggs: count/sum/avg/min/max/count_distinct/collect/collect_distinct; stdev/percentile
# etc. return None → caller declines (NIE).
def _agg_expr(func: str, expr: Optional[str], columns: Sequence[str], alias: str,
              schema: Optional[Mapping[str, "pl.DataType"]] = None,
              is_all_null: Optional[Callable[[str], bool]] = None,
              gpu: bool = False) -> Optional[pl.Expr]:
    import polars as pl
    func = func.lower()
    if func == "count" and (expr is None or expr == "*"):
        return polars_conform_agg_dtype(pl.len().fill_null(0), func, None, alias)
    if not isinstance(expr, str) or expr not in columns:
        return None
    col = pl.col(expr)
    dtype = schema.get(expr) if schema is not None else None
    if dtype is not None and _dtype_is_stringlike(dtype) and dtype != pl.String:
        # Categorical/Enum is a STRING column to cypher (its categories are the values). Twin of
        # the pandas row pipeline's decategorize, and load-bearing on older polars: 1.35.2 (the
        # RAPIDS 26.02 image) PANICS in the rust core on a grouped min/max over a Categorical
        # (`categorical.rs: not implemented`), which escapes as a pyo3 PanicException -- not even
        # a polars exception, so nothing on the python side can wrap it. Casting to String makes
        # the aggregate well-defined on every polars version AND matches what pandas returns.
        col = col.cast(pl.String)  # hygiene-ok: explicit-cast -- pl.Expr.cast is a runtime dtype conversion, not typing.cast
    # pandas aggs skip NaN (skipna); polars skips only NULL and treats NaN as a value (NaN == NaN
    # is True, so self-inequality can't detect it). For FLOAT columns convert in-query NaN -> null
    # first so every agg matches the oracle (pandas sum([nan, 1]) == 1 vs raw polars == nan).
    # fill_nan is float-only, hence the dtype gate. Stored NaN is nulled at ingestion; this covers
    # NaN created mid-query (e.g. 0.0/0.0).
    if schema is not None and _dtype_is_float(schema.get(expr)):
        col = col.fill_nan(None)
    if func in GFQL_NUMERIC_ONLY_AGGREGATIONS and schema is not None:
        # DTYPE FIRST, data second -- deliberately, for cost. Cypher restricts sum()/avg() to
        # INTEGER|FLOAT|DURATION (see gfql/agg_types.py for the sources), and that verdict is a
        # schema lookup; only a column the SCHEMA already rejects is worth an O(n) null scan. A
        # numeric column -- every served aggregate -- therefore pays nothing here.
        if dtype == pl.Null:
            # all-null by construction: `sum`/`mean` are unsupported on `null` dtype in polars,
            # while cypher says 0 / null.
            return polars_all_null_agg_literal(func, alias)
        dtype_label = polars_non_numeric_agg_dtype(dtype)
        if dtype_label is not None:
            # An ALL-NULL column carries no type evidence, so it is never a type error: cypher
            # answers `sum(null)` with 0 and `avg(null)` with null whatever the declared type,
            # and pandas already did (an all-None pandas object column arrives here typed
            # `String`). Both would otherwise raise -- `sum`/`mean` are unsupported on `str`.
            if is_all_null is not None and is_all_null(expr):
                if gpu and numeric_agg_all_null_value(func) is None:  # pragma: no cover - polars-gpu only; hosted coverage lane is CPU-only
                    return pl.lit(None, dtype=pl.Float64).alias(alias)
                return polars_all_null_agg_literal(func, alias)
            # Raise, don't return None: None is an NIE-decline that falls back to the pandas
            # kernel, which would then ANSWER the same wrong-typed query.
            raise_non_numeric_aggregation(func, expr, dtype_label, alias)
    if func == "count":
        return polars_conform_agg_dtype(col.count().fill_null(0), func, dtype, alias)
    if func == "sum":
        return polars_conform_agg_dtype(col.sum(), func, dtype, alias)
    if func in ("avg", "mean"):
        return col.mean().alias(alias)
    if func in ("stdev", "stdevp"):
        # Only a low non-null count warrants zero. Preserve nonfinite results otherwise.
        if dtype == pl.Duration:
            # Neo4j restricts stDev/stDevP to INTEGER|FLOAT -- no DURATION.
            raise_non_numeric_aggregation(func, expr, str(dtype), alias)
        ddof = 1 if func == "stdev" else 0
        values = col
        if dtype is not None and dtype.is_integer():
            # Center within the group before conversion. Never subtract a
            # negative minimum from a positive value (signed overflow).
            anchor = col.min().clip(lower_bound=0)
            if dtype.is_signed_integer():
                anchor = anchor + col.max().clip(upper_bound=0)
            values = col - anchor
        std = values.cast(pl.Float64).std(ddof=ddof)
        return pl.when(col.count() < 2).then(0.0).otherwise(std).alias(alias)
    if func == "min":
        return col.min().alias(alias)
    if func == "max":
        return col.max().alias(alias)
    if func == "count_distinct":
        # count(DISTINCT x) drops nulls (pandas nunique(dropna=True)); polars n_unique() counts
        # null, so drop_nulls first.
        from graphistry.compute.gfql.lazy import ExecutionTarget, active_target

        if active_target() == ExecutionTarget.GPU:
            from graphistry.compute.gfql.cudf_compat import cudf_polars_version

            if cudf_polars_version() >= (26, 10):
                # RAPIDS 26.10 cudf-polars rejects HasNulls in grouped
                # aggregations. Polars 1.32 also undercounts grouped n_unique,
                # so count its null-free unique list on that release only.
                from graphistry.compute.gfql.polars_compat import polars_132_distinct_aggregation_here

                if polars_132_distinct_aggregation_here():
                    distinct_count = col.drop_nulls().unique().len()
                else:
                    distinct_count = col.drop_nulls().n_unique()
            else:
                distinct_count = col.n_unique() - (col.null_count() > 0).cast(pl.UInt32)
        else:
            from graphistry.compute.gfql.polars_compat import polars_132_distinct_aggregation_here

            if polars_132_distinct_aggregation_here():
                # Polars 1.32.x undercounts grouped n_unique(); count a per-group unique list.
                distinct_count = col.drop_nulls().unique().len()
            else:
                distinct_count = col.drop_nulls().n_unique()
        return polars_conform_agg_dtype(distinct_count.fill_null(0), func, dtype, alias)
    if func == "collect":
        # collect(x) drops nulls, keeps within-group row order (pandas row/pipeline.py:4552-4582:
        # ~isna() then agg(list)). Inside group_by(maintain_order=True).agg a multi-valued expr
        # yields a List column, so drop_nulls() alone reproduces it; all-null/empty group -> []
        # never [null], matching the oracle's []-coercion (4597-4614). NO .implode() — that
        # would double-wrap to List(List).
        return col.drop_nulls().alias(alias)
    if func == "collect_distinct":
        # collect(DISTINCT x): drop nulls + keep-first dedup in first-occurrence order (pandas
        # drop_duplicates(keep="first") + agg(list)); unique(maintain_order=True) matches;
        # empty/all-null group -> [].
        return col.drop_nulls().unique(maintain_order=True).alias(alias)
    return None


def _group_by_decline(cause: Optional[NotImplementedError] = None) -> None:
    from graphistry.compute.gfql.lazy import ExecutionTarget, active_target
    from graphistry.compute.exceptions import ErrorCode, GFQLUnsupportedError

    if active_target() == ExecutionTarget.GPU:  # pragma: no cover - polars-gpu only; hosted coverage lane is CPU-only
        raise GFQLUnsupportedError(
            ErrorCode.E110,
            "The requested GPU backend cannot execute this aggregation",
            field="function", value="group_by", engine="polars-gpu",
            suggestion="Use engine='polars' for CPU execution",
        ) from cause
    return None


class _LegacyPolarsNullJoin(Protocol):
    def __call__(self, other: "pl.LazyFrame", *, on: Sequence[str],
                 how: Literal["left", "anti"], join_nulls: bool,
                 maintain_order: Literal["left"]) -> "pl.LazyFrame": ...


def _polars_join_uses_nulls_equal() -> bool:
    import polars as pl
    return "nulls_equal" in inspect.signature(pl.LazyFrame.join).parameters


def _collection_join(left: "pl.LazyFrame", right: "pl.LazyFrame", keys: List[str],
                     how: Literal["left", "anti"]) -> "pl.LazyFrame":
    if _polars_join_uses_nulls_equal():
        return left.join(right, on=keys, how=how, nulls_equal=True, maintain_order="left")
    legacy_join = cast(_LegacyPolarsNullJoin, left.join)  # hygiene-ok: explicit-cast -- Polars 1.21 uses the verified legacy join_nulls signature
    return legacy_join(right, on=keys, how=how, join_nulls=True, maintain_order="left")


def _gpu_collection_aggregates(
    operands: "pl.LazyFrame", keys: List[str], scalars: List["pl.Expr"],
    collections: List[Tuple[str, str, bool]], schema: Mapping[str, "pl.DataType"],
    output_aliases: List[str],
) -> "pl.DataFrame":
    """GPU collection plans with null exclusion before grouping and explicit empty identities."""
    import polars as pl
    from graphistry.compute.gfql.lazy import collect

    group_keys = list(keys)
    if not group_keys:
        global_key = "__gfql_collection_group__"
        while global_key in schema or global_key in output_aliases:
            global_key += "_"
        group_keys = [global_key]
        operands = operands.with_columns(pl.lit(0).alias(global_key))
        base = (collect(operands.select(scalars).with_columns(pl.lit(0).alias(global_key)))
                if scalars else collect(pl.DataFrame({global_key: [0]}, schema={global_key: pl.Int32}).lazy()))
    else:
        base = collect(operands.group_by(group_keys, maintain_order=True).agg(scalars)
                       if scalars else operands.select(group_keys).unique(maintain_order=True))
    for alias, source, distinct in collections:
        value_name = "__gfql_collection_value__"
        while value_name in schema or value_name in group_keys or value_name in output_aliases:
            value_name += "_"
        value = pl.col(source)
        dtype = schema[source]
        if _dtype_is_float(dtype):
            value = value.fill_nan(None)
        elif _dtype_is_stringlike(dtype) and dtype != pl.String:
            value = value.cast(pl.String)
        part = operands.with_columns(value.alias(value_name)).filter(pl.col(value_name).is_not_null())
        if distinct:
            part = part.unique(subset=[*group_keys, value_name], keep="first", maintain_order=True)
        grouped = collect(part.group_by(group_keys, maintain_order=True).agg(pl.col(value_name).alias(alias)))
        if base.height == 0:
            # Both results are empty: adding the output dtype cannot move or compute row values.
            base = pl.DataFrame(schema={**base.schema, alias: grouped.schema[alias]})
            continue
        if grouped.height < base.height:
            identity = pl.DataFrame({alias: [[]]}, schema={alias: grouped.schema[alias]}).lazy()
            if grouped.height == 0:
                completed = base.lazy().select(group_keys).join(identity, how="cross")
            else:
                missing = _collection_join(base.lazy().select(group_keys),
                                           grouped.lazy().select(group_keys), group_keys, "anti").join(identity, how="cross")
                completed = pl.concat([grouped.lazy(), missing])
        else:
            completed = grouped.lazy()
        base = collect(_collection_join(base.lazy(), completed, group_keys, "left"))
    return base[[*keys, *output_aliases]]


def _percentile_plan(
    operands: "pl.LazyFrame", keys: List[str], source: str, alias: str,
    func: str, q: float, dtype: "pl.DataType", *,
    interpolation: Literal["row", "higher", "lower", "linear"] = "row",
) -> "pl.LazyFrame":
    """Select exact order statistics via sorted offsets, without lists or Python UDFs."""
    import polars as pl

    # Internal names are local to the projection. Only grouping keys survive it.
    prefix = "__gfql_pct_"
    while any(name.startswith(prefix) for name in [*keys, alias]):
        prefix += "_"
    value, row, start, size, low, high, weight = [
        prefix + name for name in ("value", "row", "start", "size", "low", "high", "weight")
    ]
    operand = pl.col(source)
    if _dtype_is_float(dtype):
        operand = operand.fill_nan(None)
    ranked = (
        operands.select(*keys, operand.alias(value))
        .filter(pl.col(value).is_not_null())
        .sort([*keys, value])
        .with_row_index(row)
        .with_columns(pl.col(row).cast(pl.Int64))
    )
    groups = ranked.group_by(keys).agg(
        pl.col(row).min().alias(start), pl.len().cast(pl.Int64).alias(size),
    )
    n = pl.col(size)
    offset = pl.col(start)
    lookup = ranked.select(row, value)
    if func == "percentiledisc":
        # Earliest 1-based rank whose cumulative fraction reaches q.
        rank = (n * q).cast(pl.Int64)
        rank = pl.when(rank < 1).then(pl.lit(1, dtype=pl.Int64)).otherwise(rank)
        index = offset + rank - 1 + (rank / n < q).cast(pl.Int64)
        return groups.with_columns(index.alias(row)).join(
            lookup, on=row, how="left",
        ).select(*keys, pl.col(value).alias(alias))

    span = n - 1
    raw = span * q
    # GRAPH follows the threshold oracle's unadjusted quantile index.
    # Keep the original payload dtype for ordered integer comparisons.
    if interpolation in ("higher", "lower"):
        pick = raw.ceil() if interpolation == "higher" else raw.floor()
        return groups.with_columns((offset + pick.cast(pl.Int64)).alias(row)).join(
            lookup, on=row, how="left",
        ).select(*keys, pl.col(value).alias(alias))
    nearest = raw.round(0)
    denominator = pl.when(span == 0).then(pl.lit(1, dtype=pl.Int64)).otherwise(span)
    position = pl.when(nearest / denominator == q).then(nearest).otherwise(raw)
    if interpolation == "linear":
        position = raw
    lower = position.cast(pl.Int64)
    groups = groups.with_columns(
        (offset + lower).alias(row), (position - lower).alias(weight),
    )
    groups = groups.join(lookup.rename({value: low}), on=row, how="left")
    groups = groups.with_columns(
        (pl.col(row) + (pl.col(weight) > 0).cast(pl.Int64)).alias(row),
    ).join(lookup.rename({value: high}), on=row, how="left")
    a, b, w = pl.col(low).cast(pl.Float64), pl.col(high).cast(pl.Float64), pl.col(weight)
    if interpolation == "linear":
        # NumPy lerp evaluates from the nearer endpoint. Reassociation can
        # change equality predicates by one ULP at a GRAPH boundary.
        delta = ((pl.col(high) - pl.col(low)).cast(pl.Float64)
                 if _dtype_is_float(dtype) else b - a)
        from graphistry.compute.gfql.lazy import ExecutionTarget, active_target
        if active_target() == ExecutionTarget.GPU:
            # Separate products from sums in the lazy DAG. Polars 1.35 otherwise
            # emits fused arithmetic unsupported by cudf-polars 26.02.
            left, right = prefix + "from_low", prefix + "from_high"
            groups = groups.with_columns(
                (delta * w).alias(left), (delta * (1 - w)).alias(right),
            )
            linear = pl.when(w < 0.5).then(a + pl.col(left)).otherwise(b - pl.col(right))
        else:
            linear = pl.when(w < 0.5).then(a + delta * w).otherwise(b - delta * (1 - w))
        return groups.select(*keys, pl.when(w == 0).then(a).otherwise(linear).alias(alias))
    return groups.select(*keys, pl.when(w == 0).then(a).otherwise(a * (1 - w) + b * w).alias(alias))


def group_by_polars(
    g: Plottable,
    keys: Sequence[str],
    aggregations: Sequence[AggSpec],
    key_prefixes: Optional[Sequence[str]] = None,
    maintain_order: bool = True,
) -> Optional[Plottable]:
    """Native polars group-by; None if a key/agg isn't lowerable. Matches pandas dropna=False
    (null keys kept) + non-null agg semantics; output order is first-occurrence (maintain_order),
    though the parity gate compares order-insensitively. ``key_prefixes`` mirrors the pandas
    whole-entity expansion: every ``<prefix>*`` column of the row table joins the key set (the
    entity's columns are functionally dependent on its identity key, so this only carries them
    through — group sizes are unchanged)."""
    table = _active_table(g)
    cols = list(table.columns)
    key_cols = [str(k) for k in keys]
    if key_prefixes:
        seen = set(key_cols)
        for prefix in key_prefixes:
            for col in cols:
                if isinstance(col, str) and col.startswith(prefix) and col not in seen:
                    key_cols.append(col)
                    seen.add(col)
    from graphistry.compute.gfql.agg_types import validate_aggregation_output

    validate_aggregation_output(bool(key_cols), bool(aggregations))
    if not all(isinstance(k, str) and k in cols for k in key_cols):
        _group_by_decline()
        return None
    import polars as pl
    from graphistry.compute.gfql.lazy import ExecutionTarget, active_target, collect

    if active_target() == ExecutionTarget.GPU:
        categorical_columns = [
            name for name, dtype in table.schema.items()
            if _dtype_is_stringlike(dtype) and dtype != pl.String
        ]
        if categorical_columns:  # pragma: no cover - polars-gpu only; hosted coverage lane is CPU-only
            table = table.with_columns(
                [pl.col(name).cast(pl.String).alias(name) for name in categorical_columns]
            )
    if any(dtype == pl.Null for dtype in table.schema.values()):
        # GPU scans cannot ingest Null storage. Its schema proves every value is null;
        # allocate typed input buffers without evaluating an aggregate or mutating g.
        table = pl.DataFrame([
            pl.Series(name, [None] * table.height, dtype=pl.Int64)
            if dtype == pl.Null else table.get_column(name)
            for name, dtype in table.schema.items()
        ])
    operand_plan = table.lazy()
    operand_schema = dict(table.schema)
    has_projected_operands = False
    aggs: List["pl.Expr"] = []
    collections: List[Tuple[str, str, bool]] = []
    output_aliases: List[str] = []
    for agg in aggregations:
        if not isinstance(agg, (list, tuple)) or len(agg) not in (2, 3):
            _group_by_decline()
            return None
        # cast: the AggSpec tuple variants make agg[2] an out-of-range index to mypy;
        # the len guard above already proved the shape.
        spec = cast("Sequence[Optional[str]]", agg)
        alias = str(spec[0])
        output_aliases.append(alias)
        func = str(spec[1])
        expr = spec[2] if len(spec) == 3 else None
        if isinstance(expr, str) and expr not in cols and not (func.lower() == "count" and expr == "*"):
            source_expr = expr
            operand = _lower_with_schema(
                table, lambda: lower_expr_str(source_expr, cols), node_id=_active_node_id(g),
                node_aliases=_declared_node_aliases(g), g=g,
            )
            if operand is None:
                _group_by_decline()
                return None
            temporary = "__gfql_aggregate_operand__"
            while temporary in operand_schema:
                temporary += "_"
            # with_columns broadcasts constants to the input height, including zero rows.
            if operand_plan.select(operand.alias(temporary)).collect_schema()[temporary] == pl.Null:
                operand = pl.lit(None, dtype=pl.Int64)
            operand_plan = operand_plan.with_columns(operand.alias(temporary))
            operand_schema = dict(operand_plan.collect_schema())
            expr = temporary
            has_projected_operands = True

        def _is_all_null(col_name: str) -> bool:
            if col_name in cols:
                return table.height > 0 and table[col_name].null_count() == table.height
            null_count = collect(operand_plan.select(pl.col(col_name).null_count())).item()
            return table.height > 0 and null_count == table.height

        try:
            lowered = _agg_expr(
                func, expr, list(operand_schema), alias, operand_schema, _is_all_null,
                gpu=active_target() == ExecutionTarget.GPU,
            )
        except NotImplementedError as exc:
            _group_by_decline(exc)
            return None
        if lowered is None:
            _group_by_decline()
            return None
        if active_target() == ExecutionTarget.GPU and func.lower() in ("collect", "collect_distinct"):
            if not isinstance(expr, str):  # pragma: no cover - _agg_expr returns None (declined above) for a non-str operand
                raise TypeError(f"collect aggregate {alias!r} expected a column operand, got {expr!r}")
            collections.append((alias, expr, func.lower() == "collect_distinct"))
            continue
        if not key_cols and func.lower() in ("collect", "collect_distinct"):
            lowered = lowered.implode().alias(alias)
        aggs.append(lowered)

    if collections:
        try:
            out = _gpu_collection_aggregates(
                operand_plan, key_cols, aggs, collections, operand_schema, output_aliases,
            )
        except NotImplementedError as exc:
            _group_by_decline(exc)
            return None
    else:
        if active_target() == ExecutionTarget.GPU or has_projected_operands or not key_cols:
            plan = (operand_plan.group_by(key_cols, maintain_order=maintain_order).agg(aggs)
                    if key_cols else operand_plan.select(aggs))
            try:
                out = collect(plan)
            except NotImplementedError as exc:
                _group_by_decline(exc)
                return None
        else:
            out = table.group_by(key_cols, maintain_order=maintain_order).agg(aggs)
    result = _rewrap(g, out)
    node_aliases, edge_aliases = g._gfql_rows_node_aliases, g._gfql_rows_edge_aliases
    if node_aliases is not None or edge_aliases is not None:
        shadowed = set(output_aliases)
        result._gfql_rows_node_aliases = (set(node_aliases or ()) & set(key_cols)) - shadowed
        result._gfql_rows_edge_aliases = (set(edge_aliases or ()) & set(key_cols)) - shadowed
    return result


def _unwind_literal_column(name: str, values: Sequence[Union[None, bool, int, float, str]]) -> Optional[pl.Series]:
    """Literal UNWIND values as one column, or None when no single dtype keeps each as written.

    Polars takes the dtype from the first value, so ``[1, 2.5]`` raised while ``[2.5, true]``
    became ``[2.5, 1.0]``. Integers widen to Float64 only where that is exact."""
    import polars as pl

    cats = {_value_category(v) for v in values if v is not None}
    if cats == {"int", "float"}:
        if any(isinstance(v, int) and int(float(v)) != v for v in values):
            return None
        return pl.Series(name, [None if v is None else float(v) for v in values], dtype=pl.Float64)
    if len(cats) > 1:
        return None
    return pl.Series(name, values)


def unwind_polars(g: Plottable, expr: str, as_: str = "value") -> Optional[Plottable]:
    """Native UNWIND for two shapes; None → caller NIEs.

    1. Literal scalar list (``UNWIND [1, 2] AS x``): cross-join each row with the values
       (cypher per-row expansion; empty list → 0 rows). Values no one dtype holds exactly decline.
    2. Carried list column (``WITH collect(x) AS xs UNWIND xs AS y``, i.e. a ``collect()``
       output or any List-dtype binding): explode the list column. Mirrors the pandas oracle
       (``RowPipelineMixin.unwind`` list-column branch) exactly — an empty-list or null cell
       contributes 0 rows; nulls WITHIN a list survive as real elements; the source column is
       retained and the exploded values are appended as ``as_``.

    Everything else — nested-list literals, scalar/non-list columns (whose single-element-list
    Cypher coercion is not yet ported), function/arithmetic results — still declines (NIE)
    rather than risk diverging from pandas."""
    import polars as pl
    from graphistry.compute.gfql.expr_parser import Identifier, ListLiteral, Literal

    if not isinstance(expr, str):
        return None
    parse = _parser()
    if parse is None:
        return None
    try:
        node = parse(expr)
    except Exception:
        return None
    table = _active_table(g)
    if as_ in table.columns:
        return None
    if isinstance(node, ListLiteral) and all(isinstance(it, Literal) for it in node.items):
        values = [it.value for it in node.items if isinstance(it, Literal)]
        column = _unwind_literal_column(as_, values)
        if column is None:
            return None
        rhs = column.to_frame()
        result = _rewrap(g, table.join(rhs, how="cross", maintain_order="left_right"))
        if g._gfql_rows_node_aliases is None and g._gfql_rows_edge_aliases is None:
            result._gfql_rows_node_aliases = set()
            result._gfql_rows_edge_aliases = set()
        return result
    if isinstance(node, Identifier) and node.name in table.columns:
        col = node.name
        if not isinstance(table.schema[col], pl.List):
            # Non-list column: Cypher UNWIND coerces a scalar to a 1-element list (null → 0
            # rows). Those semantics aren't ported here yet, so decline rather than diverge.
            return None
        # pandas oracle: empty/null list cells drop out (0 rows); nulls within a list survive.
        # Copy the source into ``as_`` first (keeping the source column, like pandas), filter
        # out empty/null cells (``list.len()`` is null for a null cell → excluded by the
        # predicate), then explode. Pre-filtering empties also makes the explode independent of
        # the polars ``empty_as_null`` default (stable across polars versions).
        out = table.with_columns(pl.col(col).alias(as_))
        out = out.filter(pl.col(as_).list.len() > 0)
        out = out.explode(as_)
        result = _rewrap(g, out)
        if g._gfql_rows_node_aliases is None and g._gfql_rows_edge_aliases is None:
            result._gfql_rows_node_aliases = set()
            result._gfql_rows_edge_aliases = set()
        return result
    return None


def select_extend_polars(g: Plottable, items: Sequence[SelectItem]) -> Optional[Plottable]:
    """Native polars ``with_(items, extend=True)``: add/overwrite projected columns
    while keeping the existing row table (pandas ``assign`` semantics). Emitted by
    the bindings-path aggregate lowering (pre-aggregation group keys / agg args),
    so it is required for binding-row queries (#1709). None → NIE."""
    table = _active_table(g)
    exprs = _lower_with_schema(
        table, lambda: lower_select_items(items, list(table.columns)), node_id=_active_node_id(g),
        node_aliases=_declared_node_aliases(g), g=g,
    )
    if exprs is None:
        return None
    out = table.with_columns(exprs)
    if _select_emits_temporal_constructor_text(out, items):
        return None
    result = _rewrap(g, out)
    node_aliases, edge_aliases = _projected_row_alias_sets(g, items, extend=True)
    if node_aliases is not None and edge_aliases is not None:
        result._gfql_rows_node_aliases = node_aliases
        result._gfql_rows_edge_aliases = edge_aliases
    return result


def _cartesian_node_bindings_polars(
    g: Plottable,
    ops: "Sequence[ASTObject]",
    node_id: Optional[str],
    alias_prefilters: "Optional[AliasPrefilters]" = None,
) -> Optional[Plottable]:
    """Native polars cross-product for disconnected MATCH aliases (#1273).

    Mirrors the pandas ``_gfql_cartesian_node_bindings_row_table`` oracle: each
    node alias is independently filtered, projected into the ``_gfql_node_alias_lookup_frame``
    schema (``alias``, ``alias.node_id``, ``alias.<col>``, plus the leaked named-op
    FLAG column ``alias.alias = True``), then cross-joined in op order (left-major,
    matching pandas' ``merge`` order so no ORDER BY is needed for parity). The bare
    ``node_id`` residue column that pandas carries (``id_x``/``id_y`` merge suffixes)
    is intentionally dropped: no lowered query references it, and dropping avoids
    polars cross-join column collisions on 3+ aliases.

    Returns None to DECLINE (caller raises the honest NIE) outside the supported
    subset: node ``query=`` params, ``alias == node_id`` (pandas' flag column
    overwrites the id column — no sane shared semantics), and seeded re-entry
    (already gated by the caller). NO-CHEATING: never bridges to pandas.
    """
    import polars as pl
    from graphistry.compute.ast import ASTNode
    from graphistry.compute.gfql.lazy import collect as _lazy_collect
    from .predicates import filter_by_dict_polars

    nodes = g._nodes
    if nodes is None or node_id is None:  # pragma: no cover - defensive: bindings run post-materialize
        return None
    node_id = str(node_id)
    if node_id not in nodes.columns:  # pragma: no cover - defensive: node_id is the bound id column
        return None

    aliases = [op._name for op in ops]
    # Decline outside pandas' RELIABLE zone (empirically derived, keeps parity):
    #  - anonymous node op: the pandas cartesian raises a spurious schema error on
    #    an EMPTY result when a bare `()` is present (it drops the id column) rather
    #    than returning empty — declining avoids that divergence.
    #  - >3 named aliases: the pandas builder's per-alias bare-id merge residue
    #    collides on the 4th frame ("Passing 'suffixes' which cause duplicate
    #    columns"). Both engines must not diverge, so decline to the honest NIE.
    if any(not isinstance(a, str) for a in aliases):
        return None
    named = [a for a in aliases if isinstance(a, str)]
    if len(named) > 3:
        return None

    nodes_lf = nodes.lazy()
    # filter_by_dict_polars is frame-polymorphic (LazyFrame in -> LazyFrame out) but
    # annotated ``pl.DataFrame``; keep the accumulator loose, as this module does.
    per_alias: List[Any] = []
    for op in ops:
        if not isinstance(op, ASTNode) or op.query is not None:  # pragma: no cover - node_cartesian only routes bare ASTNode ops
            return None
        alias = op._name
        if not isinstance(alias, str):  # pragma: no cover - non-str aliases already declined above
            return None
        if alias == node_id:
            # pandas' named-op flag column overwrites the id column here — neither
            # engine has sane semantics; decline (mirrors the single-entity
            # ``rows_binding_ops_polars`` corner).
            return None
        try:
            matched = filter_by_dict_polars(nodes_lf, op.filter_dict)
        except NotImplementedError:  # pragma: no cover - propagate exotic-predicate NIE unchanged
            raise
        except Exception:  # pragma: no cover - defensive: unexpected filter failure declines
            return None
        # L4 pushdown twin of pandas `_gfql_cartesian_node_bindings_row_table`
        matched = _apply_alias_prefilters_polars(
            matched, alias, alias_prefilters,
            categorical_columns=_source_categorical_columns(g, "nodes"),
        )  # honoured, never dropped (#1804)
        cols = matched.collect_schema().names()
        # prop_cols excludes node_id and any real column named == alias; that column is
        # emitted once below as ``alias.alias``: the real user values when the column
        # exists (unshadow parity with pandas), else a typed null (``pl.Boolean`` preserves
        # object ``None`` across pandas 2.x/3.x and avoids ``cudf_polars`` Null-dtype failure).
        prop_cols = [c for c in cols if c != node_id and c != alias]
        exprs = [
            pl.col(node_id).alias(alias),
            pl.col(node_id).alias(f"{alias}.{node_id}"),
            (pl.col(alias) if alias in cols else pl.lit(None, dtype=pl.Boolean)).alias(f"{alias}.{alias}"),
        ]
        exprs.extend(pl.col(c).alias(f"{alias}.{c}") for c in prop_cols)
        per_alias.append(matched.select(exprs))

    if not per_alias:  # pragma: no cover - defensive: ops is non-empty so per_alias is too
        return None
    state = per_alias[0]
    for frame in per_alias[1:]:
        # Left-major cross join → same row order as the pandas constant-key merge.
        state = state.join(frame, how="cross", maintain_order="left_right")
    try:
        out_df = _lazy_collect(state)
    except pl.exceptions.SchemaError:  # pragma: no cover - defensive: cross-join schema clash declines
        return None
    out = _rewrap(g, out_df)
    out._gfql_rows_node_aliases = set(named)
    out._gfql_rows_edge_aliases = set()
    return out


def binding_rows_order_kept_reason(ops: Sequence[ASTObject], *, has_start_nodes: bool) -> Optional[str]:
    """Why this binding-rows plan keeps row order although its consumer cannot see it, or None.

    The one decision the builder executes and ``gfql_explain`` reports.
    """
    from graphistry.compute.ast import ASTEdge
    from graphistry.compute.gfql.lazy import ExecutionTarget, active_target
    from graphistry.compute.gfql.row.pipeline import RowPipelineMixin
    from graphistry.compute.gfql.same_path.edge_semantics import EdgeSemantics
    if has_start_nodes:
        return "start nodes seed the first alias"
    if RowPipelineMixin._gfql_binding_ops_mode(ops) == "node_cartesian":
        return "node cartesian product"
    if any(isinstance(op, ASTEdge) and EdgeSemantics.from_edge(op).is_multihop for op in ops):
        return "variable-length edge"
    if active_target() == ExecutionTarget.GPU:
        return "GPU target preserves order"
    return None


def _binding_rows_polars_outcome(
    g: Plottable,
    binding_ops: Sequence[Dict[str, JSONVal]],
    attach_prop_aliases: Optional[Sequence[str]] = None,
    alias_prefilters: "Optional[AliasPrefilters]" = None,
    attach_prop_columns: Optional[Mapping[str, Sequence[str]]] = None,
    edge_alias_markers: Optional[Set[str]] = None,
    edge_join_predicates: "Optional[EdgeJoinPredicates]" = None,
    preserve_order: bool = True,
    fused_aggregate: Optional[RowFinishAggregate] = None,
    row_finish_shape: Optional[RowFinishShape] = None,
    pre_collect_predicates: "Optional[PreCollectPredicates]" = None,
) -> BindingRowsOutcome:
    """Native polars bindings-row table for connected alias patterns (#1709).

    Materializes one row per matched path for an alternating ``n/e/n/...`` pattern
    (the ``rows(binding_ops=...)`` op emitted by Cypher multi-alias lowering), with
    the same meaningful schema as the pandas engine: bare ``alias`` id columns,
    ``edge_alias.col`` edge-payload columns, and ``alias.{col}`` node-property
    columns per node alias. (The pandas frame additionally carries join-residue
    columns — raw ``node_id``, ``a__a_join__``, leaked ``__gfql_edge_index__`` —
    that no lowered query references; those are intentionally not replicated.)

    ``alias_prefilters`` are honoured natively via
    ``_apply_alias_prefilters_polars`` at the same per-alias points as the pandas
    builder (seed / per-hop edge / endpoint frames); a spec the polars lowering
    cannot serve raises a typed NotImplementedError naming the feature — NEVER a
    silent drop (rows the caller filtered out coming back is the worst class).

    Covers fixed-length hops, bounded variable-length (directed ``-[*i..k]->`` and
    undirected ``-[*1..k]-``), unbounded DIRECTED fixed point (``-[*]->`` /
    ``-[*0..]->``), and the node-only cartesian mode.

    Returns None to DECLINE (caller raises the honest NIE) for anything outside
    that subset: undirected variable-length outside ``min_hops == 1`` (including
    undirected unbounded), aliased variable-length relationships, unbounded
    segments without ``to_fixed_point``, shortestPath scalar bindings, node
    ``query=`` / edge query or endpoint-match params, hop labels, HAS_-label
    destination disambiguation on duplicate-node-id graphs (unique-id graphs run
    native — pandas would not narrow there either), duplicate-id re-entry seeds,
    and the legacy ``alias_endpoints`` variant. NO-CHEATING: never bridges to
    pandas. Parity gate: differential tests vs the pandas oracle.
    """
    import polars as pl
    from graphistry.compute.ast import ASTEdge, ASTNode, ASTObject, from_json as ast_from_json
    from graphistry.compute.gfql.lazy import collect as _lazy_collect, collect_cpu as _lazy_collect_cpu
    from graphistry.compute.gfql.row.pipeline import RowPipelineMixin
    from graphistry.compute.gfql.same_path.edge_semantics import EdgeSemantics
    from .predicates import filter_by_dict_polars

    def _names(lf: pl.LazyFrame) -> List[str]:
        # LazyFrame column names WITHOUT collecting data (schema-only resolve).
        return lf.collect_schema().names()

    # Build from the PRE-CHAIN base graph, exactly like the pandas oracle
    # (`_gfql_binding_rows`: `base_nodes = base_graph._nodes`, every alias step
    # `op.execute(g=base_graph, ...)`) and like the indexed builder below, which is
    # already handed `base_graph`. Rebuilding from the chain OUTPUT instead would
    # silently under-report: the traversal prunes to nodes/edges IT considers
    # matched, and that is not the same set the bindings builder matches — e.g. a
    # zero-hop var-length segment (`-[*0..k]->`, `-[*0..]->`) binds a seed with no
    # outgoing edge, which the traversal drops entirely. Fuzz-verified: with the
    # chain output as the source, `-[*0..2]->` lost those rows against pandas.
    base_graph = g._gfql_rows_base_graph
    if base_graph is None:
        base_graph = g
    nodes = base_graph._nodes
    edges = base_graph._edges
    node_id = base_graph._node
    src = base_graph._source
    dst = base_graph._destination
    if (nodes is None or node_id is None) and edges is not None:
        try:
            base_graph = base_graph.materialize_nodes()
        except Exception:
            return _BINDING_ROWS_DECLINED
        nodes = base_graph._nodes
        node_id = base_graph._node
        from graphistry.Engine import Engine as _MatEngine, df_to_engine as _mat_to_engine, is_polars_df as _mat_is_polars
        if nodes is not None and not _mat_is_polars(nodes):
            nodes = _mat_to_engine(nodes, _MatEngine.POLARS)
    if nodes is None or edges is None or node_id is None or src is None or dst is None:
        return _BINDING_ROWS_DECLINED
    known_edge_rows = edges.height if isinstance(edges, pl.DataFrame) else None
    seed_ids_lf: Optional[Any] = None  # LazyFrame; Any avoids the union-typed seed_nodes.join mismatch
    seed_row_col: Optional[str] = None
    start_nodes = g._gfql_start_nodes
    reentry_token_col: Optional[str] = None
    if start_nodes is not None:
        # Bounded WITH->MATCH re-entry: the carried WITH rows seed the first alias.
        # A multiplicity key turns duplicate carried ids into vectorized bag joins,
        # preserving one logical path bag per prefix row without per-row execution.
        from graphistry.Engine import Engine as _Engine, df_to_engine as _df_to_engine, is_polars_df as _is_polars
        from graphistry.compute.gfql.cypher.reentry.naming import (
            REENTRY_ROW_TOKEN_OUTPUT,
            _reentry_hidden_column_name,
        )
        sn = _lazy_collect_cpu(start_nodes) if isinstance(start_nodes, pl.LazyFrame) else start_nodes
        if not _is_polars(sn):
            sn = _df_to_engine(sn, _Engine.POLARS)
        if node_id not in sn.columns:
            return _BINDING_ROWS_DECLINED
        candidate_token_col = _reentry_hidden_column_name(REENTRY_ROW_TOKEN_OUTPUT)
        if candidate_token_col in sn.columns and candidate_token_col in nodes.columns:
            reentry_token_col = candidate_token_col
            seed_ids = sn.select([pl.col(node_id), pl.col(reentry_token_col)]).drop_nulls()
        else:
            seed_ids = sn.select(pl.col(node_id)).drop_nulls()
        # eager by construction (a LazyFrame start_nodes is collected above), but the polars
        # guard narrows to the eager-or-lazy union and cannot express "eager only"
        if reentry_token_col is None and seed_ids.height != seed_ids.unique().height:
            seed_row_col = generate_safe_column_name_from(
                "__gfql_seed_row__", [node_id, *sn.columns]
            )
            seed_ids = seed_ids.with_row_index(seed_row_col)
        seed_ids_lf = seed_ids.lazy()

    ops: List[ASTObject] = [ast_from_json(op_json, validate=False) for op_json in binding_ops]
    # Shared validation (engine-agnostic): raises the canonical GFQLValidationError
    # for malformed op sequences / duplicate aliases — same error as pandas.
    RowPipelineMixin._gfql_validate_binding_ops(ops)
    preserve_order = preserve_order or binding_rows_order_kept_reason(
        ops, has_start_nodes=start_nodes is not None) is not None
    if RowPipelineMixin._gfql_binding_ops_mode(ops) == "node_cartesian":
        if seed_ids_lf is not None:
            # A WITH->MATCH seed constrains the FIRST alias, but the cartesian builder
            # below does not thread it; running it would silently ignore the seed
            # (wrong cross-product). Decline honestly (the alternating-path seed is
            # applied at seed_nodes; node-cartesian re-entry stays pandas-only).
            return _BINDING_ROWS_DECLINED
        # MATCH (a), (b), ... disconnected node aliases: native cross-product.
        return BindingRowsOutcome(graph=_cartesian_node_bindings_polars(g, ops, node_id, alias_prefilters))
    if RowPipelineMixin._gfql_is_shortest_path_scalar_binding_ops(ops):
        return _BINDING_ROWS_DECLINED  # shortestPath scalar contract: BFS/native backends, pandas-only

    from graphistry.compute.gfql.index import bindings as indexed_bindings
    from graphistry.compute.gfql.lazy import active_target, ExecutionTarget
    from graphistry.Engine import Engine
    engine_concrete = (
        Engine.POLARS_GPU
        if active_target() == ExecutionTarget.GPU
        else Engine.POLARS
    )
    # The chain boundary may already have decided this exact plan (served or
    # declined) before the canonical traversal; reuse that decision instead of
    # recomputing it — and re-recording a duplicate trace step.
    from graphistry.compute.gfql.index.handoff import read_handoff

    handoff = read_handoff(g)
    plan = list(binding_ops)
    # a prefiltered plan never reuses a prefilter-blind handoff state (pandas twin gate)
    indexed_state = (
        handoff.state
        if handoff is not None and handoff.serves(plan, engine_concrete) and not alias_prefilters
        else None
    )
    if indexed_state is None and not (handoff is not None and handoff.declined(plan)):
        indexed_state = indexed_bindings.try_indexed_connected_bindings_state(
            base_graph,
            ops,
            engine=engine_concrete,
            start_nodes=start_nodes,
            alias_prefilters=alias_prefilters,
        )
    if indexed_state is not None:
        return _finish_binding_rows_polars(
            g,
            ops,
            # engine-polymorphic by declaration; on the polars branch the helper
            # builds polars frames, so narrow once here rather than widening the
            # finisher's contract back to Any
            cast("pl.DataFrame", indexed_state.state),
            cast(Dict[str, "pl.DataFrame"], indexed_state.alias_frames),
            str(node_id),
            attach_prop_aliases,
            attach_prop_columns=attach_prop_columns,
            pre_collect_predicates=pre_collect_predicates,
            decline_on_schema_error=False,  # our own state: a schema clash is a bug
            preserve_order=preserve_order,
            fused_aggregate=fused_aggregate,
            known_edge_rows=known_edge_rows,
            row_finish_shape=row_finish_shape,
        )

    for idx, op in enumerate(ops):
        if idx % 2 == 0:
            if not isinstance(op, ASTNode) or op.query is not None:
                return _BINDING_ROWS_DECLINED
        else:
            if not isinstance(op, ASTEdge):
                return _BINDING_ROWS_DECLINED
            sem = EdgeSemantics.from_edge(op)
            if sem.is_multihop:
                # Served: bounded fwd/rev/undirected windows and the unbounded DIRECTED fixed point.
                if isinstance(op._name, str):
                    return _BINDING_ROWS_DECLINED
                _resolved_max = op.max_hops if op.max_hops is not None else op.hops
                if bool(op.to_fixed_point) and _resolved_max is not None:
                    #  - `to_fixed_point` COMBINED WITH an explicit bound. Master declined
                    #    this outright (it declined on `bool(op.to_fixed_point)` alone), and
                    #    serving it is silently wrong for min_hops >= 3 — the same
                    #    reconstruction gap as the unbounded case: `MATCH (a)-[*3..5]->(b)`
                    #    with the flag set gives pandas 0 and polars 30 on a 7-node acyclic
                    #    graph. Cypher never emits this combination (the parser sets
                    #    to_fixed_point False for `*k` / `*i..k` and only leaves max_hops
                    #    None for `*` / `*k..`), so it is reachable through the AST /
                    #    `rows(binding_ops=...)` wire surface only — but "hard to reach" is
                    #    not "correct", and declining it merely restores what master did.
                    return _BINDING_ROWS_DECLINED
                if _resolved_max is None:
                    if not bool(op.to_fixed_point) or op.direction == "undirected":
                        return _BINDING_ROWS_DECLINED
                    # Unbounded serves min_hops 0 and 1 only; >= 2 is the divergence above.
                    _resolved_min_unbounded = op.min_hops if op.min_hops is not None else (
                        op.hops if op.hops is not None else 1
                    )
                    if _resolved_min_unbounded > 1:
                        return _BINDING_ROWS_DECLINED
                if op.direction == "undirected":
                    _resolved_min = op.min_hops if op.min_hops is not None else (
                        op.hops if op.hops is not None else 1
                    )
                    if _resolved_min != 1:
                        return _BINDING_ROWS_DECLINED
            # Residual decline: pandas' `max_reached_hop` is a dedup-by-node eccentricity, not a
            # longest-trail length, so a DIRECTED min_hops window under-reports on the pandas lane.
            if op.min_hops is not None or op.max_hops is not None:
                _vl_min = op.min_hops if op.min_hops is not None else (
                    op.hops if op.hops is not None else 1
                )
                _prev_op = ops[idx - 1] if idx >= 1 else None
                _seeded_start = start_nodes is not None or (
                    isinstance(_prev_op, ASTNode) and bool(_prev_op.filter_dict)
                )
                if op.direction != "undirected" and (
                    _vl_min >= 3 or (_vl_min >= 2 and _seeded_start)
                ):
                    return _BINDING_ROWS_DECLINED
            if op.direction not in ("forward", "reverse", "undirected"):
                return _BINDING_ROWS_DECLINED
            if any(
                value is not None
                for value in (
                    op.edge_query, op.source_node_match, op.destination_node_match,
                    op.source_node_query, op.destination_node_query,
                    op.label_node_hops, op.label_edge_hops,
                    op.output_min_hops, op.output_max_hops,
                )
            ):
                return _BINDING_ROWS_DECLINED
            if bool(op.label_seeds) or bool(op.include_zero_hop_seed):
                return _BINDING_ROWS_DECLINED

    node_id = str(node_id)
    src = str(src)
    dst = str(dst)

    try:
        # Build the WHOLE binding table as ONE deferred pl.LazyFrame and collect
        # ONCE on the active target: under engine='polars-gpu' the
        # entire join chain + property attach runs on cudf_polars in a single GPU
        # collect (~4-5× vs CPU on the join phase — de-risk probe 2026-07-06);
        # under 'polars' it collects on CPU (parity-identical). NO-CHEATING: a
        # GPU-incapable plan node makes `collect` raise NotImplementedError (honest
        # NIE → use engine='pandas'/'polars'), never a silent CPU fallback.
        nodes_lf = nodes.lazy()
        edges_lf = edges.lazy()
        # A null-promoted endpoint dtype SchemaErrors the join chain; align losslessly to the node-id dtype.
        _node_dtype = nodes_lf.collect_schema().get(node_id)
        _edge_schema = edges_lf.collect_schema()
        _endpoint_casts = []
        for _endpoint in {src, dst}:
            _e_dtype = _edge_schema.get(_endpoint)
            if _e_dtype is None or _node_dtype is None or _e_dtype == _node_dtype:
                continue
            if _dtype_is_int(_e_dtype) and _dtype_is_float(_node_dtype):
                _endpoint_casts.append(pl.col(_endpoint).cast(_node_dtype))
            elif _dtype_is_float(_e_dtype) and _dtype_is_int(_node_dtype):
                _nonintegral = bool(
                    _lazy_collect_cpu(edges_lf.select(
                        (
                            pl.col(_endpoint).is_not_null()
                            & (pl.col(_endpoint) != pl.col(_endpoint).round(0))
                        ).any()
                    )).item()
                )
                if not _nonintegral:
                    _endpoint_casts.append(pl.col(_endpoint).cast(_node_dtype))
        if _endpoint_casts:
            edges_lf = edges_lf.with_columns(_endpoint_casts)
        # openCypher trail semantics: stable per-edge identity for the
        # at-most-once-per-path relationship constraint (pandas twin:
        # _gfql_connected_bindings_state's edge-identity column).
        _ident_col = generate_safe_column_name_from(ROW_EDGE_IDENTITY_BASE, _edge_schema.names())
        edges_lf = edges_lf.with_row_index(_ident_col)
        trail_cols_pl: List[str] = []
        previous_relationship_scope = 0
        first_op = ops[0]
        if not isinstance(first_op, ASTNode):
            return _BINDING_ROWS_DECLINED
        seed_nodes = filter_by_dict_polars(nodes_lf, first_op.filter_dict)
        if reentry_token_col is not None:
            # Require a unique entity/token key for each reentry occurrence.
            seed_identity = _lazy_collect_cpu(seed_nodes.select([node_id, reentry_token_col]))
            if seed_identity.height != seed_identity.unique().height:
                return _BINDING_ROWS_DECLINED
        if seed_row_col is not None:
            _duplicate_source_ids = bool(_lazy_collect_cpu(
                seed_nodes.select(pl.col(node_id).is_duplicated().any())
            ).item())
            if _duplicate_source_ids:
                return _BINDING_ROWS_DECLINED
        if seed_ids_lf is not None:
            # WITH->MATCH re-entry seed: constrain the first alias to the carried ids, keeping seed_nodes unique on node_id.
            seed_nodes = seed_nodes.join(seed_ids_lf, on=node_id, how="semi")

        # L4 pushdown twin of pandas `_gfql_connected_bindings_state`'s seed prefilter
        seed_nodes = _apply_alias_prefilters_polars(
            seed_nodes, first_op._name, alias_prefilters,
            categorical_columns=_source_categorical_columns(g, "nodes"),
        )  # honoured, never dropped (#1804)
        if reentry_token_col is not None:
            hidden_cols = [
                col for col in _names(seed_nodes)
                if isinstance(col, str) and col.startswith("__cypher_reentry_")
            ]
            # The reentry token encodes the carried WITH row order, so sort by it; the unique() ahead of it is a no-op.
            state = seed_nodes.select(
                [pl.col(col) for col in hidden_cols]
                + [pl.col(node_id).alias(WALK_CURRENT_COL)]
            ).unique(subset=[reentry_token_col, WALK_CURRENT_COL]).sort(reentry_token_col)  #2370
        elif seed_row_col is not None and seed_ids_lf is not None:
            # Polars semi joins always keep the LEFT frame's order, so the carried seed frame goes on the left.
            state = seed_ids_lf.join(
                seed_nodes.select(pl.col(node_id)),
                on=node_id,
                how="semi",
                maintain_order="left",
            ).select(pl.col(seed_row_col), pl.col(node_id).alias(WALK_CURRENT_COL))
        elif seed_ids_lf is not None:
            # seed_ids_lf already holds the carried WITH row order, so no row index and no sort are needed.
            state = seed_ids_lf.join(
                seed_nodes.select(pl.col(node_id)),
                on=node_id,
                how="semi",
                maintain_order="left",
            ).select(pl.col(node_id).alias(WALK_CURRENT_COL))
        else:
            state = seed_nodes.select(
                pl.col(node_id).alias(WALK_CURRENT_COL)
            ).unique(subset=[WALK_CURRENT_COL], maintain_order=preserve_order)
        alias_frames: Dict[str, pl.LazyFrame] = {}
        node_aliases: List[str] = []
        edge_aliases: List[str] = []
        literal_sources: Dict[Tuple[str, str], str] = {}
        edge_schemas: Dict[str, Callable[[], Mapping[str, pl.DataType]]] = {}
        edge_origins: Dict[str, Callable[[], Mapping[str, str]]] = {}
        pattern_alias_names = frozenset(op._name for op in ops if isinstance(op._name, str))
        propagation_eligible = _simple_unique_binding_names(op._name for op in ops)
        equality_literals = _equality_literal_prefilters(alias_prefilters, literal_sources)
        first_alias = first_op._name
        if isinstance(first_alias, str):
            state = state.with_columns(pl.col(WALK_CURRENT_COL).alias(first_alias))
            if reentry_token_col is not None:
                hidden_cols = [
                    col for col in _names(seed_nodes)
                    if isinstance(col, str) and col.startswith("__cypher_reentry_")
                ]
                # Preserve the hidden token across explicit WITH projection.
                alias_frames[first_alias] = seed_nodes.unique(
                    subset=[node_id, reentry_token_col], keep="first", maintain_order=True
                )
            elif seed_row_col is not None:
                # The seed semi join left seed_nodes unique on node_id, so the alias frame needs no de-duplication.
                alias_frames[first_alias] = seed_nodes
            else:
                alias_frames[first_alias] = seed_nodes
            node_aliases.append(first_alias)

        _open_node_node_count = nodes.height if isinstance(nodes, pl.DataFrame) else None
        _open_node_size_ok = (
            _open_node_node_count is not None
            and _open_node_node_count >= BINDING_OPEN_NODE_MIN_NODE_ROWS
            and reentry_token_col is None
            and seed_row_col is None
        )
        _start_has_constraint = (
            seed_ids_lf is not None
            or bool(first_op.filter_dict)
            or (isinstance(first_op._name, str) and alias_prefilters is not None and first_op._name in alias_prefilters)
        )
        _start_is_narrow = False
        if (
            _open_node_size_ok
            and _open_node_node_count is not None
            and _start_has_constraint
            and active_target() != ExecutionTarget.GPU
        ):
            _start_df = _lazy_collect_cpu(state)
            _start_is_narrow = _start_df.height <= max(1, int(_open_node_node_count * CPU_SEED_FIRST_MAX_SEED_SHARE))
            state = _start_df.lazy()

        for edge_idx in range(1, len(ops), 2):
            edge_op = ops[edge_idx]
            if not isinstance(edge_op, ASTEdge):
                return _BINDING_ROWS_DECLINED
            relationship_scope = edge_op.relationship_scope
            if relationship_scope != previous_relationship_scope:
                _present_trails = [trail_col for trail_col in trail_cols_pl if trail_col in _names(state)]
                if _present_trails:
                    state = state.drop(_present_trails)
                trail_cols_pl = []
                previous_relationship_scope = relationship_scope
            sem = EdgeSemantics.from_edge(edge_op)
            from graphistry.compute.gfql.index.property_lookup import property_candidate_positions
            from graphistry.compute.gfql.index.engine_arrays import take_rows_polars
            from graphistry.compute.gfql.lazy import ExecutionTarget, active_target
            import numpy as np

            positions = property_candidate_positions(
                base_graph, "edges", edges, edge_op.edge_match, engine_concrete,
            )
            candidates_lf = edges_lf
            if positions is not None:
                # Identity is the ORIGINAL edge position, shared across all hops.
                candidates_lf = take_rows_polars(edges, positions).with_columns(
                    pl.Series(_ident_col, np.asarray(positions), dtype=pl.get_index_type()),
                ).lazy()
                if _endpoint_casts:
                    candidates_lf = candidates_lf.with_columns(_endpoint_casts)
            edges_f = filter_by_dict_polars(candidates_lf, edge_op.edge_match)
            edge_alias = edge_op._name
            def _spec_filters() -> List[EdgeJoinPredicateSpec]:
                if edge_join_predicates is None or not isinstance(edge_alias, str):
                    return []
                specs: List[EdgeJoinPredicateSpec] = []
                for prev_alias in edge_aliases:
                    key = f"{min(prev_alias, edge_alias)}|{max(prev_alias, edge_alias)}"
                    specs.extend(edge_join_predicates.get(key, []))
                return specs

            if not sem.is_multihop and isinstance(edge_alias, str):
                # pandas' per-hop edge prefilter twin; src/dst = join keys, never searched
                edges_f = _apply_alias_prefilters_polars(
                    edges_f, edge_alias, alias_prefilters, reserved=(src, dst),
                    categorical_columns=_source_categorical_columns(g, "edges"),
                )
                # Equalities the join already enforces, hoisted onto this alias; declining one never changes results.
                from graphistry.compute.exceptions import GFQLValidationError
                from graphistry.compute.gfql.identifiers import render_cypher_identifier

                hop_alias: str = edge_alias
                hop_op: ASTEdge = edge_op
                hop_src: str = src
                hop_dst: str = dst
                hop_edges = edges_f
                edge_schemas[hop_alias] = _lazy_schema(hop_edges)
                edge_origins[hop_alias] = _origins_thunk(hop_edges, hop_alias, hop_src, hop_dst, _ident_col, attach_prop_columns)

                equality_literals.update(_edge_match_equality_literals(hop_alias, hop_op.edge_match, edge_schemas[hop_alias]))
                # Filtering this alias's edges first would change the endpoints the forward HAS_<Label> probe sees.
                _keeps_collision_domain = _has_label_destination_probe_col(hop_op, ops[edge_idx + 1], nodes.columns, sem.is_multihop) is not None

                def _admitted_keys() -> "FrozenSet[Tuple[str, str]]":
                    oriented_probe = _orient_alias_edges(
                        hop_edges.head(0), hop_alias, hop_op, sem, hop_src, hop_dst, _ident_col, attach_prop_columns,
                    )[1]
                    keys, _ = _admit_equi_keys(
                        _spec_filters(), hop_alias, edge_aliases, dict(state.collect_schema()), dict(oriented_probe.collect_schema()),
                        (WALK_CURRENT_COL,), (WALK_FROM_COL,),
                    )
                    return frozenset(keys)

                for own_col, literal in ([] if _keeps_collision_domain or not propagation_eligible else _derive_equality_prefilters(
                    hop_alias, edge_aliases, edge_join_predicates, equality_literals, edge_schemas, _memoized(_admitted_keys), edge_origins, pattern_alias_names, literal_sources,
                )):
                    try:
                        text = f"{render_cypher_identifier(edge_alias)}.{render_cypher_identifier(own_col)} = {literal}"
                        edges_f = _apply_alias_prefilters_polars(
                            edges_f, edge_alias, {edge_alias: [{"kind": "expr", "text": text}]},
                            reserved=(src, dst), categorical_columns=_source_categorical_columns(g, "edges"),
                        )
                    except (NotImplementedError, GFQLValidationError, ValueError):
                        equality_literals.pop((edge_alias, own_col), None)
            if (
                edge_idx == 1 and not sem.is_multihop and not sem.is_undirected
                and (bool(first_op.filter_dict) or (isinstance(first_op._name, str) and alias_prefilters is not None and first_op._name in alias_prefilters))
                and reentry_token_col is None and seed_row_col is None and seed_ids_lf is None
                and active_target() is not ExecutionTarget.GPU
                and _has_label_destination_probe_col(edge_op, ops[edge_idx + 1], nodes.columns, sem.is_multihop) is None
            ):
                _other_prefilter = (
                    bool(edge_op.edge_match)
                    or (isinstance(alias_prefilters, dict) and bool(alias_prefilters.get(edge_alias)))
                    or any(k[0] == edge_alias for k in equality_literals)
                )
                _restricted = (
                    _seed_first_restrict(
                        edges_f, state, seed_nodes, dst if sem.is_reverse else src, nodes.height, known_edge_rows,
                        _other_prefilter,
                    )
                    if known_edge_rows is not None and isinstance(nodes, pl.DataFrame) else None  # counts need eager frames
                )
                if _restricted is not None:
                    edges_f = _restricted
                from graphistry.compute.gfql.index.api import record_fast_path_decision
                record_fast_path_decision(
                    path="seed_first_edge_restriction",
                    served=_restricted is not None,
                    reason=(
                        "restricted first-hop edges to the seed ids"
                        if _restricted is not None
                        else "edge-row threshold, seed share or shape declined"
                    ),
                    engine="polars",
                )
            edges_f, oriented = _orient_alias_edges(
                edges_f, edge_alias, edge_op, sem, src, dst, _ident_col, attach_prop_columns,
            )

            next_op = ops[edge_idx + 1]
            if not isinstance(next_op, ASTNode):
                return _BINDING_ROWS_DECLINED
            candidate_nodes = nodes_lf
            dis_label_col = _has_label_destination_probe_col(edge_op, next_op, nodes.columns, sem.is_multihop)
            if dis_label_col is not None:
                # Only collisions among reached nodes trigger HAS_<Label> narrowing.
                # Probe before destination predicates, matching the eager binding walk.
                reached = state.select(WALK_CURRENT_COL).join(
                    oriented.select([WALK_FROM_COL, WALK_TO_COL]),
                    left_on=WALK_CURRENT_COL, right_on=WALK_FROM_COL, how="inner",
                ).select(WALK_TO_COL)
                candidate_nodes = nodes_lf.join(
                    reached, left_on=node_id, right_on=WALK_TO_COL, how="semi",
                )
                candidate_nodes = candidate_nodes.filter(
                    ~pl.col(node_id).is_duplicated().any()
                    | pl.col(dis_label_col).fill_null(False).cast(pl.Boolean)
                )
            next_nodes = filter_by_dict_polars(candidate_nodes, next_op.filter_dict)
            # pandas' endpoint prefilter twin: before the id set, so membership + alias frame agree
            next_nodes = _apply_alias_prefilters_polars(
                next_nodes, next_op._name, alias_prefilters,
                categorical_columns=_source_categorical_columns(g, "nodes"),
            )
            next_node_ids = next_nodes.select(node_id).unique()
            defers_check = False
            if not sem.is_multihop and _open_node_size_ok and active_target() != ExecutionTarget.GPU:
                from graphistry.compute.gfql.index.api import record_fast_path_decision

                defers_check = bool(_defers_destination_check(
                    next_op, dis_label_col, alias_prefilters, alias_frames, _start_is_narrow,
                ))
                record_fast_path_decision(
                    path="binding_open_node",
                    served=defers_check,
                    reason=(
                        "destinations checked after the join" if defers_check
                        else "start set not narrow" if not _start_is_narrow
                        else "next node constrained or bound"
                    ),
                    engine="polars",
                )
            if not sem.is_multihop and not defers_check:
                # Filter endpoint candidates before joining from the current state.
                # For graph-bench q5/q6/q7, pushed Interest/City predicates make
                # this turn an all-edges scan into a small-domain edge semi-join.
                _destination_filtered = bool(next_op.filter_dict) or (
                    isinstance(next_op._name, str) and alias_prefilters is not None and bool(alias_prefilters.get(next_op._name))
                )
                _cut = (
                    _destination_first_restrict(oriented, next_nodes, node_id, known_edge_rows)
                    if _destination_filtered and dis_label_col is None and known_edge_rows is not None
                    and isinstance(nodes, pl.DataFrame) and active_target() is not ExecutionTarget.GPU
                    else None
                )
                if _destination_filtered and active_target() is not ExecutionTarget.GPU:
                    from graphistry.compute.gfql.index.api import record_fast_path_decision
                    record_fast_path_decision(
                        path="destination_first_edge_restriction",
                        served=_cut is not None,
                        reason=("cut edges to the destination ids" if _cut is not None
                                else "edge-row threshold, id count or shape declined"),
                        engine="polars",
                    )
                oriented = _cut if _cut is not None else oriented.join(
                    next_node_ids,
                    left_on=WALK_TO_COL,
                    right_on=node_id,
                    how="semi",
                )

            # Column collision between edge payload and accumulated state → decline
            # (pandas resolves via merge suffixes; unreferenced-by-queries either way).
            overlap = (set(_names(oriented)) - {WALK_FROM_COL}) & set(_names(state))
            if overlap:
                return _BINDING_ROWS_DECLINED
            path_order: Optional[str] = None
            _new_trail: Optional[str] = None
            if sem.is_multihop:
                # Same defaults as the pandas builder: a bare hops=k means exactly k.
                min_hops_value = edge_op.min_hops if edge_op.min_hops is not None else (
                    edge_op.hops if edge_op.hops is not None else 1
                )
                max_hops_value = edge_op.max_hops if edge_op.max_hops is not None else edge_op.hops
                min_hops = int(min_hops_value)
                state_cols = _names(state)
                if max_hops_value is None:
                    # UNBOUNDED directed fixed point (`-[*0..]->`, LDBC IS6). Gated
                    # above to to_fixed_point=True and a directed edge. Termination is
                    # data-dependent, so unlike the bounded branch this one cannot stay
                    # fully lazy — it collects one frontier per hop.
                    state, _fp_trail_cols = _directed_fixed_point_binding_rows_polars(
                        state,
                        oriented.select([WALK_FROM_COL, WALK_TO_COL]),
                        state_cols,
                        min_hops=min_hops,
                    )
                elif sem.is_undirected:
                    # One row per orientation (a self-loop just one); a relationship binds once per
                    # path, so a same-edge backtrack dies while a PARALLEL-edge return trip is legal.
                    max_hops = int(max_hops_value)
                    normal = edges_f.filter(pl.col(src) != pl.col(dst))
                    loops = edges_f.filter(pl.col(src) == pl.col(dst))
                    ident = pl.col(_ident_col)
                    fwd = normal.select([pl.col(src).alias(WALK_FROM_COL), pl.col(dst).alias(WALK_TO_COL), ident])
                    rev = normal.select([pl.col(dst).alias(WALK_FROM_COL), pl.col(src).alias(WALK_TO_COL), ident])
                    loop = loops.select([pl.col(src).alias(WALK_FROM_COL), pl.col(dst).alias(WALK_TO_COL), ident])
                    pairs = pl.concat([fwd, rev, loop], how="vertical")
                    reachable = [state.select(state_cols)] if min_hops == 0 else []
                    current = state
                    _und_trail_cols: List[str] = []
                    for _hop in range(1, max_hops + 1):
                        joined = current.join(
                            pairs, left_on=WALK_CURRENT_COL, right_on=WALK_FROM_COL, how="inner",
                            maintain_order="left_right",
                        )
                        for _used in trail_cols_pl + _und_trail_cols:
                            joined = joined.filter(
                                (pl.col(_ident_col) != pl.col(_used)) | pl.col(_used).is_null()
                            )
                        _hop_trail = trail_column_name(len(trail_cols_pl) + len(_und_trail_cols))
                        joined = joined.rename({_ident_col: _hop_trail})
                        _und_trail_cols.append(_hop_trail)
                        joined = joined.drop(WALK_CURRENT_COL).rename({WALK_TO_COL: WALK_CURRENT_COL})
                        current = joined.select(state_cols + _und_trail_cols)
                        if _hop >= min_hops:
                            reachable.append(current)
                    state = pl.concat(reachable, how="diagonal") if reachable else state.limit(0)
                    trail_cols_pl = trail_cols_pl + _und_trail_cols
                else:
                    # Bounded directed var-length (`-[*1..k]->`), trail-tracked.
                    state, _seg_trail_cols = _directed_varlen_reachable_polars(
                        state,
                        oriented.select([WALK_FROM_COL, WALK_TO_COL, _ident_col]),
                        state_cols,
                        min_hops=min_hops,
                        max_hops=int(max_hops_value),
                        trail_cols_in=trail_cols_pl,
                        ident_col=_ident_col,
                    )
                    trail_cols_pl = trail_cols_pl + _seg_trail_cols
            else:
                equi_keys: List[Tuple[str, str, str]] = []
                admitted, residual_exprs = _admit_equi_keys(
                    _spec_filters(), edge_alias, edge_aliases, dict(state.collect_schema()), dict(oriented.collect_schema()),
                    (WALK_CURRENT_COL,), (WALK_FROM_COL,),
                ) if isinstance(edge_alias, str) else ([], [])
                for state_ref, edge_ref in admitted:
                    rhs_shadow = generate_safe_column_name_from(
                        "__gfql_rhs_key__", _names(state) + _names(oriented),
                    )
                    oriented = oriented.with_columns(pl.col(edge_ref).alias(rhs_shadow))
                    equi_keys.append((state_ref, edge_ref, rhs_shadow))

                path_order = (
                    generate_safe_column_name_from("__gfql_path_order__", _names(state) + _names(oriented))
                    if preserve_order else None
                )
                left_keys = [WALK_CURRENT_COL] + [left_key for left_key, _, _ in equi_keys]
                right_keys = [WALK_FROM_COL] + [right_key for _, right_key, _ in equi_keys]
                joined_state = state.with_row_index(path_order) if path_order is not None else state
                state = (
                    joined_state.join(oriented, left_on=left_keys, right_on=right_keys, how="inner")
                    .drop(WALK_CURRENT_COL)
                    .rename({WALK_TO_COL: WALK_CURRENT_COL})
                )
                if equi_keys:
                    state_names = state.collect_schema().names()
                    shadow_names = {rhs_shadow for _, _, rhs_shadow in equi_keys}
                    right_refs = {right_ref for _, right_ref, _ in equi_keys}
                    restore_exprs = [
                        pl.col(name)
                        for name in state_names
                        if name not in shadow_names and name not in right_refs
                    ]
                    restore_exprs.extend(
                        pl.col(rhs_shadow).alias(right_ref) for _, right_ref, rhs_shadow in equi_keys
                    )
                    state = state.select(restore_exprs)
                residual_alias_columns = (
                    {alias: frozenset(schema_thunk().keys()) for alias, schema_thunk in edge_schemas.items()}
                    if residual_exprs else None
                )
                for text in residual_exprs:
                    schema = state.collect_schema()
                    lowered = _lower_with_schema_map(
                        schema, lambda: lower_expr_str(text, list(schema)),
                        alias_frame_columns=residual_alias_columns,
                    )
                    if lowered is not None:
                        state = state.filter(lowered)
                for _used in trail_cols_pl:
                    state = state.filter(
                        (pl.col(_ident_col) != pl.col(_used)) | pl.col(_used).is_null()
                    )
                _new_trail = trail_column_name(len(trail_cols_pl))
                state = state.rename({_ident_col: _new_trail})
                if isinstance(edge_alias, str) and edge_alias in (edge_alias_markers or set()):
                    state = state.with_columns(
                        pl.col(_new_trail).alias(_edge_alias_presence_column(edge_alias))
                    )
                trail_cols_pl = trail_cols_pl + [_new_trail]

            if sem.is_multihop:
                # Variable-length rows carry no ordinal to re-sort by, so this join must keep the walk order.
                state = state.join(
                    next_node_ids,
                    left_on=WALK_CURRENT_COL,
                    right_on=node_id,
                    how="semi",
                    maintain_order="left",
                )
            # Non-multihop: WALK_CURRENT_COL is a node id, checked by the pre-join semi or just below when deferred.
            if not sem.is_multihop and path_order is not None and _new_trail is not None:
                state = state.sort([path_order, _new_trail]).drop(path_order)
            if defers_check:
                state = state.cache()  # read twice: for the ids reached, then to drop rows without a node
                next_nodes = nodes_lf.join(
                    state.select(WALK_CURRENT_COL).unique(),
                    left_on=node_id, right_on=WALK_CURRENT_COL, how="semi", maintain_order="left",
                ).cache()
                state = state.join(
                    next_nodes.select(node_id), left_on=WALK_CURRENT_COL, right_on=node_id,
                    how="semi", maintain_order="left",
                )
            next_alias = next_op._name
            if isinstance(next_alias, str):
                state = state.with_columns(pl.col(WALK_CURRENT_COL).alias(next_alias))
                alias_frames[next_alias] = next_nodes
                node_aliases.append(next_alias)
            if isinstance(edge_alias, str):
                edge_aliases.append(edge_alias)

        if trail_cols_pl:
            _present = [c for c in trail_cols_pl if c in _names(state)]
            if _present:
                state = state.drop(_present)
        if seed_row_col is not None:
            state = state.drop(seed_row_col)
        # The finisher's frame type is a constrained TypeVar so `state.join(lookup)`
        # type-checks. The GENERIC builder above mixes eager and lazy frames across
        # its (pre-existing) branches, so inference cannot pick one here; the
        # indexed caller binds cleanly. Narrow just this call rather than widening
        # the finisher back to `Any`.
        return _finish_binding_rows_polars(
            g, ops, state, alias_frames, node_id, attach_prop_aliases,
            decline_on_schema_error=True,  # pandas-vs-polars join-key dtype divergence
            attach_prop_columns=attach_prop_columns,
            preserve_order=preserve_order,
            fused_aggregate=fused_aggregate,
            known_edge_rows=known_edge_rows,
            row_finish_shape=row_finish_shape,
            pre_collect_predicates=pre_collect_predicates,
        )
    except pl.exceptions.SchemaError:
        return _BINDING_ROWS_DECLINED


def binding_rows_polars(
    g: Plottable,
    binding_ops: Sequence[Dict[str, JSONVal]],
    attach_prop_aliases: Optional[Sequence[str]] = None,
    alias_prefilters: "Optional[AliasPrefilters]" = None,
    attach_prop_columns: Optional[Mapping[str, Sequence[str]]] = None,
    edge_alias_markers: Optional[Set[str]] = None,
    edge_join_predicates: "Optional[EdgeJoinPredicates]" = None,
    preserve_order: bool = True,
    fused_aggregate: Optional[RowFinishAggregate] = None,
    row_finish_shape: Optional[RowFinishShape] = None,
    pre_collect_predicates: "Optional[PreCollectPredicates]" = None,
) -> Optional[Plottable]:
    """The bindings-row graph (None = decline); see ``_binding_rows_polars_outcome``."""
    return _binding_rows_polars_outcome(
        g, binding_ops, attach_prop_aliases, alias_prefilters=alias_prefilters,
        attach_prop_columns=attach_prop_columns, edge_alias_markers=edge_alias_markers,
        edge_join_predicates=edge_join_predicates, preserve_order=preserve_order,
        fused_aggregate=fused_aggregate, row_finish_shape=row_finish_shape,
        pre_collect_predicates=pre_collect_predicates,
    ).graph

def can_select_native(items: Sequence[SelectItem], columns: Sequence[str]) -> bool:
    return lower_select_items(items, columns) is not None


def can_order_by_native(keys: Sequence[OrderKey], columns: Sequence[str]) -> bool:
    return lower_order_by_keys(keys, columns) is not None
