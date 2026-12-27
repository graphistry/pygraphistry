"""Unary-operator surface pins (#1902 review round).

The GFQL grammar admits EXACTLY three unary operators -- `+`, `-`, `not`. `~` and `!`
are NOT in the language, so every dispatch over `UnaryOp.op` is total once it covers
those three; `UnaryOpName` makes that checkable instead of leaving an if/elif chain
over a bare `str` to fall through silently.

Every expected value is HAND-COMPUTED from openCypher (integer `/` truncates toward
zero; `%` is the truncated remainder carrying the sign of the DIVIDEND; an integer
zero divisor is an error). Cross-engine agreement is NOT used as an oracle -- pandas,
polars and cudf have been wrong together before on this stack.
"""
from graphistry.tests.gpu_lanes import POLARS_GPU_LANE
from graphistry.tests.gpu_lanes import CUDF_LANE
import importlib.util
import math
import os
from decimal import Decimal

import pandas as pd
import pytest

import graphistry
from graphistry.Engine import is_polars_df
from graphistry.compute.exceptions import (
    ErrorCode,
    GFQLCallExecutionError,
    GFQLTypeError,
    GFQLValidationError,
)
from graphistry.compute.gfql.cypher.expression_text import render_expr_node
from graphistry.compute.gfql.expr_parser import (
    GFQLExprParseError,
    UnaryOp,
    parse_expr,
)
from graphistry.compute.gfql.row.pipeline import (
    _pandas_series_to_int64,
    _to_cypher_int64_scalar,
)
from graphistry.compute.gfql.language_defs import GFQL_ALLOWED_UNARY_OPS

try:
    import polars as pl
    HAS_POLARS = True
except ImportError:
    HAS_POLARS = False

try:
    import cudf
    HAS_CUDF = True
except ImportError:
    HAS_CUDF = False

HAS_CUDF_POLARS = importlib.util.find_spec("cudf_polars") is not None

ENGINES = [
    "pandas",
    pytest.param("polars", marks=pytest.mark.skipif(not HAS_POLARS, reason="polars not installed")),
    pytest.param(
        "cudf",
        marks=pytest.mark.skipif(
            not HAS_CUDF or not CUDF_LANE,
            reason="cudf tests need TEST_CUDF=1 (e.g. dgx-spark)",
        ),
    ),
]

# neg spans both signs so a floored `//` (-7 // 2 == -4) cannot pass as truncation (-3).
_NODES = pd.DataFrame({
    "id": ["a", "b", "c", "d"],
    "neg": [-7, -8, 7, 8],
    "flag": [True, False, True, False],
    "score": [1.5, -2.0, 0.0, 2.5],
})
_EDGES = pd.DataFrame({"src": ["a"], "dst": ["b"]})


def _graph(engine, nodes=None, edges=None):
    nodes = _NODES if nodes is None else nodes
    edges = _EDGES if edges is None else edges
    if engine in {"polars", "polars-gpu"}:
        nodes, edges = pl.from_pandas(nodes), pl.from_pandas(edges)
    elif engine == "cudf":
        nodes, edges = cudf.from_pandas(nodes), cudf.from_pandas(edges)
    return graphistry.nodes(nodes, "id").edges(edges, "src", "dst")


def _values(engine, expr, column="v", nodes=None):
    """Run `RETURN n.id AS id, <expr> AS v` and return v ordered by id."""
    out = _graph(engine, nodes=nodes).gfql(
        f"MATCH (n) RETURN n.id AS id, {expr} AS {column}", engine=engine
    )._nodes
    if is_polars_df(out):
        out = out.to_pandas(use_pyarrow_extension_array=True)
    elif engine == "cudf":
        return [
            None if value is None else value
            for value in out.sort_values("id").to_arrow()[column].to_pylist()
        ]
    return [
        None if value is None or (not isinstance(value, (list, tuple, dict)) and pd.isna(value)) else value
        for value in out.sort_values("id")[column].tolist()
    ]


SIGNED_ZERO_ENGINES = ENGINES + [
    pytest.param(
        "polars-gpu",
        marks=pytest.mark.skipif(
            not HAS_CUDF_POLARS or not POLARS_GPU_LANE,
            reason="requires actual polars-gpu",
        ),
    )
]


@pytest.mark.parametrize("engine", SIGNED_ZERO_ENGINES)
@pytest.mark.parametrize(
    ("expr", "expected_value", "expected_sign"),
    [
        ("-0.0", 0.0, -1.0),
        ("- 0.0", 0.0, -1.0),
        ("-(0.0)", 0.0, -1.0),
        ("0.0 * -1.0", 0.0, -1.0),
        ("+0.0", 0.0, 1.0),
        ("-2.0", -2.0, -1.0),
        ("+2.0", 2.0, 1.0),
    ],
    ids=["adjacent", "spaced", "parenthesized", "multiply", "plus-zero", "minus-nonzero", "plus-nonzero"],
)
def test_signed_zero_and_nonzero_literals_keep_sign(engine, expr, expected_value, expected_sign):
    values = _values(engine, expr)
    assert values == [expected_value] * 4
    assert all(math.copysign(1.0, value) == expected_sign for value in values)


@pytest.mark.parametrize("engine", SIGNED_ZERO_ENGINES)
def test_zero_sign_survives_alternating_evaluation(engine):
    """A backend that reuses a scalar by value (0.0 == -0.0) returns the first sign seen, so alternate both orders."""
    for expr, expected_sign in [("-0.0", -1.0), ("+0.0", 1.0), ("-0.0", -1.0), ("0.0", 1.0), ("0.0 * -1.0", -1.0)]:
        values = _values(engine, expr)
        assert values == [0.0] * 4
        assert [math.copysign(1.0, value) for value in values] == [expected_sign] * 4, expr


@pytest.mark.parametrize("engine", SIGNED_ZERO_ENGINES)
@pytest.mark.parametrize("nodes", [_NODES.iloc[:0], _NODES.iloc[[1, 2]]], ids=["empty", "filtered-index"])
def test_zero_scalar_projection_keeps_float_dtype_and_row_count(engine, nodes):
    """A broadcast float zero stays float64 on every frame shape, including zero rows and a non-default index."""
    out = _graph(engine, nodes=nodes).gfql("MATCH (n) RETURN n.id AS id, 0.0 AS v, -0.0 AS w", engine=engine)._nodes
    if is_polars_df(out):
        out = out.to_pandas(use_pyarrow_extension_array=False)
    elif engine == "cudf":
        out = out.to_pandas()
    assert len(out) == len(nodes)
    assert pd.api.types.is_float_dtype(out["v"].dtype)
    assert pd.api.types.is_float_dtype(out["w"].dtype)


@pytest.mark.parametrize("engine", SIGNED_ZERO_ENGINES)
@pytest.mark.parametrize("operand", ["n.flag", "n.id > 1"], ids=["boolean-column", "comparison"])
def test_unary_minus_of_a_boolean_keeps_its_existing_result(engine, operand):
    """Only float negation changed (to keep the sign of zero): a boolean operand is still arithmetic on pandas/cuDF
    (-True == -1, -False == 0) and a typed error on Polars, never a logical inversion."""
    nodes = pd.DataFrame({"id": [1, 2], "flag": [True, False]})
    query = f"MATCH (n) RETURN n.id AS id, -({operand}) AS v"
    graph = _graph(engine, nodes=nodes)
    if engine in {"polars", "polars-gpu"}:
        with pytest.raises(GFQLTypeError):
            graph.gfql(query, engine=engine)
        return
    out = graph.gfql(query, engine=engine)._nodes
    if engine == "cudf":
        out = out.to_pandas()
    values = out.sort_values("id")["v"].tolist()
    expected = [-1, 0] if operand == "n.flag" else [0, -1]
    assert values == expected
    assert all(not isinstance(v, bool) for v in values)


# ---------------------------------------------------------------- the op set itself

def test_grammar_admits_exactly_plus_minus_not():
    """The authoritative unary-op set; a new operator must update it deliberately."""
    assert set(GFQL_ALLOWED_UNARY_OPS) == {"+", "-", "not"}


@pytest.mark.parametrize("expr", ["~x", "!x", "~ 1", "!true"])
def test_tilde_and_bang_are_not_in_the_language(expr):
    """`~`/`!` are UNREACHABLE: the grammar rejects them, so no evaluator can see them."""
    with pytest.raises(GFQLExprParseError):
        parse_expr(expr)


def test_unary_op_ast_only_ever_carries_an_admitted_op():
    for expr, expected in [("+x", "+"), ("-x", "-"), ("NOT x", "not"), ("not x", "not")]:
        node = parse_expr(expr)
        assert isinstance(node, UnaryOp)
        assert node.op == expected
        assert node.op in GFQL_ALLOWED_UNARY_OPS


def test_unknown_unary_op_raises_typed_error_naming_the_op():
    """A programmatically-built (grammar-impossible) op must raise a TYPED error naming
    it -- not fall through the if/elif chain into a generic 'AST evaluator unsupported'."""
    from graphistry.compute.gfql.row import pipeline as row_pipeline_mixin

    g = _graph("pandas")
    ctx = row_pipeline_mixin._RowPipelineAdapter(g)
    with pytest.raises(GFQLTypeError) as exc:
        ctx._gfql_eval_expr_ast(g._nodes, UnaryOp(op="~", operand=parse_expr("neg")))  # type: ignore[arg-type]
    assert "~" in str(exc.value)
    assert "unary" in str(exc.value).lower()


# ------------------------------------------------- expression_text round-trip (`--`)

@pytest.mark.parametrize("expr", ["- -2", "- - -2", "-(-2)", "- -x", "+ +2", "-x", "+x", "NOT x"])
def test_rendered_unary_reparses(expr):
    """render_expr_node output must be re-parseable: the parser folds a signed literal
    into the Literal, so `- -2` renders via a naive concat as the unparseable `(--2)`."""
    rendered = render_expr_node(parse_expr(expr))
    parse_expr(rendered)  # must not raise


def test_nested_unary_minus_renders_without_fusing_signs():
    assert render_expr_node(parse_expr("- -2")) == "(- -2)"


# ------------------------------------------------------------ end-to-end, per engine

@pytest.mark.parametrize("engine", ENGINES)
def test_unary_plus_is_identity(engine):
    """+n.neg leaves values untouched (openCypher unary plus)."""
    assert _values(engine, "+n.neg") == [-7, -8, 7, 8]


@pytest.mark.parametrize("engine", ENGINES)
def test_unary_minus_negates(engine):
    assert _values(engine, "-n.neg") == [7, 8, -7, -8]


@pytest.mark.parametrize("engine", ENGINES)
def test_int_division_truncates_toward_zero(engine):
    """-7/2 = -3 (truncate), NOT -4 (floor). Sign pairs cover all four quadrants."""
    assert _values(engine, "n.neg / 2") == [-3, -4, 3, 4]
    assert _values(engine, "n.neg / -2") == [3, 4, -3, -4]


@pytest.mark.parametrize("engine", ENGINES)
def test_int_modulo_is_truncated_remainder(engine):
    """Sign of the DIVIDEND (Java/openCypher): -7 % 3 = -1, not Python's floored 2."""
    assert _values(engine, "n.neg % 3") == [-1, -2, 1, 2]
    assert _values(engine, "n.neg % -3") == [-1, -2, 1, 2]


@pytest.mark.parametrize("engine", ENGINES)
def test_nested_unary_minus_divisor_serves_truncated_division(engine):
    """`- -2` is the literal 2 after double negation -> same answer as `/ 2`."""
    assert _values(engine, "n.neg / - -2") == [-3, -4, 3, 4]


@pytest.mark.parametrize("engine", ENGINES)
def test_unary_minus_zero_divisor_still_errors(engine):
    """`-(0)` is still an integer zero divisor -- the unary wrapper must not smuggle it
    past the gate into a silent polars `// 0` null."""
    for divisor in ["0", "-(0)", "+(0)"]:
        with pytest.raises((GFQLTypeError, NotImplementedError)) as exc:
            _values(engine, f"n.neg / {divisor}")
        if isinstance(exc.value, GFQLTypeError):
            assert "zero" in str(exc.value).lower()


# --------------------------------------------------------- bool-vs-number x-engine

@pytest.mark.parametrize("engine", ENGINES)
def test_bool_column_ordered_against_number_never_matches(engine):
    """openCypher: ordering a BOOLEAN against a NUMBER is incomparable -> null -> the row
    drops. Pinned on every engine (the polars filter_by_dict lowering has its own guard)."""
    out = _graph(engine).gfql("MATCH (n) WHERE n.flag > 0 RETURN n.id AS id", engine=engine)._nodes
    if hasattr(out, "to_pandas"):
        out = out.to_pandas()
    assert len(out) == 0


@pytest.mark.parametrize("engine", ENGINES)
def test_bool_column_equality_against_bool_still_served(engine):
    """Equality is NOT ordering -- the incomparability guard must not swallow it."""
    out = _graph(engine).gfql("MATCH (n) WHERE n.flag = true RETURN n.id AS id", engine=engine)._nodes
    if hasattr(out, "to_pandas"):
        out = out.to_pandas()
    assert sorted(out["id"].tolist()) == ["a", "c"]


# ------------------------------------------------------------------- row multiplicity

@pytest.mark.parametrize("engine", ENGINES)
def test_duplicate_rows_each_get_their_own_result(engine):
    """Row multiplicity: 3 identical rows -> 3 identical results, not a collapsed 1."""
    nodes = pd.DataFrame({"id": ["a", "b", "c"], "neg": [-7, -7, -7], "flag": [True] * 3,
                          "score": [1.0] * 3})
    assert _values(engine, "n.neg / 2", nodes=nodes) == [-3, -3, -3]


@pytest.mark.parametrize("engine", ENGINES)
def test_single_row_frame(engine):
    nodes = pd.DataFrame({"id": ["a"], "neg": [-7], "flag": [True], "score": [1.0]})
    assert _values(engine, "n.neg / 2", nodes=nodes) == [-3]


@pytest.mark.parametrize("engine", ENGINES)
def test_empty_frame_yields_no_rows_not_an_error(engine):
    nodes = pd.DataFrame({"id": pd.Series([], dtype="object"), "neg": pd.Series([], dtype="int64"),
                          "flag": pd.Series([], dtype="bool"), "score": pd.Series([], dtype="float64")})
    edges = pd.DataFrame({"src": pd.Series([], dtype="object"), "dst": pd.Series([], dtype="object")})
    out = _graph(engine, nodes=nodes, edges=edges).gfql(
        "MATCH (n) RETURN n.id AS id, n.neg / 2 AS v", engine=engine)._nodes
    if hasattr(out, "to_pandas"):
        out = out.to_pandas()
    assert len(out) == 0


@pytest.mark.parametrize("engine", ENGINES)
def test_boolean_ordered_against_number_in_the_row_lane_is_null(engine):
    """The WHERE-pushdown guard and the ROW-lane guard are different code paths; a
    projected comparison exercises the row lane, where the answer is null (not False)."""
    assert _values(engine, "n.flag > n.neg") == [None] * 4
    assert _values(engine, "n.flag > 0") == [None] * 4


@pytest.mark.parametrize("engine", ENGINES)
def test_case_over_unmatched_optional_alias_when_null_falls_to_else(engine):
    """Simple CASE compares with '=', so an UNMATCHED optional alias (null) does not
    match `WHEN null` -- it falls to ELSE. Entity-alias twin of the property-ref rule."""
    nodes = pd.DataFrame({"id": ["a", "b"], "neg": [-7, 8], "flag": [True, False],
                          "score": [1.0, 2.0]})
    edges = pd.DataFrame({"src": ["a"], "dst": ["b"], "type": ["KNOWS"]})
    q = ("MATCH (a) OPTIONAL MATCH (a)-[:NOPE]->(z) "
         "RETURN a.id AS id, CASE z WHEN null THEN 'none' ELSE 'found' END AS v")
    try:
        out = _graph(engine, nodes=nodes, edges=edges).gfql(q, engine=engine)._nodes
    except NotImplementedError as decline:
        assert engine != "pandas", f"pandas must not decline: {decline}"
        assert "does not yet natively support" in str(decline)
        return
    if hasattr(out, "to_pandas"):
        out = out.to_pandas()
    assert out.sort_values("id")["v"].tolist() == ["found", "found"]


# ------------------------------------------------------------------ toInteger(string)

@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("literal,expected", [
    ("'12'", 12),
    ("'9223372036854775807'", 9223372036854775807),
    ("'-9223372036854775808'", -9223372036854775808),
    ("'9223372036854775808'", None),
    ("'-9223372036854775809'", None),
    ("'00000000000000000000000000000000000000001'", 1),
    ("'-00000000000000000000000000000000000000001'", -1),
    ("'1.9'", 1),          # truncates toward zero, like Neo4j
    ("'x1'", None),        # unparseable -> null
    ("'nan'", None),
    ("'inf'", None),       # parses as a float but has NO integer value
    ("'-inf'", None),
    ("'1e400'", None),     # overflows to inf on the float hop
])
def test_tointeger_of_a_string_without_an_in_range_integer_value_is_null(engine, literal, expected):
    """openCypher: toInteger of a string without an in-range integer value is null -- never a raw
    OverflowError surfacing as 'AST evaluator unsupported'.

    polars may decline this lowering; the decline must be a TYPED NotImplementedError
    naming the unsupported row op, never a silent skip or a different answer.
    """
    try:
        assert _values(engine, f"toInteger({literal})") == [expected] * 4
    except NotImplementedError as decline:
        assert engine == "polars", f"{engine} must not decline: {decline}"


@pytest.mark.parametrize("value,expected", [
    (None, None),
    (True, 1),
    (False, 0),
    ("  -007  ", -7),
    ("١٢", 12),
    ("١.٥", 1),
    ("1.9", 1),
    ("nan", None),
    ("-inf", None),
    ("x1", None),
    (9223372036854775807, 9223372036854775807),
    (2**63, None),
    (9.9, 9),
    (float("inf"), None),
    (float("nan"), None),
    (Decimal("-2.9"), -2),
    (Decimal("Infinity"), None),
    (object(), None),
])
def test_tointeger_scalar_uses_cypher_semantics_by_operand_type(value, expected):
    """Scalar literals share one Cypher conversion contract, with overflow as null."""
    assert _to_cypher_int64_scalar(value) == expected


@pytest.mark.parametrize("engine", ENGINES)
def test_tointeger_string_column_boundaries_are_null(engine):
    """A string column covers exact boundaries, truncation, invalid, non-finite, and null cells."""
    nodes = pd.DataFrame({
        "id": list("abcdefghijk"),
        "s": [
            "9223372036854775807", "-9223372036854775808",
            "9223372036854775808", "-9223372036854775809",
            "12.9", "x1", "inf", "-inf", "nan", "1e400", None,
        ],
    })
    assert _values(engine, "toInteger(n.s)", nodes=nodes) == [
        9223372036854775807, -9223372036854775808, None, None,
        12, None, None, None, None, None, None,
    ]


@pytest.mark.parametrize("engine", ENGINES)
def test_tointeger_accepts_supported_decimal_digits_without_float_loss(engine):
    """ASCII and Arabic/Indic decimal digits follow Neo4j's decimal grammar exactly."""
    nodes = pd.DataFrame({
        "id": list("abcdef"),
        "s": ["١", "-٢", "+" + "٠" * 40 + "٢", "٥", "x١", "١x"],
    })
    expected = [1, -2, 2, 5, None, None]
    assert _values(engine, "toInteger(n.s)", nodes=nodes) == expected


@pytest.mark.parametrize("engine", ENGINES)
def test_tointeger_decimal_digit_rows_remain_independent(engine):
    """Valid Unicode digits stay valid when mixed with ASCII, invalid, and null rows."""
    nodes = pd.DataFrame({
        "id": list("abcde"),
        "s": ["١", "2", "x", None, "٣"],
    })
    assert _values(engine, "toInteger(n.s)", nodes=nodes) == [1, 2, None, None, 3]


@pytest.mark.parametrize("engine", ENGINES)
def test_tointeger_wide_unicode_boundaries_stay_exact(engine):
    """Supported Unicode digits reuse exact ASCII parsing, including mixed overflow rows."""
    nodes = pd.DataFrame({
        "id": list("abcde"),
        "s": [
            "٩٠٠٧١٩٩٢٥٤٧٤٠٩٩٣",
            "৯২২৩৩৭২০৩৬৮৫৪৭৭৫৮০৭",
            "٩٢٢٣٣٧٢٠٣٦٨٥٤٧٧٥٨٠٨",
            "x١",
            None,
        ],
    })
    assert _values(engine, "toInteger(n.s)", nodes=nodes) == [
        9007199254740993,
        9223372036854775807,
        None,
        None,
        None,
    ]


@pytest.mark.parametrize("engine", ENGINES)
def test_tointeger_generalizes_decimal_digit_scripts(engine):
    """Every Unicode decimal-digit script follows the same exact parser and trim behavior."""
    nodes = pd.DataFrame({
        "id": list("abcde"),
        "s": [
            "９００７１９９２５４７４０９９３",
            "९२२३३७२०३६८५४७७५८०७",
            "  ١  ",
            "½",
            None,
        ],
    })
    assert _values(engine, "toInteger(n.s)", nodes=nodes) == [
        9007199254740993,
        9223372036854775807,
        1,
        None,
        None,
    ]


@pytest.mark.parametrize("storage", ["python", "pyarrow"])
def test_tointeger_unicode_digits_are_backend_storage_stable(storage):
    """Pandas string storage backends share one supported Unicode decimal-digit contract."""
    with pd.option_context("mode.string_storage", storage):
        nodes = pd.DataFrame({
            "id": ["a", "b", "c", "d"],
            "s": pd.Series(["９００７１９９２５４７４０９９３", "  ١  ", "½", None], dtype="string"),
        })
        assert _values("pandas", "toInteger(n.s)", nodes=nodes) == [
            9007199254740993,
            1,
            None,
            None,
        ]


def test_tointeger_pandas_helper_preserves_duplicate_indexes():
    """Positional assignment must not reindex through duplicated pandas labels."""
    mixed = pd.Series(["١", "٢", "x"], index=[0, 0, 0], dtype="string")
    assert [None if pd.isna(value) else int(value) for value in _pandas_series_to_int64(mixed)] == [1, 2, None]

    aligned = pd.Series(["١", "0", "١", "0"], index=[1, 0, 1, 0], dtype="string")
    assert _pandas_series_to_int64(aligned).tolist() == [1, 0, 1, 0]


def test_tointeger_pandas_helper_separates_exact_text_from_overflow():
    """Leading zeros stay exact and out-of-range text never enters the float fallback."""
    values = pd.Series(
        ["0" * 20, "0" * 30 + "7", "-" + "0" * 26],
        index=["a", "a", "a"],
    )
    assert _pandas_series_to_int64(values).tolist() == [0, 7, 0]

    boundaries = pd.Series(
        [
            "9223372036854775807",
            "-9223372036854775808",
            "+" + "0" * 30 + "9223372036854775807",
            "-" + "0" * 30 + "9223372036854775808",
            "9223372036854775808",
            "-9223372036854775809",
            "١",
        ],
        index=[0, 0, 0, 0, 1, 1, 1],
    )
    actual = [None if pd.isna(value) else int(value) for value in _pandas_series_to_int64(boundaries)]
    assert actual == [
        9223372036854775807,
        -9223372036854775808,
        9223372036854775807,
        -9223372036854775808,
        None,
        None,
        1,
    ]


@pytest.mark.parametrize("engine", ENGINES)
def test_tointeger_native_integer_boundaries_stay_exact(engine):
    """Native integer columns must remain integer-routed: no IEEE 53-bit or float hop."""
    nodes = pd.DataFrame({
        "id": list("abcd"),
        "i": pd.Series([
            2**53 + 1,
            2**63 - 1,
            -2**63,
            None,
        ], dtype="Int64"),
    })
    assert _values(engine, "toInteger(n.i)", nodes=nodes) == [
        2**53 + 1, 2**63 - 1, -2**63, None,
    ]


@pytest.mark.parametrize("engine", ENGINES)
def test_tointeger_unsigned_integer_overflow_is_null(engine):
    """Unsigned integers above INT64_MAX are outside Cypher INTEGER, not wrapped."""
    nodes = pd.DataFrame({
        "id": list("abc"),
        "u": pd.Series([0, 2**63 - 1, 2**63], dtype="uint64"),
    })
    assert _values(engine, "toInteger(n.u)", nodes=nodes) == [0, 2**63 - 1, None]


@pytest.mark.parametrize("engine", ENGINES)
def test_tointeger_float_bounds_are_asymmetric(engine):
    """INT64_MIN is representable; float(INT64_MAX) and beyond overflow to null."""
    nodes = pd.DataFrame({
        "id": list("abcd"),
        "f": [-float(2**63), float(2**63), 1e30, 12.9],
    })
    assert _values(engine, "toInteger(n.f)", nodes=nodes) == [
        -2**63, None, None, 12,
    ]


@pytest.mark.parametrize("engine", ENGINES)
def test_tointeger_scalar_literal_and_column_agree_at_boundaries(engine):
    """Scalar literals take the same asymmetric-bound route as typed columns."""
    assert _values(engine, "toInteger(9007199254740993)") == [9007199254740993] * 4
    assert _values(engine, "toInteger(9223372036854775807)") == [2**63 - 1] * 4
    assert _values(engine, "toInteger(-9223372036854775808)") == [-2**63] * 4


@pytest.mark.parametrize("engine", ENGINES)
def test_null_cell_propagates_through_truncated_division(engine):
    """null / 2 is null (Cypher 3VL) -- and must not become 0 via a fillna in the
    truncation path."""
    nodes = pd.DataFrame({"id": ["a", "b"], "neg": pd.Series([-7, None], dtype="Int64"),
                          "flag": [True, False], "score": [1.0, 2.0]})
    assert _values(engine, "n.neg / 2", nodes=nodes) == [-3, None]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("expression", [
    "[x IN [1, []] | toInteger(x)]",
    "[x IN [1, {}] | toFloat(x)]",
])
def test_tointeger_and_tofloat_reject_non_scalar_comprehension_items(engine, expression):
    """Numeric conversions accept scalar integer/float/string items only."""
    graph = _graph(engine)
    with pytest.raises(GFQLValidationError) as error:
        graph.gfql(f"MATCH ()-[:T]->() RETURN {expression} AS v", engine=engine)
    assert error.value.code == ErrorCode.E108


@pytest.mark.parametrize("engine", ["pandas", pytest.param("polars", marks=pytest.mark.skipif(not HAS_POLARS, reason="polars not installed"))])
def test_tointeger_comprehension_accepts_boolean_items_on_pandas(engine):
    """toInteger(Boolean) is valid, unlike toFloat; Polars keeps its existing NIE decline."""
    try:
        assert _values(engine, "[x IN [true, false] | toInteger(x)]") == [[1, 0]] * 4
    except NotImplementedError as decline:
        assert engine == "polars", f"{engine} must not decline: {decline}"


@pytest.mark.parametrize("engine", ENGINES)
def test_tointeger_leading_zeros_use_numeric_magnitude(engine):
    """Exact-integer admission is based on normalized magnitude, not raw text length."""
    nodes = pd.DataFrame({
        "id": list("abcd"),
        "s": ["0" * 40 + "1", "-" + "0" * 40 + "1", "+" + "0" * 40 + "1", "0" * 40],
    })
    assert _values(engine, "toInteger(n.s)", nodes=nodes) == [1, -1, 1, 0]


@pytest.mark.parametrize("engine", ["pandas"])
def test_tointeger_constant_projection_ignores_unconsumed_invalid_items(engine):
    """An unsupported item is harmless when the projection never consumes x."""
    assert _values(engine, "[x IN [1, []] | toInteger(1)]") == [[1, 1]] * 4


@pytest.mark.parametrize("engine", ["pandas"])
def test_numeric_comprehension_invalid_consumed_items_still_raise(engine):
    """Relaxing the guard must not turn actual invalid item consumption into a list."""
    for expression in ["[x IN [1, []] | toInteger(x)]", "[x IN [1, {}] | toFloat(x)]"]:
        with pytest.raises(GFQLValidationError) as error:
            _graph(engine).gfql(f"MATCH (n) RETURN {expression} AS v", engine=engine)
        assert error.value.code == ErrorCode.E108


@pytest.mark.parametrize("expression", [
    "toInteger([])",
    "toInteger({a: 1})",
    "toFloat([])",
    "toFloat({a: 1})",
    "toFloat(true)",
    "toBoolean([])",
    "toBoolean({a: 1})",
    "toString([])",
    "toString({a: 1})",
])
def test_conversion_rejects_statically_invalid_direct_literals(expression):
    """Validation happens before an engine sees a provably unsupported conversion."""
    with pytest.raises(GFQLValidationError) as error:
        graphistry.nodes(pd.DataFrame({"id": ["a"]})).gfql(
            f"MATCH (n) RETURN {expression} AS v", language="cypher"
        )
    assert error.value.code == ErrorCode.E108


@pytest.mark.parametrize("function", ["toInteger", "toFloat", "toBoolean", "toString"])
def test_conversion_rejects_statically_invalid_bound_parameters(function):
    """Compile-time parameter folding participates in the same static type check."""
    with pytest.raises(GFQLValidationError) as error:
        graphistry.nodes(pd.DataFrame({"id": ["a"]})).gfql(
            f"MATCH (n) RETURN {function}($value) AS v",
            params={"value": []},
            language="cypher",
        )
    assert error.value.code == ErrorCode.E108


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("expression,expected", [
    ("toInteger('41')", 41),
    ("toFloat(2)", 2.0),
    ("toBoolean(true)", True),
    ("toString(2)", "2"),
])
def test_conversion_valid_literal_executes_across_engines(engine, expression, expected):
    """Each conversion keeps at least one statically valid scalar execution path."""
    assert _values(engine, expression) == [expected] * 4


@pytest.mark.parametrize("engine", ["pandas"])
def test_conversion_unconsumed_invalid_comprehension_items_compile(engine):
    """The source item is not an operand when the projection ignores it."""
    assert _values(engine, "[x IN [1, []] | toString('x')]") == [["x", "x"]] * 4


@pytest.mark.parametrize("engine", ["pandas"])
@pytest.mark.parametrize("expression,expected", [
    ("[n IN [1] | toInteger(n)]", [[1]]),
    ("[n IN ['x'] | toString(n)]", [["x"]]),
    ("[x IN [1, []] | [x IN [1] | toInteger(x)]]", [[[1], [1]]]),
])
def test_conversion_respects_comprehension_lexical_binding(engine, expression, expected):
    """Comprehension variables shadow graph aliases; graph aliases remain rejected."""
    assert _values(engine, expression) == expected * 4
    with pytest.raises(GFQLValidationError) as error:
        _graph(engine).gfql(
            "MATCH (n) RETURN [x IN [1] | toInteger(n)] AS v", engine=engine
        )
    assert error.value.code == ErrorCode.E108


@pytest.mark.parametrize("engine", ["pandas"])
def test_conversion_ignores_shadowed_outer_item_in_nested_argument(engine):
    """An inner comprehension binding hides the outer item, even in nested arguments."""
    expression = "[x IN [1, []] | toString([x IN [1] | x])]"
    assert _values(engine, expression) == [["[1]", "[1]"]] * 4


@pytest.mark.parametrize("engine", ["pandas"])
def test_conversion_uses_outer_scope_for_nested_source(engine):
    """A nested source is evaluated before its binding shadows the outer item."""
    for variable in ["x", "y"]:
        expression = f"[x IN [1, []] | [{variable} IN [toInteger(x)] | {variable}]]"
        with pytest.raises(GFQLValidationError) as error:
            _graph(engine).gfql(f"MATCH (n) RETURN {expression} AS v", engine=engine)
        assert error.value.code == ErrorCode.E108


@pytest.mark.parametrize("engine", ["pandas"])
def test_conversion_uses_outer_scope_for_nested_quantifier_source(engine):
    """A quantifier source is also evaluated before its binding is introduced."""
    for variable in ["x", "y"]:
        expression = f"[x IN [1, []] | any({variable} IN [toInteger(x)] WHERE {variable})]"
        with pytest.raises(GFQLValidationError) as error:
            _graph(engine).gfql(f"MATCH (n) RETURN {expression} AS v", engine=engine)
        assert error.value.code == ErrorCode.E108


@pytest.mark.parametrize("engine", ["pandas"])
@pytest.mark.parametrize("source", ["[1]", "['1']"])
def test_conversion_shadowed_source_still_runs_valid_body(engine, source):
    """Binding a valid nested source preserves the shadowed comprehension body."""
    assert _values(engine, f"[x IN [1, []] | [x IN {source} | toInteger(x)]]") == [[[1], [1]]] * 4


@pytest.mark.parametrize("engine", ["pandas"])
@pytest.mark.parametrize("function,expected", [
    ("toInteger", 1),
    ("toFloat", 1.0),
    ("toBoolean", True),
    ("toString", "1"),
])
def test_conversion_binding_is_lexical_for_nested_variables(engine, function, expected):
    """A differently named nested binding leaves the outer comprehension item visible."""
    expression = f"[x IN [1, []] | [y IN ['1'] | {function}(x)]]"
    with pytest.raises(GFQLValidationError) as error:
        _graph(engine).gfql(f"MATCH (n) RETURN {expression} AS v", engine=engine)
    assert error.value.code == ErrorCode.E108
