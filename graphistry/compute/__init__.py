from .ComputeMixin import ComputeMixin
from .ast import (
    n, e, e_forward, e_reverse, e_undirected,
    let, remote, ref, call,
    rows, select, with_, return_, where_rows, order_by, skip, limit, distinct, unwind, group_by
)
from .chain import Chain
from .calls import hypergraph
from graphistry.models.gfql.types.call import CallMethodName
from .predicates.is_in import (
    is_in, IsIn
)
from .predicates.multi_label import (
    contains_all, ContainsAll, contains_any, ContainsAny,
)
from .predicates.categorical import (
    duplicated, Duplicated,
)
from .predicates.temporal import (
    is_month_start, IsMonthStart,
    is_month_end, IsMonthEnd,
    is_quarter_start, IsQuarterStart,
    is_quarter_end, IsQuarterEnd,
    is_year_start, IsYearStart,
    is_year_end, IsYearEnd,
    is_leap_year, IsLeapYear
)
from .ast_temporal import (
    TemporalValue,
    DateTimeValue,
    DateValue,
    TimeValue,
    temporal_value_from_json
)
from .predicates.comparison import (
    gt, GT,
    lt, LT,
    ge, GE,
    le, LE,
    eq, EQ,
    ne, NE,
    between, Between,
    isna, IsNA,
    notna, NotNA
)
from .predicates.str import (
    contains, Contains,
    startswith, Startswith,
    endswith, Endswith,
    match, Match,
    fullmatch, Fullmatch,
    isnumeric, IsNumeric,
    isalpha, IsAlpha,
    isdigit, IsDigit,
    islower, IsLower,
    isupper, IsUpper,
    isspace, IsSpace,
    isalnum, IsAlnum,
    isdecimal, IsDecimal,
    istitle, IsTitle,
    isnull, IsNull,
    notnull, NotNull,
)
from .gfql.same_path_types import col, compare
from .gfql.query_types import GFQLQuery
from .typing import ArrayLike, ArrayNamespace, DataFrameT

__all__ = [
    # Core classes
    'ComputeMixin', 'Chain',
    # AST nodes
    'n', 'e', 'e_forward', 'e_reverse', 'e_undirected',
    'let', 'remote', 'ref', 'call',
    'rows', 'select', 'with_', 'return_', 'where_rows', 'order_by', 'skip', 'limit', 'distinct', 'unwind', 'group_by',
    # Call types
    'CallMethodName',
    # Predicates
    'is_in', 'IsIn',
    'contains_all', 'ContainsAll', 'contains_any', 'ContainsAny',
    'duplicated', 'Duplicated',
    'is_month_start', 'IsMonthStart',
    'is_month_end', 'IsMonthEnd',
    'is_quarter_start', 'IsQuarterStart',
    'is_quarter_end', 'IsQuarterEnd',
    'is_year_start', 'IsYearStart',
    'is_year_end', 'IsYearEnd',
    'is_leap_year', 'IsLeapYear',
    # Temporal
    'TemporalValue', 'DateTimeValue', 'DateValue', 'TimeValue',
    'temporal_value_from_json',
    # Comparison predicates
    'gt', 'GT', 'lt', 'LT', 'ge', 'GE', 'le', 'LE',
    'eq', 'EQ', 'ne', 'NE', 'between', 'Between',
    'isna', 'IsNA', 'notna', 'NotNA',
    # String predicates
    'contains', 'Contains', 'startswith', 'Startswith',
    'endswith', 'Endswith', 'match', 'Match',
    'fullmatch', 'Fullmatch',
    'isnumeric', 'IsNumeric', 'isalpha', 'IsAlpha',
    'isdigit', 'IsDigit', 'islower', 'IsLower',
    'isupper', 'IsUpper', 'isspace', 'IsSpace',
    'isalnum', 'IsAlnum', 'isdecimal', 'IsDecimal',
    'istitle', 'IsTitle', 'isnull', 'IsNull',
    'notnull', 'NotNull',
    # WHERE helpers
    'col', 'compare',
    # Types
    'ArrayLike', 'ArrayNamespace', 'DataFrameT', 'GFQLQuery'
]
