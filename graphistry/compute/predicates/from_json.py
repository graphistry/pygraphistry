from typing import Dict, List, Type

from graphistry.compute.predicates.ASTPredicate import ASTPredicate
from graphistry.compute.predicates.categorical import Duplicated
from graphistry.compute.predicates.is_in import IsIn
from graphistry.compute.predicates.multi_label import ContainsAll, ContainsAny
from graphistry.compute.predicates.logical import AllOf
# Register the comparison.py versions (numeric + temporal + string), NOT numeric.py's numeric-only
# classes: they share __name__ ("EQ", "GT", ...) so the from_json type registry would otherwise
# downgrade a live comparison predicate to numeric-only on a JSON round-trip — raising "val must be
# numeric" for a string/temporal equality or temporal comparison built by Cypher lowering / the
# public predicate API (both of which use comparison.py). See from_json round-trip regression tests.
from graphistry.compute.predicates.comparison import GT, LT, GE, LE, EQ, NE, Between, IsNA, NotNA
from graphistry.compute.predicates.str import (
    Contains, Startswith, Endswith, Match, Fullmatch, IsNumeric, IsAlpha, IsDecimal, IsDigit, IsLower, IsUpper,
    IsSpace, IsAlnum, IsTitle, IsNull, NotNull, NeverMatch, AlwaysNull
)
from graphistry.compute.predicates.temporal import (
    IsMonthStart, IsMonthEnd, IsQuarterStart, IsQuarterEnd,
    IsYearStart, IsYearEnd, IsLeapYear
)
from graphistry.utils.json import JSONVal


predicates : List[Type[ASTPredicate]] = [
    Duplicated,
    IsIn,
    ContainsAll, ContainsAny,
    AllOf,
    GT, LT, GE, LE, EQ, NE, Between, IsNA, NotNA,
    Contains, Startswith, Endswith, Match, Fullmatch, IsNumeric, IsAlpha, IsDecimal, IsDigit, IsLower, IsUpper,
    IsSpace, IsAlnum, IsTitle, IsNull, NotNull, NeverMatch, AlwaysNull,
    IsMonthStart, IsMonthEnd, IsQuarterStart, IsQuarterEnd,
    IsYearStart, IsYearEnd, IsLeapYear
]

type_to_predicate: Dict[str, Type[ASTPredicate]] = {
    cls.__name__: cls
    for cls in predicates
}

def from_json(d: Dict[str, JSONVal]) -> ASTPredicate:
    assert isinstance(d, dict)
    assert 'type' in d
    assert d['type'] in type_to_predicate
    assert isinstance(d['type'], str)
    if 'epoch_ms' in d:
        # Reject the removed flag instead of an opaque constructor TypeError.
        from graphistry.compute.exceptions import ErrorCode, GFQLTypeError
        raise GFQLTypeError(
            ErrorCode.E201,
            "'epoch_ms' is not a supported predicate field",
            field='epoch_ms',
            value=str(d['epoch_ms']),
            suggestion='Explicit epoch instants use a typed datetime value: '
                       '{"type": "datetime", "value": <count>, "unit": "s"|"ms"}; '
                       'numeric-vs-datetime comparison is rejected without one',
        )
    pred = type_to_predicate[d['type']]
    out = pred.from_json(d)
    assert isinstance(out, ASTPredicate)
    out.validate()
    return out
