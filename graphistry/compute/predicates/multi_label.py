"""Multi-label node-matching predicates for GFQL (#696).

``is_in`` matches a node when a column equals ANY of several values (OR logic).
These predicates add the complementary AND logic and array/column-friendly
variants requested in #696:

- ``contains_all(values)``  -> the cell's labels contain ALL ``values`` (AND)
- ``contains_any(values)``  -> the cell's labels contain ANY ``values`` (OR alias
  of ``is_in`` that is clearer for array/list columns)

A cell is interpreted as a collection of labels:

- list / tuple / set / frozenset / numpy.ndarray -> its elements
- a string -> split on ``sep`` (default: any run of ``,`` ``;`` ``|`` or
  whitespace), so ``"Person,Employee"`` and ``"Person Employee"`` both yield
  ``["Person", "Employee"]``
- ``None`` / ``NaN`` / any other scalar -> a single label (matched by equality)

The predicates are vectorized over pandas / cuDF Series via ``__call__`` and
lower to native polars list expressions when the column is a ``pl.List``.
"""

from typing import Any, List, Optional, Sequence

import numpy as np
import pandas as pd

from .ASTPredicate import ASTPredicate
from graphistry.compute.typing import SeriesT

_DEFAULT_SEP = r"[,;|\s]+"


def _cell_labels(cell: Any, sep: Optional[str]) -> Optional[List[Any]]:
    """Return the list of labels a cell represents, or None for a null cell."""
    if cell is None:
        return None
    if isinstance(cell, float) and np.isnan(cell):
        return None
    # pandas / numpy missing scalars
    try:
        if cell is pd.NA or cell is pd.NaT:
            return None
    except Exception:  # pragma: no cover - defensive
        pass

    if isinstance(cell, (list, tuple, set, frozenset, np.ndarray)):
        return list(cell)

    if isinstance(cell, str):
        import re

        parts = [p for p in re.split(sep if sep is not None else _DEFAULT_SEP, cell) if p != ""]
        return parts

    # scalar (numeric / bool / other) -> single label
    return [cell]


class _MultiLabelPredicate(ASTPredicate):
    """Shared base for the multi-label membership predicates."""

    def __init__(self, values: Sequence[Any], sep: Optional[str] = None) -> None:
        self.values = list(values)
        self.sep = sep

    def _match_cell(self, cell: Any) -> bool:
        labels = _cell_labels(cell, self.sep)
        if labels is None:
            return False
        label_set = set(labels)
        return self._match_labels(label_set)

    def _match_labels(self, label_set: "set[Any]") -> bool:  # pragma: no cover - overridden
        raise NotImplementedError()

    def __call__(self, s: SeriesT) -> SeriesT:
        result = s.apply(self._match_cell)
        return result.astype(bool)

    def _validate_fields(self) -> None:
        from graphistry.compute.exceptions import ErrorCode, GFQLTypeError

        if not isinstance(self.values, list):
            raise GFQLTypeError(
                ErrorCode.E201,
                "values must be a list",
                field="values",
                value=type(self.values).__name__,
            )
        if len(self.values) == 0:
            raise GFQLTypeError(
                ErrorCode.E201,
                "values must be a non-empty list",
                field="values",
                value="[]",
            )
        for v in self.values:
            if isinstance(v, (list, tuple, set, frozenset, dict, np.ndarray)):
                raise GFQLTypeError(
                    ErrorCode.E201,
                    "values must be scalars (str/number/bool), not containers",
                    field="values",
                    value=type(v).__name__,
                )
        if self.sep is not None and not isinstance(self.sep, str):
            raise GFQLTypeError(
                ErrorCode.E201,
                "sep must be a string or None",
                field="sep",
                value=type(self.sep).__name__,
            )


class ContainsAll(_MultiLabelPredicate):
    """Match rows whose cell contains ALL of ``values`` (AND logic)."""

    def _match_labels(self, label_set: "set[Any]") -> bool:
        return all(v in label_set for v in self.values)


class ContainsAny(_MultiLabelPredicate):
    """Match rows whose cell contains ANY of ``values`` (OR logic)."""

    def _match_labels(self, label_set: "set[Any]") -> bool:
        return any(v in label_set for v in self.values)


def contains_all(values: Sequence[Any], sep: Optional[str] = None) -> ContainsAll:
    """Match nodes whose label cell contains all of ``values`` (AND)."""
    return ContainsAll(values, sep)


def contains_any(values: Sequence[Any], sep: Optional[str] = None) -> ContainsAny:
    """Match nodes whose label cell contains any of ``values`` (OR)."""
    return ContainsAny(values, sep)