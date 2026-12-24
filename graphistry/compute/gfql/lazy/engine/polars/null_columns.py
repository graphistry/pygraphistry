"""polars-gpu: carry all-null ``Null``-dtype columns, which cudf-polars cannot scan.

At the engine boundary each such column is typed: a ``label__*`` flag as Boolean, any other as an integer dtype the
graph does not otherwise use, so that result columns derived from it can be told apart and given ``Null`` back.
"""
from typing import Dict, FrozenSet, List, NamedTuple, Optional, Set, Type, Union

import polars as pl

from graphistry.Plottable import Plottable

_STAND_IN_DTYPES = (pl.Int8, pl.Int16, pl.UInt16, pl.UInt8)
_LABEL_PREFIX = "label__"


class TypedNullColumns(NamedTuple):
    """What ``type_null_columns`` changed, and what is needed to change the result back."""

    graph: Plottable
    stand_in: "Type[pl.DataType]"
    flags: FrozenSet[str]

    def restore(self, result: Plottable) -> Plottable:
        """Give all-null result columns that came from a typed column their ``Null`` dtype back."""

        def restored(frame: pl.DataFrame) -> pl.DataFrame:
            return frame.with_columns(
                pl.lit(None, dtype=pl.Null).alias(column)
                for column, dtype in frame.schema.items()
                if (dtype == self.stand_in or (dtype == pl.Boolean and column.rsplit(".", 1)[-1] in self.flags))
                and frame.get_column(column).null_count() == frame.height
            )

        out = result
        if isinstance(out._nodes, pl.DataFrame):
            out = out.nodes(restored(out._nodes))
        if isinstance(out._edges, pl.DataFrame):
            out = out.edges(restored(out._edges))
        return out


def type_null_columns(g: Plottable) -> Optional[TypedNullColumns]:
    """``g`` with its ``Null`` node and edge columns typed; None when there is nothing to type.

    Reads schemas only. Frames that are not Polars are left to the engine's own conversion.
    """
    frames: List[Union[pl.DataFrame, pl.LazyFrame, None]] = [
        df if isinstance(df, (pl.DataFrame, pl.LazyFrame)) else None for df in (g._nodes, g._edges)]
    schemas: List[Dict[str, "pl.DataType"]] = [
        {} if frame is None else dict(frame.collect_schema()) for frame in frames]
    used = {dtype for schema in schemas for dtype in schema.values()}
    stand_in = next((dtype for dtype in _STAND_IN_DTYPES if dtype not in used), None)
    nulls = [[name for name, dtype in schema.items() if dtype == pl.Null] for schema in schemas]
    if stand_in is None or not any(nulls):
        return None
    out = g
    flags: Set[str] = set()
    for index, (frame, names) in enumerate(zip(frames, nulls)):
        if frame is None or not names:
            continue
        flags.update(name for name in names if name.startswith(_LABEL_PREFIX))
        dtypes = {name: pl.Boolean if name.startswith(_LABEL_PREFIX) else stand_in for name in names}
        typed: Union[pl.DataFrame, pl.LazyFrame]
        if isinstance(frame, pl.LazyFrame) and len(names) < len(schemas[index]):
            # drop, not cast, so the scan never reads them; an all-Null frame keeps the cast so its height survives
            typed = frame.drop(names).with_columns(
                pl.lit(None, dtype=dtype).alias(name) for name, dtype in dtypes.items()).select(list(schemas[index]))
        else:
            typed = frame.with_columns(pl.col(name).cast(dtype) for name, dtype in dtypes.items())
        out = out.nodes(typed) if index == 0 else out.edges(typed)
    return TypedNullColumns(out, stand_in, frozenset(flags))
