"""Frame probes that are safe on a Polars ``LazyFrame``; eager frames keep their own calls."""
from typing import TYPE_CHECKING, List, Optional, Union

from graphistry.Engine import ensure_eager_df as ensure_eager, is_polars_df

if TYPE_CHECKING:
    import polars as pl
    from typing_extensions import TypeIs

    from graphistry.Plottable import Plottable
    from graphistry.compute.typing import DataFrameT

    AnyFrame = Union[DataFrameT, pl.LazyFrame]

__all__ = [
    "check_size_limits", "collect_columns", "ensure_eager", "frame_columns", "frame_row_count", "is_lazy",
    "with_eager_frames",
]


def is_lazy(frame: object) -> "TypeIs[pl.LazyFrame]":
    """True for a ``pl.LazyFrame``; does not import Polars for other frames."""
    if not is_polars_df(frame):
        return False
    import polars as pl
    return isinstance(frame, pl.LazyFrame)


def frame_columns(frame: "AnyFrame") -> List[str]:
    """Column names; a LazyFrame reads its schema and no data."""
    if is_lazy(frame):
        return list(frame.collect_schema().names())
    return list(frame.columns)


def frame_row_count(frame: "AnyFrame") -> int:
    """``len(frame)``; a LazyFrame runs a count-only query."""
    if is_lazy(frame):
        import polars as pl
        return int(frame.select(pl.len()).collect().item())
    return len(frame)


def collect_columns(frame: "pl.LazyFrame", columns: List[str]) -> "DataFrameT":
    """Collect only ``columns``; repeated names are read once."""
    from graphistry.compute.gfql.lazy import _collect_default
    selected = frame.select(list(dict.fromkeys(columns)))
    return _collect_default(selected, "columns")  # type: ignore[return-value, unused-ignore]


def with_eager_frames(g: "Plottable") -> "Plottable":
    """``g`` with lazy node and edge frames collected; ``g`` itself when both are eager."""
    if not is_lazy(g._nodes) and not is_lazy(g._edges):
        return g
    out = g.bind()
    out._nodes = ensure_eager(g._nodes)
    out._edges = ensure_eager(g._edges)
    return out


def check_size_limits(g: "Plottable", max_nodes: Optional[int], max_edges: Optional[int]) -> None:
    """Raise ``ValueError`` when a bound frame has more rows than its limit; unbound frames pass."""
    for kind, frame, limit in (("nodes", g._nodes, max_nodes), ("edges", g._edges, max_edges)):
        if limit is None or frame is None:
            continue
        count = frame_row_count(frame)
        if count > limit:
            raise ValueError(f"Graph has {count} {kind}; exceeds max_{kind}={limit}")
