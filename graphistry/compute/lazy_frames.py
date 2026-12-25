"""Probes that tolerate Polars LazyFrames without importing Polars."""
from typing import Any, List


def is_lazy_frame(df: Any) -> bool:
    return type(df).__name__ == 'LazyFrame' and type(df).__module__.startswith('polars')


def frame_columns(df: Any) -> List[str]:
    if is_lazy_frame(df):
        return list(df.collect_schema().names())
    return list(df.columns)


def frame_row_count(df: Any) -> int:
    if is_lazy_frame(df):
        return int(df.select(__import__('polars').len()).collect().item())
    return len(df)


def with_eager_frame(df: Any) -> Any:
    """Collect a Polars LazyFrame; return other frames unchanged."""
    return df.collect() if is_lazy_frame(df) else df
