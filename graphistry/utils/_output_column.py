"""Shared defaults for graph algorithm output columns."""

from typing import Optional


def resolve_output_column(out_col: Optional[str], algorithm: str) -> str:
    """Resolve an omitted output column while preserving explicit names."""
    if out_col is None:
        return algorithm
    return out_col
