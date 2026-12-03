"""Small, cached cuDF-version gates for APIs that changed across supported releases."""
from functools import lru_cache
from typing import Tuple

from graphistry.compute.gfql.cache_registry import register_process_singleton


@lru_cache(maxsize=1)
def cudf_version() -> Tuple[int, int]:
    """Return the installed cuDF major/minor version, parsed once on first GPU use."""
    import cudf

    parts = cudf.__version__.split(".")
    return int(parts[0]), int(parts[1])


def uses_legacy_cudf_apis() -> bool:
    """Whether cuDF predates the APIs used by the current fast paths."""
    return cudf_version() < (26, 0)


register_process_singleton(
    cudf_version,
    "Installed cuDF version is fixed for this Python process and does not need clearing.",
)
