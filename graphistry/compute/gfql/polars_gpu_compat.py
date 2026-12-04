"""Version-gated workarounds for measured cuDF-Polars GPU limitations.

This module is kept separate while the cuDF compatibility selectors are under review.
Fold these selectors into ``cudf_compat`` after that change lands.
"""
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version

from packaging.version import Version
from graphistry.compute.gfql.cache_registry import register_process_singleton


GPU_COLLECT_ALL_UNSUPPORTED_FROM = Version("26.10.0")


def cudf_polars_supports_gpu_collect_all(version_string: str) -> bool:
    """Return whether cuDF-Polars supports GPU ``collect_all`` at this version.

    Measured with RAPIDS 25.12.0 / Polars 1.34.0 and 26.02.1 / Polars 1.35.2
    (supported), and RAPIDS 26.10.2 / Polars 1.44.2 (unsupported).
    """
    return Version(version_string) < GPU_COLLECT_ALL_UNSUPPORTED_FROM


@lru_cache(maxsize=1)
def requires_sequential_gpu_collect_all() -> bool:
    """Select individual GPU collects for cuDF-Polars 26.10+, which rejects collect_all."""
    try:
        installed_version = version("cudf-polars")
    except PackageNotFoundError:
        # Preserve Polars' normal missing-GPU-engine error when the optional package is absent.
        return False
    return not cudf_polars_supports_gpu_collect_all(installed_version)


register_process_singleton(
    requires_sequential_gpu_collect_all,
    "the installed cuDF-Polars version stays fixed for the lifetime of this process",
)
