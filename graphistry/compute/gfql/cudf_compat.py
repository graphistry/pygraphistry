"""Small, cached cuDF-version gates for capabilities that vary by release."""
from functools import lru_cache
from typing import Tuple

from graphistry.compute.gfql.cache_registry import register_process_singleton


@lru_cache(maxsize=1)
def cudf_version() -> Tuple[int, int]:
    """Return the installed cuDF major/minor version, parsed once on first GPU use."""
    import cudf

    parts = cudf.__version__.split(".")
    return int(parts[0]), int(parts[1])


@lru_cache(maxsize=1)
def uses_cudf_native_cross_join() -> bool:
    """Use the native cuDF cross join from 25.12, its first supported release.

    The 25.02 lane lacks ``merge(how="cross")`` and uses the positional product
    fallback in GFQL. This gate is based on measured 25.02/25.12/26.02/26.10 images.
    """
    return cudf_version() >= (25, 12)


@lru_cache(maxsize=1)
def uses_cudf_nullable_integer_isin_workaround() -> bool:
    """Whether cuDF's nullable integer ``Series.isin`` needs a null-free RHS."""
    return cudf_version() >= (26, 10)


def uses_legacy_cudf_datetime_apis() -> bool:
    """Select pre-26 datetime search paths, measured on 25.02/25.10/25.12.

    cuDF 25.02 needs the compatibility route for aware numeric search terms, and the
    develop text-search route fails on 25.10. Measurements cover the warm datetime
    search path on 25.10 and 25.12. Versions 25.04–25.08 are unmeasured and remain on
    the compatibility route until measured.
    """
    return cudf_version() < (26, 0)


def uses_legacy_cudf_nested_literal_broadcast() -> bool:
    """Select typed nested-literal broadcast where the develop path is unsupported.

    The untyped develop query aborts with Invalid type_id on cuDF 25.02, but succeeds
    on 25.10 and 25.12. 25.04–25.08 are unmeasured and remain on the typed route.
    """
    return cudf_version() < (25, 10)


def uses_legacy_cudf_single_match_mask_selection() -> bool:
    """Select bracket indexing for single-match boolean masks on older cuDF.

    On 25.02, ``edges.loc[mask, column]`` returns a one-column DataFrame when the mask
    selects one row, which breaks the downstream Series ``isin`` call. Both forms
    return a Series on 25.10 and 25.12. 25.04–25.08 are unmeasured and remain on the
    bracket-indexing route.
    """
    return cudf_version() < (25, 10)


register_process_singleton(
    cudf_version,
    "Installed cuDF version is fixed for this Python process and does not need clearing.",
)
register_process_singleton(
    uses_cudf_nullable_integer_isin_workaround,
    "Installed cuDF version is fixed for this Python process and does not need clearing.",
)
register_process_singleton(
    uses_cudf_native_cross_join,
    "Installed cuDF version is fixed for this Python process and does not need clearing.",
)
