"""Version gates for Polars behavior used by GFQL.

Keep compatibility decisions here so version-sensitive call sites cannot drift.
Each predicate accepts a version string for focused boundary tests; installed
version predicates are cached for the life of the Python process.
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import TYPE_CHECKING

from packaging.version import InvalidVersion, Version
from graphistry.compute.gfql.cache_registry import register_process_singleton

if TYPE_CHECKING:
    import polars as pl


_REGEX_SPECIAL_COLUMN = re.compile(r"[\\.^$|?*+()\[\]{}]")


def literal_polars_column(column: str) -> "pl.Expr":
    """Select one exact Polars column across releases with regex-based selectors."""
    import polars as pl

    if _REGEX_SPECIAL_COLUMN.search(column):
        return pl.col(f"^{re.escape(column)}$")
    import polars.selectors as cs

    return cs.by_name(column, require_all=True)


def categorical_approx_n_unique_supported(version: str) -> bool:
    """Direct Categorical sketches work at 1.35.2+; older versions use physical codes."""
    try:
        return Version(version) >= Version("1.35.2")
    except InvalidVersion:
        return False


def enum_absent_equality_supported(version: str) -> bool:
    """Normalize absent Enum equality below 1.32.0; direct typed equality is safe at 1.32+."""
    try:
        return Version(version) >= Version("1.32.0")
    except InvalidVersion:
        return False


def named_collect_engines_supported(version: str) -> bool:
    """``collect(engine="streaming")`` and the other engine names shipped in 1.25.0."""
    try:
        return Version(version) >= Version("1.25.0")
    except InvalidVersion:
        return False


def round_mode_supported(version: str) -> bool:
    """``Expr.round(mode=...)`` shipped in 1.29.0."""
    try:
        return Version(version) >= Version("1.29.0")
    except InvalidVersion:
        return False


def literal_replace_many_broadcasts(version: str) -> bool:
    """``pl.lit(...).str.replace_many(...)`` broadcasts like other scalars at 1.29.0+."""
    try:
        return Version(version) >= Version("1.29.0")
    except InvalidVersion:
        return False


def temporal_days_in_month_supported(version: str) -> bool:
    """Use month_end().dt.day() below 1.33.0 and days_in_month() at 1.33+."""
    try:
        return Version(version) >= Version("1.33.0")
    except InvalidVersion:
        return False


def polars_132_distinct_aggregation(version: str) -> bool:
    """The grouped count-distinct workaround applies only to Polars >=1.32,<1.33."""
    try:
        parsed = Version(version)
    except InvalidVersion:
        return False
    return Version("1.32.0") <= parsed < Version("1.33.0")


@lru_cache(maxsize=1)
def installed_polars_version() -> str:
    """Return the installed Polars version once per process."""
    import polars as pl

    return pl.__version__


@lru_cache(maxsize=1)
def named_collect_engines_supported_here() -> bool:
    return named_collect_engines_supported(installed_polars_version())


@lru_cache(maxsize=1)
def round_mode_supported_here() -> bool:
    return round_mode_supported(installed_polars_version())


@lru_cache(maxsize=1)
def literal_replace_many_broadcasts_here() -> bool:
    return literal_replace_many_broadcasts(installed_polars_version())


@lru_cache(maxsize=1)
def categorical_approx_n_unique_supported_here() -> bool:
    return categorical_approx_n_unique_supported(installed_polars_version())


@lru_cache(maxsize=1)
def enum_absent_equality_supported_here() -> bool:
    return enum_absent_equality_supported(installed_polars_version())


@lru_cache(maxsize=1)
def temporal_days_in_month_supported_here() -> bool:
    return temporal_days_in_month_supported(installed_polars_version())


@lru_cache(maxsize=1)
def polars_132_distinct_aggregation_here() -> bool:
    return polars_132_distinct_aggregation(installed_polars_version())


register_process_singleton(
    installed_polars_version,
    "The installed Polars runtime version is fixed for this Python process; resolving it once remains correct.",
)
register_process_singleton(
    categorical_approx_n_unique_supported_here,
    "The installed Polars release is fixed for this process; the categorical compatibility gate is environment-only.",
)
register_process_singleton(
    enum_absent_equality_supported_here,
    "The installed Polars release is fixed for this process; the Enum equality compatibility gate is environment-only.",
)
register_process_singleton(
    temporal_days_in_month_supported_here,
    "The installed Polars release is fixed for this process; the temporal compatibility gate is environment-only.",
)
register_process_singleton(
    polars_132_distinct_aggregation_here,
    "The installed Polars release is fixed for this process; the grouped distinct compatibility gate is environment-only.",
)
register_process_singleton(
    named_collect_engines_supported_here,
    "The installed Polars release is fixed for this process; the collect-engine gate is environment-only.",
)
register_process_singleton(
    round_mode_supported_here,
    "The installed Polars release is fixed for this process; the rounding gate is environment-only.",
)
register_process_singleton(
    literal_replace_many_broadcasts_here,
    "The installed Polars release is fixed for this process; the literal replace_many gate is environment-only.",
)
