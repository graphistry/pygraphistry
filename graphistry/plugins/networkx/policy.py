from __future__ import annotations

from typing import Literal, Optional, Sequence

from packaging.specifiers import SpecifierSet
from packaging.version import InvalidVersion, Version

from graphistry.Plottable import Plottable


NETWORKX_VERSION_SPEC = ">=2.5,<4"
SCIPY_VERSION_SPEC = ">=1.5,<2"

NETWORKX_EXTRA_REQUIREMENTS = (f"networkx{NETWORKX_VERSION_SPEC}",)
NETWORKX_SCIPY_EXTRA_REQUIREMENTS = (
    f"networkx{NETWORKX_VERSION_SPEC}",
    f"scipy{SCIPY_VERSION_SPEC}",
)


def _version_satisfies(version: str, spec: str) -> bool:
    try:
        parsed = Version(version)
    except InvalidVersion:
        return False
    return parsed in SpecifierSet(spec)


def structural_output_error(graph: Plottable, kind: Literal["node", "edge"], value_columns: Sequence[str]) -> Optional[str]:
    """Explain which output column would overwrite a column the graph is bound to, if any."""
    bindings = (
        {"node ID": graph._node}
        if kind == "node"
        else {"edge source": graph._source, "edge destination": graph._destination, "edge ID": graph._edge}
    )
    for role, column in bindings.items():
        if column in value_columns:
            return f"output column {column!r} would overwrite the bound {role} column; choose another out_col"
    return None


def networkx_version_error(version: Optional[str]) -> Optional[str]:
    installed = version or "unknown"
    if _version_satisfies(installed, NETWORKX_VERSION_SPEC):
        return None
    return f"NetworkX version {installed} is unsupported; install networkx{NETWORKX_VERSION_SPEC}."


def scipy_version_error(version: Optional[str]) -> Optional[str]:
    installed = version or "unknown"
    if _version_satisfies(installed, SCIPY_VERSION_SPEC):
        return None
    return f"SciPy version {installed} is unsupported for NetworkX-backed calls; install scipy{SCIPY_VERSION_SPEC}."
