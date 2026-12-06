"""Read-only discovery for the optional graph algorithm backends."""

from __future__ import annotations

from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from typing import Dict, List, Optional


_BACKENDS = (
    ("cugraph", "cugraph", ("cugraph",)),
    ("graphblas", "graphblas", ("python-graphblas",)),
    ("scipy", "scipy", ("scipy",)),
    ("networkit", "networkit", ("networkit",)),
    ("igraph", "igraph", ("igraph", "python-igraph")),
)


def available_backends(include_details: bool = False) -> List[Dict[str, object]]:
    """Return deterministic optional backend status records.

    Import checks do not construct backend graphs or initialize CUDA. ``include_details``
    is intended for local diagnostics only; remote GFQL exposes the default result.
    """
    results: List[Dict[str, object]] = []
    for backend, module_name, distributions in _BACKENDS:
        try:
            import_module(module_name)
        except Exception as exc:
            result: Dict[str, object] = {"backend": backend, "status": "unavailable"}
            if include_details:
                result["reason"] = f"{type(exc).__name__}: {exc}"
            results.append(result)
            continue

        result: Dict[str, object] = {"backend": backend, "status": "available"}
        if include_details:
            installed_version: Optional[str] = None
            for distribution in distributions:
                try:
                    installed_version = version(distribution)
                    break
                except PackageNotFoundError:
                    continue
            result["version"] = installed_version
        results.append(result)
    return results
