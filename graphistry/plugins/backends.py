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


# libraries a backend cannot work without, imported after its own module
_REQUIRED_LIBRARIES = {"graphblas": ("suitesparse_graphblas",)}


def available_backends(include_details: bool = False) -> List[Dict[str, object]]:
    """Return deterministic optional backend status records.

    Import checks do not construct backend graphs or initialize CUDA. ``include_details``
    is intended for local diagnostics only; remote GFQL exposes the default result.
    """
    results: List[Dict[str, object]] = []
    for backend, module_name, distributions in _BACKENDS:
        try:
            for required in (module_name, *_REQUIRED_LIBRARIES.get(backend, ())):
                import_module(required)
        except Exception as exc:
            unavailable_result: Dict[str, object] = {"backend": backend, "status": "unavailable"}
            if include_details:
                unavailable_result["reason"] = f"{type(exc).__name__}: {exc}"
            results.append(unavailable_result)
            continue

        installed_version: Optional[str] = None
        for distribution in distributions:
            try:
                installed_version = version(distribution)
                break
            except PackageNotFoundError:
                continue
        if installed_version is None:
            unavailable_result = {"backend": backend, "status": "unavailable"}
            if include_details:
                unavailable_result["reason"] = (
                    f"no installed distribution found for {', '.join(distributions)}"
                )
            results.append(unavailable_result)
            continue

        available_result: Dict[str, object] = {"backend": backend, "status": "available"}
        if include_details:
            available_result["version"] = installed_version
        results.append(available_result)
    return results
