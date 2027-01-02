"""Import and query probe for one dependency profile. Runs in CPython and in Pyodide.

CPython: python probe.py pandas|polars|compile
"""
import importlib.util
import json
import sys
import traceback

TWO_HOP = "MATCH (a {id: 'Ada'})-[]->(b)-[]->(c) RETURN c.id AS friend"
NEEDS_IGRAPH = "CALL graphistry.igraph.pagerank()"
NODES = {"id": ["Ada", "Ben", "Cam", "Dee"]}
EDGES = {"src": ["Ada", "Ada", "Ben"], "dst": ["Ben", "Cam", "Dee"]}


class MissingImports:
    """Last on sys.meta_path, so it only sees modules that nothing else could find."""

    def __init__(self):
        self.names = set()

    def find_spec(self, name, path=None, target=None):
        if "." not in name and name not in sys.stdlib_module_names:
            self.names.add(name)
        return None


def installed(names):
    return {name: importlib.util.find_spec(name) is not None for name in names}


def source_line(error):
    """The deepest GFQL or Graphistry line on the way to the failure."""
    lines = []
    for frame in traceback.extract_tb(error.__traceback__):
        path = frame.filename.replace("\\", "/")
        for package in ("graphistry", "gfql"):
            if f"/{package}/" in path:
                lines.append(f"{package}/{path.rsplit(f'/{package}/', 1)[1]}:{frame.lineno}")
    return lines[-1] if lines else None


def describe(error):
    root, seen = error, set()
    while not isinstance(root, ImportError) and id(root) not in seen:
        seen.add(id(root))
        cause = root.__cause__ or root.__context__
        if cause is None:
            break
        root = cause
    return {
        "type": type(root).__name__,
        "missing": root.name if isinstance(root, ImportError) else None,
        "at": source_line(root),
        "message": str(root).splitlines()[0][:200] if str(root) else "",
    }


def run_compile(result):
    result["stage"] = "import"
    from graphistry.compute.exceptions import GFQLSyntaxError
    from graphistry.compute.gfql.cypher import cypher_to_gfql

    result["stage"] = "query"
    result["rows"] = [type(op).__name__ for op in cypher_to_gfql(TWO_HOP).chain]
    result["stage"] = "control"
    try:
        cypher_to_gfql("MATCH (")
        result["control"] = {"feature": "invalid Cypher is rejected", "ok": False}
    except GFQLSyntaxError as error:
        result["control"] = {"feature": "invalid Cypher is rejected", "ok": True, "raised": type(error).__name__}


def run_query(result, library):
    result["stage"] = "import"
    import gfql
    from graphistry.compute.exceptions import GFQLValidationError

    if library == "polars":
        import polars as frames
    else:
        import pandas as frames

    result["stage"] = "graph"
    graph = gfql.Graph(nodes=frames.DataFrame(NODES), edges=frames.DataFrame(EDGES),
                       node="id", source="src", destination="dst")
    engine = {"engine": "polars"} if library == "polars" else {}

    result["stage"] = "query"
    nodes = graph.gfql(TWO_HOP, **engine).nodes
    if not isinstance(nodes, frames.DataFrame):
        raise TypeError(f"{library} input returned {type(nodes).__module__}")
    result["rows"] = nodes.to_dicts() if library == "polars" else nodes.to_dict(orient="records")

    result["stage"] = "control"
    try:
        graph.gfql(NEEDS_IGRAPH, **engine)
        result["control"] = {"feature": "igraph is reported missing", "ok": False}
    except GFQLValidationError as error:
        result["control"] = {"feature": "igraph is reported missing",
                             "ok": isinstance(error.__cause__, ImportError), "raised": type(error).__name__}


def probe(kind):
    result = {"kind": kind, "ok": False, "stage": "start"}
    before = {name.split(".")[0] for name in sys.modules}
    missing = MissingImports()
    sys.meta_path.append(missing)
    try:
        if kind == "compile":
            run_compile(result)
        else:
            run_query(result, kind)
        result["ok"] = True
        result["stage"] = "done"
    except Exception as error:  # the probe records whatever a profile cannot do
        result["error"] = describe(error)
    finally:
        sys.meta_path.remove(missing)
        tops = {name.split(".")[0] for name in sys.modules} - before - set(sys.stdlib_module_names)
        result["imported"] = sorted(name for name in tops if not name.startswith("_"))
        result["tried_missing"] = sorted(name for name in missing.names if not name.startswith("_"))
    return json.dumps(result)


if __name__ == "__main__" and len(sys.argv) > 1:
    sys.stdout.write(probe(sys.argv[1]) + "\n")
