#!/usr/bin/env python3
"""Execute CPU backend docs examples on a host with the requested extras installed.

Python and local-Cypher blocks run in source order, sharing a namespace per
page. Console/bash blocks are checked as install instructions and never run.
The runner validates the documented result columns, dtypes, and frame families
for the named examples, in addition to failing on any exception.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import re
import shlex
import sys
from dataclasses import dataclass
from pathlib import Path
from textwrap import dedent


PAGES = {
    "igraph": "docs/source/api/plugins/compute/igraph.rst",
    "scipy": "docs/source/api/plugins/compute/scipy.rst",
    "graphblas": "docs/source/api/plugins/compute/graphblas.rst",
    "networkit": "docs/source/api/plugins/compute/networkit.rst",
    "cugraph": "docs/source/api/plugins/compute/cugraph.rst",
    "dispatch": "docs/source/api/plugins/compute/dispatch.rst",
    "guide": "docs/source/api/plugins/compute/cpu_backends.rst",
}
REQUIRES = {
    "igraph": ("igraph",),
    "scipy": ("scipy",),
    "graphblas": ("graphblas",),
    "networkit": ("networkit",),
    "cugraph": ("cudf", "cugraph"),
    "dispatch": ("igraph", "scipy", "graphblas", "networkit", "cudf", "cugraph"),
    "guide": (),
}
CODE_BLOCK = re.compile(r"^([ \t]*)\.\.\s+code-block::\s*([^\s]+)\s*$")


@dataclass(frozen=True)
class Block:
    line: int
    language: str
    source: str


def extract_blocks(path: Path) -> list[Block]:
    lines = path.read_text().splitlines()
    result = []
    index = 0
    while index < len(lines):
        match = CODE_BLOCK.match(lines[index])
        if not match:
            index += 1
            continue
        directive_indent = len(match.group(1))
        body = []
        cursor = index + 1
        while cursor < len(lines) and (
            not lines[cursor].strip() or len(lines[cursor]) - len(lines[cursor].lstrip()) > directive_indent
        ):
            body.append(lines[cursor])
            cursor += 1
        if any(line.strip() for line in body):
            source = dedent("\n".join(body)).strip()
            result.append(Block(index + 1, match.group(2).lower(), source))
        index = cursor
    return result


def audit_local_cypher_docs(repo: Path, parser_repo: Path | None = None) -> int:
    """Parse every documented Graphistry Cypher block as one procedure query."""
    source_root = repo / "docs" / "source"
    sys.path.insert(0, str(parser_repo or repo))
    from graphistry.compute.gfql.cypher import parse_cypher

    checked = 0
    errors = []
    for path in sorted(
        candidate
        for candidate in source_root.rglob("*")
        if candidate.is_file() and candidate.suffix.lower() in {".rst", ".md"}
    ):
        for block in extract_blocks(path):
            if block.language not in {"cypher", "gfql"}:
                continue
            calls = re.findall(r"(?im)^\s*CALL\s+graphistry\.", block.source)
            if not calls:
                continue
            checked += 1
            try:
                parse_cypher(block.source)
            except Exception as exc:
                errors.append(
                    f"{path.relative_to(repo)}:{block.line}: "
                    f"{type(exc).__name__}: {exc}"
                )
                continue
            if len(calls) != 1:
                errors.append(
                    f"{path.relative_to(repo)}:{block.line}: expected one "
                    f"CALL graphistry.* statement, found {len(calls)}"
                )
    print(f"Checked {checked} local Graphistry Cypher documentation block(s)")
    if checked == 0:
        errors.append("no local Graphistry Cypher documentation blocks were found")
    if errors:
        raise SystemExit(
            "Local Graphistry Cypher documentation parse failures:\n"
            + "\n".join(errors)
        )
    print(f"Parsed {checked} local Graphistry Cypher documentation block(s)")
    return checked


def check_imports(page: str) -> None:
    missing = [name for name in REQUIRES[page] if importlib.util.find_spec(name) is None]
    if missing:
        raise RuntimeError(f"{page}: missing optional documentation dependencies: {', '.join(missing)}")


def setup_namespace(repo: Path) -> dict:
    sys.path.insert(0, str(repo))
    import graphistry
    import pandas as pd

    edges = pd.DataFrame({"src": ["a", "b", "a"], "dst": ["b", "c", "c"]})
    return {
        "graphistry": graphistry,
        "pd": pd,
        "g": graphistry.edges(edges, "src", "dst").materialize_nodes(),
    }


def check_node_column(value, column: str, *, dtype, frame_type=None) -> None:
    nodes = value._nodes
    if frame_type is not None and not isinstance(nodes, frame_type):
        raise AssertionError(f"expected node frame {frame_type}, got {type(nodes)}")
    if column not in nodes.columns:
        raise AssertionError(f"missing documented output column {column!r}")
    actual_dtype = nodes.schema[column] if hasattr(nodes, "schema") else nodes[column].dtype
    if actual_dtype != dtype:
        raise AssertionError(f"{column} dtype is {actual_dtype!r}, expected {dtype!r}")
    if column == "pagerank":
        import numpy as np

        values = nodes[column].to_numpy() if hasattr(nodes[column], "to_numpy") else np.asarray(nodes[column])
        if not np.isfinite(values).all() or (values < 0).any():
            raise AssertionError("PageRank values must be finite and non-negative")
        if not np.isclose(values.sum(), 1.0, rtol=1e-6, atol=1e-8):
            raise AssertionError(f"PageRank values should sum to one, got {values.sum()}")


def check_page_outputs(page: str, ns: dict, last_result=None) -> None:
    import numpy as np
    import pandas as pd

    if page in {"scipy", "graphblas", "networkit", "dispatch"}:
        float_dtype = np.dtype("float64")
        for name in ("ranked", "polars_ranked", "ranked_pl", "cpu"):
            value = ns.get(name)
            if value is not None and hasattr(value, "_nodes"):
                if name in {"polars_ranked", "ranked_pl"}:
                    import polars as pl

                    check_node_column(value, "pagerank", dtype=pl.Float64, frame_type=pl.DataFrame)
                else:
                    check_node_column(value, "pagerank", dtype=float_dtype, frame_type=pd.DataFrame)

    if page in {"graphblas", "networkit"}:
        for name in ("triangles", "triangles_pl"):
            value = ns.get(name)
            if value is None:
                continue
            if name.endswith("_pl"):
                import polars as pl

                check_node_column(value, "triangles", dtype=pl.Int64, frame_type=pl.DataFrame)
            else:
                check_node_column(value, "triangles", dtype=np.dtype("int64"), frame_type=pd.DataFrame)
            counts = value._nodes["triangles"].to_numpy()
            if not np.array_equal(counts, np.ones(len(counts), dtype=np.int64)):
                raise AssertionError(f"triangle example expected one triangle per node, got {counts!r}")

    if page == "networkit" and "sampled" in ns:
        check_node_column(ns["sampled"], "betweenness", dtype=np.dtype("float64"), frame_type=pd.DataFrame)

    if page == "dispatch" and "gpu" in ns:
        import cudf

        check_node_column(ns["gpu"], "pagerank", dtype=np.dtype("float64"), frame_type=cudf.DataFrame)

    if last_result is not None and page in {"igraph", "scipy", "graphblas", "networkit", "dispatch"}:
        if hasattr(last_result, "_nodes") and "pagerank" in last_result._nodes.columns:
            check_node_column(last_result, "pagerank", dtype=np.dtype("float64"))


def validate_install_instruction(block: Block, path: Path) -> None:
    tokens = shlex.split(block.source)
    if not tokens:
        return
    if tokens[0] == "pip" and len(tokens) >= 2 and tokens[1] == "install":
        return
    if tokens[0] == "conda" and len(tokens) >= 2 and tokens[1] == "install":
        return
    if tokens[0].startswith("#"):
        return
    raise RuntimeError(
        f"{path}:{block.line}: cannot safely validate {block.language} snippet; "
        "only pip/conda install instructions are supported"
    )


def run_page(repo: Path, page: str) -> int:
    check_imports(page)
    path = repo / PAGES[page]
    blocks = extract_blocks(path)
    ns = setup_namespace(repo)
    ran = 0
    last_result = None
    for block in blocks:
        output = io.StringIO()
        try:
            if block.language in {"python", "py"}:
                with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
                    exec(compile(block.source, f"{path}:{block.line}", "exec"), ns)
                ran += 1
                check_page_outputs(page, ns)
            elif block.language in {"cypher", "gfql"}:
                with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
                    last_result = ns["g"].gfql(block.source)
                ran += 1
                check_page_outputs(page, ns, last_result)
            elif block.language in {"console", "bash", "sh"}:
                validate_install_instruction(block, path)
            else:
                raise RuntimeError(f"{path}:{block.line}: unsupported code-block language {block.language!r}")
        except Exception as exc:
            captured = output.getvalue().strip()
            suffix = f"; captured output: {captured[-500:]}" if captured else ""
            raise RuntimeError(f"{path}:{block.line} ({block.language}): {type(exc).__name__}: {exc}{suffix}") from exc
    print(f"{page}: {ran} executable block(s), {len(blocks)} total blocks")
    return ran


def check_pagerank_pipeline(repo: Path) -> None:
    """Exercise the benchmark page with the GraphBLAS extras on a path and a disconnected edge."""
    import graphistry
    import pandas as pd

    path = repo / "docs/source/gfql/benchmark_filter_pagerank.rst"
    block, = [b for b in extract_blocks(path) if b.language == "python"]
    # The degree filter removes g-h. PageRank peaks at b and e, dropping c-d.
    edges = pd.DataFrame({"src": list("abcdeg"), "dst": list("bcdefh")})
    nodes = pd.DataFrame({"id": list("abcdefgh"), "degree": [1, 2, 2, 2, 2, 1, 1, 1]})
    ns = {"g": graphistry.edges(edges, "src", "dst").nodes(nodes, "id")}
    exec(compile(block.source, f"{path}:{block.line}", "exec"), ns)
    pipeline = ns["influential_neighbors"]
    scored = pipeline(ns["g"], degree_cutoff=2, score_cutoff=0.0)
    cutoff = float(scored._nodes["pagerank"].quantile(0.99))
    result = pipeline(ns["g"], degree_cutoff=2, score_cutoff=cutoff)
    for stage, graph, pairs in (("scored", scored, ["ab", "bc", "cd", "de", "ef"]),
                                ("result", result, ["ab", "bc", "de", "ef"])):
        if sorted(graph._nodes["id"]) != list("abcdef"):
            raise AssertionError(f"Unexpected accounts after {stage}")
        actual = sorted(zip(graph._edges["src"], graph._edges["dst"]))
        if actual != [tuple(pair) for pair in pairs]:
            raise AssertionError(f"Unexpected edges after {stage}: {actual}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--parser-root", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--pages", nargs="+", choices=tuple(PAGES), default=list(PAGES))
    args = parser.parse_args()
    repo = args.root.resolve()
    parser_repo = args.parser_root.resolve() if args.parser_root else repo
    if not (parser_repo / "graphistry").is_dir():
        raise SystemExit(f"repository package directory not found: {parser_repo / 'graphistry'}")
    audit_local_cypher_docs(repo, parser_repo)
    totals = [run_page(repo, page) for page in args.pages]
    if "graphblas" in args.pages:
        check_pagerank_pipeline(repo)
        totals.append(1)
    print(f"Executed {sum(totals)} Python/Cypher blocks across {len(totals)} pages")


if __name__ == "__main__":
    main()
