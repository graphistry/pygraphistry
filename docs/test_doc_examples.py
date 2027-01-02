#!/usr/bin/env python3
"""Pytest-based audit of code examples in GFQL documentation.

Extracts ``.. code-block:: python`` (RST) and fenced ``python`` (MD) blocks from
docs/source/gfql/, runs them sequentially per file in a shared namespace
(like a notebook), and reports failures.

Blocks can be marked in the doc source to control test behavior:

RST (invisible comment before the code-block):

    .. doc-test: skip
    .. doc-test: xfail

    .. code-block:: python

        code_here()

Markdown (HTML comment before the fenced block):

    <!-- doc-test: skip -->
    ```python
    code_here()
    ```

Unmarked blocks are auto-skipped if they contain GPU/remote/file-IO
patterns (see SKIP_PATTERNS). All other unmarked blocks must pass.

Run locally:
    uv run --no-project --with python-igraph --with lark -- pytest docs/test_doc_examples.py -v
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import List, Literal, Optional, Tuple, cast

import pytest

GFQL_DOCS = Path(__file__).resolve().parent / "source" / "gfql"

# ---------------------------------------------------------------------------
# Auto-skip: blocks containing these are infrastructure-untestable
# ---------------------------------------------------------------------------
SKIP_PATTERNS = [
    "cudf", "cugraph", 'engine="cudf"', "engine='cudf'",
    "gfql_remote", "upload()", "python_remote",
    "chain_remote", ".plot()", ".register(",
    "graphviz", "umap", "dbscan", "featurize",
    "RGCN", "dgl", "torch",
    "read_csv(", "read_json(",
    "neo4j.GraphDatabase", "pymongo", "sqlalchemy",
    "flask", "Flask", "PlottableValidator",
    "compute_cugraph",
]

# ---------------------------------------------------------------------------
# Setup namespace
# ---------------------------------------------------------------------------
SETUP_CODE = """\
import sys, os, warnings
sys.path.insert(0, os.environ.get('PYGRAPHISTRY_ROOT', '.'))
warnings.filterwarnings('ignore', category=DeprecationWarning)
import pandas as pd
import graphistry
from graphistry import n, e_forward, e_reverse, e_undirected, e, is_in
from graphistry.compute.predicates.numeric import gt, lt, ge, le, between
from graphistry.compute.predicates.str import contains, startswith, endswith
try:
    from graphistry.compute.predicates.comparison import eq, ne
except ImportError:
    pass
from graphistry.compute.ast import ASTCall as call, ASTLet as let, ASTRef as ref
from graphistry.compute.chain import Chain
from graphistry.compute.exceptions import (
    GFQLValidationError, GFQLSyntaxError,
    GFQLTypeError, GFQLSchemaError,
)
from graphistry import col, compare
from graphistry.compute import (
    rows, where_rows, return_, order_by, limit,
    skip, distinct, with_, select, group_by, unwind,
    remote,
)
from graphistry.compute.validate_schema import validate_chain_schema
from datetime import datetime, date, time, timedelta
nodes = pd.DataFrame({
    'id': ['a', 'b', 'c', 'd'],
    'type': ['person', 'person', 'company', 'person'],
    'score': [10, 5, 1, 8],
    'age': [30, 25, 40, 35],
    'country': ['USA', 'UK', 'USA', 'UK'],
    'name': ['Alice', 'Bob', 'Charlie', 'Dave'],
    'status': ['active', 'active', 'inactive', 'active'],
    'active': [True, True, False, True],
    'degree': [2, 3, 1, 0],
    'owner_id': ['x1', 'x1', 'x2', 'x2'],
    'org_id': ['org1', 'org1', 'org2', 'org2'],
    'department': ['sales', 'eng', 'sales', 'eng'],
    'importance': [0.9, 0.5, 0.1, 0.7],
    'risk_score': [3, 7, 1, 9],
    'created_at': pd.to_datetime(['2023-06-15', '2023-03-01', '2022-11-20', '2024-01-10']),
    'timestamp': pd.to_datetime(['2023-06-15 10:30', '2023-03-01 14:00', '2022-11-20 09:15', '2024-01-10 16:45']),
    'event_date': [date(2023, 6, 15), date(2023, 3, 1), date(2022, 11, 20), date(2024, 1, 10)],
    'date': [date(2023, 6, 15), date(2023, 3, 1), date(2022, 11, 20), date(2024, 1, 10)],
    'event_time': [time(10, 30), time(14, 0), time(9, 15), time(16, 45)],
    'daily_event': [time(10, 30), time(14, 0), time(9, 15), time(16, 45)],
    'start_date': [date(2023, 1, 1), date(2023, 2, 1), date(2023, 3, 1), date(2023, 4, 1)],
    'priority': [1, 3, 2, 1],
    'category': ['A', 'B', 'A', 'C'],
    'infected': [False, True, False, True],
})
edges = pd.DataFrame({
    's': ['a', 'b', 'c', 'a'],
    'd': ['b', 'c', 'd', 'c'],
    'weight': [7, 9, 3, 5],
    'status': ['active', 'active', 'inactive', 'active'],
    'type': ['knows', 'works_at', 'knows', 'likes'],
    'label': ['knows', 'works_at', 'knows', 'likes'],
    'timestamp': pd.to_datetime(['2023-06-15', '2023-07-20', '2023-08-10', '2023-09-05']),
    'relationship': ['friend', 'colleague', 'friend', 'manager'],
    'relationship_type': ['friend', 'colleague', 'friend', 'manager'],
    'protocol': ['TCP', 'UDP', 'TCP', 'HTTP'],
    'e_type': ['internal', 'external', 'internal', 'external'],
    'time': [time(10, 30), time(14, 0), time(9, 15), time(16, 45)],
    'category': ['urgent', 'normal', 'urgent', 'low'],
    'source': ['web', 'api', 'web', 'api'],
})
g = graphistry.nodes(nodes, 'id').edges(edges, 's', 'd')
# Aliases for translate.rst pandas examples
nodes_df = nodes
edges_df = edges
# Graph without 'name' column for igraph compatibility
nodes_no_name = nodes.drop(columns=['name'])
g_no_name = graphistry.nodes(nodes_no_name, 'id').edges(edges, 's', 'd')
g_edges_only = graphistry.edges(edges, 's', 'd')
# Aliases for translate.rst examples that use src/dst column names
edges_df['src'] = edges_df['s']
edges_df['dst'] = edges_df['d']
# Add date column to edges for datetime examples
edges['date'] = [date(2023, 6, 15), date(2023, 7, 20), date(2023, 8, 10), date(2023, 9, 5)]
# Extra node columns for remaining examples
nodes['risk1'] = [3, 7, 1, 9]
nodes['risk2'] = [1, 5, 8, 2]
nodes['amount'] = [100, 500, 200, 1000]
nodes['balance'] = [1000, 5000, 200, 50000]
# Extra node columns for where/encoding examples
nodes['username'] = ['alice', 'bob', 'charlie', 'dave']
nodes['ip'] = ['10.0.0.1', '10.0.0.2', '10.0.0.3', '10.0.0.4']
nodes['recent'] = [True, False, True, False]
nodes['device_type'] = ['server', 'laptop', 'server', 'phone']
nodes['a'] = [1, 2, 3, 4]
nodes['b'] = [4, 3, 2, 1]
nodes['min_risk'] = [2, 5, 0, 3]
# Extra edge columns
edges['x'] = [10, 20, 30, 40]
edges['y'] = [40, 30, 20, 10]
edges['relation'] = ['manages', 'reports_to', 'manages', 'peers']
edges['destination'] = edges['d']
# Alias for conceptual examples
df = nodes
result = g
from graphistry.Engine import EngineAbstract
# Dummy policy variables for policy.rst conceptual blocks
query = [n()]
policy_dict = {}
def create_span(name): pass
def end_span(span): pass
def create_otel_span(name): pass
auth = {'token': 'test'}
my_query = [n()]
kwargs = {}
size_limit_policy = lambda ctx: None
preload_function = lambda ctx: None
my_precall_policy = lambda ctx: None
my_postcall_policy = lambda ctx: None
rate_limit_policy = lambda ctx: None
tier_policy = lambda ctx: None
postload_function = lambda ctx: None
def end_otel_span(span): pass
def rate_limit(key, limit): return True
using_gpu = False
user_input = '{"chain": []}'
min_age = 18
problematic_operations = [n()]
chain = Chain([n(), e_forward(), n()])
# Extra node columns for remaining examples
nodes['user_id'] = ['u1', 'u2', 'u3', 'u4']
nodes['critical'] = [True, False, True, False]
nodes['verified'] = [True, True, False, True]
nodes['cutoff_ts'] = pd.to_datetime(['2023-06-01', '2023-06-01', '2023-06-01', '2023-06-01'])
nodes['manager_id'] = ['m1', 'm1', 'm2', 'm2']
# Extra edge columns
edges['amount'] = [100.0, 250.0, 50.0, 500.0]
edges['risk'] = [3, 7, 1, 9]
edges['org_id'] = ['org1', 'org1', 'org2', 'org2']
# Columns used by quick.rst examples
nodes['level'] = [1, 2, 2, 3]
nodes['risk_level'] = [2, 8, 5, 9]
nodes['community'] = ['A', 'A', 'B', 'B']
nodes['location'] = ['NYC', 'SF', 'NYC', 'NYC']
nodes['tenure'] = [3, 1, 5, 4]
nodes['region'] = ['EMEA', 'AMER', 'EMEA', 'APAC']
nodes['flagged'] = [True, False, False, True]
edges['interaction'] = ['message', 'call', 'message', 'message']
edges['transaction_type'] = ['refund', 'sale', 'refund', 'refund']
"""

# ---------------------------------------------------------------------------
# Block extraction with doc-test markers
# ---------------------------------------------------------------------------

Marker = Literal["skip", "xfail", None]

_RST_MARKER = re.compile(r"^[ \t]*\.\.\s+doc-test:\s*(skip|xfail)\s*$")
_RST_CODE_BLOCK = re.compile(r"^([ \t]*)\.\.\s+code-block::\s+python\s*$")


def _extract_code_blocks(path: Path) -> List[Tuple[int, str, Marker]]:
    """Extract code blocks with their doc-test marker (if any)."""
    text = path.read_text()
    blocks: List[Tuple[int, str, Marker]] = []

    if path.suffix == ".rst":
        # Line-based so blocks nested under bullets/directives (indented) are found too.
        # An optional ``.. doc-test: <marker>`` comment, at any indent, applies to the next
        # code-block when only blank lines separate them.
        lines = text.split("\n")
        pending: Marker = None
        i = 0
        while i < len(lines):
            line = lines[i]
            marker_m = _RST_MARKER.match(line)
            if marker_m:
                pending = cast(Marker, marker_m.group(1))
                i += 1
                continue
            block_m = _RST_CODE_BLOCK.match(line)
            if not block_m:
                if line.strip():
                    pending = None
                i += 1
                continue
            directive_indent = len(block_m.group(1))
            j = i + 1
            body: List[str] = []
            while j < len(lines) and (
                not lines[j].strip()
                or len(lines[j]) - len(lines[j].lstrip()) > directive_indent
            ):
                body.append(lines[j])
                j += 1
            code_lines = [ln for ln in body if ln.strip()]
            if code_lines:
                indent = min(len(ln) - len(ln.lstrip()) for ln in code_lines)
                code = "\n".join(ln[indent:] for ln in body).strip()
                blocks.append((i + 1, code, pending))
            pending = None
            i = j

    elif path.suffix == ".md":
        # Look for optional <!-- doc-test: <marker> --> before ```python
        pattern = re.compile(
            r"(?:^<!--\s*doc-test:\s*(skip|xfail)\s*-->\s*\n)?"
            r"^```python\s*\n(.*?)^```",
            re.MULTILINE | re.DOTALL,
        )
        for m in pattern.finditer(text):
            marker = cast(Marker, m.group(1))
            code = m.group(2).strip()
            line_no = text[: m.start()].count("\n") + 1
            blocks.append((line_no, code, marker))

    return blocks


try:
    import polars as _polars_probe  # noqa: F401
    _POLARS_AVAILABLE = True
except Exception:
    _POLARS_AVAILABLE = False

try:
    import pyarrow as _pyarrow_probe  # noqa: F401
    _PARQUET_AVAILABLE = True
except Exception:
    try:
        import fastparquet as _fastparquet_probe  # noqa: F401
        _PARQUET_AVAILABLE = True
    except Exception:
        _PARQUET_AVAILABLE = False


def _should_skip(code: str) -> Optional[str]:
    for pat in SKIP_PATTERNS:
        if pat in code:
            return pat
    # engine='polars' / Polars reader examples run when polars is installed, but must be
    # SKIPPED (not failed) where it isn't — e.g. minimal-deps or Python 3.14 without wheels.
    # (cudf examples are already covered by SKIP_PATTERNS above.)
    if not _POLARS_AVAILABLE and any(
        tok in code
        for tok in (
            "engine='polars'",
            'engine="polars"',
            "import polars",
            "pl.read_parquet(",
            "pl.scan_parquet(",
        )
    ):
        return "polars-not-installed"
    if not _PARQUET_AVAILABLE and ("read_parquet(" in code or "scan_parquet(" in code):
        return "parquet-not-installed"
    return None


def _write_sample_doc_files(directory: Path) -> None:
    """Write tiny sample edges/nodes parquet and csv fixtures for doc examples."""
    import pandas as pd

    sample_edges = pd.DataFrame(
        {
            "src": ["a", "b", "c", "a"],
            "dst": ["b", "c", "d", "c"],
            "s": ["a", "b", "c", "a"],
            "d": ["b", "c", "d", "c"],
            "source": ["a", "b", "c", "a"],
            "destination": ["b", "c", "d", "c"],
            "target": ["b", "c", "d", "c"],
            "weight": [1.0, 2.0, 3.0, 4.0],
            "type": ["friend", "colleague", "friend", "colleague"],
            "status": ["active", "active", "inactive", "active"],
        }
    )
    sample_nodes = pd.DataFrame(
        {
            "id": ["a", "b", "c", "d"],
            "node_id": ["a", "b", "c", "d"],
            "name": ["Alice", "Bob", "Charlie", "Dave"],
            "type": ["person", "person", "company", "person"],
            "age": [30, 25, 40, 35],
            "score": [10, 5, 1, 8],
            "risk_score": [3, 7, 1, 9],
            "status": ["active", "active", "inactive", "active"],
        }
    )
    sample_edges.to_csv(directory / "edges.csv", index=False)
    sample_nodes.to_csv(directory / "nodes.csv", index=False)
    if _PARQUET_AVAILABLE:
        sample_edges.to_parquet(directory / "edges.parquet", index=False)
        sample_nodes.to_parquet(directory / "nodes.parquet", index=False)


# ---------------------------------------------------------------------------
# Per-file runner
# ---------------------------------------------------------------------------

def _run_file_blocks(path: Path) -> List[Tuple[int, str, Optional[str], Marker]]:
    """Run all blocks in a file. Return [(line, snippet, error_or_None, marker)]."""
    blocks = _extract_code_blocks(path)
    results: List[Tuple[int, str, Optional[str], Marker]] = []

    ns: dict = {}
    try:
        exec(compile(SETUP_CODE, "setup", "exec"), ns)
    except Exception as e:
        return [(0, "SETUP", str(e), None)]

    for line_no, code, marker in blocks:
        # Explicit doc-test: skip
        if marker == "skip":
            continue

        # Auto-skip GPU/remote/etc
        if _should_skip(code):
            continue

        try:
            exec(compile(code, f"{path.name}:{line_no}", "exec"), ns)
            results.append((line_no, code[:80], None, marker))
        except Exception as e:
            err = str(e).split("\n")[0][:200]
            results.append((line_no, code[:80], err, marker))

    return results


# ---------------------------------------------------------------------------
# Pytest
# ---------------------------------------------------------------------------

_doc_files = sorted(
    p for p in GFQL_DOCS.rglob("*") if p.suffix in (".rst", ".md")
)


@pytest.mark.parametrize(
    "doc_path",
    _doc_files,
    ids=[str(p.relative_to(GFQL_DOCS)) for p in _doc_files],
)
def test_gfql_doc_examples(
    doc_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """All non-skipped code blocks in a GFQL doc file must execute (or be marked xfail)."""
    os.environ.setdefault("PYGRAPHISTRY_ROOT", str(Path(__file__).resolve().parent.parent))
    if doc_path == GFQL_DOCS / "quickstart.rst":
        # From docs/source, the gfql/ docs directory is an importable namespace.
        if pytest.importorskip("gfql").__file__ is None:
            pytest.skip("standalone gfql package is not installed")
    _write_sample_doc_files(tmp_path)
    monkeypatch.chdir(tmp_path)
    results = _run_file_blocks(doc_path)
    if not results:
        pytest.skip("no runnable code blocks")

    # xfail blocks that fail are fine; xfail blocks that pass get noted
    real_failures = []
    for line, code, err, marker in results:
        if err is not None and marker != "xfail":
            real_failures.append((line, err))
        # xfail that passes — not an error, just means we could un-xfail it

    if real_failures:
        msg = [f"  {doc_path.name}:{line}: {err}" for line, err in real_failures]
        pytest.fail(
            f"{len(real_failures)} code example(s) failed in {doc_path.name}:\n"
            + "\n".join(msg)
        )


@pytest.mark.skipif(not _PARQUET_AVAILABLE, reason="pyarrow/fastparquet not installed")
def test_loading_graph_data_parquet_blocks_executed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Parquet reader blocks in loading_graph_data.rst execute rather than being skipped."""
    os.environ.setdefault("PYGRAPHISTRY_ROOT", str(Path(__file__).resolve().parent.parent))
    _write_sample_doc_files(tmp_path)
    monkeypatch.chdir(tmp_path)
    doc_path = GFQL_DOCS / "loading_graph_data.rst"
    blocks = _extract_code_blocks(doc_path)
    executed_lines = {
        line for line, _snippet, err, _marker in _run_file_blocks(doc_path) if err is None
    }
    executed_codes = [code for line, code, _marker in blocks if line in executed_lines]
    assert any("pd.read_parquet(" in code for code in executed_codes)
    if _POLARS_AVAILABLE:
        assert any("pl.read_parquet(" in code for code in executed_codes)
        assert any("pl.scan_parquet(" in code for code in executed_codes)
    assert not any("cudf" in code for code in executed_codes)


def test_loading_graph_data_without_parquet_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When no parquet engine is installed, parquet blocks skip cleanly and remaining blocks pass."""
    import sys

    os.environ.setdefault("PYGRAPHISTRY_ROOT", str(Path(__file__).resolve().parent.parent))
    monkeypatch.setattr(sys.modules[__name__], "_PARQUET_AVAILABLE", False)
    _write_sample_doc_files(tmp_path)
    monkeypatch.chdir(tmp_path)
    doc_path = GFQL_DOCS / "loading_graph_data.rst"
    blocks = _extract_code_blocks(doc_path)
    results = _run_file_blocks(doc_path)
    failures = [
        (line, snippet, err)
        for line, snippet, err, marker in results
        if err is not None and marker != "xfail"
    ]
    assert not failures, f"Unexpected failures with _PARQUET_AVAILABLE=False: {failures}"
    executed_lines = {line for line, _snippet, err, _marker in results if err is None}
    executed_codes = [code for line, code, _marker in blocks if line in executed_lines]
    assert not any("read_parquet(" in code or "scan_parquet(" in code for code in executed_codes)


# ---------------------------------------------------------------------------
# Quick reference: execute every runnable example on pandas and eager Polars
# ---------------------------------------------------------------------------
# The generic audit above only proves a block runs. A bare matcher such as
# ``n({"age": gt(30)})`` merely builds an AST, so it can document a predicate
# that execution rejects. For the quick reference we also execute each block's
# resulting matcher or graph on a pandas-bound and a Polars-bound ``g`` and
# require identical rows. Examples whose answer is spelled out in the prose
# carry explicit expected rows below.

QUICK_REFERENCE = GFQL_DOCS / "quick.rst"

# Block code (exact, dedented) -> expected canonical (node ids, edge pairs) on the
# shared fixture. Node ages a=30, b=25, c=40, d=35; active sources a, b, d.
QUICK_EXPECTED = {
    'from graphistry import n, gt\n\nn({"age": gt(30)})': (["c", "d"], []),
    'from graphistry import e_forward, lt\n\ne_forward(\n'
    '    source_node_match={"status": "active"},\n'
    '    destination_node_match={"age": lt(30)}\n)': (["a", "b"], [("a", "b")]),
    'from graphistry import n, between\n\nn({"age": between(25, 35)})': (["a", "b", "d"], []),
}


def _quick_run(code: str, ns: dict):
    """Run ``code`` in ``ns``; return (matcher it ends with or None, graph it produces or None)."""
    import ast as pyast
    from graphistry.Plottable import Plottable
    from graphistry.compute.ast import ASTObject

    tree = pyast.parse(code)
    last = tree.body[-1]
    value = None
    if isinstance(last, pyast.Expr):
        exec(compile(pyast.Module(body=tree.body[:-1], type_ignores=[]), "quick", "exec"), ns)
        value = eval(compile(pyast.Expression(body=last.value), "quick", "eval"), ns)
    else:
        exec(compile(tree, "quick", "exec"), ns)
        if isinstance(last, pyast.Assign) and isinstance(last.targets[0], pyast.Name):
            value = ns[last.targets[0].id]
    matcher = value if isinstance(value, ASTObject) else None
    if matcher is not None:
        value = ns["g"].gfql([matcher])
    return matcher, (value if isinstance(value, Plottable) else None)


def _quick_rows(df, cols: Optional[List[str]] = None) -> List[tuple]:
    """Order-insensitive rows of a pandas or Polars frame as plain Python values."""
    if not hasattr(df, "iloc"):
        df = df.to_pandas()
    if cols is not None:
        df = df[cols]
    return sorted((tuple(r) for r in df.astype(object).itertuples(index=False)), key=repr)


def _quick_canonical(res) -> Tuple[object, object]:
    """Graph state: (node ids, edge pairs). Row state: (columns, repr of every row)."""
    nodes, edges = res._nodes, res._edges
    if "id" in nodes.columns and edges is not None and {"s", "d"} <= set(edges.columns):
        return ([r[0] for r in _quick_rows(nodes, ["id"])], _quick_rows(edges, ["s", "d"]))
    return (list(nodes.columns), [tuple(map(repr, r)) for r in _quick_rows(nodes)])


@pytest.mark.skipif(not _POLARS_AVAILABLE, reason="polars not installed")
def test_quick_reference_examples_pandas_polars_parity() -> None:
    """Each runnable quick-reference example returns the same rows on pandas and eager Polars."""
    import polars as pl

    os.environ.setdefault("PYGRAPHISTRY_ROOT", str(Path(__file__).resolve().parent.parent))
    outcomes: dict = {}
    errors: List[str] = []
    for engine in ("pandas", "polars"):
        ns: dict = {}
        exec(compile(SETUP_CODE, "setup", "exec"), ns)
        if engine == "polars":
            ns["g"] = ns["graphistry"].nodes(pl.from_pandas(ns["nodes"]), "id").edges(
                pl.from_pandas(ns["edges"]), "s", "d"
            )
        for line_no, code, marker in _extract_code_blocks(QUICK_REFERENCE):
            if marker is not None or _should_skip(code):
                continue
            g_before = ns["g"]
            try:
                matcher, res = _quick_run(code, ns)
            except Exception as exc:  # report every failing block, not just the first
                errors.append(f"quick.rst:{line_no} [{engine}] {type(exc).__name__}: {str(exc).splitlines()[0][:200]}")
                continue
            finally:
                ns["g"] = g_before  # examples may rebind g; keep the engine fixture
            if res is None:
                continue
            if engine == "polars" and matcher is not None and not isinstance(res._nodes, pl.DataFrame):
                # auto may run Polars-unsupported features on pandas (documented in quick.rst and
                # engines.rst); that is only acceptable when explicit engine='polars' refuses them.
                # Full g.gfql(...) examples cannot be re-run with another engine; rows parity covers them.
                try:
                    ns["g"].gfql([matcher], engine="polars")
                    errors.append(f"quick.rst:{line_no} [polars] auto returned pandas but engine='polars' runs")
                except NotImplementedError:
                    pass
            outcomes.setdefault(code, {})[engine] = (line_no, _quick_canonical(res))

    mismatches = [
        f"quick.rst:{per['pandas'][0]}: pandas={per['pandas'][1]} polars={per.get('polars', (0, None))[1]}"
        for per in outcomes.values()
        if per.get("pandas", (0, None))[1] != per.get("polars", (0, None))[1]
    ]
    assert not errors and not mismatches, "\n".join(errors + mismatches)
    for code, expected in QUICK_EXPECTED.items():
        assert code in outcomes, f"expected quick.rst example not found or not executed:\n{code}"
        assert outcomes[code]["pandas"][1] == expected, (outcomes[code]["pandas"], expected)
    assert len(outcomes) >= 31, f"only {len(outcomes)} quick.rst examples executed on both engines"


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize(
    "doc_name, result_name",
    [
        ("overview.rst", "adults"),
        ("about.rst", "people"),
        ("spec/python_embedding.md", "persons_df"),
        ("spec/language.md", "people"),
    ],
)
def test_let_binding_output_examples(doc_name: str, result_name: str, engine: str) -> None:
    """Execute actual binding-selection examples, including their positive graph oracles."""
    import pandas as pd

    if engine == "polars":
        pl = pytest.importorskip("polars")

    ns: dict = {}
    exec(compile(SETUP_CODE, "setup", "exec"), ns)
    blocks = _extract_code_blocks(GFQL_DOCS / doc_name)
    if doc_name == "about.rst":
        dataframes, _, pygraphistry_binding = blocks[:3]
        for line, code, marker in (dataframes, pygraphistry_binding):
            assert marker is None
            exec(compile(code, f"{doc_name}:{line}", "exec"), ns)
    if engine == "polars":
        g = ns["g"]
        ns["g"] = g.nodes(pl.from_pandas(g._nodes), g._node).edges(
            pl.from_pandas(g._edges), g._source, g._destination
        )
    selected = [(line, code, marker) for line, code, marker in blocks if "stages = let({" in code]
    assert len(selected) == 1, f"{doc_name}: expected one runnable binding-selection example"
    line, code, marker = selected[0]
    assert marker is None and not _should_skip(code), f"{doc_name}:{line}: example must execute"
    exec(compile(code, f"{doc_name}:{line}", "exec"), ns)
    expected_frame = pl.DataFrame if engine == "polars" else pd.DataFrame
    g = ns["g"]
    frames = [ns[result_name]]
    expected_ids = ["a", "b"] if doc_name == "about.rst" else ["a", "b", "d"]
    assert _quick_rows(ns[result_name], [g._node]) == [(node_id,) for node_id in expected_ids]
    if doc_name in {"overview.rst", "spec/python_embedding.md"}:
        edge_name = "connections" if doc_name == "overview.rst" else "connection_edges"
        frames.append(ns[edge_name])
        assert _quick_rows(ns[edge_name], [g._source, g._destination]) == [("a", "b")]
    if doc_name == "spec/python_embedding.md":
        frames.append(ns["adults_df"])
        assert _quick_rows(ns["adults_df"], [g._node]) == [("a",), ("b",), ("d",)]
    if doc_name in {"about.rst", "spec/language.md"}:
        frames.append(ns["first_person"])
        assert _quick_rows(ns["first_person"], [g._node]) == [("a",)]
    assert all(isinstance(frame, expected_frame) for frame in frames)
