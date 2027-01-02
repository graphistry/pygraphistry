"""Deferred GRAPH-constructor residual metadata and the deferred threshold record.

Focused sibling of ``lowering.py``: the compiled residual records plus the deferred
node aggregate threshold computed from the target graph's node series (graph-scope
``WITH <aggregate>(...) AS <cutoff>``). Imports only the AST types so ``lowering``
can import it without a cycle.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

from typing_extensions import Literal

from graphistry.compute.ast import ASTCall

#: Ungrouped node aggregates supported as GRAPH WITH cutoff thresholds.
NodeAggregateName = Literal[
    "min",
    "max",
    "avg",
    "stDev",
    "stDevP",
    "percentileCont",
    "percentileDisc",
]

#: Comparison operators normalised to the ``<node>.<property> <op> <cutoff>`` side.
NodeAggregateThresholdOp = Literal["=", "<>", "<", "<=", ">", ">="]


@dataclass(frozen=True)
class CompiledNodeAggregateThreshold:
    """Deferred ungrouped node aggregate threshold for a GRAPH constructor.

    Supported shape inside a GRAPH { } constructor::

        MATCH (s) WITH <aggregate>(s.<source_property>[, <q>]) AS <cutoff>
        MATCH ... WHERE <node>.<target_property> <op> <cutoff>   (or reversed operands)

    ``aggregate`` is min/max/avg/stDev/stDevP/percentileCont/percentileDisc; ``op`` is
    normalised to the node-property side in {=, <>, <, <=, >, >=}. The threshold is
    computed once at execution time from the resolved target graph's node series,
    before the chain runs, then applied as the matching scalar predicate on that node
    op.
    """
    alias: str
    source_property: str
    target_property: str
    aggregate: NodeAggregateName
    op: NodeAggregateThresholdOp
    quantile: Optional[float] = None


@dataclass(frozen=True)
class CompiledGraphResidualFilter:
    """GRAPH WHERE expression left after normal chain-filter lowering.

    Example: ``GRAPH { MATCH (n) WHERE n.score > 1 OR n.score IS NULL }``.
    The OR cannot fit the Chain's simple node-filter map, but it still reads
    only node alias ``n``, so execution can mask the node table and stay in
    graph state without materializing joined match rows.
    """
    alias: str
    kind: Literal["node", "edge"]
    expr: str
    pre_filters: Tuple[ASTCall, ...] = ()
    deferred_node_threshold: Optional[CompiledNodeAggregateThreshold] = None
