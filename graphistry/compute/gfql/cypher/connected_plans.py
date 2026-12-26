"""Plans for MATCH patterns that run separately and are joined on their shared nodes."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

from graphistry.compute.chain import Chain


@dataclass(frozen=True)
class _OptionalMatchArm:
    """One OPTIONAL MATCH arm: its chain, join keys, and new aliases."""
    chain: Chain
    shared_node_aliases: Tuple[str, ...]
    opt_only_aliases: Tuple[str, ...]


@dataclass(frozen=True)
class ConnectedOptionalMatchPlan:
    """Plan for 1 non-optional MATCH + N OPTIONAL MATCH left-outer-joins.

    Execution: run base_chain, then for each arm run its chain, left-outer-join
    onto the accumulated result, and finally dispatch post_join_chain for
    RETURN / ORDER BY / etc.
    """
    base_chain: Chain
    arms: Tuple[_OptionalMatchArm, ...]
    post_join_chain: Chain
    identity_aliases: Optional[Tuple[str, ...]] = None


@dataclass(frozen=True)
class ConnectedMatchJoinPlan:
    """Plan for a connected non-linear comma MATCH lowered through joined rows."""

    pattern_chains: Tuple[Chain, ...]
    pattern_shared_node_aliases: Tuple[Tuple[str, ...], ...]
    post_join_chain: Chain
    pattern_attach_prop_aliases: Tuple[Optional[Tuple[str, ...]], ...] = ()
    identity_aliases: Optional[Tuple[str, ...]] = None
