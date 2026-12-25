"""Reuse of built cuGraph graphs inside a ``with cugraph_reuse():`` block. Nothing is kept outside it."""
from __future__ import annotations

import weakref
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Callable, Iterable, Iterator, List, NamedTuple, Optional

from graphistry.Engine import is_dask_cudf_df
from graphistry.Plottable import Plottable

if TYPE_CHECKING:
    import cugraph
    from graphistry.compute.typing import DataFrameT


class GraphKey(NamedTuple):
    """What a built graph depends on, apart from the frames' contents."""

    transposed_arcs: bool
    kind: str
    directed: bool
    source: Optional[str]
    destination: Optional[str]
    weight: Optional[str]


class Frames(NamedTuple):
    """A frame pair a built graph stands for, held weakly."""

    edges: "weakref.ReferenceType[DataFrameT]"
    nodes: "Optional[weakref.ReferenceType[DataFrameT]]"
    node: Optional[str]

    def alive(self) -> bool:
        return self.edges() is not None and (self.nodes is None or self.nodes() is not None)

    def are(self, g: Plottable) -> bool:
        if self.edges() is None or self.edges() is not g._edges:
            return False
        if self.nodes is None:
            return g._nodes is None
        return g._nodes is not None and self.nodes() is g._nodes and self.node == g._node


def _frames(g: Plottable) -> Optional[Frames]:
    edges, nodes = g._edges, g._nodes
    if edges is None or is_dask_cudf_df(edges) or (nodes is not None and is_dask_cudf_df(nodes)):
        return None
    try:
        return Frames(weakref.ref(edges), None if nodes is None else weakref.ref(nodes), g._node)
    except TypeError:  # a frame type without weak references is not reused
        return None


class _Entry:
    def __init__(self, graph: "cugraph.Graph", frames: Frames) -> None:
        self.graph = graph
        self.frames: List[Frames] = [frames]


class CuGraphReuse:
    """The graphs of one block, least recently used first."""

    def __init__(self, max_graphs: int) -> None:
        self.max_graphs = max_graphs
        self._entries: "OrderedDict[GraphKey, _Entry]" = OrderedDict()

    def _drop_dead(self) -> None:
        for key, entry in list(self._entries.items()):
            entry.frames = [known for known in entry.frames if known.alive()]
            if not entry.frames:
                del self._entries[key]

    def graph(self, key: GraphKey, g: Plottable, build: "Callable[[], cugraph.Graph]") -> "cugraph.Graph":
        frames = _frames(g)
        if frames is None:
            return build()
        self._drop_dead()
        entry = self._entries.get(key)
        if entry is not None and any(known.are(g) for known in entry.frames):
            self._entries.move_to_end(key)
            return entry.graph
        # make room first, so the old graph's device memory is free while the new one is built
        entry = None
        self._entries.pop(key, None)
        while len(self._entries) >= self.max_graphs:
            self._entries.popitem(last=False)
        built = build()
        self._entries[key] = _Entry(built, frames)
        return built

    def carry(self, before: Plottable, after: Plottable, written: Iterable[str]) -> None:
        """``after`` is ``before`` with attribute columns added by the library, so ``before``'s graphs stand for it too."""
        frames = _frames(after)
        if frames is None or {before._source, before._destination, before._node, before._edge_weight} & set(written):
            return
        for entry in self._entries.values():
            if any(known.are(before) for known in entry.frames):
                entry.frames.append(frames)

    def clear(self) -> None:
        self._entries.clear()


_ACTIVE: ContextVar[Optional[CuGraphReuse]] = ContextVar("graphistry_cugraph_reuse", default=None)


def active_reuse() -> Optional[CuGraphReuse]:
    return _ACTIVE.get()


@contextmanager
def cugraph_reuse(max_graphs: int = 1) -> Iterator[None]:
    """Keep the cuGraph graphs that ``compute_cugraph`` and ``layout_cugraph`` build, for use inside this block.

    A later call reuses a graph when its edges and nodes are the frames the graph was built from, or what the library
    made from them by adding result columns, and the bindings, ``kind`` and ``directed`` match. Rebinding, or a new
    edges or node table, builds again. A Polars graph is converted on each call, so it builds every time.
    Calls in one GFQL query share a graph, but separate ``g.gfql([call(...)])`` queries each receive a fresh edge
    table and build again.

    **Do not modify the frames in place inside the block: that is not detected, and the old graph would be used.**

    Each kept graph holds device memory until it is replaced or the block ends. PageRank builds a different graph from
    most algorithms, so a mixed pipeline needs ``max_graphs=2`` to reuse both.

    ::

        with graphistry.cugraph_reuse():
            g2 = g.compute_cugraph('betweenness_centrality').compute_cugraph('katz_centrality')

    :param max_graphs: how many graphs to keep at once, least recently used dropped first
    """
    if max_graphs < 1:
        raise ValueError("max_graphs must be at least 1")
    state = CuGraphReuse(max_graphs)
    token = _ACTIVE.set(state)
    try:
        yield
    finally:
        _ACTIVE.reset(token)
        state.clear()
