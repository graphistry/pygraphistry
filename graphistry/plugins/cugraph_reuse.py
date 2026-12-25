"""Reuse of built cuGraph graphs inside a ``with cugraph_reuse():`` block. Nothing is kept outside it."""
from __future__ import annotations

import weakref
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Callable, Iterable, Iterator, List, NamedTuple, Optional, Tuple

import numpy as np
import pandas as pd

from graphistry.Engine import is_dask_cudf_df
from graphistry.Plottable import Plottable

if TYPE_CHECKING:
    import cupy
    import cugraph
    from graphistry.compute.typing import DataFrameT, SeriesT

# besides the frames a graph was built from, how many later ones each entry remembers
_REMEMBERED = 8


class GraphKey(NamedTuple):
    """What a built graph depends on, apart from the frames' contents."""

    transposed_arcs: bool
    kind: str
    directed: bool
    source: Optional[str]
    destination: Optional[str]
    weight: Optional[str]


class Column(NamedTuple):
    """Where one column's values live. ``held`` keeps them allocated, so no other column can take the address."""

    held: "np.ndarray | cupy.ndarray"
    address: int
    stride: int
    length: int
    dtype: str

    def same(self, other: "Column") -> bool:
        return self[1:] == other[1:]


def _column(series: "SeriesT") -> Optional[Column]:
    """``None`` when the values have no address to compare, as for cuDF text or a column holding nulls."""
    dtype = series.dtype
    if not isinstance(dtype, np.dtype):
        return None
    if isinstance(series, pd.Series):
        values = series.to_numpy()
        address = values.__array_interface__["data"][0]
    elif dtype.kind in "iuf" and series.null_count == 0:
        values = series.values
        address = values.data.ptr
    else:
        return None
    return Column(values, address, values.strides[0], len(values), str(dtype))


def _topology(g: Plottable) -> Optional[Tuple[Optional[Column], ...]]:
    """The columns a graph is built from: source, destination, weight and node id, ``None`` for an unbound one."""
    edges, nodes = g._edges, g._nodes
    assert edges is not None
    wanted = [
        (edges, g._source),
        (edges, g._destination),
        (edges, g._edge_weight),
        (nodes, g._node if nodes is not None else None),
    ]
    found: List[Optional[Column]] = []
    for frame, name in wanted:
        if frame is None or name is None:
            found.append(None)
            continue
        if name not in frame.columns:
            return None
        column = _column(frame[name])
        if column is None:
            return None
        found.append(column)
    return tuple(found)


class Frames(NamedTuple):
    """One edges and nodes pair a built graph stands for: its frames, held weakly, and its topology columns."""

    edges: "weakref.ReferenceType[DataFrameT]"
    nodes: "Optional[weakref.ReferenceType[DataFrameT]]"
    node: Optional[str]
    topology: Optional[Tuple[Optional[Column], ...]]

    def alive(self) -> bool:
        if self.topology is not None:
            return True
        return self.edges() is not None and (self.nodes is None or self.nodes() is not None)

    def are(self, g: Plottable, topology: Optional[Tuple[Optional[Column], ...]]) -> bool:
        """The same columns, or where they cannot be compared, the same frame objects."""
        if self.topology is not None and topology is not None:
            return (g._nodes is None) == (self.nodes is None) and all(
                (old is None and new is None) or (old is not None and new is not None and old.same(new))
                for old, new in zip(self.topology, topology)
            )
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
        return Frames(weakref.ref(edges), None if nodes is None else weakref.ref(nodes), g._node, _topology(g))
    except TypeError:  # a frame type without weak references is not reused
        return None


class _Entry:
    def __init__(self, graph: "cugraph.Graph", frames: Frames) -> None:
        self.graph = graph
        self.frames: List[Frames] = [frames]

    def stands_for(self, g: Plottable, frames: Frames) -> bool:
        return any(known.are(g, frames.topology) for known in self.frames)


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
        if entry is not None and entry.stands_for(g, frames):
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
        source = _frames(before)
        if source is None:
            return
        for entry in self._entries.values():
            if entry.stands_for(before, source):
                # the built pair stays; of the later ones only the newest, so their columns do not pile up
                entry.frames = [entry.frames[0], *entry.frames[1:][-(_REMEMBERED - 1):], frames]

    def clear(self) -> None:
        self._entries.clear()


_ACTIVE: ContextVar[Optional[CuGraphReuse]] = ContextVar("graphistry_cugraph_reuse", default=None)


def active_reuse() -> Optional[CuGraphReuse]:
    return _ACTIVE.get()


@contextmanager
def cugraph_reuse(max_graphs: int = 1) -> Iterator[None]:
    """Keep the cuGraph graphs that ``compute_cugraph`` and ``layout_cugraph`` build, for use inside this block.

    A later call reuses a graph when the source, destination, weight and node id columns are still the ones it was built
    from, and the bindings, ``kind`` and ``directed`` match. So a table that only gained or changed other columns, as
    from ``edges.assign(score=...)``, or a later GFQL query over the same graph, reuses it, provided the dataframe
    library shares the unchanged columns. Filtering, appending or replacing one of those four columns builds again, as
    does a library that copies them. cuDF text columns cannot be compared this way: they reuse only when the tables are
    the same objects, or ones the library made from them by adding result columns. A Polars graph is converted on each
    call, so it builds every time.

    **Do not write into those columns in place inside the block (``edges.loc[0, 's'] = 3``): that may not be detected,
    and the old graph would be used.**

    Each kept graph holds device memory, and its columns stay allocated, until it is replaced or the block ends. PageRank builds a different graph from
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
