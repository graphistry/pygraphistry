"""Reuse of built cuGraph graphs inside a ``with cugraph_reuse():`` block. Nothing is kept outside it."""
from __future__ import annotations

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
    from graphistry.compute.typing import SeriesT

# besides the columns a graph was built from, how many later sets each entry remembers
_REMEMBERED = 8


class GraphKey(NamedTuple):
    """What a built graph depends on, apart from the values of its columns."""

    transposed_arcs: bool
    kind: str
    directed: bool
    source: Optional[str]
    destination: Optional[str]
    weight: Optional[str]


class Column(NamedTuple):
    """One column a graph was built from, held as it was then."""

    series: "SeriesT"
    # held with its address, so that the address cannot be given to another array
    array: "Optional[np.ndarray | cupy.ndarray]"
    address: Optional[Tuple[int, int]]

    def same_memory(self, other: "Column") -> bool:
        return (
            len(self.series) == len(other.series) and self.series.dtype == other.series.dtype
            and (
                self.series is other.series
                or self.address is not None and self.address == other.address
            )
        )

    def same_values(self, other: "Column") -> bool:
        a, b = self.series, other.series
        if len(a) != len(b) or a.dtype != b.dtype:
            return False
        return bool(a.reset_index(drop=True).equals(b.reset_index(drop=True)))


def _column(series: "SeriesT") -> Column:
    """The column with where its values live, unknown for cuDF text, nulls and extension types."""
    dtype = series.dtype
    if isinstance(dtype, np.dtype):
        if isinstance(series, pd.Series):
            array = series.to_numpy()
            return Column(series, array, (array.__array_interface__["data"][0], array.strides[0]))
        if dtype.kind in "iuf" and series.null_count == 0:
            values = series.values
            return Column(series, values, (values.data.ptr, values.strides[0]))
    return Column(series, None, None)


class Topology(NamedTuple):
    """The columns a graph is built from: source, destination, weight and node id, ``None`` for an unbound one."""

    columns: Tuple[Optional[Column], ...]
    has_nodes: bool

    def matches(self, other: "Topology", same: "Callable[[Column, Column], bool]") -> bool:
        return self.has_nodes == other.has_nodes and all(
            (a is None and b is None) or (a is not None and b is not None and same(a, b))
            for a, b in zip(self.columns, other.columns)
        )


def _topology(g: Plottable) -> Optional[Topology]:
    """``None`` for a graph that is not cached: no edges, a Dask frame or a bound column that is missing."""
    edges, nodes = g._edges, g._nodes
    if edges is None or is_dask_cudf_df(edges) or (nodes is not None and is_dask_cudf_df(nodes)):
        return None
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
        elif name in frame.columns:
            found.append(_column(frame[name]))
        else:
            return None
    return Topology(tuple(found), nodes is not None)


class _Entry:
    def __init__(self, graph: "cugraph.Graph", topology: Topology) -> None:
        self.graph = graph
        self.seen: List[Topology] = [topology]

    def stands_for(self, wanted: Topology) -> bool:
        """The same memory as any set seen; else, for copied columns or ones with no address, the same values.

        Values are compared with two sets at most, the one built from and the latest, so a miss reads a column twice at most.
        """
        if any(known.matches(wanted, Column.same_memory) for known in self.seen):
            return True
        ends = self.seen[:1] + self.seen[1:][-1:]
        return any(known.matches(wanted, Column.same_values) for known in ends)


class CuGraphReuse:
    """The graphs of one block, least recently used first."""

    def __init__(self, max_graphs: int) -> None:
        self.max_graphs = max_graphs
        self._entries: "OrderedDict[GraphKey, _Entry]" = OrderedDict()
        self._closed = False

    def graph(self, key: GraphKey, g: Plottable, build: "Callable[[], cugraph.Graph]") -> "cugraph.Graph":
        wanted = _topology(g)
        if wanted is None:
            return build()
        entry = self._entries.get(key)
        if entry is not None and entry.stands_for(wanted):
            self._entries.move_to_end(key)
            return entry.graph
        # make room first, so the old graph's device memory is free while the new one is built
        entry = None
        self._entries.pop(key, None)
        while len(self._entries) >= self.max_graphs:
            self._entries.popitem(last=False)
        built = build()
        self._entries[key] = _Entry(built, wanted)
        return built

    def carry(self, before: Plottable, after: Plottable, written: Iterable[str]) -> None:
        """``after`` is ``before`` with attribute columns added by the library, so ``before``'s graphs stand for it too."""
        if {
            before._source, before._destination, before._node, before._edge_weight,
            after._source, after._destination, after._node, after._edge_weight,
        } & set(written):
            return
        old, new = _topology(before), _topology(after)
        if old is None or new is None:
            return
        bindings = (before._source, before._destination, before._edge_weight)
        for key, entry in self._entries.items():
            if (key.source, key.destination, key.weight) != bindings:
                continue
            if entry.stands_for(old):
                if any(known.matches(new, Column.same_memory) for known in entry.seen):
                    continue
                # the built one stays; of the later ones only the newest, so their columns do not pile up
                entry.seen = [entry.seen[0], *entry.seen[1:][-(_REMEMBERED - 1):], new]

    def clear(self) -> None:
        self._entries.clear()
        self._closed = True


_ACTIVE: ContextVar[Optional[CuGraphReuse]] = ContextVar("graphistry_cugraph_reuse", default=None)


def active_reuse() -> Optional[CuGraphReuse]:
    reuse = _ACTIVE.get()
    return None if reuse is None or reuse._closed else reuse


@contextmanager
def cugraph_reuse(max_graphs: int = 1) -> Iterator[None]:
    """Keep the cuGraph graphs that ``compute_cugraph`` and ``layout_cugraph`` build, for use inside this block.

    A later call reuses a graph when the source, destination, weight and node id columns hold what it was built from, and
    the bindings, ``kind`` and ``directed`` match. So a table that only gained or changed other columns, as from
    ``edges.assign(score=...)``, or a later GFQL query over the same graph, reuses it. Filtering, appending or replacing
    one of those four columns with other values builds again. Columns still in the same memory are recognised at once;
    copied columns and text are compared value by value. A Polars graph is converted on each call, so it builds every
    time.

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
