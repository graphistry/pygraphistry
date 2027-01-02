"""Convert NetworkX graphs to node and edge DataFrames.

``PlotterBase.from_networkx``, ``networkx2pandas`` and ``networkx_checkoverlap`` delegate here.
"""

from typing import Dict, Hashable, Iterable, List, Mapping, Optional, Protocol, Tuple

import numpy as np
import pandas as pd

from graphistry.Plottable import Plottable
from graphistry.util import error


class NetworkXGraph(Protocol):
    """The part of a NetworkX graph that the conversion reads"""

    def nodes(self, data: bool) -> Iterable[Tuple[Hashable, Mapping[str, Hashable]]]:
        ...

    def edges(self, data: bool) -> Iterable[Tuple[Hashable, Hashable, Mapping[str, Hashable]]]:
        ...

    def is_directed(self) -> bool:
        ...


def _same_id(value: Hashable, node_id: Hashable) -> bool:
    """True when an attribute repeats a node id; values with no plain True/False comparison, such as pd.NA, do not"""
    if value is node_id:
        return True
    equal = value == node_id
    return isinstance(equal, (bool, np.bool_)) and bool(equal)


def _property_names(columns: List[str], attributes: Iterable[str], reserved: List[str]) -> Dict[str, str]:
    """Pick an unused ``<column>_property`` name for each clashing column"""
    taken = set(attributes) | set(reserved)
    names: Dict[str, str] = {}
    for column in columns:
        name = f'{column}_property'
        while name in taken:
            name = f'{name}_'
        taken.add(name)
        names[column] = name
    return names


def _node_clashes(node_col: Optional[str], node: Hashable, data: Mapping[str, Hashable]) -> bool:
    return node_col is not None and node_col in data and not _same_id(data[node_col], node)


def _edge_clashes(
    src: Optional[str], dst: Optional[str], u: Hashable, v: Hashable, data: Mapping[str, Hashable], directed: bool
) -> bool:
    if src is None or dst is None:
        return False
    a, b = data.get(src, u), data.get(dst, v)
    if _same_id(a, u) and _same_id(b, v):
        return False
    return directed or not (_same_id(a, v) and _same_id(b, u))


def networkx_checkoverlap(
    G: NetworkXGraph, node: Optional[str], source: Optional[str], destination: Optional[str]
) -> None:
    """Raise an error if a node or edge attribute differs from the node id or edge endpoint of the same name

    :param G: The NetworkX graph to check.
    :param node: Bound node column name, if any.
    :param source: Bound edge source column name, if any.
    :param destination: Bound edge destination column name, if any.
    """

    for n, data in G.nodes(data=True):
        if _node_clashes(node, n, data):
            error(
                'Vertex attribute "%s" differs from the id of node %r. '
                'Bind another name first, such as g.bind(node="node_id").' % (node, n)
            )
    directed = G.is_directed()
    for u, v, data in G.edges(data=True):
        if _edge_clashes(source, destination, u, v, data, directed):
            error(
                'Edge attribute "%s" or "%s" differs from the endpoints of edge %r. '
                'Bind other names first, such as g.bind(source="from_id", destination="to_id").'
                % (source, destination, (u, v))
            )


def networkx2pandas(G: NetworkXGraph, node: str, source: str, destination: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Convert a NetworkX graph to edge and node DataFrames

    A node attribute named like the node column, or an edge attribute named like the source or
    destination column, is returned as ``<name>_property`` when it differs from the id it is named after.

    :param G: The NetworkX graph to convert.
    :param node: Node id column name.
    :param source: Edge source column name.
    :param destination: Edge destination column name.

    :return: The edge DataFrame and the node DataFrame, in that order.
    """

    src, dst = source, destination
    node_clash = edge_clash = False
    node_stash: Optional[List[object]] = None
    src_stash: Optional[List[object]] = None
    src_orig: List[Tuple[int, object]] = []
    dst_stash: Optional[List[object]] = None
    dst_orig: List[Tuple[int, object]] = []

    def get_nodelist() -> Iterable[Dict[str, object]]:
        nonlocal node_clash, node_stash
        for row_idx, (n, data) in enumerate(G.nodes(data=True)):
            if node in data:
                if not node_clash and _node_clashes(node, n, data):
                    node_clash = True
                if node_stash is None:
                    node_stash = [np.nan] * row_idx
                node_stash.append(data[node])
                # Restore the graph key before pandas infers the column dtype.
                row: Dict[str, object] = {node: n, **data}
                row[node] = n
                yield row
                continue
            elif node_stash is not None:
                node_stash.append(np.nan)
            yield {node: n, **data}

    def get_edgelist() -> Iterable[Dict[str, object]]:
        nonlocal edge_clash, src_stash, dst_stash
        directed = G.is_directed()
        for row_idx, (u, v, data) in enumerate(G.edges(data=True)):
            has_src = src in data
            has_dst = dst != src and dst in data
            if has_src or has_dst:
                if not edge_clash and _edge_clashes(src, dst, u, v, data, directed):
                    edge_clash = True
                if has_src:
                    if src_stash is None:
                        src_stash = [np.nan] * row_idx
                    src_stash.append(data[src])
                    src_orig.append((row_idx, u))
                elif src_stash is not None:
                    src_stash.append(np.nan)
                if has_dst:
                    if dst_stash is None:
                        dst_stash = [np.nan] * row_idx
                    dst_stash.append(data[dst])
                    dst_orig.append((row_idx, v))
                elif dst_stash is not None:
                    dst_stash.append(np.nan)
            else:
                if src_stash is not None:
                    src_stash.append(np.nan)
                if dst_stash is not None:
                    dst_stash.append(np.nan)
            yield dict({src: u, dst: v}, **data)

    nodes = pd.DataFrame(get_nodelist())
    edges = pd.DataFrame(get_edgelist())
    # pandas makes a table without columns from no rows at all
    if len(nodes) == 0:
        nodes = pd.DataFrame({node: []}, dtype='object')

    if node_clash and node_stash is not None:
        prop_name = _property_names([node], [str(c) for c in nodes.columns], [])[node]
        nodes[prop_name] = pd.Series(node_stash, index=nodes.index)
    if len(edges) == 0:
        edges = pd.DataFrame({src: nodes[node].iloc[:0], dst: nodes[node].iloc[:0]})
    if edge_clash:
        clash_cols = [c for c, stash in ((src, src_stash), (dst, dst_stash)) if stash is not None]
        renames = _property_names(clash_cols, [str(c) for c in edges.columns], [src, dst])
        if src_stash is not None:
            restored_src = edges[src].tolist()
            for row_idx, val in src_orig:
                restored_src[row_idx] = val
            edges[src] = pd.Series(restored_src, index=edges.index)
            edges[renames[src]] = pd.Series(src_stash, index=edges.index)
        if dst_stash is not None:
            restored_dst = edges[dst].tolist()
            for row_idx, val in dst_orig:
                restored_dst[row_idx] = val
            edges[dst] = pd.Series(restored_dst, index=edges.index)
            edges[renames[dst]] = pd.Series(dst_stash, index=edges.index)
    return (edges, nodes)


def from_networkx(g: Plottable, G: NetworkXGraph) -> Plottable:
    """Convert a NetworkX graph to a graph bound to its node and edge DataFrames

    Unbound node, source and destination names default to ``n``, ``src`` and ``dst``.

    :param g: Graph whose bindings name the id columns.
    :param G: The NetworkX graph to convert.

    :return: A graph with the node and edge data from the NetworkX graph.
    """

    bound = (g
        .nodes(None, 'n' if g._node is None else g._node)
        .edges(
            None,
            'src' if g._source is None else g._source,
            'dst' if g._destination is None else g._destination
        )
    )

    e_df, n_df = bound.networkx2pandas(G)
    return bound.edges(e_df).nodes(n_df)
