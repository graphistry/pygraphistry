"""Export small graphs as Graphviz DOT or Mermaid flowchart text."""

from typing import TYPE_CHECKING, List, Tuple

if TYPE_CHECKING:
    from graphistry.Plottable import Plottable


def _nodes_and_links(
    g: "Plottable", max_nodes: int, max_edges: int
) -> Tuple[List[str], List[Tuple[str, str]]]:
    nodes = g._nodes
    node_ids: List[str] = []
    if nodes is not None and len(nodes) > 0:
        if g._node is not None:
            node_ids = [str(x) for x in nodes[g._node]]
        elif 'id' in nodes.columns:
            node_ids = [str(x) for x in nodes['id']]
        else:
            node_ids = [str(x) for x in nodes.index]
    # Sorting keeps the text stable regardless of row order; the cap keeps it readable.
    node_ids = sorted(node_ids)[:max_nodes]
    kept = set(node_ids)

    src_col = g._source if g._source is not None else 's'
    dst_col = g._destination if g._destination is not None else 'd'
    links: List[Tuple[str, str]] = []
    edges = g._edges
    if edges is not None and len(edges) > 0 and src_col in edges.columns and dst_col in edges.columns:
        for src, dst in zip(edges[src_col], edges[dst_col]):
            src_s, dst_s = str(src), str(dst)
            if src_s in kept and dst_s in kept:
                links.append((src_s, dst_s))
    links = sorted(links)[:max_edges]
    return node_ids, links


def to_dot(g: "Plottable", max_nodes: int = 64, max_edges: int = 128) -> str:
    node_ids, links = _nodes_and_links(g, max_nodes, max_edges)

    lines = ['digraph G {']
    for node_id in node_ids:
        label = node_id.replace('"', '\\"')
        lines.append(f'  "{label}" [label="{label}"];')
    for src, dst in links:
        src_q = src.replace('"', '\\"')
        dst_q = dst.replace('"', '\\"')
        lines.append(f'  "{src_q}" -> "{dst_q}";')
    lines.append('}')
    return '\n'.join(lines) + '\n'


def to_mermaid(g: "Plottable", max_nodes: int = 64, max_edges: int = 128) -> str:
    node_ids, links = _nodes_and_links(g, max_nodes, max_edges)

    index = {node_id: i for i, node_id in enumerate(node_ids)}
    lines = ['flowchart LR']
    for node_id in node_ids:
        label = node_id.replace('"', '\\"')
        lines.append(f'  n{index[node_id]}["{label}"]')
    for src, dst in links:
        lines.append(f'  n{index[src]} --> n{index[dst]}')
    return '\n'.join(lines) + '\n'
