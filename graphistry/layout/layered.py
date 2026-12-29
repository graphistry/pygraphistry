"""Layered (hierarchical) graph layout over integer edge arrays.

Follows the Sugiyama phases: orient edges, assign levels, order nodes inside each
level, then place them. Ties are broken by node index, so equal inputs give equal output.
"""
from typing import NamedTuple, Optional, Tuple

import numpy as np

CYCLE_ENTRY_ROUNDS = 16
ORDER_SWEEPS = 24
STALE_SWEEPS = 6
TRAILING_SIDE_WEIGHT = 0.3
PLACEMENT_SWEEPS = 8
VIRTUAL_NODE_FACTOR = 8
LONG_EDGE_WEIGHT = 4.0


class LayeredLayout(NamedTuple):
    level: np.ndarray
    x: np.ndarray


class _Adjacency(NamedTuple):
    start: np.ndarray
    degree: np.ndarray
    edges: np.ndarray

    def of(self, nodes: np.ndarray) -> np.ndarray:
        """Edge positions incident to nodes, grouped by node"""
        counts = self.degree[nodes]
        ends = np.cumsum(counts)
        total = int(ends[-1]) if len(ends) else 0
        return self.edges[np.arange(total) + np.repeat(self.start[nodes] - (ends - counts), counts)]


class _Layers(NamedTuple):
    """Proper layering: every edge joins neighboring levels, through virtual nodes when needed"""
    src: np.ndarray
    dst: np.ndarray
    weight: np.ndarray
    level: np.ndarray
    component: np.ndarray


class _Incidence(NamedTuple):
    """Every layered edge seen from both ends, grouped by the level of the near end"""
    near: np.ndarray
    far: np.ndarray
    weight: np.ndarray
    above: np.ndarray
    slices: np.ndarray


def _adjacency(key: np.ndarray, n: int) -> _Adjacency:
    degree = np.bincount(key, minlength=n)
    return _Adjacency(np.cumsum(degree) - degree, degree, np.argsort(key, kind='stable'))


def _unique_edges(src: np.ndarray, dst: np.ndarray, n: int) -> Tuple[np.ndarray, np.ndarray]:
    keep = src != dst
    codes = np.unique(src[keep] * n + dst[keep])
    return codes // max(n, 1), codes % max(n, 1)


def _swap(src: np.ndarray, dst: np.ndarray, flip: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    return np.where(flip, dst, src), np.where(flip, src, dst)


def _components(src: np.ndarray, dst: np.ndarray, n: int) -> np.ndarray:
    """Dense weakly connected component ids, numbered by their smallest node index"""
    label = np.arange(n)
    while True:
        low, high = np.minimum(label[src], label[dst]), np.maximum(label[src], label[dst])
        split = low != high
        if not split.any():
            return np.unique(label, return_inverse=True)[1].reshape(-1)
        np.minimum.at(label, high[split], low[split])
        while not np.array_equal(label, label[label]):
            label = label[label]


def _root_flips(src: np.ndarray, dst: np.ndarray, n: int, root: int) -> np.ndarray:
    """Edges to flip so that root is the only source of its component

    Alternates between following edges forward and stepping once against them, so an
    edge keeps its direction unless it leads back to a node that was reached earlier.
    """
    outgoing, incoming = _adjacency(src, n), _adjacency(dst, n)
    stage = np.full(n, -1)
    seeds, current = np.array([root]), 0
    while len(seeds):
        stage[seeds] = current
        reached, frontier = [seeds], seeds
        while len(frontier):
            targets = dst[outgoing.of(frontier)]
            frontier = np.unique(targets[stage[targets] < 0])
            stage[frontier] = current
            reached.append(frontier)
        sources = src[incoming.of(np.concatenate(reached))]
        seeds, current = np.unique(sources[stage[sources] < 0]), current + 1
    return (stage[src] > stage[dst]) | (dst == root)


def _ancestor_colors(src: np.ndarray, dst: np.ndarray, n: int) -> np.ndarray:
    """Highest-priority ancestor of each node, priorities being a fixed shuffle of node indices"""
    priority = np.random.RandomState(0).permutation(n)
    node_of = np.argsort(priority)
    color, outgoing, frontier = priority.copy(), _adjacency(src, n), np.unique(src)
    while len(frontier):
        edges = outgoing.of(frontier)
        better = edges[color[src[edges]] > color[dst[edges]]]
        np.maximum.at(color, dst[better], color[src[better]])
        frontier = np.unique(dst[better])
    return node_of[color]


def _cycle_entries(src: np.ndarray, dst: np.ndarray, n: int, entered: np.ndarray) -> np.ndarray:
    """One node from each strongly connected group that no other group leads to

    Prefers nodes that placed nodes already point to, then those with the most outgoing edges.
    """
    color = _ancestor_colors(src, dst, n)
    incoming = _adjacency(dst, n)
    member = np.zeros(n, dtype=bool)
    frontier = np.unique(color[src])
    member[frontier] = True
    while len(frontier):
        edges = incoming.of(frontier)
        sources = src[edges][color[src[edges]] == color[dst[edges]]]
        frontier = np.unique(sources[~member[sources]])
        member[frontier] = True
    blocked = np.zeros(n, dtype=bool)
    blocked[color[dst[member[dst] & ~(member[src] & (color[src] == color[dst]))]]] = True
    nodes = np.unique(np.concatenate([src, dst]))
    nodes = nodes[member[nodes] & ~blocked[color[nodes]]]
    surplus = np.bincount(src, minlength=n) - np.bincount(dst, minlength=n)
    ranked = nodes[np.lexsort((nodes, -surplus[nodes], ~entered[nodes], color[nodes]))]
    return ranked[np.unique(color[ranked], return_index=True)[1]]


def _distance_flips(src: np.ndarray, dst: np.ndarray, n: int, starts: np.ndarray) -> np.ndarray:
    distance, outgoing, frontier, step = np.full(n, n), _adjacency(src, n), starts, 0
    while len(frontier):
        distance[frontier] = step
        targets = dst[outgoing.of(frontier)]
        frontier, step = np.unique(targets[distance[targets] == n]), step + 1
    return distance[src] * n + src > distance[dst] * n + dst


def assign_levels(src: np.ndarray, dst: np.ndarray, n: int) -> Tuple[np.ndarray, np.ndarray]:
    """Longest-path level per node, and the edges flipped to break cycles

    Takes sources level by level. When only cycles are left, it enters each one at a single
    node and flips the edges into it; after CYCLE_ENTRY_ROUNDS of those, the rest is flipped
    by distance from the entry nodes.
    """
    outgoing, incoming = _adjacency(src, n), _adjacency(dst, n)
    level, waiting = np.zeros(n, dtype=np.int64), incoming.degree.copy()
    placed, entered, flipped = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool), np.zeros(len(src), dtype=bool)
    frontier, remaining, rounds = np.flatnonzero(waiting == 0), n, 0
    while remaining:
        if len(frontier) == 0:
            core = np.flatnonzero(~placed[src] & ~placed[dst] & ~flipped)
            frontier = _cycle_entries(src[core], dst[core], n, entered)
            rounds += 1
            if rounds > CYCLE_ENTRY_ROUNDS:
                flipped[core] = _distance_flips(src[core], dst[core], n, frontier)
                rest_src, rest_dst = _swap(src, dst, flipped)
                return assign_levels(rest_src, rest_dst, n)[0], flipped
            back = incoming.of(frontier)
            back = back[~placed[src[back]] & ~flipped[back]]
            flipped[back] = True
            np.maximum.at(level, src[back], level[dst[back]] + 1)
        placed[frontier] = True
        remaining -= len(frontier)
        edges = outgoing.of(frontier)
        edges = edges[~flipped[edges]]
        targets = dst[edges]
        np.maximum.at(level, targets, level[src[edges]] + 1)
        np.subtract.at(waiting, targets, 1)
        entered[targets] = True
        frontier = np.unique(targets[waiting[targets] == 0])
    return level, flipped


def _proper_layers(src: np.ndarray, dst: np.ndarray, level: np.ndarray, component: np.ndarray) -> _Layers:
    n, span = len(level), level[dst] - level[src]
    by_span = np.argsort(span, kind='stable')
    fits = np.cumsum(span[by_span] - 1) <= VIRTUAL_NODE_FACTOR * (n + len(src))
    kept = np.sort(by_span[fits])
    src, dst, span = src[kept], dst[kept], span[kept]
    ends = np.cumsum(span)
    first, last = ends - span, ends - 1
    edge = np.repeat(np.arange(len(src)), span)
    step = np.arange(len(edge)) - first[edge]
    virtual = np.ones(len(edge), dtype=bool)
    virtual[last] = False
    tail = np.empty(len(edge), dtype=np.int64)
    tail[virtual] = n + np.arange(int(virtual.sum()))
    tail[last] = dst
    head = np.roll(tail, 1)
    head[first] = src
    return _Layers(
        head, tail, 1.0 + (LONG_EDGE_WEIGHT - 1.0) * (span[edge] > 1),
        np.concatenate([level, (level[src][edge] + step + 1)[virtual]]),
        np.concatenate([component, component[src][edge][virtual]]))


def _tree_columns(layers: _Layers) -> np.ndarray:
    """Center each node over the leaves below it in a spanning forest, one column per leaf"""
    n = len(layers.level)
    parent = np.full(n + 1, n)
    by_dst = _adjacency(layers.dst, n)
    has_parent = np.flatnonzero(by_dst.degree)
    middle = by_dst.start[has_parent] + (by_dst.degree[has_parent] - 1) // 2
    parent[has_parent] = layers.src[by_dst.edges[middle]]

    is_leaf = np.ones(n + 1, dtype=np.int64)
    is_leaf[parent] = 0
    leaves, jump = is_leaf, parent.copy()
    leaves[n] = 0
    while (jump[:n] != n).any():
        leaves = leaves + np.bincount(jump[:n], weights=leaves[:n], minlength=n + 1).astype(np.int64)
        leaves[n] = 0
        jump = jump[jump]

    siblings = np.lexsort((np.arange(n), layers.component, parent[:n]))
    before = np.cumsum(leaves[siblings]) - leaves[siblings]
    family = parent[siblings]
    group_start = np.flatnonzero(np.r_[True, family[1:] != family[:-1]])
    offset = np.zeros(n + 1, dtype=np.int64)
    offset[siblings] = before - np.repeat(before[group_start], np.diff(np.r_[group_start, n]))
    jump = parent.copy()
    while (jump[:n] != n).any():
        offset = offset + offset[jump]
        jump = jump[jump]
    return offset[:n] + (leaves[:n] - 1) / 2.0


def count_crossings(src: np.ndarray, dst: np.ndarray, rank: np.ndarray) -> int:
    """Crossings between edges of a proper layering, given a level-major rank per node"""
    values = rank[dst][np.lexsort((rank[dst], rank[src]))]
    position, total = np.arange(len(values)), 0
    for bit in reversed(range(int(values.max(initial=0)).bit_length())):
        prefix, is_one = values >> (bit + 1), (values >> bit) & 1
        starts = np.flatnonzero(np.r_[True, prefix[1:] != prefix[:-1]])
        size = np.diff(np.r_[starts, len(values)])
        zeros = np.repeat(size - np.add.reduceat(is_one, starts), size)
        first, ones_before = np.repeat(starts, size), np.cumsum(is_one) - is_one
        ones_before = ones_before - ones_before[first]
        total += int(ones_before[is_one == 0].sum())
        partitioned = np.empty_like(values)
        partitioned[first + np.where(is_one == 1, zeros + ones_before, position - first - ones_before)] = values
        values = partitioned
    return total


def _level_slices(level: np.ndarray, depth: int) -> np.ndarray:
    return np.r_[0, np.cumsum(np.bincount(level, minlength=depth))]


def _incidence(layers: _Layers, depth: int) -> _Incidence:
    near, far = np.r_[layers.dst, layers.src], np.r_[layers.src, layers.dst]
    by_level = np.argsort(layers.level[near], kind='stable')
    near, far = near[by_level], far[by_level]
    return _Incidence(
        near, far, np.r_[layers.weight, layers.weight][by_level],
        layers.level[far] < layers.level[near], _level_slices(layers.level[near], depth))


def _order_levels(layers: _Layers, incidence: _Incidence, column: np.ndarray, depth: int) -> np.ndarray:
    """Nodes in level-major order, keeping the barycenter sweep with the fewest crossings"""
    near, far, _, above, edge_slices = incidence
    order, slices = np.lexsort((column, layers.level)), _level_slices(layers.level, depth)
    width = np.diff(slices)
    rank, seat = np.empty(len(order), dtype=np.int64), np.empty(len(order))
    rank[order] = np.arange(len(order))
    seat[order] = (rank[order] - np.repeat(slices[:-1], width) + 0.5) / np.repeat(width, width)
    best, fewest, stale = order.copy(), count_crossings(layers.src, layers.dst, rank), 0
    wide = np.flatnonzero(width > 1)
    for sweep in range(ORDER_SWEEPS):
        if fewest == 0 or stale == STALE_SWEEPS:
            break
        downward = sweep % 2 == 0
        weight = np.where(above == downward, 1.0, TRAILING_SIDE_WEIGHT)
        for lev in (wide if downward else wide[::-1]):
            nodes, edges = order[slices[lev]:slices[lev + 1]], slice(edge_slices[lev], edge_slices[lev + 1])
            pull = _mean_by(rank[near[edges]] - slices[lev], seat[far[edges]], weight[edges], seat[nodes])
            nodes = nodes[np.argsort(pull + 2.0 * layers.component[nodes], kind='stable')]
            order[slices[lev]:slices[lev + 1]] = nodes
            rank[nodes] = np.arange(slices[lev], slices[lev + 1])
            seat[nodes] = (np.arange(len(nodes)) + 0.5) / len(nodes)
        crossings = count_crossings(layers.src, layers.dst, rank)
        stale += 1
        if crossings < fewest:
            best, fewest, stale = order.copy(), crossings, 0
    return best


def _mean_by(group: np.ndarray, values: np.ndarray, weight: np.ndarray, default: np.ndarray) -> np.ndarray:
    total = np.bincount(group, weights=weight, minlength=len(default))
    summed = np.bincount(group, weights=weight * values, minlength=len(default))
    return np.where(total > 0, summed / np.where(total > 0, total, 1.0), default)


def _place(layers: _Layers, incidence: _Incidence, column: np.ndarray, order: np.ndarray, depth: int) -> np.ndarray:
    """Pull nodes toward their neighbors while keeping their order and unit spacing"""
    near, far, weight, above, edge_slices = incidence
    slices = _level_slices(layers.level, depth)
    x, seat = np.empty(len(order)), np.empty(len(order), dtype=np.int64)
    x[order] = column[np.lexsort((column, layers.level))]
    seat[order] = np.arange(len(order)) - np.repeat(slices[:-1], np.diff(slices))
    for sweep in range(PLACEMENT_SWEEPS):
        downward, settle = sweep % 2 == 0, sweep >= PLACEMENT_SWEEPS - 2
        used = weight * (settle | (above == downward))
        for lev in (range(depth) if downward else reversed(range(depth))):
            nodes, edges = order[slices[lev]:slices[lev + 1]], slice(edge_slices[lev], edge_slices[lev + 1])
            wish = _mean_by(seat[near[edges]], x[far[edges]], used[edges], x[nodes]) - np.arange(len(nodes))
            highest_before = np.maximum.accumulate(wish)
            lowest_after = np.minimum.accumulate(wish[::-1])[::-1]
            x[nodes] = (highest_before + lowest_after) / 2.0 + np.arange(len(nodes))
    return x


def _pack_components(x: np.ndarray, component: np.ndarray) -> np.ndarray:
    count = int(component.max()) + 1
    left, right = np.full(count, np.inf), np.full(count, -np.inf)
    np.minimum.at(left, component, x)
    np.maximum.at(right, component, x)
    shift = np.r_[0.0, np.cumsum(right - left + 1.0)[:-1]] - left
    return x + shift[component]


def layered_layout(src: np.ndarray, dst: np.ndarray, n: int, root: Optional[int] = None) -> LayeredLayout:
    """Levels and x positions for nodes 0..n-1

    Nodes that share a level are at least 1 apart, and components sit side by side.

    :param src: source node index of each edge
    :param dst: destination node index of each edge
    :param n: node count
    :param root: node to put alone on level 0 of its component
    """
    if n == 0:
        return LayeredLayout(np.zeros(0, dtype=np.int64), np.zeros(0))
    src, dst = _unique_edges(src.astype(np.int64), dst.astype(np.int64), n)
    if root is not None:
        src, dst = _swap(src, dst, _root_flips(src, dst, n, root))
    level, flipped = assign_levels(src, dst, n)
    src, dst = _unique_edges(*_swap(src, dst, flipped), n)
    layers = _proper_layers(src, dst, level, _components(src, dst, n))
    column = _tree_columns(layers)
    if len(layers.dst) == len(np.unique(layers.dst)):
        return LayeredLayout(level, column[:n])
    depth = int(level.max()) + 1
    incidence = _incidence(layers, depth)
    order = _order_levels(layers, incidence, column, depth)
    x = _place(layers, incidence, column, order, depth)
    return LayeredLayout(level, _pack_components(x[:n], layers.component[:n]))


def has_cycle(src: np.ndarray, dst: np.ndarray, n: int) -> bool:
    if (src == dst).any():
        return True
    waiting, outgoing = np.bincount(dst, minlength=n), _adjacency(src, n)
    frontier, remaining = np.flatnonzero(waiting == 0), n
    while len(frontier):
        remaining -= len(frontier)
        targets = dst[outgoing.of(frontier)]
        np.subtract.at(waiting, targets, 1)
        frontier = np.unique(targets[waiting[targets] == 0])
    return remaining > 0
