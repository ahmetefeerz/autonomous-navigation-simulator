"""A* search with a binary heap and lazy deletion."""

from __future__ import annotations

import math
from collections.abc import Callable
from heapq import heappop, heappush

from .search import Graph, Node, SearchResult, improves, not_found, reconstruct_path

Heuristic = Callable[[Node], float]
F_DIGITS = 9  # cost error from rounding the queue key is below 1e-9


def astar(
    graph: Graph, start: Node, goal: Node, heuristic: Heuristic, record_expansion: bool = False
) -> SearchResult:
    """Optimal for admissible heuristics. Closed nodes are reopened if a cheaper path appears,
    which never happens with a consistent heuristic (all grid heuristics here are consistent)."""
    g: dict[Node, float] = {start: 0.0}
    parent: dict[Node, Node | None] = {start: None}
    h0 = heuristic(start)
    # (f, h, tie, g, node): equal f prefers smaller h, i.e. nodes nearer the goal.
    heap = [(h0, h0, 0, 0.0, start)]
    pushes = 1
    expanded = 0
    order: list[Node] | None = [] if record_expansion else None
    neighbors = graph.neighbors

    while heap:
        _, _, _, gn, node = heappop(heap)
        if gn > g[node]:
            continue  # stale entry
        if node == goal:
            return SearchResult(reconstruct_path(parent, goal), gn, expanded, len(g), pushes, order)
        expanded += 1
        if order is not None:
            order.append(node)
        for nbr, cost in neighbors(node):
            ng = gn + cost
            old = g.get(nbr)
            if improves(ng, old):
                g[nbr] = ng
                parent[nbr] = node
                hn = heuristic(nbr)
                pushes += 1
                # Quantised f: equal-f nodes must tie exactly so the h tie-break applies;
                # raw float sums differ in the last bit and scatter the search on open grids.
                heappush(heap, (round(ng + hn, F_DIGITS), hn, pushes, ng, nbr))
    return not_found(expanded, len(g), pushes, order)


# Grid heuristics over flat indices. 4-connected unit cost: Manhattan is exact on empty grids.
# 8-connected with diagonal sqrt(2): octile is exact on empty grids. Both are consistent.


def grid_heuristic(name: str, goal_idx: int, width: int) -> Heuristic:
    gr, gc = divmod(goal_idx, width)
    if name == "zero":
        return lambda idx: 0.0
    if name == "manhattan":

        def h(idx: int) -> float:
            r, c = divmod(idx, width)
            return float(abs(r - gr) + abs(c - gc))

    elif name == "octile":
        k = math.sqrt(2.0) - 2.0

        def h(idx: int) -> float:
            r, c = divmod(idx, width)
            dr, dc = abs(r - gr), abs(c - gc)
            return dr + dc + k * min(dr, dc)

    elif name == "euclidean":

        def h(idx: int) -> float:
            r, c = divmod(idx, width)
            return math.hypot(r - gr, c - gc)

    else:
        raise ValueError(f"unknown heuristic {name!r}")
    return h


HEURISTICS = ("manhattan", "octile", "euclidean", "zero")


def default_heuristic(diagonal: bool) -> str:
    return "octile" if diagonal else "manhattan"


def is_admissible(name: str, diagonal: bool) -> bool:
    # Manhattan overestimates diagonal moves (2 > sqrt(2)).
    return not (name == "manhattan" and diagonal)
