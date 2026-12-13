"""Dijkstra's shortest-path search with a binary heap and lazy deletion."""

from __future__ import annotations

from heapq import heappop, heappush

from .search import Graph, Node, SearchResult, improves, not_found, reconstruct_path


def dijkstra(graph: Graph, start: Node, goal: Node, record_expansion: bool = False) -> SearchResult:
    """Uniform-cost search; stops when the goal is popped. Requires non-negative edge costs."""
    dist: dict[Node, float] = {start: 0.0}
    parent: dict[Node, Node | None] = {start: None}
    heap = [(0.0, 0, start)]
    pushes = 1
    expanded = 0
    order: list[Node] | None = [] if record_expansion else None
    neighbors = graph.neighbors

    while heap:
        d, _, node = heappop(heap)
        if d > dist[node]:
            continue  # stale entry
        if node == goal:
            return SearchResult(reconstruct_path(parent, goal), d, expanded, len(dist), pushes, order)
        expanded += 1
        if order is not None:
            order.append(node)
        for nbr, cost in neighbors(node):
            nd = d + cost
            old = dist.get(nbr)
            if improves(nd, old):
                dist[nbr] = nd
                parent[nbr] = node
                pushes += 1
                heappush(heap, (nd, pushes, nbr))
    return not_found(expanded, len(dist), pushes, order)
