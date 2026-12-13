"""Shared search types. Algorithms work on any graph exposing `neighbors(node)`."""

from __future__ import annotations

import math
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol

Node = Hashable


# Improvements smaller than this (relative) are float noise from summing 1 and sqrt(2) in different
# orders; treating them as ties avoids spurious re-expansions without changing optimal costs.
REL_EPS = 1e-12


def improves(new: float, old: float | None) -> bool:
    return old is None or new < old - REL_EPS * max(1.0, old)


class Graph(Protocol):
    def neighbors(self, node: Node) -> Sequence[tuple[Node, float]]: ...


@dataclass
class SearchResult:
    """found: goal reached. expanded: nodes popped and whose successors were generated
    (re-expansions included, goal excluded). visited: distinct nodes that received a cost.
    pushes: priority-queue insertions."""

    path: list[Node]
    cost: float
    expanded: int
    visited: int
    pushes: int
    expansion_order: list[Node] | None = field(default=None, repr=False)

    @property
    def found(self) -> bool:
        return bool(self.path)


def reconstruct_path(parent: Mapping[Node, Node | None], goal: Node) -> list[Node]:
    path = [goal]
    node = parent[goal]
    while node is not None:
        path.append(node)
        node = parent[node]
    path.reverse()
    return path


def not_found(expanded: int, visited: int, pushes: int, order: list | None) -> SearchResult:
    return SearchResult([], math.inf, expanded, visited, pushes, order)


class DictGraph:
    """Explicit weighted directed graph: {node: {neighbor: cost}}. Costs must be >= 0."""

    def __init__(self, edges: Mapping[Node, Mapping[Node, float]]):
        self._adj: dict[Node, list[tuple[Node, float]]] = {}
        for u, nbrs in edges.items():
            self._adj.setdefault(u, [])
            for v, w in nbrs.items():
                if w < 0 or math.isnan(w):
                    raise ValueError(f"edge {u}->{v} has invalid cost {w}")
                self._adj[u].append((v, float(w)))
                self._adj.setdefault(v, [])

    def neighbors(self, node: Node) -> list[tuple[Node, float]]:
        return self._adj.get(node, [])

    def nodes(self) -> list[Node]:
        return list(self._adj)
