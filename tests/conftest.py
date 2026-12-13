import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from navsim.config import MovementConfig  # noqa: E402

SQRT2 = math.sqrt(2.0)

MOVEMENTS = [
    MovementConfig(diagonal=False),
    MovementConfig(diagonal=True, corner_cutting=False),
    MovementConfig(diagonal=True, corner_cutting=True),
]


def reference_costs(grid, start, movement):
    """Bellman-Ford over cells with its own neighbour rules: an implementation independent of
    GridGraph, A* and Dijkstra. Returns {cell: optimal cost} for reachable cells."""
    h, w = grid.shape
    occ = grid.occupancy

    def free(r, c):
        return 0 <= r < h and 0 <= c < w and not occ[r, c]

    edges = []
    for r in range(h):
        for c in range(w):
            if not free(r, c):
                continue
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if (dr, dc) == (0, 0) or not free(r + dr, c + dc):
                        continue
                    if dr and dc:
                        if not movement.diagonal:
                            continue
                        a, b = free(r + dr, c), free(r, c + dc)
                        if not ((a or b) if movement.corner_cutting else (a and b)):
                            continue
                        edges.append(((r, c), (r + dr, c + dc), SQRT2))
                    else:
                        edges.append(((r, c), (r + dr, c + dc), 1.0))
    dist = {start: 0.0}
    for _ in range(h * w):
        changed = False
        for u, v, cost in edges:
            if u in dist and dist[u] + cost < dist.get(v, math.inf) - 1e-12:
                dist[v] = dist[u] + cost
                changed = True
        if not changed:
            break
    return dist


@pytest.fixture(scope="session")
def root() -> Path:
    return ROOT
