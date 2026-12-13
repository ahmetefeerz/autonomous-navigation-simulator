"""Grid-level planning API shared by the CLI, benchmark, dynamic simulator and JSON interface."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from enum import Enum

from .astar import astar, default_heuristic, grid_heuristic, is_admissible
from .config import ALGORITHMS, Cell, MovementConfig
from .dijkstra import dijkstra
from .environment import GridGraph, GridMap, InvalidCellError
from .search import SearchResult

log = logging.getLogger(__name__)


class PlanStatus(str, Enum):
    SUCCESS = "success"
    NO_PATH = "no_path"
    INVALID_START = "invalid_start"
    INVALID_GOAL = "invalid_goal"


@dataclass
class PlanResult:
    status: PlanStatus
    algorithm: str
    path: list[Cell] = field(default_factory=list)
    path_length: float | None = None  # sum of step costs (1 or sqrt 2)
    planning_time_ms: float = 0.0  # search only; excludes O(N) grid-to-graph conversion
    expanded_nodes: int = 0
    visited_nodes: int = 0
    message: str = ""
    expansion_order: list[Cell] | None = None

    @property
    def ok(self) -> bool:
        return self.status is PlanStatus.SUCCESS


def run_search(
    graph: GridGraph,
    start: Cell,
    goal: Cell,
    algorithm: str,
    heuristic: str | None = None,
    record_expansion: bool = False,
) -> SearchResult:
    """Run one algorithm on a prepared graph (cells already validated)."""
    s, g = graph.index(start), graph.index(goal)
    if algorithm == "astar":
        h = grid_heuristic(heuristic or default_heuristic(graph.diagonal), g, graph.width)
        return astar(graph, s, g, h, record_expansion)
    if algorithm == "dijkstra":
        return dijkstra(graph, s, g, record_expansion)
    raise ValueError(f"unknown algorithm {algorithm!r}; expected one of {ALGORITHMS}")


def plan_path(
    grid: GridMap,
    start: Cell,
    goal: Cell,
    algorithm: str = "astar",
    movement: MovementConfig | None = None,
    heuristic: str | None = None,
    record_expansion: bool = False,
    graph: GridGraph | None = None,
) -> PlanResult:
    """Plan on an occupancy grid. Bad coordinates yield an invalid_* status; a bad algorithm or
    inadmissible heuristic raises ValueError (programming error, not a runtime condition)."""
    movement = movement or MovementConfig()
    if algorithm not in ALGORITHMS:
        raise ValueError(f"unknown algorithm {algorithm!r}; expected one of {ALGORITHMS}")
    if heuristic is not None and not is_admissible(heuristic, movement.diagonal):
        raise ValueError(f"heuristic {heuristic!r} is not admissible with diagonal movement")

    try:
        start = grid.check_cell(start, "start")
    except InvalidCellError as exc:
        return PlanResult(PlanStatus.INVALID_START, algorithm, message=str(exc))
    try:
        goal = grid.check_cell(goal, "goal")
    except InvalidCellError as exc:
        return PlanResult(PlanStatus.INVALID_GOAL, algorithm, message=str(exc))

    graph = graph or GridGraph(grid, movement)
    t0 = time.perf_counter()
    res = run_search(graph, start, goal, algorithm, heuristic, record_expansion)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    order = [graph.cell(i) for i in res.expansion_order] if res.expansion_order is not None else None
    result = PlanResult(
        status=PlanStatus.SUCCESS if res.found else PlanStatus.NO_PATH,
        algorithm=algorithm,
        path=[graph.cell(i) for i in res.path],
        path_length=res.cost if res.found else None,
        planning_time_ms=elapsed_ms,
        expanded_nodes=res.expanded,
        visited_nodes=res.visited,
        message="" if res.found else "goal is not reachable from start",
        expansion_order=order,
    )
    log.debug(
        "planned",
        extra={"fields": {"algorithm": algorithm, "status": result.status.value,
                          "time_ms": round(elapsed_ms, 3), "expanded": res.expanded}},
    )
    return result
