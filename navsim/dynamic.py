"""Dynamic-obstacle extension: an agent follows its plan and replans when the route is blocked.

Model: discrete time, one grid move per step, the agent sees the full current map each step.
Obstacle events are applied at the start of a step, before the agent moves.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from .config import Cell, MovementConfig
from .environment import GridMap, is_valid_move, step_cost
from .path_planner import plan_path

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ObstacleEvent:
    step: int
    cell: Cell
    occupied: bool = True


class EventSource(Protocol):
    def events_at(
        self, step: int, grid: GridMap, position: Cell, route: Sequence[Cell]
    ) -> list[ObstacleEvent]: ...

    def has_future_events(self, step: int) -> bool: ...


class ScheduledEvents:
    """Fixed list of events (e.g. from a scenario file)."""

    def __init__(self, events: Sequence[ObstacleEvent]):
        self._by_step: dict[int, list[ObstacleEvent]] = {}
        for ev in events:
            if ev.step < 0:
                raise ValueError("event step must be >= 0")
            self._by_step.setdefault(ev.step, []).append(ev)
        self._last = max(self._by_step, default=-1)

    def events_at(self, step, grid, position, route):
        return list(self._by_step.get(step, []))

    def has_future_events(self, step: int) -> bool:
        return step < self._last


class PathBlocker:
    """Every `every` steps, occupy a cell `lookahead` moves ahead on the agent's current route
    (never the goal). Deterministic for a given seed."""

    def __init__(self, every: int, lookahead: int, max_blocks: int, seed: int):
        if every <= 0 or lookahead <= 0 or max_blocks < 0:
            raise ValueError("every and lookahead must be > 0, max_blocks >= 0")
        self.every, self.lookahead, self.max_blocks = every, lookahead, max_blocks
        self._rng = np.random.default_rng(seed)
        self.placed = 0

    def events_at(self, step, grid, position, route):
        if step == 0 or step % self.every or self.placed >= self.max_blocks:
            return []
        ahead = list(route[1:-1])  # excludes current cell and goal
        if not ahead:
            return []
        k = min(self.lookahead, len(ahead)) - 1
        # Jitter by one cell so blocks do not always land at the same offset.
        k = int(np.clip(k + self._rng.integers(-1, 2), 0, len(ahead) - 1))
        self.placed += 1
        return [ObstacleEvent(step, ahead[k], True)]

    def has_future_events(self, step: int) -> bool:
        return False  # placed obstacles are never removed, so waiting cannot help


@dataclass
class ReplanRecord:
    step: int
    position: Cell
    reason: str
    success: bool
    planning_time_ms: float
    expanded_nodes: int
    new_path_length: float | None


@dataclass
class DynamicResult:
    status: str  # reached | no_path | blocked | max_steps
    trajectory: list[Cell]  # position at each time step (len == steps + 1)
    travelled_cost: float
    steps: int
    replans: list[ReplanRecord] = field(default_factory=list)
    applied_events: list[ObstacleEvent] = field(default_factory=list)
    skipped_events: list[ObstacleEvent] = field(default_factory=list)
    frames: list[dict] | None = None  # per-step snapshots for animation

    @property
    def replan_count(self) -> int:
        return sum(1 for r in self.replans if r.reason != "initial")


def _route_blocked(grid: GridMap, route: Sequence[Cell], movement: MovementConfig) -> bool:
    return any(not is_valid_move(grid, a, b, movement) for a, b in zip(route, route[1:]))


def simulate(
    grid: GridMap,
    start: Cell,
    goal: Cell,
    events: EventSource,
    algorithm: str = "astar",
    movement: MovementConfig | None = None,
    max_steps: int = 10_000,
    record_frames: bool = False,
) -> DynamicResult:
    movement = movement or MovementConfig()
    grid = grid.copy()  # never mutate the caller's map
    pos = start
    trajectory = [pos]
    result = DynamicResult("no_path", trajectory, 0.0, 0, frames=[] if record_frames else None)

    def replan(step: int, reason: str) -> list[Cell] | None:
        plan = plan_path(grid, pos, goal, algorithm, movement)
        result.replans.append(ReplanRecord(step, pos, reason, plan.ok, plan.planning_time_ms,
                                           plan.expanded_nodes, plan.path_length))
        log.info("replan", extra={"fields": {"step": step, "reason": reason, "ok": plan.ok,
                                             "time_ms": round(plan.planning_time_ms, 3)}})
        return plan.path if plan.ok else None

    route = replan(0, "initial")
    if route is None:
        return result

    step = 0
    while pos != goal:
        if step >= max_steps:
            result.status = "max_steps"
            break
        for ev in events.events_at(step, grid, pos, route):
            if ev.cell == pos or not grid.in_bounds(ev.cell):
                result.skipped_events.append(ev)
                continue
            grid.set_occupied(ev.cell, ev.occupied)
            result.applied_events.append(ev)

        waiting = len(route) == 1  # pos != goal here, so a 1-cell route means "waiting"
        if waiting or _route_blocked(grid, route, movement):
            new_route = replan(step, "retry_after_wait" if waiting else "route_blocked")
            if new_route is not None:
                route = new_route
            elif events.has_future_events(step):
                route = [pos]  # wait in place; scheduled removals may reopen a route
            else:
                result.status = "blocked"
                break

        if record_frames:
            result.frames.append({"step": step, "position": pos, "route": list(route),
                                  "occupancy": grid.occupancy.copy()})
        if len(route) > 1:
            nxt = route[1]
            result.travelled_cost += step_cost(pos, nxt)
            pos = nxt
            route = route[1:]
        trajectory.append(pos)  # one entry per time step; repeats mean waiting
        step += 1
    else:
        result.status = "reached"

    result.steps = step
    if record_frames:
        result.frames.append({"step": step, "position": pos, "route": list(route),
                              "occupancy": grid.occupancy.copy()})
    return result
