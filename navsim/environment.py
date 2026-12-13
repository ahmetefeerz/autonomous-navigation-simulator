"""Occupancy grid, scenario generation, grid graph and path validation."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from .config import Cell, EnvironmentConfig, MovementConfig

SQRT2 = math.sqrt(2.0)


class InvalidCellError(ValueError):
    """A coordinate is out of bounds or occupied."""


class GridMap:
    """2-D occupancy grid. Cells are (row, col); True / 1 means occupied."""

    def __init__(self, occupancy: np.ndarray | Sequence[Sequence[int]]):
        arr = np.asarray(occupancy)
        if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
            raise ValueError(f"occupancy must be a non-empty 2-D array, got shape {arr.shape}")
        if arr.dtype != bool:
            if not np.issubdtype(arr.dtype, np.integer) or not np.isin(arr, (0, 1)).all():
                raise ValueError("occupancy values must be 0 (free) or 1 (occupied)")
        self._occ = arr.astype(bool, copy=True)
        self.height, self.width = self._occ.shape

    @property
    def occupancy(self) -> np.ndarray:
        view = self._occ.view()
        view.flags.writeable = False
        return view

    @property
    def shape(self) -> tuple[int, int]:
        return self.height, self.width

    def density(self) -> float:
        return float(self._occ.mean())

    def in_bounds(self, cell: Cell) -> bool:
        r, c = cell
        return 0 <= r < self.height and 0 <= c < self.width

    def is_free(self, cell: Cell) -> bool:
        return self.in_bounds(cell) and not self._occ[cell[0], cell[1]]

    def check_cell(self, cell: object, name: str) -> Cell:
        """Return a validated free cell or raise InvalidCellError."""
        if (
            not isinstance(cell, (tuple, list))
            or len(cell) != 2
            or not all(isinstance(v, (int, np.integer)) and not isinstance(v, bool) for v in cell)
        ):
            raise InvalidCellError(f"{name} must be (row, col) integers, got {cell!r}")
        cell = (int(cell[0]), int(cell[1]))
        if not self.in_bounds(cell):
            raise InvalidCellError(f"{name} {cell} is outside the {self.height}x{self.width} grid")
        if self._occ[cell]:
            raise InvalidCellError(f"{name} {cell} is occupied")
        return cell

    def set_occupied(self, cell: Cell, occupied: bool = True) -> None:
        if not self.in_bounds(cell):
            raise InvalidCellError(f"{cell} is outside the grid")
        self._occ[cell] = occupied

    def free_cells(self) -> np.ndarray:
        return np.argwhere(~self._occ)

    def copy(self) -> GridMap:
        return GridMap(self._occ)

    def to_list(self) -> list[list[int]]:
        return self._occ.astype(np.uint8).tolist()

    @classmethod
    def empty(cls, height: int, width: int) -> GridMap:
        return cls(np.zeros((height, width), dtype=bool))

    @classmethod
    def from_strings(cls, rows: Iterable[str]) -> GridMap:
        """'#' = obstacle, anything else free. Handy for tests and examples."""
        return cls(np.array([[ch == "#" for ch in row] for row in rows], dtype=bool))

    @classmethod
    def random(cls, height: int, width: int, density: float, rng: np.random.Generator) -> GridMap:
        """Each cell is occupied independently with probability `density`."""
        if not 0.0 <= density < 1.0:
            raise ValueError("density must be in [0, 1)")
        return cls(rng.random((height, width)) < density)


@dataclass(frozen=True)
class Scenario:
    grid: GridMap
    start: Cell
    goal: Cell
    seed: int


def make_scenario(cfg: EnvironmentConfig, rng: np.random.Generator | None = None) -> Scenario:
    """Build a reproducible scenario. Given start/goal cells are cleared; missing ones are sampled
    from free cells at least `min_start_goal_fraction * diagonal` apart."""
    rng = rng if rng is not None else np.random.default_rng(cfg.seed)
    grid = GridMap.random(cfg.height, cfg.width, cfg.obstacle_density, rng)
    for name in ("start", "goal"):
        cell = getattr(cfg, name)
        if cell is not None:
            if not grid.in_bounds(cell):
                raise InvalidCellError(f"{name} {cell} is outside the {cfg.height}x{cfg.width} grid")
            grid.set_occupied(cell, False)
    start, goal = cfg.start, cfg.goal
    if start is None or goal is None:
        free = grid.free_cells()
        if len(free) < 2:
            raise ValueError("not enough free cells to place start and goal")
        min_dist = cfg.min_start_goal_fraction * math.hypot(cfg.height - 1, cfg.width - 1)
        for _ in range(1000):
            s = tuple(int(v) for v in free[rng.integers(len(free))]) if start is None else start
            g = tuple(int(v) for v in free[rng.integers(len(free))]) if goal is None else goal
            if s != g and math.dist(s, g) >= min_dist:
                start, goal = s, g
                break
        else:
            raise ValueError("could not place start/goal; lower min_start_goal_fraction")
    if start == goal and (cfg.start is None or cfg.goal is None):
        raise ValueError("start and goal collapsed to the same cell")
    return Scenario(grid=grid, start=start, goal=goal, seed=cfg.seed)


def is_valid_move(grid: GridMap, a: Cell, b: Cell, movement: MovementConfig) -> bool:
    """Check a single step a -> b under the movement rules."""
    if not (grid.is_free(a) and grid.is_free(b)):
        return False
    dr, dc = b[0] - a[0], b[1] - a[1]
    if abs(dr) + abs(dc) == 1:
        return True
    if abs(dr) == 1 and abs(dc) == 1 and movement.diagonal:
        side1 = grid.is_free((a[0] + dr, a[1]))
        side2 = grid.is_free((a[0], a[1] + dc))
        return (side1 or side2) if movement.corner_cutting else (side1 and side2)
    return False


def step_cost(a: Cell, b: Cell) -> float:
    return SQRT2 if a[0] != b[0] and a[1] != b[1] else 1.0


def path_cost(path: Sequence[Cell]) -> float:
    return sum(step_cost(a, b) for a, b in zip(path, path[1:]))


def validate_path(
    grid: GridMap, path: Sequence[Cell], start: Cell, goal: Cell, movement: MovementConfig
) -> list[str]:
    """Return a list of problems; empty means the path is valid."""
    if not path:
        return ["path is empty"]
    errors = []
    if tuple(path[0]) != tuple(start):
        errors.append(f"path starts at {path[0]}, expected {start}")
    if tuple(path[-1]) != tuple(goal):
        errors.append(f"path ends at {path[-1]}, expected {goal}")
    for cell in path:
        if not grid.is_free(tuple(cell)):
            errors.append(f"cell {cell} is blocked or out of bounds")
    for a, b in zip(path, path[1:]):
        if not is_valid_move(grid, tuple(a), tuple(b), movement):
            errors.append(f"illegal move {a} -> {b}")
    return errors


class GridGraph:
    """Implicit graph over a GridMap using flat indices (row * width + col) for speed."""

    def __init__(self, grid: GridMap, movement: MovementConfig):
        self.width = grid.width
        self.height = grid.height
        self.diagonal = movement.diagonal
        self.corner_cutting = movement.corner_cutting
        self._blocked = grid.occupancy.ravel().tolist()

    def index(self, cell: Cell) -> int:
        return cell[0] * self.width + cell[1]

    def cell(self, idx: int) -> Cell:
        return divmod(idx, self.width)

    def neighbors(self, idx: int) -> list[tuple[int, float]]:
        w, b = self.width, self._blocked
        r, c = divmod(idx, w)
        has_up, has_down, has_left, has_right = r > 0, r < self.height - 1, c > 0, c < w - 1
        up = has_up and not b[idx - w]
        down = has_down and not b[idx + w]
        left = has_left and not b[idx - 1]
        right = has_right and not b[idx + 1]
        out = []
        if up:
            out.append((idx - w, 1.0))
        if down:
            out.append((idx + w, 1.0))
        if left:
            out.append((idx - 1, 1.0))
        if right:
            out.append((idx + 1, 1.0))
        if self.diagonal:
            cut = self.corner_cutting
            for in_bounds, side_a, side_b, j in (
                (has_up and has_left, up, left, idx - w - 1),
                (has_up and has_right, up, right, idx - w + 1),
                (has_down and has_left, down, left, idx + w - 1),
                (has_down and has_right, down, right, idx + w + 1),
            ):
                if in_bounds and not b[j] and ((side_a or side_b) if cut else (side_a and side_b)):
                    out.append((j, SQRT2))
        return out
