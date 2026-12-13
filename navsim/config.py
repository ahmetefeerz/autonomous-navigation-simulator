"""Typed, validated configuration loaded from JSON files."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

Cell = tuple[int, int]  # (row, col)

ALGORITHMS = ("astar", "dijkstra")


def _check_keys(cls: type, data: dict[str, Any]) -> None:
    if not isinstance(data, dict):
        raise ValueError(f"{cls.__name__}: expected an object, got {type(data).__name__}")
    allowed = {f.name for f in fields(cls)}
    unknown = set(data) - allowed
    if unknown:
        raise ValueError(f"{cls.__name__}: unknown keys {sorted(unknown)}")


def _as_cell(value: Any, name: str) -> Cell | None:
    if value is None:
        return None
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 2
        or not all(isinstance(v, int) and not isinstance(v, bool) for v in value)
    ):
        raise ValueError(f"{name} must be [row, col] integers, got {value!r}")
    return (value[0], value[1])


def _positive_int(value: Any, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _density(value: Any, name: str = "obstacle_density") -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not 0.0 <= value < 1.0:
        raise ValueError(f"{name} must be in [0, 1), got {value!r}")
    return float(value)


@dataclass(frozen=True)
class MovementConfig:
    """Grid motion model.

    diagonal: 8-connected moves (diagonal cost sqrt(2)); otherwise 4-connected.
    corner_cutting: if False, a diagonal move needs both adjacent orthogonal cells free.
        If True, one free orthogonal cell suffices; squeezing between two diagonal
        obstacles is never allowed.
    """

    diagonal: bool = True
    corner_cutting: bool = False

    def __post_init__(self) -> None:
        for name in ("diagonal", "corner_cutting"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"movement.{name} must be a boolean")

    @property
    def label(self) -> str:
        if not self.diagonal:
            return "4-conn"
        return "8-conn" + ("+cut" if self.corner_cutting else "")

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> MovementConfig:
        data = data or {}
        _check_keys(cls, data)
        return cls(**data)

    def to_dict(self) -> dict[str, bool]:
        return {"diagonal": self.diagonal, "corner_cutting": self.corner_cutting}


@dataclass(frozen=True)
class EnvironmentConfig:
    """Random scenario. Unset start/goal are sampled from free cells."""

    width: int = 40
    height: int = 30
    obstacle_density: float = 0.25
    seed: int = 0
    start: Cell | None = None
    goal: Cell | None = None
    min_start_goal_fraction: float = 0.5  # min Euclidean distance as fraction of the diagonal

    def __post_init__(self) -> None:
        _positive_int(self.width, "width")
        _positive_int(self.height, "height")
        object.__setattr__(self, "obstacle_density", _density(self.obstacle_density))
        if not isinstance(self.seed, int) or isinstance(self.seed, bool) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        object.__setattr__(self, "start", _as_cell(self.start, "start"))
        object.__setattr__(self, "goal", _as_cell(self.goal, "goal"))
        if not 0.0 <= self.min_start_goal_fraction < 1.0:
            raise ValueError("min_start_goal_fraction must be in [0, 1)")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EnvironmentConfig:
        _check_keys(cls, data)
        return cls(**data)


@dataclass(frozen=True)
class BenchmarkConfig:
    sizes: tuple[int, ...] = (32, 64, 128)
    densities: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4)
    movements: tuple[MovementConfig, ...] = (MovementConfig(False), MovementConfig(True))
    algorithms: tuple[str, ...] = ALGORITHMS
    scenarios_per_cell: int = 20
    repeats: int = 3
    seed: int = 2026
    measure_memory: bool = True
    min_start_goal_fraction: float = 0.5

    def __post_init__(self) -> None:
        object.__setattr__(self, "sizes", tuple(_positive_int(s, "sizes[]") for s in self.sizes))
        object.__setattr__(self, "densities", tuple(_density(d, "densities[]") for d in self.densities))
        _positive_int(self.scenarios_per_cell, "scenarios_per_cell")
        _positive_int(self.repeats, "repeats")
        for a in self.algorithms:
            if a not in ALGORITHMS:
                raise ValueError(f"unknown algorithm {a!r}; expected one of {ALGORITHMS}")
        if not (self.sizes and self.densities and self.movements and self.algorithms):
            raise ValueError("sizes, densities, movements and algorithms must be non-empty")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BenchmarkConfig:
        _check_keys(cls, data)
        data = dict(data)
        if "movements" in data:
            data["movements"] = tuple(MovementConfig.from_dict(m) for m in data["movements"])
        for key in ("sizes", "densities", "algorithms"):
            if key in data:
                data[key] = tuple(data[key])
        return cls(**data)


@dataclass(frozen=True)
class DynamicConfig:
    """Replanning scenario: a path blocker drops obstacles onto the current route."""

    environment: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    movement: MovementConfig = field(default_factory=MovementConfig)
    algorithm: str = "astar"
    block_every: int = 6  # steps between blocking events
    block_lookahead: int = 4  # cells ahead of the agent on the current route
    max_blocks: int = 5
    max_steps: int = 2000
    seed: int = 7

    def __post_init__(self) -> None:
        if self.algorithm not in ALGORITHMS:
            raise ValueError(f"unknown algorithm {self.algorithm!r}")
        for name in ("block_every", "block_lookahead", "max_steps"):
            _positive_int(getattr(self, name), name)
        if not isinstance(self.max_blocks, int) or self.max_blocks < 0:
            raise ValueError("max_blocks must be a non-negative integer")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DynamicConfig:
        _check_keys(cls, data)
        data = dict(data)
        if "environment" in data:
            data["environment"] = EnvironmentConfig.from_dict(data["environment"])
        if "movement" in data:
            data["movement"] = MovementConfig.from_dict(data["movement"])
        return cls(**data)


def load_json(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    try:
        with path.open(encoding="utf-8") as fh:
            data = json.load(fh)
    except FileNotFoundError:
        raise ValueError(f"config file not found: {path}") from None
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON in {path}: {exc}") from None
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top level must be an object")
    return data
