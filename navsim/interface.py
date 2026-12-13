"""Versioned JSON contract for external callers (e.g. a GPS-IMU sensor-fusion module).

`handle_plan_request(dict) -> dict` never raises on bad input; it returns status
`invalid_request` with an `errors` list. Schemas live in `schemas/*.v1.json`.
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np

from .astar import HEURISTICS
from .config import ALGORITHMS, Cell, MovementConfig
from .environment import GridMap
from .path_planner import plan_path

SCHEMA_VERSION = "1.0.0"
SUPPORTED_MAJOR = 1
MAX_CELLS = 4_000_000  # guards against accidental huge payloads


class ContractError(ValueError):
    def __init__(self, errors: list[str]):
        super().__init__("; ".join(errors))
        self.errors = errors


def _check_version(obj: dict, where: str, errors: list[str]) -> None:
    v = obj.get("schema_version")
    if not isinstance(v, str):
        errors.append(f"{where}.schema_version is required (string)")
        return
    try:
        major = int(v.split(".")[0])
    except ValueError:
        errors.append(f"{where}.schema_version {v!r} is not semantic")
        return
    if major != SUPPORTED_MAJOR:
        errors.append(f"{where}.schema_version {v} unsupported; expected {SUPPORTED_MAJOR}.x")


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _cell(v: Any, name: str, errors: list[str]) -> Cell | None:
    if (
        isinstance(v, list)
        and len(v) == 2
        and all(isinstance(x, int) and not isinstance(x, bool) for x in v)
    ):
        return (v[0], v[1])
    errors.append(f"{name} must be [row, col] integers")
    return None


def parse_grid(spec: Any, errors: list[str]) -> tuple[GridMap | None, float, tuple[float, float]]:
    """occupancy_grid: {width, height, data: rows of 0/1, resolution?: m/cell, origin?: [x, y]}"""
    if not isinstance(spec, dict):
        errors.append("occupancy_grid must be an object")
        return None, 1.0, (0.0, 0.0)
    w, h, data = spec.get("width"), spec.get("height"), spec.get("data")
    res = spec.get("resolution", 1.0)
    origin = spec.get("origin", [0.0, 0.0])
    if not (type(w) is int and type(h) is int and w > 0 and h > 0):
        errors.append("occupancy_grid.width/height must be positive integers")
        return None, 1.0, (0.0, 0.0)
    if w * h > MAX_CELLS:
        errors.append(f"occupancy_grid has {w * h} cells; limit is {MAX_CELLS}")
        return None, 1.0, (0.0, 0.0)
    if not (_is_number(res) and res > 0):
        errors.append("occupancy_grid.resolution must be a positive number")
    if not (isinstance(origin, list) and len(origin) == 2 and all(_is_number(o) for o in origin)):
        errors.append("occupancy_grid.origin must be [x, y] numbers")
        origin = [0.0, 0.0]
    if not (isinstance(data, list) and len(data) == h and all(isinstance(r, list) and len(r) == w for r in data)):
        errors.append(f"occupancy_grid.data must be {h} rows of {w} values")
        return None, 1.0, (0.0, 0.0)
    if not all(type(v) is int and v in (0, 1) for row in data for v in row):
        errors.append("occupancy_grid.data values must be 0 (free) or 1 (occupied)")
        return None, 1.0, (0.0, 0.0)
    return GridMap(np.array(data, dtype=np.uint8)), float(res), (float(origin[0]), float(origin[1]))


def estimate_to_cell(
    est: Any, resolution: float, origin: tuple[float, float], errors: list[str]
) -> Cell | None:
    """Map a position estimate (metres, map frame) to a grid cell.

    col = floor((x - origin_x) / resolution), row = floor((y - origin_y) / resolution).
    The cell is not checked for bounds/occupancy here; the planner reports invalid_start.
    """
    if not isinstance(est, dict):
        errors.append("estimated_position must be an object")
        return None
    n = len(errors)
    _check_version(est, "estimated_position", errors)
    if est.get("frame", "map") != "map":
        errors.append("estimated_position.frame must be 'map'")
    if not (_is_number(est.get("x")) and _is_number(est.get("y"))):
        errors.append("estimated_position.x/y must be finite numbers (metres)")
    cov = est.get("covariance")
    if cov is not None and not (
        isinstance(cov, list) and len(cov) == 2
        and all(isinstance(r, list) and len(r) == 2 and all(_is_number(v) for v in r) for r in cov)
    ):
        errors.append("estimated_position.covariance must be a 2x2 numeric matrix")
    if len(errors) > n:
        return None
    col = math.floor((est["x"] - origin[0]) / resolution)
    row = math.floor((est["y"] - origin[1]) / resolution)
    return (row, col)


def position_std_cells(est: dict, resolution: float) -> float | None:
    """Largest 1-sigma axis of the estimate covariance, in cells."""
    cov = est.get("covariance") if isinstance(est, dict) else None
    if cov is None:
        return None
    eig = np.linalg.eigvalsh(np.array(cov, dtype=float))
    return float(math.sqrt(max(float(eig.max()), 0.0)) / resolution)


def _response(status: str, **kw: Any) -> dict[str, Any]:
    base = {
        "schema_version": SCHEMA_VERSION,
        "status": status,
        "algorithm": None,
        "start": None,
        "goal": None,
        "start_source": None,
        "path": [],
        "path_length": None,
        "planning_time_ms": None,
        "expanded_nodes": 0,
        "visited_nodes": 0,
        "message": "",
        "errors": [],
    }
    base.update(kw)
    return base


def handle_plan_request(req: Any) -> dict[str, Any]:
    errors: list[str] = []
    if not isinstance(req, dict):
        return _response("invalid_request", errors=["request must be a JSON object"])
    _check_version(req, "request", errors)
    unknown = set(req) - {"schema_version", "occupancy_grid", "start", "goal", "estimated_position",
                          "movement", "algorithm", "heuristic"}
    if unknown:
        errors.append(f"unknown request keys: {sorted(unknown)}")

    algorithm = req.get("algorithm", "astar")
    if algorithm not in ALGORITHMS:
        errors.append(f"algorithm must be one of {list(ALGORITHMS)}")
    heuristic = req.get("heuristic")
    if heuristic is not None and heuristic not in HEURISTICS:
        errors.append(f"heuristic must be one of {list(HEURISTICS)}")
    try:
        movement = MovementConfig.from_dict(req.get("movement"))
    except (ValueError, TypeError) as exc:
        errors.append(f"movement: {exc}")
        movement = MovementConfig()
    if heuristic == "manhattan" and movement.diagonal:
        errors.append("heuristic 'manhattan' is not admissible with diagonal movement")

    grid, resolution, origin = parse_grid(req.get("occupancy_grid"), errors)
    goal = _cell(req.get("goal"), "goal", errors)

    std_cells = None
    if "estimated_position" in req:
        start = estimate_to_cell(req["estimated_position"], resolution, origin, errors)
        start_source = "estimated_position"
        if start is not None:
            std_cells = position_std_cells(req["estimated_position"], resolution)
    elif "start" in req:
        start = _cell(req["start"], "start", errors)
        start_source = "request"
    else:
        errors.append("either start or estimated_position is required")
        start, start_source = None, None

    if errors or grid is None:
        return _response("invalid_request", errors=errors)

    result = plan_path(grid, start, goal, algorithm, movement, heuristic)
    extra = {"position_std_cells": std_cells} if std_cells is not None else {}
    return _response(
        result.status.value,
        algorithm=algorithm,
        start=list(start),
        goal=list(goal),
        start_source=start_source,
        path=[list(c) for c in result.path],
        path_length=result.path_length,
        planning_time_ms=round(result.planning_time_ms, 4),
        expanded_nodes=result.expanded_nodes,
        visited_nodes=result.visited_nodes,
        message=result.message,
        **extra,
    )


def handle_plan_json(text: str) -> str:
    try:
        req = json.loads(text)
    except json.JSONDecodeError as exc:
        return json.dumps(_response("invalid_request", errors=[f"invalid JSON: {exc}"]))
    return json.dumps(handle_plan_request(req))


def build_request(
    grid: GridMap, goal: Cell, start: Cell | None = None, estimated_position: dict | None = None,
    algorithm: str = "astar", movement: MovementConfig | None = None,
    resolution: float = 1.0, origin: tuple[float, float] = (0.0, 0.0),
) -> dict[str, Any]:
    req: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "occupancy_grid": {"width": grid.width, "height": grid.height, "resolution": resolution,
                           "origin": list(origin), "data": grid.to_list()},
        "goal": list(goal),
        "algorithm": algorithm,
        "movement": (movement or MovementConfig()).to_dict(),
    }
    if start is not None:
        req["start"] = list(start)
    if estimated_position is not None:
        req["estimated_position"] = estimated_position
    return req
