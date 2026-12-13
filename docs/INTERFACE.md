# navsim integration interface (contract v1.0.0)

The planner is exposed three ways, all backed by `navsim.path_planner.plan_path`:

| Entry point | Use |
|---|---|
| `navsim.plan_path(grid, start, goal, algorithm, movement)` | in-process Python API, returns `PlanResult` |
| `navsim.interface.handle_plan_request(dict) -> dict` | versioned JSON-compatible contract |
| `python main.py request <file or ->` | same contract over files / stdin |
| `python main.py health` | module health check (JSON, exit 0 = healthy) |

## Versioning

* Every request, response and position estimate carries `schema_version` (`MAJOR.MINOR.PATCH`).
* The planner accepts any `1.x.y`; another major version returns `status: invalid_request`.
* Adding optional fields bumps MINOR; removing or changing meaning of a field bumps MAJOR.
* JSON Schemas: [`schemas/plan_request.v1.json`](../schemas/plan_request.v1.json),
  [`schemas/plan_response.v1.json`](../schemas/plan_response.v1.json),
  [`schemas/position_estimate.v1.json`](../schemas/position_estimate.v1.json).
  The test suite validates real requests and responses against them.

## Request

```json
{
  "schema_version": "1.0.0",
  "occupancy_grid": {"width": 8, "height": 6, "resolution": 1.0, "origin": [0.0, 0.0],
                     "data": [[0, 0, 0, 0, 0, 0, 0, 0], "... height rows of width values; 1 = occupied"]},
  "start": [0, 0],
  "estimated_position": {"schema_version": "1.0.0", "frame": "map", "x": 0.6, "y": 0.4,
                         "covariance": [[0.09, 0.01], [0.01, 0.04]], "timestamp": 1734000000.0,
                         "source": "gps-imu-fusion"},
  "goal": [5, 7],
  "movement": {"diagonal": true, "corner_cutting": false},
  "algorithm": "astar",
  "heuristic": "octile"
}
```

* Cells are `[row, col]`, zero-based, row 0 at the top of `data`.
* Exactly one of `start` / `estimated_position` is required.
* `heuristic` is optional (default: Manhattan for 4-connected, octile for 8-connected).
  `manhattan` with `diagonal: true` is rejected because it is not admissible.

### Position estimate from sensor fusion

The sensor-fusion module publishes its estimate in the **map frame, metres**. The planner maps it
to a cell with

```
col = floor((x - origin_x) / resolution)
row = floor((y - origin_y) / resolution)
```

If the cell is outside the grid or occupied the response is `invalid_start` (no silent snapping:
a localisation estimate inside an obstacle is a fault the caller should see). When `covariance` is
present, the response adds `position_std_cells`, the largest 1-sigma axis in cells, so a caller
can decide whether the estimate is precise enough to plan from. The planner never depends on the
fusion module: without `estimated_position` it plans from `start`.

## Response

Actual output for [`examples/plan_request.json`](../examples/plan_request.json) (timing varies per machine):

```json
{
  "schema_version": "1.0.0",
  "status": "success",
  "algorithm": "astar",
  "start": [0, 0], "goal": [5, 7], "start_source": "estimated_position",
  "path": [[0, 0], [1, 1], [2, 1], [3, 2], [4, 2], [5, 3], [5, 4], [5, 5], [5, 6], [5, 7]],
  "path_length": 10.242640687119284,
  "planning_time_ms": 0.0683,
  "expanded_nodes": 14, "visited_nodes": 25,
  "position_std_cells": 0.3032,
  "message": "", "errors": []
}
```

| status | meaning |
|---|---|
| `success` | path found; `path` runs from start to goal inclusive |
| `no_path` | goal unreachable; `path` empty, `path_length` null |
| `invalid_start` / `invalid_goal` | cell out of bounds or occupied; see `message` |
| `invalid_request` | malformed request or unsupported version; see `errors` |

`path_length` is the sum of step costs (1 per straight move, sqrt 2 per diagonal) in cells;
multiply by `resolution` for metres. `planning_time_ms` is search time only (it excludes the
O(N) grid conversion). `handle_plan_request` never raises on bad input.
