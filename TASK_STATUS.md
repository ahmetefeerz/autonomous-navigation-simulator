# TASK_STATUS: autonomous-navigation-simulator

_Last updated: 2026-12-13_

## Completed (verified)

| Task | Verification |
|---|---|
| Modular package `navsim/` (config, environment, astar, dijkstra, path_planner, visualization, benchmark, dynamic, interface, logging) + `main.py` CLI | 111/111 pytest pass; `ruff check .` clean |
| Environment: configurable size, start/goal, static obstacles, seeded random generation, density, endpoint validation, invalid-path detection | `tests/test_environment.py` |
| A\* (Manhattan / octile / Euclidean / zero heuristics, admissibility guard, binary heap, lazy deletion, reopening) | hand-derived optima, textbook graph, inconsistent-heuristic reopening test |
| Dijkstra (binary heap, lazy deletion, same movement rules) | same scenarios as A\* |
| 4/8-connected movement, corner-cutting rule, no squeezing between diagonal obstacles | `test_corner_cutting_rules`, `test_gridgraph_matches_is_valid_move`, `test_no_squeezing_between_diagonal_obstacles` |
| Shortest-path correctness | both planners equal an independent Bellman-Ford reference on random maps, 3 movement models, >100 pairs each |
| Required cases: direct path, obstacle avoidance, unreachable, start = goal, invalid coordinates, diagonal, corner cutting, reproducibility | `tests/test_algorithms.py` |
| Benchmark: path length, time, expanded, visited, pushes, success rate, peak memory; sizes × densities × movement; identical scenarios for both algorithms | full run, see Results |
| Visualizations: grid, obstacles, start/goal, explored nodes, route, comparison charts, step-by-step search GIFs, replanning GIF | `docs/assets/`, inspected visually |
| Dynamic obstacles extension with replanning, waiting and blocked detection | `tests/test_dynamic.py`; demo reached goal in 45 steps, 6 replans |
| Versioned JSON contract v1.0.0 + JSON Schemas, sensor-fusion position estimate input, health check | `tests/test_interface.py` validates responses against schemas; `python main.py health` exit 0 |
| README (problem, A\*, Dijkstra, heuristics, complexity, methodology, results, limitations, future work), MIT LICENSE, .gitignore, requirements, pyproject | files present; secret / personal-path scan clean |
| GitHub Actions workflow (Ubuntu + Windows, Python 3.10/3.12/3.13: lint, health, tests, quick benchmark) | workflow written; **not yet run on GitHub** (repo not pushed) |

## Results

Full benchmark (`configs/benchmark.json`): 2000 runs, 243 s, **0 algorithm mismatches, 0 invalid paths**
(CPython 3.14.6, Windows 11, Intel x86-64). Tables and charts: README "Results", `docs/results/`, `docs/assets/benchmark/`.

- Densities ≤ 0.3 (80–100% reachable): A\* median time 0.01–0.59× Dijkstra; expansions 0.00–0.38×.
- Density 0.4 (24% reachable): identical expansions, A\* 1.39–1.50× slower (heuristic overhead).
- Unreachable goals at any density: A\* 1.2–2.9× slower.
- Memory: A\* 2–55× lower at densities ≤ 0.3, equal at 0.4 (mostly unreachable).
- Dynamic demo: reached the goal in 45 steps with 6 replans, each under 1 ms.

Bug found and fixed during benchmarking: float-noise ties in A\*'s `f` key (8-conn, open map: 8,649 → 188
expansions). Covered by `test_astar_expands_only_the_path_on_open_grid`; the benchmark was rerun after the fix.

## Remaining / not done

- CI has not executed on GitHub: the repository is initialised locally, nothing committed or pushed.
- Python 3.10 compatibility is by construction (no 3.11+ syntax) but only tested locally on CPython 3.14.
- Q-learning: deliberately not implemented (directive: only after core work).
- Incremental replanning (D\* Lite), non-uniform map families: future work.

## Known issues / limitations

- Pure-Python timings; only ratios between algorithms are portable.
- Search time excludes the O(V) grid-to-graph conversion; memory is tracemalloc (Python allocations), not RSS.
- Uniform random obstacle maps only.
- Dynamic simulator assumes full, instant map knowledge.

## Dependencies

Runtime: numpy, matplotlib (Pillow via matplotlib for GIFs). Dev: pytest, jsonschema, ruff.

## Integration readiness

- Contract `navsim.plan_request` / `plan_response` / `position_estimate` **v1.0.0**, schemas in `schemas/`.
- Accepts a sensor-fusion estimate (map-frame metres, optional 2x2 covariance) and maps it to a start cell;
  rejects estimates outside the map or inside obstacles with `invalid_start`.
- Works stand-alone without the fusion module. Health check: `python main.py health`.
- The fusion module must publish `x`, `y` in the planner's map frame (same origin and resolution as the
  occupancy grid); frame conversion (e.g. ENU from GPS) is the fusion side's responsibility.
