# autonomous-navigation-simulator

Grid-based navigation simulator in Python: an agent plans a route from a start cell to a goal
while avoiding obstacles, using **A\*** and **Dijkstra** implemented from scratch. It includes a
reproducible scenario generator, a measured benchmark of both algorithms, step-by-step
visualizations, a dynamic-obstacle extension with replanning, and a versioned JSON interface
that accepts position estimates from a GPS-IMU sensor-fusion module.

| A\* vs Dijkstra on the same map (8-connected) | Dynamic obstacles and replanning |
|---|---|
| ![comparison](docs/assets/plan_8conn/comparison.png) | ![dynamic](docs/assets/dynamic/dynamic_replanning.gif) |

Step-by-step search: [A\*](docs/assets/plan_8conn/search_astar.gif) ·
[Dijkstra](docs/assets/plan_8conn/search_dijkstra.gif) ·
4-connected comparison: [plan_4conn](docs/assets/plan_4conn/comparison.png)

## Contents

- [Quick start](#quick-start)
- [The navigation problem](#the-navigation-problem)
- [Algorithms](#algorithms) (Dijkstra, A\*, heuristic selection, complexity)
- [Benchmark methodology](#benchmark-methodology)
- [Results](#results)
- [Dynamic obstacles](#dynamic-obstacles-and-replanning)
- [Integration interface](#integration-interface)
- [Project layout](#project-layout)
- [Testing](#testing)
- [Limitations](#limitations) and [future work](#future-work)

## Quick start

Requires Python 3.10+.

```bash
python -m venv .venv
. .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

python main.py health                                   # self-test, JSON output, exit 0 if healthy
python main.py plan --config configs/default.json --animate --out outputs/plan
python main.py dynamic --config configs/default.json --out outputs/dynamic
python main.py request examples/plan_request.json       # JSON contract, prints the response
python main.py benchmark --config configs/benchmark_quick.json --out outputs/bench   # ~10 s
python main.py benchmark --config configs/benchmark.json --out docs/results --plots docs/assets/benchmark
pytest
```

`plan` options: `--width --height --density --seed --four-connected --corner-cutting --animate`.
All commands take `--log-level` and `--log-format json` (structured logs on stderr; results on
stdout or in `--out`). Exit codes: 0 success, 1 error / failed check, 2 valid input but no route.

## The navigation problem

The world is an occupancy grid: each cell is free or occupied. The agent occupies one cell and
moves to a neighbouring free cell per step. Given start `s` and goal `g`, find a minimum-cost
sequence of legal moves, or report that none exists.

Movement models (`MovementConfig`):

| model | moves | step cost |
|---|---|---|
| 4-connected | N, S, E, W | 1 |
| 8-connected | + diagonals | 1 straight, √2 diagonal |

**Corner cutting.** With `corner_cutting: false` (default) a diagonal move needs *both* adjacent
orthogonal cells free, so the agent never clips an obstacle corner. With `corner_cutting: true`
one free orthogonal cell is enough. Squeezing between two diagonally adjacent obstacles is never
allowed in either mode.

Scenarios are generated from a seed: each cell is occupied independently with probability
`obstacle_density`, then start and goal are drawn from free cells at least
`min_start_goal_fraction × diagonal` apart. The same seed always yields the same map and
endpoints. Start/goal cells are validated (bounds, occupancy) and every returned path is checked
by `validate_path` (contiguity, free cells, movement rules).

## Algorithms

Both algorithms are written independently (`navsim/dijkstra.py`, `navsim/astar.py`) against a
minimal graph protocol (`neighbors(node) -> [(node, cost)]`), so they run on the grid and on
explicit graphs (used in the tests for textbook examples). Grid nodes are flat integer indices
for speed. Both use a binary heap (`heapq`) with **lazy deletion**: instead of a decrease-key
operation a node is pushed again with its better cost, and stale heap entries are skipped when
popped.

### Dijkstra

Uniform-cost search. Nodes leave the queue in non-decreasing order of `g(n)`, the cost from the
start. With non-negative edge costs, the first time a node is popped its `g` is optimal, so the
search stops as soon as the goal is popped. It has no notion of where the goal is and grows a
roughly circular (in path cost) frontier around the start.

### A\*

Best-first search on `f(n) = g(n) + h(n)`, where `h` estimates the remaining cost. If `h` is
**admissible** (never overestimates) the first goal popped is optimal; if it is also
**consistent** (`h(n) ≤ c(n, n') + h(n')`) no node ever needs re-expansion. Ties on `f` are
broken toward smaller `h` (nodes closer to the goal), which reduces expansions on open maps
without affecting optimality. The implementation also reopens closed nodes when a cheaper path
appears, so it stays optimal with admissible but inconsistent heuristics (covered by a test).

Floating-point note: on 8-connected grids, sums like `1 + 1 + √2` and `√2 + 1 + 1` can differ in
the last bit. Improvements smaller than 1e-12 (relative) are treated as ties; otherwise A\* would
re-expand nodes because of rounding noise.

### Heuristic selection

| movement | default heuristic | why |
|---|---|---|
| 4-connected | Manhattan `|dr| + |dc|` | exact cost on an empty grid: the tightest admissible bound |
| 8-connected | octile `max + (√2 − 1)·min` | exact cost on an empty 8-connected grid |

Euclidean and zero (`h = 0`, which turns A\* into Dijkstra with a different tie-break) are also
available. All four are consistent for the moves they are allowed with. Manhattan is rejected for
8-connected movement because it overestimates diagonals (2 > √2) and would lose optimality.

### Complexity

With `V` free cells, `E ≤ 8V` edges and a binary heap with lazy deletion:

| | time | memory |
|---|---|---|
| Dijkstra | O((V + E) log V) = O(V log V) on a grid | O(V) |
| A\* (consistent h) | same worst case; in practice proportional to the nodes with `f < C*` | O(V) |

The worst case for A\* equals Dijkstra: when the goal is unreachable both must exhaust the start's
connected component, and A\* then pays extra for computing `h`. A\*'s advantage depends on how
well `h` approximates the true cost, which degrades as obstacles force detours.

## Benchmark methodology

`python main.py benchmark --config configs/benchmark.json` runs:

- grid sizes 32², 64², 128², 256²; obstacle densities 0, 0.1, 0.2, 0.3, 0.4;
- 4-connected and 8-connected (no corner cutting);
- 25 random scenarios per (size, density, movement), start/goal ≥ half the diagonal apart;
- **both algorithms on the identical map and the identical prepared graph.**

Per run: path length, steps, search time, expanded nodes (popped and successors generated),
visited nodes (distinct nodes that received a cost), heap pushes, peak Python memory, path
validity and A\*/Dijkstra agreement (same reachability, cost within 1e-9).

Timing is the median of 3 repeats with the garbage collector paused, using `time.perf_counter`
around the search only (the O(V) grid-to-graph conversion is shared and excluded). Memory is the
`tracemalloc` peak of a separate, untimed run (it measures Python allocations of the search: the
cost dictionaries, parent map and heap). Scenario seeds derive from
`(base seed, size, density, index)`, so results are reproducible and independent of which other
cells are run. Raw rows: `docs/results/benchmark_runs.csv`; aggregates:
`docs/results/benchmark_summary.csv` and `benchmark_results.json` (includes machine info).

## Results

All numbers below come from `docs/results/benchmark_results.json` (rendered by
`python scripts/results_table.py`). "time ratio" and "A\* faster in" compare the two algorithms
**on the same scenario** and take the median over scenarios; expanded and memory columns are medians.

![time ratio](docs/assets/benchmark/time_ratio_heatmap.png)

| ![expanded vs density](docs/assets/benchmark/expanded_vs_density.png) | ![time vs size](docs/assets/benchmark/time_vs_size.png) |
|---|---|
| ![success vs density](docs/assets/benchmark/success_vs_density.png) | ![memory vs size](docs/assets/benchmark/memory_vs_size.png) |

**Findings (measured, this machine):**

1. **Correctness.** In 2000 runs A\* and Dijkstra always agreed on reachability and optimal cost
   (0 mismatches, 0 invalid paths).
2. **When the goal is reachable, A\* wins clearly.** On open maps it expands only the path
   (e.g. 188 vs 57,731 nodes, 1.1 ms vs 163 ms on 256² 8-connected) and its advantage grows with
   map size. As density rises, obstacles force detours the heuristic cannot see: the median time
   ratio rises from 0.01–0.10 at density 0 to 0.27–0.59 at density 0.3.
3. **A\* is not always faster.** At density 0.4 only 24% of goals are reachable (free-cell
   fraction 0.6 sits near the square-lattice percolation threshold of about 0.593). On unreachable
   goals both algorithms must exhaust the start's component, expand the same nodes (ratio 1.00),
   and A\* is **1.4–1.5× slower** because each expansion also evaluates the heuristic and orders a
   larger heap key. A\* was faster in only 8–20% of those scenarios. The unreachable-goal table
   shows the same 1.2–2.9× penalty at lower densities.
4. **Per-expansion cost.** A\* spends more per node than Dijkstra (on 256² 4-connected, density 0.3:
   about 2.3 µs vs 1.6 µs), so expansion counts overstate its time advantage slightly.
5. **Memory** follows visited nodes: at densities ≤ 0.3 A\* uses 2–55× less (160 vs 8,790 KiB on an
   empty 256² grid); on unreachable goals the two are equal.
6. **8-connected vs 4-connected.** Diagonal moves give shorter paths but more edges per node, so
   Dijkstra is about 1.7× slower on 8-connected grids at the same size.

A bug found by this benchmark: an earlier version pushed raw floating-point `f = g + h`. On
8-connected grids, equal `f` values differed in the last bit, which defeated the `h` tie-break and
made A\* expand up to 46× the path length on empty maps (8,649 nodes for a 188-step path). The
queue key is now rounded to 1e-9 and a regression test pins the empty-map behaviour.

Machine: Intel64 Family 6 Model 151 Stepping 2, GenuineIntel, Windows-11-10.0.26200-SP0, CPython 3.14.6, NumPy 2.5.5. 2000 runs in 243 s; algorithm mismatches: 0; invalid paths: 0. 25 scenarios per cell, median of 3 timed repeats.

**4-conn**

| size | density | success | A\* ms | Dijkstra ms | time ratio A\*/D | A\* faster in | A\* expanded | Dijkstra expanded | expanded ratio | A\* KiB | Dijkstra KiB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 0.0 | 100% | 0.117 | 1.205 | 0.10 | 100% | 33 | 855 | 0.04 | 15 | 117 |
| 32 | 0.1 | 100% | 0.122 | 1.098 | 0.13 | 100% | 38 | 782 | 0.06 | 14 | 116 |
| 32 | 0.2 | 100% | 0.155 | 0.922 | 0.16 | 100% | 71 | 702 | 0.10 | 14 | 118 |
| 32 | 0.3 | 80% | 0.258 | 0.707 | 0.49 | 80% | 107 | 562 | 0.26 | 14 | 60 |
| 32 | 0.4 | 24% | 0.244 | 0.264 | 1.49 | 20% | 139 | 169 | 1.00 | 13 | 13 |
| 64 | 0.0 | 100% | 0.227 | 5.427 | 0.04 | 100% | 69 | 3820 | 0.02 | 33 | 504 |
| 64 | 0.1 | 100% | 0.339 | 4.680 | 0.09 | 100% | 122 | 3291 | 0.05 | 35 | 503 |
| 64 | 0.2 | 100% | 0.499 | 3.857 | 0.14 | 96% | 178 | 2782 | 0.07 | 37 | 501 |
| 64 | 0.3 | 96% | 0.950 | 3.167 | 0.29 | 96% | 466 | 2477 | 0.19 | 70 | 273 |
| 64 | 0.4 | 24% | 0.757 | 0.716 | 1.50 | 20% | 426 | 606 | 1.00 | 63 | 62 |
| 128 | 0.0 | 100% | 0.451 | 20.037 | 0.02 | 100% | 135 | 13385 | 0.01 | 73 | 2033 |
| 128 | 0.1 | 100% | 0.994 | 19.123 | 0.06 | 100% | 351 | 12275 | 0.03 | 96 | 2031 |
| 128 | 0.2 | 100% | 2.253 | 15.367 | 0.15 | 100% | 901 | 10892 | 0.08 | 163 | 2028 |
| 128 | 0.3 | 80% | 3.053 | 13.752 | 0.28 | 80% | 1479 | 9442 | 0.19 | 266 | 1091 |
| 128 | 0.4 | 24% | 3.431 | 2.540 | 1.44 | 20% | 1749 | 1953 | 1.00 | 254 | 250 |
| 256 | 0.0 | 100% | 0.947 | 94.140 | 0.01 | 100% | 283 | 56362 | 0.01 | 160 | 8790 |
| 256 | 0.1 | 100% | 3.505 | 78.679 | 0.05 | 100% | 1265 | 47543 | 0.03 | 362 | 8790 |
| 256 | 0.2 | 100% | 8.047 | 73.078 | 0.13 | 100% | 1920 | 42288 | 0.05 | 412 | 4884 |
| 256 | 0.3 | 96% | 12.839 | 59.621 | 0.27 | 96% | 5605 | 36334 | 0.18 | 1050 | 4556 |
| 256 | 0.4 | 24% | 15.831 | 13.976 | 1.40 | 16% | 8230 | 8602 | 1.00 | 1046 | 1041 |

**8-conn**

| size | density | success | A\* ms | Dijkstra ms | time ratio A\*/D | A\* faster in | A\* expanded | Dijkstra expanded | expanded ratio | A\* KiB | Dijkstra KiB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 0.0 | 100% | 0.122 | 1.933 | 0.06 | 100% | 23 | 798 | 0.03 | 15 | 119 |
| 32 | 0.1 | 100% | 0.172 | 1.771 | 0.11 | 100% | 37 | 771 | 0.06 | 15 | 118 |
| 32 | 0.2 | 100% | 0.396 | 1.436 | 0.26 | 100% | 118 | 697 | 0.17 | 31 | 119 |
| 32 | 0.3 | 80% | 0.522 | 1.029 | 0.59 | 80% | 163 | 517 | 0.38 | 31 | 60 |
| 32 | 0.4 | 24% | 0.401 | 0.290 | 1.44 | 8% | 152 | 169 | 1.00 | 13 | 13 |
| 64 | 0.0 | 100% | 0.248 | 9.496 | 0.03 | 100% | 45 | 3576 | 0.01 | 35 | 506 |
| 64 | 0.1 | 100% | 0.634 | 7.321 | 0.09 | 100% | 153 | 3192 | 0.05 | 43 | 506 |
| 64 | 0.2 | 100% | 1.676 | 6.052 | 0.30 | 100% | 453 | 2794 | 0.17 | 86 | 502 |
| 64 | 0.3 | 96% | 1.854 | 4.981 | 0.38 | 96% | 617 | 2450 | 0.24 | 131 | 273 |
| 64 | 0.4 | 24% | 1.371 | 1.072 | 1.39 | 20% | 531 | 606 | 1.00 | 65 | 63 |
| 128 | 0.0 | 100% | 0.517 | 34.409 | 0.02 | 100% | 93 | 13092 | 0.01 | 75 | 2036 |
| 128 | 0.1 | 100% | 3.958 | 31.087 | 0.13 | 100% | 965 | 13243 | 0.08 | 228 | 2038 |
| 128 | 0.2 | 100% | 5.464 | 22.942 | 0.24 | 100% | 1576 | 10549 | 0.15 | 303 | 1166 |
| 128 | 0.3 | 80% | 7.677 | 20.256 | 0.44 | 80% | 2571 | 9459 | 0.28 | 529 | 1096 |
| 128 | 0.4 | 24% | 4.891 | 3.701 | 1.39 | 16% | 1799 | 1953 | 1.00 | 257 | 250 |
| 256 | 0.0 | 100% | 1.107 | 163.424 | 0.01 | 100% | 188 | 57731 | 0.00 | 160 | 8798 |
| 256 | 0.1 | 100% | 7.254 | 146.396 | 0.06 | 100% | 1076 | 49230 | 0.02 | 372 | 8812 |
| 256 | 0.2 | 100% | 30.433 | 119.626 | 0.24 | 100% | 5951 | 43212 | 0.15 | 1141 | 4959 |
| 256 | 0.3 | 96% | 38.692 | 101.564 | 0.38 | 96% | 8034 | 35670 | 0.27 | 1097 | 4525 |
| 256 | 0.4 | 24% | 22.874 | 19.324 | 1.42 | 8% | 8602 | 8602 | 1.00 | 1056 | 1042 |

**Unreachable goals** (median ms over unsolved scenarios only)

| movement | size | density | unsolved | A\* ms | Dijkstra ms |
|---|---:|---:|---:|---:|---:|
| 4-conn | 32 | 0.3 | 5/25 | 1.230 | 0.800 |
| 8-conn | 32 | 0.3 | 5/25 | 1.785 | 1.212 |
| 4-conn | 32 | 0.4 | 19/25 | 0.227 | 0.129 |
| 8-conn | 32 | 0.4 | 19/25 | 0.265 | 0.191 |
| 4-conn | 64 | 0.3 | 1/25 | 0.004 | 0.002 |
| 8-conn | 64 | 0.3 | 1/25 | 0.004 | 0.002 |
| 4-conn | 64 | 0.4 | 19/25 | 0.307 | 0.191 |
| 8-conn | 64 | 0.4 | 19/25 | 0.415 | 0.266 |
| 4-conn | 128 | 0.3 | 5/25 | 22.138 | 14.874 |
| 8-conn | 128 | 0.3 | 5/25 | 32.482 | 22.307 |
| 4-conn | 128 | 0.4 | 19/25 | 2.900 | 1.801 |
| 8-conn | 128 | 0.4 | 19/25 | 3.636 | 2.542 |
| 4-conn | 256 | 0.3 | 1/25 | 97.126 | 66.685 |
| 8-conn | 256 | 0.3 | 1/25 | 160.979 | 129.739 |
| 4-conn | 256 | 0.4 | 19/25 | 3.481 | 1.191 |
| 8-conn | 256 | 0.4 | 19/25 | 2.540 | 1.802 |

## Dynamic obstacles and replanning

`navsim/dynamic.py` is a separate extension on top of the static planner. Discrete time, one
move per step, the agent sees the whole current map. Each step: apply obstacle events, check
every remaining move of the current route under the movement rules, replan from the current
cell if any is blocked, then move one cell. If no route exists the agent waits when scheduled
events may still reopen one, otherwise it reports `blocked`. Event sources:

- `ScheduledEvents`: fixed add/remove events (e.g. a door closing and reopening);
- `PathBlocker`: every `k` steps drops an obstacle a few cells ahead on the current route
  (deterministic per seed); used by `python main.py dynamic`.

The demo above (`configs/default.json`, 40×30, density 0.22, A\*) reaches the goal in 45 steps
with 6 replans; each replan took under 1 ms (`docs/assets/dynamic/dynamic.json` has the log).
Replanning is from scratch with the same planner. Incremental planners (D\* Lite, LPA\*) would
reuse previous search effort and are listed under future work.

## Integration interface

`navsim.interface.handle_plan_request(dict) -> dict` implements a versioned JSON contract
(`schema_version` 1.0.0, JSON Schemas in `schemas/`):

- **accepts** an occupancy grid, start cell **or** a sensor-fusion position estimate
  (map-frame metres + optional covariance), goal, movement configuration, algorithm;
- **returns** status (`success`, `no_path`, `invalid_start`, `invalid_goal`, `invalid_request`),
  planned path, path length, planning time, expanded and visited nodes;
- never raises on bad input; unsupported major versions are rejected explicitly.

The simulator works without the sensor-fusion module; the estimate is optional. Full field
reference and the metre-to-cell mapping: [`docs/INTERFACE.md`](docs/INTERFACE.md).
`python main.py health` is the module health check used by CI.

## Project layout

```
navsim/
  config.py         typed, validated JSON configuration
  environment.py    GridMap, scenario generation, GridGraph, move/path validation
  search.py         shared SearchResult, path reconstruction, explicit DictGraph
  astar.py          A* + grid heuristics
  dijkstra.py       Dijkstra
  path_planner.py   grid-level API (validation, timing, status codes)
  dynamic.py        dynamic obstacles and replanning
  interface.py      versioned JSON contract
  benchmark.py      experiments, aggregation, result files
  visualization.py  figures, search / replanning GIFs, benchmark charts
  logging_utils.py  structured text / JSON logs
main.py             CLI
configs/            default, full benchmark, quick benchmark
schemas/            JSON Schemas (v1)
examples/           sample request and its response
docs/               interface spec, results, figures
tests/              pytest suite
```

## Testing

`pytest` runs 111 tests (about 15 s), including:

- direct path, obstacle avoidance, unreachable target, start = goal, invalid coordinates,
  diagonal movement, corner-cutting rules and the no-squeeze rule;
- known optimal costs derived by hand on small maps and on a textbook weighted graph;
- both planners against an **independent Bellman-Ford reference** (own neighbour rules) on random
  maps for all three movement models (> 100 start/goal pairs each);
- A\* with each heuristic, A\* reopening with an inconsistent heuristic, and A\* expanding
  exactly the path on open grids (regression test);
- reproducibility of scenarios, plans and benchmark rows;
- dynamic replanning, waiting for a temporary obstacle, sealed-off goal;
- JSON contract: responses validated against the JSON Schemas, 13 malformed-request cases;
- CLI integration (health, plan with GIFs, dynamic, request).

CI (GitHub Actions) runs lint, health check, tests and a quick benchmark on Ubuntu and Windows
with Python 3.10, 3.12 and 3.13.

## Limitations

- Pure Python: absolute times are interpreter-bound (CPython 3.14 here). The A\*/Dijkstra
  *ratios* are the meaningful output; a C++ implementation would be one to two orders of
  magnitude faster.
- Uniform random obstacles only. Real maps (corridors, rooms, mazes) change the relative
  behaviour; e.g. heuristics mislead more in mazes.
- Search time excludes building the grid graph; memory counts Python allocations, not process RSS.
- Point agent on a 4/8-connected grid: no kinematics, footprint or inflation, and grid paths are
  not any-angle shortest paths (Theta\* would shorten them).
- Dynamic extension assumes full, instant map knowledge and replans from scratch.
- Benchmarks were run on one machine; timings vary across hardware and Python versions.

## Future work

- Incremental replanning (D\* Lite / LPA\*) and comparison with from-scratch replanning.
- Map families beyond uniform noise (rooms, mazes, MovingAI benchmark maps).
- Obstacle inflation by robot radius; any-angle planning (Theta\*); path smoothing.
- Bidirectional search and jump point search for uniform-cost grids.
- Partial observability (sensor range) in the dynamic simulator, fed by the fusion module.
- Q-learning baseline (deliberately not implemented: the core comes first).

## License

MIT, see [LICENSE](LICENSE). Dependencies: NumPy (BSD-3-Clause), Matplotlib (Matplotlib
license, BSD-compatible), Pillow (MIT-CMU, via Matplotlib, used for GIFs); dev only: pytest
(MIT), jsonschema (MIT), ruff (MIT). No datasets or third-party assets are included.
