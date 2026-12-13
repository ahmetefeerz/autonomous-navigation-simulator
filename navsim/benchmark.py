"""Repeated A* vs Dijkstra experiments over map sizes, obstacle densities and movement models.

Both algorithms run on the identical scenario and the identical prepared graph. Time is the
median of `repeats` runs with the garbage collector paused; memory is the tracemalloc peak of a
separate run (tracemalloc slows execution, so it never overlaps a timed run).
"""

from __future__ import annotations

import csv
import gc
import json
import logging
import math
import platform
import statistics
import time
import tracemalloc
from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .config import BenchmarkConfig, EnvironmentConfig, MovementConfig
from .environment import GridGraph, make_scenario, validate_path
from .path_planner import run_search

log = logging.getLogger(__name__)

COST_TOL = 1e-9


def scenario_rng(base_seed: int, size: int, density: float, index: int) -> np.random.Generator:
    # Seeded only by the scenario identity, so adding sizes/densities never changes other cells.
    return np.random.default_rng([base_seed, size, int(round(density * 1000)), index])


def _timed(graph, start, goal, algorithm, repeats):
    times = []
    res = None
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        for _ in range(repeats):
            t0 = time.perf_counter()
            res = run_search(graph, start, goal, algorithm)
            times.append((time.perf_counter() - t0) * 1000.0)
    finally:
        if gc_was_enabled:
            gc.enable()
    return res, times


def _peak_kib(graph, start, goal, algorithm) -> float:
    tracemalloc.start()
    try:
        run_search(graph, start, goal, algorithm)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return peak / 1024.0


def run_benchmark(cfg: BenchmarkConfig, progress: bool = True) -> list[dict]:
    rows: list[dict] = []
    cells = [(s, d, m) for s in cfg.sizes for d in cfg.densities for m in cfg.movements]
    for ci, (size, density, movement) in enumerate(cells, 1):
        t_cell = time.perf_counter()
        for i in range(cfg.scenarios_per_cell):
            env = EnvironmentConfig(width=size, height=size, obstacle_density=density, seed=i,
                                    min_start_goal_fraction=cfg.min_start_goal_fraction)
            sc = make_scenario(env, scenario_rng(cfg.seed, size, density, i))
            graph = GridGraph(sc.grid, movement)
            per_algo = {}
            for algo in cfg.algorithms:
                res, times = _timed(graph, sc.start, sc.goal, algo, cfg.repeats)
                path = [graph.cell(n) for n in res.path]
                errors = validate_path(sc.grid, path, sc.start, sc.goal, movement) if res.found else []
                row = {
                    "size": size,
                    "density": density,
                    "actual_density": round(sc.grid.density(), 4),
                    "movement": movement.label,
                    "scenario": i,
                    "start": list(sc.start),
                    "goal": list(sc.goal),
                    "algorithm": algo,
                    "found": res.found,
                    "path_length": res.cost if res.found else None,
                    "path_steps": len(path) - 1 if res.found else None,
                    "time_ms": statistics.median(times),
                    "time_ms_min": min(times),
                    "expanded": res.expanded,
                    "visited": res.visited,
                    "pushes": res.pushes,
                    "peak_mem_kib": _peak_kib(graph, sc.start, sc.goal, algo) if cfg.measure_memory else None,
                    "path_valid": not errors,
                }
                per_algo[algo] = row
                rows.append(row)
            # Cross-check: identical reachability and optimal cost across algorithms.
            founds = {r["found"] for r in per_algo.values()}
            costs = [r["path_length"] for r in per_algo.values() if r["found"]]
            agree = len(founds) == 1 and (not costs or max(costs) - min(costs) <= COST_TOL * max(1.0, max(costs)))
            for r in per_algo.values():
                r["algorithms_agree"] = agree
            if not agree:
                log.error("algorithm mismatch", extra={"fields": {"size": size, "density": density,
                                                                   "scenario": i}})
        if progress:
            log.info("benchmark cell done", extra={"fields": {
                "cell": f"{ci}/{len(cells)}", "size": size, "density": density,
                "movement": movement.label, "seconds": round(time.perf_counter() - t_cell, 2)}})
    return rows


def _median(values: Iterable[float]) -> float | None:
    vals = [v for v in values if v is not None]
    return statistics.median(vals) if vals else None


def _p95(values: list[float]) -> float | None:
    if not values:
        return None
    return float(np.percentile(values, 95))


def summarize(rows: list[dict]) -> list[dict]:
    """Aggregate per (size, density, movement, algorithm). Ratios are medians of per-scenario
    A*/Dijkstra ratios, so they compare the two algorithms on the same maps."""
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault((r["size"], r["density"], r["movement"], r["algorithm"]), []).append(r)
    index = {(r["size"], r["density"], r["movement"], r["algorithm"], r["scenario"]): r for r in rows}

    out = []
    for (size, density, movement, algo), rs in sorted(groups.items()):
        solved = [r for r in rs if r["found"]]
        unsolved = [r for r in rs if not r["found"]]
        times = [r["time_ms"] for r in rs]
        summary = {
            "size": size,
            "density": density,
            "movement": movement,
            "algorithm": algo,
            "scenarios": len(rs),
            "success_rate": len(solved) / len(rs),
            "actual_density_mean": round(statistics.fmean(r["actual_density"] for r in rs), 4),
            "time_ms_median": _median(times),
            "time_ms_mean": statistics.fmean(times),
            "time_ms_p95": _p95(times),
            "time_ms_median_solved": _median(r["time_ms"] for r in solved),
            "time_ms_median_unsolved": _median(r["time_ms"] for r in unsolved),
            "expanded_median": _median(r["expanded"] for r in rs),
            "expanded_mean": statistics.fmean(r["expanded"] for r in rs),
            "visited_median": _median(r["visited"] for r in rs),
            "path_length_median": _median(r["path_length"] for r in solved),
            "peak_mem_kib_median": _median(r["peak_mem_kib"] for r in rs),
            "all_paths_valid": all(r["path_valid"] for r in rs),
            "algorithms_agree": all(r["algorithms_agree"] for r in rs),
        }
        if algo == "astar":
            time_ratios, exp_ratios, faster = [], [], 0
            for r in rs:
                d = index.get((size, density, movement, "dijkstra", r["scenario"]))
                if d is None:
                    continue
                time_ratios.append(r["time_ms"] / d["time_ms"])
                if d["expanded"]:
                    exp_ratios.append(r["expanded"] / d["expanded"])
                faster += r["time_ms"] < d["time_ms"]
            if time_ratios:
                summary["time_ratio_vs_dijkstra"] = statistics.median(time_ratios)
                summary["expanded_ratio_vs_dijkstra"] = _median(exp_ratios)
                summary["astar_faster_fraction"] = faster / len(time_ratios)
        out.append(summary)
    return out


def environment_info() -> dict:
    return {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "numpy": np.__version__,
    }


def write_results(rows: list[dict], summary: list[dict], cfg: BenchmarkConfig, outdir: Path,
                  wall_seconds: float) -> dict[str, Path]:
    outdir.mkdir(parents=True, exist_ok=True)
    paths = {"runs_csv": outdir / "benchmark_runs.csv", "summary_csv": outdir / "benchmark_summary.csv",
             "json": outdir / "benchmark_results.json"}
    with paths["runs_csv"].open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    keys = list(dict.fromkeys(k for s in summary for k in s))
    with paths["summary_csv"].open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(summary)
    cfg_dict = asdict(cfg)
    payload = {
        "config": cfg_dict,
        "environment": environment_info(),
        "wall_seconds": round(wall_seconds, 2),
        "total_runs": len(rows),
        "mismatches": sum(1 for r in rows if not r["algorithms_agree"]),
        "invalid_paths": sum(1 for r in rows if not r["path_valid"]),
        "summary": summary,
    }
    paths["json"].write_text(json.dumps(payload, indent=2, default=_json_default), encoding="utf-8")
    return paths


def _json_default(o):
    if isinstance(o, MovementConfig):
        return o.to_dict()
    if isinstance(o, float) and math.isinf(o):
        return None
    raise TypeError(type(o))
