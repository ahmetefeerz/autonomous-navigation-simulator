"""navsim CLI: health | plan | request | benchmark | dynamic | demo."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

from navsim import __version__
from navsim.config import BenchmarkConfig, DynamicConfig, EnvironmentConfig, MovementConfig, load_json
from navsim.environment import GridMap, make_scenario, validate_path
from navsim.logging_utils import setup_logging
from navsim.path_planner import plan_path

log = logging.getLogger("navsim")

# Wall in column 2, rows 1-3; (2,0) -> (2,4). Optima derived by hand:
# 4-conn: around the wall, 8 moves. 8-conn no cutting: 1+sqrt2 to (0,1), 2 across, 1+sqrt2 down.
# 8-conn with cutting: four diagonals.
HEALTH_MAP = [".....", "..#..", "..#..", "..#..", "....."]
HEALTH_OPTIMA = {
    MovementConfig(diagonal=False): 8.0,
    MovementConfig(diagonal=True): 4 + 2 * 2 ** 0.5,
    MovementConfig(diagonal=True, corner_cutting=True): 4 * 2 ** 0.5,
}


def cmd_health(_args) -> int:
    """Self-test: both algorithms on a known map must return the known optimal cost."""
    checks = {}
    grid = GridMap.from_strings(HEALTH_MAP)
    start, goal = (2, 0), (2, 4)
    for mv, cost in HEALTH_OPTIMA.items():
        for algo in ("astar", "dijkstra"):
            r = plan_path(grid, start, goal, algo, mv)
            ok = r.ok and abs(r.path_length - cost) < 1e-9 and not validate_path(grid, r.path, start, goal, mv)
            checks[f"{algo}/{mv.label}"] = ok
    try:
        from navsim.interface import SCHEMA_VERSION, build_request, handle_plan_request
        resp = handle_plan_request(build_request(grid, goal, start=start))
        checks["interface"] = resp["status"] == "success" and resp["schema_version"] == SCHEMA_VERSION
    except Exception as exc:  # health must report, not crash
        log.exception("interface check failed: %s", exc)
        checks["interface"] = False
    status = "ok" if all(checks.values()) else "fail"
    print(json.dumps({"module": "navsim", "version": __version__, "status": status, "checks": checks}))
    return 0 if status == "ok" else 1


def _env_from_args(args) -> EnvironmentConfig:
    data = load_json(args.config).get("environment", {}) if args.config else {}
    for key in ("width", "height", "seed"):
        if getattr(args, key, None) is not None:
            data[key] = getattr(args, key)
    if args.density is not None:
        data["obstacle_density"] = args.density
    return EnvironmentConfig.from_dict(data)


def cmd_plan(args) -> int:
    from navsim.visualization import animate_search, save_comparison

    env = _env_from_args(args)
    movement = MovementConfig(diagonal=not args.four_connected, corner_cutting=args.corner_cutting)
    sc = make_scenario(env)
    out = Path(args.out)
    results = {a: plan_path(sc.grid, sc.start, sc.goal, a, movement, record_expansion=True)
               for a in ("astar", "dijkstra")}
    summary = {
        "environment": {"width": env.width, "height": env.height, "obstacle_density": env.obstacle_density,
                        "actual_density": round(sc.grid.density(), 4), "seed": env.seed,
                        "start": list(sc.start), "goal": list(sc.goal)},
        "movement": movement.to_dict(),
        "results": {a: {"status": r.status.value, "path_length": r.path_length, "steps": max(len(r.path) - 1, 0),
                        "planning_time_ms": round(r.planning_time_ms, 3), "expanded_nodes": r.expanded_nodes,
                        "visited_nodes": r.visited_nodes, "path": [list(c) for c in r.path]}
                    for a, r in results.items()},
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "plan.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    title = f"{env.height}x{env.width}, density {env.obstacle_density}, {movement.label}, seed {env.seed}"
    save_comparison(out / "comparison.png", sc.grid, sc.start, sc.goal, results, title)
    if args.animate:
        for a, r in results.items():
            animate_search(out / f"search_{a}.gif", sc.grid, sc.start, sc.goal, r.expansion_order, r.path, a)
    for a, r in results.items():
        log.info("plan", extra={"fields": {"algorithm": a, "status": r.status.value, "length": r.path_length,
                                           "expanded": r.expanded_nodes, "ms": round(r.planning_time_ms, 3)}})
    print(json.dumps({a: summary["results"][a]["status"] for a in results}))
    return 0 if all(r.ok for r in results.values()) else 2


def cmd_request(args) -> int:
    from navsim.interface import handle_plan_json

    text = sys.stdin.read() if args.input == "-" else Path(args.input).read_text(encoding="utf-8")
    response = handle_plan_json(text)
    if args.output:
        Path(args.output).write_text(response, encoding="utf-8")
    else:
        print(response)
    return 0 if json.loads(response)["status"] in ("success", "no_path") else 2


def cmd_benchmark(args) -> int:
    from navsim.benchmark import run_benchmark, summarize, write_results
    from navsim.visualization import plot_benchmark

    cfg = BenchmarkConfig.from_dict(load_json(args.config).get("benchmark", {})) if args.config else BenchmarkConfig()
    t0 = time.perf_counter()
    rows = run_benchmark(cfg)
    summary = summarize(rows)
    paths = write_results(rows, summary, cfg, Path(args.out), time.perf_counter() - t0)
    plots = plot_benchmark(summary, Path(args.plots or args.out))
    bad = sum(1 for r in rows if not (r["algorithms_agree"] and r["path_valid"]))
    log.info("benchmark done", extra={"fields": {"runs": len(rows), "problems": bad,
                                                 "seconds": round(time.perf_counter() - t0, 1)}})
    print(json.dumps({"runs": len(rows), "problems": bad, "outputs": [str(p) for p in [*paths.values(), *plots]]}))
    return 0 if bad == 0 else 1


def cmd_dynamic(args) -> int:
    from navsim.dynamic import PathBlocker, simulate
    from navsim.visualization import animate_dynamic

    cfg = DynamicConfig.from_dict(load_json(args.config).get("dynamic", {})) if args.config else DynamicConfig()
    sc = make_scenario(cfg.environment)
    blocker = PathBlocker(cfg.block_every, cfg.block_lookahead, cfg.max_blocks, cfg.seed)
    res = simulate(sc.grid, sc.start, sc.goal, blocker, cfg.algorithm, cfg.movement, cfg.max_steps,
                   record_frames=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {
        "status": res.status, "steps": res.steps, "travelled_cost": round(res.travelled_cost, 4),
        "replans": res.replan_count, "start": list(sc.start), "goal": list(sc.goal),
        "applied_events": [{"step": e.step, "cell": list(e.cell)} for e in res.applied_events],
        "replan_log": [{"step": r.step, "position": list(r.position), "reason": r.reason, "success": r.success,
                        "planning_time_ms": round(r.planning_time_ms, 3), "expanded_nodes": r.expanded_nodes,
                        "new_path_length": r.new_path_length} for r in res.replans],
    }
    (out / "dynamic.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    animate_dynamic(out / "dynamic_replanning.gif", sc.start, sc.goal, res.frames, sc.grid.occupancy.copy(),
                    [r.step for r in res.replans if r.reason != "initial"], cfg.algorithm)
    print(json.dumps({k: report[k] for k in ("status", "steps", "replans", "travelled_cost")}))
    return 0 if res.status == "reached" else 2


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="navsim", description=__doc__)
    p.add_argument("--log-level", default="INFO")
    p.add_argument("--log-format", choices=("text", "json"), default="text")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("health", help="self-test; prints JSON, exit 0 if healthy")

    sp = sub.add_parser("plan", help="random scenario, run A* and Dijkstra, save figures")
    sp.add_argument("--config", help="JSON file with an 'environment' section")
    sp.add_argument("--width", type=int)
    sp.add_argument("--height", type=int)
    sp.add_argument("--density", type=float)
    sp.add_argument("--seed", type=int)
    sp.add_argument("--four-connected", action="store_true")
    sp.add_argument("--corner-cutting", action="store_true")
    sp.add_argument("--animate", action="store_true", help="also write step-by-step search GIFs")
    sp.add_argument("--out", default="outputs/plan")

    sr = sub.add_parser("request", help="answer a v1 JSON plan request (file or '-' for stdin)")
    sr.add_argument("input")
    sr.add_argument("--output")

    sb = sub.add_parser("benchmark", help="repeated A* vs Dijkstra experiments")
    sb.add_argument("--config", help="JSON file with a 'benchmark' section")
    sb.add_argument("--out", default="outputs/benchmark")
    sb.add_argument("--plots", help="directory for charts (default: --out)")

    sd = sub.add_parser("dynamic", help="dynamic obstacles with replanning; writes a GIF")
    sd.add_argument("--config", help="JSON file with a 'dynamic' section")
    sd.add_argument("--out", default="outputs/dynamic")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level, args.log_format)
    handlers = {"health": cmd_health, "plan": cmd_plan, "request": cmd_request,
                "benchmark": cmd_benchmark, "dynamic": cmd_dynamic}
    try:
        return handlers[args.command](args)
    except (ValueError, OSError) as exc:
        log.error("%s failed: %s", args.command, exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
