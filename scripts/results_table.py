"""Render Markdown tables from docs/results/benchmark_results.json (used for the README)."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def fmt(v, nd=2):
    return "-" if v is None else f"{v:.{nd}f}"


def main(path: str = "docs/results/benchmark_results.json") -> None:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = data["summary"]
    env = data["environment"]
    cfg = data["config"]
    print(f"Machine: {env['processor']}, {env['platform']}, {env['implementation']} {env['python']}, "
          f"NumPy {env['numpy']}. {data['total_runs']} runs in {data['wall_seconds']:.0f} s; "
          f"algorithm mismatches: {data['mismatches']}; invalid paths: {data['invalid_paths']}. "
          f"{cfg['scenarios_per_cell']} scenarios per cell, median of {cfg['repeats']} timed repeats.\n")
    by = {(r["size"], r["density"], r["movement"], r["algorithm"]): r for r in rows}
    for movement in sorted({r["movement"] for r in rows}):
        print(f"**{movement}**\n")
        print("| size | density | success | A\\* ms | Dijkstra ms | time ratio A\\*/D | A\\* faster in "
              "| A\\* expanded | Dijkstra expanded | expanded ratio | A\\* KiB | Dijkstra KiB |")
        print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for size in sorted({r["size"] for r in rows}):
            for dens in sorted({r["density"] for r in rows}):
                a = by.get((size, dens, movement, "astar"))
                d = by.get((size, dens, movement, "dijkstra"))
                if not a or not d:
                    continue
                print(f"| {size} | {dens} | {a['success_rate']:.0%} | {fmt(a['time_ms_median'], 3)} | "
                      f"{fmt(d['time_ms_median'], 3)} | {fmt(a.get('time_ratio_vs_dijkstra'))} | "
                      f"{a.get('astar_faster_fraction', 0):.0%} | {a['expanded_median']:.0f} | "
                      f"{d['expanded_median']:.0f} | {fmt(a.get('expanded_ratio_vs_dijkstra'))} | "
                      f"{fmt(a['peak_mem_kib_median'], 0)} | {fmt(d['peak_mem_kib_median'], 0)} |")
        print()
    # Unreachable-goal cases: where A* cannot beat Dijkstra.
    print("**Unreachable goals** (median ms over unsolved scenarios only)\n")
    print("| movement | size | density | unsolved | A\\* ms | Dijkstra ms |")
    print("|---|---:|---:|---:|---:|---:|")
    for (size, dens, movement, algo), a in sorted(by.items()):
        if algo != "astar" or a["time_ms_median_unsolved"] is None:
            continue
        d = by[(size, dens, movement, "dijkstra")]
        n = round((1 - a["success_rate"]) * a["scenarios"])
        print(f"| {movement} | {size} | {dens} | {n}/{a['scenarios']} | {fmt(a['time_ms_median_unsolved'], 3)} | "
              f"{fmt(d['time_ms_median_unsolved'], 3)} |")


if __name__ == "__main__":
    main(*sys.argv[1:])
