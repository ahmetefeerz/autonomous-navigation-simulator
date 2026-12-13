"""Static figures, search/replanning animations and benchmark plots (matplotlib, Agg backend)."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import animation  # noqa: E402

from .config import Cell  # noqa: E402
from .environment import GridMap  # noqa: E402

FREE_RGB = np.array([0.97, 0.97, 0.95])
OBST_RGB = np.array([0.18, 0.20, 0.24])
EXPLORED_RGB = np.array([0.55, 0.75, 0.95])
NEW_OBST_RGB = np.array([0.85, 0.25, 0.25])
PATH_COLOR = "#f28e2b"
START_COLOR = "#2ca02c"
GOAL_COLOR = "#d62728"
ALGO_COLORS = {"astar": "#4e79a7", "dijkstra": "#e15759"}


def _base_image(occupancy: np.ndarray) -> np.ndarray:
    img = np.empty(occupancy.shape + (3,))
    img[:] = FREE_RGB
    img[occupancy] = OBST_RGB
    return img


def _paint_explored(img: np.ndarray, explored: Sequence[Cell]) -> None:
    if not explored:
        return
    rows, cols = np.array(explored).T
    # Older expansions lighter, newer darker: shows the search frontier growth.
    t = np.linspace(0.35, 1.0, len(explored))[:, None]
    img[rows, cols] = FREE_RGB * (1 - t) + EXPLORED_RGB * t


def draw_grid(
    ax: plt.Axes,
    grid: GridMap,
    start: Cell,
    goal: Cell,
    path: Sequence[Cell] = (),
    explored: Sequence[Cell] = (),
    title: str = "",
) -> None:
    img = _base_image(grid.occupancy)
    _paint_explored(img, explored)
    ax.imshow(img, interpolation="nearest", origin="upper")
    if len(path) > 1:
        pr, pc = np.array(path).T
        ax.plot(pc, pr, color=PATH_COLOR, lw=2.2, solid_capstyle="round", label="route")
    ms = max(4, min(12, 400 / max(grid.shape)))
    ax.plot(start[1], start[0], "o", color=START_COLOR, ms=ms, mec="white", mew=1.2, label="start")
    ax.plot(goal[1], goal[0], "*", color=GOAL_COLOR, ms=ms * 1.5, mec="white", mew=1.0, label="goal")
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=10)


def save_comparison(
    out: Path, grid: GridMap, start: Cell, goal: Cell, results: dict[str, object], suptitle: str = ""
) -> Path:
    """Side-by-side explored nodes + route for each algorithm. `results`: name -> PlanResult."""
    fig, axes = plt.subplots(1, len(results), figsize=(5.2 * len(results), 5.0), squeeze=False)
    for ax, (name, res) in zip(axes[0], results.items()):
        length = f"{res.path_length:.2f}" if res.path_length is not None else "-"
        draw_grid(ax, grid, start, goal, res.path, res.expansion_order or (),
                  f"{name}: {res.status.value}, length {length}\n"
                  f"expanded {res.expanded_nodes}, {res.planning_time_ms:.2f} ms")
    handles, labels = axes[0][0].get_legend_handles_labels()
    handles.append(plt.Rectangle((0, 0), 1, 1, color=EXPLORED_RGB))
    labels.append("expanded (darker = later)")
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=8, frameon=False)
    if suptitle:
        fig.suptitle(suptitle, fontsize=11)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def animate_search(
    out: Path, grid: GridMap, start: Cell, goal: Cell, expansion_order: Sequence[Cell],
    path: Sequence[Cell], title: str = "", frames: int = 60, fps: int = 15,
) -> Path:
    """Step-by-step GIF: expansions appear in order, then the final route."""
    n = len(expansion_order)
    cuts = sorted(set(np.linspace(0, n, max(2, frames)).astype(int).tolist()))
    fig, ax = plt.subplots(figsize=(5, 5))

    def frame(i: int):
        ax.clear()
        done = i >= len(cuts)
        k = n if done else cuts[i]
        draw_grid(ax, grid, start, goal, path if done else (), expansion_order[:k],
                  f"{title}  expanded {k}/{n}" if title else f"expanded {k}/{n}")

    hold = max(1, fps)  # ~1 s on the final frame
    anim = animation.FuncAnimation(fig, frame, frames=len(cuts) + hold, interval=1000 / fps)
    out.parent.mkdir(parents=True, exist_ok=True)
    anim.save(out, writer=animation.PillowWriter(fps=fps))
    plt.close(fig)
    return out


def animate_dynamic(out: Path, start: Cell, goal: Cell, frames_data: list[dict],
                    initial: np.ndarray, replan_steps: Sequence[int] = (), title: str = "",
                    fps: int = 8) -> Path:
    """GIF of the agent travelling; obstacles added during the run are drawn red."""
    h, w = initial.shape
    fig, ax = plt.subplots(figsize=(5.5, 5.5 * h / w + 0.9))
    positions = [f["position"] for f in frames_data]

    def frame(i: int):
        ax.clear()
        i = min(i, len(frames_data) - 1)
        f = frames_data[i]
        occ = f["occupancy"]
        img = _base_image(occ)
        img[occ & ~initial] = NEW_OBST_RGB
        ax.imshow(img, interpolation="nearest")
        trail = positions[: i + 1]
        if len(f["route"]) > 1:
            rr, rc = np.array(f["route"]).T
            ax.plot(rc, rr, "--", color=PATH_COLOR, lw=1.5, alpha=0.9)
        if len(trail) > 1:
            tr, tc = np.array(trail).T
            ax.plot(tc, tr, color="#59a14f", lw=2.2)
        ax.plot(start[1], start[0], "o", color=START_COLOR, ms=7, mec="white")
        ax.plot(goal[1], goal[0], "*", color=GOAL_COLOR, ms=12, mec="white")
        pr, pc = f["position"]
        ax.plot(pc, pr, "o", color="#1f1f1f", ms=8, mec="yellow", mew=1.5)
        ax.set_xticks([])
        ax.set_yticks([])
        replans = sum(1 for s in replan_steps if s <= f["step"])
        ax.set_title(f"{title}  step {f['step']}  replans {replans}", fontsize=9)
        ax.legend(handles=[
            plt.Line2D([], [], color="#59a14f", lw=2, label="travelled"),
            plt.Line2D([], [], color=PATH_COLOR, ls="--", lw=1.5, label="current plan"),
            plt.Rectangle((0, 0), 1, 1, color=NEW_OBST_RGB, label="new obstacle"),
        ], loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=3, fontsize=7, frameon=False)
        fig.tight_layout()

    anim = animation.FuncAnimation(fig, frame, frames=len(frames_data) + fps, interval=1000 / fps)
    out.parent.mkdir(parents=True, exist_ok=True)
    anim.save(out, writer=animation.PillowWriter(fps=fps))
    plt.close(fig)
    return out


def plot_benchmark(summary: list[dict], outdir: Path) -> list[Path]:
    """Comparison charts from `benchmark.summarize` rows. One subplot per movement model."""
    outdir.mkdir(parents=True, exist_ok=True)
    movements = sorted({r["movement"] for r in summary})
    sizes = sorted({r["size"] for r in summary})
    densities = sorted({r["density"] for r in summary})
    outputs = []

    def by(metric: str, x_key: str, fixed_key: str, fixed_val, movement: str):
        series = defaultdict(list)
        for r in sorted(summary, key=lambda r: r[x_key]):
            if r["movement"] == movement and r[fixed_key] == fixed_val:
                series[r["algorithm"]].append((r[x_key], r[metric]))
        return series

    def line_figure(fname, metric, ylabel, x_key, fixed_key, fixed_val, logy=False, title=""):
        fig, axes = plt.subplots(1, len(movements), figsize=(5 * len(movements), 3.8), squeeze=False)
        for ax, mv in zip(axes[0], movements):
            for algo, pts in by(metric, x_key, fixed_key, fixed_val, mv).items():
                xs, ys = zip(*pts)
                ax.plot(xs, ys, "o-", color=ALGO_COLORS.get(algo), label=algo, lw=1.8)
            ax.set_title(f"{mv}", fontsize=10)
            ax.set_xlabel("grid side (cells)" if x_key == "size" else "obstacle density")
            ax.set_ylabel(ylabel)
            if logy:
                ax.set_yscale("log")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
        fig.suptitle(title, fontsize=11)
        fig.tight_layout()
        p = outdir / fname
        fig.savefig(p, dpi=130)
        plt.close(fig)
        outputs.append(p)

    mid_density = densities[len(densities) // 2]
    big = sizes[-1]
    line_figure("time_vs_size.png", "time_ms_median", "median search time (ms)", "size", "density",
                mid_density, logy=True, title=f"Search time vs grid size (density {mid_density})")
    line_figure("expanded_vs_size.png", "expanded_median", "median expanded nodes", "size", "density",
                mid_density, logy=True, title=f"Expanded nodes vs grid size (density {mid_density})")
    line_figure("expanded_vs_density.png", "expanded_median", "median expanded nodes", "density",
                "size", big, title=f"Expanded nodes vs obstacle density ({big}x{big})")
    line_figure("time_vs_density.png", "time_ms_median", "median search time (ms)", "density",
                "size", big, title=f"Search time vs obstacle density ({big}x{big})")
    line_figure("success_vs_density.png", "success_rate", "success rate", "density", "size", big,
                title=f"Reachable goals vs obstacle density ({big}x{big})")
    if any(r.get("peak_mem_kib_median") is not None for r in summary):
        line_figure("memory_vs_size.png", "peak_mem_kib_median", "median peak Python alloc (KiB)",
                    "size", "density", mid_density, logy=True,
                    title=f"Search memory vs grid size (density {mid_density})")

    # Heatmap of the A*/Dijkstra time ratio per (size, density).
    ratio_rows = [r for r in summary if r["algorithm"] == "astar" and r.get("time_ratio_vs_dijkstra")]
    if ratio_rows:
        fig, axes = plt.subplots(1, len(movements), figsize=(4.6 * len(movements), 3.8), squeeze=False)
        for ax, mv in zip(axes[0], movements):
            mat = np.full((len(sizes), len(densities)), np.nan)
            for r in ratio_rows:
                if r["movement"] == mv:
                    mat[sizes.index(r["size"]), densities.index(r["density"])] = r["time_ratio_vs_dijkstra"]
            im = ax.imshow(mat, cmap="RdBu_r", vmin=0, vmax=2, origin="lower")
            for (i, j), v in np.ndenumerate(mat):
                if not np.isnan(v):
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8)
            ax.set_xticks(range(len(densities)), [str(d) for d in densities])
            ax.set_yticks(range(len(sizes)), [str(s) for s in sizes])
            ax.set_xlabel("obstacle density")
            if ax is axes[0][0]:
                ax.set_ylabel("grid side")
            ax.set_title(mv, fontsize=10)
        fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8, label="median time A* / Dijkstra")
        fig.suptitle("Per-scenario time ratio (<1: A* faster)", fontsize=11)
        p = outdir / "time_ratio_heatmap.png"
        fig.savefig(p, dpi=130, bbox_inches="tight")
        plt.close(fig)
        outputs.append(p)
    return outputs
