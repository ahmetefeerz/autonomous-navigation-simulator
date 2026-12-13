import json
import subprocess
import sys

import pytest

from navsim.benchmark import run_benchmark, summarize, write_results
from navsim.config import BenchmarkConfig, MovementConfig, load_json
from navsim.visualization import plot_benchmark

TINY = BenchmarkConfig(sizes=(12, 20), densities=(0.1, 0.35), scenarios_per_cell=4, repeats=2,
                       movements=(MovementConfig(False), MovementConfig(True)))


@pytest.fixture(scope="module")
def tiny_rows():
    return run_benchmark(TINY, progress=False)


def test_benchmark_rows_complete_and_consistent(tiny_rows):
    assert len(tiny_rows) == 2 * 2 * 2 * 4 * 2
    assert all(r["path_valid"] and r["algorithms_agree"] for r in tiny_rows)
    for r in tiny_rows:
        assert r["time_ms"] > 0 and r["peak_mem_kib"] > 0
        assert (r["path_length"] is None) == (not r["found"])


def test_benchmark_is_reproducible(tiny_rows):
    again = run_benchmark(TINY, progress=False)
    strip = lambda rs: [{k: v for k, v in r.items() if not k.startswith(("time", "peak"))} for r in rs]  # noqa: E731
    assert strip(again) == strip(tiny_rows)


def test_summary_and_outputs(tiny_rows, tmp_path):
    summary = summarize(tiny_rows)
    assert len(summary) == 2 * 2 * 2 * 2
    astar_rows = [s for s in summary if s["algorithm"] == "astar"]
    assert all("time_ratio_vs_dijkstra" in s for s in astar_rows)
    paths = write_results(tiny_rows, summary, TINY, tmp_path, 1.0)
    payload = json.loads(paths["json"].read_text())
    assert payload["mismatches"] == 0 and payload["total_runs"] == len(tiny_rows)
    plots = plot_benchmark(summary, tmp_path)
    assert len(plots) >= 6 and all(p.stat().st_size > 1000 for p in plots)


def test_bundled_configs_parse(root):
    from navsim.config import DynamicConfig, EnvironmentConfig

    for name in ("default.json", "benchmark.json", "benchmark_quick.json"):
        data = load_json(root / "configs" / name)
        if "environment" in data:
            EnvironmentConfig.from_dict(data["environment"])
        if "benchmark" in data:
            BenchmarkConfig.from_dict(data["benchmark"])
        if "dynamic" in data:
            DynamicConfig.from_dict(data["dynamic"])


def test_config_errors():
    with pytest.raises(ValueError):
        BenchmarkConfig.from_dict({"algorithms": ["bfs"]})
    with pytest.raises(ValueError):
        BenchmarkConfig.from_dict({"sizes": []})
    with pytest.raises(ValueError):
        load_json("does/not/exist.json")


def _run(root, *args):
    return subprocess.run([sys.executable, str(root / "main.py"), "--log-level", "WARNING", *args],
                          capture_output=True, text=True, cwd=root, timeout=300)


def test_cli_health(root):
    p = _run(root, "health")
    assert p.returncode == 0, p.stderr
    assert json.loads(p.stdout)["status"] == "ok"


def test_cli_plan_and_dynamic(root, tmp_path):
    p = _run(root, "plan", "--config", "configs/default.json", "--width", "25", "--height", "20",
             "--animate", "--out", str(tmp_path / "plan"))
    assert p.returncode == 0, p.stderr
    for name in ("plan.json", "comparison.png", "search_astar.gif", "search_dijkstra.gif"):
        assert (tmp_path / "plan" / name).stat().st_size > 0
    plan = json.loads((tmp_path / "plan" / "plan.json").read_text())
    assert plan["results"]["astar"]["path_length"] == pytest.approx(plan["results"]["dijkstra"]["path_length"])

    d = _run(root, "dynamic", "--config", "configs/default.json", "--out", str(tmp_path / "dyn"))
    assert d.returncode == 0, d.stderr
    assert json.loads(d.stdout)["status"] == "reached"
    assert (tmp_path / "dyn" / "dynamic_replanning.gif").stat().st_size > 0


def test_cli_request_and_errors(root, tmp_path):
    out = tmp_path / "resp.json"
    p = _run(root, "request", "examples/plan_request.json", "--output", str(out))
    assert p.returncode == 0, p.stderr
    assert json.loads(out.read_text())["status"] == "success"
    bad = tmp_path / "bad.json"
    bad.write_text('{"schema_version": "1.0.0"}')
    assert _run(root, "request", str(bad)).returncode == 2
    assert _run(root, "plan", "--config", "missing.json").returncode == 1
    assert _run(root, "plan", "--density", "1.5", "--out", str(tmp_path / "x")).returncode == 1
