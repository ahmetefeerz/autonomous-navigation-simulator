import numpy as np
import pytest

from navsim.config import EnvironmentConfig, MovementConfig
from navsim.environment import (
    GridGraph,
    GridMap,
    InvalidCellError,
    is_valid_move,
    make_scenario,
    path_cost,
    validate_path,
)


def test_random_scenario_is_reproducible():
    cfg = EnvironmentConfig(width=50, height=40, obstacle_density=0.3, seed=11)
    a, b = make_scenario(cfg), make_scenario(cfg)
    assert np.array_equal(a.grid.occupancy, b.grid.occupancy)
    assert (a.start, a.goal) == (b.start, b.goal)


def test_different_seeds_differ():
    a = make_scenario(EnvironmentConfig(seed=1))
    b = make_scenario(EnvironmentConfig(seed=2))
    assert not np.array_equal(a.grid.occupancy, b.grid.occupancy)


@pytest.mark.parametrize("density", [0.0, 0.1, 0.3, 0.5])
def test_density_is_close_to_requested(density):
    sc = make_scenario(EnvironmentConfig(width=200, height=200, obstacle_density=density, seed=0))
    assert abs(sc.grid.density() - density) < 0.01


def test_sampled_endpoints_are_free_and_far_apart():
    for seed in range(20):
        cfg = EnvironmentConfig(width=30, height=30, obstacle_density=0.35, seed=seed)
        sc = make_scenario(cfg)
        assert sc.grid.is_free(sc.start) and sc.grid.is_free(sc.goal)
        assert np.hypot(*np.subtract(sc.start, sc.goal)) >= 0.5 * np.hypot(29, 29)


def test_given_endpoints_are_cleared():
    cfg = EnvironmentConfig(width=10, height=10, obstacle_density=0.9, seed=0, start=(0, 0), goal=(9, 9))
    sc = make_scenario(cfg)
    assert sc.grid.is_free((0, 0)) and sc.grid.is_free((9, 9))


def test_given_endpoint_out_of_bounds_raises():
    with pytest.raises(InvalidCellError):
        make_scenario(EnvironmentConfig(width=5, height=5, start=(0, 0), goal=(5, 0)))


@pytest.mark.parametrize("bad", [
    {"width": 0}, {"height": -3}, {"obstacle_density": 1.0}, {"obstacle_density": -0.1},
    {"seed": -1}, {"start": [1]}, {"start": [1.5, 2]}, {"unknown": 1},
])
def test_invalid_environment_config(bad):
    with pytest.raises(ValueError):
        EnvironmentConfig.from_dict(bad)


@pytest.mark.parametrize("data", [[], [[]], [[0, 2]], [[0.5, 0]], np.zeros((2, 2, 2))])
def test_invalid_occupancy_rejected(data):
    with pytest.raises(ValueError):
        GridMap(data)


def test_check_cell():
    g = GridMap.from_strings([".#", ".."])
    assert g.check_cell((1, 1), "x") == (1, 1)
    for cell in [(0, 1), (2, 0), (-1, 0), (0, 5), "ab", (1,), (True, 0), (0.0, 1)]:
        with pytest.raises(InvalidCellError):
            g.check_cell(cell, "x")


def test_occupancy_view_is_read_only():
    g = GridMap.empty(3, 3)
    with pytest.raises(ValueError):
        g.occupancy[0, 0] = True


def _cells(graph, idx):
    return sorted(graph.cell(n) for n, _ in graph.neighbors(idx))


def test_neighbors_four_and_eight_connected():
    g = GridMap.empty(3, 3)
    g4 = GridGraph(g, MovementConfig(diagonal=False))
    g8 = GridGraph(g, MovementConfig(diagonal=True))
    assert _cells(g4, g4.index((1, 1))) == [(0, 1), (1, 0), (1, 2), (2, 1)]
    assert len(_cells(g8, g8.index((1, 1)))) == 8
    assert _cells(g8, g8.index((0, 0))) == [(0, 1), (1, 0), (1, 1)]  # corner: bounds respected
    costs = dict(g8.neighbors(g8.index((1, 1))))
    assert costs[g8.index((0, 0))] == pytest.approx(2 ** 0.5)
    assert costs[g8.index((0, 1))] == 1.0


def test_corner_cutting_rules():
    # Obstacle at (0,1): diagonal (0,0)->(1,1) cuts its corner.
    g = GridMap.from_strings([".#", ".."])
    strict = GridGraph(g, MovementConfig(diagonal=True, corner_cutting=False))
    cut = GridGraph(g, MovementConfig(diagonal=True, corner_cutting=True))
    assert (1, 1) not in _cells(strict, 0)
    assert (1, 1) in _cells(cut, 0)
    # Both orthogonal cells blocked: squeezing through is never allowed.
    g2 = GridMap.from_strings([".#", "#."])
    assert (1, 1) not in _cells(GridGraph(g2, MovementConfig(True, True)), 0)
    assert not is_valid_move(g2, (0, 0), (1, 1), MovementConfig(True, True))


def test_gridgraph_matches_is_valid_move():
    rng = np.random.default_rng(5)
    for mv in (MovementConfig(False), MovementConfig(True, False), MovementConfig(True, True)):
        g = GridMap.random(12, 9, 0.35, rng)
        graph = GridGraph(g, mv)
        for r in range(g.height):
            for c in range(g.width):
                if not g.is_free((r, c)):
                    continue
                got = set(_cells(graph, graph.index((r, c))))
                want = {(r + dr, c + dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)
                        if (dr, dc) != (0, 0) and is_valid_move(g, (r, c), (r + dr, c + dc), mv)}
                assert got == want


def test_validate_path_detects_problems():
    g = GridMap.from_strings(["..", "#."])
    mv = MovementConfig(diagonal=False)
    assert validate_path(g, [(0, 0), (0, 1), (1, 1)], (0, 0), (1, 1), mv) == []
    assert validate_path(g, [], (0, 0), (1, 1), mv)
    assert validate_path(g, [(0, 0), (1, 1)], (0, 0), (1, 1), mv)  # diagonal not allowed
    assert validate_path(g, [(0, 0), (1, 0), (1, 1)], (0, 0), (1, 1), mv)  # through obstacle
    assert validate_path(g, [(0, 0), (0, 1)], (0, 0), (1, 1), mv)  # wrong end
    assert path_cost([(0, 0), (1, 1), (1, 2)]) == pytest.approx(1 + 2 ** 0.5)
