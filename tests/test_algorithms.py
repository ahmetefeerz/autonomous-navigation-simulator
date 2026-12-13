import math

import numpy as np
import pytest
from conftest import MOVEMENTS, SQRT2, reference_costs

from navsim.astar import astar, grid_heuristic
from navsim.config import MovementConfig
from navsim.dijkstra import dijkstra
from navsim.environment import GridGraph, GridMap, path_cost, validate_path
from navsim.path_planner import PlanStatus, plan_path
from navsim.search import DictGraph

ALGOS = ["astar", "dijkstra"]


# ---- known small graphs (explicit adjacency, textbook-style) ----

# Classic 6-node undirected example.
GRAPH = {
    "A": {"B": 7, "C": 9, "F": 14},
    "B": {"A": 7, "C": 10, "D": 15},
    "C": {"A": 9, "B": 10, "D": 11, "F": 2},
    "D": {"B": 15, "C": 11, "E": 6},
    "E": {"D": 6, "F": 9},
    "F": {"A": 14, "C": 2, "E": 9},
}
# Hand-computed, each optimum unique: A->E = A-C-F-E = 20 (A-F-E 23, A-C-D-E 26);
# A->D = A-C-D = 20 (A-B-D 22); A->F = A-C-F = 11 (direct 14); A->B = 7.
KNOWN = {("A", "E"): (20, ["A", "C", "F", "E"]), ("A", "F"): (11, ["A", "C", "F"]),
         ("A", "B"): (7, ["A", "B"]), ("A", "D"): (20, ["A", "C", "D"])}


@pytest.mark.parametrize("pair", list(KNOWN))
def test_known_graph_dijkstra(pair):
    cost, path = KNOWN[pair]
    r = dijkstra(DictGraph(GRAPH), *pair)
    assert r.cost == cost and r.path == path


@pytest.mark.parametrize("pair", list(KNOWN))
def test_known_graph_astar_zero_and_admissible_heuristic(pair):
    cost, path = KNOWN[pair]
    g = DictGraph(GRAPH)
    assert astar(g, *pair, lambda n: 0).cost == cost
    # Exact remaining distance is admissible (and consistent): A* must still be optimal.
    exact = {n: dijkstra(g, n, pair[1]).cost for n in g.nodes()}
    r = astar(g, *pair, exact.__getitem__)
    assert r.cost == cost and r.path == path


def test_astar_reopens_with_admissible_but_inconsistent_heuristic():
    # h(C)=3 equals the true C->G distance (admissible) but h(C) > c(C,B) + h(B) (inconsistent).
    # B is expanded first via S->B (g=4) and must be reopened when S->C->B (g=2) appears.
    edges = {"S": {"B": 4, "C": 1}, "C": {"B": 1}, "B": {"G": 2}, "G": {}}
    h = {"S": 0, "B": 0, "C": 3, "G": 0}
    r = astar(DictGraph(edges), "S", "G", h.__getitem__)
    assert r.cost == 4 and r.path == ["S", "C", "B", "G"]


def test_dictgraph_rejects_negative_costs():
    with pytest.raises(ValueError):
        DictGraph({"a": {"b": -1}})


# ---- grid scenarios ----

@pytest.mark.parametrize("algo", ALGOS)
def test_direct_path_on_empty_grid(algo):
    g = GridMap.empty(10, 10)
    r4 = plan_path(g, (0, 0), (0, 9), algo, MovementConfig(diagonal=False))
    assert r4.ok and r4.path_length == 9 and len(r4.path) == 10
    r8 = plan_path(g, (0, 0), (9, 9), algo, MovementConfig(diagonal=True))
    assert r8.path_length == pytest.approx(9 * SQRT2) and len(r8.path) == 10
    r8b = plan_path(g, (0, 0), (3, 9), algo, MovementConfig(diagonal=True))
    assert r8b.path_length == pytest.approx(6 + 3 * SQRT2)  # octile distance


@pytest.mark.parametrize("algo", ALGOS)
@pytest.mark.parametrize("mv", MOVEMENTS, ids=lambda m: m.label)
def test_obstacle_avoidance_known_optimum(algo, mv):
    from main import HEALTH_MAP, HEALTH_OPTIMA

    g = GridMap.from_strings(HEALTH_MAP)
    r = plan_path(g, (2, 0), (2, 4), algo, mv)
    assert r.ok
    assert r.path_length == pytest.approx(HEALTH_OPTIMA[mv])
    assert validate_path(g, r.path, (2, 0), (2, 4), mv) == []
    assert all(not g.occupancy[c] for c in r.path)


@pytest.mark.parametrize("algo", ALGOS)
@pytest.mark.parametrize("mv", MOVEMENTS, ids=lambda m: m.label)
def test_unreachable_target(algo, mv):
    g = GridMap.from_strings([
        "....#...",
        "....#...",
        "....#...",
        "....#...",
    ])
    r = plan_path(g, (0, 0), (3, 7), algo, mv)
    assert r.status is PlanStatus.NO_PATH and r.path == [] and r.path_length is None
    # The whole left component (16 cells) is explored before giving up.
    assert r.expanded_nodes == 16 and r.visited_nodes == 16


def test_no_squeezing_between_diagonal_obstacles():
    sq = GridMap.from_strings([".#", "#."])
    for mv in MOVEMENTS:
        assert plan_path(sq, (0, 0), (1, 1), "astar", mv).status is PlanStatus.NO_PATH
    walled = GridMap.from_strings(["..#.", "..#.", "##..", "...."])
    assert plan_path(walled, (0, 0), (0, 3), "astar", MovementConfig(True, True)).status is PlanStatus.NO_PATH


@pytest.mark.parametrize("algo", ALGOS)
def test_start_equals_goal(algo):
    r = plan_path(GridMap.empty(4, 4), (2, 2), (2, 2), algo)
    assert r.ok and r.path == [(2, 2)] and r.path_length == 0 and r.expanded_nodes == 0


@pytest.mark.parametrize("algo", ALGOS)
def test_invalid_coordinates(algo):
    g = GridMap.from_strings(["..#", "..."])
    assert plan_path(g, (5, 0), (0, 0), algo).status is PlanStatus.INVALID_START
    assert plan_path(g, (-1, 0), (0, 0), algo).status is PlanStatus.INVALID_START
    assert plan_path(g, (0, 2), (0, 0), algo).status is PlanStatus.INVALID_START  # occupied
    assert plan_path(g, (0, 0), (0, 3), algo).status is PlanStatus.INVALID_GOAL
    assert plan_path(g, (0, 0), (0, 2), algo).status is PlanStatus.INVALID_GOAL
    assert plan_path(g, (0, 0), "x", algo).status is PlanStatus.INVALID_GOAL


def test_bad_algorithm_and_inadmissible_heuristic_raise():
    g = GridMap.empty(3, 3)
    with pytest.raises(ValueError):
        plan_path(g, (0, 0), (2, 2), "bfs")
    with pytest.raises(ValueError):
        plan_path(g, (0, 0), (2, 2), "astar", MovementConfig(diagonal=True), heuristic="manhattan")
    with pytest.raises(ValueError):
        grid_heuristic("nope", 0, 3)


@pytest.mark.parametrize("algo", ALGOS)
def test_diagonal_shortens_path(algo):
    g = GridMap.empty(6, 6)
    r4 = plan_path(g, (0, 0), (5, 5), algo, MovementConfig(diagonal=False))
    r8 = plan_path(g, (0, 0), (5, 5), algo, MovementConfig(diagonal=True))
    assert r4.path_length == 10 and r8.path_length == pytest.approx(5 * SQRT2)
    assert any(a[0] != b[0] and a[1] != b[1] for a, b in zip(r8.path, r8.path[1:]))


@pytest.mark.parametrize("algo", ALGOS)
def test_corner_cutting_restriction(algo):
    # Obstacle at (0,1): the diagonal (0,0)->(1,1) grazes its corner.
    g = GridMap.from_strings([".#", ".."])
    strict = plan_path(g, (0, 0), (1, 1), algo, MovementConfig(True, False))
    cut = plan_path(g, (0, 0), (1, 1), algo, MovementConfig(True, True))
    assert strict.path == [(0, 0), (1, 0), (1, 1)] and strict.path_length == 2
    assert cut.path == [(0, 0), (1, 1)] and cut.path_length == pytest.approx(SQRT2)


@pytest.mark.parametrize("heuristic", ["octile", "euclidean", "zero"])
def test_astar_heuristics_are_optimal_8conn(heuristic):
    rng = np.random.default_rng(3)
    mv = MovementConfig(diagonal=True)
    for _ in range(10):
        g = GridMap.random(15, 15, 0.3, rng)
        g.set_occupied((0, 0), False)
        g.set_occupied((14, 14), False)
        ref = plan_path(g, (0, 0), (14, 14), "dijkstra", mv)
        r = plan_path(g, (0, 0), (14, 14), "astar", mv, heuristic=heuristic)
        assert r.status == ref.status
        if r.ok:
            assert r.path_length == pytest.approx(ref.path_length)


@pytest.mark.parametrize("mv", MOVEMENTS, ids=lambda m: m.label)
def test_shortest_path_matches_bellman_ford_reference(mv):
    """Both planners vs an independent Bellman-Ford on random maps, every reachable goal checked
    for a sample of targets."""
    rng = np.random.default_rng(42)
    checked = 0
    for trial in range(12):
        g = GridMap.random(11, 13, [0.15, 0.3, 0.45][trial % 3], rng)
        free = g.free_cells()
        start = tuple(int(v) for v in free[rng.integers(len(free))])
        ref = reference_costs(g, start, mv)
        graph = GridGraph(g, mv)
        for k in rng.choice(len(free), size=min(15, len(free)), replace=False):
            goal = tuple(int(v) for v in free[k])
            for algo in ALGOS:
                r = plan_path(g, start, goal, algo, mv, graph=graph)
                if goal in ref:
                    assert r.ok, (trial, start, goal, algo)
                    assert r.path_length == pytest.approx(ref[goal], abs=1e-9)
                    assert path_cost(r.path) == pytest.approx(r.path_length)
                    assert validate_path(g, r.path, start, goal, mv) == []
                    checked += 1
                else:
                    assert r.status is PlanStatus.NO_PATH
    assert checked > 100


def test_results_are_deterministic():
    rng = np.random.default_rng(9)
    g = GridMap.random(40, 40, 0.3, rng)
    g.set_occupied((0, 0), False)
    g.set_occupied((39, 39), False)
    for algo in ALGOS:
        a = plan_path(g, (0, 0), (39, 39), algo)
        b = plan_path(g, (0, 0), (39, 39), algo)
        assert a.path == b.path and a.expanded_nodes == b.expanded_nodes


def test_expansion_recording():
    g = GridMap.empty(5, 5)
    r = plan_path(g, (0, 0), (4, 4), "dijkstra", record_expansion=True)
    assert len(r.expansion_order) == r.expanded_nodes
    assert r.expansion_order[0] == (0, 0)
    assert plan_path(g, (0, 0), (4, 4), "astar").expansion_order is None


def test_unreachable_cost_is_inf_at_search_level():
    g = GridMap.from_strings([".#."])
    graph = GridGraph(g, MovementConfig())
    r = dijkstra(graph, 0, 2)
    assert not r.found and math.isinf(r.cost)


@pytest.mark.parametrize("mv", MOVEMENTS[:2], ids=lambda m: m.label)
def test_astar_expands_only_the_path_on_open_grid(mv):
    # Exact heuristic + h tie-break: one expansion per step. Regression for float-noise ties in f
    # (8-connected costs once expanded 8649 nodes for a 188-step path here).
    r = plan_path(GridMap.empty(256, 256), (39, 234), (147, 46), "astar", mv)
    assert r.expanded_nodes == len(r.path) - 1
