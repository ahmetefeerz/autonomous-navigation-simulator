import pytest

from navsim.config import DynamicConfig, MovementConfig
from navsim.dynamic import ObstacleEvent, PathBlocker, ScheduledEvents, simulate
from navsim.environment import GridMap, is_valid_move, make_scenario
from navsim.path_planner import plan_path

MV4 = MovementConfig(diagonal=False)


def _check_trajectory(initial: GridMap, res, movement):
    """Every move must be legal on the map as it was when the move happened."""
    grid = initial.copy()
    events = sorted(res.applied_events, key=lambda e: e.step)
    for step, (a, b) in enumerate(zip(res.trajectory, res.trajectory[1:])):
        for e in events:
            if e.step == step:
                grid.set_occupied(e.cell, e.occupied)
        if a == b:
            continue  # waited
        assert is_valid_move(grid, a, b, movement), (step, a, b)


def test_no_events_matches_static_plan():
    g = GridMap.empty(6, 6)
    res = simulate(g, (0, 0), (5, 5), ScheduledEvents([]), "astar", MV4)
    static = plan_path(g, (0, 0), (5, 5), "astar", MV4)
    assert res.status == "reached" and res.replan_count == 0
    assert res.trajectory == static.path and res.travelled_cost == static.path_length


@pytest.mark.parametrize("algo", ["astar", "dijkstra"])
def test_blocking_event_triggers_replan(algo):
    g = GridMap.empty(5, 7)
    # Straight route along row 2; drop an obstacle on it at step 2.
    events = ScheduledEvents([ObstacleEvent(2, (2, 4))])
    res = simulate(g, (2, 0), (2, 6), events, algo, MV4)
    assert res.status == "reached"
    assert res.replan_count == 1
    assert (2, 4) not in res.trajectory
    assert res.travelled_cost == 8  # 6 straight + 2 to step around
    _check_trajectory(g, res, MV4)
    assert g.is_free((2, 4))  # caller's map is untouched


def test_goal_sealed_off_reports_blocked():
    g = GridMap.from_strings(["....", "....", "...."])
    seal = [ObstacleEvent(1, (0, 2)), ObstacleEvent(1, (1, 2)), ObstacleEvent(1, (2, 2))]
    res = simulate(g, (1, 0), (1, 3), ScheduledEvents(seal), "astar", MV4)
    assert res.status == "blocked"
    assert res.replans[-1].success is False


def test_agent_waits_for_temporary_obstacle():
    g = GridMap.from_strings(["#####", ".....", "#####"])  # single corridor
    events = ScheduledEvents([ObstacleEvent(1, (1, 3)), ObstacleEvent(4, (1, 3), occupied=False)])
    res = simulate(g, (1, 0), (1, 4), events, "astar", MV4)
    assert res.status == "reached"
    assert res.steps > 4 and res.trajectory[1:5] == [(1, 1)] * 4  # waited until step 4 removal
    assert len(res.trajectory) == res.steps + 1
    _check_trajectory(g, res, MV4)


def test_event_on_agent_cell_is_skipped():
    g = GridMap.empty(1, 4)
    res = simulate(g, (0, 0), (0, 3), ScheduledEvents([ObstacleEvent(0, (0, 0))]), "astar", MV4)
    assert res.status == "reached" and len(res.skipped_events) == 1


def test_no_initial_path():
    g = GridMap.from_strings([".#."])
    assert simulate(g, (0, 0), (0, 2), ScheduledEvents([])).status == "no_path"


def test_max_steps():
    g = GridMap.empty(1, 10)
    assert simulate(g, (0, 0), (0, 9), ScheduledEvents([]), max_steps=3).status == "max_steps"


def test_path_blocker_scenario_is_reproducible_and_valid():
    cfg = DynamicConfig()
    sc = make_scenario(cfg.environment)

    def run():
        b = PathBlocker(cfg.block_every, cfg.block_lookahead, cfg.max_blocks, cfg.seed)
        return simulate(sc.grid, sc.start, sc.goal, b, cfg.algorithm, cfg.movement, record_frames=True)

    a, b = run(), run()
    assert a.trajectory == b.trajectory and a.applied_events == b.applied_events
    assert a.status == "reached" and a.replan_count >= 1
    assert len(a.frames) == a.steps + 1
    _check_trajectory(sc.grid, a, cfg.movement)


def test_scheduled_events_validation():
    with pytest.raises(ValueError):
        ScheduledEvents([ObstacleEvent(-1, (0, 0))])
    with pytest.raises(ValueError):
        PathBlocker(0, 1, 1, 0)
