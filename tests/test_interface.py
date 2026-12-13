import json

import jsonschema
import pytest
from referencing import Registry, Resource

from navsim.config import MovementConfig
from navsim.environment import GridMap, validate_path
from navsim.interface import SCHEMA_VERSION, build_request, handle_plan_json, handle_plan_request


@pytest.fixture(scope="module")
def validators(root):
    schemas = {p.name: json.loads(p.read_text()) for p in (root / "schemas").glob("*.json")}
    registry = Registry().with_resources(
        (s["$id"], Resource.from_contents(s)) for s in schemas.values()
    )
    mk = lambda name: jsonschema.Draft202012Validator(schemas[name], registry=registry)  # noqa: E731
    return mk("plan_request.v1.json"), mk("plan_response.v1.json")


GRID = GridMap.from_strings([".....", "..#..", "..#..", "..#..", "....."])


def _estimate(x, y, **kw):
    return {"schema_version": "1.0.0", "frame": "map", "x": x, "y": y, **kw}


def test_success_response_conforms_to_schema(validators):
    req_v, resp_v = validators
    req = build_request(GRID, (2, 4), start=(2, 0), movement=MovementConfig(diagonal=False))
    req_v.validate(req)
    resp = handle_plan_request(req)
    resp_v.validate(resp)
    assert resp["status"] == "success" and resp["schema_version"] == SCHEMA_VERSION
    assert resp["path_length"] == 8 and resp["start_source"] == "request"
    path = [tuple(c) for c in resp["path"]]
    assert validate_path(GRID, path, (2, 0), (2, 4), MovementConfig(diagonal=False)) == []


def test_estimated_position_sets_start(validators):
    req_v, resp_v = validators
    # resolution 0.5 m, origin (10, 20): x=10.3 -> col 0, y=21.2 -> row 2.
    est = _estimate(10.3, 21.2, covariance=[[0.04, 0.0], [0.0, 0.01]], timestamp=12.5, source="gps-imu-ekf")
    req = build_request(GRID, (2, 4), estimated_position=est, resolution=0.5, origin=(10.0, 20.0))
    req_v.validate(req)
    resp = handle_plan_request(req)
    resp_v.validate(resp)
    assert resp["status"] == "success"
    assert resp["start"] == [2, 0] and resp["start_source"] == "estimated_position"
    assert resp["position_std_cells"] == pytest.approx(0.2 / 0.5)


def test_estimate_inside_obstacle_or_outside_map(validators):
    _, resp_v = validators
    inside = handle_plan_request(build_request(GRID, (2, 4), estimated_position=_estimate(2.5, 1.5)))
    outside = handle_plan_request(build_request(GRID, (2, 4), estimated_position=_estimate(-3.0, 1.0)))
    for r in (inside, outside):
        resp_v.validate(r)
        assert r["status"] == "invalid_start" and r["path"] == []


def test_no_path_response(validators):
    _, resp_v = validators
    g = GridMap.from_strings([".#."])
    r = handle_plan_request(build_request(g, (0, 2), start=(0, 0)))
    resp_v.validate(r)
    assert r["status"] == "no_path" and r["path_length"] is None


@pytest.mark.parametrize("mutate,needle", [
    (lambda r: r.update(schema_version="2.0.0"), "unsupported"),
    (lambda r: r.pop("schema_version"), "schema_version"),
    (lambda r: r.update(algorithm="bfs"), "algorithm"),
    (lambda r: r.update(heuristic="manhattan"), "admissible"),
    (lambda r: r.update(movement={"diagonal": "yes"}), "movement"),
    (lambda r: r.update(extra=1), "unknown"),
    (lambda r: r.pop("start"), "start"),
    (lambda r: r.update(goal=[1]), "goal"),
    (lambda r: r["occupancy_grid"].update(width=4), "data"),
    (lambda r: r["occupancy_grid"]["data"][0].__setitem__(0, 7), "0 (free)"),
    (lambda r: r["occupancy_grid"].update(resolution=0), "resolution"),
    (lambda r: r.update(estimated_position={"schema_version": "1.0.0", "x": "a", "y": 1}), "x/y"),
    (lambda r: r.update(estimated_position={"schema_version": "1.0.0", "x": 1, "y": 1, "frame": "utm"}), "frame"),
])
def test_invalid_requests(validators, mutate, needle):
    _, resp_v = validators
    req = build_request(GRID, (2, 4), start=(2, 0))
    mutate(req)
    r = handle_plan_request(req)
    resp_v.validate(r)
    assert r["status"] == "invalid_request"
    assert any(needle in e for e in r["errors"]), r["errors"]


def test_non_object_and_bad_json():
    assert handle_plan_request([1, 2])["status"] == "invalid_request"
    assert json.loads(handle_plan_json("{not json"))["status"] == "invalid_request"


def test_json_round_trip_and_example_file(root, validators):
    req_v, resp_v = validators
    example = json.loads((root / "examples" / "plan_request.json").read_text())
    req_v.validate(example)
    resp = json.loads(handle_plan_json(json.dumps(example)))
    resp_v.validate(resp)
    assert resp["status"] == "success"


def test_runs_without_sensor_fusion():
    # Same request with and without estimate fields yields identical plans when cells coincide.
    a = handle_plan_request(build_request(GRID, (2, 4), start=(2, 0)))
    b = handle_plan_request(build_request(GRID, (2, 4), estimated_position=_estimate(0.5, 2.5)))
    assert a["path"] == b["path"]
