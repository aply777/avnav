"""The traffic-light world and the ground truth recorded in it (issue #32)."""

from __future__ import annotations

import math
import re
from pathlib import Path

import pytest

from avnav.core.evaluation.route import lane_offset_for_world
from tools.record_dataset import (
    EGO_FRONT_FROM_REAR_AXLE_M,
    SURFACE_MODELS,
    start_position,
    traffic_light_label,
    traffic_light_truth,
)

WORLD = Path(__file__).resolve().parent.parent / "worlds" / "avnav_traffic_light.wbt"
ALONG_X = (1.0, 0.0)


def _block(name: str) -> str:
    text = WORLD.read_text(encoding="utf-8")
    start = text.index(f"DEF {name} ")
    return text[start : text.index("\n}", start)]


def _translation(block: str) -> tuple[float, float, float]:
    match = re.search(r"translation ([-\d.]+) ([-\d.]+) ([-\d.]+)", block)
    assert match is not None
    return tuple(float(value) for value in match.groups())


def test_the_light_faces_the_ego_lane_at_its_stop_line() -> None:
    light, stop_line, ego = _block("TRAFFIC_LIGHT"), _block("STOP_LINE"), _block("EGO")
    light_x, light_y, _ = _translation(light)
    stop_x, stop_y, _ = _translation(stop_line)
    ego_x, ego_y, _ = _translation(ego)

    # GenericTrafficLight's lamps face +X; turned half round, they face the car coming
    # along +X.
    assert re.search(r"rotation 0 0 1 3\.1415", light)
    assert "rotation 0 0 1 0" in ego
    # The stop line crosses the ego lane, y = -3.5 to 0, and no other.
    assert stop_y == ego_y == -1.75
    assert "size 0.3 3.5 0.002" in stop_line
    # The light stands on the right verge, just beyond the line, 0.8 m off the road.
    assert 0.0 < light_x - stop_x < 2.0
    assert light_y == pytest.approx(-3.5 - 0.8)
    # The car starts with its front 100 m before the line.
    assert stop_x - (ego_x + EGO_FRONT_FROM_REAR_AXLE_M) == pytest.approx(100.0)


def test_the_world_states_its_light_cycle_and_lets_the_recorder_read_it() -> None:
    light = _block("TRAFFIC_LIGHT")

    assert "greenTime 8" in light
    assert "redTime 8" in light
    assert "startGreen TRUE" in light
    assert "supervisor TRUE" in _block("EGO")


def test_the_straight_world_has_lane_ground_truth_far_past_the_routes_bend() -> None:
    assert lane_offset_for_world(150.0, -1.75, "avnav_traffic_light.wbt") == 0.0
    assert lane_offset_for_world(150.0, -1.25, "avnav_traffic_light.wbt") == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("webots_state", "label"),
    [("green", "green"), ("orange", "amber"), ("red", "red"), ("off", "off")],
)
def test_webots_light_states_become_the_project_labels(webots_state: str, label: str) -> None:
    assert traffic_light_label(webots_state) == label


def test_an_unknown_light_state_is_refused_rather_than_guessed() -> None:
    with pytest.raises(ValueError, match="unknown traffic-light state"):
        traffic_light_label("yellow")


def test_distances_run_along_the_road_from_the_points_they_name() -> None:
    truth = traffic_light_truth(
        webots_state="orange",
        time_s=12.30,
        state_since_s=11.776,
        rear_axle=(50.0, -1.6, 0.3),
        stop_line=(106.0, -1.75, 0.021),
        light=(107.0, -4.3, 0.0),
        road_direction=ALONG_X,
        bbox=[300.0, 140.0, 304.0, 152.0],
    )

    assert truth["state"] == "amber"
    assert truth["webots_state"] == "orange"
    assert truth["state_age_s"] == pytest.approx(0.524)
    assert truth["stop_line_from_rear_axle_m"] == pytest.approx(56.0)
    assert truth["stop_line_from_front_m"] == pytest.approx(56.0 - 3.68)
    assert truth["light_pole_from_camera_m"] == pytest.approx(57.0 - 1.72)
    assert truth["bbox"] == [300.0, 140.0, 304.0, 152.0]


def test_a_start_distance_puts_the_front_that_far_before_the_line() -> None:
    diagonal = (math.sqrt(0.5), math.sqrt(0.5))
    for direction, axle, line in [
        (ALONG_X, [2.32, -1.75, 0.4], (106.0, -1.75, 0.021)),
        (diagonal, [0.0, -1.0, 0.4], (50.0, 49.0, 0.021)),
    ]:
        placed = start_position(axle, line, direction, 20.0)
        ahead = (line[0] - placed[0]) * direction[0] + (line[1] - placed[1]) * direction[1]
        sideways = (placed[0] - axle[0]) * direction[1] - (placed[1] - axle[1]) * direction[0]

        assert ahead - EGO_FRONT_FROM_REAR_AXLE_M == pytest.approx(20.0)
        assert sideways == pytest.approx(0.0, abs=1e-9)
        assert placed[2] == axle[2]


def test_the_stop_line_is_road_marking_not_an_obstacle_to_brake_for() -> None:
    assert "stop line" in SURFACE_MODELS
