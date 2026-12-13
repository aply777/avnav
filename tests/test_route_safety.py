"""Through an intersection the safety path is the navigator's route, not the lost lane."""

from __future__ import annotations

import numpy as np
import pytest

from avnav.adapters.webots_adapter import webots_camera_intrinsics
from avnav.core.common import (
    EgoMotion,
    LaneResult,
    ObjectClass,
    SafetyLevel,
    SafetyState,
    SensorFrame,
    TrackedObject,
)
from avnav.core.control.pid_controller import PIDController
from avnav.core.navigation.intersection_navigator import RoutePath, turn_path
from avnav.core.perception.distance import assess_safety, in_ego_path

CAMERA = webots_camera_intrinsics()  # 640x320, fx = 585.8, cx = 320, 1.72 m ahead of the axle
LOST = LaneResult(lateral_offset=0.0, heading_error=0.0, valid=False)
# A city right turn as the navigator lays it out where it starts: an 8 m arc, one lane to
# the right over 20 m, then 15 m of the right road.
RIGHT_TURN = turn_path(
    "right",
    straight_m=35.0,
    left_radius_m=18.8,
    right_radius_m=8.0,
    exit_m=15.0,
    lane_width_m=5.375,
    lane_change_m=20.0,
)


def _at(forward_m: float, left_m: float, width_m: float = 0.6, closing=None) -> TrackedObject:
    """A cone-sized object at planar depth ``forward_m`` from the camera, ``left_m`` across."""
    u_left = CAMERA.cx - (left_m + width_m / 2) * CAMERA.fx / forward_m
    u_right = CAMERA.cx - (left_m - width_m / 2) * CAMERA.fx / forward_m
    return TrackedObject(
        track_id=1,
        cls=ObjectClass.OBSTACLE,
        bbox=(u_left, 150.0, u_right, 175.0),
        score=0.9,
        distance_m=forward_m,
        closing_speed_mps=closing,
        hits=3,
    )


def test_an_object_dead_ahead_that_the_turn_leaves_aside_does_not_count() -> None:
    """The city run's corner cones: ahead of the car, but 9.8 m from where it turns."""
    cone = _at(12.0, 0.0)

    assert in_ego_path(cone, CAMERA, LOST) is True  # without the route: lane lost, counts
    assert in_ego_path(cone, CAMERA, LOST, RIGHT_TURN) is False


def test_an_object_just_inside_the_turn_still_counts() -> None:
    """4 m ahead and 0.7 m right: the 8 m arc passes 2.4 m right there, 1.4 m from it."""
    assert in_ego_path(_at(4.0, -0.7), CAMERA, LOST, RIGHT_TURN) is True


def test_an_object_beyond_the_routes_end_counts() -> None:
    """The route reaches about 43 m from the axle; past that nothing is known, so it counts."""
    assert in_ego_path(_at(50.0, 0.0), CAMERA, LOST, RIGHT_TURN) is True


def test_without_a_route_the_lane_rules_apply_unchanged() -> None:
    lane = LaneResult(
        lateral_offset=0.0,
        heading_error=0.0,
        centreline=[(float(f), 0.0) for f in range(5, 31, 5)],
        confidence=0.9,
        valid=True,
    )
    beside = _at(10.0, 4.0)

    assert in_ego_path(beside, CAMERA, lane, None) is False
    assert in_ego_path(beside, CAMERA, lane, ()) is False
    assert in_ego_path(beside, CAMERA, LOST, None) is True


def test_safety_ignores_a_closing_cone_off_the_route_and_stops_for_one_on_it() -> None:
    off_route = [_at(4.5, 3.5, closing=3.0)]  # left of the car as it turns right
    on_route = [_at(4.5, -0.8, closing=3.0)]

    assert assess_safety(off_route, 3.0, camera=CAMERA, lane=LOST).level is SafetyLevel.STOP
    assert assess_safety(off_route, 3.0, camera=CAMERA, lane=LOST, route=RIGHT_TURN) == (
        SafetyState()
    )
    assert (
        assess_safety(on_route, 3.0, camera=CAMERA, lane=LOST, route=RIGHT_TURN).level
        is SafetyLevel.STOP
    )


class _NoObjects:
    def detect(self, rgb):
        return []

    def recognise(self, rgb):
        return []


class _Motion:
    def __init__(self) -> None:
        self.last = None

    def reset(self) -> None:
        self.last = None

    def update(self, frame):
        previous, self.last = self.last, frame.timestamp
        if previous is None:
            return None
        return EgoMotion(previous, frame.timestamp, 0.03, 0.0, 0.0, valid=True)


class _Navigator:
    """Crossing on the ticks in ``active_ticks``, counted from 1, with a fixed route."""

    def __init__(self, active_ticks) -> None:
        self.active_ticks = set(active_ticks)
        self.ticks = 0

    @property
    def active(self) -> bool:
        return self.ticks in self.active_ticks

    def reset(self) -> None:
        self.ticks = 0

    def update(self, **kwargs) -> None:
        self.ticks += 1

    def path(self) -> RoutePath:
        if not self.active:
            return RoutePath(valid=False)
        return RoutePath(valid=True, points=tuple(RIGHT_TURN), turn="right")


class _RouteRecorder(PIDController):
    """A route-following controller that records the route each tick hands it."""

    def __init__(self) -> None:
        super().__init__(wheelbase_m=2.995, max_steering_rad=0.5, camera_forward_m=1.72)
        self.routes = []

    def step(self, lane, decision, speed, path=None, route=None):
        self.routes.append(None if route is None else route.points)
        return super().step(lane, decision, speed, path=path, route=route)


class _LaneOnly:
    """A plug-in controller that takes no route."""

    def reset(self) -> None:
        pass

    def step(self, lane, decision, speed):
        return PIDController().step(lane, decision, speed)


def _run(controller, active_ticks, ticks, monkeypatch, objects=()):
    """Run ``ticks`` control ticks with every object handed to safety as it stands."""
    from avnav.core.pipeline import Pipeline

    pipeline = Pipeline(
        detector=_NoObjects(),
        sign_recogniser=_NoObjects(),
        controller=controller,
        ego_motion=_Motion(),
        navigator=_Navigator(active_ticks),
        perception_period_s=0.0,
    )
    monkeypatch.setattr(pipeline, "_lane_from_rgb", lambda frame: LOST)
    monkeypatch.setattr(pipeline, "_safety_inputs", lambda frame: (list(objects), LOST))
    commands = [
        pipeline.process(
            SensorFrame(
                frame_id=i,
                timestamp=round(0.01 * i, 2),
                rgb=np.zeros((20, 20, 3), dtype=np.uint8),
                speed=3.0,
                camera=CAMERA,
            )
        )
        for i in range(ticks)
    ]
    return pipeline, commands


def test_safety_and_the_controller_get_the_same_route_on_the_same_tick(monkeypatch) -> None:
    """The navigator moves before the check, so the route is this tick's, not the last."""
    import avnav.core.pipeline as pipeline_module

    routes = []
    real = pipeline_module.assess_safety

    def recording(objects, speed, *, camera=None, lane=None, route=None, bumper_m=0.0):
        routes.append(route)
        return real(objects, speed, camera=camera, lane=lane, route=route, bumper_m=bumper_m)

    monkeypatch.setattr(pipeline_module, "assess_safety", recording)
    controller = _RouteRecorder()
    _run(controller, {2, 3}, 4, monkeypatch)

    # Perception's own check, at each refresh, never has a route; the tick's check does.
    tick_routes = routes[1::2]
    assert tick_routes == [None, tuple(RIGHT_TURN), tuple(RIGHT_TURN), None]
    assert controller.routes == tick_routes


# Weiyi's case (#42): a car 12 m ahead, closing at 10 m/s, with the lane lost. The right
# turn's route leaves it aside, so judging by the route reads CLEAR.
CLOSING_AHEAD = (_at(12.0, 0.0, closing=10.0),)


def test_a_crossing_the_controller_follows_judges_obstacles_by_the_route(monkeypatch) -> None:
    pipeline, _ = _run(_RouteRecorder(), {1}, 1, monkeypatch, CLOSING_AHEAD)

    assert pipeline.last_perception.safety.level is SafetyLevel.CLEAR


@pytest.mark.parametrize(
    "controller",
    [PIDController(), _LaneOnly()],
    ids=["pid_without_vehicle_geometry", "controller_without_route"],
)
def test_a_route_the_controller_does_not_follow_filters_nothing(controller, monkeypatch) -> None:
    pipeline, (command,) = _run(controller, {1}, 1, monkeypatch, CLOSING_AHEAD)

    assert pipeline.last_perception.safety.level is SafetyLevel.STOP
    assert command.brake == 1.0


def test_on_the_tick_a_crossing_ends_the_old_route_filters_nothing(monkeypatch) -> None:
    pipeline, commands = _run(_RouteRecorder(), {1}, 2, monkeypatch, CLOSING_AHEAD)

    assert pipeline.last_perception.safety.level is SafetyLevel.STOP
    assert commands[-1].brake == 1.0
