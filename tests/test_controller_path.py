"""The default controller pursues the lane map's path, and the pipeline hands it over."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pytest

from avnav.adapters.webots_adapter import webots_camera_intrinsics
from avnav.core.common import (
    ControlCommand,
    DrivingMode,
    EgoMotion,
    LaneResult,
    NavigationDecision,
    SensorFrame,
)
from avnav.core.control.pid_controller import PIDController
from avnav.core.pipeline import Pipeline

WHEELBASE, MAX_STEER, CAMERA_FORWARD = 2.995, 0.5, 1.72


@dataclass
class _Path:
    valid: bool
    points: tuple[tuple[float, float], ...]


def _controller() -> PIDController:
    return PIDController(
        wheelbase_m=WHEELBASE, max_steering_rad=MAX_STEER, camera_forward_m=CAMERA_FORWARD
    )


def _follow(target: float = 8.0) -> NavigationDecision:
    return NavigationDecision(mode=DrivingMode.LANE_FOLLOW, target_speed=target, reason="x")


def _straight_lane(valid: bool = True) -> LaneResult:
    return LaneResult(
        lateral_offset=0.0,
        heading_error=0.0,
        centreline=[(f, 0.0) for f in (7.0, 10.0, 14.0)] if valid else [],
        confidence=1.0 if valid else 0.0,
        valid=valid,
    )


def _arc(radius: float) -> tuple[tuple[float, float], ...]:
    """A left arc tangent to the heading at the rear axle, as the lane map reports it."""
    return tuple((x, radius - math.sqrt(radius**2 - x**2)) for x in np.arange(-1.0, 20.0, 0.5))


def test_the_lane_map_path_is_pursued_before_the_frame_centreline() -> None:
    """On the arc the command is atan(wheelbase / R), whatever the frame's centre line says."""
    controller = _controller()

    command = controller.step(_straight_lane(), _follow(), 5.0, path=_Path(True, _arc(21.75)))

    assert command.steering == pytest.approx(math.atan(WHEELBASE / 21.75) / MAX_STEER, rel=1e-3)
    assert controller.last_steering_source == "lane_map"


def test_an_invalid_map_path_falls_back_to_the_frame_centreline() -> None:
    controller = _controller()

    command = controller.step(_straight_lane(), _follow(), 5.0, path=_Path(False, _arc(21.75)))

    assert command.steering == pytest.approx(0.0)
    assert controller.last_steering_source == "centreline"


def test_a_valid_map_path_steers_through_a_lost_lane_while_the_car_brakes() -> None:
    """The map replaces the held steering, not the stop: at a road's end it still holds
    the last metres it saw, and in Webots cruising on them took the car 8 m past the end."""
    with_map, without_map = _controller(), _controller()
    for controller in (with_map, without_map):
        controller.step(_straight_lane(), _follow(), 5.0)

    steered = with_map.step(
        _straight_lane(valid=False), _follow(), 5.0, path=_Path(True, _arc(40.0))
    )
    held = without_map.step(_straight_lane(valid=False), _follow(), 5.0)

    assert steered.steering > 0.0
    assert with_map.last_steering_source == "lane_map"
    assert held.steering == pytest.approx(0.0)
    assert without_map.last_steering_source == "held"
    assert (steered.throttle, steered.brake) == (held.throttle, held.brake)
    assert steered.throttle == 0.0
    assert steered.brake > 0.0


def test_a_valid_map_path_does_not_extend_the_grace_period() -> None:
    controller = _controller()
    controller.step(_straight_lane(), _follow(), 5.0)

    for _ in range(controller._grace_frames):
        command = controller.step(
            _straight_lane(valid=False), _follow(), 5.0, path=_Path(True, _arc(40.0))
        )

    assert (command.steering, command.throttle, command.brake) == (0.0, 0.0, 1.0)
    assert controller.last_steering_source == "stop"


def test_points_near_the_car_do_not_cap_the_speed() -> None:
    """A few centimetres of noise a metre ahead would read as a tight curve; it is ignored."""
    noisy = ((0.5, 0.08), (1.0, -0.06), *((x, 0.0) for x in (6.0, 9.0, 12.0, 16.0)))
    controller = _controller()

    command = controller.step(_straight_lane(), _follow(8.0), 5.0, path=_Path(True, noisy))

    assert command.throttle > 0.0
    assert command.brake == 0.0


def test_a_bend_the_frame_sees_caps_the_speed_while_the_map_steers() -> None:
    """The map's fused far end bends after the camera has seen the bend; the speed may not
    wait for it. In Webots at 15 m/s that delay sent the car into the right bend at 12 m/s."""
    radius = 20.0
    bend = [
        (x - CAMERA_FORWARD, radius - math.sqrt(radius**2 - x**2)) for x in (8.72, 11.72, 15.72)
    ]
    lane = LaneResult(
        lateral_offset=0.0, heading_error=0.0, centreline=bend, confidence=1.0, valid=True
    )
    straight_map = _Path(True, tuple((x, 0.0) for x in np.arange(-1.0, 20.0, 0.5)))
    controller = _controller()

    command = controller.step(lane, _follow(15.0), 12.0, path=straight_map)

    assert controller.last_steering_source == "lane_map"
    assert command.steering == pytest.approx(0.0, abs=1e-9)
    assert command.throttle == 0.0
    assert command.brake > 0.0


def _lane_seen_to(farthest_m: float) -> LaneResult:
    """A straight lane whose farthest observed centre point is ``farthest_m`` from the camera."""
    return LaneResult(
        lateral_offset=0.0,
        heading_error=0.0,
        centreline=[(f, 0.0) for f in np.linspace(5.0, farthest_m, 8)],
        confidence=1.0,
        valid=True,
    )


def test_the_car_slows_to_stop_short_of_the_last_lane_point_it_has_seen() -> None:
    """At a road's end the lane ends too: 8 m of lane ahead of the camera is too little to
    keep 8 m/s, although the lane is still valid."""
    controller = _controller()

    command = controller.step(_lane_seen_to(8.0), _follow(8.0), 8.0)

    assert controller.last_steering_source == "centreline"
    assert command.throttle == 0.0
    assert command.brake > 0.0


def test_thirty_metres_of_lane_caps_the_speed_below_the_demo_cruise() -> None:
    """Stopping within the lane in view, at the default deceleration and margin."""
    controller = _controller()
    points = controller._frame_points(_lane_seen_to(30.0))

    limit = controller._sight_speed_limit(points)

    assert limit == pytest.approx(math.sqrt(2.0 * 3.5 * (30.0 + CAMERA_FORWARD - 6.0)))
    assert 13.0 < limit < 15.0


def test_the_map_s_farthest_point_keeps_a_short_frame_from_dipping_the_speed() -> None:
    """One frame that sees only 10 m of lane must not brake a car the map knows has 30 m."""
    remembered = _Path(True, tuple((x, 0.0) for x in np.arange(-1.0, 31.0, 0.5)))
    with_map, frame_only = _controller(), _controller()

    steady = with_map.step(_lane_seen_to(10.0), _follow(15.0), 12.0, path=remembered)
    dipped = frame_only.step(_lane_seen_to(10.0), _follow(15.0), 12.0)

    assert (steady.throttle > 0.0, steady.brake) == (True, 0.0)
    assert dipped.brake > 0.0


class _StraightEgoMotion:
    def __init__(self) -> None:
        self.previous: float | None = None

    def reset(self) -> None:
        self.previous = None

    def update(self, frame):
        previous, self.previous = self.previous, frame.timestamp
        if previous is None:
            return None
        return EgoMotion(previous, frame.timestamp, 0.05, 0.0, 0.0, valid=True)


class _LaneMap:
    def reset(self) -> None:
        pass

    def advance(self, motion) -> None:
        pass

    def observe(self, lane, camera) -> None:
        pass

    def path(self):
        return _Path(True, ((5.0, 0.0), (10.0, 0.0)))


class _PathController:
    def __init__(self) -> None:
        self.paths = []

    def reset(self) -> None:
        pass

    def step(self, lane, decision, speed, path=None) -> ControlCommand:
        self.paths.append(path)
        return ControlCommand(0.0, 0.0, 0.0)


class _OldController:
    def __init__(self) -> None:
        self.calls = 0

    def reset(self) -> None:
        pass

    def step(self, lane, decision, speed) -> ControlCommand:
        self.calls += 1
        return ControlCommand(0.0, 0.0, 0.0)


class _NoObjects:
    def detect(self, rgb):
        return []


class _NoSigns:
    def recognise(self, rgb):
        return []


def _frame() -> SensorFrame:
    return SensorFrame(
        frame_id=0,
        timestamp=0.0,
        rgb=np.zeros((20, 20, 3), np.uint8),
        speed=5.0,
        camera=webots_camera_intrinsics(width=20, height=20),
    )


@pytest.mark.parametrize("controller", [_PathController(), _OldController()])
def test_the_pipeline_hands_the_map_path_to_a_controller_that_takes_one(
    controller, monkeypatch: pytest.MonkeyPatch
) -> None:
    pipeline = Pipeline(
        detector=_NoObjects(),
        sign_recogniser=_NoSigns(),
        controller=controller,
        lane_map=_LaneMap(),
        ego_motion=_StraightEgoMotion(),
    )
    monkeypatch.setattr(pipeline, "_lane_from_rgb", lambda frame: _straight_lane())

    pipeline.process(_frame())

    if isinstance(controller, _PathController):
        assert controller.paths == [pipeline.last_lane_path]
        assert controller.paths[0].valid
    else:
        assert controller.calls == 1


@pytest.mark.parametrize(
    ("lane", "planner_mps", "cap", "target_mps"),
    [
        (_lane_seen_to(30.0), 8.0, "planner", 8.0),
        (_lane_seen_to(8.0), 8.0, "sight", math.sqrt(2.0 * 3.5 * (8.0 + CAMERA_FORWARD - 6.0))),
    ],
)
def test_the_controller_reports_which_limit_set_its_target(
    lane: LaneResult, planner_mps: float, cap: str, target_mps: float
) -> None:
    """Telemetry must not credit a sign's limit for a speed the controller capped lower."""
    controller = _controller()

    controller.step(lane, _follow(planner_mps), 5.0)

    assert controller.last_speed_cap == cap
    assert controller.last_target_mps == pytest.approx(target_mps)


def test_a_bend_in_view_is_reported_as_the_curve_cap() -> None:
    radius = 20.0
    bend = [(x - CAMERA_FORWARD, radius - math.sqrt(radius**2 - x**2)) for x in (8.72, 15.72)]
    lane = LaneResult(
        lateral_offset=0.0, heading_error=0.0, centreline=bend, confidence=1.0, valid=True
    )
    controller = _controller()

    controller.step(lane, _follow(8.0), 5.0)

    assert controller.last_speed_cap == "curve"
    assert controller.last_target_mps < 8.0


def test_a_lost_lane_and_a_stop_report_a_zero_target() -> None:
    controller = _controller()
    controller.step(_straight_lane(), _follow(), 5.0)

    controller.step(_straight_lane(valid=False), _follow(), 5.0)
    lost = (controller.last_speed_cap, controller.last_target_mps)
    controller.step(
        _straight_lane(),
        NavigationDecision(mode=DrivingMode.STOP, target_speed=0.0, reason="x"),
        5.0,
    )

    assert lost == ("lane_lost", 0.0)
    assert (controller.last_speed_cap, controller.last_target_mps) == ("stop", 0.0)
