"""The ego-motion estimators, checked against exact geometry."""

from __future__ import annotations

import math

import numpy as np
import pytest

from avnav.core.common import SensorFrame, VehicleGeometry
from avnav.core.localisation.ego_motion import (
    BicycleEgoMotion,
    GyroOdometryEgoMotion,
    arc_step,
)

BMW_X5 = VehicleGeometry(wheelbase_m=2.995)
"""The avnav ego's wheelbase, from the R2025a BmwX5 PROTO."""


def _frame(
    timestamp: float,
    *,
    speed: float = 5.0,
    steering: float | None = 0.0,
    vehicle: VehicleGeometry | None = BMW_X5,
    yaw_rate: float | None = None,
) -> SensorFrame:
    return SensorFrame(
        frame_id=round(timestamp * 100),
        timestamp=timestamp,
        rgb=np.zeros((2, 2, 3), np.uint8),
        speed=speed,
        steering_rad=steering,
        vehicle=vehicle,
        yaw_rate_rps=yaw_rate,
    )


def _drive(estimator, frames: list[SensorFrame]) -> tuple[float, float, float]:
    """Compose every tick's motion into a world pose that starts at the origin."""
    x = y = psi = 0.0
    for frame in frames:
        motion = estimator.update(frame)
        if motion is None:
            continue
        assert motion.valid, motion.reason
        x += math.cos(psi) * motion.dx_m - math.sin(psi) * motion.dy_m
        y += math.sin(psi) * motion.dx_m + math.cos(psi) * motion.dy_m
        psi += motion.dpsi_rad
    return x, y, psi


def test_the_first_tick_has_no_motion_yet() -> None:
    assert BicycleEgoMotion().update(_frame(0.0)) is None


def test_driving_straight_moves_forward_by_speed_times_time() -> None:
    estimator = BicycleEgoMotion()
    estimator.update(_frame(0.00))

    motion = estimator.update(_frame(0.01))

    assert (motion.dx_m, motion.dy_m, motion.dpsi_rad) == pytest.approx((0.05, 0.0, 0.0))
    assert (motion.t_from_s, motion.t_to_s) == (0.00, 0.01)


def test_constant_steering_traces_the_exact_circle() -> None:
    """Three seconds of 10 ms ticks end exactly where the bicycle model's circle does."""
    speed, steering, ticks = 5.0, 0.1, 300
    frames = [_frame(k * 0.01, speed=speed, steering=steering) for k in range(ticks + 1)]

    x, y, psi = _drive(BicycleEgoMotion(), frames)

    radius = BMW_X5.wheelbase_m / math.tan(steering)
    angle = speed * ticks * 0.01 / radius
    assert psi == pytest.approx(angle, abs=1e-9)
    assert (x, y) == pytest.approx((radius * math.sin(angle), radius * (1 - math.cos(angle))))


def test_the_lectures_euler_step_agrees_to_first_order() -> None:
    """Week 8's discrete model: (v dt, 0, v tan(delta) / L * dt) for one 10 ms tick."""
    dx, dy, dpsi = arc_step(8.0, 0.3, BMW_X5.wheelbase_m, 0.01)

    euler = (8.0 * 0.01, 0.0, 8.0 * math.tan(0.3) / BMW_X5.wheelbase_m * 0.01)
    assert dpsi == pytest.approx(euler[2])
    assert dx == pytest.approx(euler[0], abs=1e-5)
    assert dy == pytest.approx(euler[1], abs=1e-3)
    assert dy > 0.0


def test_steering_left_turns_left_and_reversing_backs_up() -> None:
    """The Week 8 checklist's sign test: positive steering is a left turn."""
    assert arc_step(5.0, 0.2, 2.995, 0.1)[1:] > (0.0, 0.0)
    dx, _, dpsi = arc_step(-2.0, 0.2, 2.995, 0.1)
    assert dx < 0.0
    assert dpsi < 0.0


def test_the_inputs_held_over_a_tick_are_those_read_at_its_start() -> None:
    """The steering read at t acted on the car between t and the next tick."""
    estimator = BicycleEgoMotion()
    estimator.update(_frame(0.00, steering=0.0))

    motion = estimator.update(_frame(0.01, steering=0.4))

    assert motion.dpsi_rad == 0.0


@pytest.mark.parametrize(
    ("first", "second", "reason"),
    [
        (_frame(0.00, steering=None), _frame(0.01), "steering_unknown"),
        (_frame(0.00, vehicle=None), _frame(0.01), "wheelbase_unknown"),
        (_frame(0.00, speed=float("nan")), _frame(0.01), "speed_unknown"),
        (_frame(0.00), _frame(0.50), "gap_too_long"),
    ],
)
def test_what_cannot_be_estimated_is_unavailable_not_zero(first, second, reason) -> None:
    """Missing inputs or a long gap give NaN motion with a reason, never a standstill."""
    estimator = BicycleEgoMotion()
    estimator.update(first)

    motion = estimator.update(second)

    assert motion.valid is False
    assert motion.reason == reason
    assert math.isnan(motion.dx_m)


def test_reset_and_a_restarted_clock_both_start_a_new_run() -> None:
    estimator = BicycleEgoMotion()
    estimator.update(_frame(4.00))
    assert estimator.update(_frame(0.00)) is None

    estimator.update(_frame(0.01))
    estimator.reset()
    assert estimator.update(_frame(0.02)) is None


def test_the_pipeline_reports_bicycle_motion_every_tick(monkeypatch: pytest.MonkeyPatch) -> None:
    """Plugged into Pipeline, the estimator's motion is exposed for the lane map and logs."""
    from avnav.adapters.webots_adapter import webots_camera_intrinsics
    from avnav.core.common import LaneResult
    from avnav.core.pipeline import Pipeline

    class _NoDetector:
        def detect(self, rgb):
            return []

    pipeline = Pipeline(detector=_NoDetector(), ego_motion=BicycleEgoMotion())
    monkeypatch.setattr(
        pipeline,
        "_lane_from_rgb",
        lambda frame: LaneResult(0.0, 0.0, confidence=1.0, valid=True),
    )
    camera = webots_camera_intrinsics(width=2, height=2)
    for timestamp in (0.00, 0.01):
        frame = _frame(timestamp, steering=0.05)
        frame.camera = camera
        pipeline.process(frame)

    motion = pipeline.last_ego_motion
    assert motion.valid
    assert motion.dx_m == pytest.approx(0.05, abs=1e-6)
    assert motion.dpsi_rad == pytest.approx(0.05 * math.tan(0.05) / 2.995)


# --- Wheel speed + gyro --------------------------------------------------------------


def _gyro_frames(seconds: float, *, speed: float, yaw_rate: float, start: float = 0.0):
    ticks = round(seconds * 100)
    return [
        _frame(round(start + k * 0.01, 2), speed=speed, yaw_rate=yaw_rate) for k in range(ticks + 1)
    ]


def test_gyro_odometry_moves_by_speed_and_turns_by_the_measured_rate() -> None:
    estimator = GyroOdometryEgoMotion()
    estimator.update(_frame(0.00, yaw_rate=0.2))

    motion = estimator.update(_frame(0.01, yaw_rate=0.2))

    assert motion.dpsi_rad == pytest.approx(0.002)
    assert math.hypot(motion.dx_m, motion.dy_m) == pytest.approx(0.05, rel=1e-6)
    assert estimator.last_source == "gyro"


def test_a_constant_yaw_rate_traces_the_exact_circle() -> None:
    """The heading comes from the gyro alone: the steering says straight, the car turns."""
    speed, yaw_rate = 5.0, 0.25
    x, y, psi = _drive(GyroOdometryEgoMotion(), _gyro_frames(3.0, speed=speed, yaw_rate=yaw_rate))

    radius, angle = speed / yaw_rate, yaw_rate * 3.0
    assert psi == pytest.approx(angle, abs=1e-9)
    assert (x, y) == pytest.approx((radius * math.sin(angle), radius * (1 - math.cos(angle))))


def test_speed_and_yaw_rate_are_integrated_with_the_trapezoidal_rule() -> None:
    """Measured signals that change over a tick count at their mean, not their start."""
    estimator = GyroOdometryEgoMotion()
    estimator.update(_frame(0.00, speed=4.0, yaw_rate=0.0))

    motion = estimator.update(_frame(0.01, speed=6.0, yaw_rate=0.4))

    assert motion.dpsi_rad == pytest.approx(0.002)
    assert math.hypot(motion.dx_m, motion.dy_m) == pytest.approx(0.05, rel=1e-6)


def test_the_gyro_offset_is_learned_at_a_standstill_and_removed() -> None:
    """A 0.01 rad/s offset would turn the heading 0.05 rad in 5 s; learned, it does not."""
    offset = 0.01
    stopped = _gyro_frames(1.0, speed=0.0, yaw_rate=offset)
    straight = _gyro_frames(5.0, speed=5.0, yaw_rate=offset, start=1.01)

    learning = GyroOdometryEgoMotion()
    _drive(learning, stopped)
    assert learning.gyro_bias_rps == pytest.approx(offset)
    assert _drive(learning, straight)[2] == pytest.approx(0.0, abs=1e-9)

    unlearned = GyroOdometryEgoMotion(standstill_speed_mps=0.0)
    _drive(unlearned, stopped)
    assert _drive(unlearned, straight)[2] == pytest.approx(0.05, abs=1e-3)


def test_a_stopped_car_reports_no_turn_whatever_the_gyro_reads() -> None:
    estimator = GyroOdometryEgoMotion()
    estimator.update(_frame(0.00, speed=0.0, yaw_rate=0.3))

    motion = estimator.update(_frame(0.01, speed=0.0, yaw_rate=0.3))

    assert (motion.dx_m, motion.dy_m, motion.dpsi_rad) == (0.0, 0.0, 0.0)
    assert estimator.last_source == "stopped"


def test_the_offset_estimate_follows_a_slowly_changing_offset() -> None:
    """After its window fills, the estimate is a moving average, not a mean of all time."""
    estimator = GyroOdometryEgoMotion(bias_window_s=1.0)
    _drive(estimator, _gyro_frames(5.0, speed=0.0, yaw_rate=0.01))
    _drive(estimator, _gyro_frames(5.0, speed=0.0, yaw_rate=0.02, start=5.01))

    assert estimator.gyro_bias_rps == pytest.approx(0.02, abs=1e-4)


def test_without_a_yaw_rate_a_tick_falls_back_to_the_bicycle_model() -> None:
    gyro, bicycle = GyroOdometryEgoMotion(), BicycleEgoMotion()
    frames = [_frame(0.00, steering=0.1), _frame(0.01, steering=0.1)]

    motions = [(gyro.update(f), bicycle.update(f)) for f in frames]

    assert motions[1][0] == motions[1][1]
    assert gyro.last_source == "bicycle"


def test_the_residual_against_the_bicycle_model_is_logged_for_health() -> None:
    """Gyro 0.2 rad/s while the steering implies 5 * tan(0.1) / L: the difference is kept."""
    estimator = GyroOdometryEgoMotion()
    estimator.update(_frame(0.00, steering=0.1, yaw_rate=0.2))
    estimator.update(_frame(0.01, steering=0.1, yaw_rate=0.2))

    model_rate = 5.0 * math.tan(0.1) / BMW_X5.wheelbase_m
    assert estimator.last_yaw_rate_residual_rps == pytest.approx(0.2 - model_rate)


@pytest.mark.parametrize(
    ("first", "second", "reason"),
    [
        (_frame(0.00, yaw_rate=0.0), _frame(0.50, yaw_rate=0.0), "gap_too_long"),
        (_frame(0.00, yaw_rate=0.0, speed=math.nan), _frame(0.01, yaw_rate=0.0), "speed_unknown"),
        (_frame(0.00, yaw_rate=500.0), _frame(0.01, yaw_rate=500.0), "yaw_rate_out_of_range"),
        (_frame(0.00, steering=None), _frame(0.01), "steering_unknown"),
    ],
)
def test_gyro_odometry_is_unavailable_when_it_cannot_be_honest(first, second, reason) -> None:
    estimator = GyroOdometryEgoMotion()
    estimator.update(first)

    motion = estimator.update(second)

    assert motion.valid is False
    assert motion.reason == reason


def test_reset_and_a_restarted_clock_forget_the_learned_offset() -> None:
    estimator = GyroOdometryEgoMotion()
    _drive(estimator, _gyro_frames(1.0, speed=0.0, yaw_rate=0.01, start=4.0))
    assert estimator.gyro_bias_rps != 0.0

    assert estimator.update(_frame(0.00, yaw_rate=0.0)) is None
    assert estimator.gyro_bias_rps == 0.0

    _drive(estimator, _gyro_frames(1.0, speed=0.0, yaw_rate=0.01, start=0.01))
    estimator.reset()
    assert estimator.gyro_bias_rps == 0.0
    assert estimator.update(_frame(2.00, yaw_rate=0.0)) is None


@pytest.mark.parametrize(
    "kwargs",
    [{"standstill_speed_mps": -0.1}, {"bias_window_s": 0.0}, {"max_gap_s": math.inf}],
)
def test_impossible_estimator_settings_are_refused(kwargs) -> None:
    with pytest.raises(ValueError):
        GyroOdometryEgoMotion(**kwargs)


@pytest.mark.parametrize("speed", [5.0, 0.0])
def test_a_repeated_timestamp_is_no_motion_not_a_crash(speed: float) -> None:
    """A duplicated or cached frame gives a zero-length interval; nothing may divide by it."""
    estimator = GyroOdometryEgoMotion()
    estimator.update(_frame(1.00, speed=speed, steering=0.05, yaw_rate=0.1))

    motion = estimator.update(_frame(1.00, speed=speed, steering=0.05, yaw_rate=0.1))

    assert motion.valid
    assert (motion.dx_m, motion.dy_m, motion.dpsi_rad) == (0.0, 0.0, 0.0)
    assert estimator.gyro_bias_rps == 0.0
    assert estimator.update(_frame(1.01, speed=speed, steering=0.05, yaw_rate=0.1)).valid
