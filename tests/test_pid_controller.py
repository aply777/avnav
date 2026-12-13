"""Tests for the low-level controller. Workstream D.

These pin the conventions that are easiest to get silently wrong: the steering sign
convention (positive to the left, so the correction is negated), the always-clamped
outputs, and the longitudinal mapping from the speed planner's decision to throttle
and brake.

One behaviour is a placeholder awaiting a team decision: when ``lane.valid`` is False
the controller cannot fabricate geometry, so it commands a conservative full stop.
Confirm that choice with the team before relying on it.
"""

from __future__ import annotations

import math

import pytest

from avnav.core.common import DrivingMode, LaneResult, NavigationDecision
from avnav.core.control.pid_controller import PIDController


def _follow(target_speed: float = 8.0) -> NavigationDecision:
    return NavigationDecision(
        mode=DrivingMode.LANE_FOLLOW, target_speed=target_speed, reason="test"
    )


def _valid_lane(lateral_offset: float, heading_error: float) -> LaneResult:
    return LaneResult(
        lateral_offset=lateral_offset,
        heading_error=heading_error,
        confidence=1.0,
        valid=True,
    )


def test_default_gains() -> None:
    """The constructor stores the documented gains."""
    controller = PIDController()
    assert controller.k_e == 0.3
    assert controller.k_h == 0.8
    assert controller.k_v == 0.5


def test_ego_right_of_centre_steers_left() -> None:
    """The README worked example: offset -2.0 means the ego is 2 m to the right."""
    lane = _valid_lane(-2.0, 0.1)
    command = PIDController().step(lane, _follow(), speed=5.0)

    assert command.steering == pytest.approx(0.52)
    assert command.steering > 0


def test_ego_left_of_centre_steers_right() -> None:
    """Positive offset means the ego is left of the centre line, so steer right."""
    lane = _valid_lane(2.0, 0.0)
    command = PIDController().step(lane, _follow(), speed=5.0)

    assert command.steering == pytest.approx(-0.6)


def test_heading_error_steers_against_it() -> None:
    """A heading pointing left of the lane must be corrected by steering right."""
    lane = _valid_lane(0.0, 0.5)
    command = PIDController().step(lane, _follow(), speed=5.0)

    assert command.steering == pytest.approx(-0.4)


def test_centred_and_aligned_steers_straight() -> None:
    """No offset and no heading error means no steering correction."""
    lane = _valid_lane(0.0, 0.0)
    command = PIDController().step(lane, _follow(), speed=5.0)

    assert command.steering == pytest.approx(0.0)


def test_steering_is_clamped_hard_left() -> None:
    """A huge offset must saturate at full left lock, not exceed it."""
    lane = _valid_lane(-50.0, 0.0)
    command = PIDController().step(lane, _follow(), speed=5.0)

    assert command.steering == 1.0


def test_steering_is_clamped_hard_right() -> None:
    """A huge offset must saturate at full right lock, not exceed it."""
    lane = _valid_lane(50.0, 0.0)
    command = PIDController().step(lane, _follow(), speed=5.0)

    assert command.steering == -1.0


def test_stop_mode_brakes_without_throttle() -> None:
    """A STOP decision commands a full brake and never a throttle."""
    decision = NavigationDecision(mode=DrivingMode.STOP, target_speed=0.0, reason="stop")
    command = PIDController().step(_valid_lane(0.0, 0.0), decision, speed=5.0)

    assert command.throttle == 0.0
    assert command.brake == 1.0


def test_stop_overrides_a_non_zero_target_speed() -> None:
    """STOP must dominate speed tracking, whatever target_speed claims."""
    decision = NavigationDecision(mode=DrivingMode.STOP, target_speed=8.0, reason="stop")
    command = PIDController().step(_valid_lane(0.5, 0.1), decision, speed=3.0)

    assert command.throttle == 0.0
    assert command.brake == 1.0


def test_below_target_speed_accelerates() -> None:
    """A small positive speed error maps to a small throttle, no brake."""
    lane = _valid_lane(0.0, 0.0)
    command = PIDController().step(lane, _follow(target_speed=8.0), speed=7.9)

    assert command.throttle == pytest.approx(0.05)
    assert command.brake == 0.0


def test_above_target_speed_brakes_without_throttle() -> None:
    """Overshooting the target speed maps to brake, never throttle."""
    lane = _valid_lane(0.0, 0.0)
    command = PIDController().step(lane, _follow(target_speed=8.0), speed=8.2)

    assert command.brake == pytest.approx(0.1)
    assert command.throttle == 0.0


def test_large_speed_error_is_saturated() -> None:
    """A big speed deficit saturates at full throttle rather than exceeding one."""
    lane = _valid_lane(0.0, 0.0)
    command = PIDController().step(lane, _follow(target_speed=8.0), speed=0.0)

    assert command.throttle == 1.0


def test_gains_are_configurable() -> None:
    """Explicit gains override the defaults and are used by the correction."""
    controller = PIDController(k_e=1.0, k_h=0.0, k_v=0.0)
    command = controller.step(_valid_lane(-1.0, 0.0), _follow(), speed=5.0)

    assert command.steering == 1.0


def test_outputs_stay_in_range_for_extreme_inputs() -> None:
    """Whatever the inputs, steering stays in [-1, 1] and pedals in [0, 1]."""
    decision = NavigationDecision(mode=DrivingMode.SLOW, target_speed=1000.0, reason="extreme")
    command = PIDController().step(_valid_lane(-1e9, -1e9), decision, speed=1e9)

    assert -1.0 <= command.steering <= 1.0
    assert 0.0 <= command.throttle <= 1.0
    assert 0.0 <= command.brake <= 1.0


def test_invalid_lane_commands_a_conservative_stop() -> None:
    """A lane loss with no valid-lane history bypasses the grace period.

    A controller that has never seen a valid lane has nothing to hold onto, so the
    agreed degraded-mode policy stops it immediately instead of ramping.
    """
    lane = LaneResult(lateral_offset=-2.0, heading_error=0.1)  # valid defaults to False
    command = PIDController().step(lane, _follow(), speed=5.0)

    assert command.throttle == 0.0
    assert command.brake == 1.0
    assert command.steering == 0.0


def _invalid() -> LaneResult:
    return LaneResult(lateral_offset=0.0, heading_error=0.0)  # valid defaults to False


def test_grace_period_holds_steering_and_ramps_brake() -> None:
    """During the first grace_frames-1 invalid frames the last steering is held.

    The throttle is released immediately and the brake rises with every consecutive
    invalid frame, so a one-frame blip never becomes a panic stop.
    """
    controller = PIDController()
    valid = controller.step(_valid_lane(-2.0, 0.1), _follow(), speed=5.0)
    assert valid.steering == pytest.approx(0.52)

    previous_brake = 0.0
    for frame in range(1, 30):  # frames 1..29 of the 30-frame grace period
        command = controller.step(_invalid(), _follow(), speed=5.0)
        assert command.steering == pytest.approx(0.52)
        assert command.throttle == 0.0
        assert 0.0 < command.brake < 1.0
        assert command.brake == pytest.approx(frame / 30)
        assert command.brake > previous_brake
        previous_brake = command.brake


def test_grace_expiry_commands_a_full_stop() -> None:
    """The frame that ends the grace period stops: straight steering, full brake."""
    controller = PIDController()
    controller.step(_valid_lane(0.0, 0.0), _follow(), speed=5.0)
    for _ in range(29):
        controller.step(_invalid(), _follow(), speed=5.0)

    expired = controller.step(_invalid(), _follow(), speed=5.0)
    assert expired.steering == 0.0
    assert expired.throttle == 0.0
    assert expired.brake == 1.0

    after = controller.step(_invalid(), _follow(), speed=5.0)
    assert after.brake == 1.0  # the stop holds while the lane stays lost


def test_a_valid_frame_resets_the_grace_ramp() -> None:
    """Recovery clears the invalid-frame count, so a later blip restarts the ramp."""
    controller = PIDController()
    controller.step(_valid_lane(0.0, 0.0), _follow(), speed=5.0)
    for _ in range(10):
        controller.step(_invalid(), _follow(), speed=5.0)
    controller.step(_valid_lane(0.0, 0.0), _follow(), speed=5.0)

    blip = controller.step(_invalid(), _follow(), speed=5.0)
    assert blip.brake == pytest.approx(1 / 30)


def test_stop_bypasses_the_grace_period() -> None:
    """An explicit STOP overrides the ramp and stops immediately, even mid-grace."""
    controller = PIDController()
    controller.step(_valid_lane(0.5, 0.1), _follow(), speed=5.0)
    for _ in range(5):
        controller.step(_invalid(), _follow(), speed=5.0)

    decision = NavigationDecision(mode=DrivingMode.STOP, target_speed=0.0, reason="stop")
    command = controller.step(_invalid(), decision, speed=5.0)
    assert command.steering == 0.0
    assert command.throttle == 0.0
    assert command.brake == 1.0


def test_stop_latches_until_a_new_valid_lane() -> None:
    """After a STOP the controller must not resume on stale steering.

    Sequence: valid lane (steering 0.52 stored) -> STOP -> invalid lane with a
    FOLLOW decision. The invalid frame must stay at a full stop (steering 0, brake
    1), not fall back into the grace ramp with the stale 0.52 steering.
    """
    controller = PIDController()
    first = controller.step(_valid_lane(-2.0, 0.1), _follow(), speed=5.0)
    assert first.steering == pytest.approx(0.52)

    stop = NavigationDecision(mode=DrivingMode.STOP, target_speed=0.0, reason="stop")
    controller.step(_valid_lane(-2.0, 0.1), stop, speed=5.0)

    after = controller.step(_invalid(), _follow(), speed=5.0)
    assert after.steering == 0.0
    assert after.throttle == 0.0
    assert after.brake == 1.0


def test_grace_frames_is_configurable() -> None:
    """A short grace period is usable and honoured at its own threshold."""
    controller = PIDController(grace_frames=2)
    controller.step(_valid_lane(0.0, 0.0), _follow(), speed=5.0)

    first = controller.step(_invalid(), _follow(), speed=5.0)
    assert first.brake == pytest.approx(0.5)  # frame 1 of 2

    second = controller.step(_invalid(), _follow(), speed=5.0)
    assert second.steering == 0.0
    assert second.brake == 1.0  # frame 2 of 2 expires the grace period


def test_reset_forgets_the_held_steering() -> None:
    """A reset controller has no lane history, so an invalid lane stops it at once."""
    controller = PIDController()
    controller.step(_valid_lane(-0.5, 0.2), _follow(), 5.0)

    controller.reset()
    command = controller.step(LaneResult(lateral_offset=0.0, heading_error=0.0), _follow(), 5.0)

    assert (command.steering, command.throttle, command.brake) == (0.0, 0.0, 1.0)


# --- Pure pursuit ------------------------------------------------------------------

_WHEELBASE = 3.0
_MAX_STEER = 0.5


def _pursuit(**kwargs) -> PIDController:
    return PIDController(wheelbase_m=_WHEELBASE, max_steering_rad=_MAX_STEER, **kwargs)


def _lane_with_centreline(
    points: list[tuple[float, float]], lateral_offset: float = 0.0, heading_error: float = 0.0
) -> LaneResult:
    return LaneResult(
        lateral_offset=lateral_offset,
        heading_error=heading_error,
        centreline=points,
        confidence=1.0,
        valid=True,
    )


def _arc(radius: float, forwards: list[float]) -> list[tuple[float, float]]:
    """Centre-line points on a left arc tangent to the ego heading at the rear axle."""
    return [(f, radius - (radius**2 - f**2) ** 0.5) for f in forwards]


def test_pursuit_needs_both_geometry_values() -> None:
    """Half a vehicle geometry is a configuration error, not a silent fallback."""
    with pytest.raises(ValueError):
        PIDController(wheelbase_m=3.0)
    with pytest.raises(ValueError):
        PIDController(max_steering_rad=0.5)
    with pytest.raises(ValueError):
        PIDController(wheelbase_m=-3.0, max_steering_rad=0.5)
    with pytest.raises(ValueError):
        _pursuit(lookahead_m=0.0)
    with pytest.raises(ValueError):
        _pursuit(camera_forward_m=-1.0)


def test_pursuit_centred_on_a_straight_lane_steers_straight() -> None:
    lane = _lane_with_centreline([(7.0, 0.0), (9.0, 0.0), (12.0, 0.0)])
    assert _pursuit().step(lane, _follow(), speed=5.0).steering == pytest.approx(0.0)


def test_pursuit_steering_signs() -> None:
    """A centre line to the right means the ego is left of it: steer right, and back."""
    right = _lane_with_centreline([(7.0, -0.5), (9.0, -0.5)])
    left = _lane_with_centreline([(7.0, 0.5), (9.0, 0.5)])
    assert _pursuit().step(right, _follow(), speed=5.0).steering < 0.0
    assert _pursuit().step(left, _follow(), speed=5.0).steering > 0.0


def test_pursuit_holds_an_arc_with_the_kinematic_steering_angle() -> None:
    """On an arc of radius R the command is atan(wheelbase / R), with no standing error.

    This is what the proportional law cannot do: centred and aligned on a bend it
    reports zero offset and zero heading, so it steers straight and leaves the lane.
    """
    radius = 21.75
    lane = _lane_with_centreline(_arc(radius, [6.0, 8.0, 10.0, 12.0]))
    command = _pursuit().step(lane, _follow(), speed=5.0)

    expected = math.atan(_WHEELBASE / radius) / _MAX_STEER
    assert command.steering == pytest.approx(expected, rel=1e-6)
    assert PIDController().step(lane, _follow(), speed=5.0).steering == 0.0


def test_pursuit_ignores_extrapolated_offset_and_heading() -> None:
    """The bend-entry failure: fitted numbers say steer left, the observed line is straight.

    Replays the shape of live frame 1411, where the tracker extrapolated -1.61 m and
    +0.40 rad back to the ego while the centre points it had seen were straight ahead.
    """
    lane = _lane_with_centreline([(7.8, 0.0), (10.0, 0.0), (12.0, 0.0)], -1.61, 0.40)
    assert _pursuit().step(lane, _follow(), speed=5.0).steering == pytest.approx(0.0)
    assert PIDController().step(lane, _follow(), speed=5.0).steering > 0.1


def test_pursuit_never_extrapolates_past_the_observed_points() -> None:
    """A look-ahead beyond the centre line uses its farthest observed point."""
    observed = _lane_with_centreline([(6.0, 0.2), (7.0, 0.4)])
    farthest = _lane_with_centreline([(7.0, 0.4), (7.5, 0.4)])
    controller = _pursuit(lookahead_m=20.0)
    assert controller.step(observed, _follow(), speed=5.0).steering == pytest.approx(
        _pursuit(lookahead_m=7.0).step(farthest, _follow(), speed=5.0).steering
    )


def test_pursuit_accounts_for_the_camera_ahead_of_the_rear_axle() -> None:
    """The same lateral error needs less steering when the point is farther from the axle."""
    lane = _lane_with_centreline([(7.0, 0.5), (9.0, 0.5)])
    near = _pursuit().step(lane, _follow(), speed=5.0).steering
    far = _pursuit(camera_forward_m=2.0).step(lane, _follow(), speed=5.0).steering
    assert 0.0 < far < near


def test_pursuit_falls_back_to_proportional_without_a_centre_line() -> None:
    lane = _valid_lane(-2.0, 0.1)
    assert _pursuit().step(lane, _follow(), speed=5.0).steering == pytest.approx(0.52)


def test_a_visible_bend_caps_the_target_speed() -> None:
    """At the planner's 8 m/s on a 21.75 m arc the car brakes towards sqrt(a * R)."""
    radius = 21.75
    lane = _lane_with_centreline(_arc(radius, [6.0, 10.0, 14.0]))
    controller = _pursuit(max_lateral_accel_mps2=1.0)

    points, source = controller._pursuit_points(lane, None)
    limit = controller._curve_speed_limit(points)
    assert source == "centreline"
    assert limit == pytest.approx(math.sqrt(radius), rel=0.05)

    command = controller.step(lane, _follow(target_speed=8.0), speed=7.5)
    assert command.throttle == 0.0
    assert command.brake > 0.0


def test_a_straight_lane_does_not_cap_the_target_speed() -> None:
    lane = _lane_with_centreline([(7.0, 0.0), (15.0, 0.0)])
    command = _pursuit().step(lane, _follow(target_speed=8.0), speed=5.0)
    assert command.throttle > 0.0


def test_the_curve_limit_needs_pursuit_geometry() -> None:
    """The proportional law has no rear-axle reference, so it keeps the planner's speed."""
    lane = _lane_with_centreline(_arc(21.75, [6.0, 10.0, 14.0]))
    command = PIDController().step(lane, _follow(target_speed=8.0), speed=7.5)
    assert command.throttle > 0.0
