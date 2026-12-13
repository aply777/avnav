"""Deterministic tests for temporal STOP-sign behaviour. Workstream C."""

from __future__ import annotations

import pytest

from avnav.adapters.webots_adapter import webots_camera_intrinsics
from avnav.core.common import SafetyLevel, SignClass, TrafficSign
from avnav.core.navigation.sign_rule_state import (
    StopPhase,
    StopSignRuleState,
)

CAMERA = webots_camera_intrinsics()


def _plausible_bbox(
    distance_m: float,
    *,
    x: float = 10.0,
    y: float = 10.0,
) -> tuple[float, float, float, float]:
    """Return a box representing a roughly 0.6 m STOP sign at ``distance_m``."""
    side_px = 0.6 * CAMERA.fx / distance_m
    return (x, y, x + side_px, y + side_px)


def _stop_sign(
    bbox: tuple[float, float, float, float] | None = None,
    *,
    distance_m: float | None = 5.0,
) -> TrafficSign:
    if bbox is None:
        if distance_m is not None and 0.0 < distance_m < float("inf"):
            bbox = _plausible_bbox(distance_m)
        else:
            bbox = (10.0, 10.0, 30.0, 30.0)
    return TrafficSign(
        cls=SignClass.STOP,
        bbox=bbox,
        score=0.95,
        distance_m=distance_m,
    )


def _update(
    rules: StopSignRuleState,
    *,
    timestamp_s: float,
    frame_id: int,
    signs: list[TrafficSign] | None = None,
    speed: float = 1.0,
    safety_level: SafetyLevel = SafetyLevel.CLEAR,
    fresh: bool = True,
):
    return rules.update(
        [] if signs is None else signs,
        timestamp_s=timestamp_s,
        ego_speed_mps=speed,
        safety_level=safety_level,
        perception_fresh=fresh,
        perception_frame_id=frame_id,
        camera=CAMERA,
    )


@pytest.mark.parametrize(
    ("parameter", "value"),
    [
        ("confirmation_frames", 0),
        ("confirmation_frames", True),
        ("rearm_clear_frames", -1),
        ("rearm_distance_m", -0.1),
        ("rearm_distance_m", float("inf")),
        ("hold_duration_s", float("nan")),
        ("hold_duration_s", -0.1),
        ("stationary_speed_mps", float("inf")),
        ("confirmation_iou_threshold", 0.0),
        ("confirmation_iou_threshold", 1.1),
        ("confirmation_iou_threshold", float("nan")),
        ("confirmation_iou_threshold", True),
        ("activation_distance_m", 0.0),
        ("activation_distance_m", -1.0),
        ("activation_distance_m", float("inf")),
        ("activation_distance_m", True),
        ("braking_deceleration_mps2", 0.0),
        ("braking_deceleration_mps2", float("inf")),
        ("braking_deceleration_mps2", True),
        ("reaction_time_s", -0.1),
        ("reaction_time_s", float("nan")),
        ("stopping_margin_m", -0.1),
        ("stopping_margin_m", float("inf")),
        ("stop_position_distance_m", -0.1),
        ("stop_position_distance_m", float("nan")),
    ],
)
def test_invalid_configuration_is_rejected(parameter: str, value: object) -> None:
    with pytest.raises(ValueError):
        StopSignRuleState(**{parameter: value})  # type: ignore[arg-type]


def test_no_stop_sign_leaves_cruise_unconstrained() -> None:
    directive = _update(StopSignRuleState(), timestamp_s=0.0, frame_id=0)

    assert directive.phase == StopPhase.CRUISE
    assert directive.must_stop is False
    assert directive.reason == "no_active_stop_sign"


def test_single_detection_does_not_confirm_stop() -> None:
    directive = _update(
        StopSignRuleState(confirmation_frames=2),
        timestamp_s=0.0,
        frame_id=0,
        signs=[_stop_sign()],
    )

    assert directive.phase == StopPhase.CRUISE
    assert directive.must_stop is False


@pytest.mark.parametrize(
    "distance_m",
    [None, -1.0, float("nan"), float("inf"), 10.01],
)
def test_unmeasured_invalid_or_distant_stop_sign_is_not_actionable(
    distance_m: float | None,
) -> None:
    directive = _update(
        StopSignRuleState(confirmation_frames=1, activation_distance_m=10.0),
        timestamp_s=0.0,
        frame_id=0,
        signs=[_stop_sign(distance_m=distance_m)],
    )

    assert directive.phase == StopPhase.CRUISE
    assert directive.must_stop is False


def test_stop_sign_at_activation_boundary_is_actionable() -> None:
    directive = _update(
        StopSignRuleState(confirmation_frames=1, activation_distance_m=10.0),
        timestamp_s=0.0,
        frame_id=0,
        signs=[_stop_sign(distance_m=10.0)],
    )

    assert directive.phase == StopPhase.APPROACH
    assert directive.must_stop is False
    assert directive.target_speed_mps == pytest.approx((2.0 * 3.0 * 6.5) ** 0.5)


def test_high_speed_expands_activation_distance_for_safe_braking() -> None:
    rules = StopSignRuleState(
        confirmation_frames=1,
        activation_distance_m=10.0,
        braking_deceleration_mps2=3.0,
        reaction_time_s=0.4,
        stopping_margin_m=1.0,
    )

    directive = _update(
        rules,
        timestamp_s=0.0,
        frame_id=0,
        signs=[_stop_sign(distance_m=14.8)],
        speed=8.0,
    )

    assert directive.phase == StopPhase.APPROACH
    assert directive.must_stop is False
    assert directive.target_speed_mps == pytest.approx((2.0 * 3.0 * 11.3) ** 0.5)


def test_stop_sign_beyond_speed_aware_activation_distance_does_not_activate() -> None:
    rules = StopSignRuleState(
        confirmation_frames=1,
        activation_distance_m=10.0,
        braking_deceleration_mps2=3.0,
        reaction_time_s=0.4,
        stopping_margin_m=1.0,
    )

    directive = _update(
        rules,
        timestamp_s=0.0,
        frame_id=0,
        signs=[_stop_sign(distance_m=14.9)],
        speed=8.0,
    )

    assert directive.phase == StopPhase.CRUISE
    assert directive.must_stop is False


def test_stop_can_confirm_before_activation_and_wait_for_trigger_range() -> None:
    """Reliable distant evidence is retained until braking should begin."""
    rules = StopSignRuleState(confirmation_frames=2, activation_distance_m=10.0)

    first = _update(
        rules,
        timestamp_s=0.0,
        frame_id=0,
        signs=[_stop_sign(distance_m=15.0)],
        speed=5.0,
    )
    confirmed_but_far = _update(
        rules,
        timestamp_s=0.2,
        frame_id=1,
        signs=[_stop_sign(distance_m=14.0)],
        speed=5.0,
    )
    activated = _update(
        rules,
        timestamp_s=1.2,
        frame_id=2,
        signs=[_stop_sign(distance_m=9.0)],
        speed=5.0,
    )

    assert first.phase == StopPhase.CRUISE
    assert confirmed_but_far.phase == StopPhase.CRUISE
    assert activated.phase == StopPhase.APPROACH


def test_physically_tiny_stop_candidate_is_rejected_inside_rule() -> None:
    """A ranged vehicle-body fragment must not contribute STOP evidence."""
    rules = StopSignRuleState(confirmation_frames=1)
    tiny_fragment = _stop_sign((100.0, 100.0, 111.0, 116.0), distance_m=5.6)

    directive = _update(
        rules,
        timestamp_s=0.0,
        frame_id=0,
        signs=[tiny_fragment],
        speed=5.0,
    )

    assert directive.phase == StopPhase.CRUISE
    assert directive.must_stop is False


def test_cached_or_duplicate_frame_does_not_add_confirmation_votes() -> None:
    rules = StopSignRuleState(confirmation_frames=2)
    first = _update(rules, timestamp_s=0.0, frame_id=7, signs=[_stop_sign()])
    cached = _update(
        rules,
        timestamp_s=0.1,
        frame_id=7,
        signs=[_stop_sign()],
        fresh=False,
    )
    duplicate_fresh = _update(
        rules,
        timestamp_s=0.2,
        frame_id=7,
        signs=[_stop_sign()],
        fresh=True,
    )

    assert first.phase == StopPhase.CRUISE
    assert cached.phase == StopPhase.CRUISE
    assert duplicate_fresh.phase == StopPhase.CRUISE


def test_consecutive_fresh_detections_confirm_approach() -> None:
    rules = StopSignRuleState(confirmation_frames=2)
    _update(rules, timestamp_s=0.0, frame_id=0, signs=[_stop_sign()])
    directive = _update(rules, timestamp_s=0.2, frame_id=1, signs=[_stop_sign()])

    assert directive.phase == StopPhase.APPROACH
    assert directive.must_stop is False
    assert directive.reason == "stop_sign_approach"
    assert directive.target_speed_mps == pytest.approx((2.0 * 3.0 * 1.5) ** 0.5)


def test_overlapping_moving_boxes_count_as_the_same_stop_sign() -> None:
    rules = StopSignRuleState(confirmation_frames=2, confirmation_iou_threshold=0.3)
    first_bbox = _plausible_bbox(5.0)
    second_bbox = _plausible_bbox(5.0, x=24.0)
    _update(
        rules,
        timestamp_s=0.0,
        frame_id=0,
        signs=[_stop_sign(first_bbox)],
    )
    directive = _update(
        rules,
        timestamp_s=0.2,
        frame_id=1,
        signs=[_stop_sign(second_bbox)],
    )

    assert directive.phase == StopPhase.APPROACH


def test_low_iou_box_motion_with_consistent_depth_confirms_the_same_sign() -> None:
    """A fast-growing roadside sign remains associated at a 5 Hz perception rate."""
    rules = StopSignRuleState(confirmation_frames=2, confirmation_iou_threshold=0.3)
    _update(
        rules,
        timestamp_s=0.0,
        frame_id=0,
        signs=[_stop_sign((500.0, 140.0, 532.0, 172.0), distance_m=9.9)],
        speed=5.0,
    )
    directive = _update(
        rules,
        timestamp_s=0.2,
        frame_id=1,
        signs=[_stop_sign((520.0, 140.0, 556.0, 176.0), distance_m=8.9)],
        speed=5.0,
    )

    assert (
        StopSignRuleState._bbox_iou(  # noqa: SLF001 - pins the low-IoU regression
            (500.0, 140.0, 532.0, 172.0),
            (520.0, 140.0, 556.0, 176.0),
        )
        < 0.3
    )
    assert directive.phase == StopPhase.APPROACH


def test_non_overlapping_stop_boxes_start_a_new_confirmation_sequence() -> None:
    rules = StopSignRuleState(confirmation_frames=2, confirmation_iou_threshold=0.3)
    first_box = _stop_sign(_plausible_bbox(5.0))
    second_box = _stop_sign(_plausible_bbox(5.0, x=200.0))
    _update(rules, timestamp_s=0.0, frame_id=0, signs=[first_box])
    different = _update(rules, timestamp_s=0.2, frame_id=1, signs=[second_box])
    confirmed = _update(rules, timestamp_s=0.4, frame_id=2, signs=[second_box])

    assert different.phase == StopPhase.CRUISE
    assert different.must_stop is False
    assert confirmed.phase == StopPhase.APPROACH


def test_preconfirmation_miss_requires_a_new_consecutive_sequence() -> None:
    rules = StopSignRuleState(confirmation_frames=2)
    _update(rules, timestamp_s=0.0, frame_id=0, signs=[_stop_sign()])
    _update(rules, timestamp_s=0.2, frame_id=1)
    directive = _update(rules, timestamp_s=0.4, frame_id=2, signs=[_stop_sign()])

    assert directive.phase == StopPhase.CRUISE


def test_brief_miss_does_not_cancel_a_confirmed_stop() -> None:
    rules = StopSignRuleState(confirmation_frames=2)
    _update(rules, timestamp_s=0.0, frame_id=0, signs=[_stop_sign()])
    _update(rules, timestamp_s=0.2, frame_id=1, signs=[_stop_sign()])
    directive = _update(rules, timestamp_s=0.4, frame_id=2)

    assert directive.phase == StopPhase.APPROACH
    assert directive.must_stop is False


def test_early_standstill_does_not_start_hold_before_stop_position() -> None:
    """Stopping behind traffic must not spend the required STOP-sign hold."""
    rules = StopSignRuleState(
        confirmation_frames=1,
        stop_position_distance_m=2.0,
    )
    _update(
        rules,
        timestamp_s=0.0,
        frame_id=0,
        signs=[_stop_sign(distance_m=8.0)],
        speed=4.0,
    )

    stopped_early = _update(
        rules,
        timestamp_s=1.0,
        frame_id=1,
        speed=0.0,
    )

    assert stopped_early.phase == StopPhase.APPROACH
    assert stopped_early.must_stop is False
    assert stopped_early.target_speed_mps is not None
    assert stopped_early.target_speed_mps > 0.0


def test_default_stop_position_keeps_a_conservative_camera_to_sign_stand_off() -> None:
    rules = StopSignRuleState(confirmation_frames=1)
    before_position = _update(
        rules,
        timestamp_s=0.0,
        frame_id=0,
        signs=[_stop_sign(distance_m=3.6)],
        speed=0.0,
    )
    at_position = _update(
        rules,
        timestamp_s=0.2,
        frame_id=1,
        signs=[_stop_sign(distance_m=3.4)],
        speed=0.0,
    )

    assert before_position.phase == StopPhase.APPROACH
    assert at_position.phase == StopPhase.HOLD


def test_hold_starts_only_when_vehicle_becomes_stationary() -> None:
    rules = StopSignRuleState(confirmation_frames=1, hold_duration_s=3.0)
    moving = _update(
        rules,
        timestamp_s=0.0,
        frame_id=0,
        signs=[_stop_sign(distance_m=2.0)],
        speed=1.0,
    )
    still_moving = _update(
        rules,
        timestamp_s=1.0,
        frame_id=1,
        speed=0.2,
    )
    holding = _update(
        rules,
        timestamp_s=2.0,
        frame_id=2,
        speed=0.0,
    )

    assert moving.phase == StopPhase.APPROACH
    assert still_moving.phase == StopPhase.APPROACH
    assert holding.phase == StopPhase.HOLD
    assert holding.hold_remaining_s == pytest.approx(3.0)


def test_stationary_check_uses_the_magnitude_of_reverse_speed() -> None:
    rules = StopSignRuleState(confirmation_frames=1, stationary_speed_mps=0.1)
    reversing = _update(
        rules,
        timestamp_s=0.0,
        frame_id=0,
        signs=[_stop_sign(distance_m=2.0)],
        speed=-0.2,
    )
    holding = _update(
        rules,
        timestamp_s=0.1,
        frame_id=1,
        speed=-0.05,
    )

    assert reversing.phase == StopPhase.APPROACH
    assert holding.phase == StopPhase.HOLD


def test_hold_requires_three_continuous_seconds_before_proceeding() -> None:
    rules = StopSignRuleState(confirmation_frames=1, hold_duration_s=3.0)
    _update(
        rules,
        timestamp_s=1.0,
        frame_id=0,
        signs=[_stop_sign(distance_m=2.0)],
        speed=0.0,
    )
    before = _update(
        rules,
        timestamp_s=3.99,
        frame_id=0,
        speed=0.0,
        fresh=False,
    )
    complete = _update(
        rules,
        timestamp_s=4.0,
        frame_id=0,
        speed=0.0,
        fresh=False,
    )

    assert before.phase == StopPhase.HOLD
    assert before.must_stop is True
    assert before.hold_remaining_s == pytest.approx(0.01)
    assert complete.phase == StopPhase.PROCEED
    assert complete.must_stop is False


@pytest.mark.parametrize("unsafe_level", [SafetyLevel.SLOW_DOWN, SafetyLevel.STOP])
def test_completed_hold_waits_until_obstacle_safety_is_clear(
    unsafe_level: SafetyLevel,
) -> None:
    rules = StopSignRuleState(confirmation_frames=1, hold_duration_s=1.0)
    _update(
        rules,
        timestamp_s=0.0,
        frame_id=0,
        signs=[_stop_sign(distance_m=2.0)],
        speed=0.0,
    )

    blocked = _update(
        rules,
        timestamp_s=1.0,
        frame_id=0,
        speed=0.0,
        safety_level=unsafe_level,
        fresh=False,
    )
    released = _update(
        rules,
        timestamp_s=1.1,
        frame_id=0,
        speed=0.0,
        safety_level=SafetyLevel.CLEAR,
        fresh=False,
    )

    assert blocked.phase == StopPhase.HOLD
    assert blocked.must_stop is True
    assert blocked.hold_remaining_s == pytest.approx(0.0)
    assert released.phase == StopPhase.PROCEED
    assert released.must_stop is False


def test_movement_during_hold_restarts_the_continuous_timer() -> None:
    rules = StopSignRuleState(confirmation_frames=1, hold_duration_s=3.0)
    _update(
        rules,
        timestamp_s=0.0,
        frame_id=0,
        signs=[_stop_sign(distance_m=2.0)],
        speed=0.0,
    )
    _update(
        rules,
        timestamp_s=2.0,
        frame_id=0,
        speed=0.2,
        fresh=False,
    )
    restarted = _update(
        rules,
        timestamp_s=2.1,
        frame_id=0,
        speed=0.0,
        fresh=False,
    )
    still_holding = _update(
        rules,
        timestamp_s=4.9,
        frame_id=0,
        speed=0.0,
        fresh=False,
    )

    assert restarted.hold_remaining_s == pytest.approx(3.0)
    assert still_holding.phase == StopPhase.HOLD


def test_proceed_ignores_same_sign_until_clear_fresh_frames_rearm() -> None:
    rules = StopSignRuleState(
        confirmation_frames=1,
        hold_duration_s=0.0,
        rearm_clear_frames=2,
        rearm_distance_m=1.0,
    )
    proceeded = _update(
        rules,
        timestamp_s=0.0,
        frame_id=0,
        signs=[_stop_sign(distance_m=2.0)],
        speed=0.0,
    )
    still_visible = _update(
        rules,
        timestamp_s=0.1,
        frame_id=1,
        signs=[_stop_sign()],
        speed=1.0,
    )
    first_clear = _update(rules, timestamp_s=0.2, frame_id=2, speed=1.0)
    clear_but_too_close = _update(rules, timestamp_s=0.3, frame_id=3, speed=1.0)
    rearmed = _update(rules, timestamp_s=1.1, frame_id=4, speed=1.0)

    assert proceeded.phase == StopPhase.PROCEED
    assert still_visible.phase == StopPhase.PROCEED
    assert first_clear.phase == StopPhase.PROCEED
    assert clear_but_too_close.phase == StopPhase.PROCEED
    assert rearmed.phase == StopPhase.CRUISE


def test_behaviour_table_drives_stop_rule_through_every_phase() -> None:
    """N5: drive the public rule through CRUISE, APPROACH, HOLD and PROCEED."""
    rules = StopSignRuleState(
        confirmation_frames=1,
        hold_duration_s=0.1,
        rearm_clear_frames=1,
        rearm_distance_m=0.0,
    )

    cruise = _update(rules, timestamp_s=0.0, frame_id=0)
    approach = _update(
        rules,
        timestamp_s=0.1,
        frame_id=1,
        signs=[_stop_sign(distance_m=2.0)],
        speed=1.0,
    )
    hold = _update(rules, timestamp_s=0.2, frame_id=1, speed=0.0, fresh=False)
    proceed = _update(rules, timestamp_s=0.31, frame_id=1, speed=0.0, fresh=False)
    rearmed = _update(rules, timestamp_s=0.5, frame_id=2, speed=1.0)

    assert [directive.phase for directive in (cruise, approach, hold, proceed, rearmed)] == [
        StopPhase.CRUISE,
        StopPhase.APPROACH,
        StopPhase.HOLD,
        StopPhase.PROCEED,
        StopPhase.CRUISE,
    ]


def test_clear_frames_without_forward_travel_do_not_rearm() -> None:
    rules = StopSignRuleState(
        confirmation_frames=1,
        hold_duration_s=0.0,
        rearm_clear_frames=2,
        rearm_distance_m=1.0,
    )
    _update(
        rules,
        timestamp_s=0.0,
        frame_id=0,
        signs=[_stop_sign(distance_m=2.0)],
        speed=0.0,
    )

    _update(rules, timestamp_s=0.1, frame_id=1, speed=0.0)
    stationary = _update(rules, timestamp_s=1.1, frame_id=2, speed=0.0)

    assert stationary.phase == StopPhase.PROCEED


def test_reset_allows_simulation_time_to_restart() -> None:
    rules = StopSignRuleState(confirmation_frames=1)
    _update(rules, timestamp_s=10.0, frame_id=5, signs=[_stop_sign()])

    rules.reset()
    directive = _update(rules, timestamp_s=0.0, frame_id=0)

    assert directive.phase == StopPhase.CRUISE
    assert directive.must_stop is False


def test_backwards_timestamp_automatically_resets_previous_scenario() -> None:
    rules = StopSignRuleState(confirmation_frames=1)
    active = _update(
        rules,
        timestamp_s=10.0,
        frame_id=5,
        signs=[_stop_sign()],
    )

    restarted = _update(rules, timestamp_s=0.0, frame_id=0)

    assert active.phase == StopPhase.APPROACH
    assert restarted.phase == StopPhase.CRUISE
    assert restarted.must_stop is False


def test_invalid_runtime_inputs_are_rejected() -> None:
    rules = StopSignRuleState()
    _update(rules, timestamp_s=1.0, frame_id=0)

    with pytest.raises(ValueError, match="ego_speed_mps"):
        _update(rules, timestamp_s=1.1, frame_id=1, speed=float("nan"))
    with pytest.raises(TypeError, match="safety_level"):
        rules.update(
            [],
            timestamp_s=1.1,
            ego_speed_mps=0.0,
            safety_level="clear",  # type: ignore[arg-type]
            perception_fresh=True,
            perception_frame_id=1,
            camera=CAMERA,
        )
    with pytest.raises(ValueError, match="perception_frame_id"):
        rules.update(
            [],
            timestamp_s=1.1,
            ego_speed_mps=0.0,
            safety_level=SafetyLevel.CLEAR,
            perception_fresh=True,
            perception_frame_id=-1,
            camera=CAMERA,
        )
