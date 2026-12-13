"""Conservative red-light behaviour for the single-signal Webots world."""

from __future__ import annotations

import pytest

from avnav.adapters.webots_adapter import (
    WEBOTS_CAMERA_HEIGHT_PX,
    WEBOTS_CAMERA_WIDTH_PX,
    WEBOTS_FRONT_BUMPER_M,
    webots_camera_intrinsics,
)
from avnav.core.common import SafetyLevel
from avnav.core.navigation.red_light_rule_state import RedLightRuleState
from avnav.core.navigation.stop_manoeuvre import StopPhase
from avnav.core.perception.traffic_light_classifier import (
    TrafficLightColourPrediction,
    TrafficLightReading,
)

CAMERA = webots_camera_intrinsics()


def reading(
    state: str,
    *,
    distance_m: float | None = 8.0,
    bbox: tuple[float, float, float, float] = (100.0, 80.0, 110.0, 95.0),
    confidence: float = 0.95,
    touches_image_border: bool = False,
) -> TrafficLightReading:
    probabilities = {
        "amber": (0.95, 0.03, 0.02),
        "green": (0.02, 0.95, 0.03),
        "red": (0.02, 0.03, 0.95),
    }[state]
    return TrafficLightReading(
        bbox=bbox,
        detector_score=0.9,
        colour=TrafficLightColourPrediction(
            state,  # type: ignore[arg-type]
            confidence,
            probabilities,
        ),
        distance_m=distance_m,
        touches_image_border=touches_image_border,
        image_size_px=(WEBOTS_CAMERA_WIDTH_PX, WEBOTS_CAMERA_HEIGHT_PX),
    )


def tick(
    rule: RedLightRuleState,
    timestamp_s: float,
    frame_id: int,
    readings: list[TrafficLightReading] | None = None,
    *,
    speed: float = 5.0,
    safety: SafetyLevel = SafetyLevel.CLEAR,
    fresh: bool = True,
):
    return rule.update(
        [] if readings is None else readings,
        timestamp_s=timestamp_s,
        ego_speed_mps=speed,
        safety_level=safety,
        perception_fresh=fresh,
        perception_frame_id=frame_id,
        camera=CAMERA,
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"confirmation_frames": 0},
        {"green_confirmation_frames": True},
        {"red_min_short_side_px": 0.0},
        {"green_min_short_side_px": float("nan")},
        {"red_colour_confidence": 1.1},
        {"green_colour_confidence": float("nan")},
        {"association_iou_threshold": 0.0},
        {"activation_distance_m": float("inf")},
        {"braking_deceleration_mps2": 0.0},
        {"reaction_time_s": -0.1},
        {"stop_position_distance_m": -0.1},
        {"visibility_border_margin_px": float("nan")},
        {"rearm_clear_frames": 0},
    ],
)
def test_invalid_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        RedLightRuleState(**kwargs)


def test_two_distinct_fresh_red_frames_confirm_at_five_hz():
    rule = RedLightRuleState()

    first = tick(rule, 0.0, 7, [reading("red")])
    cached = tick(rule, 0.1, 7, [reading("red")], fresh=False)
    duplicate = tick(rule, 0.15, 7, [reading("red")])
    confirmed = tick(rule, 0.2, 8, [reading("red", distance_m=7.0)])

    assert first.phase == StopPhase.CRUISE
    assert cached.phase == StopPhase.CRUISE
    assert duplicate.phase == StopPhase.CRUISE
    assert confirmed.phase == StopPhase.APPROACH
    assert confirmed.reason == "red_light_approach"


def test_red_can_confirm_while_far_and_activate_when_braking_should_start():
    rule = RedLightRuleState(activation_distance_m=10.0)

    tick(rule, 0.0, 0, [reading("red", distance_m=15.0)], speed=5.0)
    far = tick(rule, 0.2, 1, [reading("red", distance_m=14.0)], speed=5.0)
    active = tick(rule, 1.2, 2, [reading("red", distance_m=9.0)], speed=5.0)

    assert far.phase == StopPhase.CRUISE
    assert active.phase == StopPhase.APPROACH


def test_high_speed_activation_expands_to_cover_braking_distance():
    rule = RedLightRuleState(activation_distance_m=10.0)

    tick(rule, 0.0, 0, [reading("red", distance_m=50.0)], speed=15.0)
    confirmed = tick(rule, 0.1, 1, [reading("red", distance_m=48.5)], speed=15.0)
    active = tick(rule, 0.4, 2, [reading("red", distance_m=44.0)], speed=15.0)

    assert confirmed.phase == StopPhase.CRUISE
    assert active.phase == StopPhase.APPROACH


def test_confirmed_distant_red_survives_misses_until_activation_range():
    rule = RedLightRuleState(activation_distance_m=10.0)

    tick(rule, 0.0, 0, [reading("red", distance_m=14.0)], speed=5.0)
    confirmed = tick(rule, 0.2, 1, [reading("red", distance_m=13.0)], speed=5.0)
    missed = tick(rule, 0.6, 2, None, speed=5.0)
    active = tick(rule, 0.8, 3, None, speed=5.0)

    assert confirmed.phase == StopPhase.CRUISE
    assert missed.phase == StopPhase.CRUISE
    assert active.phase == StopPhase.APPROACH


def test_confirmed_distant_red_is_cancelled_by_two_same_head_green_frames():
    rule = RedLightRuleState(activation_distance_m=10.0)
    tick(rule, 0.0, 0, [reading("red", distance_m=14.0)], speed=5.0)
    tick(rule, 0.2, 1, [reading("red", distance_m=13.0)], speed=5.0)

    tick(rule, 0.4, 2, [reading("green", distance_m=12.0)], speed=5.0)
    cancelled = tick(rule, 0.6, 3, [reading("green", distance_m=11.0)], speed=5.0)
    later = tick(rule, 1.0, 4, None, speed=5.0)

    assert cancelled.phase == StopPhase.CRUISE
    assert later.phase == StopPhase.CRUISE


def test_multiple_signal_heads_are_unknown_until_route_relevance_exists():
    rule = RedLightRuleState()
    second_box = (130.0, 80.0, 140.0, 95.0)

    tick(rule, 0.0, 0, [reading("red"), reading("red", bbox=second_box)])
    directive = tick(rule, 0.2, 1, [reading("red"), reading("red", bbox=second_box)])

    assert directive.phase == StopPhase.CRUISE
    assert directive.must_stop is False


def test_unrelated_non_red_false_box_does_not_hide_the_single_red_head():
    rule = RedLightRuleState()
    false_box = (130.0, 80.0, 140.0, 95.0)

    tick(rule, 0.0, 0, [reading("red"), reading("green", bbox=false_box)])
    directive = tick(
        rule,
        0.2,
        1,
        [reading("red", distance_m=7.0), reading("green", bbox=false_box)],
    )

    assert directive.phase == StopPhase.APPROACH


def test_missed_or_ambiguous_readings_never_release_a_confirmed_red():
    rule = RedLightRuleState(confirmation_frames=1)
    tick(rule, 0.0, 0, [reading("red", distance_m=2.9)], speed=0.0)
    held = tick(rule, 0.1, 1, None, speed=0.0)
    amber = tick(rule, 0.2, 2, [reading("amber", distance_m=2.9)], speed=0.0)

    assert held.phase == StopPhase.HOLD and held.must_stop
    assert amber.phase == StopPhase.HOLD and amber.must_stop


def test_small_green_and_different_box_cannot_release_hold():
    rule = RedLightRuleState(confirmation_frames=1)
    tick(rule, 0.0, 0, [reading("red", distance_m=2.9)], speed=0.0)
    small_green = reading(
        "green",
        distance_m=2.9,
        bbox=(100.0, 80.0, 108.0, 95.0),
    )
    unrelated_green = reading(
        "green",
        distance_m=2.9,
        bbox=(115.0, 80.0, 125.0, 95.0),
    )

    assert tick(rule, 0.2, 1, [small_green], speed=0.0).phase == StopPhase.HOLD
    assert tick(rule, 0.4, 2, [small_green], speed=0.0).phase == StopPhase.HOLD
    assert tick(rule, 0.6, 3, [unrelated_green], speed=0.0).phase == StopPhase.HOLD
    assert tick(rule, 0.8, 4, [unrelated_green], speed=0.0).phase == StopPhase.HOLD


def test_unrelated_green_cannot_release_when_the_confirmed_red_box_is_also_present():
    rule = RedLightRuleState(confirmation_frames=1)
    active_red = reading("red", distance_m=2.9)
    unrelated_green = reading(
        "green",
        distance_m=2.9,
        bbox=(130.0, 80.0, 140.0, 95.0),
    )
    tick(rule, 0.0, 0, [active_red], speed=0.0)

    first = tick(rule, 0.2, 1, [active_red, unrelated_green], speed=0.0)
    second = tick(rule, 0.4, 2, [active_red, unrelated_green], speed=0.0)

    assert first.phase == StopPhase.HOLD and first.must_stop
    assert second.phase == StopPhase.HOLD and second.must_stop


def test_border_clipped_red_cannot_confirm_and_green_cannot_release_hold():
    rule = RedLightRuleState(confirmation_frames=1)

    clipped_red = reading("red", touches_image_border=True)
    assert tick(rule, 0.0, 0, [clipped_red]).phase == StopPhase.CRUISE

    tick(rule, 0.2, 1, [reading("red", distance_m=5.3)], speed=0.0)
    clipped_green = reading("green", distance_m=5.3, touches_image_border=True)
    assert tick(rule, 0.4, 2, [clipped_green], speed=0.0).phase == StopPhase.HOLD
    held = tick(rule, 0.6, 3, [clipped_green], speed=0.0)

    assert held.phase == StopPhase.HOLD
    assert held.must_stop


def test_red_amber_unknown_then_two_visible_greens_release_hold():
    rule = RedLightRuleState(confirmation_frames=1)
    tick(rule, 0.0, 0, [reading("red", distance_m=5.3)], speed=0.0)

    amber = tick(rule, 0.2, 1, [reading("amber", distance_m=5.3)], speed=0.0)
    unknown = tick(
        rule,
        0.4,
        2,
        [reading("green", distance_m=5.3, touches_image_border=True)],
        speed=0.0,
    )
    unknown_status = rule.observation_status
    first_green = tick(rule, 0.6, 3, [reading("green", distance_m=5.3)], speed=0.0)
    released = tick(rule, 0.8, 4, [reading("green", distance_m=5.3)], speed=0.0)

    assert amber.phase == StopPhase.HOLD
    assert unknown.phase == StopPhase.HOLD
    assert unknown_status == "unknown"
    assert first_green.phase == StopPhase.HOLD
    assert released.phase == StopPhase.PROCEED


def test_tracked_sliver_is_unknown_even_when_classifier_calls_it_green():
    rule = RedLightRuleState(confirmation_frames=1)
    full_box = (590.0, 32.0, 630.0, 128.0)
    sliver_box = (625.2, 32.8, 639.9, 128.2)

    tick(rule, 0.0, 0, [reading("red", distance_m=5.29, bbox=full_box)], speed=0.0)
    first = tick(
        rule,
        0.2,
        1,
        [reading("green", distance_m=4.61, bbox=sliver_box, confidence=0.99)],
        speed=0.0,
    )
    second = tick(
        rule,
        0.4,
        2,
        [reading("green", distance_m=4.61, bbox=sliver_box, confidence=0.99)],
        speed=0.0,
    )

    assert first.phase == StopPhase.HOLD and first.must_stop
    assert second.phase == StopPhase.HOLD and second.must_stop
    assert rule.observation_status == "unknown"


def test_visible_housing_geometry_can_move_stop_target_farther_from_edge():
    rule = RedLightRuleState(confirmation_frames=1, stop_position_distance_m=3.5)
    full_box = (590.0, 32.0, 630.0, 128.0)

    tick(rule, 0.0, 0, [reading("red", distance_m=5.29, bbox=full_box)], speed=0.0)

    assert rule.stop_target_distance_m > 6.0
    assert rule.stop_target_distance_m > rule.stop_position_distance_m


def test_controller_settling_past_target_stays_in_approach_until_stationary():
    rule = RedLightRuleState(confirmation_frames=1)
    tick(rule, 0.0, 0, [reading("red", distance_m=8.0)], speed=5.0)

    still_moving = tick(rule, 0.2, 1, [reading("red", distance_m=6.0)], speed=0.5)
    settled = tick(rule, 0.4, 2, [reading("red", distance_m=5.5)], speed=0.0)

    assert still_moving.phase == StopPhase.APPROACH
    assert still_moving.must_stop
    assert settled.phase == StopPhase.HOLD


def test_two_same_box_green_frames_release_only_when_obstacle_safety_is_clear():
    rule = RedLightRuleState(confirmation_frames=1)
    tick(rule, 0.0, 0, [reading("red", distance_m=2.9)], speed=0.0)

    first = tick(rule, 0.2, 1, [reading("green", distance_m=2.9)], speed=0.0)
    blocked = tick(
        rule,
        0.4,
        2,
        [reading("green", distance_m=2.9)],
        speed=0.0,
        safety=SafetyLevel.STOP,
    )
    released = tick(rule, 0.6, 3, [reading("green", distance_m=2.9)], speed=0.0)

    assert first.phase == StopPhase.HOLD
    assert blocked.phase == StopPhase.HOLD and blocked.must_stop
    assert released.phase == StopPhase.PROCEED
    assert released.must_stop is False


def test_default_target_allows_closed_loop_settling_and_keeps_complete_head_in_view():
    rule = RedLightRuleState()
    camera = webots_camera_intrinsics()

    # The world places the pole 2.55 m right of the camera path.  This conservative
    # 0.30 x 0.72 m envelope covers the three documented lamp centres and housing.
    # The first closed-loop acceptance run settled 0.8 m beyond the rule's idealised
    # braking target, so project and measure the resulting final position.
    lateral_centre_m = 2.55
    housing_half_width_m = 0.15
    housing_top_above_camera_m = 0.97
    housing_bottom_above_camera_m = 0.25
    settling_distance_m = 0.8
    distance_m = rule.stop_position_distance_m - settling_distance_m
    projected_box = (
        camera.cx + camera.fx * (lateral_centre_m - housing_half_width_m) / distance_m,
        camera.cy - camera.fy * housing_top_above_camera_m / distance_m,
        camera.cx + camera.fx * (lateral_centre_m + housing_half_width_m) / distance_m,
        camera.cy - camera.fy * housing_bottom_above_camera_m / distance_m,
    )

    assert 0.0 < projected_box[0] < projected_box[2] < WEBOTS_CAMERA_WIDTH_PX
    assert 0.0 < projected_box[1] < projected_box[3] < WEBOTS_CAMERA_HEIGHT_PX
    housing_face_beyond_line_m = 0.88
    front_to_line_m = (
        distance_m - (WEBOTS_FRONT_BUMPER_M - camera.forward_offset_m) - housing_face_beyond_line_m
    )
    assert front_to_line_m == pytest.approx(2.46, abs=0.05)


@pytest.mark.parametrize("perception_offset", [0, 2], ids=["five_hz_even", "five_hz_odd"])
def test_braking_cap_stops_at_the_line_in_both_five_hz_phases(perception_offset):
    rule = RedLightRuleState()
    timestamp_s = 0.0
    distance_m = 22.8
    speed_mps = 5.0
    frame_id = 0

    for control_tick in range(160):
        fresh = control_tick % 4 == perception_offset
        if fresh:
            frame_id += 1
        directive = tick(
            rule,
            timestamp_s,
            frame_id,
            [reading("red", distance_m=distance_m)],
            speed=speed_mps,
            fresh=fresh,
        )
        if directive.phase == StopPhase.HOLD:
            break
        desired_speed = 0.0 if directive.must_stop else min(5.0, directive.target_speed_mps or 5.0)
        speed_mps = max(desired_speed, speed_mps - 3.0 * 0.05)
        distance_m -= speed_mps * 0.05
        timestamp_s += 0.05

    assert directive.phase == StopPhase.HOLD
    # The discrete 20 Hz braking simulation settles slightly beyond the 6.1 m
    # target but still preserves the closed-loop visibility allowance.
    assert 5.65 <= distance_m <= 5.90


def test_backwards_simulation_time_resets_confirmed_state():
    rule = RedLightRuleState(confirmation_frames=1)
    assert tick(rule, 1.0, 10, [reading("red")]).phase == StopPhase.APPROACH

    reset = tick(rule, 0.0, 0, None)

    assert reset.phase == StopPhase.CRUISE
    assert reset.must_stop is False
