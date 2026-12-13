"""Stage-1 zebra rule: fresh evidence, stopping position, and late crossings (#32)."""

from __future__ import annotations

import pytest

from avnav.core.common import DrivingMode, SafetyLevel, SafetyState, ZebraCrossing
from avnav.core.navigation.sign_rule_state import StopPhase
from avnav.core.navigation.speed_planner import SpeedPlanner
from avnav.core.navigation.zebra_rule_state import ZebraCrossingRuleState

BUMPER_M = 3.68


def crossing(
    near_m: float,
    far_m: float,
    *,
    seen: bool = True,
    measured: bool = True,
    on_route: bool = False,
) -> ZebraCrossing:
    return ZebraCrossing(
        near_m=near_m,
        far_m=far_m,
        near_seen=seen,
        far_seen=True,
        measured=measured,
        age_s=0.0 if measured else 0.1,
        on_route=on_route,
    )


def tick(
    rule: ZebraCrossingRuleState,
    target: ZebraCrossing | None,
    timestamp_s: float,
    *,
    speed: float = 5.0,
    safety: SafetyLevel = SafetyLevel.CLEAR,
    fresh: bool = True,
):
    return rule.update(
        target,
        timestamp_s=timestamp_s,
        ego_speed_mps=speed,
        safety_level=safety,
        front_bumper_m=BUMPER_M,
        perception_fresh=fresh,
    )


def test_two_distinct_fresh_masks_confirm_at_five_hz() -> None:
    rule = ZebraCrossingRuleState()
    assert tick(rule, crossing(28.0, 36.0), 0.0, speed=8.0).phase == StopPhase.CRUISE
    cached = tick(rule, crossing(27.2, 35.2, measured=False), 0.1, speed=8.0, fresh=False)
    assert cached.phase == StopPhase.CRUISE
    confirmed = tick(rule, crossing(26.4, 34.4), 0.2, speed=8.0)
    assert confirmed.phase == StopPhase.APPROACH
    assert confirmed.reason == "zebra_crossing_approach"


def test_early_obstacle_stop_does_not_start_the_zebra_hold() -> None:
    rule = ZebraCrossingRuleState()
    tick(rule, crossing(18.0, 26.0), 0.0)
    tick(rule, crossing(17.0, 25.0), 0.2)
    early = tick(rule, crossing(10.0, 18.0), 1.0, speed=0.0, safety=SafetyLevel.STOP)
    assert early.phase == StopPhase.APPROACH
    assert early.hold_remaining_s is None


def test_stop_before_bumper_hold_for_two_seconds_and_wait_for_safety_clear() -> None:
    rule = ZebraCrossingRuleState()
    tick(rule, crossing(18.0, 26.0), 0.0)
    tick(rule, crossing(17.0, 25.0), 0.2)
    braking = tick(rule, crossing(6.0, 14.0), 1.0, speed=1.0)
    assert braking.phase == StopPhase.APPROACH
    assert braking.target_speed_mps is not None and braking.target_speed_mps > 0.0

    held = tick(rule, crossing(5.3, 13.3), 1.2, speed=0.0)
    assert held.phase == StopPhase.HOLD and held.must_stop
    assert held.hold_remaining_s == pytest.approx(2.0)
    blocked = tick(rule, crossing(5.3, 13.3), 3.3, speed=0.0, safety=SafetyLevel.STOP)
    assert blocked.phase == StopPhase.HOLD and blocked.must_stop
    released = tick(rule, crossing(5.3, 13.3), 3.4, speed=0.0)
    assert released.phase == StopPhase.PROCEED and not released.must_stop
    assert tick(rule, crossing(-1.0, 7.0), 4.0, speed=3.0).phase == StopPhase.PROCEED
    assert tick(rule, None, 5.0).phase == StopPhase.CRUISE


def test_behaviour_table_drives_zebra_rule_through_every_phase() -> None:
    """N5: drive the stop path from first sight through re-arming."""
    rule = ZebraCrossingRuleState(confirmation_frames=1, hold_duration_s=0.0)

    cruise = tick(rule, None, 0.0, speed=1.0)
    approach = tick(rule, crossing(7.0, 15.0), 0.1, speed=1.0)
    hold = tick(rule, crossing(5.3, 13.3), 0.2, speed=0.0)
    proceed = tick(rule, crossing(5.3, 13.3), 0.3, speed=0.0, fresh=False)
    rearmed = tick(rule, None, 0.4, speed=1.0)

    assert [directive.phase for directive in (cruise, approach, hold, proceed, rearmed)] == [
        StopPhase.CRUISE,
        StopPhase.APPROACH,
        StopPhase.HOLD,
        StopPhase.PROCEED,
        StopPhase.CRUISE,
    ]


def test_motion_during_hold_restarts_the_continuous_timer() -> None:
    rule = ZebraCrossingRuleState()
    tick(rule, crossing(18.0, 26.0), 0.0)
    tick(rule, crossing(17.0, 25.0), 0.2)
    tick(rule, crossing(5.3, 13.3), 1.0, speed=0.0)
    tick(rule, crossing(5.3, 13.3), 2.0, speed=0.3)
    restarted = tick(rule, crossing(5.3, 13.3), 2.2, speed=0.0)
    assert restarted.hold_remaining_s == pytest.approx(2.0)
    assert tick(rule, crossing(5.3, 13.3), 3.9, speed=0.0).phase == StopPhase.HOLD
    assert tick(rule, crossing(5.3, 13.3), 4.2, speed=0.0).phase == StopPhase.PROCEED


def test_on_route_context_is_latched_to_crawl_without_stopping_on_crossing() -> None:
    rule = ZebraCrossingRuleState()
    first = tick(rule, crossing(10.0, 18.0, on_route=True), 0.0)
    assert first.reason == "zebra_crossing_crawl"
    assert not first.must_stop and first.target_speed_mps == pytest.approx(3.0)
    continued = tick(rule, crossing(8.0, 16.0, on_route=False), 0.2)
    assert continued.reason == "zebra_crossing_crawl"
    assert tick(rule, crossing(-5.0, 3.0), 2.0).phase == StopPhase.PROCEED


def test_route_activating_between_first_sight_and_confirmation_selects_crawl() -> None:
    rule = ZebraCrossingRuleState()
    assert tick(rule, crossing(28.0, 36.0), 0.0, speed=8.0).phase == StopPhase.CRUISE
    committed = tick(rule, crossing(26.4, 34.4, on_route=True), 0.2, speed=8.0)
    assert committed.reason == "zebra_crossing_crawl"


def test_route_activating_after_stop_commit_does_not_cancel_the_stop() -> None:
    rule = ZebraCrossingRuleState()
    tick(rule, crossing(28.0, 36.0), 0.0, speed=8.0)
    tick(rule, crossing(26.4, 34.4), 0.2, speed=8.0)
    committed = tick(rule, crossing(24.8, 32.8, on_route=True), 0.4, speed=8.0)
    assert committed.reason == "zebra_crossing_approach"


@pytest.mark.parametrize("seen", [True, False], ids=["seen_too_late", "blind_near_edge"])
def test_a_crossing_too_close_for_planned_braking_is_crawled_not_stopped(seen: bool) -> None:
    rule = ZebraCrossingRuleState()
    late = tick(rule, crossing(15.0, 23.0, seen=seen), 0.0, speed=8.0)
    assert late.reason == "zebra_crossing_crawl"
    assert not late.must_stop


def test_an_unseen_distant_edge_cannot_confirm_a_stop() -> None:
    rule = ZebraCrossingRuleState()
    tick(rule, crossing(33.0, 39.0, seen=False), 0.0, speed=8.0)
    distant = tick(rule, crossing(31.4, 37.4, seen=False), 0.2, speed=8.0)
    assert distant.phase == StopPhase.CRUISE
    tick(rule, crossing(29.8, 35.8), 0.4, speed=8.0)
    confirmed = tick(rule, crossing(28.2, 34.2), 0.6, speed=8.0)
    assert confirmed.reason == "zebra_crossing_approach"


def test_a_committed_stop_switches_to_crawl_if_braking_becomes_impossible() -> None:
    rule = ZebraCrossingRuleState()
    tick(rule, crossing(28.0, 36.0), 0.0, speed=8.0)
    tick(rule, crossing(26.4, 34.4), 0.2, speed=8.0)
    still_feasible = tick(rule, crossing(14.0, 22.0), 1.8, speed=8.0)
    assert still_feasible.reason == "zebra_crossing_approach"
    late = tick(rule, crossing(11.0, 19.0), 2.0, speed=8.0)
    assert late.reason == "zebra_crossing_crawl" and not late.must_stop


def test_a_car_braking_along_the_cap_stops_and_holds_before_the_stripes() -> None:
    """Drive the whole approach at 20 Hz with a new semantic mask at 5 Hz."""
    rule = ZebraCrossingRuleState()
    speed, near_m, timestamp_s = 8.0, 28.0, 0.0
    for tick_index in range(400):
        fresh = tick_index % 4 == 0
        directive = tick(
            rule,
            crossing(near_m, near_m + 8.0, measured=fresh),
            timestamp_s,
            speed=speed,
            fresh=fresh,
        )
        if directive.phase == StopPhase.HOLD:
            break
        assert directive.reason != "zebra_crossing_crawl", (
            timestamp_s,
            speed,
            near_m - BUMPER_M,
        )
        allowed_speed = 0.0 if directive.must_stop else min(8.0, directive.target_speed_mps or 8.0)
        speed = max(allowed_speed, speed - 3.0 * 0.05)
        near_m -= speed * 0.05
        timestamp_s += 0.05
    assert directive.phase == StopPhase.HOLD
    assert 1.0 <= near_m - BUMPER_M <= 2.0


def test_a_fresh_miss_breaks_confirmation_but_a_cached_tick_does_not() -> None:
    rule = ZebraCrossingRuleState()
    tick(rule, crossing(20.0, 28.0), 0.0)
    tick(rule, crossing(19.5, 27.5, measured=False), 0.1, fresh=False)
    tick(rule, crossing(19.0, 27.0, measured=False), 0.2)
    assert tick(rule, crossing(18.0, 26.0), 0.4).phase == StopPhase.CRUISE
    assert tick(rule, crossing(17.0, 25.0), 0.6).phase == StopPhase.APPROACH


def test_repeated_mask_timestamp_does_not_count_twice() -> None:
    rule = ZebraCrossingRuleState()
    tick(rule, crossing(20.0, 28.0), 0.0)
    assert tick(rule, crossing(20.0, 28.0), 0.0).phase == StopPhase.CRUISE
    assert tick(rule, crossing(19.0, 27.0), 0.2).phase == StopPhase.APPROACH


def test_tracking_loss_keeps_a_committed_stop_until_the_crossing_returns() -> None:
    rule = ZebraCrossingRuleState()
    tick(rule, crossing(18.0, 26.0), 0.0)
    tick(rule, crossing(17.0, 25.0), 0.2)
    capped = tick(rule, crossing(6.0, 14.0), 1.0, speed=2.0)
    assert capped.reason == "zebra_crossing_approach"
    lost = tick(rule, None, 1.1, speed=2.0)
    assert lost.phase == StopPhase.APPROACH
    assert lost.reason == "zebra_crossing_tracking_lost"
    assert lost.must_stop and lost.target_speed_mps == 0.0
    decision = SpeedPlanner().plan(SafetyState(level=SafetyLevel.CLEAR), [], stop_directive=lost)
    assert decision.mode == DrivingMode.STOP and decision.target_speed == 0.0
    still_lost = tick(rule, None, 1.2, speed=0.0)
    assert still_lost.must_stop and still_lost.target_speed_mps == 0.0
    reacquired = tick(rule, crossing(5.3, 13.3), 1.3, speed=0.0)
    assert reacquired.phase == StopPhase.HOLD and reacquired.must_stop


def test_backwards_simulation_time_resets_a_previous_crossing() -> None:
    rule = ZebraCrossingRuleState()
    tick(rule, crossing(18.0, 26.0), 1.0)
    tick(rule, crossing(17.0, 25.0), 1.2)
    assert tick(rule, crossing(18.0, 26.0), 0.0).phase == StopPhase.CRUISE


@pytest.mark.parametrize(
    "kwargs",
    [
        {"confirmation_frames": 0},
        {"braking_deceleration_mps2": 0.0},
        {"maximum_braking_deceleration_mps2": 3.0},
        {"maximum_braking_deceleration_mps2": float("nan")},
        {"hold_duration_s": float("nan")},
        {"stand_off_m": -1.0},
    ],
)
def test_invalid_rule_configuration_is_rejected(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        ZebraCrossingRuleState(**kwargs)
