import pytest

from avnav.core.common import (
    DrivingMode,
    NavigationDecision,
    SafetyLevel,
    SafetyState,
    SignClass,
    TrafficSign,
)
from avnav.core.navigation.sign_rule_state import StopDirective, StopPhase
from avnav.core.navigation.speed_planner import SpeedPlanner


def make_speed_sign(
    value: float,
    bbox: tuple[float, float, float, float] = (0.0, 0.0, 10.0, 10.0),
) -> TrafficSign:
    """Create a simple speed-limit sign for testing."""
    return TrafficSign(
        cls=SignClass.SPEED_LIMIT,
        bbox=bbox,
        score=1.0,
        value=value,
    )


def confirm_speed_limit(
    planner: SpeedPlanner,
    value: float,
    *,
    safety_level: SafetyLevel = SafetyLevel.CLEAR,
    first_frame_id: int = 1,
) -> NavigationDecision:
    """Feed the same sign for the configured number of fresh frames."""
    decision = None
    for offset in range(planner.speed_limit_confirmation_frames):
        decision = planner.plan(
            safety=SafetyState(level=safety_level),
            signs=[make_speed_sign(value)],
            perception_fresh=True,
            perception_frame_id=first_frame_id + offset,
        )
    assert decision is not None
    return decision


@pytest.mark.parametrize(
    ("parameter", "value"),
    [
        ("default_cruise", float("nan")),
        ("default_cruise", float("inf")),
        ("default_cruise", float("-inf")),
        ("slow_down_speed", float("nan")),
        ("slow_down_speed", float("inf")),
        ("slow_down_speed", float("-inf")),
    ],
)
def test_speed_envelope_rejects_non_finite_values(parameter: str, value: float) -> None:
    """Planner speeds must never allow NaN or infinity into a decision."""
    arguments = {"default_cruise": 8.0, "slow_down_speed": 3.0, parameter: value}

    with pytest.raises(ValueError, match=rf"{parameter} must be finite"):
        SpeedPlanner(**arguments)


@pytest.mark.parametrize("parameter", ["default_cruise", "slow_down_speed"])
def test_speed_envelope_rejects_negative_values(parameter: str) -> None:
    """Both configured speeds must be non-negative."""
    arguments = {"default_cruise": 8.0, "slow_down_speed": 3.0, parameter: -0.1}

    with pytest.raises(ValueError, match=rf"{parameter} must be finite and non-negative"):
        SpeedPlanner(**arguments)


def test_slow_down_speed_cannot_exceed_default_cruise() -> None:
    """A slow-down target above cruise would violate the planner envelope."""
    with pytest.raises(ValueError, match=r"slow_down_speed must not exceed default_cruise"):
        SpeedPlanner(default_cruise=8.0, slow_down_speed=9.0)


@pytest.mark.parametrize("value", [0, -1, 1.5, True])
def test_speed_limit_confirmation_frames_must_be_a_positive_integer(value) -> None:
    with pytest.raises(ValueError, match="speed_limit_confirmation_frames"):
        SpeedPlanner(speed_limit_confirmation_frames=value)


@pytest.mark.parametrize("value", [0.0, -0.1, 1.1, float("nan"), True])
def test_speed_limit_confirmation_iou_threshold_is_validated(value) -> None:
    with pytest.raises(ValueError, match="speed_limit_confirmation_iou_threshold"):
        SpeedPlanner(speed_limit_confirmation_iou_threshold=value)


def test_clear_without_sign_uses_default_cruise() -> None:
    planner = SpeedPlanner(default_cruise=8.0, slow_down_speed=3.0)

    decision = planner.plan(
        safety=SafetyState(level=SafetyLevel.CLEAR),
        signs=[],
    )

    assert decision.mode == DrivingMode.LANE_FOLLOW
    assert decision.target_speed == pytest.approx(8.0)
    assert decision.reason == "default_cruise"


def test_clear_with_speed_limit_uses_sign_limit() -> None:
    planner = SpeedPlanner(default_cruise=8.0, slow_down_speed=3.0)

    first = planner.plan(
        safety=SafetyState(level=SafetyLevel.CLEAR),
        signs=[make_speed_sign(18.0)],
        perception_fresh=True,
        perception_frame_id=1,
    )
    decision = planner.plan(
        safety=SafetyState(level=SafetyLevel.CLEAR),
        signs=[make_speed_sign(18.0)],
        perception_fresh=True,
        perception_frame_id=2,
    )

    assert first.target_speed == pytest.approx(8.0)
    assert planner.active_speed_limit_kmh == pytest.approx(18.0)
    assert decision.mode == DrivingMode.LANE_FOLLOW
    assert decision.target_speed == pytest.approx(5.0)
    assert decision.reason == "sign_speed_limit_18"


def test_speed_limit_above_default_does_not_increase_speed() -> None:
    planner = SpeedPlanner(default_cruise=8.0, slow_down_speed=3.0)

    decision = confirm_speed_limit(planner, 50.0)

    assert decision.mode == DrivingMode.LANE_FOLLOW
    assert decision.target_speed == pytest.approx(8.0)
    assert decision.reason == "default_cruise"


def test_speed_limit_remains_active_after_sign_leaves_view() -> None:
    """A posted limit applies to the road section, not only while its sign is visible."""
    planner = SpeedPlanner(default_cruise=15.0, slow_down_speed=3.0)

    observed = confirm_speed_limit(planner, 45.0)
    after_sign = planner.plan(
        safety=SafetyState(level=SafetyLevel.CLEAR),
        signs=[],
    )

    assert observed.target_speed == pytest.approx(12.5)
    assert after_sign.target_speed == pytest.approx(12.5)
    assert after_sign.reason == "sign_speed_limit_45"


def test_new_speed_limit_replaces_the_previous_limit() -> None:
    """A later posted limit starts a new road section and may raise the active cap."""
    planner = SpeedPlanner(default_cruise=25.0, slow_down_speed=3.0)

    confirm_speed_limit(planner, 45.0, first_frame_id=1)
    updated = confirm_speed_limit(planner, 65.0, first_frame_id=3)
    after_sign = planner.plan(
        safety=SafetyState(level=SafetyLevel.CLEAR),
        signs=[],
    )

    assert updated.target_speed == pytest.approx(65.0 / 3.6)
    assert after_sign.target_speed == pytest.approx(65.0 / 3.6)
    assert after_sign.reason == "sign_speed_limit_65"


def test_reset_clears_the_remembered_speed_limit() -> None:
    planner = SpeedPlanner(default_cruise=15.0, slow_down_speed=3.0)
    confirm_speed_limit(planner, 45.0)

    planner.reset()
    decision = planner.plan(safety=SafetyState(level=SafetyLevel.CLEAR), signs=[])

    assert planner.active_speed_limit_kmh is None
    assert decision.target_speed == pytest.approx(15.0)
    assert decision.reason == "default_cruise"


def test_slow_down_uses_reduced_safety_speed() -> None:
    planner = SpeedPlanner(default_cruise=8.0, slow_down_speed=3.0)

    decision = planner.plan(
        safety=SafetyState(level=SafetyLevel.SLOW_DOWN),
        signs=[],
    )

    assert decision.mode == DrivingMode.SLOW
    assert decision.target_speed == pytest.approx(3.0)
    assert decision.reason == "safety_slow_down"


def test_sign_can_be_more_restrictive_than_slow_down() -> None:
    planner = SpeedPlanner(default_cruise=8.0, slow_down_speed=3.0)

    decision = confirm_speed_limit(planner, 7.2, safety_level=SafetyLevel.SLOW_DOWN)

    assert decision.mode == DrivingMode.SLOW
    assert decision.target_speed == pytest.approx(2.0)
    assert decision.reason == "sign_speed_limit_7.2"


def test_stop_has_absolute_priority() -> None:
    planner = SpeedPlanner(default_cruise=8.0, slow_down_speed=3.0)

    decision = confirm_speed_limit(planner, 18.0, safety_level=SafetyLevel.STOP)

    assert decision.mode == DrivingMode.STOP
    assert decision.target_speed == pytest.approx(0.0)
    assert decision.reason == "safety_stop"

    after_stop = planner.plan(
        safety=SafetyState(level=SafetyLevel.CLEAR),
        signs=[],
    )
    assert after_stop.target_speed == pytest.approx(5.0)
    assert after_stop.reason == "sign_speed_limit_18"


def test_hold_directive_commands_zero_speed() -> None:
    planner = SpeedPlanner(default_cruise=8.0, slow_down_speed=3.0)

    decision = planner.plan(
        safety=SafetyState(level=SafetyLevel.CLEAR),
        signs=[make_speed_sign(18.0)],
        stop_directive=StopDirective(
            phase=StopPhase.HOLD,
            must_stop=True,
            reason="stop_sign_hold",
            target_speed_mps=0.0,
        ),
    )

    assert decision.mode == DrivingMode.STOP
    assert decision.target_speed == pytest.approx(0.0)
    assert decision.reason == "stop_sign_hold"


def test_approach_directive_caps_speed_without_commanding_immediate_stop() -> None:
    planner = SpeedPlanner(default_cruise=8.0, slow_down_speed=3.0)

    decision = planner.plan(
        safety=SafetyState(level=SafetyLevel.CLEAR),
        signs=[make_speed_sign(18.0)],
        stop_directive=StopDirective(
            phase=StopPhase.APPROACH,
            must_stop=False,
            reason="stop_sign_approach",
            target_speed_mps=2.5,
        ),
    )

    assert decision.mode == DrivingMode.SLOW
    assert decision.target_speed == pytest.approx(2.5)
    assert decision.reason == "stop_sign_approach"


def test_safety_slow_down_remains_more_restrictive_than_approach_cap() -> None:
    planner = SpeedPlanner(default_cruise=8.0, slow_down_speed=3.0)

    decision = planner.plan(
        safety=SafetyState(level=SafetyLevel.SLOW_DOWN),
        signs=[],
        stop_directive=StopDirective(
            phase=StopPhase.APPROACH,
            must_stop=False,
            reason="stop_sign_approach",
            target_speed_mps=4.0,
        ),
    )

    assert decision.mode == DrivingMode.SLOW
    assert decision.target_speed == pytest.approx(3.0)
    assert decision.reason == "safety_slow_down"


@pytest.mark.parametrize("target_speed_mps", [-0.1, float("nan"), float("inf")])
def test_invalid_approach_speed_cap_is_rejected(target_speed_mps: float) -> None:
    planner = SpeedPlanner(default_cruise=8.0, slow_down_speed=3.0)

    with pytest.raises(ValueError, match="target_speed_mps"):
        planner.plan(
            safety=SafetyState(level=SafetyLevel.CLEAR),
            signs=[],
            stop_directive=StopDirective(
                phase=StopPhase.APPROACH,
                must_stop=False,
                reason="stop_sign_approach",
                target_speed_mps=target_speed_mps,
            ),
        )


def test_safety_stop_has_priority_over_stop_sign_directive() -> None:
    planner = SpeedPlanner(default_cruise=8.0, slow_down_speed=3.0)

    decision = planner.plan(
        safety=SafetyState(level=SafetyLevel.STOP),
        signs=[],
        stop_directive=StopDirective(
            phase=StopPhase.HOLD,
            must_stop=True,
            reason="stop_sign_hold",
        ),
    )

    assert decision.mode == DrivingMode.STOP
    assert decision.target_speed == pytest.approx(0.0)
    assert decision.reason == "safety_stop"


def test_behaviour_table_exercises_the_documented_speed_arbitration() -> None:
    """N5: obstacle STOP wins; otherwise the smallest valid speed constraint wins."""
    planner = SpeedPlanner(
        default_cruise=8.0,
        slow_down_speed=3.0,
        speed_limit_confirmation_frames=1,
    )
    clear = SafetyState(level=SafetyLevel.CLEAR)
    slow = SafetyState(level=SafetyLevel.SLOW_DOWN)
    stopped = SafetyState(level=SafetyLevel.STOP)

    default = planner.plan(clear, [])
    safety_cap = planner.plan(slow, [])
    sign_cap = planner.plan(slow, [make_speed_sign(7.2)], perception_frame_id=1)
    approach = planner.plan(
        slow,
        [],
        stop_directive=StopDirective(
            phase=StopPhase.APPROACH,
            must_stop=False,
            reason="zebra_crossing_approach",
            target_speed_mps=1.5,
        ),
    )
    rule_stop = planner.plan(
        clear,
        [],
        stop_directive=StopDirective(
            phase=StopPhase.HOLD,
            must_stop=True,
            reason="zebra_crossing_hold",
        ),
    )
    safety_stop = planner.plan(
        stopped,
        [],
        stop_directive=StopDirective(
            phase=StopPhase.HOLD,
            must_stop=True,
            reason="zebra_crossing_hold",
        ),
    )

    assert (default.target_speed, default.reason) == (8.0, "default_cruise")
    assert (safety_cap.target_speed, safety_cap.reason) == (3.0, "safety_slow_down")
    assert (sign_cap.target_speed, sign_cap.reason) == (2.0, "sign_speed_limit_7.2")
    assert (approach.target_speed, approach.reason) == (1.5, "zebra_crossing_approach")
    assert (rule_stop.target_speed, rule_stop.reason) == (0.0, "zebra_crossing_hold")
    assert (safety_stop.target_speed, safety_stop.reason) == (0.0, "safety_stop")


@pytest.mark.parametrize("phase", [StopPhase.CRUISE, StopPhase.PROCEED])
def test_inactive_stop_sign_directive_does_not_override_other_constraints(
    phase: StopPhase,
) -> None:
    planner = SpeedPlanner(default_cruise=8.0, slow_down_speed=3.0)

    directive = StopDirective(
        phase=phase,
        must_stop=False,
        reason=f"stop_sign_{phase.value}",
    )
    planner.plan(
        safety=SafetyState(level=SafetyLevel.SLOW_DOWN),
        signs=[make_speed_sign(7.2)],
        stop_directive=directive,
        perception_frame_id=1,
    )
    decision = planner.plan(
        safety=SafetyState(level=SafetyLevel.SLOW_DOWN),
        signs=[make_speed_sign(7.2)],
        stop_directive=directive,
        perception_frame_id=2,
    )

    assert decision.mode == DrivingMode.SLOW
    assert decision.target_speed == pytest.approx(2.0)
    assert decision.reason == "sign_speed_limit_7.2"


def test_multiple_speed_limits_use_most_restrictive_one() -> None:
    planner = SpeedPlanner(default_cruise=8.0, slow_down_speed=3.0)

    signs = [
        make_speed_sign(50.0),
        make_speed_sign(18.0),
        make_speed_sign(30.0),
    ]
    planner.plan(
        safety=SafetyState(level=SafetyLevel.CLEAR),
        signs=signs,
        perception_frame_id=1,
    )
    decision = planner.plan(
        safety=SafetyState(level=SafetyLevel.CLEAR),
        signs=signs,
        perception_frame_id=2,
    )

    assert decision.mode == DrivingMode.LANE_FOLLOW
    assert decision.target_speed == pytest.approx(5.0)
    assert decision.reason == "sign_speed_limit_18"


def test_invalid_speed_limit_values_are_ignored() -> None:
    planner = SpeedPlanner(default_cruise=8.0, slow_down_speed=3.0)

    signs = [
        TrafficSign(
            cls=SignClass.SPEED_LIMIT,
            bbox=(0.0, 0.0, 10.0, 10.0),
            score=1.0,
            value=None,
        ),
        TrafficSign(
            cls=SignClass.SPEED_LIMIT,
            bbox=(0.0, 0.0, 10.0, 10.0),
            score=1.0,
            value=0.0,
        ),
        TrafficSign(
            cls=SignClass.SPEED_LIMIT,
            bbox=(0.0, 0.0, 10.0, 10.0),
            score=1.0,
            value=-10.0,
        ),
        TrafficSign(
            cls=SignClass.SPEED_LIMIT,
            bbox=(0.0, 0.0, 10.0, 10.0),
            score=1.0,
            value=float("nan"),
        ),
        TrafficSign(
            cls=SignClass.SPEED_LIMIT,
            bbox=(0.0, 0.0, 10.0, 10.0),
            score=1.0,
            value=float("inf"),
        ),
    ]

    decision = planner.plan(
        safety=SafetyState(level=SafetyLevel.CLEAR),
        signs=signs,
    )

    assert decision.mode == DrivingMode.LANE_FOLLOW
    assert decision.target_speed == pytest.approx(8.0)
    assert decision.reason == "default_cruise"


def test_single_frame_misread_does_not_change_the_active_limit() -> None:
    """One plausible but incorrect class must not persist as the road limit."""
    planner = SpeedPlanner(default_cruise=25.0)
    confirm_speed_limit(planner, 65.0, first_frame_id=1)

    misread = planner.plan(
        safety=SafetyState(level=SafetyLevel.CLEAR),
        signs=[make_speed_sign(45.0)],
        perception_fresh=True,
        perception_frame_id=3,
    )
    corrected = planner.plan(
        safety=SafetyState(level=SafetyLevel.CLEAR),
        signs=[make_speed_sign(65.0)],
        perception_fresh=True,
        perception_frame_id=4,
    )

    assert planner.active_speed_limit_kmh == pytest.approx(65.0)
    assert misread.target_speed == pytest.approx(65.0 / 3.6)
    assert corrected.target_speed == pytest.approx(65.0 / 3.6)


def test_cached_control_ticks_do_not_confirm_a_speed_limit() -> None:
    planner = SpeedPlanner(default_cruise=15.0)
    sign = make_speed_sign(45.0)

    first = planner.plan(
        safety=SafetyState(level=SafetyLevel.CLEAR),
        signs=[sign],
        perception_fresh=True,
        perception_frame_id=10,
    )
    cached = planner.plan(
        safety=SafetyState(level=SafetyLevel.CLEAR),
        signs=[sign],
        perception_fresh=False,
        perception_frame_id=11,
    )
    duplicate = planner.plan(
        safety=SafetyState(level=SafetyLevel.CLEAR),
        signs=[sign],
        perception_fresh=True,
        perception_frame_id=10,
    )

    assert first.target_speed == pytest.approx(15.0)
    assert cached.target_speed == pytest.approx(15.0)
    assert duplicate.target_speed == pytest.approx(15.0)
    assert planner.active_speed_limit_kmh is None


def test_confirmation_requires_consecutive_associated_observations() -> None:
    planner = SpeedPlanner(default_cruise=15.0)

    planner.plan(
        safety=SafetyState(level=SafetyLevel.CLEAR),
        signs=[make_speed_sign(45.0, bbox=(0.0, 0.0, 10.0, 10.0))],
        perception_frame_id=1,
    )
    planner.plan(
        safety=SafetyState(level=SafetyLevel.CLEAR),
        signs=[],
        perception_frame_id=2,
    )
    after_gap = planner.plan(
        safety=SafetyState(level=SafetyLevel.CLEAR),
        signs=[make_speed_sign(45.0, bbox=(0.0, 0.0, 10.0, 10.0))],
        perception_frame_id=3,
    )
    distant_box = planner.plan(
        safety=SafetyState(level=SafetyLevel.CLEAR),
        signs=[make_speed_sign(45.0, bbox=(100.0, 100.0, 110.0, 110.0))],
        perception_frame_id=4,
    )

    assert after_gap.target_speed == pytest.approx(15.0)
    assert distant_box.target_speed == pytest.approx(15.0)
    assert planner.active_speed_limit_kmh is None


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        ({"perception_fresh": 1}, TypeError, "perception_fresh"),
        ({"perception_frame_id": 1.5}, TypeError, "perception_frame_id"),
        ({"perception_frame_id": -1}, ValueError, "perception_frame_id"),
    ],
)
def test_perception_metadata_is_validated(kwargs, error, message) -> None:
    planner = SpeedPlanner()

    with pytest.raises(error, match=message):
        planner.plan(SafetyState(level=SafetyLevel.CLEAR), [], **kwargs)
