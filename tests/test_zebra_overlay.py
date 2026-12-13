"""The zebra give-way rule on the live overlay and in the telemetry (#57)."""

from __future__ import annotations

import numpy as np
import pytest

from avnav.core.common import (
    ControlCommand,
    DrivingMode,
    LaneResult,
    NavigationDecision,
    PerceptionResult,
    SafetyLevel,
    SafetyState,
    SensorFrame,
    ZebraCrossing,
)
from avnav.core.control.pid_controller import PIDController
from avnav.core.navigation.intersection_navigator import RoutePath
from avnav.core.navigation.stop_manoeuvre import StopDirective, StopPhase
from avnav.core.pipeline import Pipeline
from tools.run_webots_pipeline import _status_line, hud_reading, telemetry_row


def _perceived_pipeline(**modules) -> Pipeline:
    pipeline = Pipeline(**modules)
    pipeline.last_perception = PerceptionResult(
        frame_id=30,
        timestamp=0.3,
        lane=LaneResult(lateral_offset=0.12, heading_error=-0.03, confidence=0.9, valid=True),
        safety=SafetyState(level=SafetyLevel.CLEAR),
    )
    return pipeline


def _route_following() -> PIDController:
    """A controller that steers on a navigator's route: pure pursuit needs the geometry."""
    return PIDController(wheelbase_m=2.995, max_steering_rad=0.5)


class _Navigator:
    """A navigator in the middle of a crossing, as the overlay sees it."""

    def __init__(self, turn: str = "left") -> None:
        self.active = True
        self.last_junction_ahead = False
        self.turn = turn

    def path(self) -> RoutePath:
        return RoutePath(valid=True, points=((0.0, 0.0), (3.0, 4.0), (3.0, 10.0)), turn=self.turn)


def _zebra_pipeline(reason: str, *, remaining: float | None = None, near_m: float = 10.0):
    """A pipeline whose planner is bound by the zebra rule's ``reason``."""
    pipeline = _perceived_pipeline(front_bumper_m=3.68)
    pipeline.last_zebra = ZebraCrossing(
        near_m=near_m,
        far_m=near_m + 7.0,
        near_seen=True,
        far_seen=True,
        measured=True,
        age_s=0.0,
        on_route=False,
    )
    stopping = reason in ("zebra_crossing_hold", "zebra_crossing_tracking_lost")
    pipeline.last_zebra_directive = StopDirective(
        StopPhase.HOLD if reason == "zebra_crossing_hold" else StopPhase.APPROACH,
        stopping,
        reason,
        hold_remaining_s=remaining,
        target_speed_mps=0.0 if stopping else 3.0,
    )
    pipeline.last_decision = NavigationDecision(
        mode=DrivingMode.STOP if stopping else DrivingMode.LANE_FOLLOW,
        target_speed=0.0 if stopping else 3.0,
        reason=reason,
    )
    return pipeline


@pytest.mark.parametrize(
    ("reason", "remaining", "status", "detail"),
    [
        ("zebra_crossing_approach", None, "APPROACHING CROSSING", "zebra crossing 6.3 m"),
        ("zebra_crossing_hold", 1.24, "GIVING WAY", "zebra: 1.2 s left"),
        ("zebra_crossing_hold", 0.0, "GIVING WAY", "road not clear yet"),
        ("zebra_crossing_tracking_lost", None, "ZEBRA: STOP", "crossing out of sight"),
        ("zebra_crossing_crawl", None, "ZEBRA: SLOW", "zebra crossing 6.3 m"),
    ],
)
def test_the_overlay_says_what_the_zebra_rule_does(
    reason: str, remaining: float | None, status: str, detail: str
) -> None:
    """The crossing's distance is from the front bumper: 10.0 m from the axle, 6.3 m."""
    pipeline = _zebra_pipeline(reason, remaining=remaining)

    reading = hud_reading(pipeline, 3.0, ControlCommand(0.0, 0.1, 0.0))

    assert (reading.status, reading.detail) == (status, detail)


def test_a_crawl_over_a_crossing_on_the_route_keeps_the_turn() -> None:
    pipeline = _zebra_pipeline("zebra_crossing_crawl")
    pipeline.controller = _route_following()
    pipeline.navigator = _Navigator("left")

    reading = hud_reading(pipeline, 3.0, ControlCommand(0.1, 0.1, 0.0))

    assert reading.status == "TURNING LEFT"


def test_a_zebra_hold_on_the_route_outranks_the_turn() -> None:
    pipeline = _zebra_pipeline("zebra_crossing_hold", remaining=1.5)
    pipeline.controller = _route_following()
    pipeline.navigator = _Navigator("left")

    reading = hud_reading(pipeline, 0.0, ControlCommand(0.0, 0.0, 1.0))

    assert (reading.status, reading.detail) == ("GIVING WAY", "zebra: 1.5 s left")


def test_the_telemetry_logs_the_zebra_rule() -> None:
    pipeline = _zebra_pipeline("zebra_crossing_hold", remaining=1.24)
    pipeline.zebra_rule = object()
    frame = SensorFrame(frame_id=1, timestamp=0.3, rgb=np.zeros((4, 4, 3), np.uint8), speed=0.0)

    row = telemetry_row(frame, pipeline, ControlCommand(0.0, 0.0, 1.0))

    assert row["zebra_rule"] == "zebra_crossing_hold 1.2s"
    assert "zebra_rule=zebra_crossing_hold" in _status_line(
        pipeline, speed=0.0, command=ControlCommand(0.0, 0.0, 1.0)
    )
