"""Shared stop-and-hold timing for independent road-rule state machines."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum


class StopPhase(Enum):
    """Lifecycle of one confirmed stop manoeuvre."""

    CRUISE = "cruise"
    APPROACH = "approach"
    HOLD = "hold"
    PROCEED = "proceed"


@dataclass(frozen=True)
class StopDirective:
    """Rule output for longitudinal arbitration, separate from an actuator command."""

    phase: StopPhase
    must_stop: bool
    reason: str
    hold_remaining_s: float | None = None
    target_speed_mps: float | None = None


class StopHoldTimer:
    """Require a continuous stationary interval and clear obstacle safety to release."""

    def __init__(self) -> None:
        self.started_at_s: float | None = None

    def reset(self) -> None:
        self.started_at_s = None

    def begin(self, timestamp_s: float) -> None:
        self.started_at_s = timestamp_s

    def advance(
        self,
        timestamp_s: float,
        *,
        speed_mps: float,
        stationary_speed_mps: float,
        duration_s: float,
        safety_clear: bool,
    ) -> bool:
        """Return true only after the entire hold has elapsed while stationary."""
        if speed_mps > stationary_speed_mps:
            self.reset()
        elif self.started_at_s is None:
            self.begin(timestamp_s)
        elif timestamp_s - self.started_at_s >= duration_s and safety_clear:
            return True
        return False

    def remaining(self, timestamp_s: float, duration_s: float) -> float:
        if self.started_at_s is None:
            return duration_s
        return max(0.0, duration_s - (timestamp_s - self.started_at_s))


def approach_speed_cap(distance_to_stop_m: float, deceleration_mps2: float) -> float:
    """Speed cap that can decelerate to zero over the distance remaining."""
    return math.sqrt(2.0 * deceleration_mps2 * max(0.0, distance_to_stop_m))
