"""Stage-1 zebra-crossing rule, independent of STOP-sign recognition (#32).

The tracker supplies distances from the rear axle; ``front_bumper_m`` converts them to
the front of the car before choosing a stop position. This rule uses no simulator truth.
It stops for a crossing met while lane following, but crawls through one already on an
intersection route or discovered too late for a planned stop. Pedestrian occupancy is
the separate stage-2 rule.
"""

from __future__ import annotations

import math
from numbers import Real

from avnav.core.common import SafetyLevel, ZebraCrossing
from avnav.core.navigation.stop_manoeuvre import (
    StopDirective,
    StopHoldTimer,
    StopPhase,
    approach_speed_cap,
)


class ZebraCrossingRuleState:
    """Confirm a crossing, stop before it when feasible, and hold for two seconds.

    A crossing already on the navigator's route is crawled through instead of stopped
    on. The choice is latched once made, even when ``on_route`` changes later. The
    tracker must keep one crossing's identity while its near edge is in the blind zone.

    ``perception_fresh`` says a new semantic mask was installed. Cached control ticks
    move the state and hold timer but cannot add confirmation evidence.

    The planned cap uses 3 m/s². The late-abort threshold defaults to 3.9 m/s²,
    just below the Webots BMW X5's measured 3.93 m/s² full-brake deceleration.
    """

    def __init__(
        self,
        *,
        confirmation_frames: int = 2,
        hold_duration_s: float = 2.0,
        stationary_speed_mps: float = 0.1,
        stand_off_m: float = 1.5,
        stop_position_tolerance_m: float = 0.5,
        braking_deceleration_mps2: float = 3.0,
        maximum_braking_deceleration_mps2: float = 3.9,
        confirmation_delay_s: float = 0.4,
        reaction_time_s: float = 0.4,
        crawl_speed_mps: float = 3.0,
        association_slack_m: float = 1.5,
    ) -> None:
        if isinstance(confirmation_frames, bool) or not isinstance(confirmation_frames, int):
            raise ValueError("confirmation_frames must be a positive integer")
        if confirmation_frames < 1:
            raise ValueError("confirmation_frames must be a positive integer")
        for name, value in (
            ("hold_duration_s", hold_duration_s),
            ("stationary_speed_mps", stationary_speed_mps),
            ("stand_off_m", stand_off_m),
            ("stop_position_tolerance_m", stop_position_tolerance_m),
            ("confirmation_delay_s", confirmation_delay_s),
            ("reaction_time_s", reaction_time_s),
            ("crawl_speed_mps", crawl_speed_mps),
            ("association_slack_m", association_slack_m),
        ):
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                raise ValueError(f"{name} must be finite and non-negative")
            if value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
        if (
            isinstance(braking_deceleration_mps2, bool)
            or not isinstance(braking_deceleration_mps2, Real)
            or not math.isfinite(braking_deceleration_mps2)
            or braking_deceleration_mps2 <= 0.0
        ):
            raise ValueError("braking_deceleration_mps2 must be finite and positive")
        if (
            isinstance(maximum_braking_deceleration_mps2, bool)
            or not isinstance(maximum_braking_deceleration_mps2, Real)
            or not math.isfinite(maximum_braking_deceleration_mps2)
            or maximum_braking_deceleration_mps2 <= braking_deceleration_mps2
        ):
            raise ValueError(
                "maximum_braking_deceleration_mps2 must exceed braking_deceleration_mps2"
            )
        self.confirmation_frames = confirmation_frames
        self.hold_duration_s = float(hold_duration_s)
        self.stationary_speed_mps = float(stationary_speed_mps)
        self.stand_off_m = float(stand_off_m)
        self.stop_position_tolerance_m = float(stop_position_tolerance_m)
        self.braking_deceleration_mps2 = float(braking_deceleration_mps2)
        self.maximum_braking_deceleration_mps2 = float(maximum_braking_deceleration_mps2)
        self.confirmation_delay_s = float(confirmation_delay_s)
        self.reaction_time_s = float(reaction_time_s)
        self.crawl_speed_mps = float(crawl_speed_mps)
        self.association_slack_m = float(association_slack_m)
        self.reset()

    @property
    def phase(self) -> StopPhase:
        """The current lifecycle; ``reason`` distinguishes crawl from stop approach."""
        return self._phase

    def reset(self) -> None:
        """Forget one crossing and its timer, including on a backwards world reset."""
        self._phase = StopPhase.CRUISE
        self._crawl = False
        self._last_timestamp_s: float | None = None
        self._last_fresh_timestamp_s: float | None = None
        self._candidate_near_m: float | None = None
        self._candidate_speed_mps: float | None = None
        self._candidate_count = 0
        self._hold = StopHoldTimer()

    def _required_near_m(self, speed_mps: float, front_bumper_m: float, *, first: bool) -> float:
        """Minimum rear-axle-to-near-edge range for a planned stop."""
        delay_s = self.reaction_time_s + (self.confirmation_delay_s if first else 0.0)
        return (
            front_bumper_m
            + self.stand_off_m
            + speed_mps * delay_s
            + speed_mps * speed_mps / (2.0 * self.braking_deceleration_mps2)
        )

    def _remember_fresh(
        self, crossing: ZebraCrossing, timestamp_s: float, speed_mps: float
    ) -> None:
        """Confirm one continuing edge on distinct fresh semantic masks."""
        if self._last_fresh_timestamp_s == timestamp_s:
            return
        if self._candidate_near_m is None or self._last_fresh_timestamp_s is None:
            self._candidate_count = 1
        else:
            elapsed_s = timestamp_s - self._last_fresh_timestamp_s
            prior_speed = self._candidate_speed_mps or 0.0
            predicted_near_m = self._candidate_near_m - 0.5 * (prior_speed + speed_mps) * elapsed_s
            if abs(crossing.near_m - predicted_near_m) <= self.association_slack_m:
                self._candidate_count += 1
            else:
                self._candidate_count = 1
        self._candidate_near_m = crossing.near_m
        self._candidate_speed_mps = speed_mps
        self._last_fresh_timestamp_s = timestamp_s

    def _clear_candidate(self) -> None:
        self._candidate_count = 0
        self._candidate_near_m = None
        self._candidate_speed_mps = None
        self._last_fresh_timestamp_s = None

    def _start_crawl(self) -> None:
        self._phase = StopPhase.APPROACH
        self._crawl = True
        self._clear_candidate()

    def update(
        self,
        crossing: ZebraCrossing | None,
        *,
        timestamp_s: float,
        ego_speed_mps: float,
        safety_level: SafetyLevel,
        front_bumper_m: float,
        perception_fresh: bool,
    ) -> StopDirective:
        """Advance the rule by one control tick and return a planner directive.

        ``front_bumper_m`` is the bumper's forward offset from the rear axle. A measured
        edge is actionable only after consecutive fresh masks confirm it. An uncertain
        edge close to the car is treated as too late for a stop. After a crossing is
        committed, lost tracking requests a conservative stop until the crossing is
        reacquired or the rule is explicitly reset. Obstacle safety remains independent
        and authoritative.
        """
        for name, value in (
            ("timestamp_s", timestamp_s),
            ("ego_speed_mps", ego_speed_mps),
            ("front_bumper_m", front_bumper_m),
        ):
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if timestamp_s < 0.0 or front_bumper_m < 0.0:
            raise ValueError("timestamp_s and front_bumper_m must be non-negative")
        if not isinstance(safety_level, SafetyLevel):
            raise TypeError("safety_level must be a SafetyLevel")
        if not isinstance(perception_fresh, bool):
            raise TypeError("perception_fresh must be a bool")
        if crossing is not None and not isinstance(crossing, ZebraCrossing):
            raise TypeError("crossing must be a ZebraCrossing or None")
        speed = abs(float(ego_speed_mps))
        timestamp = float(timestamp_s)
        bumper = float(front_bumper_m)

        if self._last_timestamp_s is not None and timestamp < self._last_timestamp_s:
            self.reset()
        self._last_timestamp_s = timestamp

        if self._phase == StopPhase.HOLD:
            if self._hold.advance(
                timestamp,
                speed_mps=speed,
                stationary_speed_mps=self.stationary_speed_mps,
                duration_s=self.hold_duration_s,
                safety_clear=safety_level == SafetyLevel.CLEAR,
            ):
                self._phase = StopPhase.PROCEED
                self._hold.reset()
            return self._directive(timestamp, crossing, bumper)

        if self._phase == StopPhase.PROCEED:
            if crossing is None or crossing.far_m <= 0.0:
                self.reset()
                self._last_timestamp_s = timestamp
            return self._directive(timestamp, crossing, bumper)

        if self._phase == StopPhase.APPROACH:
            if crossing is None:
                # The old distance is no longer trustworthy, but clearing the directive
                # here would let the planner accelerate towards a confirmed crossing.
                # Wait for fresh tracking before resuming either the stop or the crawl.
                return StopDirective(
                    phase=self._phase,
                    must_stop=True,
                    reason="zebra_crossing_tracking_lost",
                    target_speed_mps=0.0,
                )
            if self._crawl:
                if crossing.far_m <= bumper:
                    self._phase = StopPhase.PROCEED
                return self._directive(timestamp, crossing, bumper)
            if (
                speed <= self.stationary_speed_mps
                and crossing.near_m <= bumper + self.stand_off_m + self.stop_position_tolerance_m
                and crossing.near_m > bumper
            ):
                self._phase = StopPhase.HOLD
                self._hold.begin(timestamp)
                return self._directive(timestamp, crossing, bumper)
            # The planned 3 m/s² cap is crossed before the speed loop can respond to
            # it. Comparing current speed against that same cap here would turn every
            # normal stop into a crawl. Abandon a committed stop only when even the
            # measured full-brake capability cannot stop before the near stripe.
            maximum_braking_m = speed * speed / (2.0 * self.maximum_braking_deceleration_mps2)
            if crossing.near_m < bumper + maximum_braking_m:
                self._start_crawl()
            return self._directive(timestamp, crossing, bumper)

        # CRUISE: the navigator context and feasibility are latched on commitment, not
        # when a distant crossing is first reported.
        if crossing is None or crossing.far_m <= bumper:
            if perception_fresh:
                self._clear_candidate()
            return self._directive(timestamp, crossing, bumper)
        if crossing.on_route or crossing.near_m <= bumper:
            self._start_crawl()
            return self._directive(timestamp, crossing, bumper)
        if crossing.near_m < self._required_near_m(speed, bumper, first=True):
            self._start_crawl()
            return self._directive(timestamp, crossing, bumper)
        if perception_fresh:
            if crossing.measured and crossing.near_seen:
                self._remember_fresh(crossing, timestamp, speed)
            else:
                self._clear_candidate()
        if self._candidate_count >= self.confirmation_frames:
            if crossing.near_m < self._required_near_m(speed, bumper, first=False):
                self._start_crawl()
            else:
                self._phase = StopPhase.APPROACH
                self._crawl = False
                self._clear_candidate()
        return self._directive(timestamp, crossing, bumper)

    def _directive(
        self, timestamp_s: float, crossing: ZebraCrossing | None, front_bumper_m: float
    ) -> StopDirective:
        if self._phase == StopPhase.HOLD:
            return StopDirective(
                phase=self._phase,
                must_stop=True,
                reason="zebra_crossing_hold",
                hold_remaining_s=self._hold.remaining(timestamp_s, self.hold_duration_s),
                target_speed_mps=0.0,
            )
        if self._phase == StopPhase.APPROACH:
            if self._crawl:
                return StopDirective(
                    phase=self._phase,
                    must_stop=False,
                    reason="zebra_crossing_crawl",
                    target_speed_mps=self.crawl_speed_mps,
                )
            assert crossing is not None
            distance_to_stop_m = crossing.near_m - front_bumper_m - self.stand_off_m
            cap = approach_speed_cap(distance_to_stop_m, self.braking_deceleration_mps2)
            return StopDirective(
                phase=self._phase,
                must_stop=cap <= self.stationary_speed_mps,
                reason="zebra_crossing_approach",
                target_speed_mps=cap,
            )
        return StopDirective(
            phase=self._phase,
            must_stop=False,
            reason="zebra_crossing_proceed"
            if self._phase == StopPhase.PROCEED
            else "no_zebra_crossing",
        )
