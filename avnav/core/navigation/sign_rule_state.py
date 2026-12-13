"""Temporal STOP-sign behaviour for the simulator-independent navigation core.

The image recogniser reports observations from individual perception frames.  This
module turns those observations into a persistent driving rule: confirm a STOP sign,
request a stop, hold the stationary vehicle for a measured interval, then allow it to
proceed without immediately re-triggering on the same sign.

Only fresh perception frames contribute evidence.  Control ticks that reuse cached
perception may still advance the hold timer, because the timer uses simulation time
rather than a frame count or wall-clock time.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from numbers import Integral, Real

from avnav.core.common import CameraIntrinsics, SafetyLevel, SignClass, TrafficSign
from avnav.core.navigation.stop_manoeuvre import (
    StopDirective,
    StopHoldTimer,
    StopPhase,
    approach_speed_cap,
)
from avnav.core.perception.sign_recogniser import filter_stop_signs_by_physical_size

_ASSOCIATION_DISTANCE_SLACK_M = 0.35
_ASSOCIATION_MAX_CENTER_SHIFT_BOXES = 1.0


class StopSignRuleState:
    """Confirm and execute one STOP-sign rule using simulation-time inputs.

    Args:
        confirmation_frames: Consecutive fresh perception frames that must contain a
            STOP sign before the rule becomes active.
        hold_duration_s: Continuous stationary time required before proceeding.
        stationary_speed_mps: Maximum absolute ego speed considered stationary.
        rearm_clear_frames: Fresh frames without a STOP sign required after proceeding
            before another STOP sign may trigger the rule.
        rearm_distance_m: Forward distance that must also be travelled after proceeding
            before the rule can arm for another sign.
        confirmation_iou_threshold: Minimum bounding-box intersection-over-union for
            detections in adjacent fresh frames to count immediately as the same STOP
            sign. Low-overlap detections may still match when image motion and measured
            distance change are physically consistent.
        activation_distance_m: Base forward range at which an already-confirmed STOP
            sign becomes active. Confirmation may begin earlier from physically
            plausible detections. At higher speed, the effective activation distance
            expands to cover braking distance, perception/confirmation delay and a
            stopping margin.
        braking_deceleration_mps2: Conservative positive deceleration used to estimate
            braking distance. The default is half the simulator's 6 m/s² full-brake
            rate so that activation does not depend on ideal braking performance.
        reaction_time_s: Allowance for perception and temporal-confirmation delay.
        stopping_margin_m: Additional range allowance for depth and control error.
        stop_position_distance_m: Remaining camera-to-sign range used as the current
            stop-position approximation. The conservative default leaves room for the
            front of the vehicle ahead of the camera and for braking-control error.
            The project has no stop-line detector, so this stand-off prevents an
            unrelated early standstill from starting HOLD without claiming exact
            stop-line localisation.

    The project has no stop-line detector or route map.  The rule therefore approaches
    a configurable stand-off from the measured sign and dead-reckons through brief
    detection misses. This is an explicit approximation for the current straight-road
    Webots scenarios, not a claim of stop-line localisation.
    """

    def __init__(
        self,
        *,
        confirmation_frames: int = 2,
        hold_duration_s: float = 3.0,
        stationary_speed_mps: float = 0.1,
        rearm_clear_frames: int = 3,
        rearm_distance_m: float = 5.0,
        confirmation_iou_threshold: float = 0.3,
        activation_distance_m: float = 10.0,
        braking_deceleration_mps2: float = 3.0,
        reaction_time_s: float = 0.4,
        stopping_margin_m: float = 1.0,
        stop_position_distance_m: float = 3.5,
    ) -> None:
        self.confirmation_frames = self._positive_integer(
            confirmation_frames, "confirmation_frames"
        )
        self.rearm_clear_frames = self._positive_integer(rearm_clear_frames, "rearm_clear_frames")
        self.rearm_distance_m = self._finite_nonnegative(rearm_distance_m, "rearm_distance_m")
        self.hold_duration_s = self._finite_nonnegative(hold_duration_s, "hold_duration_s")
        self.stationary_speed_mps = self._finite_nonnegative(
            stationary_speed_mps, "stationary_speed_mps"
        )
        self.confirmation_iou_threshold = self._iou_threshold(confirmation_iou_threshold)
        self.activation_distance_m = self._finite_positive(
            activation_distance_m, "activation_distance_m"
        )
        self.braking_deceleration_mps2 = self._finite_positive(
            braking_deceleration_mps2, "braking_deceleration_mps2"
        )
        self.reaction_time_s = self._finite_nonnegative(reaction_time_s, "reaction_time_s")
        self.stopping_margin_m = self._finite_nonnegative(stopping_margin_m, "stopping_margin_m")
        self.stop_position_distance_m = self._finite_nonnegative(
            stop_position_distance_m, "stop_position_distance_m"
        )
        self.reset()

    @staticmethod
    def _positive_integer(value: int, name: str) -> int:
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
        return int(value)

    @staticmethod
    def _finite_nonnegative(value: float, name: str) -> float:
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(float(value))
            or value < 0.0
        ):
            raise ValueError(f"{name} must be finite and non-negative")
        return float(value)

    @staticmethod
    def _finite_number(value: float, name: str) -> float:
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(float(value))
        ):
            raise ValueError(f"{name} must be finite")
        return float(value)

    @staticmethod
    def _finite_positive(value: float, name: str) -> float:
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(float(value))
            or value <= 0.0
        ):
            raise ValueError(f"{name} must be finite and positive")
        return float(value)

    @staticmethod
    def _iou_threshold(value: float) -> float:
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(float(value))
            or not 0.0 < value <= 1.0
        ):
            raise ValueError("confirmation_iou_threshold must be finite and in (0, 1]")
        return float(value)

    @property
    def phase(self) -> StopPhase:
        """Return the current externally observable phase."""

        return self._phase

    def reset(self) -> None:
        """Clear all evidence and timing state for a new scenario."""

        self._phase = StopPhase.CRUISE
        self._confirmation_count = 0
        self._confirmation_bbox: tuple[float, float, float, float] | None = None
        self._confirmation_distance_m: float | None = None
        self._confirmation_timestamp_s: float | None = None
        self._rearm_clear_count = 0
        self._proceed_distance_m = 0.0
        self._hold = StopHoldTimer()
        self._approach_distance_m: float | None = None
        self._last_timestamp_s: float | None = None
        self._last_speed_mps: float | None = None
        self._last_perception_token: tuple[str, int | float] | None = None

    def update(
        self,
        signs: Sequence[TrafficSign],
        *,
        timestamp_s: float,
        ego_speed_mps: float,
        safety_level: SafetyLevel,
        perception_fresh: bool,
        perception_frame_id: int | None = None,
        camera: CameraIntrinsics,
    ) -> StopDirective:
        """Advance the STOP rule by one control tick.

        Args:
            signs: Most recent traffic-sign observations. The producer must populate
                ``TrafficSign.distance_m`` from aligned depth before calling this method;
                unmeasured signs are deliberately ignored. Cached observations are
                accepted but count only when ``perception_fresh`` is true.
            timestamp_s: Simulation timestamp in seconds. A backwards jump denotes a
                restarted scenario and safely clears the previous STOP-rule state.
            ego_speed_mps: Current measured ego speed in metres per second.
            safety_level: Current obstacle-safety level. HOLD may finish only when it
                is ``SafetyLevel.CLEAR``.
            perception_fresh: Whether ``signs`` came from a new perception inference.
            perception_frame_id: Optional identity of that inference frame.  Repeating
                an ID is idempotent even if it is incorrectly marked fresh twice.
            camera: Calibration used to reject depth-ranged STOP candidates whose
                apparent physical size is implausible before they reach the state
                machine.

        Returns:
            A rule directive stating whether longitudinal planning must command a stop.

        Raises:
            ValueError: If numeric inputs are invalid.
            TypeError: If boolean flags or the optional frame ID have invalid types.
        """

        timestamp = self._finite_nonnegative(timestamp_s, "timestamp_s")
        speed = abs(self._finite_number(ego_speed_mps, "ego_speed_mps"))
        filtered_signs = filter_stop_signs_by_physical_size(list(signs), camera)
        if not isinstance(perception_fresh, bool):
            raise TypeError("perception_fresh must be a bool")
        if not isinstance(safety_level, SafetyLevel):
            raise TypeError("safety_level must be a SafetyLevel")
        if perception_frame_id is not None:
            if isinstance(perception_frame_id, bool) or not isinstance(
                perception_frame_id, Integral
            ):
                raise TypeError("perception_frame_id must be None or an integer")
            if perception_frame_id < 0:
                raise ValueError("perception_frame_id must be non-negative")

        if self._last_timestamp_s is not None and timestamp < self._last_timestamp_s:
            self.reset()

        if (
            self._phase == StopPhase.APPROACH
            and self._approach_distance_m is not None
            and self._last_timestamp_s is not None
            and self._last_speed_mps is not None
        ):
            elapsed_s = timestamp - self._last_timestamp_s
            average_speed_mps = (self._last_speed_mps + speed) / 2.0
            self._approach_distance_m = max(
                0.0,
                self._approach_distance_m - average_speed_mps * elapsed_s,
            )

        if (
            self._phase == StopPhase.PROCEED
            and self._last_timestamp_s is not None
            and self._last_speed_mps is not None
        ):
            elapsed_s = timestamp - self._last_timestamp_s
            average_speed_mps = (self._last_speed_mps + speed) / 2.0
            self._proceed_distance_m += average_speed_mps * elapsed_s

        self._last_timestamp_s = timestamp
        self._last_speed_mps = speed
        if perception_fresh:
            token: tuple[str, int | float]
            if perception_frame_id is None:
                token = ("timestamp", timestamp)
            else:
                token = ("frame", int(perception_frame_id))
            if token != self._last_perception_token:
                self._consume_fresh_observation(
                    filtered_signs,
                    timestamp_s=timestamp,
                    ego_speed_mps=speed,
                )
                self._last_perception_token = token

        if self._phase == StopPhase.APPROACH:
            if (
                self._approach_distance_m is not None
                and self._approach_distance_m <= self.stop_position_distance_m
                and speed <= self.stationary_speed_mps
            ):
                self._phase = StopPhase.HOLD
                self._hold.begin(timestamp)

        if self._phase == StopPhase.HOLD:
            if self._hold.advance(
                timestamp,
                speed_mps=speed,
                stationary_speed_mps=self.stationary_speed_mps,
                duration_s=self.hold_duration_s,
                safety_clear=safety_level == SafetyLevel.CLEAR,
            ):
                self._phase = StopPhase.PROCEED
                self._rearm_clear_count = 0
                self._proceed_distance_m = 0.0
                self._hold.reset()

        if (
            self._phase == StopPhase.PROCEED
            and self._rearm_clear_count >= self.rearm_clear_frames
            and self._proceed_distance_m >= self.rearm_distance_m
        ):
            self._phase = StopPhase.CRUISE
            self._rearm_clear_count = 0
            self._proceed_distance_m = 0.0

        return self._directive(timestamp)

    def _consume_fresh_observation(
        self,
        signs: Sequence[TrafficSign],
        *,
        timestamp_s: float,
        ego_speed_mps: float,
    ) -> None:
        measured_stop_candidates = [
            sign
            for sign in signs
            if sign.cls == SignClass.STOP and self._is_measured_distance(sign.distance_m)
        ]
        stop_visible = bool(measured_stop_candidates)

        if self._phase == StopPhase.CRUISE:
            if not measured_stop_candidates:
                # Confirmation requires consecutive fresh observations.
                self._clear_confirmation()
                return

            if self._confirmation_bbox is None:
                candidate = max(measured_stop_candidates, key=lambda sign: sign.score)
                self._begin_confirmation(candidate, timestamp_s)
            else:
                candidate = min(
                    measured_stop_candidates,
                    key=lambda sign: self._association_cost(
                        sign,
                        timestamp_s=timestamp_s,
                        ego_speed_mps=ego_speed_mps,
                    ),
                )
                overlap = self._bbox_iou(self._confirmation_bbox, candidate.bbox)
                if overlap >= self.confirmation_iou_threshold or self._motion_is_consistent(
                    candidate,
                    timestamp_s=timestamp_s,
                    ego_speed_mps=ego_speed_mps,
                ):
                    self._confirmation_count += 1
                    self._remember_confirmation(candidate, timestamp_s)
                else:
                    # A STOP detection is present, but neither its overlap nor its
                    # range/image motion supports it being the previous candidate.
                    self._begin_confirmation(
                        max(measured_stop_candidates, key=lambda sign: sign.score),
                        timestamp_s,
                    )

            # Build confidence as soon as a physically plausible STOP is visible, but
            # wait for the speed-aware trigger range before requesting an approach.
            # This preserves enough evidence at 5 Hz when a sign leaves the field of
            # view shortly after crossing the trigger boundary.
            if (
                self._confirmation_count >= self.confirmation_frames
                and self._is_actionable_distance(
                    candidate.distance_m,
                    ego_speed_mps=ego_speed_mps,
                )
            ):
                self._phase = StopPhase.APPROACH
                self._approach_distance_m = float(candidate.distance_m)  # type: ignore[arg-type]
                self._clear_confirmation()
            return

        if self._phase == StopPhase.APPROACH:
            if measured_stop_candidates:
                if self._approach_distance_m is None:
                    candidate = min(
                        measured_stop_candidates,
                        key=lambda sign: float(sign.distance_m),  # type: ignore[arg-type]
                    )
                else:
                    candidate = min(
                        measured_stop_candidates,
                        key=lambda sign: abs(
                            float(sign.distance_m) - self._approach_distance_m  # type: ignore[arg-type]
                        ),
                    )
                self._approach_distance_m = float(candidate.distance_m)  # type: ignore[arg-type]
            return

        if self._phase == StopPhase.PROCEED:
            if stop_visible:
                self._rearm_clear_count = 0
            else:
                self._rearm_clear_count += 1

        # Once a STOP sign is confirmed, brief misses cannot cancel APPROACH or HOLD.

    def _activation_distance_for_speed(self, ego_speed_mps: float) -> float:
        """Return the trigger range required to stop from ``ego_speed_mps`` safely."""

        braking_distance_m = ego_speed_mps * ego_speed_mps / (2.0 * self.braking_deceleration_mps2)
        delayed_travel_m = ego_speed_mps * self.reaction_time_s
        stopping_distance_m = braking_distance_m + delayed_travel_m + self.stopping_margin_m
        return max(self.activation_distance_m, stopping_distance_m)

    @staticmethod
    def _is_measured_distance(distance_m: float | None) -> bool:
        """Return whether ``distance_m`` is a usable forward range."""

        return (
            distance_m is not None
            and not isinstance(distance_m, bool)
            and isinstance(distance_m, Real)
            and math.isfinite(float(distance_m))
            and distance_m >= 0.0
        )

    def _is_actionable_distance(
        self,
        distance_m: float | None,
        *,
        ego_speed_mps: float,
    ) -> bool:
        """Return whether a measured sign lies inside the speed-aware trigger range."""

        return self._is_measured_distance(distance_m) and (
            distance_m <= self._activation_distance_for_speed(ego_speed_mps)  # type: ignore[operator]
        )

    def _clear_confirmation(self) -> None:
        """Discard an incomplete temporal-confirmation sequence."""

        self._confirmation_count = 0
        self._confirmation_bbox = None
        self._confirmation_distance_m = None
        self._confirmation_timestamp_s = None

    def _begin_confirmation(self, candidate: TrafficSign, timestamp_s: float) -> None:
        """Start a confirmation sequence from one measured STOP candidate."""

        self._confirmation_count = 1
        self._remember_confirmation(candidate, timestamp_s)

    def _remember_confirmation(self, candidate: TrafficSign, timestamp_s: float) -> None:
        """Store the latest observation used by motion-aware association."""

        self._confirmation_bbox = candidate.bbox
        self._confirmation_distance_m = float(candidate.distance_m)  # type: ignore[arg-type]
        self._confirmation_timestamp_s = timestamp_s

    def _association_cost(
        self,
        candidate: TrafficSign,
        *,
        timestamp_s: float,
        ego_speed_mps: float,
    ) -> float:
        """Rank candidates by image motion plus depth-change residual."""

        if (
            self._confirmation_bbox is None
            or self._confirmation_distance_m is None
            or self._confirmation_timestamp_s is None
            or candidate.distance_m is None
        ):
            return math.inf
        elapsed_s = max(0.0, timestamp_s - self._confirmation_timestamp_s)
        expected_closing_m = ego_speed_mps * elapsed_s
        observed_closing_m = self._confirmation_distance_m - float(candidate.distance_m)
        distance_scale = max(_ASSOCIATION_DISTANCE_SLACK_M, expected_closing_m)
        distance_residual = abs(observed_closing_m - expected_closing_m) / distance_scale
        return self._bbox_center_shift_ratio(self._confirmation_bbox, candidate.bbox) + (
            distance_residual
        )

    def _motion_is_consistent(
        self,
        candidate: TrafficSign,
        *,
        timestamp_s: float,
        ego_speed_mps: float,
    ) -> bool:
        """Return whether image and depth motion support one continuing sign track."""

        if (
            self._confirmation_bbox is None
            or self._confirmation_distance_m is None
            or self._confirmation_timestamp_s is None
            or candidate.distance_m is None
        ):
            return False
        elapsed_s = max(0.0, timestamp_s - self._confirmation_timestamp_s)
        expected_closing_m = ego_speed_mps * elapsed_s
        observed_closing_m = self._confirmation_distance_m - float(candidate.distance_m)
        distance_slack_m = max(
            _ASSOCIATION_DISTANCE_SLACK_M,
            0.5 * expected_closing_m,
        )
        return (
            abs(observed_closing_m - expected_closing_m) <= distance_slack_m
            and self._bbox_center_shift_ratio(self._confirmation_bbox, candidate.bbox)
            <= _ASSOCIATION_MAX_CENTER_SHIFT_BOXES
        )

    @staticmethod
    def _bbox_center_shift_ratio(
        first: tuple[float, float, float, float],
        second: tuple[float, float, float, float],
    ) -> float:
        """Measure centre motion in units of the larger observed box side."""

        first_centre = ((first[0] + first[2]) / 2.0, (first[1] + first[3]) / 2.0)
        second_centre = ((second[0] + second[2]) / 2.0, (second[1] + second[3]) / 2.0)
        scale = max(
            first[2] - first[0],
            first[3] - first[1],
            second[2] - second[0],
            second[3] - second[1],
            1.0,
        )
        return (
            math.hypot(
                second_centre[0] - first_centre[0],
                second_centre[1] - first_centre[1],
            )
            / scale
        )

    @staticmethod
    def _bbox_iou(
        first: tuple[float, float, float, float],
        second: tuple[float, float, float, float],
    ) -> float:
        """Return intersection-over-union for two image-space bounding boxes."""

        ax1, ay1, ax2, ay2 = first
        bx1, by1, bx2, by2 = second
        intersection_width = max(0.0, min(ax2, bx2) - max(ax1, bx1))
        intersection_height = max(0.0, min(ay2, by2) - max(ay1, by1))
        intersection_area = intersection_width * intersection_height
        first_area = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        second_area = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        union_area = first_area + second_area - intersection_area
        return intersection_area / union_area if union_area > 0.0 else 0.0

    def _directive(self, timestamp_s: float) -> StopDirective:
        if self._phase == StopPhase.APPROACH:
            distance_to_brake_m = max(
                0.0,
                (self._approach_distance_m or 0.0) - self.stop_position_distance_m,
            )
            target_speed_mps = approach_speed_cap(
                distance_to_brake_m, self.braking_deceleration_mps2
            )
            return StopDirective(
                phase=self._phase,
                must_stop=target_speed_mps <= self.stationary_speed_mps,
                reason="stop_sign_approach",
                target_speed_mps=target_speed_mps,
            )
        if self._phase == StopPhase.HOLD:
            remaining = self._hold.remaining(timestamp_s, self.hold_duration_s)
            return StopDirective(
                phase=self._phase,
                must_stop=True,
                reason="stop_sign_hold",
                hold_remaining_s=remaining,
                target_speed_mps=0.0,
            )
        if self._phase == StopPhase.PROCEED:
            return StopDirective(
                phase=self._phase,
                must_stop=False,
                reason="stop_sign_proceed",
            )
        return StopDirective(
            phase=StopPhase.CRUISE,
            must_stop=False,
            reason="no_active_stop_sign",
        )
