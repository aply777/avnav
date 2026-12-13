"""Target-speed planning and longitudinal arbitration. Workstream C.

Three independent sources command the longitudinal channel: the safety state derived
from distance and time to collision, the persistent STOP-sign rule, and the remembered
cruise limit derived from traffic signs. The arbitration rule is frozen:

1. If the safety level is ``STOP`` the target speed is zero. This is absolute and
   nothing overrides it.
2. Otherwise, a STOP-sign HOLD or final approach sets the target speed to zero.
3. During STOP-sign APPROACH, the target is additionally capped by the range-based
   approach speed supplied by the rule.
4. Otherwise the target is the minimum of the active sign cruise limit, the safety speed
   cap and the default cruise speed. A speed-limit value replaces the remembered limit
   only after the same sign reports it in consecutive fresh perception frames; the
   confirmed limit remains active after the sign leaves the image.
5. The safety speed cap equals the default cruise speed under ``CLEAR`` and a reduced
   value under ``SLOW_DOWN``.
6. The binding constraint is recorded in ``NavigationDecision.reason``.

In one sentence: the most restrictive input wins, and the log always says which one.
"""

from __future__ import annotations

import math
from numbers import Integral, Real

from avnav.core.common import (
    DrivingMode,
    NavigationDecision,
    SafetyLevel,
    SafetyState,
    SignClass,
    TrafficSign,
)
from avnav.core.navigation.stop_manoeuvre import StopDirective

_SPEED_LIMIT_MAX_CENTER_SHIFT_BOXES = 1.0


class SpeedPlanner:
    """Arbitrates between sign-derived cruise limits and safety intervention."""

    def __init__(
        self,
        default_cruise: float = 8.0,
        slow_down_speed: float = 3.0,
        speed_limit_confirmation_frames: int = 2,
        speed_limit_confirmation_iou_threshold: float = 0.1,
    ) -> None:
        """Store the speed envelope.

        Args:
            default_cruise: Target speed in metres per second when nothing constrains it.
            slow_down_speed: Target speed in metres per second under ``SLOW_DOWN``.
            speed_limit_confirmation_frames: Consecutive fresh perception frames in
                which the same sign must report the same value before it becomes active.
            speed_limit_confirmation_iou_threshold: Bounding-box overlap that directly
                associates observations of the same sign. A small centre displacement
                can also associate boxes whose scale changes quickly during approach.

        Raises:
            ValueError: If either speed is non-finite or negative, if the slow-down
                speed exceeds the default cruise speed, or if a confirmation setting
                is outside its valid range.
        """
        if not math.isfinite(default_cruise) or default_cruise < 0.0:
            raise ValueError("default_cruise must be finite and non-negative")
        if not math.isfinite(slow_down_speed) or slow_down_speed < 0.0:
            raise ValueError("slow_down_speed must be finite and non-negative")
        if slow_down_speed > default_cruise:
            raise ValueError("slow_down_speed must not exceed default_cruise")
        if (
            isinstance(speed_limit_confirmation_frames, bool)
            or not isinstance(speed_limit_confirmation_frames, Integral)
            or speed_limit_confirmation_frames < 1
        ):
            raise ValueError("speed_limit_confirmation_frames must be a positive integer")
        if (
            isinstance(speed_limit_confirmation_iou_threshold, bool)
            or not isinstance(speed_limit_confirmation_iou_threshold, Real)
            or not math.isfinite(float(speed_limit_confirmation_iou_threshold))
            or not 0.0 < speed_limit_confirmation_iou_threshold <= 1.0
        ):
            raise ValueError("speed_limit_confirmation_iou_threshold must be finite and in (0, 1]")

        self.default_cruise = default_cruise
        self.slow_down_speed = slow_down_speed
        self.speed_limit_confirmation_frames = int(speed_limit_confirmation_frames)
        self.speed_limit_confirmation_iou_threshold = float(speed_limit_confirmation_iou_threshold)
        self.reset()

    def reset(self) -> None:
        """Clear the posted limit and incomplete evidence for a new simulation run."""
        self.active_speed_limit_kmh = None
        self._speed_limit_candidate_kmh: float | None = None
        self._speed_limit_candidate_bbox: tuple[float, float, float, float] | None = None
        self._speed_limit_confirmation_count = 0
        self._last_speed_limit_perception_frame_id: int | None = None

    def _remember_observed_speed_limit(
        self,
        signs: list[TrafficSign],
        *,
        perception_fresh: bool,
        perception_frame_id: int | None,
    ) -> None:
        """Confirm one physical sign across fresh frames before changing the limit."""
        if not perception_fresh:
            return
        if (
            perception_frame_id is not None
            and perception_frame_id == self._last_speed_limit_perception_frame_id
        ):
            return
        if perception_frame_id is not None:
            self._last_speed_limit_perception_frame_id = perception_frame_id
        else:
            # Without an identity, the caller's ``perception_fresh`` assertion is the
            # only available source of truth. Do not retain an older ID across it.
            self._last_speed_limit_perception_frame_id = None

        observed_signs = [
            sign
            for sign in signs
            if sign.cls == SignClass.SPEED_LIMIT
            and sign.value is not None
            and not isinstance(sign.value, bool)
            and isinstance(sign.value, Real)
            and math.isfinite(float(sign.value))
            and sign.value > 0.0
        ]
        if not observed_signs:
            self._clear_speed_limit_candidate()
            return

        matching_signs = [
            sign
            for sign in observed_signs
            if self._speed_limit_candidate_kmh is not None
            and float(sign.value) == self._speed_limit_candidate_kmh
            and self._is_same_speed_limit_sign(sign.bbox)
        ]
        if matching_signs:
            candidate = max(matching_signs, key=lambda sign: sign.score)
            self._speed_limit_confirmation_count += 1
            self._speed_limit_candidate_bbox = candidate.bbox
        else:
            # Preserve the original conservative choice when several new limits are
            # visible, but require that choice to persist before it affects control.
            candidate = min(
                observed_signs,
                key=lambda sign: (float(sign.value), -sign.score),
            )
            self._speed_limit_candidate_kmh = float(candidate.value)
            self._speed_limit_candidate_bbox = candidate.bbox
            self._speed_limit_confirmation_count = 1

        if self._speed_limit_confirmation_count >= self.speed_limit_confirmation_frames:
            self.active_speed_limit_kmh = self._speed_limit_candidate_kmh
            self._clear_speed_limit_candidate()

    def _clear_speed_limit_candidate(self) -> None:
        """Discard an incomplete temporal-confirmation sequence."""
        self._speed_limit_candidate_kmh = None
        self._speed_limit_candidate_bbox = None
        self._speed_limit_confirmation_count = 0

    def _is_same_speed_limit_sign(
        self,
        bbox: tuple[float, float, float, float],
    ) -> bool:
        """Associate adjacent observations despite modest translation or scale change."""
        if self._speed_limit_candidate_bbox is None:
            return False
        return (
            self._bbox_iou(self._speed_limit_candidate_bbox, bbox)
            >= self.speed_limit_confirmation_iou_threshold
            or self._bbox_center_shift_ratio(self._speed_limit_candidate_bbox, bbox)
            <= _SPEED_LIMIT_MAX_CENTER_SHIFT_BOXES
        )

    @staticmethod
    def _bbox_iou(
        first: tuple[float, float, float, float],
        second: tuple[float, float, float, float],
    ) -> float:
        """Return intersection-over-union for two image-space boxes."""
        intersection_width = max(0.0, min(first[2], second[2]) - max(first[0], second[0]))
        intersection_height = max(0.0, min(first[3], second[3]) - max(first[1], second[1]))
        intersection_area = intersection_width * intersection_height
        first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
        second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
        union_area = first_area + second_area - intersection_area
        return intersection_area / union_area if union_area > 0.0 else 0.0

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

    def plan(
        self,
        safety: SafetyState,
        signs: list[TrafficSign],
        *,
        stop_directive: StopDirective | None = None,
        perception_fresh: bool = True,
        perception_frame_id: int | None = None,
    ) -> NavigationDecision:
        """Choose the target speed for this frame.

        Args:
            safety: Safety state for the current frame.
            signs: Signs observed in the current perception result. A valid posted limit
                replaces the remembered limit, which stays in force after the sign leaves
                view. Values in km/h are converted to metres per second here, and only here.
            stop_directive: Optional persistent STOP-sign rule output.  A directive
                whose ``must_stop`` value is true commands zero speed after obstacle
                safety has been given absolute priority. During APPROACH, its optional
                ``target_speed_mps`` provides an additional speed cap.
            perception_fresh: Whether ``signs`` came from a new perception inference.
                Cached control ticks never add confirmation evidence.
            perception_frame_id: Optional identity of the perception inference. A
                repeated ID is idempotent even if it is marked fresh twice.

        Returns:
            The chosen mode, target speed, and the reason that bound it.
        """

        if not isinstance(perception_fresh, bool):
            raise TypeError("perception_fresh must be a bool")
        if perception_frame_id is not None:
            if isinstance(perception_frame_id, bool) or not isinstance(
                perception_frame_id, Integral
            ):
                raise TypeError("perception_frame_id must be None or an integer")
            if perception_frame_id < 0:
                raise ValueError("perception_frame_id must be non-negative")

        # Capture confirmed posted limits even if obstacle safety or a STOP manoeuvre
        # currently wins arbitration, so the correct cruise limit remains afterwards.
        self._remember_observed_speed_limit(
            signs,
            perception_fresh=perception_fresh,
            perception_frame_id=(
                int(perception_frame_id) if perception_frame_id is not None else None
            ),
        )

        # Safety STOP has absolute priority over every other constraint.
        if safety.level == SafetyLevel.STOP:
            return NavigationDecision(
                mode=DrivingMode.STOP,
                target_speed=0.0,
                reason="safety_stop",
            )

        # A confirmed STOP-sign manoeuvre outranks slow-down and cruise constraints.
        if stop_directive is not None and stop_directive.must_stop:
            return NavigationDecision(
                mode=DrivingMode.STOP,
                target_speed=0.0,
                reason=stop_directive.reason,
            )

        # Begin with the default cruise speed.
        target_speed = self.default_cruise
        reason = "default_cruise"

        # Apply the reduced safety cap when the safety module requests SLOW_DOWN.
        if safety.level == SafetyLevel.SLOW_DOWN:
            if self.slow_down_speed < target_speed:
                target_speed = self.slow_down_speed
                reason = "safety_slow_down"

        # TrafficSign.value is expressed in km/h, so conversion to m/s happens here.
        if self.active_speed_limit_kmh is not None:
            sign_limit_mps = self.active_speed_limit_kmh / 3.6

            if sign_limit_mps < target_speed:
                target_speed = sign_limit_mps
                reason = f"sign_speed_limit_{self.active_speed_limit_kmh:g}"

        if stop_directive is not None and stop_directive.target_speed_mps is not None:
            approach_limit = stop_directive.target_speed_mps
            if not math.isfinite(approach_limit) or approach_limit < 0.0:
                raise ValueError("stop directive target_speed_mps must be finite and non-negative")
            if approach_limit < target_speed:
                target_speed = approach_limit
                reason = stop_directive.reason

        # The final driving mode reflects the active safety behaviour.
        if target_speed <= 0.0:
            mode = DrivingMode.STOP
        elif safety.level == SafetyLevel.SLOW_DOWN or reason == "stop_sign_approach":
            mode = DrivingMode.SLOW
        else:
            mode = DrivingMode.LANE_FOLLOW

        return NavigationDecision(
            mode=mode,
            target_speed=target_speed,
            reason=reason,
        )
